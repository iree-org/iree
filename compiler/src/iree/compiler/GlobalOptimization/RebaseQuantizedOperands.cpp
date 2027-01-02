// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/Dialect/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingDialect.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/Dialect/Stream/Analysis/Affinity.h"
#include "iree/compiler/Dialect/Stream/IR/StreamInterfaces.h"
#include "iree/compiler/Dialect/Util/Analysis/Constant/ConstExpr.h"
#include "iree/compiler/GlobalOptimization/Passes.h"
#include "iree/compiler/GlobalOptimization/QuantizationUtils.h"
#include "iree/compiler/GlobalOptimization/QuantizedContraction.h"
#include "iree/compiler/GlobalOptimization/Utils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/DialectInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-global-opt-rebase-quantized-operands"

namespace mlir::iree_compiler::GlobalOptimization {

#define GEN_PASS_DEF_REBASEQUANTIZEDOPERANDSPASS
#include "iree/compiler/GlobalOptimization/Passes.h.inc"

namespace {

using detail::fitsAccumulator;
using detail::getIntegerContractionMaps;
using detail::getOperandRanges;
using detail::getQuantizedContraction;
using detail::QuantizedContraction;
using IREE::LinalgExt::DequantizeAffineOp;
using IREE::LinalgExt::getReshapeSource;
using IREE::LinalgExt::QuantizeAffineOp;

/// Whether the lhs and rhs storage is unsigned.
using OperandSignedness = std::array<bool, 2>;

/// Which of the lhs and rhs to rebase.
using OperandSelection = std::array<bool, 2>;

/// Values moved by an offset, keyed by the original value and the offset.
using ShiftedValues = DenseMap<std::pair<Value, int64_t>, Value>;

/// An op that ConvertQDQToIntegerMath will rewrite and the operands it wants
/// rebased.
struct Candidate {
  /// The contraction or convolution.
  linalg::LinalgOp op;
  /// Its quantized operands and integer reduction.
  QuantizedContraction contraction;
  /// Encoding resolvers of the targets `op` runs on, asked for contractions
  /// only.
  SetVector<Attribute> resolvers;
  /// The amounts that move the values the lhs and rhs read to the other
  /// signedness, or 0 for a value that cannot move.
  std::array<int64_t, 2> offsets = {0, 0};
  /// The operands it wants rebased.
  OperandSelection rebase = {false, false};

  /// Returns the dequantize feeding the lhs for `index` 0 and the rhs for 1.
  DequantizeAffineOp getDequantize(unsigned index) const {
    return index == 0 ? contraction.lhs.dequantize : contraction.rhs.dequantize;
  }
};

/// Returns the bit width of the storage type `op` reads.
static unsigned getStorageBitWidth(DequantizeAffineOp op) {
  return op.getInputType().getElementTypeBitWidth();
}

/// Returns the range of the values `op` reads. `op` reads storage of the same
/// type as a contraction operand, so its ranges exist.
static QuantMinMax getInputRange(DequantizeAffineOp op) {
  std::optional<QuantizedOperandRanges> ranges = getOperandRanges(op);
  assert(ranges && "expected the storage of a contraction operand");
  return ranges->input;
}

/// Returns true when every resolver of `candidate` gives the integer
/// contraction a tiled layout if its lhs and rhs storage have the signedness in
/// `isUnsigned`. The encodings carry the indexing maps, loop ranges and element
/// types of the integer contraction.
static bool isTiled(const Candidate &candidate, OperandSignedness isUnsigned) {
  MLIRContext *context = candidate.op->getContext();
  SmallVector<Type> elementTypes;
  for (unsigned index : {0, 1}) {
    elementTypes.push_back(IntegerType::get(
        context, getStorageBitWidth(candidate.getDequantize(index)),
        isUnsigned[index] ? IntegerType::Unsigned : IntegerType::Signless));
  }
  elementTypes.push_back(IntegerType::get(context, kAccumulatorWidth));
  linalg::LinalgOp op = candidate.op;
  SmallVector<AffineMap> integerMaps =
      getIntegerContractionMaps(op, candidate.contraction).indexingMaps;
  SmallVector<int64_t> iterationSizes = op.getStaticLoopRanges();
  for (unsigned index : {0, 1}) {
    int64_t operandIndex =
        index == 0 ? IREE::Encoding::MATMUL_LHS : IREE::Encoding::MATMUL_RHS;
    auto inputType = dyn_cast<RankedTensorType>(
        candidate.getDequantize(index).getInputType());
    if (!inputType) {
      return false;
    }
    auto encoding = IREE::Encoding::EncodingAttr::get(
        context, operandIndex, IREE::Encoding::EncodingOpType::matmul,
        elementTypes, /*originalElementType=*/{}, integerMaps, iterationSizes);
    RankedTensorType encodedType = inputType.cloneWithEncoding(encoding);
    for (Attribute resolver : candidate.resolvers) {
      auto materializer =
          dyn_cast<IREE::Codegen::PackedLayoutMaterializerAttr>(resolver);
      if (!materializer || IREE::Codegen::isIdentityLayout(
                               materializer.getEncodingInfo(encodedType))) {
        return false;
      }
    }
  }
  return true;
}

/// Returns the data a dequantize reads, before any reshapes.
static Value getStorageSource(DequantizeAffineOp op) {
  return getReshapeSource(op.getInput());
}

/// Returns true when `value` holds integers of 2 to 7 bits, which constant
/// evaluation does not fold.
static bool holdsSubByteIntegers(Value value) {
  auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
  return type && type.getWidth() > 1 && type.getWidth() < 8;
}

/// Returns true when the storage `op` reads comes from a quantize or is
/// computed from inline constants, none of them 2- to 7-bit integers.
static bool hasRebasableSource(DequantizeAffineOp op,
                               const IREE::Util::ConstExprAnalysis &constExprs,
                               const SymbolUserMap &symbolUsers,
                               SymbolTableCollection &symbolTables) {
  Value source = getStorageSource(op);
  if (source.getDefiningOp<QuantizeAffineOp>()) {
    return true;
  }
  const IREE::Util::ConstExprAnalysis::ConstValueInfo *info =
      constExprs.lookup(source);
  return info && isComputedFromInlineData(*info, symbolUsers, symbolTables) &&
         llvm::none_of(info->roots, holdsSubByteIntegers);
}

/// Returns the operand ranges the i32 bound uses for `op` after it moves by
/// `offset` to the other signedness, bounded as an asymmetric operand.
static QuantizedOperandRanges getRebasedOperandRanges(DequantizeAffineOp op,
                                                      int64_t offset) {
  QuantMinMax range = getInputRange(op);
  std::optional<QuantizedOperandRanges> ranges = getQuantizedOperandRanges(
      getStorageBitWidth(op), !op.getInputUnsigned(),
      QuantMinMax{range.min + offset, range.max + offset},
      /*isSymmetric=*/false);
  assert(ranges && "expected the storage of a contraction operand");
  return *ranges;
}

/// Returns true when the integer rewrite of `candidate` stays exact with the
/// operands in `rebase` moved, and with each of them moved alone, since another
/// contraction can keep one of their values from moving.
static bool fitsAccumulatorAfterRebase(const Candidate &candidate,
                                       OperandSelection rebase) {
  auto fits = [&](OperandSelection moved) {
    std::array<QuantizedOperandRanges, 2> ranges;
    for (unsigned index : {0, 1}) {
      DequantizeAffineOp op = candidate.getDequantize(index);
      ranges[index] =
          moved[index] ? getRebasedOperandRanges(op, candidate.offsets[index])
                       : *getOperandRanges(op);
    }
    return fitsAccumulator(candidate.contraction, ranges[0], ranges[1]);
  };
  return fits(rebase) && (!rebase[0] || !rebase[1] ||
                          (fits({true, false}) && fits({false, true})));
}

/// Returns true when operand `index` of `candidate` reads a value that can
/// move and, if it is symmetric and so gains a zero point, meets a constant
/// expression.
static bool canRebaseOperand(const Candidate &candidate, unsigned index,
                             const IREE::Util::ConstExprAnalysis &constExprs) {
  return candidate.offsets[index] != 0 &&
         (!candidate.getDequantize(index).isSymmetric() ||
          constExprs.isConstExprValue(
              getStorageSource(candidate.getDequantize(1 - index))));
}

/// Chooses the operands of `candidate` to rebase: none if it has no resolvers
/// or its current signedness gets a tiled layout, otherwise the first of
/// {lhs}, {rhs}, {lhs, rhs} that is allowed, keeps the integer rewrite exact
/// and gets one.
static OperandSelection
chooseRebase(const Candidate &candidate,
             const IREE::Util::ConstExprAnalysis &constExprs) {
  if (candidate.resolvers.empty()) {
    return {false, false};
  }
  OperandSignedness isUnsigned = {
      candidate.getDequantize(0).getInputUnsigned(),
      candidate.getDequantize(1).getInputUnsigned()};
  if (isTiled(candidate, isUnsigned)) {
    LDBG() << "current signedness is tiled: " << candidate.op;
    return {false, false};
  }
  OperandSelection allowed = {canRebaseOperand(candidate, 0, constExprs),
                              canRebaseOperand(candidate, 1, constExprs)};
  for (OperandSelection rebase :
       {OperandSelection{true, false}, OperandSelection{false, true},
        OperandSelection{true, true}}) {
    if ((rebase[0] && !allowed[0]) || (rebase[1] && !allowed[1])) {
      continue;
    }
    OperandSignedness rebased = {isUnsigned[0] != rebase[0],
                                 isUnsigned[1] != rebase[1]};
    if (fitsAccumulatorAfterRebase(candidate, rebase) &&
        isTiled(candidate, rebased)) {
      LDBG() << "rebasing lhs=" << rebase[0] << " rhs=" << rebase[1] << ": "
             << candidate.op;
      return rebase;
    }
  }
  LDBG() << "no allowed rebase is exact and tiled: " << candidate.op;
  return {false, false};
}

/// A quantized value, the dequantizes that read it, the contraction operands
/// those dequantizes feed, and the offset that moves it.
struct RebaseGroup {
  /// The quantize producing the value, or null for a constant expression.
  QuantizeAffineOp quantize;
  /// The dequantizes that read the value.
  SmallVector<DequantizeAffineOp> readers;
  /// The candidates and operand indices that consume a reader.
  SmallVector<std::pair<Candidate *, unsigned>> operands;
  /// Whether the value is stored unsigned.
  bool isUnsigned = false;
  /// The amount that moves the value to the other signedness.
  int64_t offset = 0;
};

/// Returns `range` grown to hold the zero point of `op`: its values when they
/// are constant, or the whole storage grid of signedness `isUnsigned`
/// otherwise. A symmetric `op` leaves `range` unchanged.
template <typename OpTy>
static QuantMinMax unionWithZeroPoint(QuantMinMax range, OpTy op,
                                      unsigned storageBitWidth, bool isUnsigned,
                                      const SymbolUserMap &symbolUsers,
                                      SymbolTableCollection &symbolTables) {
  Value zeroPoint = op.getZeroPoint();
  if (!zeroPoint) {
    return range;
  }
  if (std::optional<QuantMinMax> values = getConstantIntegerRange(
          zeroPoint, op.getZpUnsigned(), symbolUsers, symbolTables)) {
    return unionRanges(range, *values);
  }
  std::optional<QuantMinMax> storage =
      getStorageRange(storageBitWidth, isUnsigned);
  assert(storage && "expected the storage of a contraction operand");
  return unionRanges(range, *storage);
}

/// Builds the group of the value `op` reads. The grid it moves on is the
/// narrowest one that holds the bounds of its quantize and of every reader and
/// the values of every zero point, and that fits the storage, every zero point
/// type and the float type the quantize computes in. Fails if the value has no
/// rebasable source, a use that is not visible or not a dequantize, a quantize
/// and readers that disagree on its signedness, or no such grid.
static FailureOr<RebaseGroup>
buildRebaseGroup(DequantizeAffineOp op,
                 const DenseMap<Operation *, Candidate *> &candidateOf,
                 const IREE::Util::ConstExprAnalysis &constExprs,
                 const SymbolUserMap &symbolUsers,
                 SymbolTableCollection &symbolTables) {
  if (!hasRebasableSource(op, constExprs, symbolUsers, symbolTables)) {
    LDBG() << "value has no rebasable source: " << op;
    return failure();
  }
  std::optional<SmallVector<OpOperand *>> uses =
      getUsesOfSameData(op.getInput(), symbolUsers, symbolTables);
  if (!uses) {
    return failure();
  }
  RebaseGroup group;
  group.quantize = getStorageSource(op).getDefiningOp<QuantizeAffineOp>();
  group.isUnsigned = op.getInputUnsigned();
  unsigned storageBitWidth = getStorageBitWidth(op);
  QuantMinMax range = getInputRange(op);
  unsigned maxGridBitWidth = storageBitWidth;
  auto fitZeroPointType = [&](Value zeroPoint) {
    if (zeroPoint) {
      maxGridBitWidth = std::min(
          maxGridBitWidth,
          getElementTypeOrSelf(zeroPoint.getType()).getIntOrFloatBitWidth());
    }
  };
  for (OpOperand *use : *uses) {
    auto reader = dyn_cast<DequantizeAffineOp>(use->getOwner());
    if (!reader || use->getOperandNumber() != 0 ||
        reader.getInputUnsigned() != group.isUnsigned) {
      LDBG() << "value has a reader that cannot be rebased with " << op;
      return failure();
    }
    range = unionRanges(range, getInputRange(reader));
    range = unionWithZeroPoint(range, reader, storageBitWidth, group.isUnsigned,
                               symbolUsers, symbolTables);
    fitZeroPointType(reader.getZeroPoint());
    for (OpOperand &readerUse : reader->getResult(0).getUses()) {
      if (Candidate *candidate = candidateOf.lookup(readerUse.getOwner())) {
        group.operands.push_back({candidate, readerUse.getOperandNumber()});
      }
    }
    group.readers.push_back(reader);
  }
  if (QuantizeAffineOp quantize = group.quantize) {
    if (quantize.getStorageUnsigned() != group.isUnsigned) {
      return failure();
    }
    range =
        unionRanges(range, {quantize.getQuantMin(), quantize.getQuantMax()});
    range = unionWithZeroPoint(range, quantize, storageBitWidth,
                               group.isUnsigned, symbolUsers, symbolTables);
    fitZeroPointType(quantize.getZeroPoint());
    maxGridBitWidth = std::min<unsigned>(
        maxGridBitWidth,
        cast<FloatType>(quantize.getScaleElementType()).getFPMantissaWidth());
  }
  std::optional<unsigned> gridBitWidth =
      getGridBitWidth(range, group.isUnsigned, maxGridBitWidth);
  if (!gridBitWidth) {
    LDBG() << "no grid holds every bound and zero point exactly: " << op;
    return failure();
  }
  group.offset = getSignednessFlipOffset(*gridBitWidth, group.isUnsigned);
  return group;
}

/// Returns true when every contraction operand `group` feeds wants it rebased.
static bool isAgreed(const RebaseGroup &group) {
  return llvm::all_of(group.operands, [](auto operand) {
    auto [candidate, index] = operand;
    return candidate->rebase[index];
  });
}

/// Returns `offset` in the integer type `type`, wrapped to its width.
static IntegerAttr getOffsetAttr(IntegerType type, int64_t offset) {
  return IntegerAttr::get(type, APInt(type.getWidth(), offset,
                                      /*isSigned=*/true,
                                      /*implicitTrunc=*/true));
}

/// Returns a constant of `type` holding `values` plus `offset`. A single value
/// fills a tensor.
static Value buildOffsetConstant(OpBuilder &builder, Location loc, Type type,
                                 ArrayRef<APInt> values, int64_t offset) {
  auto elementType = cast<IntegerType>(getElementTypeOrSelf(type));
  APInt delta = getOffsetAttr(elementType, offset).getValue();
  SmallVector<APInt> shifted = llvm::map_to_vector(
      values, [&](const APInt &value) { return value + delta; });
  if (auto tensorType = dyn_cast<RankedTensorType>(type)) {
    return arith::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(tensorType, shifted));
  }
  return arith::ConstantOp::create(
      builder, loc, IntegerAttr::get(elementType, shifted.front()));
}

/// Returns `value` plus `offset` in the element type of `value`, elementwise
/// for tensors.
static Value buildOffsetValue(OpBuilder &builder, Location loc, Value value,
                              int64_t offset) {
  Type type = value.getType();
  auto elementType = cast<IntegerType>(getElementTypeOrSelf(type));
  Value deltaValue = arith::ConstantOp::create(
      builder, loc, getOffsetAttr(elementType, offset));
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType) {
    return arith::AddIOp::create(builder, loc, value, deltaValue);
  }
  int64_t rank = tensorType.getRank();
  return IREE::LinalgExt::elementwiseValueInPlace<arith::AddIOp>(
      builder, loc, builder.getMultiDimIdentityMap(rank),
      AffineMap::get(rank, 0, builder.getContext()), value, deltaValue);
}

/// Returns `value` moved by `offset`, built once per value and offset right
/// after `value` is defined.
static Value getOrCreateShiftedValue(RewriterBase &rewriter, Value value,
                                     int64_t offset,
                                     ShiftedValues &shiftedValues) {
  Value &shifted = shiftedValues[{value, offset}];
  if (!shifted) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfterValue(value);
    shifted = buildOffsetValue(rewriter, value.getLoc(), value, offset);
  }
  return shifted;
}

/// Moves the zero point of `op` by `offset` and marks it with the new
/// signedness. A zero point read from a constant or an immutable global that
/// only loads use stays a constant. A symmetric `op` gets a scalar zero point
/// of `offset` in its storage type `storageType`.
template <typename OpTy>
static void rebaseZeroPoint(RewriterBase &rewriter, OpTy op,
                            IntegerType storageType, int64_t offset,
                            bool isUnsigned, ShiftedValues &shiftedValues,
                            const SymbolUserMap &symbolUsers,
                            SymbolTableCollection &symbolTables) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  Value zeroPoint = op.getZeroPoint();
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  if (!zeroPoint) {
    // A zero point of zero moves to `offset` on the new grid. A scalar zero
    // point reads no index.
    zeroPoint = arith::ConstantOp::create(rewriter, op.getLoc(),
                                          getOffsetAttr(storageType, offset));
    maps.insert(maps.begin() + 2, AffineMap::get(maps.front().getNumDims(), 0,
                                                 {}, rewriter.getContext()));
  } else if (std::optional<SmallVector<APInt>> values =
                 getConstantIntegerValues(zeroPoint, symbolUsers,
                                          symbolTables)) {
    zeroPoint = buildOffsetConstant(rewriter, op.getLoc(), zeroPoint.getType(),
                                    *values, offset);
  } else {
    zeroPoint =
        getOrCreateShiftedValue(rewriter, zeroPoint, offset, shiftedValues);
  }
  rewriter.modifyOpInPlace(op, [&] {
    op.getZeroPointMutable().assign(zeroPoint);
    op.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(maps));
    op.setZpUnsigned(isUnsigned);
  });
}

/// Rebases the value of `group` and all its readers.
static void rebaseGroup(RewriterBase &rewriter, const RebaseGroup &group,
                        ShiftedValues &shiftedValues,
                        const SymbolUserMap &symbolUsers,
                        SymbolTableCollection &symbolTables,
                        SmallVectorImpl<Operation *> &rebasedOps) {
  bool isUnsigned = !group.isUnsigned;
  // The quantize and every reader share the type of the stored value.
  DequantizeAffineOp firstReader = group.readers.front();
  auto storageType =
      cast<IntegerType>(firstReader.getInputType().getElementType());
  if (QuantizeAffineOp quantize = group.quantize) {
    rebaseZeroPoint(rewriter, quantize, storageType, group.offset, isUnsigned,
                    shiftedValues, symbolUsers, symbolTables);
    rewriter.modifyOpInPlace(quantize, [&] {
      quantize.setQuantMin(quantize.getQuantMin() + group.offset);
      quantize.setQuantMax(quantize.getQuantMax() + group.offset);
      quantize.setStorageUnsigned(isUnsigned);
    });
    rebasedOps.push_back(quantize);
  } else {
    // Shift each constant source once, before any reshape, so that readers of
    // different shapes share the shift.
    SetVector<Value> sources;
    for (DequantizeAffineOp reader : group.readers) {
      sources.insert(getStorageSource(reader));
    }
    for (Value source : sources) {
      Value shifted = getOrCreateShiftedValue(rewriter, source, group.offset,
                                              shiftedValues);
      rewriter.replaceAllUsesExcept(source, shifted, shifted.getDefiningOp());
    }
  }
  for (DequantizeAffineOp reader : group.readers) {
    rebaseZeroPoint(rewriter, reader, storageType, group.offset, isUnsigned,
                    shiftedValues, symbolUsers, symbolTables);
    rewriter.modifyOpInPlace(reader, [&] {
      if (std::optional<int64_t> quantMin = reader.getQuantMin()) {
        reader.setQuantMin(*quantMin + group.offset);
        reader.setQuantMax(*reader.getQuantMax() + group.offset);
      }
      reader.setInputUnsigned(isUnsigned);
    });
    rebasedOps.push_back(reader);
  }
}

/// Returns every op in `moduleOp` that ConvertQDQToIntegerMath will rewrite.
static SmallVector<Candidate, 0> collectCandidates(ModuleOp moduleOp) {
  SmallVector<Candidate, 0> candidates;
  moduleOp.walk([&](linalg::LinalgOp op) {
    FailureOr<QuantizedContraction> contraction = getQuantizedContraction(op);
    if (succeeded(contraction)) {
      candidates.push_back(Candidate{op, *contraction});
    }
  });
  return candidates;
}

/// Adds to each contraction in `candidates` the encoding resolvers of the
/// targets it runs on, with one query for all of them. Returns false when
/// there is no contraction or the layouts cannot be resolved.
static bool resolveLayouts(ModuleOp moduleOp,
                           MutableArrayRef<Candidate> candidates) {
  // Ask the one dialect that resolves the layouts of the targets an op runs on.
  DialectInterfaceCollection<IREE::Stream::AffinityAnalysisDialectInterface>
      affinityInterfaces(moduleOp.getContext());
  if (!llvm::hasSingleElement(affinityInterfaces) ||
      llvm::none_of(candidates, [](const Candidate &candidate) {
        return linalg::isaContractionOpInterface(candidate.op);
      })) {
    return false;
  }
  const IREE::Stream::AffinityAnalysisDialectInterface &affinityInterface =
      *affinityInterfaces.begin();
  IREE::Stream::AffinityAnalysis affinityAnalysis(moduleOp);
  if (failed(affinityAnalysis.run())) {
    LDBG() << "affinity analysis failed";
    return false;
  }
  SmallVector<IREE::Stream::AffinityAndOpPair> queries;
  SmallVector<Candidate *> queriedCandidates;
  for (Candidate &candidate : candidates) {
    SmallVector<IREE::Stream::AffinityAttr> affinities;
    if (!linalg::isaContractionOpInterface(candidate.op) ||
        !affinityAnalysis.tryInferExecutionAffinity(candidate.op, affinities)) {
      continue;
    }
    for (IREE::Stream::AffinityAttr affinity : affinities) {
      queries.push_back({affinity, candidate.op});
      queriedCandidates.push_back(&candidate);
    }
  }
  if (queries.empty()) {
    return false;
  }
  DenseMap<IREE::Stream::AffinityAndOpPair, SetVector<Attribute>> layoutAttrs;
  {
    // Silence the error the resolver reports when it fails.
    ScopedDiagnosticHandler silenceResolver(
        moduleOp.getContext(), [](Diagnostic &) { return success(); });
    if (failed(affinityInterface.makeLayoutAttrResolver(moduleOp)(
            queries, layoutAttrs))) {
      LDBG() << "layout resolution failed";
      return false;
    }
  }
  for (auto [query, candidate] : llvm::zip_equal(queries, queriedCandidates)) {
    candidate->resolvers.insert_range(layoutAttrs[query]);
  }
  return true;
}

/// Builds the group of every value that an operand in `candidates` reads and
/// that can move, once, and records its offset in the operands it feeds.
static SmallVector<RebaseGroup>
buildRebaseGroups(MutableArrayRef<Candidate> candidates,
                  const IREE::Util::ConstExprAnalysis &constExprs,
                  const SymbolUserMap &symbolUsers,
                  SymbolTableCollection &symbolTables) {
  DenseMap<Operation *, Candidate *> candidateOf;
  for (Candidate &candidate : candidates) {
    candidateOf[candidate.op] = &candidate;
  }
  SmallVector<RebaseGroup> groups;
  DenseSet<Operation *> visitedReaders;
  for (Candidate &candidate : candidates) {
    for (unsigned index : {0, 1}) {
      DequantizeAffineOp op = candidate.getDequantize(index);
      if (!visitedReaders.insert(op).second) {
        continue;
      }
      FailureOr<RebaseGroup> group = buildRebaseGroup(
          op, candidateOf, constExprs, symbolUsers, symbolTables);
      if (failed(group)) {
        continue;
      }
      for (DequantizeAffineOp reader : group->readers) {
        visitedReaders.insert(reader);
      }
      for (auto [user, userIndex] : group->operands) {
        user->offsets[userIndex] = group->offset;
      }
      groups.push_back(std::move(*group));
    }
  }
  return groups;
}

/// Rebases quantized contraction operands to the signedness the target tiles.
struct RebaseQuantizedOperandsPass final
    : impl::RebaseQuantizedOperandsPassBase<RebaseQuantizedOperandsPass> {
  void runOnOperation() override;
};

void RebaseQuantizedOperandsPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  MLIRContext *context = &getContext();
  SmallVector<Candidate, 0> candidates = collectCandidates(moduleOp);
  if (!resolveLayouts(moduleOp, candidates)) {
    return markAllAnalysesPreserved();
  }

  // Find the values that can move, then the operands each contraction wants to
  // move. A value moves only if every contraction operand it feeds wants it to.
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, moduleOp);
  const auto &constExprs = getAnalysis<IREE::Util::ConstExprAnalysis>();
  SmallVector<RebaseGroup> groups =
      buildRebaseGroups(candidates, constExprs, symbolUsers, symbolTables);
  for (Candidate &candidate : candidates) {
    LDBG() << candidate.resolvers.size() << " resolvers for " << candidate.op;
    candidate.rebase = chooseRebase(candidate, constExprs);
  }
  llvm::erase_if(groups,
                 [](const RebaseGroup &group) { return !isAgreed(group); });
  if (groups.empty()) {
    return markAllAnalysesPreserved();
  }

  IRRewriter rewriter(context);
  ShiftedValues shiftedValues;
  SmallVector<Operation *> rebasedOps;
  for (const RebaseGroup &group : groups) {
    rebaseGroup(rewriter, group, shiftedValues, symbolUsers, symbolTables,
                rebasedOps);
  }

  // Drop zero points that became zero, such as a u8 zero point of 128.
  RewritePatternSet patterns(context);
  QuantizeAffineOp::getCanonicalizationPatterns(patterns, context);
  DequantizeAffineOp::getCanonicalizationPatterns(patterns, context);
  if (failed(applyOpPatternsGreedily(rebasedOps, std::move(patterns)))) {
    return signalPassFailure();
  }
}

} // namespace
} // namespace mlir::iree_compiler::GlobalOptimization
