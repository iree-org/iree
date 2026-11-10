// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
// This file implements a pass to vectorize scalar interface memrefs into vector
// ones in order to perform vector load/store on these memrefs to achieve better
// memory access patterns.
//
//===----------------------------------------------------------------------===//

#include "iree/compiler/Codegen/SPIRV/Passes.h"
#include "iree/compiler/Codegen/SPIRV/Utils.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-spirv-vectorize-load-store"

constexpr int kMaxVectorNumBits = 128;
constexpr int kMaxVectorNumElements = 4;

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_SPIRVVECTORIZELOADSTOREPASS
#include "iree/compiler/Codegen/SPIRV/Passes.h.inc"

//===----------------------------------------------------------------------===//
// Utility Functions
//===----------------------------------------------------------------------===//

/// Scans all uses of the given memref `value` to make sure they are ops that we
/// can vectorize, including vector transfer ops and GPU subgroup MMA ops, or
/// other ops that doesn't care. If so, places all vector transfer or GPU
/// subgroup MMA ops in `uses` and returns true.
static bool getUsesIfAllTransferOp(Value value,
                                   SmallVectorImpl<Operation *> &uses) {
  assert(uses.empty() && "expected uses to be empty");
  for (Operation *userOp : value.getUsers()) {
    if (auto assumeAlignmentOp =
            dyn_cast_if_present<memref::AssumeAlignmentOp>(userOp)) {
      if (!getUsesIfAllTransferOp(assumeAlignmentOp.getResult(), uses)) {
        uses.clear();
        LLVM_DEBUG(llvm::dbgs()
                   << "failed: non-transfer-like user: " << *userOp << "\n");
        return false;
      }
      continue;
    }
    if (isa<memref::DeallocOp>(userOp)) {
      continue;
    }

    if (!isa<gpu::SubgroupMmaLoadMatrixOp, gpu::SubgroupMmaStoreMatrixOp,
             vector::TransferReadOp, vector::TransferWriteOp>(userOp)) {
      uses.clear();
      LLVM_DEBUG(llvm::dbgs()
                 << "failed: non-transfer-like user: " << *userOp << "\n");
      return false;
    }

    if (auto transferOp = dyn_cast<VectorTransferOpInterface>(userOp)) {
      if (!transferOp.getPermutationMap().isMinorIdentity()) {
        uses.clear();
        LLVM_DEBUG(llvm::dbgs() << "failed: non-minor-identity transfer user: "
                                << *userOp << "\n");
        return false;
      }
    }

    uses.push_back(userOp);
  }
  return true;
}

/// Returns the bitwidth of a scalar or vector type.
static std::optional<unsigned> getBitWidth(Type type) {
  if (type.isIntOrFloat()) {
    return type.getIntOrFloatBitWidth();
  }
  if (auto vecType = dyn_cast<VectorType>(type)) {
    auto elementType = vecType.getElementType();
    return elementType.getIntOrFloatBitWidth() * vecType.getNumElements();
  }
  return {};
}

// Calculates the vector bit count we want to use based on the memref uses.
static unsigned
calculateMemRefVectorNumBits(SmallVectorImpl<Operation *> &uses) {
  unsigned minBits = kMaxVectorNumBits;
  for (Operation *op : uses) {
    if (isa<gpu::SubgroupMmaLoadMatrixOp, gpu::SubgroupMmaStoreMatrixOp>(op)) {
      // We look at this in the next step.
      continue;
    }
    auto transferOp = dyn_cast<VectorTransferOpInterface>(op);
    if (!transferOp) {
      return 0;
    }
    // Masked transfers must be scalarized.
    if (transferOp.getMask()) {
      return 0;
    }
    std::optional<unsigned> transferSize =
        getBitWidth(transferOp.getVectorType());
    if (!transferSize) {
      return 0;
    }
    minBits = std::min(minBits, *transferSize);
  }

  for (Operation *op : uses) {
    Value memrefVal;
    int64_t stride;
    if (auto loadOp = dyn_cast<gpu::SubgroupMmaLoadMatrixOp>(op)) {
      memrefVal = loadOp.getSrcMemref();
      stride = loadOp.getLeadDimension().getSExtValue();
    } else if (auto storeOp = dyn_cast<gpu::SubgroupMmaStoreMatrixOp>(op)) {
      memrefVal = storeOp.getDstMemref();
      stride = storeOp.getLeadDimension().getSExtValue();
    }
    if (!memrefVal) {
      continue;
    }

    // GPU subgroup MMA ops do not care about the memref element type. But we
    // still need to make sure we can load/store with good strides.
    // The `leadingDimension` attributes specifies the stride (number of
    // *elements*) over the memref for the leading dimension.
    auto memrefType = cast<MemRefType>(memrefVal.getType());
    std::optional<unsigned> elementBits =
        getBitWidth(memrefType.getElementType());
    if (!elementBits) {
      return 0;
    }
    int64_t strideBits = stride * *elementBits;
    // Make sure the stride is aligned with the planned vector bitwidth.
    if (strideBits % minBits != 0) {
      return 0;
    }
  }

  return minBits;
}

// Unconfigured targets retain the existing vectorization policy. Configured
// 16-bit storage must support the element arithmetic before vectorization.
static bool needs16BitStorageEmulation(MemRefType memrefType,
                                       IREE::GPU::TargetAttr target) {
  if (memrefType.getElementTypeBitWidth() != 16 || !target) {
    return false;
  }
  if (isa<FloatType>(memrefType.getElementType())) {
    return !supportsNativeSPIRVF16(target);
  }
  auto wgp = target.getWgp();
  return !IREE::GPU::bitEnumContainsAll(wgp.getStorage().getValue(),
                                        IREE::GPU::StorageBitwidths::B16) ||
         !IREE::GPU::bitEnumContainsAll(wgp.getCompute().getValue(),
                                        IREE::GPU::ComputeBitwidths::Int16);
}

// Returns whether `memrefType` has a static innermost dimension with an even
// number of elements; an odd number would require padding in the buffer.
static bool hasEvenStaticInnermostDim(MemRefType memrefType) {
  if (memrefType.getRank() == 0 ||
      ShapedType::isDynamic(memrefType.getShape().back())) {
    LLVM_DEBUG(llvm::dbgs() << "failed: 0 rank or dynamic shape\n");
    return false;
  }
  if (memrefType.getShape().back() % 2 != 0) {
    LLVM_DEBUG(llvm::dbgs() << "failed: innermost dim not divisible by 2\n");
    return false;
  }
  return true;
}

// Returns whether whole elements of `memrefType` fill a vector exactly.
static bool hasVectorizableElementWidth(MemRefType memrefType) {
  unsigned elementNumBits = memrefType.getElementTypeBitWidth();
  if (elementNumBits < 8 && !llvm::isPowerOf2_32(elementNumBits)) {
    LLVM_DEBUG(llvm::dbgs()
               << "failed: not power-of-two sub-byte element type\n");
    return false;
  }
  if (kMaxVectorNumBits % elementNumBits != 0) {
    LLVM_DEBUG(llvm::dbgs() << "failed: element not fitting in vector4\n");
    return false;
  }
  return true;
}

// Returns whether the scalar int or float memref `value` of type `memrefType`
// can be accessed in vectors: storage that needs no 16-bit emulation, a
// static, even innermost dimension, and elements that fill a vector exactly.
static bool hasVectorizableMemRefType(MemRefType memrefType, Value value) {
  if (!isa<IntegerType, FloatType>(memrefType.getElementType())) {
    LLVM_DEBUG(llvm::dbgs() << "failed: not (scalar) memref\n");
    return false;
  }
  // Defer unsupported narrow storage until binding offsets become indices.
  IREE::GPU::TargetAttr target =
      getGPUTargetAttr(value.getParentBlock()->getParentOp());
  return !needs16BitStorageEmulation(memrefType, target) &&
         hasEvenStaticInnermostDim(memrefType) &&
         hasVectorizableElementWidth(memrefType);
}

// Returns the vector width in bits that all transfer `uses` of a memref of
// `memrefType` can share, or 0 if none: whole 32-bit words, an even element
// count, and a width dividing the innermost dimension.
static unsigned getVectorBitsForUses(SmallVectorImpl<Operation *> &uses,
                                     MemRefType memrefType) {
  unsigned vectorBits = calculateMemRefVectorNumBits(uses);
  LLVM_DEBUG(llvm::dbgs() << "vectorBits=" << vectorBits << "\n");
  if (!vectorBits) {
    return 0;
  }
  // TODO: Fix sub-byte type support in vector.bitcast lowering.
  if (vectorBits % 32 != 0) {
    LLVM_DEBUG(llvm::dbgs() << "failed: less than 32-bit vector\n");
    return 0;
  }
  unsigned elementNumBits = memrefType.getElementTypeBitWidth();
  // Again make sure we don't have vectors of odd numbers.
  if ((vectorBits / elementNumBits) % 2 != 0) {
    LLVM_DEBUG(llvm::dbgs() << "failed: odd element count after grouping\n");
    return 0;
  }
  if ((memrefType.getShape().back() * elementNumBits) % vectorBits != 0) {
    LLVM_DEBUG(llvm::dbgs()
               << "failed: innermost dim not divisible by vector size\n");
    return 0;
  }
  return vectorBits;
}

/// Collects memref uses for vectorization and returns the vector width in bits.
/// Returns zero when vectorization is unsupported. The uses may contain partial
/// analysis in that case and must be ignored.
static unsigned
collectVectorizableMemRefUses(Value value, SmallVectorImpl<Operation *> &uses) {
  auto memrefType = dyn_cast<MemRefType>(value.getType());
  if (!memrefType || !hasVectorizableMemRefType(memrefType, value) ||
      !getUsesIfAllTransferOp(value, uses)) {
    return 0;
  }
  return getVectorBitsForUses(uses, memrefType);
}

namespace {
//===----------------------------------------------------------------------===//
// MemRef Usage Analysis
//===----------------------------------------------------------------------===//

/// Analyze memref usages to decide if it should be vectorized. Right now the
/// logic is to vectorize memref only if it is used by vector transfer
/// read/write ops.
class MemRefUsageAnalysis {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MemRefUsageAnalysis)

  explicit MemRefUsageAnalysis(mlir::Operation *);

  // Returns true if the memref should be converted to a memref of vectors.
  bool shouldVectorizeMemRef(Value value) const {
    return valueToVectorBitsMap.count(value);
  }

  // Return the size of the vector we want to use for memref vectorization.
  unsigned getMemRefVectorSizeInBits(Value value) const {
    return valueToVectorBitsMap.find(value)->second;
  }
  // Returns true if the transfer operation needs to be updated during memref
  // vectorization.
  bool shouldConvertTransfer(Operation *op) const {
    return transferOps.count(op);
  }

private:
  void analyzeMemRefValue(Value value);

  // The mapping from a MemRef value to the number of bits of the vector this
  // MemRef value should be vectorized into.
  llvm::DenseMap<Value, unsigned> valueToVectorBitsMap;
  // A list of transfer ops that should be adjusted for memref vectorization.
  llvm::DenseSet<Operation *> transferOps;
};

MemRefUsageAnalysis::MemRefUsageAnalysis(mlir::Operation *op) {
  op->walk([&](Operation *op) {
    TypeSwitch<Operation *>(op)
        .Case([this](mlir::FunctionOpInterface funcOp) {
          for (Value arg : funcOp.getArguments()) {
            analyzeMemRefValue(arg);
          }
        })
        .Case<memref::AllocOp, IREE::HAL::InterfaceBindingSubspanOp,
              memref::AssumeAlignmentOp>(
            [this](auto op) { analyzeMemRefValue(op); });
  });
}

void MemRefUsageAnalysis::analyzeMemRefValue(Value value) {
  SmallVector<Operation *> vectorUses;
  LLVM_DEBUG(llvm::dbgs() << "analyzing value: " << value << "\n");
  if (unsigned vectorSize = collectVectorizableMemRefUses(value, vectorUses)) {
    valueToVectorBitsMap.insert(std::make_pair(value, vectorSize));
    transferOps.insert(vectorUses.begin(), vectorUses.end());
  }
}

//===----------------------------------------------------------------------===//
// MemRef Conversion Patterns
//===----------------------------------------------------------------------===//

template <typename OpTy>
class MemRefConversionPattern : public OpConversionPattern<OpTy> {
public:
  MemRefConversionPattern(MLIRContext *context,
                          const MemRefUsageAnalysis &memrefUsageAnalysis)
      : OpConversionPattern<OpTy>::OpConversionPattern(context),
        memrefUsageAnalysis(memrefUsageAnalysis) {}

protected:
  std::optional<MemRefType>
  getVectorizedMemRefType(ConversionPatternRewriter &rewriter,
                          Value memRefValue) const;

  /// Adjusts indices for vector transfer / GPU MMA load/store ops to index into
  /// vector memref.
  FailureOr<SmallVector<Value>>
  adjustIndices(MemRefType scalarMemrefType, MemRefType vectorMemrefType,
                ValueRange indices, ConversionPatternRewriter &rewriter,
                Location loc) const;

  const MemRefUsageAnalysis &memrefUsageAnalysis;
};

class ProcessFunctionArgument final
    : public MemRefConversionPattern<func::FuncOp> {
public:
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp funcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    TypeConverter::SignatureConversion signatureConverter(
        funcOp.getFunctionType().getNumInputs());
    for (const auto [index, arg] : llvm::enumerate(funcOp.getArguments())) {
      if (memrefUsageAnalysis.shouldVectorizeMemRef(arg)) {
        if (auto memrefType = getVectorizedMemRefType(rewriter, arg)) {
          signatureConverter.addInputs(index, *memrefType);
          continue;
        }
      }
      signatureConverter.addInputs(index, arg.getType());
    }
    // Creates a new function with the update signature.
    rewriter.applySignatureConversion(&funcOp.getFunctionBody().front(),
                                      signatureConverter);

    // Creates a new function with the update signature.
    rewriter.modifyOpInPlace(funcOp, [&] {
      funcOp.setType(
          rewriter.getFunctionType(signatureConverter.getConvertedTypes(), {}));
    });
    return success();
  }
};

// Repack byte and halfword vectors without a bitcast whose width changes
// when SPIR-V emulates narrow integer arithmetic.
static Value bitcastStorageVector(PatternRewriter &rewriter, Location loc,
                                  VectorType dstType, Value value) {
  auto srcType = cast<VectorType>(value.getType());
  if (srcType == dstType) {
    return value;
  }
  bool unpack = srcType.getElementType().isSignlessInteger(32);
  VectorType narrowType = unpack ? dstType : srcType;
  VectorType wordType = unpack ? srcType : dstType;
  Type narrowElement = narrowType.getElementType();
  if (!wordType.getElementType().isSignlessInteger(32) ||
      !(narrowElement.isSignlessInteger(8) ||
        narrowElement.isSignlessInteger(16)) ||
      narrowType.getNumElements() > kMaxVectorNumElements) {
    return vector::BitCastOp::create(rewriter, loc, dstType, value);
  }

  int64_t width = narrowType.getElementTypeBitWidth();
  int64_t lanesPerWord = 32 / width;
  SmallVector<int32_t> shifts;
  for (int64_t i = 0; i < narrowType.getNumElements(); ++i) {
    shifts.push_back((i % lanesPerWord) * width);
  }
  Value offsets = arith::ConstantOp::create(rewriter, loc,
                                            rewriter.getI32VectorAttr(shifts));
  if (unpack) {
    SmallVector<int64_t> indices;
    for (int64_t i = 0; i < narrowType.getNumElements(); ++i) {
      indices.push_back(i / lanesPerWord);
    }
    Value words =
        vector::ShuffleOp::create(rewriter, loc, value, value, indices);
    Value shifted = arith::ShRUIOp::create(rewriter, loc, words, offsets);
    return arith::TruncIOp::create(rewriter, loc, dstType, shifted);
  }

  Value lanes = arith::ExtUIOp::create(
      rewriter, loc, narrowType.clone(rewriter.getI32Type()), value);
  Value shifted = arith::ShLIOp::create(rewriter, loc, lanes, offsets);
  SmallVector<Value> words;
  for (int64_t i = 0; i < dstType.getNumElements(); ++i) {
    Value group = vector::ExtractStridedSliceOp::create(
        rewriter, loc, shifted, ArrayRef<int64_t>{i * lanesPerWord},
        ArrayRef<int64_t>{lanesPerWord}, ArrayRef<int64_t>{1});
    words.push_back(vector::ReductionOp::create(
        rewriter, loc, vector::CombiningKind::OR, group));
  }
  return vector::FromElementsOp::create(rewriter, loc, dstType, words);
}

class ProcessTransferRead final
    : public MemRefConversionPattern<vector::TransferReadOp> {
public:
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(vector::TransferReadOp read, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!memrefUsageAnalysis.shouldConvertTransfer(read)) {
      return rewriter.notifyMatchFailure(
          read, "cannot be vectorized per memref usage analysis");
    }

    assert(read.getPermutationMap().isMinorIdentity());

    Location loc = read.getLoc();

    auto scalarMemrefType = dyn_cast<MemRefType>(read.getBase().getType());
    auto vectorMemrefType = dyn_cast<MemRefType>(adaptor.getBase().getType());
    auto memrefVectorType = cast<VectorType>(vectorMemrefType.getElementType());
    auto readVectorType = read.getVectorType();
    if (!scalarMemrefType || !vectorMemrefType) {
      return rewriter.notifyMatchFailure(
          read, "failed to get scalar/vector memref type");
    }

    std::optional<unsigned> vectorMemrefElemSize =
        getBitWidth(vectorMemrefType.getElementType());
    std::optional<unsigned> readVecSize = getBitWidth(readVectorType);

    FailureOr<SmallVector<Value>> indices =
        adjustIndices(scalarMemrefType, vectorMemrefType, adaptor.getIndices(),
                      rewriter, loc);
    if (failed(indices)) {
      return rewriter.notifyMatchFailure(read, "failed to adjust indices");
    }

    // If the transfer_read can be replaced by a load after vectorization use
    // LoadOp and cast back to the original type.
    if (*vectorMemrefElemSize == *readVecSize) {
      Value newLoad = memref::LoadOp::create(
          rewriter, loc, memrefVectorType, adaptor.getBase(), indices.value());
      rewriter.replaceOp(
          read, bitcastStorageVector(rewriter, loc, readVectorType, newLoad));
      return success();
    }

    // We use the minimal vector seen in all transfer uses as the vectorized
    // memref element type, so it's guaranteed that the read vector size is
    // some multiple of that.
    assert(*readVecSize % *vectorMemrefElemSize == 0);

    MLIRContext *context = rewriter.getContext();
    AffineExpr sym0, sym1;
    bindSymbols(context, sym0, sym1);
    auto addMap = AffineMap::get(0, 2, {sym0 + sym1}, context);

    // We have checked that this transfer op has identity map, so we increase
    // the innermost index to perform continuous reads.
    Value oldIndex = indices->back();

    int vectorCount = *readVecSize / *vectorMemrefElemSize;
    SmallVector<Value, 4> vectors;

    int64_t lanesPerLoad = readVectorType.getNumElements() / vectorCount;
    VectorType loadType =
        VectorType::get(lanesPerLoad, readVectorType.getElementType());

    for (int i = 0; i < vectorCount; ++i) {
      Value iVal = arith::ConstantIndexOp::create(rewriter, loc, i);
      indices->back() = affine::AffineApplyOp::create(
          rewriter, loc, addMap, ValueRange{oldIndex, iVal});
      Value load =
          memref::LoadOp::create(rewriter, loc, adaptor.getBase(), *indices);
      vectors.push_back(bitcastStorageVector(rewriter, loc, loadType, load));
    }

    // If there is only two component vectors, we can use ShuffleOp, which is a
    // bit simpler.
    if (vectorCount == 2) {
      SmallVector<int64_t> seqIndices =
          llvm::to_vector(llvm::seq<int64_t>(readVectorType.getNumElements()));
      rewriter.replaceOpWithNewOp<vector::ShuffleOp>(read, vectors[0],
                                                     vectors[1], seqIndices);
      return success();
    }

    SmallVector<int64_t> offsets(readVectorType.getRank(), 0);
    SmallVector<int64_t> strides(readVectorType.getRank(), 1);

    Value newVector = arith::ConstantOp::create(
        rewriter, loc, readVectorType, rewriter.getZeroAttr(readVectorType));
    for (int i = 0; i < vectorCount; ++i) {
      offsets.back() = i * lanesPerLoad;
      newVector = vector::InsertStridedSliceOp::create(
          rewriter, loc, vectors[i], newVector, offsets, strides);
    }

    rewriter.replaceOp(read, newVector);
    return success();
  }
};

class ProcessTransferWrite final
    : public MemRefConversionPattern<vector::TransferWriteOp> {
public:
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(vector::TransferWriteOp write, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!memrefUsageAnalysis.shouldConvertTransfer(write)) {
      return rewriter.notifyMatchFailure(
          write, "cannot be vectorized per memref usage analysis");
    }

    assert(write.getPermutationMap().isMinorIdentity());

    Location loc = write.getLoc();

    auto scalarMemrefType = dyn_cast<MemRefType>(write.getBase().getType());
    auto vectorMemrefType = dyn_cast<MemRefType>(adaptor.getBase().getType());
    auto memrefVectorType = cast<VectorType>(vectorMemrefType.getElementType());
    auto writeVectorType = write.getVectorType();
    if (!scalarMemrefType || !vectorMemrefType) {
      return rewriter.notifyMatchFailure(
          write, "failed to get scalar/vector memref type");
    }

    std::optional<unsigned> vectorMemrefElemSize =
        getBitWidth(memrefVectorType);
    std::optional<unsigned> writeVecSize = getBitWidth(writeVectorType);

    FailureOr<SmallVector<Value>> indices =
        adjustIndices(scalarMemrefType, vectorMemrefType, adaptor.getIndices(),
                      rewriter, loc);
    if (failed(indices)) {
      return rewriter.notifyMatchFailure(write, "failed to adjust indices");
    }

    // If the transfer_write can be replaced by a store after vectorization cast
    // the original value and use StoreOp.
    if (*vectorMemrefElemSize == *writeVecSize) {
      Value data = bitcastStorageVector(rewriter, loc, memrefVectorType,
                                        adaptor.getValueToStore());
      rewriter.replaceOpWithNewOp<memref::StoreOp>(
          write, data, adaptor.getBase(), indices.value());
      return success();
    }

    // We use the minimal vector seen in all transfer uses as the vectorized
    // memref element type, so it's guaranteed that the read vector size is
    // some multiple of that.
    assert(*writeVecSize % *vectorMemrefElemSize == 0);

    MLIRContext *context = rewriter.getContext();
    AffineExpr sym0, sym1;
    bindSymbols(context, sym0, sym1);
    auto addMap = AffineMap::get(0, 2, {sym0 + sym1}, context);

    // We have checked that this transfer op has identity map, so we increase
    // the innermost index to perform continuous reads.
    Value oldIndex = indices->back();

    int vectorCount = *writeVecSize / *vectorMemrefElemSize;

    SmallVector<int64_t> offsets(writeVectorType.getRank(), 0);
    SmallVector<int64_t> sizes(writeVectorType.getRank(), 1);
    SmallVector<int64_t> strides(writeVectorType.getRank(), 1);
    sizes.back() = writeVectorType.getNumElements() / vectorCount;

    for (int i = 0; i < vectorCount; ++i) {
      offsets.back() = i * sizes.back();
      auto slice = vector::ExtractStridedSliceOp::create(
          rewriter, loc, adaptor.getValueToStore(), offsets, sizes, strides);
      auto component =
          bitcastStorageVector(rewriter, loc, memrefVectorType, slice);
      Value iVal = arith::ConstantIndexOp::create(rewriter, loc, i);
      indices->back() = affine::AffineApplyOp::create(
          rewriter, loc, addMap, ValueRange{oldIndex, iVal});
      memref::StoreOp::create(rewriter, loc, component, adaptor.getBase(),
                              *indices);
    }

    rewriter.eraseOp(write);
    return success();
  }
};

/// Decide the new memref of vector type we want to use after vectorization
/// based on the original type and the vectorization size we want. Since Vulkan
/// only supports vector up to 4 elements we may re-interpret the memref using a
/// larger type. For example:
/// * memref<1024xf16> vectorized with a size of 64bits will return
/// memref<256xvec<4xf16>>
/// * memref<1024xf16> vectorized with a size of 128bits will return
/// memref<128xvec<4xf32>>
template <typename OpTy>
std::optional<MemRefType>
MemRefConversionPattern<OpTy>::getVectorizedMemRefType(
    ConversionPatternRewriter &rewriter, Value memRefValue) const {
  MemRefType type = cast<MemRefType>(memRefValue.getType());
  unsigned vectorNumBits =
      memrefUsageAnalysis.getMemRefVectorSizeInBits(memRefValue);

  Type scalarType = type.getElementType();
  unsigned scalarNumBits = type.getElementTypeBitWidth();
  unsigned vectorNumElements = vectorNumBits / scalarNumBits;
  // Pack narrow integers to preserve the storage stride under emulation.
  if (vectorNumElements > kMaxVectorNumElements ||
      scalarType.isSignlessInteger(8) || scalarType.isSignlessInteger(16)) {
    scalarType = isa<IntegerType>(scalarType)
                     ? cast<Type>(rewriter.getI32Type())
                     : cast<Type>(rewriter.getF32Type());
    scalarNumBits = scalarType.getIntOrFloatBitWidth();
    vectorNumElements = vectorNumBits / scalarNumBits;
  }
  // If we have sub-byte elements, try to make them as whole bytes.
  if (scalarNumBits < 8) {
    assert(isa<IntegerType>(scalarType));
    assert(8 % scalarNumBits == 0);
    scalarType = cast<Type>(rewriter.getI8Type());
    scalarNumBits = scalarType.getIntOrFloatBitWidth();
    vectorNumElements = vectorNumBits / scalarNumBits;
  }

  Type vectorType = VectorType::get(vectorNumElements, scalarType);
  auto newShape = llvm::to_vector<2>(type.getShape());
  unsigned ratio = vectorNumBits / type.getElementTypeBitWidth();
  if (newShape.back() % ratio != 0) {
    return {};
  }
  newShape.back() = newShape.back() / ratio;

  MemRefLayoutAttrInterface layout = {};
  if (auto stridedLayout = dyn_cast<StridedLayoutAttr>(type.getLayout())) {
    auto offset = stridedLayout.getOffset();
    if (ShapedType::isStatic(offset)) {
      offset = offset / ratio;
    }

    auto strides = llvm::to_vector(stridedLayout.getStrides());
    for (auto [index, stride] : llvm::enumerate(llvm::drop_end(strides))) {
      if (index == strides.size() - 1 || ShapedType::isDynamic(stride)) {
        continue;
      }
      strides[index] = stride / ratio;
    }
    layout = StridedLayoutAttr::get(rewriter.getContext(), offset, strides);
  }

  return MemRefType::get(newShape, vectorType, layout, type.getMemorySpace());
}

template <typename OpTy>
FailureOr<SmallVector<Value>> MemRefConversionPattern<OpTy>::adjustIndices(
    MemRefType scalarMemrefType, MemRefType vectorMemrefType,
    ValueRange indices, ConversionPatternRewriter &rewriter,
    Location loc) const {
  std::optional<unsigned> vectorMemrefElemSize =
      getBitWidth(vectorMemrefType.getElementType());
  std::optional<unsigned> scalarMemrefElemSize =
      getBitWidth(scalarMemrefType.getElementType());
  if (!vectorMemrefElemSize || !scalarMemrefElemSize) {
    return failure();
  }

  MLIRContext *context = rewriter.getContext();
  AffineExpr sym0, sym1;
  bindSymbols(context, sym0, sym1);
  auto divMap = AffineMap::get(0, 2, {sym0.floorDiv(sym1)}, context);

  unsigned ratio = *vectorMemrefElemSize / *scalarMemrefElemSize;
  Value valueRatio = arith::ConstantIndexOp::create(rewriter, loc, ratio);
  auto newIndices = llvm::to_vector(indices);
  newIndices.back() = affine::AffineApplyOp::create(
      rewriter, loc, divMap, ValueRange{indices.back(), valueRatio});
  return newIndices;
}

class ProcessAlloc final : public MemRefConversionPattern<memref::AllocOp> {
public:
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(memref::AllocOp alloc, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto memrefType = getVectorizedMemRefType(rewriter, alloc.getResult());
    if (!memrefType) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<memref::AllocOp>(alloc, *memrefType,
                                                 alloc.getDynamicSizes());
    return success();
  }
};

class ProcessInterfaceBindingSubspan final
    : public MemRefConversionPattern<IREE::HAL::InterfaceBindingSubspanOp> {
public:
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceBindingSubspanOp subspanOp,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto memrefType = dyn_cast<MemRefType>(subspanOp.getType());
    if (!memrefType) {
      return failure();
    }

    // This should be guaranteed by the analysis step. But just double check.
    assert(memrefType.getRank() > 0 &&
           ShapedType::isStatic(memrefType.getShape().back()));

    auto vecMemRef = getVectorizedMemRefType(rewriter, subspanOp.getResult());
    if (!vecMemRef) {
      return rewriter.notifyMatchFailure(subspanOp,
                                         "cannot get vectorized memref type");
    }
    rewriter.replaceOpWithNewOp<IREE::HAL::InterfaceBindingSubspanOp>(
        subspanOp, *vecMemRef, subspanOp.getLayout(), subspanOp.getBinding(),
        subspanOp.getByteOffset(), subspanOp.getDynamicDims(),
        subspanOp.getAlignmentAttr(), subspanOp.getDescriptorFlagsAttr());
    return success();
  }
};

class ProcessAssumeAlignment final
    : public MemRefConversionPattern<memref::AssumeAlignmentOp> {
public:
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(memref::AssumeAlignmentOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<memref::AssumeAlignmentOp>(
        op, adaptor.getMemref(), op.getAlignmentAttr());
    return success();
  }
};

struct ProcessSubgroupMMALoad final
    : MemRefConversionPattern<gpu::SubgroupMmaLoadMatrixOp> {
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(gpu::SubgroupMmaLoadMatrixOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto scalarMemrefType =
        dyn_cast<MemRefType>(loadOp.getSrcMemref().getType());
    auto vectorMemrefType =
        dyn_cast<MemRefType>(adaptor.getSrcMemref().getType());

    Location loc = loadOp.getLoc();
    auto indices = adjustIndices(scalarMemrefType, vectorMemrefType,
                                 adaptor.getIndices(), rewriter, loc);
    if (failed(indices)) {
      return failure();
    }

    // Compute how many bits the mma op stride corresponds to for the scalar
    // memref, and rescale it to vector memref.
    int64_t stride = loadOp.getLeadDimension().getSExtValue();
    auto scalarBits = getBitWidth(scalarMemrefType.getElementType());
    auto vectorBits = getBitWidth(vectorMemrefType.getElementType());
    int64_t strideBits = stride * *scalarBits;
    auto newLeadDimSize = rewriter.getIntegerAttr(
        loadOp.getLeadDimensionAttr().getType(), strideBits / *vectorBits);

    rewriter.replaceOpWithNewOp<gpu::SubgroupMmaLoadMatrixOp>(
        loadOp, loadOp.getType(), adaptor.getSrcMemref(), indices.value(),
        newLeadDimSize, loadOp.getTransposeAttr());
    return success();
  }
};

struct ProcessSubgroupMMAStore final
    : MemRefConversionPattern<gpu::SubgroupMmaStoreMatrixOp> {
  using MemRefConversionPattern::MemRefConversionPattern;

  LogicalResult
  matchAndRewrite(gpu::SubgroupMmaStoreMatrixOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto scalarMemrefType =
        dyn_cast<MemRefType>(storeOp.getDstMemref().getType());
    auto vectorMemrefType =
        dyn_cast<MemRefType>(adaptor.getDstMemref().getType());

    Location loc = storeOp.getLoc();
    auto indices = adjustIndices(scalarMemrefType, vectorMemrefType,
                                 adaptor.getIndices(), rewriter, loc);
    if (failed(indices)) {
      return failure();
    }

    // Compute how many bits the mma op stride corresponds to for the scalar
    // memref, and rescale it to vector memref.
    int64_t stride = storeOp.getLeadDimension().getSExtValue();
    auto scalarBits = getBitWidth(scalarMemrefType.getElementType());
    auto vectorBits = getBitWidth(vectorMemrefType.getElementType());
    int64_t strideBits = stride * *scalarBits;
    auto newLeadDimSize = rewriter.getIntegerAttr(
        storeOp.getLeadDimensionAttr().getType(), strideBits / *vectorBits);

    rewriter.replaceOpWithNewOp<gpu::SubgroupMmaStoreMatrixOp>(
        storeOp, adaptor.getSrc(), adaptor.getDstMemref(), indices.value(),
        newLeadDimSize, storeOp.getTransposeAttr());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Auxiliary Conversion Patterns
//===----------------------------------------------------------------------===//

template <typename OpT>
class PassThroughConversion : public OpConversionPattern<OpT> {
public:
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [&] { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

// Helper function to optionally predicate a scalar load/store if there is a
// mask present.
static Value predicateMaybeMaskedScalarTransfer(
    OpBuilder &b, Location loc, Value maybeMaskBit,
    function_ref<Value(OpBuilder &, Location)> thenConditionBuilder,
    function_ref<void(OpBuilder &, Location)> elseConditionBuilder = nullptr) {
  if (maybeMaskBit) {
    auto thenBuilder = [&](OpBuilder &b, Location loc) {
      Value thenRes = thenConditionBuilder(b, loc);
      if (thenRes) {
        scf::YieldOp::create(b, loc, thenRes);
      } else {
        scf::YieldOp::create(b, loc);
      }
    };
    auto ifOp = scf::IfOp::create(b, loc, maybeMaskBit,
                                  /*thenBuilder=*/thenBuilder,
                                  /*elseBuilder=*/elseConditionBuilder);

    return !ifOp.getNumResults() ? Value() : ifOp->getResult(0);
  }
  return thenConditionBuilder(b, loc);
}

/// Scalarizes remaining vector transfer that couldn't be converted to
/// vector load operations.

/// This is very specific to SPIR-V as pointer cannot be casted to vector type
/// if any of the memory access is not vector.
struct ScalarizeVectorTransferRead final
    : OpRewritePattern<vector::TransferReadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    VectorType vectorType = readOp.getType();
    auto map = readOp.getPermutationMap();
    if (vectorType.getRank() > 1 || !map.isProjectedPermutation()) {
      return failure();
    }

    Location loc = readOp.getLoc();
    Value maybeMask = readOp.getMask();
    if (vectorType.getRank() == 0) {
      Value maybeMaskBit;
      if (maybeMask) {
        maybeMaskBit = vector::ExtractOp::create(rewriter, loc, maybeMask,
                                                 ArrayRef<int64_t>{0});
      }

      auto thenCond = [&](OpBuilder &b, Location loc) {
        return memref::LoadOp::create(b, loc, readOp.getBase(),
                                      readOp.getIndices())
            .getResult();
      };
      auto elseCond = [&](OpBuilder &b, Location loc) {
        scf::YieldOp::create(b, loc, readOp.getPadding());
      };

      Value scalar = predicateMaybeMaskedScalarTransfer(
          rewriter, loc, maybeMaskBit, thenCond, elseCond);
      rewriter.replaceOpWithNewOp<vector::BroadcastOp>(readOp, vectorType,
                                                       scalar);
      return success();
    }

    MLIRContext *context = rewriter.getContext();
    AffineExpr sym0, sym1;
    bindSymbols(context, sym0, sym1);
    auto addMap = AffineMap::get(0, 2, {sym0 + sym1}, context);

    // The result vector is 1-D and we have a projected permutation.
    unsigned dimPos = map.getDimPosition(0);

    auto indices = llvm::to_vector(readOp.getIndices());
    Value oldIndex = indices[dimPos];

    Value newVector = arith::ConstantOp::create(
        rewriter, loc, vectorType, rewriter.getZeroAttr(vectorType));
    for (int i = 0; i < vectorType.getDimSize(0); ++i) {
      // Extract the mask bit for this value if present.
      Value maybeMaskBit;
      if (maybeMask) {
        // The result vector is 1-D and we have a projected permutation, meaning
        // we can just extract the mask bit using the same index as the loaded
        // vector.
        maybeMaskBit = vector::ExtractOp::create(rewriter, loc, maybeMask,
                                                 ArrayRef<int64_t>{i});
      }

      Value iVal = arith::ConstantIndexOp::create(rewriter, loc, i);
      auto thenCond = [&](OpBuilder &b, Location loc) {
        indices[dimPos] = affine::AffineApplyOp::create(
            b, loc, addMap, ValueRange{oldIndex, iVal});
        Value scalar =
            memref::LoadOp::create(b, loc, readOp.getBase(), indices);
        return scalar;
      };
      auto elseCond = [&](OpBuilder &b, Location loc) {
        scf::YieldOp::create(b, loc, readOp.getPadding());
      };

      Value scalar = predicateMaybeMaskedScalarTransfer(
          rewriter, loc, maybeMaskBit, thenCond, elseCond);
      newVector = vector::InsertOp::create(rewriter, loc, scalar, newVector, i);
    }
    rewriter.replaceOp(readOp, newVector);
    return success();
  }
};

struct ScalarizeVectorLoad final : OpRewritePattern<vector::LoadOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::LoadOp loadOp,
                                PatternRewriter &rewriter) const override {
    VectorType vectorType = loadOp.getType();
    if (vectorType.getRank() > 1) {
      return failure();
    }

    Location loc = loadOp.getLoc();
    if (vectorType.getRank() == 0) {
      Value scalar = memref::LoadOp::create(rewriter, loc, loadOp.getBase(),
                                            loadOp.getIndices());
      rewriter.replaceOpWithNewOp<vector::BroadcastOp>(loadOp, vectorType,
                                                       scalar);
      return success();
    }

    MLIRContext *context = rewriter.getContext();
    AffineExpr sym0, sym1;
    bindSymbols(context, sym0, sym1);
    auto addMap = AffineMap::get(0, 2, {sym0 + sym1}, context);

    // The result vector is 1-D so we just unroll the load along the last index.
    unsigned dimPos = loadOp.getBase().getType().getRank() - 1;

    auto indices = llvm::to_vector(loadOp.getIndices());
    Value oldIndex = indices[dimPos];

    Value newVector = arith::ConstantOp::create(
        rewriter, loc, vectorType, rewriter.getZeroAttr(vectorType));
    for (int i = 0; i < vectorType.getDimSize(0); ++i) {
      Value iVal = arith::ConstantIndexOp::create(rewriter, loc, i);
      indices[dimPos] = affine::AffineApplyOp::create(
          rewriter, loc, addMap, ValueRange{oldIndex, iVal});
      Value scalar =
          memref::LoadOp::create(rewriter, loc, loadOp.getBase(), indices);
      newVector = vector::InsertOp::create(rewriter, loc, scalar, newVector, i);
    }
    rewriter.replaceOp(loadOp, newVector);
    return success();
  }
};

struct ScalarizeVectorTransferWrite final
    : OpRewritePattern<vector::TransferWriteOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    VectorType vectorType = writeOp.getVectorType();
    auto map = writeOp.getPermutationMap();
    if (vectorType.getRank() > 1 || !map.isProjectedPermutation()) {
      return failure();
    }

    Location loc = writeOp.getLoc();
    Value maybeMask = writeOp.getMask();
    if (vectorType.getRank() == 0) {

      Value maybeMaskBit;
      if (maybeMask) {
        maybeMaskBit = vector::ExtractOp::create(rewriter, loc, maybeMask,
                                                 ArrayRef<int64_t>{0});
      }

      auto thenCond = [&](OpBuilder &b, Location loc) {
        Value scalar = vector::ExtractOp::create(b, loc, writeOp.getVector());
        memref::StoreOp::create(b, loc, scalar, writeOp.getBase(),
                                writeOp.getIndices());
        return Value();
      };

      (void)predicateMaybeMaskedScalarTransfer(rewriter, loc, maybeMaskBit,
                                               thenCond);
      rewriter.eraseOp(writeOp);
      return success();
    }

    MLIRContext *context = rewriter.getContext();
    AffineExpr sym0, sym1;
    bindSymbols(context, sym0, sym1);
    auto addMap = AffineMap::get(0, 2, {sym0 + sym1}, context);

    // The written vector is 1-D and we have a projected permutation.
    unsigned dimPos = map.getDimPosition(0);

    auto indices = llvm::to_vector(writeOp.getIndices());
    Value oldIndex = indices[dimPos];
    for (int i = 0; i < vectorType.getDimSize(0); ++i) {
      Value maybeMaskBit;
      if (maybeMask) {
        // The result vector is 1-D and we have a projected permutation, meaning
        // we can just extract the mask bit using the same index as the written
        // vector.
        maybeMaskBit = vector::ExtractOp::create(rewriter, loc, maybeMask,
                                                 ArrayRef<int64_t>{i});
      }

      Value iVal = arith::ConstantIndexOp::create(rewriter, loc, i);
      auto thenCond = [&](OpBuilder &b, Location loc) {
        indices[dimPos] = affine::AffineApplyOp::create(
            b, loc, addMap, ValueRange{oldIndex, iVal});
        Value scalar =
            vector::ExtractOp::create(b, loc, writeOp.getVector(), i);
        memref::StoreOp::create(b, loc, scalar, writeOp.getBase(), indices);
        return Value();
      };
      (void)predicateMaybeMaskedScalarTransfer(rewriter, loc, maybeMaskBit,
                                               thenCond);
    }
    rewriter.eraseOp(writeOp);
    return success();
  }
};

/// Converts IR like the following into a single mask bit
///
/// %mask = vector.create_mask %msize : vector<4xi1>
/// %mbit = vector.extract %mask[1] : i1
///
/// into
///
/// %c1 = arith.constant 1 : index
/// %mbit = arith.cmpi slt %c1, %msize
///
/// We run this at the same time as scalarizing masked transfers to try to fold
/// away any remaining mask creation ops as SPIR-V lacks support for masked
/// operations.
struct ReifyExtractOfCreateMask final : OpRewritePattern<vector::ExtractOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::ExtractOp extractOp,
                                PatternRewriter &rewriter) const override {
    // Restrict to the degenerate case where we are extracting a single element.
    if (isa<VectorType>(extractOp.getResult().getType())) {
      return failure();
    }
    auto maskOp = extractOp.getSource().getDefiningOp<vector::CreateMaskOp>();
    if (!maskOp) {
      return failure();
    }

    Location loc = maskOp.getLoc();
    Value maskBit =
        arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));
    for (auto [idx, size] :
         llvm::zip_equal(extractOp.getMixedPosition(), maskOp.getOperands())) {
      Value idxVal;
      if (auto attr = dyn_cast<Attribute>(idx)) {
        idxVal = arith::ConstantIndexOp::create(
            rewriter, loc, dyn_cast<IntegerAttr>(attr).getInt());
      } else {
        idxVal = dyn_cast<Value>(idx);
      }
      Value cmpIdx = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::slt, idxVal, size);
      maskBit = arith::AndIOp::create(rewriter, loc, cmpIdx, maskBit);
    }
    rewriter.replaceOp(extractOp, maskBit);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

class SPIRVVectorizeLoadStorePass final
    : public impl::SPIRVVectorizeLoadStorePassBase<
          SPIRVVectorizeLoadStorePass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override;

private:
  MemRefUsageAnalysis *memrefUsageAnalysis = nullptr;
};
} // namespace

void SPIRVVectorizeLoadStorePass::runOnOperation() {
  // Uses the signature conversion methodology of the dialect conversion
  // framework to implement the conversion.
  mlir::FunctionOpInterface funcOp = getOperation();
  MLIRContext *context = &getContext();

  // Prior pass should have unrolled and broken down vectors with rank > 1.
  auto result = funcOp.walk([](VectorTransferOpInterface transferOp) {
    if (cast<VectorType>(transferOp.getVectorType()).getRank() > 1) {
      transferOp.emitOpError(
          "with rank > 1 should be broken down by prior passes");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    signalPassFailure();
  }

  memrefUsageAnalysis = &getAnalysis<MemRefUsageAnalysis>();

  RewritePatternSet conversionPatterns(context);
  conversionPatterns
      .add<ProcessFunctionArgument, ProcessTransferRead, ProcessTransferWrite,
           ProcessSubgroupMMALoad, ProcessSubgroupMMAStore, ProcessAlloc,
           ProcessInterfaceBindingSubspan, ProcessAssumeAlignment>(
          context, *memrefUsageAnalysis);
  conversionPatterns.add<PassThroughConversion<memref::DeallocOp>>(context);

  ConversionTarget target(*context);
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    return llvm::all_of(op.getArguments(), [&](Value arg) {
      return !memrefUsageAnalysis->shouldVectorizeMemRef(arg);
    });
  });
  target.addDynamicallyLegalOp<memref::AllocOp>([&](memref::AllocOp alloc) {
    return !memrefUsageAnalysis->shouldVectorizeMemRef(alloc);
  });
  target.addDynamicallyLegalOp<memref::DeallocOp>([&](memref::DeallocOp op) {
    return !memrefUsageAnalysis->shouldVectorizeMemRef(op.getMemref());
  });
  target.addDynamicallyLegalOp<IREE::HAL::InterfaceBindingSubspanOp>(
      [&](IREE::HAL::InterfaceBindingSubspanOp bindingOp) {
        return !memrefUsageAnalysis->shouldVectorizeMemRef(bindingOp);
      });
  target.addDynamicallyLegalOp<memref::AssumeAlignmentOp>(
      [&](memref::AssumeAlignmentOp op) {
        return !memrefUsageAnalysis->shouldVectorizeMemRef(op.getResult());
      });
  target.addDynamicallyLegalOp<gpu::SubgroupMmaLoadMatrixOp,
                               gpu::SubgroupMmaStoreMatrixOp,
                               vector::TransferReadOp, vector::TransferWriteOp>(
      [&](auto op) { return !memrefUsageAnalysis->shouldConvertTransfer(op); });
  target.markUnknownOpDynamicallyLegal([&](Operation *op) { return true; });

  if (failed(applyPartialConversion(funcOp, target,
                                    std::move(conversionPatterns)))) {
    return signalPassFailure();
  }

  RewritePatternSet rewritingPatterns(context);
  rewritingPatterns.add<ScalarizeVectorTransferRead, ScalarizeVectorLoad,
                        ScalarizeVectorTransferWrite>(context);
  rewritingPatterns.add<ReifyExtractOfCreateMask>(context);

  if (failed(applyPatternsGreedily(funcOp, std::move(rewritingPatterns)))) {
    return signalPassFailure();
  }
}

} // namespace mlir::iree_compiler
