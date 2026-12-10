// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/Dialect/VectorExt/IR/VectorExtDialect.h"
#include "iree/compiler/Codegen/Interfaces/VectorizableOpInterface.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/Im2colUtils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Linalg/Transforms/Hoisting.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-codegen-generic-vectorization"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_GENERICVECTORIZATIONPASS
#include "iree/compiler/Codegen/Common/Passes.h.inc"

namespace {

// Returns the vector sizes from the local lowering config, materialized
// tile size attributes, or tries to infer them from the tensor shapes and
// tiled loops in the IR.
static std::optional<SizesAndScalableFlags>
getVectorSizes(Operation *op, bool useConfiguredVectorSizes) {
  // Get vector sizes from the lowering config, if available in the op itself.
  IREE::Codegen::LoweringConfigAttrInterface loweringConfig =
      getLoweringConfig(op);
  if (useConfiguredVectorSizes && loweringConfig) {
    LDBG() << "Use configured vector sizes from lowering config";
    std::optional<SmallVector<int64_t>> vectorSizes =
        loweringConfig.getVectorSizes();
    SmallVector<bool> scalableFlags = loweringConfig.getVectorScalableFlags();
    if (vectorSizes) {
      if (scalableFlags.empty()) {
        scalableFlags.assign(vectorSizes->size(), false);
      }
      if (auto unpackOp = dyn_cast<linalg::UnPackOp>(op)) {
        std::optional<SizesAndScalableFlags> maybeInputVectorSizes =
            getVectorInputSizesFromDestTiles(unpackOp, *vectorSizes,
                                             scalableFlags);
        if (maybeInputVectorSizes) {
          std::tie(vectorSizes, scalableFlags) = maybeInputVectorSizes.value();
        } else {
          LDBG() << "Failed to get input vector sizes for unpack op";
          return std::nullopt;
        }
      }
      if (auto packOp = dyn_cast<linalg::PackOp>(op)) {
        std::optional<SizesAndScalableFlags> maybeInputVectorSizes =
            getVectorInputSizesFromUnpackedDomain(packOp, *vectorSizes,
                                                  scalableFlags);
        if (maybeInputVectorSizes) {
          std::tie(vectorSizes, scalableFlags) = maybeInputVectorSizes.value();
        } else {
          LDBG() << "Failed to get input vector sizes for pack op";
          return std::nullopt;
        }
      }
      // Zero vector sizes are invalid (VectorType requires positive dims).
      // Bail out to the IR inference path which derives correct sizes from
      // the tensor shapes after tiling.
      if (llvm::is_contained(*vectorSizes, 0)) {
        LDBG() << "Vector sizes contain zeros, fall back to inference";
      } else {
        return std::make_pair(*vectorSizes, scalableFlags);
      }
    }
    LDBG() << "Failed to get configured vector sizes, fall back to inference";
  }

  // Try to get vector sizes from materialized tile size attribute.
  if (auto tileSizesAttr =
          op->getAttrOfType<DenseI64ArrayAttr>(kVectorTileSizesAttrName)) {
    LDBG() << "Use vector sizes from materialized tile size attribute";
    SmallVector<int64_t> vectorSizes(tileSizesAttr.asArrayRef());
    SmallVector<bool> scalableFlags(vectorSizes.size(), false);
    return std::make_pair(vectorSizes, scalableFlags);
  }

  // Try to infer the vector sizes from the IR.
  std::optional<SmallVector<int64_t>> vectorSizes;
  SmallVector<bool> scalableFlags;
  TypeSwitch<Operation *, void>(op)
      .Case([&](linalg::LinalgOp linalgOp) {
        std::optional<VectorizationTileSizes> result =
            inferSizesFromIR(linalgOp, /*opResult=*/std::nullopt);
        if (result) {
          vectorSizes = result->vectorSizes;
          scalableFlags = result->vectorScalableFlags;
        }
      })
      .Case<linalg::PackOp, linalg::UnPackOp>([&](auto op) {
        std::optional<VectorizationTileSizes> result = inferSizesFromIR(op);
        if (result) {
          vectorSizes = result->vectorSizes;
        }
      })
      .Case([&](tensor::PadOp padOp) {
        auto ty = padOp.getResultType();
        // TODO(hanchung): Infer the vector sizes for pad op after
        // maskedVectorize method allows dynamic result shapes.
        if (!ty.hasStaticShape()) {
          return;
        }
        vectorSizes = SmallVector<int64_t>(ty.getShape());
      })
      .Case([&](IREE::LinalgExt::GatherOp gatherOp) {
        std::optional<VectorizationTileSizes> result =
            inferSizesFromIR(gatherOp.getOutput());
        if (result) {
          vectorSizes = result->vectorSizes;
        }
      })
      .Case([&](IREE::LinalgExt::ArgCompareOp argCompareOp) {
        // Infer from the input operand because it contains the full iteration
        // space, including the reduction dimension, for vectorization.
        std::optional<VectorizationTileSizes> result =
            inferSizesFromIR(argCompareOp.getInputValue());
        if (result) {
          vectorSizes = result->vectorSizes;
        }
      })
      .Case([&](IREE::LinalgExt::Im2colOp im2colOp) {
        OpBuilder builder(op);
        vectorSizes =
            IREE::LinalgExt::computeIm2colVectorTileSizes(builder, im2colOp);
      })
      .Default([&](Operation *) {});

  if (vectorSizes) {
    scalableFlags.resize(vectorSizes->size(), false);
    return std::make_pair(vectorSizes.value(), scalableFlags);
  }
  return std::nullopt;
}

static LogicalResult isWithinVectorSizeLimit(linalg::LinalgOp linalgOp,
                                             int64_t maxVectorSize) {
  int64_t maxFlatVecSize = 1;
  for (OpOperand &operand : linalgOp->getOpOperands()) {
    auto type = dyn_cast<ShapedType>(operand.get().getType());
    if (!type) {
      continue;
    }
    if (!type.hasStaticShape()) {
      return failure();
    }
    maxFlatVecSize = std::max(maxFlatVecSize, type.getNumElements());
  }
  return success(maxFlatVecSize < maxVectorSize);
}

/// Returns `ofr` as an affine expression in vscale (symbol 0) if its value is
/// exactly known in terms of vscale (or is a constant, without `vscaleRange`).
/// The induction variable of a loop that runs at most once is its lower bound.
static FailureOr<AffineExpr>
getVscaleExpr(OpFoldResult ofr,
              std::optional<vector::VscaleRange> vscaleRange) {
  MLIRContext *ctx = ofr.getContext();
  if (std::optional<int64_t> cst = getConstantIntValue(ofr)) {
    return getAffineConstantExpr(*cst, ctx);
  }
  auto value = cast<Value>(ofr);
  if (scf::ForOp forOp = scf::getForInductionVarOwner(value)) {
    FailureOr<AffineExpr> lb =
        getVscaleExpr(forOp.getLowerBound(), vscaleRange);
    FailureOr<AffineExpr> ub =
        getVscaleExpr(forOp.getUpperBound(), vscaleRange);
    FailureOr<AffineExpr> step = getVscaleExpr(forOp.getStep(), vscaleRange);
    if (failed(lb) || failed(ub) || failed(step)) {
      return failure();
    }
    vector::VscaleRange range = vscaleRange.value_or(vector::VscaleRange{1, 1});
    for (int64_t vscale = range.vscaleMin; vscale <= range.vscaleMax;
         ++vscale) {
      AffineExpr vscaleExpr = getAffineConstantExpr(vscale, ctx);
      auto tripSpan = dyn_cast<AffineConstantExpr>(
          (*ub - *lb - *step).replaceSymbols(vscaleExpr));
      if (!tripSpan || tripSpan.getValue() > 0) {
        return failure();
      }
    }
    return *lb;
  }
  if (!vscaleRange) {
    FailureOr<int64_t> cst = ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::EQ, value);
    if (failed(cst)) {
      return failure();
    }
    return getAffineConstantExpr(*cst, ctx);
  }
  FailureOr<DimBound> bound =
      vector::ScalableValueBoundsConstraintSet::computeScalableBound(
          value, /*dim=*/std::nullopt, vscaleRange->vscaleMin,
          vscaleRange->vscaleMax, presburger::BoundType::EQ);
  if (failed(bound) || bound->map.getNumResults() != 1 ||
      bound->map.getNumInputs() > 1) {
    return failure();
  }
  // The bound has at most one input, vscale; make it symbol 0.
  AffineExpr vscaleSym = getAffineSymbolExpr(0, ctx);
  return bound->map.getResult(0).replaceDimsAndSymbols({vscaleSym},
                                                       {vscaleSym});
}

/// Returns the size of `dim` of `operand` as an OpFoldResult if it is static or
/// directly available from the producer of `operand`.
static std::optional<OpFoldResult> getOperandDimSize(Value operand,
                                                     unsigned dim) {
  auto type = cast<ShapedType>(operand.getType());
  Builder b(operand.getContext());
  if (!type.isDynamicDim(dim)) {
    return b.getIndexAttr(type.getDimSize(dim));
  }
  if (auto sliceOp = operand.getDefiningOp<tensor::ExtractSliceOp>()) {
    if (sliceOp.getSourceType().getRank() == sliceOp.getType().getRank()) {
      return sliceOp.getMixedSizes()[dim];
    }
    return std::nullopt;
  }
  if (auto emptyOp = operand.getDefiningOp<tensor::EmptyOp>()) {
    return emptyOp.getMixedSizes()[dim];
  }
  return std::nullopt;
}

/// Returns true if `size` provably equals `vectorSize` (times vscale if
/// `scalable`) for every vscale in `vscaleRange`. `size` may be the
/// `affine.min` that tiling creates; then every result of the `affine.min`
/// must be known in terms of vscale.
static bool
isSizeEqualToVectorSize(OpFoldResult size, int64_t vectorSize, bool scalable,
                        std::optional<vector::VscaleRange> vscaleRange) {
  SmallVector<AffineExpr> sizeExprs;
  auto minOp = dyn_cast_if_present<affine::AffineMinOp>(
      dyn_cast<Value>(size) ? cast<Value>(size).getDefiningOp() : nullptr);
  if (minOp) {
    SmallVector<AffineExpr> operandExprs;
    for (Value operand : minOp.getMapOperands()) {
      FailureOr<AffineExpr> expr = getVscaleExpr(operand, vscaleRange);
      if (failed(expr)) {
        return false;
      }
      operandExprs.push_back(*expr);
    }
    AffineMap map = minOp.getAffineMap();
    ArrayRef<AffineExpr> dimExprs(operandExprs);
    for (AffineExpr result : map.getResults()) {
      sizeExprs.push_back(
          result.replaceDimsAndSymbols(dimExprs.take_front(map.getNumDims()),
                                       dimExprs.drop_front(map.getNumDims())));
    }
  } else {
    FailureOr<AffineExpr> expr = getVscaleExpr(size, vscaleRange);
    if (failed(expr)) {
      return false;
    }
    sizeExprs.push_back(*expr);
  }
  MLIRContext *ctx = sizeExprs.front().getContext();
  vector::VscaleRange range = vscaleRange.value_or(vector::VscaleRange{1, 1});
  for (int64_t vscale = range.vscaleMin; vscale <= range.vscaleMax; ++vscale) {
    AffineExpr vscaleExpr = getAffineConstantExpr(vscale, ctx);
    std::optional<int64_t> minSize;
    for (AffineExpr expr : sizeExprs) {
      auto cst = dyn_cast<AffineConstantExpr>(expr.replaceSymbols(vscaleExpr));
      if (!cst) {
        return false;
      }
      minSize = std::min(minSize.value_or(cst.getValue()), cst.getValue());
    }
    if (*minSize != vectorSize * (scalable ? vscale : 1)) {
      return false;
    }
  }
  return true;
}

/// Returns true if the size of loop `dim` of `linalgOp` provably equals the
/// vector size `vectorSize` (times vscale if `scalable`). Only an exact size
/// counts: an upper bound (e.g. the `affine.min` of a partial tile) does not.
static bool
isLoopSizeEqualToVectorSize(linalg::LinalgOp linalgOp, unsigned dim,
                            int64_t vectorSize, bool scalable,
                            std::optional<vector::VscaleRange> vscaleRange) {
  // Without a vscale range, only constant sizes can be proven.
  if (!vscaleRange && scalable) {
    return false;
  }
  // The sizes are checked for every vscale in the range; bound that work.
  if (vscaleRange && vscaleRange->vscaleMax - vscaleRange->vscaleMin > 64) {
    return false;
  }
  SmallVector<std::pair<Value, unsigned>> operandDimPairs;
  linalgOp.mapIterationSpaceDimToAllOperandDims(dim, operandDimPairs);
  for (auto [operand, operandDim] : operandDimPairs) {
    std::optional<OpFoldResult> size = getOperandDimSize(operand, operandDim);
    if (size &&
        isSizeEqualToVectorSize(*size, vectorSize, scalable, vscaleRange)) {
      return true;
    }
  }
  return false;
}

/// Returns true if every dynamic loop size of `linalgOp` provably equals the
/// corresponding (possibly scalable) vector size, i.e. masking the op is not
/// needed for its dynamic dims.
static bool dynamicLoopSizesMatchVectorSizes(linalg::LinalgOp linalgOp,
                                             ArrayRef<int64_t> vectorSizes,
                                             ArrayRef<bool> scalableVecDims) {
  SmallVector<int64_t> staticLoopRanges = linalgOp.getStaticLoopRanges();
  if (vectorSizes.size() != staticLoopRanges.size() ||
      scalableVecDims.size() != staticLoopRanges.size()) {
    return false;
  }
  std::optional<vector::VscaleRange> vscaleRange =
      getVscaleRange(IREE::HAL::ExecutableTargetAttr::lookup(linalgOp));
  for (auto [dim, staticSize] : llvm::enumerate(staticLoopRanges)) {
    if (ShapedType::isStatic(staticSize)) {
      continue;
    }
    if (!isLoopSizeEqualToVectorSize(linalgOp, dim, vectorSizes[dim],
                                     scalableVecDims[dim], vscaleRange)) {
      LDBG() << "Dynamic loop " << dim
             << " is not proven to match its vector size: " << *linalgOp;
      return false;
    }
  }
  return true;
}

/// Returns true if the body of `linalgOp` converts the input block argument
/// `blockArg` to `accType` with a widening extension that a `vector.contract`
/// on the input type performs implicitly: `arith.extf` for floats, and
/// `arith.extsi` for integers (`vector.contract` sign-extends integer
/// operands).
static bool isImplicitContractExtension(BlockArgument blockArg, Type accType) {
  if (!blockArg.hasOneUse()) {
    return false;
  }
  Operation *user = *blockArg.getUsers().begin();
  if (!isa<arith::ExtFOp, arith::ExtSIOp>(user)) {
    return false;
  }
  return user->getResult(0).getType() == accType;
}

/// Returns true if the (batch_)mmt4d `linalgOp` can be vectorized directly to a
/// `vector.contract` on its input element types (e.g. bf16 x bf16 -> f32 or
/// i8 x i8 -> i32), i.e. without materializing the operand extensions of its
/// body. The contraction then stays on the input types, and lowering patterns
/// can map it to target instructions that consume them directly (e.g. Arm
/// i8mm/bf16 MMLA, or the opt-in AArch64 vector contract custom kernels). When
/// a target has no such instruction, the vector lowering introduces the
/// extensions. Requirements:
///   - LHS and RHS have the same element type: the `vector.contract` verifier
///     requires it. Mixed inputs (e.g. i8 x i4) keep the explicit extensions
///     of the default path, which give both operands the accumulator type.
///   - The body widens both inputs to the accumulator type with
///     `arith.extf`/`arith.extsi`, the extension a `vector.contract` performs
///     implicitly. Other conversions (e.g. `arith.truncf` for an f32 x f32 ->
///     f16 op, or `arith.sitofp`) must stay explicit, and ops whose inputs
///     already have the accumulator type have no extension to drop.
///   - At most one reduction loop has a vector size other than 1. LLVMCPU
///     lowers a contraction with different input and accumulator types only in
///     its matmat/matvec forms, which have a single reduction dim.
static bool canVectorizeToWideningContraction(linalg::LinalgOp linalgOp,
                                              ArrayRef<int64_t> vectorSizes) {
  Type lhsElemType =
      getElementTypeOrSelf(linalgOp.getDpsInputOperand(0)->get());
  Type rhsElemType =
      getElementTypeOrSelf(linalgOp.getDpsInputOperand(1)->get());
  Type accElemType = getElementTypeOrSelf(linalgOp.getDpsInitOperand(0)->get());
  if (lhsElemType != rhsElemType || lhsElemType == accElemType) {
    return false;
  }
  Block *body = linalgOp.getBlock();
  if (!isImplicitContractExtension(body->getArgument(0), accElemType) ||
      !isImplicitContractExtension(body->getArgument(1), accElemType)) {
    return false;
  }
  if (!vectorSizes.empty() && vectorSizes.size() != linalgOp.getNumLoops()) {
    return false;
  }
  SmallVector<int64_t> loopSizes = vectorSizes.empty()
                                       ? linalgOp.getStaticLoopRanges()
                                       : llvm::to_vector(vectorSizes);
  int64_t numNonUnitReductions = 0;
  for (auto [size, iteratorType] :
       llvm::zip_equal(loopSizes, linalgOp.getIteratorTypesArray())) {
    if (linalg::isReductionIterator(iteratorType) && size != 1) {
      ++numNonUnitReductions;
    }
  }
  return numNonUnitReductions <= 1;
}

/// Returns the options that the linalg vectorization model
/// (`LinalgStructuredOpVectorizationModel` in VectorizableOpInterface.cpp)
/// consumes for `op`: some it forwards to upstream `linalg::vectorize()`,
/// `vectorizeToTransferGather` it handles itself. Some options come from pass
/// options, the others depend on the op and the selected vector sizes.
static DictionaryAttr
getLinalgVectorizeOptions(Operation *op, ArrayRef<int64_t> vectorSizes,
                          ArrayRef<bool> scalableVecDims,
                          bool vectorizeToTransferGather) {
  Builder b(op->getContext());
  SmallVector<NamedAttribute> options;
  options.push_back(b.getNamedAttr("vectorizeNDExtract", b.getBoolAttr(true)));
  if (vectorizeToTransferGather) {
    options.push_back(
        b.getNamedAttr("vectorizeToTransferGather", b.getBoolAttr(true)));
  }
  if (!isa<linalg::Mmt4DOp, linalg::BatchMmt4DOp>(op)) {
    return b.getDictionaryAttr(options);
  }
  auto linalgOp = cast<linalg::LinalgOp>(op);
  // Data-tiled (batch_)mmt4d ops normally do not need masks: packing pads the
  // inner dims to the inner tile sizes, the LLVMCPU lowering config sets the
  // inner vector sizes equal to the inner tiles (see getMmt4dLoweringConfig
  // and adjustVectorSizesForScalableVectorization in KernelDispatch.cpp), and
  // the outer dims are tiled to 1 before vectorization. So the dynamic dims
  // (e.g. scalable inner tiles) equal the vector sizes. The assumption is
  // only made when this is proven for every dynamic dim: a tuned config can
  // still leave a partial tile (e.g. an outer reduction tile of 4 with one
  // remaining K tile), which needs masks.
  if (dynamicLoopSizesMatchVectorSizes(linalgOp, vectorSizes,
                                       scalableVecDims)) {
    options.push_back(
        b.getNamedAttr(kAssumeDynamicDimsMatchVecSizes, b.getBoolAttr(true)));
  }
  // Vectorize to a `vector.contract` on the input types when possible (see
  // canVectorizeToWideningContraction). This is independent of the masking
  // decision above: this path masks the reads and the write unless their
  // sizes are static and equal to the vector sizes (masks that are provably
  // all-true are folded at the end of this pass).
  if (canVectorizeToWideningContraction(linalgOp, vectorSizes)) {
    options.push_back(
        b.getNamedAttr("createNamedContraction", b.getBoolAttr(true)));
  }
  return b.getDictionaryAttr(options);
}

class GenericVectorizationPass final
    : public impl::GenericVectorizationPassBase<GenericVectorizationPass> {
public:
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<tensor::TensorDialect, linalg::LinalgDialect,
                vector::VectorDialect, IREE::VectorExt::IREEVectorExtDialect>();
  }
  void runOnOperation() override;
};

void GenericVectorizationPass::runOnOperation() {
  MLIRContext *context = &getContext();
  mlir::FunctionOpInterface funcOp = getOperation();

  IRRewriter rewriter(context);

  SmallVector<VectorizableOpInterface> candidates;
  funcOp.walk([&](VectorizableOpInterface op) {
    Operation *operation = op.getOperation();
    // Filter out CopyOp based on pass option.
    if (isa<linalg::CopyOp>(operation) && !vectorizeCopies) {
      return;
    }
    // Filter out PadOp/PackOp/UnPackOp when masking is disabled.
    // TODO(hanchung): Enable the vectorization without masking. This is mostly
    // legacy code because it used to not working without masking.
    if (!enableVectorMasking &&
        isa<tensor::PadOp, linalg::PackOp, linalg::UnPackOp>(operation)) {
      return;
    }
    if (!vectorizeMapStore && isa<IREE::LinalgExt::MapStoreOp>(operation)) {
      return;
    }
    candidates.push_back(op);
  });

  // The vector input sizes inference needs to use producers, so we apply
  // vectorization from bottom to top.
  std::reverse(candidates.begin(), candidates.end());
  for (VectorizableOpInterface vectorizableOp : candidates) {
    Operation *op = vectorizableOp.getOperation();
    SmallVector<int64_t> vectorSizes;
    SmallVector<bool> scalableVecDims;
    if (enableVectorMasking) {
      std::optional<SizesAndScalableFlags> vectorSizesAndScalableDims =
          getVectorSizes(op, useConfiguredVectorSizes);
      if (vectorSizesAndScalableDims) {
        std::tie(vectorSizes, scalableVecDims) = *vectorSizesAndScalableDims;
      }
    }

    // Driver-level vector size limit check for linalg ops.
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      // Do not vectorize the op if the vector size is greater than or equal
      // to limit.
      if (enableVectorMasking) {
        if (llvm::product_of(vectorSizes) >= maxVectorSize) {
          continue;
        }
      } else {
        if (failed(isWithinVectorSizeLimit(linalgOp, maxVectorSize))) {
          continue;
        }
      }
    }
    // Pad scalable dims with `false` to match the vector sizes.
    scalableVecDims.resize(vectorSizes.size());

    DictionaryAttr linalgOptions = getLinalgVectorizeOptions(
        op, vectorSizes, scalableVecDims, vectorizeToTransferGather);
    if (!vectorizableOp.isVectorizable(vectorSizes, scalableVecDims,
                                       linalgOptions)) {
      continue;
    }

    FailureOr<SmallVector<Value>> result = vectorizableOp.vectorize(
        rewriter, vectorSizes, scalableVecDims, linalgOptions);
    if (failed(result)) {
      LDBG() << "vectorize() failed after isVectorizable() returned true: "
             << *op;
      continue;
    }
    rewriter.replaceOp(op, *result);
  }

  {
    // Eliminate (all-true) vector masks as early as possible (to avoid missing
    // optimizations/folds). This is particularly beneficial for scalable
    // vectors that use dynamic tensor shapes.
    auto targetAttr =
        iree_compiler::IREE::HAL::ExecutableTargetAttr::lookup(funcOp);
    auto vscaleRange = iree_compiler::getVscaleRange(targetAttr);
    vector::eliminateVectorMasks(rewriter, funcOp, vscaleRange);
  }

  {
    // Canonicalize mask related ops before we lower them.
    RewritePatternSet maskCanonPatterns(funcOp.getContext());
    memref::populateResolveRankedShapedTypeResultDimsPatterns(
        maskCanonPatterns);
    tensor::DimOp::getCanonicalizationPatterns(maskCanonPatterns, context);
    vector::CreateMaskOp::getCanonicalizationPatterns(maskCanonPatterns,
                                                      funcOp.getContext());
    vector::ConstantMaskOp::getCanonicalizationPatterns(maskCanonPatterns,
                                                        funcOp.getContext());
    vector::MaskOp::getCanonicalizationPatterns(maskCanonPatterns,
                                                funcOp.getContext());
    if (failed(applyPatternsGreedily(funcOp, std::move(maskCanonPatterns)))) {
      return signalPassFailure();
    }
  }

  // TODO: Move this down the pipeline once we have the ODM-based masking
  // representation.
  RewritePatternSet vectorizationPatterns(funcOp.getContext());
  if (generateContract) {
    vector::populateVectorTransferPermutationMapLoweringPatterns(
        vectorizationPatterns);
    vector::populateVectorReductionToContractPatterns(vectorizationPatterns);
    vector::populateSinkVectorOpsPatterns(vectorizationPatterns);
  }
  if (foldCastIntoContract) {
    vector::populateFoldArithExtensionPatterns(vectorizationPatterns);
  }
  // Lower vector.mask on transfer ops even without masked vectorization: the
  // TransferWriteOp canonicalizations below can create one
  // (SwapExtractSliceOfTransferWrite masks the write it moves into a smaller
  // slice), and nothing later in the pipeline lowers it.
  vector::populateVectorMaskLoweringPatternsForSideEffectingOps(
      vectorizationPatterns);
  if (enableVectorMasking) {
    vectorizationPatterns.add<linalg::LinalgCopyVTRForwardingPattern,
                              linalg::LinalgCopyVTWForwardingPattern>(
        funcOp.getContext(), /*benefit=*/2);
  }

  if (enableCleanup) {
    vector::TransferReadOp::getCanonicalizationPatterns(vectorizationPatterns,
                                                        funcOp.getContext());
    vector::TransferWriteOp::getCanonicalizationPatterns(vectorizationPatterns,
                                                         funcOp.getContext());
  }
  (void)applyPatternsGreedily(funcOp, std::move(vectorizationPatterns));
}

} // namespace
} // namespace mlir::iree_compiler
