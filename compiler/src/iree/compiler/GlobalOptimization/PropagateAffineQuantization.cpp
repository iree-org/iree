// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Transforms.h"
#include "iree/compiler/GlobalOptimization/Passes.h"
#include "iree/compiler/GlobalOptimization/QuantizationUtils.h"
#include "iree/compiler/GlobalOptimization/TransposePropagationPatterns.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::GlobalOptimization {

#define GEN_PASS_DEF_PROPAGATEAFFINEQUANTIZATIONPASS
#include "iree/compiler/GlobalOptimization/Passes.h.inc"

using IREE::LinalgExt::DequantizeAffineOp;
using IREE::LinalgExt::QuantizeAffineOp;

namespace {

/// Bubbles a pad of a dequantized value onto the quantized side.
///
/// The quantized pad uses the dequantize's zero point, which represents real
/// zero through `(zp - zp) * scale`. Moving the pad above the dequantize makes
/// the dequantize the immediate producer of whatever consumed the pad, and
/// pads narrower data on the way. Other users of the dequantize keep reading
/// the original one.
struct BubblePadThroughDequantize : public OpRewritePattern<tensor::PadOp> {
  using OpRewritePattern<tensor::PadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::PadOp padOp,
                                PatternRewriter &rewriter) const override {
    auto dequantizeOp = padOp.getSource().getDefiningOp<DequantizeAffineOp>();
    if (!dequantizeOp) {
      return rewriter.notifyMatchFailure(padOp, "source is not a dequantize");
    }
    // A pad on storage that is not byte-aligned can move values off byte
    // boundaries, which narrow-type codegen does not handle.
    if (dequantizeOp.getInputType().getElementTypeBitWidth() % 8 != 0) {
      return rewriter.notifyMatchFailure(padOp, "storage is not byte-aligned");
    }
    // Only a pad with real zero can move to the quantized side, where the zero
    // point represents it.
    Value padValue = padOp.getConstantPaddingValue();
    if (!padValue || !matchPattern(padValue, m_AnyZeroFloat())) {
      return rewriter.notifyMatchFailure(padOp, "pad value is not a zero "
                                                "constant");
    }

    // The quantized pad must yield a value defined outside its body:
    // tensor.pad tiling (tensor::bubbleUpPadSlice) supports no other padding
    // value, so a zero point that varies per channel, which the pad body would
    // have to read using the channel index, could not be compiled.
    Value zeroPoint = dequantizeOp.getZeroPoint();
    if (zeroPoint && dequantizeOp.getZeroPointMap().getNumResults() != 0) {
      return rewriter.notifyMatchFailure(padOp, "zero point is not per-tensor");
    }
    if (zeroPoint && isa<ShapedType>(zeroPoint.getType()) &&
        !isa<RankedTensorType>(zeroPoint.getType())) {
      return rewriter.notifyMatchFailure(
          padOp, "zero point is neither a scalar nor a 0-d tensor");
    }

    // After the rewrite the dequantize also computes the padded positions, so
    // a scale indexed by a padded dimension would be read past its end. The
    // zero point is per-tensor at this point and cannot be indexed that way.
    AffineMap outputToIteration =
        inversePermutation(dequantizeOp.getOutputMap());
    AffineMap scaleMap = dequantizeOp.getScaleMap().compose(outputToIteration);
    llvm::SmallBitVector paddedDims = padOp.getPaddedDims();
    if (llvm::any_of(paddedDims.set_bits(), [&](unsigned dim) {
          return scaleMap.isFunctionOfDim(dim);
        })) {
      return rewriter.notifyMatchFailure(
          padOp, "a padded dimension indexes the quantization parameters");
    }

    Location loc = padOp.getLoc();
    Type storageType = dequantizeOp.getInputType().getElementType();
    // A symmetric dequantize has an implicit zero point of zero.
    Value quantizedPadValue;
    if (zeroPoint) {
      if (isa<RankedTensorType>(zeroPoint.getType())) {
        zeroPoint = tensor::ExtractOp::create(rewriter, loc, zeroPoint,
                                              /*indices=*/ValueRange{});
      }
      quantizedPadValue =
          convertScalarToDtype(rewriter, loc, zeroPoint, storageType,
                               /*isUnsignedCast=*/dequantizeOp.getZpUnsigned());
    } else {
      quantizedPadValue = arith::ConstantOp::create(
          rewriter, loc, rewriter.getZeroAttr(storageType));
    }

    AffineMap outputToInput =
        dequantizeOp.getInputMap().compose(outputToIteration);
    // Keep any static extents the original pad result has beyond what its
    // source and padding amounts imply.
    auto paddedInputType = RankedTensorType::get(
        applyPermutationMap(outputToInput, padOp.getResultType().getShape()),
        storageType);
    auto paddedInput = tensor::PadOp::create(
        rewriter, loc, paddedInputType, dequantizeOp.getInput(),
        applyPermutationMap<OpFoldResult>(outputToInput,
                                          padOp.getMixedLowPad()),
        applyPermutationMap<OpFoldResult>(outputToInput,
                                          padOp.getMixedHighPad()),
        quantizedPadValue, padOp.getNofold());

    Value init = tensor::EmptyOp::create(
        rewriter, loc,
        applyPermutationMap<OpFoldResult>(
            inversePermutation(outputToInput),
            tensor::getMixedSizes(rewriter, loc, paddedInput)),
        padOp.getResultType().getElementType());
    SmallVector<Value> operands = dequantizeOp->getOperands();
    operands.front() = paddedInput.getResult();
    operands.back() = init;
    Operation *dequantizedPad =
        mlir::clone(rewriter, dequantizeOp, padOp->getResultTypes(), operands);
    rewriter.replaceOp(padOp, dequantizedPad->getResults());
    return success();
  }
};

/// Returns the largest scale of `dequantizeOp` if every scale is a
/// non-negative constant, which makes the dequantize nondecreasing in its
/// input. A scale of -0.0 counts as negative: it maps larger inputs to -0.0,
/// which maximumf orders below +0.0. The overflow check in the caller rejects
/// infinite and NaN scales.
static std::optional<APFloat>
getLargestNonNegativeConstantScale(DequantizeAffineOp dequantizeOp) {
  Attribute scaleAttr;
  if (!matchPattern(dequantizeOp.getScale(), m_Constant(&scaleAttr))) {
    return std::nullopt;
  }
  SmallVector<APFloat> scales;
  if (auto floatScale = dyn_cast<FloatAttr>(scaleAttr)) {
    scales.push_back(floatScale.getValue());
  } else if (auto denseScale = dyn_cast<DenseFPElementsAttr>(scaleAttr)) {
    llvm::append_range(scales, denseScale.getValues<APFloat>());
  }
  std::optional<APFloat> largest;
  for (const APFloat &scale : scales) {
    if (scale.isNegative()) {
      return std::nullopt;
    }
    largest = largest ? llvm::maximum(*largest, scale) : scale;
  }
  return largest;
}

/// Returns true if `value` is a constant -inf or lowest finite value, which
/// frontends use as the identity of a max reduction. The checks construct no
/// value, so they also hold for float types without infinity or sign.
static bool isMaxIdentity(Value value) {
  APFloat constant(0.0f);
  return value && matchPattern(value, m_ConstantFloat(&constant)) &&
         (constant.isNegInfinity() ||
          (constant.isNegative() && constant.isLargest()));
}

/// Returns true if `scale * span` stays finite in the semantics of `scale` and
/// of `resultType`, so no dequantized value with a quantized difference of at
/// most `span` overflows. Float types without infinity or NaN saturate
/// instead, which keeps the dequantize nondecreasing.
static bool isDequantizeFinite(APFloat scale, int64_t span,
                               FloatType resultType) {
  APFloat bound(scale.getSemantics());
  bound.convertFromAPInt(APInt(64, span), /*IsSigned=*/false,
                         APFloat::rmNearestTiesToEven);
  bound.multiply(scale, APFloat::rmNearestTiesToEven);
  // A NaN has no conversion into a float type without NaN.
  if (!bound.isFinite()) {
    return false;
  }
  bool losesInfo;
  bound.convert(resultType.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                &losesInfo);
  return bound.isFinite();
}

/// Sinks a dequantize through a max pooling, so the pooling and its padding run
/// on quantized values:
///
///   max_pool(pad(dequantize(q), -inf), init = -inf)
///     -> dequantize(max_pool(pad(q, smin), init = smin))
///
/// A dequantize with non-negative scales is nondecreasing, so it commutes with
/// max. Where maxnumf may return either of -0.0 and +0.0, the rewrite returns
/// one of the two. The storage minimum `smin` replaces -inf: it is at most
/// every stored value, also one below a declared `quant_min`, so it leaves a
/// maximum unchanged as long as the window covers an element of `q`.
struct SinkDequantizeThroughMaxPool
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern<linalg::GenericOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp poolOp,
                                PatternRewriter &rewriter) const override {
    // inferConvolutionDims can assert on image accesses it cannot classify,
    // so the interface check, which rejects them, runs first.
    if (!linalg::isaConvolutionOpInterface(poolOp)) {
      return rewriter.notifyMatchFailure(poolOp, "not a pooling");
    }
    FailureOr<linalg::ConvolutionDimensions> convDims =
        linalg::inferConvolutionDims(poolOp);
    if (failed(convDims)) {
      return rewriter.notifyMatchFailure(poolOp,
                                         "not an image and a window operand");
    }
    SmallVector<Operation *> combinerOps;
    Value reduced =
        matchReduction(poolOp.getRegionOutputArgs(), 0, combinerOps);
    if (reduced != poolOp.getBody()->getArgument(0) ||
        !isa<arith::MaximumFOp, arith::MaxNumFOp>(combinerOps.front())) {
      return rewriter.notifyMatchFailure(poolOp, "not a max of the image");
    }
    // The dequantize moves to the result, so the result keeps the image rank.
    AffineMap imageMap =
        poolOp.getMatchingIndexingMap(poolOp.getDpsInputOperand(0));
    AffineMap resultMap =
        poolOp.getMatchingIndexingMap(poolOp.getDpsInitOperand(0));
    if (imageMap.getNumResults() != resultMap.getNumResults()) {
      return rewriter.notifyMatchFailure(poolOp,
                                         "image and result ranks differ");
    }
    // Every window must cover an element of `q`. Otherwise the pooling yields
    // its init, which the quantized pooling cannot represent.
    SmallVector<int64_t> loopRanges = poolOp.getStaticLoopRanges();
    SmallVector<utils::IteratorType> iteratorTypes =
        poolOp.getIteratorTypesArray();
    for (auto [loop, iteratorType] : llvm::enumerate(iteratorTypes)) {
      if (iteratorType == utils::IteratorType::reduction &&
          (ShapedType::isDynamic(loopRanges[loop]) || loopRanges[loop] == 0)) {
        return rewriter.notifyMatchFailure(poolOp, "a window may be empty");
      }
    }

    auto fillOp =
        poolOp.getDpsInitOperand(0)->get().getDefiningOp<linalg::FillOp>();
    if (!fillOp || !isMaxIdentity(fillOp.value())) {
      return rewriter.notifyMatchFailure(poolOp, "init is not a max identity");
    }

    Value image = poolOp.getDpsInputOperand(0)->get();
    auto padOp = image.getDefiningOp<tensor::PadOp>();
    if (padOp) {
      if (!isMaxIdentity(padOp.getConstantPaddingValue())) {
        return rewriter.notifyMatchFailure(poolOp,
                                           "pad value is not a max identity");
      }
      // A window of `k` consecutive positions always overlaps a non-empty
      // source when both pad amounts are smaller than `k`. inferConvolutionDims
      // pairs each result loop with the other loop of its image access, which
      // is a window only when it is a reduction.
      ArrayRef<int64_t> sourceShape = padOp.getSourceType().getShape();
      llvm::SmallBitVector paddedDims = padOp.getPaddedDims();
      for (unsigned dim : paddedDims.set_bits()) {
        AffineExpr access = imageMap.getResult(dim);
        auto *window = llvm::find_if(convDims->filterLoop, [&](unsigned loop) {
          return access.isFunctionOfDim(loop);
        });
        if (window == convDims->filterLoop.end() ||
            iteratorTypes[*window] != utils::IteratorType::reduction ||
            convDims->dilations[window - convDims->filterLoop.begin()] != 1) {
          return rewriter.notifyMatchFailure(
              poolOp, "a padded dimension has no unit-dilation window");
        }
        auto isShorterThanWindow = [&](int64_t amount) {
          return !ShapedType::isDynamic(amount) && amount < loopRanges[*window];
        };
        if (ShapedType::isDynamic(sourceShape[dim]) || sourceShape[dim] == 0 ||
            !isShorterThanWindow(padOp.getStaticLow()[dim]) ||
            !isShorterThanWindow(padOp.getStaticHigh()[dim])) {
          return rewriter.notifyMatchFailure(poolOp,
                                             "a window may cover only padding");
        }
      }
      image = padOp.getSource();
    }

    auto dequantizeOp = image.getDefiningOp<DequantizeAffineOp>();
    if (!dequantizeOp) {
      return rewriter.notifyMatchFailure(poolOp, "image is not dequantized");
    }
    // Pooling sub-byte storage would read values off byte boundaries, which
    // narrow-type codegen does not handle, and a pad of a width that is not a
    // power of two, such as i24, has no splat. The storage range provides the
    // pad and init value.
    bool isUnsigned = dequantizeOp.getInputUnsigned();
    unsigned storageWidth =
        dequantizeOp.getInputType().getElementTypeBitWidth();
    std::optional<QuantMinMax> storageRange =
        getStorageRange(storageWidth, isUnsigned);
    if (storageWidth < 8 || !llvm::isPowerOf2_32(storageWidth) ||
        !storageRange) {
      return rewriter.notifyMatchFailure(poolOp, "unsupported storage width");
    }
    if (!dequantizeOp.getInputMap().isIdentity() ||
        !dequantizeOp.getOutputMap().isIdentity()) {
      return rewriter.notifyMatchFailure(poolOp,
                                         "dequantize permutes its input");
    }
    std::optional<APFloat> largestScale =
        getLargestNonNegativeConstantScale(dequantizeOp);
    if (!largestScale) {
      return rewriter.notifyMatchFailure(poolOp,
                                         "a scale is negative or not constant");
    }
    // A dequantized value that overflows rounds to -inf, below the lowest
    // finite identity, or to NaN in a float type without infinity. The zero
    // point may be read with the other signedness, so a quantized difference
    // is at most the unsigned maximum minus the signed minimum.
    int64_t span = static_cast<int64_t>(llvm::maxUIntN(storageWidth)) -
                   llvm::minIntN(storageWidth);
    if (!isDequantizeFinite(*largestScale, span,
                            cast<FloatType>(getElementTypeOrSelf(
                                poolOp.getResult(0).getType())))) {
      return rewriter.notifyMatchFailure(poolOp,
                                         "a dequantized value may overflow");
    }
    // The new dequantize runs over the result with the original quantization
    // parameter maps, so each dimension that indexes a parameter must be the
    // same loop in the image and in the result. The result map of a pooling
    // is a projected permutation, so equal accesses are that loop. The loop
    // must also keep the extent the parameters were verified against, which
    // Linalg only checks when every loop is static.
    auto resultType = cast<ShapedType>(poolOp.getResult(0).getType());
    for (unsigned dim = 0, e = imageMap.getNumResults(); dim < e; ++dim) {
      bool indexesParameters =
          dequantizeOp.getScaleMap().isFunctionOfDim(dim) ||
          (dequantizeOp.getZeroPoint() &&
           dequantizeOp.getZeroPointMap().isFunctionOfDim(dim));
      if (!indexesParameters) {
        continue;
      }
      if (imageMap.getResult(dim) != resultMap.getResult(dim)) {
        return rewriter.notifyMatchFailure(
            poolOp, "a pooled dimension indexes the quantization parameters");
      }
      if (dequantizeOp.getInputType().getDimSize(dim) !=
          resultType.getDimSize(dim)) {
        return rewriter.notifyMatchFailure(
            poolOp, "a quantization parameter dimension changes its extent");
      }
    }

    Location loc = poolOp.getLoc();
    auto storageType =
        cast<IntegerType>(dequantizeOp.getInputType().getElementType());
    Value storageMin = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getIntegerAttr(storageType,
                                APInt(storageWidth, storageRange->min,
                                      /*isSigned=*/!isUnsigned)));
    Value quantizedImage = dequantizeOp.getInput();
    if (padOp) {
      quantizedImage = tensor::PadOp::create(
          rewriter, loc, padOp.getResultType().clone(storageType),
          quantizedImage, padOp.getMixedLowPad(), padOp.getMixedHighPad(),
          storageMin, padOp.getNofold());
    }
    Value realInit = fillOp.output();
    Value quantizedInit =
        linalg::FillOp::create(
            rewriter, loc, storageMin,
            tensor::EmptyOp::create(
                rewriter, loc, tensor::getMixedSizes(rewriter, loc, realInit),
                storageType)
                .getResult())
            .getResult(0);
    auto quantizedPool = linalg::GenericOp::create(
        rewriter, loc, quantizedInit.getType(),
        ValueRange{quantizedImage, poolOp.getDpsInputOperand(1)->get()},
        quantizedInit, poolOp.getIndexingMapsArray(), iteratorTypes,
        [&](OpBuilder &b, Location nestedLoc, ValueRange args) {
          Value max =
              isUnsigned
                  ? arith::MaxUIOp::create(b, nestedLoc, args[2], args[0])
                        .getResult()
                  : arith::MaxSIOp::create(b, nestedLoc, args[2], args[0])
                        .getResult();
          linalg::YieldOp::create(b, nestedLoc, max);
        });

    SmallVector<Value> operands = dequantizeOp->getOperands();
    operands.front() = quantizedPool.getResult(0);
    operands.back() = realInit;
    Operation *dequantizedPool =
        mlir::clone(rewriter, dequantizeOp, poolOp->getResultTypes(), operands);
    rewriter.replaceOp(poolOp, dequantizedPool->getResults());
    return success();
  }
};

/// Allows a collapse_shape feeding quantize or an expand_shape consuming
/// dequantize. Both require a single-use edge so propagation removes the
/// collapse_shape or expand_shape from the real-valued side without adding one
/// for another consumer. Only the quantize's value operand counts: a
/// collapse_shape producing a quantization parameter does not separate the
/// quantize from its real-valued producer.
static bool canPropagateAffineQuantizationReshape(OpOperand *operand) {
  if (auto quantize = dyn_cast<QuantizeAffineOp>(operand->getOwner())) {
    return operand == &quantize.getInputMutable() &&
           operand->get().getDefiningOp<tensor::CollapseShapeOp>() &&
           operand->get().hasOneUse();
  }
  return isa<tensor::ExpandShapeOp>(operand->getOwner()) &&
         operand->get().hasOneUse();
}

static bool isDequantizedOrCollapsedDequantized(Value value) {
  if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
    value = collapse.getSrc();
  }
  return isa_and_nonnull<DequantizeAffineOp>(value.getDefiningOp());
}

/// Allows a consumer of a collapse_shape of a dequantized value to absorb the
/// collapse_shape by expanding its iteration space:
///
/// - A transpose then produces a collapse_shape of a transposed dequantize,
///   whose transpose folds into the dequantize's output map.
/// - A contraction over `(m, n, k)` reading `collapse(dequantize : MxGxL)`
///   becomes a contraction over `(m, n, g, l)` reading the dequantize
///   directly. Its other inputs receive matching expand_shapes, which fold
///   into their own collapse_shapes or propagate through their dequantizes.
///   Every input must be dequantized so the expansion yields a contraction
///   the integer rewrite can match rather than reshaping a real-valued
///   operand.
static bool canExpandOverCollapsedDequantize(OpOperand *operand) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(operand->getOwner());
  if (!linalgOp || !linalgOp.isDpsInput(operand)) {
    return false;
  }
  auto collapse = operand->get().getDefiningOp<tensor::CollapseShapeOp>();
  if (!collapse || !collapse.getSrc().getDefiningOp<DequantizeAffineOp>()) {
    return false;
  }
  if (isa<linalg::TransposeOp>(linalgOp)) {
    return true;
  }
  return linalg::isaContractionOpInterface(linalgOp) &&
         llvm::all_of(linalgOp.getDpsInputs(),
                      isDequantizedOrCollapsedDequantized);
}

/// Restricts transpose rewrites to transposes of dequantized values. The
/// general transpose propagation pass owns every other transpose.
static bool isTransposeOfDequantize(OpOperand *operand) {
  return isa_and_nonnull<DequantizeAffineOp>(operand->get().getDefiningOp());
}

struct PropagateAffineQuantizationPass
    : public impl::PropagateAffineQuantizationPassBase<
          PropagateAffineQuantizationPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    IREE::LinalgExt::populatePropagateAffineQuantizationReshapesPatterns(
        patterns, canPropagateAffineQuantizationReshape);
    // The control function admits only a Linalg operand produced by a
    // collapse_shape, so the pad and consumer expand_shape patterns this also
    // adds never fire.
    linalg::populateFoldReshapeOpsByExpansionPatterns(
        patterns, canExpandOverCollapsedDequantize);
    populateSpecializeGenericTransposePattern(patterns,
                                              isTransposeOfDequantize);
    populateFuseTransposeIntoDequantizePattern(patterns,
                                               isTransposeOfDequantize);
    patterns.add<BubblePadThroughDequantize, SinkDequantizeThroughMaxPool>(
        context);
    // A rewrite only revisits the direct users of the replaced value. A pattern
    // that matches through another op, such as a pooling through its pad, or
    // that needs a single use waits for the next iteration, so a chain takes
    // one iteration per link.
    GreedyRewriteConfig config;
    config.setMaxIterations(GreedyRewriteConfig::kNoLimit);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::GlobalOptimization
