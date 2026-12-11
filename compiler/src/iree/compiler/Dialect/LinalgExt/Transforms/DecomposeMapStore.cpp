// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Passes.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/Utils/Indexing.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-decompose-map-store"

namespace mlir::iree_compiler::IREE::LinalgExt {

#define GEN_PASS_DEF_DECOMPOSEMAPSTOREPASS
#include "iree/compiler/Dialect/LinalgExt/Transforms/Passes.h.inc"

/// Fold a subview op into the output of a map_store op. The offsets of the
/// subview op are folded into the body of the map_store, and each offset is
/// added to the corresponding yielded index. For this pattern to apply, the
/// map_store op must be vectorized and bufferized, and the subview must be
/// non-rank reducing with unit strides. The subview's result also should not
/// be collapsible, because the decomposition will work for collapsible memrefs,
/// and there is no need to fold the subview.
struct FoldSubViewIntoMapStore final : OpRewritePattern<MapStoreOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(MapStoreOp mapStoreOp,
                                PatternRewriter &rewriter) const override {
    if (!mapStoreOp.isVectorized()) {
      return rewriter.notifyMatchFailure(mapStoreOp,
                                         "map_store op is not vectorized");
    }
    if (!mapStoreOp.hasPureBufferSemantics()) {
      return rewriter.notifyMatchFailure(
          mapStoreOp, "map_store op has non-buffer semantics");
    }
    auto subViewOp = mapStoreOp.getOutput().getDefiningOp<memref::SubViewOp>();
    if (!subViewOp) {
      return failure();
    }
    MemRefType subViewType = subViewOp.getType();
    bool isRankReducing =
        subViewOp.getSourceType().getRank() != subViewType.getRank();
    std::optional<llvm::SmallDenseSet<unsigned int>> rankReductionMask =
        computeRankReductionMask(subViewOp.getStaticSizes(),
                                 subViewType.getShape());
    if (isRankReducing && !rankReductionMask.has_value()) {
      return rewriter.notifyMatchFailure(
          subViewOp, "could not compute rank reduction mask");
    }
    SmallVector<OpFoldResult> strides = subViewOp.getMixedStrides();
    if (!areAllConstantIntValue(strides, 1)) {
      return rewriter.notifyMatchFailure(subViewOp,
                                         "subview op has non-unit strides");
    }
    SmallVector<ReassociationIndices> reassociations;
    reassociations.push_back(
        llvm::to_vector(llvm::seq<int64_t>(subViewType.getRank())));
    if (subViewType.getStridesAndOffset().first.back() == 1 &&
        memref::CollapseShapeOp::isGuaranteedCollapsible(subViewType,
                                                         reassociations)) {
      return rewriter.notifyMatchFailure(
          subViewOp, "subview op is non-strided and collapsible");
    }
    auto mapStoreBodyYield = cast<IREE::LinalgExt::YieldOp>(
        mapStoreOp.getTransformationRegion().front().getTerminator());
    rewriter.setInsertionPoint(mapStoreBodyYield);
    SmallVector<Value> newYieldedIndices;
    for (OpFoldResult subViewOffset : subViewOp.getMixedOffsets()) {
      newYieldedIndices.push_back(getValueOrCreateConstantIndexOp(
          rewriter, subViewOp.getLoc(), subViewOffset));
    }
    SmallVector<Value> yieldedIndices = mapStoreBodyYield.getOperands();
    Value yieldedMask = yieldedIndices.pop_back_val();
    size_t rankReducedIdx = 0;
    for (auto [idx, yieldedIdx] : llvm::enumerate(newYieldedIndices)) {
      if (isRankReducing && rankReductionMask->contains(idx)) {
        continue;
      }
      yieldedIdx =
          arith::AddIOp::create(rewriter, subViewOp.getLoc(), yieldedIdx,
                                yieldedIndices[rankReducedIdx++]);
    }
    SmallVector<Value> newYieldedValues(newYieldedIndices);
    newYieldedValues.push_back(yieldedMask);
    rewriter.modifyOpInPlace(mapStoreBodyYield, [&]() {
      mapStoreBodyYield.getOperandsMutable().assign(newYieldedValues);
    });
    Value subViewSource = subViewOp.getSource();
    rewriter.modifyOpInPlace(subViewOp, [&]() {
      mapStoreOp.getOutputMutable().assign(subViewSource);
    });
    return success();
  }
};

/// Flatten the output buffer, and populate `strides` with the strides of the
/// flattened buffer if needed. If the buffer is collapsible, then the strides
/// will remain empty. Otherwise, the strides from the original buffer will be
/// added to the `strides` list.
static Value createFlatOutputBuffer(RewriterBase &rewriter, Location loc,
                                    Value outputBuffer,
                                    ArrayRef<OpFoldResult> sizes,
                                    SmallVectorImpl<Value> &strides) {
  auto outputBufferType = cast<MemRefType>(outputBuffer.getType());
  SmallVector<ReassociationIndices> reassociations;
  reassociations.push_back(
      llvm::to_vector(llvm::seq<int64_t>(outputBufferType.getRank())));
  if (memref::CollapseShapeOp::isGuaranteedCollapsible(outputBufferType,
                                                       reassociations)) {
    return memref::CollapseShapeOp::create(rewriter, loc, outputBuffer,
                                           reassociations);
  }
  auto stridedMetadataOp =
      memref::ExtractStridedMetadataOp::create(rewriter, loc, outputBuffer);
  strides.append(stridedMetadataOp.getStrides().begin(),
                 stridedMetadataOp.getStrides().end());
  Value offset = stridedMetadataOp.getOffset();
  // The flat indices are computed with the output's strides, so the flat view
  // must cover the physical span of the output, 1 + sum((size_i - 1) *
  // stride_i) elements, not just the number of elements. An empty output has
  // no valid indices, so its span is clamped to be non-negative.
  SmallVector<int64_t> staticStrides =
      outputBufferType.getStridesAndOffset().first;
  AffineExpr spanExpr = rewriter.getAffineConstantExpr(1);
  SmallVector<OpFoldResult> spanOperands;
  for (auto [size, staticStride, dynamicStride] :
       llvm::zip_equal(sizes, staticStrides, stridedMetadataOp.getStrides())) {
    OpFoldResult stride = ShapedType::isDynamic(staticStride)
                              ? OpFoldResult(dynamicStride)
                              : rewriter.getIndexAttr(staticStride);
    AffineExpr sizeExpr = rewriter.getAffineSymbolExpr(spanOperands.size());
    AffineExpr strideExpr =
        rewriter.getAffineSymbolExpr(spanOperands.size() + 1);
    spanExpr = spanExpr + (sizeExpr - 1) * strideExpr;
    spanOperands.push_back(size);
    spanOperands.push_back(stride);
  }
  OpFoldResult span = affine::makeComposedFoldedAffineApply(
      rewriter, loc, AffineMap::get(0, spanOperands.size(), spanExpr),
      spanOperands);
  AffineExpr s0 = rewriter.getAffineSymbolExpr(0);
  OpFoldResult collapsedSize = affine::makeComposedFoldedAffineMax(
      rewriter, loc,
      AffineMap::get(0, 1, {s0, rewriter.getAffineConstantExpr(0)},
                     rewriter.getContext()),
      {span});
  SmallVector<OpFoldResult> collapsedShape = {collapsedSize};
  SmallVector<OpFoldResult> collapsedStrides = {rewriter.getIndexAttr(1)};
  // The offset from the metadata is relative to the base buffer, so
  // reinterpret the base buffer rather than `outputBuffer`. Note that upstream
  // canonicalization (`ReinterpretCastOpExtractStridedMetadataFolder`) folds
  // `reinterpret_cast(extract_strided_metadata(x).base)` back into
  // `reinterpret_cast(x)`. With the LLVMCPU HAL ABI that is wrong for a
  // `hal.interface.binding.subspan` with a non-zero byte offset, whose lowered
  // pointer already includes the offset, so the offset would be applied
  // twice. LLVMCPU pipelines therefore resolve the `extract_strided_metadata`
  // (with `iree-codegen-expand-strided-metadata`) before running a
  // canonicalizer, and this pass does not run any greedy rewrite after the
  // decomposition.
  return memref::ReinterpretCastOp::create(
      rewriter, loc, stridedMetadataOp.getBaseBuffer(), offset, collapsedShape,
      collapsedStrides);
}

/// Result of performIndexAndMaskVectorization containing the vectorized
/// index computation, mask, and the flattened output buffer.
struct VectorizationResult {
  /// The vectorized linear indices for scatter destinations.
  Value indexVector;
  /// The vectorized mask values for conditional stores.
  Value maskVector;
  /// The flattened 1D output buffer.
  Value flatOutputBuffer;
};

/// Vectorize the index computation and mask evaluation for a `map_store` op.
/// This creates a `linalg.generic` op that computes linearized output indices
/// and mask values for all elements of the input vector, then vectorizes it
/// to produce vector operations. Returns the computed index vector, mask
/// vector, and flattened output buffer. If `disregardInnerDimension` is true,
/// the innermost dimension is treated as size 1 for vectorization. This is used
/// by `decomposeToLoadStore` to decompose the `map_store` op into a sequence
/// of `vector.extract` and `vector.store` operations.
static FailureOr<VectorizationResult>
performIndexAndMaskVectorization(MapStoreOp mapStoreOp, RewriterBase &rewriter,
                                 bool disregardInnerDimension = false) {
  Location loc = mapStoreOp.getLoc();
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(mapStoreOp);
  SmallVector<OpFoldResult> outputSizes =
      memref::getMixedSizes(rewriter, loc, mapStoreOp.getOutput());
  SmallVector<Value> strides;
  Value flatOutputBuffer = createFlatOutputBuffer(
      rewriter, loc, mapStoreOp.getOutput(), outputSizes, strides);
  auto inputType = cast<VectorType>(mapStoreOp.getInputType());
  auto bodyBuilder = [&](OpBuilder &b, Location nestedLoc, ValueRange args) {
    auto inlineBodyBuilder = [&](OpBuilder inlineBuilder, Location inlineLoc,
                                 ArrayRef<Value> yieldedValues) {
      SmallVector<Value> outputIndices(yieldedValues);
      Value mask = outputIndices.pop_back_val();
      Value linearIdx;
      // If strides are empty, this means that the memref layout was contiguous,
      // so we can simply linearize the indices based on the shape. Otherwise,
      // use the strides to compute the linear index.
      if (strides.empty()) {
        linearIdx = affine::AffineLinearizeIndexOp::create(
            inlineBuilder, inlineLoc, outputIndices, outputSizes,
            /*disjoint=*/true);
      } else {
        linearIdx = arith::ConstantIndexOp::create(inlineBuilder, inlineLoc, 0);
        for (auto [outputIdx, stride] :
             llvm::zip_equal(outputIndices, strides)) {
          Value stridedOutputIdx = arith::MulIOp::create(
              inlineBuilder, inlineLoc, outputIdx, stride);
          linearIdx = arith::AddIOp::create(inlineBuilder, inlineLoc, linearIdx,
                                            stridedOutputIdx);
        }
      }
      linalg::YieldOp::create(inlineBuilder, inlineLoc,
                              ValueRange{linearIdx, mask});
    };
    SmallVector<Value> indices = llvm::map_to_vector(
        llvm::seq<int64_t>(inputType.getRank()), [&](int64_t dim) -> Value {
          return linalg::IndexOp::create(b, nestedLoc, b.getIndexType(), dim);
        });
    mapStoreOp.inlineMapStoreBody(b, nestedLoc, indices, inlineBodyBuilder);
  };
  SmallVector<int64_t> shape(inputType.getShape());
  SmallVector<bool> scalableDims(inputType.getScalableDims());
  if (disregardInnerDimension) {
    shape.back() = 1;
    scalableDims.back() = false;
  }
  // A scalable dim `[n]` of the input becomes an `n * vscale` sized dim of the
  // index and mask tensors, which are vectorized with the matching scalable
  // vector sizes below.
  SmallVector<int64_t> tensorShape(shape);
  SmallVector<Value> dynamicSizes;
  Value vscale;
  for (auto [i, isScalable] : llvm::enumerate(scalableDims)) {
    if (!isScalable) {
      continue;
    }
    if (!vscale) {
      vscale = vector::VectorScaleOp::create(rewriter, loc);
    }
    tensorShape[i] = ShapedType::kDynamic;
    dynamicSizes.push_back(arith::MulIOp::create(
        rewriter, loc, vscale,
        arith::ConstantIndexOp::create(rewriter, loc, shape[i])));
  }
  auto idxInit = tensor::EmptyOp::create(rewriter, loc, tensorShape,
                                         rewriter.getIndexType(), dynamicSizes);
  auto maskInit = tensor::EmptyOp::create(
      rewriter, loc, tensorShape, rewriter.getIntegerType(1), dynamicSizes);
  SmallVector<AffineMap> maps(
      2, rewriter.getMultiDimIdentityMap(inputType.getRank()));
  SmallVector<utils::IteratorType> iterTypes(inputType.getRank(),
                                             utils::IteratorType::parallel);
  SmallVector<Value> outs = {idxInit.getResult(), maskInit.getResult()};
  auto genericOp =
      linalg::GenericOp::create(rewriter, loc, TypeRange(outs), ValueRange(),
                                outs, maps, iterTypes, bodyBuilder);

  // Lower linearize and delinearize ops before vectorizing, because the
  // vectorizer can't handle them.
  SmallVector<affine::AffineLinearizeIndexOp> linearizeOps(
      genericOp.getBody()->getOps<affine::AffineLinearizeIndexOp>());
  for (auto linearizeOp : linearizeOps) {
    rewriter.setInsertionPoint(linearizeOp);
    if (failed(affine::lowerAffineLinearizeIndexOp(rewriter, linearizeOp))) {
      return rewriter.notifyMatchFailure(
          linearizeOp, "failed to lower affine.linearize_index op");
    }
  }
  SmallVector<affine::AffineDelinearizeIndexOp> delinearizeOps(
      genericOp.getBody()->getOps<affine::AffineDelinearizeIndexOp>());
  for (auto delinearizeOp : delinearizeOps) {
    rewriter.setInsertionPoint(delinearizeOp);
    if (failed(
            affine::lowerAffineDelinearizeIndexOp(rewriter, delinearizeOp))) {
      return rewriter.notifyMatchFailure(
          delinearizeOp, "failed to lower affine.delinearize_index op");
    }
  }

  // With scalable dims, the dynamic sizes of the generic are exactly the
  // scalable vector sizes, so no masking is needed.
  FailureOr<linalg::VectorizationResult> result =
      dynamicSizes.empty()
          ? linalg::vectorize(rewriter, genericOp)
          : linalg::vectorize(rewriter, genericOp, shape, scalableDims,
                              /*vectorizeNDExtract=*/false,
                              /*flatten1DDepthwiseConv=*/false,
                              /*assumeDynamicDimsMatchVecSizes=*/true);
  if (failed(result)) {
    return rewriter.notifyMatchFailure(mapStoreOp,
                                       "failed to generate index vector");
  }

  auto indexWriteOp =
      result->replacements[0].getDefiningOp<vector::TransferWriteOp>();
  auto maskWriteOp =
      result->replacements[1].getDefiningOp<vector::TransferWriteOp>();
  if (!indexWriteOp) {
    return failure();
  }
  Value indexVector = indexWriteOp.getVector();
  Value maskVector = maskWriteOp.getVector();
  // Erase unused tensor ops after vectorizing the linalg.generic.
  rewriter.eraseOp(indexWriteOp);
  rewriter.eraseOp(maskWriteOp);
  rewriter.eraseOp(genericOp);
  return VectorizationResult{indexVector, maskVector, flatOutputBuffer};
}

/// Decompose the `map_store` into a sequence of `vector.extract` and
/// `vector.store` operations.
static LogicalResult decomposeToLoadStore(MapStoreOp mapStoreOp,
                                          RewriterBase &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(mapStoreOp);
  FailureOr<VectorizationResult> vectorizationResult =
      performIndexAndMaskVectorization(mapStoreOp, rewriter,
                                       /*disregardInnerDimension=*/true);
  if (failed(vectorizationResult)) {
    return failure();
  }
  Value indexVector = vectorizationResult->indexVector;
  Value maskVector = vectorizationResult->maskVector;
  Value flatOutputBuffer = vectorizationResult->flatOutputBuffer;

  // Flatten all the index and mask vectors, since the scatter op lowering
  // expects 1D vectors.
  auto inputType = cast<VectorType>(mapStoreOp.getInputType());
  const int64_t flatIndexSize =
      llvm::product_of(inputType.getShape().drop_back());
  const int64_t flatVectorSize = llvm::product_of(inputType.getShape());
  Location loc = mapStoreOp.getLoc();
  auto flatIndexType =
      VectorType::get({flatIndexSize}, rewriter.getIndexType());
  indexVector =
      vector::ShapeCastOp::create(rewriter, loc, flatIndexType, indexVector);
  auto flatMaskType =
      VectorType::get({flatIndexSize}, rewriter.getIntegerType(1));
  maskVector =
      vector::ShapeCastOp::create(rewriter, loc, flatMaskType, maskVector);
  // Only the innermost dim may be scalable, so each stored row is scalable
  // if the input is.
  auto flatInputType = VectorType::get(
      {flatIndexSize, flatVectorSize / flatIndexSize},
      inputType.getElementType(), {false, inputType.getScalableDims().back()});
  Value inputVector = vector::ShapeCastOp::create(rewriter, loc, flatInputType,
                                                  mapStoreOp.getInput());
  for (int64_t i = 0; i < flatIndexSize; ++i) {
    Value index = arith::ConstantIndexOp::create(rewriter, loc, i);
    auto extractMask =
        vector::ExtractOp::create(rewriter, loc, maskVector, index);
    auto extractIndex =
        vector::ExtractOp::create(rewriter, loc, indexVector, index);
    auto extractValue =
        vector::ExtractOp::create(rewriter, loc, inputVector, index);

    // Only store if mask is true.
    auto ifOp = scf::IfOp::create(rewriter, loc, extractMask.getResult(),
                                  /*withElseRegion=*/false);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(ifOp.thenBlock());
    vector::StoreOp::create(rewriter, loc, extractValue.getResult(),
                            flatOutputBuffer, {extractIndex});
  }
  rewriter.eraseOp(mapStoreOp);
  return success();
}

/// Decompose a map_store op into a single `vector.scatter` operation.
///
/// The function uses `performIndexAndMaskVectorization` to compute vectorized
/// indices and masks, then flattens all vectors to 1D and replaces the
/// `map_store` with a single `vector.scatter` operation.
static LogicalResult decomposeToScatter(MapStoreOp mapStoreOp,
                                        RewriterBase &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(mapStoreOp);
  FailureOr<VectorizationResult> vectorizationResult =
      performIndexAndMaskVectorization(mapStoreOp, rewriter,
                                       /*disregardInnerDimension=*/false);
  if (failed(vectorizationResult)) {
    return failure();
  }
  Value indexVector = vectorizationResult->indexVector;
  Value maskVector = vectorizationResult->maskVector;
  Value flatOutputBuffer = vectorizationResult->flatOutputBuffer;

  // Flatten all the vectors, since the scatter op lowering expects 1D vectors.
  // Only the innermost dim may be scalable, so e.g. `8x[8]` flattens to
  // `[64]`.
  auto inputType = cast<VectorType>(mapStoreOp.getInputType());
  const int64_t flatVectorSize = llvm::product_of(inputType.getShape());
  const bool isScalable = inputType.isScalable();
  Location loc = mapStoreOp.getLoc();
  auto flatIndexType =
      VectorType::get({flatVectorSize}, rewriter.getIndexType(), {isScalable});
  indexVector =
      vector::ShapeCastOp::create(rewriter, loc, flatIndexType, indexVector);
  auto flatMaskType = VectorType::get({flatVectorSize},
                                      rewriter.getIntegerType(1), {isScalable});
  maskVector =
      vector::ShapeCastOp::create(rewriter, loc, flatMaskType, maskVector);
  auto flatInputType = VectorType::get(
      {flatVectorSize}, inputType.getElementType(), {isScalable});
  Value inputVector = vector::ShapeCastOp::create(rewriter, loc, flatInputType,
                                                  mapStoreOp.getInput());

  SmallVector<Value> offsets = {
      arith::ConstantIndexOp::create(rewriter, loc, 0)};
  SmallVector<Value> operands = {flatOutputBuffer, offsets[0], indexVector,
                                 maskVector, inputVector};
  rewriter.replaceOpWithNewOp<vector::ScatterOp>(
      mapStoreOp, /*resultTypes=*/TypeRange{}, operands,
      vector::ScatterOp::Properties{});
  return success();
}

/// Decompose an `iree_linalg_ext.map_store` op with vector input and memref
/// output. This is the main dispatch function that analyzes the `map_store`
/// operation and chooses the most appropriate decomposition strategy.
///
/// Decomposition strategies (in order of preference):
/// 1. `decomposeToLoadStore`: Used when the innermost dimension mapping is unit
///    (identity) function from input to output, the mask doesn't depend on
///    the innermost input index, no other output index depends on it, and the
///    innermost output stride is 1, so each input row is stored to contiguous
///    addresses. This vectorizes the index and mask
///    computations and generates a sequence of `vector.extract`
///    and `vector.store` operations.
/// 2. `decomposeToScatter`: The fallback. Used for regular scatter patterns
///    with types that are >= 8 bits. This vectorizes the index and mask
///    computations and generates a single `vector.scatter` operation.
static LogicalResult decomposeMapStore(MapStoreOp mapStoreOp,
                                       RewriterBase &rewriter) {
  // Both strategies flatten the input vector, which needs all scalable dims
  // to be innermost.
  auto inputType = cast<VectorType>(mapStoreOp.getInputType());
  if (llvm::is_contained(inputType.getScalableDims().drop_back(), true)) {
    return mapStoreOp.emitOpError()
           << "with a scalable input dim that is not the innermost one can't "
              "be decomposed";
  }
  Value innermostInputIdx =
      mapStoreOp.getInputIndex(mapStoreOp.getInputRank() - 1);
  Value innermostOutputIdx =
      mapStoreOp.getOutputIndex(mapStoreOp.getOutputRank() - 1);
  SetVector<Operation *> slice;
  getForwardSlice(innermostInputIdx, &slice);
  Operation *maskOp = mapStoreOp.getMask().getDefiningOp();
  const bool isMaskForwardSlice = maskOp && slice.contains(maskOp);
  const bool isUnitFunctionOfInnermostInputIdx =
      isUnitFunctionOf(innermostOutputIdx, innermostInputIdx);
  // The row stores write each input row contiguously, so advancing the
  // innermost input index must advance the physical output address by exactly
  // one element: no other output index may depend on it, and the innermost
  // output stride must be 1.
  auto dependsOnInnermostInputIdx = [&](Value v) {
    if (v == innermostInputIdx) {
      return true;
    }
    Operation *defOp = v.getDefiningOp();
    return defOp && slice.contains(defOp);
  };
  const bool isOuterOutputIdxIndependent = llvm::none_of(
      llvm::seq<int64_t>(mapStoreOp.getOutputRank() - 1), [&](int64_t dim) {
        return dependsOnInnermostInputIdx(mapStoreOp.getOutputIndex(dim));
      });
  auto outputType = cast<MemRefType>(mapStoreOp.getOutputType());
  SmallVector<int64_t> outputStrides;
  int64_t outputOffset;
  const bool hasUnitInnermostStride =
      succeeded(outputType.getStridesAndOffset(outputStrides, outputOffset)) &&
      !outputStrides.empty() && outputStrides.back() == 1;
  if (!isMaskForwardSlice && isUnitFunctionOfInnermostInputIdx &&
      isOuterOutputIdxIndependent && hasUnitInnermostStride) {
    return decomposeToLoadStore(mapStoreOp, rewriter);
  }
  // In case of a sub-byte map_store that hasn't been decomposed into a
  // sequence of extract/store ops above, there is a potential non-contiguous
  // copy on the inner dimension that is not a multiple of a byte size through a
  // stride or mask and the map_store can't be vectorized, so fail.
  const int64_t bitWidth = mapStoreOp.getInputType().getElementTypeBitWidth();
  if (bitWidth < 8) {
    if (!isUnitFunctionOfInnermostInputIdx) {
      return mapStoreOp.emitOpError() << "with an access on a sub-byte type "
                                         "that is not a multiple of the byte "
                                         "size can't be vectorized";
    }
    return mapStoreOp.emitOpError()
           << "map_store on sub-byte type with potentially non "
              "byte aligned transformation";
  }
  // The scatter path broadcasts the index of each outer dim to the input
  // shape. With a scalable innermost dim of base size 1 that is a broadcast
  // such as `vector<8x1xindex>` to `vector<8x[1]xindex>`, which the vector
  // canonicalizations turn into an invalid shape_cast.
  if (inputType.getRank() > 1 && inputType.getScalableDims().back() &&
      inputType.getShape().back() == 1) {
    return mapStoreOp.emitOpError()
           << "with a multi-dimensional input whose scalable innermost dim "
              "has base size 1 can't be decomposed into a scatter";
  }
  return decomposeToScatter(mapStoreOp, rewriter);
}

namespace {
struct DecomposeMapStorePass final
    : impl::DecomposeMapStorePassBase<DecomposeMapStorePass> {
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    mlir::FunctionOpInterface funcOp = getOperation();

    RewritePatternSet patterns(context);
    patterns.add<FoldSubViewIntoMapStore>(context);
    affine::populateSimplifyAffineWithBoundsPatterns(patterns);
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      return signalPassFailure();
    }

    if (testPreprocessingPatterns) {
      return;
    }

    // Decomposition is only supported for map_store ops that are both
    // vectorized and bufferized. Bufferization is a requirement because
    // vector.scatter only takes memref destinations.
    // TODO(#21135): Allow tensor outputs when vector.scatter supports tensor
    // destinations.
    SmallVector<MapStoreOp> candidates;
    funcOp->walk([&](MapStoreOp op) {
      if (isa<VectorType>(op.getInputType()) && op.hasPureBufferSemantics()) {
        candidates.push_back(op);
      }
    });
    // No greedy rewrite may run after the decomposition: see
    // `createFlatOutputBuffer` for why the flattened output buffer must reach
    // strided-metadata resolution unfolded.
    IRRewriter rewriter(context);
    for (auto mapStoreOp : candidates) {
      if (failed(decomposeMapStore(mapStoreOp, rewriter))) {
        return signalPassFailure();
      }
    }
  }
};
} // namespace

} // namespace mlir::iree_compiler::IREE::LinalgExt
