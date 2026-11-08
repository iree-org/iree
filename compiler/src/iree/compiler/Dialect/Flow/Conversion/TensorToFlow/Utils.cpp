// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Flow/Conversion/TensorToFlow/Utils.h"

#include "iree/compiler/Dialect/Encoding/Utils/ElementPackingUtils.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"

namespace mlir::iree_compiler::IREE::Flow {

/// Gets the list of non-static values from a list of `OpFoldResult`.
static SmallVector<Value>
getDynamicValues(ArrayRef<OpFoldResult> valueOrAttrList) {
  SmallVector<Value> dynamicDims;
  for (auto valueOrAttr : valueOrAttrList) {
    if (auto value = dyn_cast<Value>(valueOrAttr)) {
      dynamicDims.push_back(value);
    }
  }
  return dynamicDims;
}

/// Get shape of the tensor given the sizes as a list of `OpFoldResult`.
static SmallVector<int64_t>
getShapeFromSizes(ArrayRef<OpFoldResult> valueOrAttrList) {
  return llvm::map_to_vector(
      valueOrAttrList, [&](OpFoldResult valueOrAttr) -> int64_t {
        if (auto attr = dyn_cast<Attribute>(valueOrAttr)) {
          return cast<IntegerAttr>(attr).getInt();
        }
        return ShapedType::kDynamic;
      });
}

// This is not a complete heuristic for whether a particular index value
// depends on something expected to require a host-device sync to use, but
// works for most inputs we can expect today.
static bool producedByValueExtract(OpFoldResult index) {
  Value indexVal = dyn_cast<Value>(index);
  if (!indexVal) {
    return false;
  }

  BackwardSliceOptions options;
  bool hasExtract = false;
  options.inclusive = false;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) {
    if (isa<tensor::ExtractOp, TensorLoadOp>(op)) {
      hasExtract = true;
      return false;
    }
    return true;
  };

  // Get the backward slice of the index.
  SetVector<Operation *> backwardSlice;
  [[maybe_unused]] LogicalResult result =
      getBackwardSlice(indexVal, &backwardSlice, options);
  assert(result.succeeded());
  return hasExtract;
}

bool isOffsetSizeAndStrideStructurallyMappableToFlow(
    ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes,
    ArrayRef<OpFoldResult> strides, ArrayRef<int64_t> baseShape) {
  if (offsets.size() != baseShape.size()) {
    // Unhandled rank-reducing case.
    return false;
  }
  auto getVal = [](OpFoldResult valueOrAttr, int64_t dynamicVal) -> int64_t {
    auto attr = dyn_cast<Attribute>(valueOrAttr);
    return attr ? cast<IntegerAttr>(attr).getInt() : dynamicVal;
  };
  /// To ensure contiguity, start from the least significant dimension. As long
  /// as the inner slices are "full slices", the current slice can be any offset
  /// and size. If the inner slices are not "full slices", the current slice
  /// must be of size 1. All strides must be one.

  bool fullSlices = true;
  for (size_t dim = offsets.size(); dim > 0; dim--) {
    OpFoldResult offset = offsets[dim - 1];
    OpFoldResult size = sizes[dim - 1];
    OpFoldResult stride = strides[dim - 1];

    int64_t staticOffset = getVal(offset, ShapedType::kDynamic);
    int64_t staticSize = getVal(size, ShapedType::kDynamic);
    int64_t staticStride = getVal(stride, ShapedType::kDynamic);

    if (staticStride != 1) {
      return false;
    }

    if (fullSlices == false) {
      if (staticSize != 1) {
        return false;
      }
    } else {
      // TODO: Use ValueBoundsAnalysis to check whether two dynamic values
      // are equal.
      if (!(staticOffset == 0 && ShapedType::isStatic(staticSize) &&
            ShapedType::isStatic(baseShape[dim - 1]) &&
            staticSize == baseShape[dim - 1])) {
        fullSlices = false;
      }
    }
  }
  return true;
}

bool isOffsetSizeAndStrideMappableToFlow(ArrayRef<OpFoldResult> offsets,
                                         ArrayRef<OpFoldResult> sizes,
                                         ArrayRef<OpFoldResult> strides,
                                         ArrayRef<int64_t> baseShape) {
  if (!isOffsetSizeAndStrideStructurallyMappableToFlow(offsets, sizes, strides,
                                                       baseShape)) {
    return false;
  }

  // The offsets and sizes don't have to be static for all dimensions. When
  // `fullSlices` is true, the offset and sizes can be dynamic. But in some
  // cases, the dynamic offset/size value is obtained by computing from another
  // tensor which lives on the device. To avoid host-round tripping try to infer
  // when a value is extracted from a tensor.
  for (auto [offset, size, stride] : llvm::zip_equal(offsets, sizes, strides)) {
    if (producedByValueExtract(offset) || producedByValueExtract(size) ||
        producedByValueExtract(stride)) {
      return false;
    }
  }
  return true;
}

/// Returns true unless `type` packs sub-byte elements and the slice may start
/// or end inside a byte; host copies move whole bytes only.
static bool isByteAlignedSubByteSlice(RankedTensorType type,
                                      ArrayRef<OpFoldResult> offsets,
                                      ArrayRef<OpFoldResult> sizes) {
  if (!needToPackSubByteElements(type)) {
    return true;
  }
  if (type.getRank() == 0) {
    return false;
  }
  int64_t elementsPerByte = 8 / type.getElementTypeBitWidth();
  auto isWholeBytes = [&](OpFoldResult value) {
    std::optional<int64_t> constant = getConstantIntValue(value);
    return constant && *constant % elementsPerByte == 0;
  };
  int64_t rowLength = type.getShape().back();
  return ShapedType::isStatic(rowLength) && rowLength % elementsPerByte == 0 &&
         isWholeBytes(offsets.back()) && isWholeBytes(sizes.back());
}

LogicalResult
convertInsertSliceOpToFlowUpdateOp(RewriterBase &rewriter,
                                   tensor::InsertSliceOp insertOp) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(insertOp);

  if (insertOp->getParentOfType<Flow::DispatchWorkgroupsOp>()) {
    return failure();
  }
  if (!isByteAlignedSubByteSlice(insertOp.getType(), insertOp.getMixedOffsets(),
                                 insertOp.getMixedSizes())) {
    return failure();
  }

  SmallVector<OpFoldResult> offsets = insertOp.getMixedOffsets();
  SmallVector<OpFoldResult> sizes = insertOp.getMixedSizes();
  SmallVector<OpFoldResult> strides = insertOp.getMixedStrides();
  ArrayRef<int64_t> dstShape = insertOp.getType().getShape();
  if (!isOffsetSizeAndStrideMappableToFlow(offsets, sizes, strides, dstShape)) {
    return failure();
  }

  Location loc = insertOp.getLoc();
  auto sourceDynamicDims = getDynamicValues(sizes);
  Value source = insertOp.getSource();
  ShapedType sourceType = insertOp.getSourceType();
  ShapedType destType = insertOp.getType();

  // Handle rank-reduced version.
  if (sourceType.getRank() < destType.getRank()) {
    // Get the un-rank-reduced shape of the source.
    auto unreducedShape = getShapeFromSizes(sizes);
    sourceType =
        RankedTensorType::get(unreducedShape, sourceType.getElementType());
    source = IREE::Flow::TensorReshapeOp::create(rewriter, loc, sourceType,
                                                 source, sourceDynamicDims,
                                                 sourceDynamicDims);
  }

  auto offsetVals = getValueOrCreateConstantIndexOp(rewriter, loc,
                                                    insertOp.getMixedOffsets());
  Value dest = insertOp.getDest();
  auto destDynamicDims = tensor::createDynamicDimValues(rewriter, loc, dest);
  rewriter.replaceOpWithNewOp<TensorUpdateOp>(insertOp, insertOp.getType(),
                                              dest, destDynamicDims, offsetVals,
                                              source, sourceDynamicDims);
  return success();
}

LogicalResult
convertExtractSliceOpToFlowSliceOp(RewriterBase &rewriter,
                                   tensor::ExtractSliceOp sliceOp) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(sliceOp);

  if (sliceOp->getParentOfType<Flow::DispatchWorkgroupsOp>()) {
    return failure();
  }
  if (!isByteAlignedSubByteSlice(sliceOp.getSourceType(),
                                 sliceOp.getMixedOffsets(),
                                 sliceOp.getMixedSizes())) {
    return failure();
  }

  SmallVector<OpFoldResult> offsets = sliceOp.getMixedOffsets();
  SmallVector<OpFoldResult> sizes = sliceOp.getMixedSizes();
  SmallVector<OpFoldResult> strides = sliceOp.getMixedStrides();
  ArrayRef<int64_t> srcShape = sliceOp.getSourceType().getShape();
  if (!isOffsetSizeAndStrideMappableToFlow(offsets, sizes, strides, srcShape)) {
    return failure();
  }

  Location loc = sliceOp.getLoc();

  ShapedType sourceType = sliceOp.getSourceType();
  ShapedType resultType = sliceOp.getType();

  // Handle rank reduced version.
  if (resultType.getRank() < sourceType.getRank()) {
    // Get the un-rank-reduced shape of the result.
    auto unreducedShape = getShapeFromSizes(sizes);
    resultType =
        RankedTensorType::get(unreducedShape, sourceType.getElementType());
  }

  auto offsetVals = getValueOrCreateConstantIndexOp(rewriter, loc, offsets);
  auto sizeVals = getValueOrCreateConstantIndexOp(rewriter, loc, sizes);
  auto sourceDynamicDims =
      tensor::createDynamicDimValues(rewriter, loc, sliceOp.getSource());
  auto resultDynamicDims = getDynamicValues(sizes);
  Value replacement = TensorSliceOp::create(
      rewriter, loc, resultType, sliceOp.getSource(), sourceDynamicDims,
      offsetVals, sizeVals, resultDynamicDims);
  if (resultType.getRank() > sliceOp.getType().getRank()) {
    replacement = IREE::Flow::TensorReshapeOp::create(
        rewriter, loc, sliceOp.getType(), replacement, resultDynamicDims,
        resultDynamicDims);
  }
  rewriter.replaceOp(sliceOp, replacement);
  return success();
}

} // namespace mlir::iree_compiler::IREE::Flow
