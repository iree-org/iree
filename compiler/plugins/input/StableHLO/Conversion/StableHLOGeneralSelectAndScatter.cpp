// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOGeneralSelectAndScatter.h"

#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::iree_compiler::stablehlo {

IREE::LinalgExt::GeneralSelectAndScatterOp createGeneralSelectAndScatter(
    OpBuilder &builder, mlir::stablehlo::SelectAndScatterOp op, Value operand,
    Value source, Value init, RankedTensorType resultType) {
  Location loc = op.getLoc();
  SmallVector<Value> dynamicSizes;
  for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
    if (resultType.isDynamicDim(dim)) {
      dynamicSizes.push_back(tensor::DimOp::create(builder, loc, operand, dim));
    }
  }
  Value empty = tensor::EmptyOp::create(builder, loc, resultType, dynamicSizes);
  Value output = linalg::FillOp::create(builder, loc, init, empty).getResult(0);
  int64_t rank = resultType.getRank();
  SmallVector<int64_t> windows(
      op.getWindowDimensions().value_or(ArrayRef<int64_t>{}));
  SmallVector<int64_t> strides(rank, 1), low(rank, 0), high(rank, 0);
  if (op.getWindowStrides() && !op.getWindowStrides()->empty()) {
    strides.assign(op.getWindowStrides()->begin(),
                   op.getWindowStrides()->end());
  }
  if (op.getPadding() && !op.getPaddingAttr().empty()) {
    auto padding = llvm::to_vector(op.getPaddingAttr().getValues<int64_t>());
    for (int64_t dim = 0; dim < rank; ++dim) {
      low[dim] = padding[2 * dim];
      high[dim] = padding[2 * dim + 1];
    }
  }
  auto converted = IREE::LinalgExt::GeneralSelectAndScatterOp::create(
      builder, loc, TypeRange{resultType}, operand, source, output, windows,
      strides, low, high);
  converted->setDiscardableAttrs(op->getDiscardableAttrDictionary());
  return converted;
}

} // namespace mlir::iree_compiler::stablehlo
