// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLODynamicTopK.h"

#include <algorithm>
#include <limits>

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "stablehlo/conversions/linalg/transforms/MapStablehloToScalarOp.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

static bool hasSupportedDynamicTopKMetadata(mlir::stablehlo::CustomCallOp op) {
  if (op.getHasSideEffect() || !op.getCalledComputations().empty() ||
      !op.getOutputOperandAliases().empty() || !op.hasEmptyBackendConfig() ||
      (op.getOperandLayouts() && !op.getOperandLayouts()->empty()) ||
      (op.getResultLayouts() && !op.getResultLayouts()->empty()) ||
      (op.getResultTilings() && !op.getResultTilings()->empty())) {
    return false;
  }
  for (NamedAttribute attr : op->getDiscardableAttrs()) {
    if (attr.getName() != "is_stable" || !isa<BoolAttr>(attr.getValue())) {
      return false;
    }
  }
  switch (op.getApiVersion()) {
  case mlir::stablehlo::CustomCallApiVersion::API_VERSION_UNSPECIFIED:
  case mlir::stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL:
  case mlir::stablehlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING:
  case mlir::stablehlo::CustomCallApiVersion::
      API_VERSION_STATUS_RETURNING_UNIFIED:
  case mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI:
    return true;
  }
  return false;
}

struct DynamicTopKPlan {
  RankedTensorType inputType;
  RankedTensorType valuesType;
  RankedTensorType indicesType;
  RankedTensorType valuesStorageType;
};

static bool areCompatibleDimensions(int64_t lhs, int64_t rhs) {
  return ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs) || lhs == rhs;
}

static bool hasCompatibleTopKShapes(RankedTensorType input,
                                    RankedTensorType values,
                                    RankedTensorType indices) {
  for (int64_t dim = 0; dim < input.getRank(); ++dim) {
    if (!areCompatibleDimensions(values.getDimSize(dim),
                                 indices.getDimSize(dim))) {
      return false;
    }
    if (dim + 1 < input.getRank() &&
        (!areCompatibleDimensions(input.getDimSize(dim),
                                  values.getDimSize(dim)) ||
         !areCompatibleDimensions(input.getDimSize(dim),
                                  indices.getDimSize(dim)))) {
      return false;
    }
  }
  return true;
}

static FailureOr<DynamicTopKPlan>
matchDynamicTopK(mlir::stablehlo::CustomCallOp op) {
  if (op.getNumOperands() != 2 || op.getNumResults() != 2 ||
      !hasSupportedDynamicTopKMetadata(op)) {
    return failure();
  }
  auto input = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
  auto k = dyn_cast<RankedTensorType>(op.getOperand(1).getType());
  auto values = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  auto indices = dyn_cast<RankedTensorType>(op.getResult(1).getType());
  if (!input || !k || !values || !indices || input.getRank() < 1 ||
      k.getRank() != 0 || values.getRank() != input.getRank() ||
      indices.getRank() != input.getRank() || input.getEncoding() ||
      k.getEncoding() || values.getEncoding() || indices.getEncoding()) {
    return failure();
  }
  Type elementType = input.getElementType();
  if (!isa<FloatType, IntegerType>(elementType) ||
      values.getElementType() != elementType ||
      (!k.getElementType().isSignlessInteger(32) &&
       !k.getElementType().isSignlessInteger(64)) ||
      !indices.getElementType().isSignlessInteger(32) ||
      !hasCompatibleTopKShapes(input, values, indices)) {
    return failure();
  }
  // Arithmetic operations and LinalgExt use signless storage. Preserve the
  // original type separately to select signed versus unsigned comparisons.
  Type storageType = elementType;
  if (auto integerType = dyn_cast<IntegerType>(elementType)) {
    // Use portable i32 computation for narrow payloads. Storage promotion
    // otherwise changes tensors without adapting the LinalgExt region, and
    // baseline SPIR-V cannot emulate unsigned comparisons on narrower values.
    storageType = IntegerType::get(op.getContext(),
                                   std::max(32u, integerType.getWidth()));
  }
  return DynamicTopKPlan{input, values, indices,
                         cast<RankedTensorType>(values.clone(storageType))};
}

static SmallVector<Value>
buildDynamicTopKInitialValues(PatternRewriter &rewriter, Location loc,
                              ArrayRef<OpFoldResult> sizes, Type elementType,
                              Type sliceElementType) {
  auto integerElementType = dyn_cast<IntegerType>(elementType);
  bool unsignedValues = integerElementType && integerElementType.isUnsigned();
  // The least value and largest index let even a minimum-valued input
  // replace a sentinel; LinalgExt breaks equivalent-value ties by index.
  TypedAttr leastAttr;
  if (auto floatType = dyn_cast<FloatType>(elementType)) {
    // All-ones bits are the most negative NaN, the least in total order.
    leastAttr = rewriter.getFloatAttr(
        floatType, APFloat(floatType.getFloatSemantics(),
                           APInt::getAllOnes(floatType.getWidth())));
  } else if (unsignedValues || integerElementType.getWidth() == 1) {
    leastAttr = rewriter.getIntegerAttr(sliceElementType, 0);
  } else {
    leastAttr = rewriter.getIntegerAttr(
        sliceElementType,
        APInt::getSignedMinValue(integerElementType.getWidth())
            .sext(cast<IntegerType>(sliceElementType).getWidth()));
  }
  Value least = arith::ConstantOp::create(rewriter, loc, leastAttr);
  Value lastIndex = arith::ConstantIntOp::create(
      rewriter, loc, std::numeric_limits<int32_t>::max(), 32);
  Value values =
      linalg::FillOp::create(
          rewriter, loc, least,
          tensor::EmptyOp::create(rewriter, loc, sizes, sliceElementType)
              .getResult())
          .result();
  Value indices =
      linalg::FillOp::create(
          rewriter, loc, lastIndex,
          tensor::EmptyOp::create(rewriter, loc, sizes, rewriter.getI32Type())
              .getResult())
          .result();
  return {values, indices};
}

static void buildDynamicTopKComparison(IREE::LinalgExt::TopkOp topk,
                                       Type elementType,
                                       PatternRewriter &rewriter) {
  Location loc = topk.getLoc();
  Type sliceElementType = getElementTypeOrSelf(topk.getValues());
  OpBuilder::InsertionGuard insertionGuard(rewriter);
  Block *comparator = rewriter.createBlock(
      &topk.getRegion(), {}, {sliceElementType, sliceElementType}, {loc, loc});
  mlir::stablehlo::ComparisonType compareType =
      isa<FloatType>(elementType) ? mlir::stablehlo::ComparisonType::TOTALORDER
                                  : mlir::stablehlo::ComparisonType::NOTYPE;
  mlir::stablehlo::CompareOp::Properties properties;
  properties.comparison_direction =
      mlir::stablehlo::ComparisonDirectionAttr::get(
          rewriter.getContext(), mlir::stablehlo::ComparisonDirection::GT);
  properties.compare_type = mlir::stablehlo::ComparisonTypeAttr::get(
      rewriter.getContext(), compareType);
  mlir::stablehlo::CompareOp::Adaptor adaptor(comparator->getArguments(),
                                              /*attrs=*/nullptr, properties);
  // The original element type keeps unsigned and i1 compares unsigned.
  Value greater = mlir::stablehlo::StablehloOpToStdScalarOp::mapOpOfType<
      mlir::stablehlo::CompareOp>(loc, rewriter.getI1Type(),
                                  {elementType, elementType}, adaptor,
                                  &rewriter);
  IREE::LinalgExt::YieldOp::create(rewriter, loc, greater);
}

// Lower runtime-k selection directly to LinalgExt instead of sorting all N
// elements and slicing. For example, input [5, 5, 3] with k=2 produces values
// [5, 5] and indices [0, 1], retaining the stable order of equal inputs.
static LogicalResult rewriteDynamicTopK(mlir::stablehlo::CustomCallOp op,
                                        PatternRewriter &rewriter) {
  auto plan = matchDynamicTopK(op);
  if (failed(plan)) {
    return rewriter.notifyMatchFailure(op, "unsupported dynamic_top_k schema");
  }
  Location loc = op.getLoc();
  Value k = tensor::ExtractOp::create(rewriter, loc, op.getOperand(1));
  if (k.getType().isInteger(32)) {
    k = arith::ExtSIOp::create(rewriter, loc, rewriter.getI64Type(), k);
  }
  Value kIndex =
      arith::IndexCastOp::create(rewriter, loc, rewriter.getIndexType(), k);
  Type elementType = plan->inputType.getElementType();
  Type storageType = plan->valuesStorageType.getElementType();
  bool needsWidening =
      elementType.getIntOrFloatBitWidth() < storageType.getIntOrFloatBitWidth();
  Value input = op.getOperand(0);
  if (needsWidening) {
    input = mlir::stablehlo::ConvertOp::create(
        rewriter, loc, plan->inputType.clone(storageType), input);
  } else if (elementType != storageType) {
    input = mlir::stablehlo::BitcastConvertOp::create(
        rewriter, loc, plan->inputType.clone(storageType), input);
  }
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, input);
  sizes.back() = kIndex;
  auto initialValues = buildDynamicTopKInitialValues(rewriter, loc, sizes,
                                                     elementType, storageType);
  auto topk = IREE::LinalgExt::TopkOp::create(
      rewriter, loc,
      TypeRange{initialValues[0].getType(), initialValues[1].getType()}, input,
      /*indices=*/Value(), initialValues[0], initialValues[1],
      plan->inputType.getRank() - 1);
  buildDynamicTopKComparison(topk, elementType, rewriter);
  Value values = tensor::CastOp::create(rewriter, loc, plan->valuesStorageType,
                                        topk.getResult(0));
  if (needsWidening) {
    values = mlir::stablehlo::ConvertOp::create(rewriter, loc, plan->valuesType,
                                                values);
  } else if (elementType != storageType) {
    values = mlir::stablehlo::BitcastConvertOp::create(
        rewriter, loc, plan->valuesType, values);
  }
  Value indices = tensor::CastOp::create(rewriter, loc, plan->indicesType,
                                         topk.getResult(1));
  rewriter.replaceOp(op, ValueRange{values, indices});
  return success();
}

} // namespace

LogicalResult populateDynamicTopKTargetRegistry(TargetRegistry &registry) {
  return registry.addCustomCall(
      "stablehlo.dynamic_top_k", rewriteDynamicTopK,
      [](DialectRegistry &dialects) {
        dialects.insert<
            arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect,
            mlir::stablehlo::StablehloDialect,
            IREE::LinalgExt::IREELinalgExtDialect, IREE::Util::UtilDialect>();
      });
}

} // namespace mlir::iree_compiler::stablehlo
