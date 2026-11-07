// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Rewriters.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

static Value buildScalarConstant(Location loc, TypedAttr value,
                                 PatternRewriter &rewriter) {
  auto type = RankedTensorType::get({}, value.getType());
  return mlir::stablehlo::ConstantOp::create(
      rewriter, loc, DenseElementsAttr::get(type, ArrayRef<Attribute>{value}));
}

static Value broadcastScalar(Value scalar, Value shapeCarrier,
                             PatternRewriter &rewriter) {
  auto carrierType = cast<RankedTensorType>(shapeCarrier.getType());
  auto scalarType = cast<RankedTensorType>(scalar.getType());
  auto resultType = carrierType.clone(scalarType.getElementType());
  if (scalarType == resultType) {
    return scalar;
  }
  auto dims = rewriter.getDenseI64ArrayAttr({});
  if (resultType.hasStaticShape()) {
    return mlir::stablehlo::BroadcastInDimOp::create(rewriter, scalar.getLoc(),
                                                     resultType, scalar, dims);
  }
  Value shape = shape::ShapeOfOp::create(
      rewriter, scalar.getLoc(),
      RankedTensorType::get({carrierType.getRank()}, rewriter.getIndexType()),
      shapeCarrier);
  return mlir::stablehlo::DynamicBroadcastInDimOp::create(
      rewriter, scalar.getLoc(), resultType, scalar, shape, dims);
}

static Value buildIntegerConstant(Location loc, int64_t value,
                                  Value shapeCarrier,
                                  PatternRewriter &rewriter) {
  return broadcastScalar(
      buildScalarConstant(loc, rewriter.getI64IntegerAttr(value), rewriter),
      shapeCarrier, rewriter);
}

static Value buildFloatConstant(Location loc, double value, Value shapeCarrier,
                                PatternRewriter &rewriter) {
  auto elementType =
      cast<RankedTensorType>(shapeCarrier.getType()).getElementType();
  return broadcastScalar(
      buildScalarConstant(loc, rewriter.getFloatAttr(elementType, value),
                          rewriter),
      shapeCarrier, rewriter);
}

static quant::UniformQuantizedType getPerTensorQuantType(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType ? dyn_cast<quant::UniformQuantizedType>(
                          tensorType.getElementType())
                    : nullptr;
}

template <typename OpType>
struct QuantizedBinaryPattern final : OpRewritePattern<OpType> {
  using OpRewritePattern<OpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    auto lhsType = getPerTensorQuantType(op.getLhs().getType());
    auto rhsType = getPerTensorQuantType(op.getRhs().getType());
    auto resultType = getPerTensorQuantType(op.getType());
    if (!lhsType || !rhsType || !resultType) {
      return failure();
    }
    Value lhs = mlir::stablehlo::UniformDequantizeOp::create(
        rewriter, op.getLoc(),
        op.getLhs().getType().clone(lhsType.getExpressedType()), op.getLhs());
    Value rhs = mlir::stablehlo::UniformDequantizeOp::create(
        rewriter, op.getLoc(),
        op.getRhs().getType().clone(rhsType.getExpressedType()), op.getRhs());
    OperationState state(op.getLoc(), op->getName(), {lhs, rhs},
                         {op.getType().clone(resultType.getExpressedType())},
                         op->getAttrs());
    Value sum = rewriter.create(state)->getResult(0);
    rewriter.replaceOpWithNewOp<mlir::stablehlo::UniformQuantizeOp>(
        op, op.getType(), sum);
    return success();
  }
};

// Quantized comparison uses the expressed float sequence, including its
// rounding.
struct QuantizedComparePattern final
    : OpRewritePattern<mlir::stablehlo::CompareOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::CompareOp op,
                                PatternRewriter &rewriter) const override {
    auto lhsType = getPerTensorQuantType(op.getLhs().getType());
    auto rhsType = getPerTensorQuantType(op.getRhs().getType());
    if (!lhsType || !rhsType) {
      return failure();
    }
    Value lhs = mlir::stablehlo::UniformDequantizeOp::create(
        rewriter, op.getLoc(),
        op.getLhs().getType().clone(lhsType.getExpressedType()), op.getLhs());
    Value rhs = mlir::stablehlo::UniformDequantizeOp::create(
        rewriter, op.getLoc(),
        op.getRhs().getType().clone(rhsType.getExpressedType()), op.getRhs());
    rewriter.replaceOpWithNewOp<mlir::stablehlo::CompareOp>(
        op, lhs, rhs, op.getComparisonDirection(),
        mlir::stablehlo::ComparisonType::FLOAT);
    return success();
  }
};

struct DequantizePattern final
    : OpRewritePattern<mlir::stablehlo::UniformDequantizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::UniformDequantizeOp op,
                                PatternRewriter &rewriter) const override {
    auto quantType = getPerTensorQuantType(op.getOperand().getType());
    if (!quantType) {
      return failure();
    }
    auto inputType = cast<RankedTensorType>(op.getOperand().getType());
    auto storageType = cast<IntegerType>(quantType.getStorageType());
    auto signedness =
        quantType.isSigned() ? IntegerType::Signless : IntegerType::Unsigned;
    auto interpretedType = inputType.clone(IntegerType::get(
        rewriter.getContext(), storageType.getWidth(), signedness));
    Value raw = mlir::stablehlo::BitcastConvertOp::create(
        rewriter, op.getLoc(), interpretedType, op.getOperand());
    Value widened = mlir::stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), inputType.clone(rewriter.getI64Type()), raw);
    // All supported quantized storage widths are <=32. Widening preserves the
    // mathematical signed difference specified by the quantized type.
    Value zeroPoint = buildIntegerConstant(
        op.getLoc(), quantType.getZeroPoint(), widened, rewriter);
    Value centered = mlir::stablehlo::SubtractOp::create(rewriter, op.getLoc(),
                                                         widened, zeroPoint);
    Value expressed = mlir::stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getType(), centered);
    Value scale = buildFloatConstant(op.getLoc(), quantType.getScale(),
                                     expressed, rewriter);
    rewriter.replaceOpWithNewOp<mlir::stablehlo::MulOp>(op, expressed, scale);
    return success();
  }
};

struct QuantizePattern final
    : OpRewritePattern<mlir::stablehlo::UniformQuantizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::UniformQuantizeOp op,
                                PatternRewriter &rewriter) const override {
    auto quantType = getPerTensorQuantType(op.getType());
    auto inputType = cast<RankedTensorType>(op.getOperand().getType());
    if (!quantType || !isa<FloatType>(inputType.getElementType())) {
      return failure();
    }
    Value input = op.getOperand();
    Value scale =
        buildFloatConstant(op.getLoc(), quantType.getScale(), input, rewriter);
    Value zeroPoint = buildFloatConstant(op.getLoc(), quantType.getZeroPoint(),
                                         input, rewriter);
    Value min = buildFloatConstant(op.getLoc(), quantType.getStorageTypeMin(),
                                   input, rewriter);
    Value max = buildFloatConstant(op.getLoc(), quantType.getStorageTypeMax(),
                                   input, rewriter);
    Value scaled =
        mlir::stablehlo::DivOp::create(rewriter, op.getLoc(), input, scale);
    Value shifted = mlir::stablehlo::AddOp::create(rewriter, op.getLoc(),
                                                   scaled, zeroPoint);
    Value clamped = mlir::stablehlo::ClampOp::create(rewriter, op.getLoc(), min,
                                                     shifted, max);
    Value rounded = mlir::stablehlo::RoundNearestEvenOp::create(
        rewriter, op.getLoc(), clamped);

    auto compare = [&](Value rhs,
                       mlir::stablehlo::ComparisonDirection direction) {
      return mlir::stablehlo::CompareOp::create(
          rewriter, op.getLoc(), rounded, rhs, direction,
          mlir::stablehlo::ComparisonType::FLOAT);
    };
    Value low = compare(min, mlir::stablehlo::ComparisonDirection::LE);
    Value high = compare(max, mlir::stablehlo::ComparisonDirection::GE);
    Value nan = compare(rounded, mlir::stablehlo::ComparisonDirection::NE);
    Value endpoint =
        mlir::stablehlo::OrOp::create(rewriter, op.getLoc(), low, high);
    Value unsafe =
        mlir::stablehlo::OrOp::create(rewriter, op.getLoc(), endpoint, nan);
    Value zero = buildFloatConstant(op.getLoc(), 0, input, rewriter);
    Value safe = mlir::stablehlo::SelectOp::create(rewriter, op.getLoc(),
                                                   unsafe, zero, rounded);
    Value integer = mlir::stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), inputType.clone(rewriter.getI64Type()), safe);
    Value integerMin = buildIntegerConstant(
        op.getLoc(), quantType.getStorageTypeMin(), integer, rewriter);
    Value integerMax = buildIntegerConstant(
        op.getLoc(), quantType.getStorageTypeMax(), integer, rewriter);
    // Inexact bound conversion and nonrepresentable float-to-int conversion are
    // TBD in the spec. Choose saturation, and map NaN to the zero point.
    integer = mlir::stablehlo::SelectOp::create(rewriter, op.getLoc(), low,
                                                integerMin, integer);
    integer = mlir::stablehlo::SelectOp::create(rewriter, op.getLoc(), high,
                                                integerMax, integer);
    Value integerZeroPoint = buildIntegerConstant(
        op.getLoc(), quantType.getZeroPoint(), integer, rewriter);
    integer = mlir::stablehlo::SelectOp::create(rewriter, op.getLoc(), nan,
                                                integerZeroPoint, integer);
    integer = mlir::stablehlo::ClampOp::create(rewriter, op.getLoc(),
                                               integerMin, integer, integerMax);
    auto resultType = op.getType().clone(quantType.getStorageType());
    Value storage = mlir::stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                                       resultType, integer);
    rewriter.replaceOpWithNewOp<mlir::stablehlo::BitcastConvertOp>(
        op, op.getType(), storage);
    return success();
  }
};

} // namespace

void populateQuantizedMathToStableHLOPatterns(MLIRContext *context,
                                              RewritePatternSet *patterns) {
  patterns->add<QuantizedBinaryPattern<mlir::stablehlo::AddOp>,
                QuantizedBinaryPattern<mlir::stablehlo::MinOp>,
                QuantizedBinaryPattern<mlir::stablehlo::MaxOp>,
                QuantizedComparePattern, DequantizePattern, QuantizePattern>(
      context);
}

} // namespace mlir::iree_compiler::stablehlo
