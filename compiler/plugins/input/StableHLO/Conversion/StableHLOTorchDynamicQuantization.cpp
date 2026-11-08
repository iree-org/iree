// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOTorchDynamicQuantization.h"

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/Sequence.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace mlir::iree_compiler::stablehlo {
namespace {

constexpr StringLiteral kProfile = "fbgemm_scalar_f32_v1";
constexpr float kSmallScaleThreshold = 6.1e-5f;

enum class StorageKind { QInt8, QUInt8 };

static int64_t quantMin(StorageKind kind, bool reduced) {
  int64_t value = kind == StorageKind::QInt8 ? -128 : 0;
  return reduced ? value / 2 : value;
}

static int64_t quantMax(StorageKind kind, bool reduced) {
  int64_t value = kind == StorageKind::QInt8 ? 127 : 255;
  return reduced ? value / 2 : value;
}

static Value createFloatConstant(OpBuilder &builder, Location loc,
                                 FloatType type, double value) {
  return arith::ConstantOp::create(builder, loc,
                                   builder.getFloatAttr(type, value));
}

static Value createIntConstant(OpBuilder &builder, Location loc, int64_t value,
                               Type type) {
  return arith::ConstantOp::create(builder, loc,
                                   builder.getIntegerAttr(type, value));
}

// Returns the NaN-propagating minimum and maximum of every element of `input`.
static std::pair<Value, Value> emitMinMax(OpBuilder &builder, Location loc,
                                          Value input) {
  auto inputType = cast<RankedTensorType>(input.getType());
  auto scalarType = RankedTensorType::get({}, inputType.getElementType());
  auto inf = [&builder, loc, scalarType](bool negative) -> Value {
    return ::mlir::stablehlo::ConstantOp::create(
        builder, loc,
        DenseElementsAttr::get(
            scalarType, APFloat::getInf(APFloat::IEEEsingle(), negative)));
  };
  auto reduce = ::mlir::stablehlo::ReduceOp::create(
      builder, loc, TypeRange{scalarType, scalarType}, ValueRange{input, input},
      ValueRange{inf(/*negative=*/false), inf(/*negative=*/true)},
      llvm::to_vector(llvm::seq<int64_t>(0, inputType.getRank())));
  Block &body = reduce.getBody().emplaceBlock();
  for (int i = 0; i < 4; ++i) {
    body.addArgument(scalarType, loc);
  }
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(&body);
    Value min = ::mlir::stablehlo::MinOp::create(
        builder, loc, body.getArgument(0), body.getArgument(2));
    Value max = ::mlir::stablehlo::MaxOp::create(
        builder, loc, body.getArgument(1), body.getArgument(3));
    ::mlir::stablehlo::ReturnOp::create(builder, loc, ValueRange{min, max});
  }
  return {tensor::ExtractOp::create(builder, loc, reduce.getResult(0)),
          tensor::ExtractOp::create(builder, loc, reduce.getResult(1))};
}

static std::pair<Value, Value>
emitSelectQuantizationParams(OpBuilder &builder, Location loc, Value minF32,
                             Value maxF32, int64_t qmin, int64_t qmax) {
  auto f32 = builder.getF32Type();
  auto f64 = builder.getF64Type();
  auto i64 = builder.getI64Type();
  Value zero32 = createFloatConstant(builder, loc, f32, 0.0);

  // Match ChooseQuantizationParams: include zero before calculating the range.
  Value min = arith::MinimumFOp::create(builder, loc, minF32, zero32);
  Value max = arith::MaximumFOp::create(builder, loc, maxF32, zero32);
  Value min64 =
      arith::ExtFOp::create(builder, loc, f64, min, arith::FastMathFlagsAttr{});
  Value max64 =
      arith::ExtFOp::create(builder, loc, f64, max, arith::FastMathFlagsAttr{});
  Value range = arith::SubFOp::create(builder, loc, max64, min64);
  Value qrange = createFloatConstant(builder, loc, f64, qmax - qmin);
  Value scale = arith::DivFOp::create(builder, loc, range, qrange);

  Value scaleF32 = arith::TruncFOp::create(builder, loc, f32, scale);
  Value one32 = createFloatConstant(builder, loc, f32, 1.0);
  Value reciprocal = arith::DivFOp::create(builder, loc, one32, scaleF32);
  Value inf32 = createFloatConstant(builder, loc, f32,
                                    std::numeric_limits<float>::infinity());
  Value useDefaultScale = arith::OrIOp::create(
      builder, loc,
      arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OEQ, scaleF32,
                            zero32),
      arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OEQ, reciprocal,
                            inf32));
  Value defaultScale = createFloatConstant(builder, loc, f64, 0.1);
  scale = arith::SelectOp::create(builder, loc, useDefaultScale, defaultScale,
                                  scale);

  Value threshold =
      createFloatConstant(builder, loc, f64, kSmallScaleThreshold);
  Value isSmall = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OLT,
                                        scale, threshold);
  Value minIsZero = arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::OEQ, min, zero32);
  Value maxIsZero = arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::OEQ, max, zero32);
  Value thresholdF32 =
      createFloatConstant(builder, loc, f32, kSmallScaleThreshold);
  Value qrangeF32 = createFloatConstant(builder, loc, f32, qmax - qmin);
  Value adjustedMax =
      arith::MulFOp::create(builder, loc, thresholdF32, qrangeF32);
  Value adjustedMin = arith::NegFOp::create(builder, loc, adjustedMax);

  // The reference stores originalScale, amplifier, and adjusted bounds in f32.
  Value originalScaleF32 = arith::TruncFOp::create(builder, loc, f32, scale);
  Value amplifier =
      arith::DivFOp::create(builder, loc, thresholdF32, originalScaleF32);
  Value amplifiedMin = arith::MulFOp::create(builder, loc, min, amplifier);
  Value amplifiedMax = arith::MulFOp::create(builder, loc, max, amplifier);
  Value smallAdjustedMin = arith::SelectOp::create(
      builder, loc, minIsZero, min,
      arith::SelectOp::create(builder, loc, maxIsZero, adjustedMin,
                              amplifiedMin));
  Value smallAdjustedMax = arith::SelectOp::create(
      builder, loc, minIsZero, adjustedMax,
      arith::SelectOp::create(builder, loc, maxIsZero, max, amplifiedMax));
  min = arith::SelectOp::create(builder, loc, isSmall, smallAdjustedMin, min);
  max = arith::SelectOp::create(builder, loc, isSmall, smallAdjustedMax, max);
  scale = arith::SelectOp::create(builder, loc, isSmall, threshold, scale);

  min64 =
      arith::ExtFOp::create(builder, loc, f64, min, arith::FastMathFlagsAttr{});
  max64 =
      arith::ExtFOp::create(builder, loc, f64, max, arith::FastMathFlagsAttr{});
  Value qmin64 = createFloatConstant(builder, loc, f64, qmin);
  Value qmax64 = createFloatConstant(builder, loc, f64, qmax);
  Value minScaled = arith::DivFOp::create(builder, loc, min64, scale);
  Value maxScaled = arith::DivFOp::create(builder, loc, max64, scale);
  Value zpFromMin = arith::SubFOp::create(builder, loc, qmin64, minScaled);
  Value zpFromMax = arith::SubFOp::create(builder, loc, qmax64, maxScaled);
  Value minAbs = math::AbsFOp::create(builder, loc, minScaled);
  Value maxAbs = math::AbsFOp::create(builder, loc, maxScaled);
  Value minError = arith::SubFOp::create(
      builder, loc, createFloatConstant(builder, loc, f64, std::abs(qmin)),
      minAbs);
  Value maxError = arith::SubFOp::create(
      builder, loc, createFloatConstant(builder, loc, f64, std::abs(qmax)),
      maxAbs);
  Value chooseMin = arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::OLT, minError, maxError);
  Value initialZp =
      arith::SelectOp::create(builder, loc, chooseMin, zpFromMin, zpFromMax);
  Value below = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OLT,
                                      initialZp, qmin64);
  Value above = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OGT,
                                      initialZp, qmax64);
  Value clampedZp = arith::SelectOp::create(
      builder, loc, above, qmax64,
      arith::SelectOp::create(builder, loc, below, qmin64, initialZp));
  Value rounded = math::RoundEvenOp::create(builder, loc, clampedZp);
  Value zeroPoint = arith::FPToSIOp::create(builder, loc, i64, rounded);
  return {scale, zeroPoint};
}

static LogicalResult rewriteDynamicQuantize(::mlir::stablehlo::CompositeOp op,
                                            PatternRewriter &rewriter) {
  if (!matchesTorchDynamicQuantization(op)) {
    return rewriter.notifyMatchFailure(
        op, "unsupported dynamic quantization schema");
  }
  auto attrs = getCompositeSpecializationAttributes(op);
  auto reduceAttr = attrs.getAs<BoolAttr>("effective_reduce_range");
  StorageKind storage =
      attrs.getAs<StringAttr>("storage_kind").getValue() == "qint8"
          ? StorageKind::QInt8
          : StorageKind::QUInt8;
  auto inputType = cast<RankedTensorType>(op.getInputs()[0].getType());
  auto payloadType = cast<RankedTensorType>(op.getResult(0).getType());

  Location loc = op.getLoc();
  auto [min, max] = emitMinMax(rewriter, loc, op.getInputs()[0]);
  int64_t qmin = quantMin(storage, reduceAttr.getValue());
  int64_t qmax = quantMax(storage, reduceAttr.getValue());
  int64_t storageQmin = quantMin(storage, /*reduced=*/false);
  int64_t storageQmax = quantMax(storage, /*reduced=*/false);
  auto [scale64, zeroPoint] =
      emitSelectQuantizationParams(rewriter, loc, min, max, qmin, qmax);

  auto scaleTensorType = RankedTensorType::get({}, rewriter.getF64Type());
  auto zeroPointTensorType = RankedTensorType::get({}, rewriter.getI64Type());
  Value scaleTensor = tensor::FromElementsOp::create(
      rewriter, loc, scaleTensorType, ValueRange{scale64});
  Value zeroPointTensor = tensor::FromElementsOp::create(
      rewriter, loc, zeroPointTensorType, ValueRange{zeroPoint});
  Value scaleF32 = ::mlir::stablehlo::ConvertOp::create(
      rewriter, loc, RankedTensorType::get({}, rewriter.getF32Type()),
      scaleTensor);

  SmallVector<Value> dynamicExtents;
  for (int64_t dim = 0; dim < payloadType.getRank(); ++dim) {
    if (ShapedType::isDynamic(payloadType.getDimSize(dim))) {
      dynamicExtents.push_back(
          tensor::DimOp::create(rewriter, loc, op.getInputs()[0], dim));
    }
  }
  Value output =
      tensor::EmptyOp::create(rewriter, loc, payloadType, dynamicExtents);
  int64_t rank = inputType.getRank();
  AffineMap identity = rewriter.getMultiDimIdentityMap(rank);
  AffineMap scalar = AffineMap::get(rank, 0, {}, rewriter.getContext());
  auto quantized = IREE::LinalgExt::QuantizeAffineOp::create(
      rewriter, loc, TypeRange{payloadType}, op.getInputs()[0], scaleF32,
      zeroPointTensor, output,
      rewriter.getAffineMapArrayAttr({identity, scalar, scalar, identity}),
      rewriter.getI64IntegerAttr(storageQmin),
      rewriter.getI64IntegerAttr(storageQmax),
      storage == StorageKind::QUInt8 ? rewriter.getUnitAttr() : UnitAttr(),
      /*zp_unsigned=*/UnitAttr(), /*reciprocal_scale=*/rewriter.getUnitAttr());
  rewriter.replaceOp(op,
                     {quantized->getResult(0), scaleTensor, zeroPointTensor});
  return success();
}
} // namespace

bool matchesTorchDynamicQuantization(::mlir::stablehlo::CompositeOp op) {
  auto attrs = getCompositeSpecializationAttributes(op);
  if (op.getName() != "torch.quantize_per_tensor_dynamic" ||
      op.getVersion() != 1 || op.getInputs().size() != 1 ||
      op.getNumResults() != 3 || !op->getDiscardableAttrs().empty()) {
    return false;
  }
  for (NamedAttribute attr : attrs) {
    if (attr.getName() != "storage_kind" &&
        attr.getName() != "numerical_profile" &&
        attr.getName() != "effective_reduce_range") {
      return false;
    }
  }
  auto storage = attrs.getAs<StringAttr>("storage_kind");
  auto profile = attrs.getAs<StringAttr>("numerical_profile");
  auto reduced = attrs.getAs<BoolAttr>("effective_reduce_range");
  if (!storage || !profile || !reduced || profile.getValue() != kProfile ||
      (storage.getValue() != "qint8" && storage.getValue() != "quint8")) {
    return false;
  }
  auto input = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
  auto payload = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  auto scale = dyn_cast<RankedTensorType>(op.getResult(1).getType());
  auto zeroPoint = dyn_cast<RankedTensorType>(op.getResult(2).getType());
  return input && payload && scale && zeroPoint &&
         input.getElementType().isF32() &&
         input.getShape() == payload.getShape() &&
         input.getEncoding() == payload.getEncoding() &&
         payload.getElementType().isSignlessInteger(8) &&
         scale.getRank() == 0 && scale.getElementType().isF64() &&
         zeroPoint.getRank() == 0 &&
         zeroPoint.getElementType().isSignlessInteger(64) &&
         !scale.getEncoding() && !zeroPoint.getEncoding();
}

LogicalResult
populateTorchDynamicQuantizationTargetRegistry(TargetRegistry &registry) {
  auto registerDialects = [](DialectRegistry &dialects) {
    dialects.insert<::mlir::stablehlo::StablehloDialect, arith::ArithDialect,
                    math::MathDialect, tensor::TensorDialect,
                    IREE::Util::UtilDialect,
                    IREE::LinalgExt::IREELinalgExtDialect>();
  };
  return registry.addComposite("torch.quantize_per_tensor_dynamic", 1,
                               rewriteDynamicQuantize, registerDialects);
}

} // namespace mlir::iree_compiler::stablehlo
