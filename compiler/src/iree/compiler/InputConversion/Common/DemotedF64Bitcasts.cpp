// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/InputConversion/Common/DemotedF64Bitcasts.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"

namespace mlir::iree_compiler::InputConversion {
namespace {

// Integer arithmetic on scalars or vectors of one shape.
struct IntBuilder {
  ImplicitLocOpBuilder &b;
  Type shapeOf;

  Type type(unsigned widthInBits) const {
    Type element = b.getIntegerType(widthInBits);
    if (auto vectorType = dyn_cast<VectorType>(shapeOf)) {
      return vectorType.clone(element);
    }
    return element;
  }
  Value cst(unsigned widthInBits, int64_t value) const {
    Type t = type(widthInBits);
    TypedAttr attr = b.getIntegerAttr(b.getIntegerType(widthInBits), value);
    if (auto vectorType = dyn_cast<VectorType>(t)) {
      attr = SplatElementsAttr::get(vectorType, attr);
    }
    return arith::ConstantOp::create(b, attr);
  }
  Value select(Value cond, Value lhs, Value rhs) const {
    return arith::SelectOp::create(b, cond, lhs, rhs);
  }
  Value eq(Value lhs, Value rhs) const {
    return arith::CmpIOp::create(b, arith::CmpIPredicate::eq, lhs, rhs);
  }
};

// Returns the bits of the f64 widening of |value|, an f32 scalar or vector.
static Value buildF64BitsFromF32(ImplicitLocOpBuilder &b, Value value) {
  IntBuilder i{b, value.getType()};
  Value bits = arith::BitcastOp::create(b, i.type(32), value);
  Value sign = arith::ShRUIOp::create(b, bits, i.cst(32, 31));
  Value exponent = arith::AndIOp::create(
      b, arith::ShRUIOp::create(b, bits, i.cst(32, 23)), i.cst(32, 0xFF));
  Value mantissa = arith::AndIOp::create(b, bits, i.cst(32, 0x7FFFFF));
  Value mantissa64 = arith::ExtUIOp::create(b, i.type(64), mantissa);

  // Normal values rebias the exponent; infinities and NaNs keep all ones.
  Value normalExponent =
      i.select(i.eq(exponent, i.cst(32, 0xFF)), i.cst(32, 0x7FF),
               arith::AddIOp::create(b, exponent, i.cst(32, 1023 - 127)));
  Value normalMantissa = arith::ShLIOp::create(b, mantissa64, i.cst(64, 29));
  // IEEE widening quiets signalling NaNs while retaining the sign and payload.
  Value isNan =
      arith::AndIOp::create(b, i.eq(exponent, i.cst(32, 0xFF)),
                            arith::CmpIOp::create(b, arith::CmpIPredicate::ne,
                                                  mantissa, i.cst(32, 0)));
  normalMantissa = i.select(
      isNan,
      arith::OrIOp::create(b, normalMantissa, i.cst(64, int64_t{1} << 51)),
      normalMantissa);

  // A subnormal becomes normal: its leading one at bit p sets the exponent.
  Value leadingBit = arith::SubIOp::create(
      b, i.cst(32, 31), math::CountLeadingZerosOp::create(b, mantissa));
  Value subnormalExponent =
      arith::AddIOp::create(b, leadingBit, i.cst(32, 1023 - 149));
  Value shift = arith::ExtUIOp::create(
      b, i.type(64), arith::SubIOp::create(b, i.cst(32, 52), leadingBit));
  Value subnormalMantissa =
      arith::AndIOp::create(b, arith::ShLIOp::create(b, mantissa64, shift),
                            i.cst(64, (int64_t(1) << 52) - 1));

  Value zeroExponent = i.eq(exponent, i.cst(32, 0));
  Value zero = i.eq(mantissa, i.cst(32, 0));
  Value resultExponent =
      i.select(zeroExponent, i.select(zero, i.cst(32, 0), subnormalExponent),
               normalExponent);
  Value resultMantissa =
      i.select(zeroExponent, i.select(zero, i.cst(64, 0), subnormalMantissa),
               normalMantissa);
  Value result = arith::OrIOp::create(
      b,
      arith::ShLIOp::create(b, arith::ExtUIOp::create(b, i.type(64), sign),
                            i.cst(64, 63)),
      arith::ShLIOp::create(
          b, arith::ExtUIOp::create(b, i.type(64), resultExponent),
          i.cst(64, 52)));
  return arith::OrIOp::create(b, result, resultMantissa);
}

// Returns |bits|, f64 bit patterns, rounded to f32 to nearest even.
static Value buildF32FromF64Bits(ImplicitLocOpBuilder &b, Value bits,
                                 Type f32Type) {
  IntBuilder i{b, bits.getType()};
  Value sign = arith::ShLIOp::create(
      b,
      arith::TruncIOp::create(b, i.type(32),
                              arith::ShRUIOp::create(b, bits, i.cst(64, 63))),
      i.cst(32, 31));
  Value exponent = arith::TruncIOp::create(
      b, i.type(32),
      arith::AndIOp::create(b, arith::ShRUIOp::create(b, bits, i.cst(64, 52)),
                            i.cst(64, 0x7FF)));
  Value mantissa =
      arith::AndIOp::create(b, bits, i.cst(64, (int64_t(1) << 52) - 1));
  Value unbiased = arith::SubIOp::create(b, exponent, i.cst(32, 1023));

  // Rounds |value| >> |shift| to nearest even, as an i32.
  auto roundShifted = [&b, &i](Value value, Value shift) -> Value {
    Value kept = arith::ShRUIOp::create(b, value, shift);
    Value remainder = arith::AndIOp::create(
        b, value,
        arith::SubIOp::create(b, arith::ShLIOp::create(b, i.cst(64, 1), shift),
                              i.cst(64, 1)));
    Value half = arith::ShLIOp::create(
        b, i.cst(64, 1), arith::SubIOp::create(b, shift, i.cst(64, 1)));
    Value above =
        arith::CmpIOp::create(b, arith::CmpIPredicate::ugt, remainder, half);
    Value tie = arith::AndIOp::create(
        b, i.eq(remainder, half),
        i.eq(arith::AndIOp::create(b, kept, i.cst(64, 1)), i.cst(64, 1)));
    Value roundUp = arith::OrIOp::create(b, above, tie);
    return arith::AddIOp::create(
        b, arith::TruncIOp::create(b, i.type(32), kept),
        arith::ExtUIOp::create(b, i.type(32), roundUp));
  };

  // A mantissa carry out of the rounding moves into the exponent, up to
  // infinity.
  Value normal = arith::AddIOp::create(
      b,
      arith::ShLIOp::create(
          b, arith::AddIOp::create(b, unbiased, i.cst(32, 127)), i.cst(32, 23)),
      roundShifted(mantissa, i.cst(64, 29)));

  // Below the f32 normal range the significand shifts into the subnormal
  // grid; shifts past 54 bits leave zero, and the clamp keeps them defined.
  Value significand =
      arith::OrIOp::create(b, mantissa, i.cst(64, int64_t(1) << 52));
  Value subnormalShift = arith::MinSIOp::create(
      b, arith::SubIOp::create(b, i.cst(32, -97), unbiased), i.cst(32, 63));
  // Both arms are evaluated before selection; keep even the unselected
  // normal-value shifts within the integer width.
  subnormalShift = arith::MaxSIOp::create(b, subnormalShift, i.cst(32, 1));
  Value subnormal = roundShifted(
      significand, arith::ExtUIOp::create(b, i.type(64), subnormalShift));

  Value special = i.eq(exponent, i.cst(32, 0x7FF));
  Value nan =
      arith::AndIOp::create(b, special,
                            arith::CmpIOp::create(b, arith::CmpIPredicate::ne,
                                                  mantissa, i.cst(64, 0)));
  Value nanBits = arith::OrIOp::create(
      b, i.cst(32, 0x7FC00000),
      arith::TruncIOp::create(
          b, i.type(32), arith::ShRUIOp::create(b, mantissa, i.cst(64, 29))));
  Value overflow =
      arith::OrIOp::create(b, special,
                           arith::CmpIOp::create(b, arith::CmpIPredicate::sgt,
                                                 unbiased, i.cst(32, 127)));
  Value belowNormal = arith::CmpIOp::create(b, arith::CmpIPredicate::slt,
                                            unbiased, i.cst(32, -126));
  Value magnitude =
      i.select(nan, nanBits,
               i.select(overflow, i.cst(32, 0x7F800000),
                        i.select(belowNormal, subnormal, normal)));
  return arith::BitcastOp::create(b, f32Type,
                                  arith::OrIOp::create(b, sign, magnitude));
}

// Ranked tensors need elementwise construction to support dynamic extents;
// the scalar/vector integer builders cannot create dynamic tensor constants.
static Value buildElementwiseBitcast(
    OpBuilder &rewriter, Location loc, Value input, Type resultType,
    function_ref<Value(ImplicitLocOpBuilder &, Value)> buildElement) {
  auto tensorType = dyn_cast<RankedTensorType>(resultType);
  if (!tensorType) {
    ImplicitLocOpBuilder builder(loc, rewriter);
    return buildElement(builder, input);
  }
  Value init = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, input),
      tensorType.getElementType(), tensorType.getEncoding());
  return linalg::MapOp::create(
             rewriter, loc, input, init,
             [buildElement](OpBuilder &builder, Location loc, ValueRange args) {
               ImplicitLocOpBuilder b(loc, builder);
               linalg::YieldOp::create(b, buildElement(b, args.front()));
             })
      .getResult()
      .front();
}

static bool hasSupportedBitcastShape(Type type) {
  return isa<IntegerType, FloatType, VectorType, RankedTensorType>(type);
}

struct WidenedF32Bitcast final : OpRewritePattern<arith::BitcastOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    auto ext = op.getIn().getDefiningOp<arith::ExtFOp>();
    if (!ext || !hasSupportedBitcastShape(op.getType()) ||
        !getElementTypeOrSelf(ext.getIn()).isF32() ||
        !getElementTypeOrSelf(ext.getType()).isF64() ||
        !getElementTypeOrSelf(op.getType()).isSignlessInteger(64)) {
      return rewriter.notifyMatchFailure(op, "not a widened f32 bitcast");
    }
    rewriter.replaceOp(op, buildElementwiseBitcast(rewriter, op.getLoc(),
                                                   ext.getIn(), op.getType(),
                                                   buildF64BitsFromF32));
    return success();
  }
};

struct TruncateF64Bitcast final : OpRewritePattern<arith::TruncFOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const override {
    auto bitcast = op.getIn().getDefiningOp<arith::BitcastOp>();
    auto rounding = op.getRoundingModeAttr();
    if (!bitcast || !hasSupportedBitcastShape(op.getType()) ||
        !getElementTypeOrSelf(bitcast.getIn()).isSignlessInteger(64) ||
        !getElementTypeOrSelf(bitcast.getType()).isF64() ||
        !getElementTypeOrSelf(op.getType()).isF32() ||
        (rounding &&
         rounding.getValue() != arith::RoundingMode::to_nearest_even)) {
      return rewriter.notifyMatchFailure(
          op, "not an f64 bitcast rounded to nearest-even f32");
    }
    rewriter.replaceOp(
        op, buildElementwiseBitcast(
                rewriter, op.getLoc(), bitcast.getIn(), op.getType(),
                [](ImplicitLocOpBuilder &builder, Value bits) {
                  Type resultType = builder.getF32Type();
                  if (auto vector = dyn_cast<VectorType>(bits.getType())) {
                    resultType = vector.clone(resultType);
                  }
                  return buildF32FromF64Bits(builder, bits, resultType);
                }));
    return success();
  }
};

} // namespace

Value buildF64PrecisionMaterialization(OpBuilder &builder, Location loc,
                                       Type resultType, Value input) {
  Type sourceElement = getElementTypeOrSelf(input);
  Type resultElement = getElementTypeOrSelf(resultType);
  if (!hasSupportedBitcastShape(input.getType()) ||
      !hasSupportedBitcastShape(resultType) ||
      !((sourceElement.isF32() && resultElement.isF64()) ||
        (sourceElement.isF64() && resultElement.isF32()))) {
    return {};
  }
  return buildElementwiseBitcast(
      builder, loc, input, resultType,
      [resultElement](ImplicitLocOpBuilder &b, Value value) -> Value {
        Type i64Type = b.getI64Type();
        Type targetType = resultElement;
        if (auto vector = dyn_cast<VectorType>(value.getType())) {
          i64Type = vector.clone(i64Type);
          targetType = vector.clone(targetType);
        }
        if (resultElement.isF64()) {
          return arith::BitcastOp::create(b, targetType,
                                          buildF64BitsFromF32(b, value));
        }
        Value bits = arith::BitcastOp::create(b, i64Type, value);
        return buildF32FromF64Bits(b, bits, targetType);
      });
}

void populateDemotedF64BitcastPatterns(RewritePatternSet &patterns) {
  arith::BitcastOp::getCanonicalizationPatterns(patterns,
                                                patterns.getContext());
  patterns.add<WidenedF32Bitcast, TruncateF64Bitcast>(patterns.getContext());
}

} // namespace mlir::iree_compiler::InputConversion
