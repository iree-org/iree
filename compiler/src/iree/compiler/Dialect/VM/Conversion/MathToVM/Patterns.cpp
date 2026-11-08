// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/VM/Conversion/MathToVM/Patterns.h"

#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "iree/compiler/Dialect/VM/Conversion/TargetOptions.h"
#include "iree/compiler/Dialect/VM/Conversion/TypeConverter.h"
#include "iree/compiler/Dialect/VM/IR/VMOps.h"
#include "llvm/ADT/APInt.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler {

namespace {

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
class UnaryArithmeticOpConversion final : public OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO(benvanik): support vectors.
    if (isa<VectorType>(srcOp.getResult().getType())) {
      return failure();
    }

    if (!IREE::VM::isVMArithmeticType(srcOp.getType(),
                                      adaptor.getOperand().getType())) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported scalar arithmetic type");
    }
    switch (adaptor.getOperand().getType().getIntOrFloatBitWidth()) {
    case 32:
      rewriter.replaceOpWithNewOp<Dst32OpTy>(
          srcOp, adaptor.getOperand().getType(), adaptor.getOperand());
      break;
    case 64:
      rewriter.replaceOpWithNewOp<Dst64OpTy>(
          srcOp, adaptor.getOperand().getType(), adaptor.getOperand());
      break;
    default:
      return rewriter.notifyMatchFailure(srcOp, "unsupported bit width");
    }
    return success();
  }
};

// A narrow integer lives in the low bits of a 32-bit register: count the
// zero-extended value and discount the leading zeros above its width.
class NarrowCountLeadingZerosOpConversion final
    : public OpConversionPattern<math::CountLeadingZerosOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CountLeadingZerosOp srcOp, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(srcOp.getType());
    if (!type || type.getWidth() >= 32) {
      return rewriter.notifyMatchFailure(srcOp, "not a narrow integer");
    }
    Location loc = srcOp.getLoc();
    Type i32 = rewriter.getI32Type();
    Value wide = arith::ExtUIOp::create(rewriter, loc, i32, srcOp.getOperand());
    Value count = math::CountLeadingZerosOp::create(rewriter, loc, wide);
    Value extra =
        arith::ConstantIntOp::create(rewriter, loc, i32, 32 - type.getWidth());
    Value narrow = arith::SubIOp::create(rewriter, loc, count, extra);
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(srcOp, type, narrow);
    return success();
  }
};

// The VM has no population count, so this counts the bits of each byte in
// parallel and sums the bytes with a multiply (Hacker's Delight 5-2).
class CtPopOpConversion final : public OpConversionPattern<math::CtPopOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CtPopOp srcOp, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(srcOp.getType());
    if (!type || (type.getWidth() > 32 && type.getWidth() != 64)) {
      return rewriter.notifyMatchFailure(srcOp, "not a scalar integer");
    }
    Location loc = srcOp.getLoc();
    unsigned wordWidth = type.getWidth() <= 32 ? 32 : 64;
    Type wordType = rewriter.getIntegerType(wordWidth);
    Value x = srcOp.getOperand();
    if (type.getWidth() < wordWidth) {
      x = arith::ExtUIOp::create(rewriter, loc, wordType, x);
    }
    auto buildConstant = [&rewriter, loc, wordType](uint64_t value) -> Value {
      return arith::ConstantIntOp::create(rewriter, loc, wordType,
                                          static_cast<int64_t>(value));
    };
    auto buildLogicalShiftRight = [&rewriter, loc, &buildConstant](
                                      Value value, unsigned amount) -> Value {
      return arith::ShRUIOp::create(rewriter, loc, value,
                                    buildConstant(amount));
    };
    auto buildMaskedValue =
        [&rewriter, loc, &buildConstant](Value value, uint64_t mask) -> Value {
      return arith::AndIOp::create(rewriter, loc, value, buildConstant(mask));
    };
    x = arith::SubIOp::create(
        rewriter, loc, x,
        buildMaskedValue(buildLogicalShiftRight(x, 1), 0x5555555555555555ull));
    x = arith::AddIOp::create(
        rewriter, loc, buildMaskedValue(x, 0x3333333333333333ull),
        buildMaskedValue(buildLogicalShiftRight(x, 2), 0x3333333333333333ull));
    x = buildMaskedValue(
        arith::AddIOp::create(rewriter, loc, x, buildLogicalShiftRight(x, 4)),
        0x0F0F0F0F0F0F0F0Full);
    x = buildLogicalShiftRight(
        arith::MulIOp::create(rewriter, loc, x,
                              buildConstant(0x0101010101010101ull)),
        wordWidth - 8);
    if (type.getWidth() < wordWidth) {
      x = arith::TruncIOp::create(rewriter, loc, type, x);
    }
    rewriter.replaceOp(srcOp, x);
    return success();
  }
};

// Copy the sign bit without changing signed zeros or NaN payloads. The VM
// represents narrow floats as integers; those require prior arithmetic
// lowering.
class CopySignOpConversion final
    : public OpConversionPattern<math::CopySignOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CopySignOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<FloatType>(adaptor.getLhs().getType());
    if (!type || (!type.isF32() && !type.isF64())) {
      return rewriter.notifyMatchFailure(srcOp, "not a scalar f32 or f64");
    }
    Location loc = srcOp.getLoc();
    IntegerType bitsType = rewriter.getIntegerType(type.getWidth());
    APInt signMask = APInt::getSignMask(type.getWidth());
    Value magnitude =
        arith::BitcastOp::create(rewriter, loc, bitsType, adaptor.getLhs());
    Value magnitudeMask = arith::ConstantOp::create(
        rewriter, loc, bitsType, rewriter.getIntegerAttr(bitsType, ~signMask));
    magnitude = arith::AndIOp::create(rewriter, loc, magnitude, magnitudeMask);
    Value sign =
        arith::BitcastOp::create(rewriter, loc, bitsType, adaptor.getRhs());
    Value signMaskValue = arith::ConstantOp::create(
        rewriter, loc, bitsType, rewriter.getIntegerAttr(bitsType, signMask));
    sign = arith::AndIOp::create(rewriter, loc, sign, signMaskValue);
    Value result = arith::OrIOp::create(rewriter, loc, magnitude, sign);
    rewriter.replaceOpWithNewOp<arith::BitcastOp>(srcOp, type, result);
    return success();
  }
};

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
class BinaryArithmeticOpConversion final : public OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO(benvanik): support vectors.
    if (isa<VectorType>(srcOp.getResult().getType())) {
      return failure();
    }

    if (!IREE::VM::isVMArithmeticType(srcOp.getType(),
                                      adaptor.getLhs().getType())) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported scalar arithmetic type");
    }
    switch (adaptor.getLhs().getType().getIntOrFloatBitWidth()) {
    case 32:
      rewriter.replaceOpWithNewOp<Dst32OpTy>(srcOp, adaptor.getLhs().getType(),
                                             adaptor.getLhs(),
                                             adaptor.getRhs());
      break;
    case 64:
      rewriter.replaceOpWithNewOp<Dst64OpTy>(srcOp, adaptor.getLhs().getType(),
                                             adaptor.getLhs(),
                                             adaptor.getRhs());
      break;
    default:
      return rewriter.notifyMatchFailure(srcOp, "unsupported bit width");
    }
    return success();
  }
};

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
class TernaryArithmeticOpConversion final
    : public OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<VectorType>(srcOp.getResult().getType())) {
      return failure();
    }

    Type type = adaptor.getA().getType();
    if (!IREE::VM::isVMArithmeticType(srcOp.getType(),
                                      adaptor.getA().getType())) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported scalar arithmetic type");
    }
    switch (type.getIntOrFloatBitWidth()) {
    case 32:
      rewriter.replaceOpWithNewOp<Dst32OpTy>(srcOp, type, adaptor.getA(),
                                             adaptor.getB(), adaptor.getC());
      break;
    case 64:
      rewriter.replaceOpWithNewOp<Dst64OpTy>(srcOp, type, adaptor.getA(),
                                             adaptor.getB(), adaptor.getC());
      break;
    default:
      return rewriter.notifyMatchFailure(srcOp, "unsupported bit width");
    }
    return success();
  }
};

} // namespace

void populateMathToVMPatterns(MLIRContext *context,
                              TypeConverter &typeConverter,
                              RewritePatternSet &patterns) {
  patterns.insert<NarrowCountLeadingZerosOpConversion>(typeConverter, context,
                                                       /*benefit=*/2);
  patterns.insert<CtPopOpConversion>(typeConverter, context);
  patterns.insert<CopySignOpConversion>(typeConverter, context);
  patterns.insert<
      UnaryArithmeticOpConversion<math::AbsIOp, IREE::VM::AbsI32Op,
                                  IREE::VM::AbsI64Op>,
      UnaryArithmeticOpConversion<math::AbsFOp, IREE::VM::AbsF32Op,
                                  IREE::VM::AbsF64Op>,
      UnaryArithmeticOpConversion<math::CeilOp, IREE::VM::CeilF32Op,
                                  IREE::VM::CeilF64Op>,
      UnaryArithmeticOpConversion<math::FloorOp, IREE::VM::FloorF32Op,
                                  IREE::VM::FloorF64Op>,
      UnaryArithmeticOpConversion<math::RoundOp, IREE::VM::RoundF32Op,
                                  IREE::VM::RoundF64Op>,
      UnaryArithmeticOpConversion<math::RoundEvenOp, IREE::VM::RoundF32EvenOp,
                                  IREE::VM::RoundF64EvenOp>,
      UnaryArithmeticOpConversion<math::AtanOp, IREE::VM::AtanF32Op,
                                  IREE::VM::AtanF64Op>,
      BinaryArithmeticOpConversion<math::Atan2Op, IREE::VM::Atan2F32Op,
                                   IREE::VM::Atan2F64Op>,
      UnaryArithmeticOpConversion<math::CosOp, IREE::VM::CosF32Op,
                                  IREE::VM::CosF64Op>,
      UnaryArithmeticOpConversion<math::SinOp, IREE::VM::SinF32Op,
                                  IREE::VM::SinF64Op>,
      UnaryArithmeticOpConversion<math::ExpOp, IREE::VM::ExpF32Op,
                                  IREE::VM::ExpF64Op>,
      UnaryArithmeticOpConversion<math::Exp2Op, IREE::VM::Exp2F32Op,
                                  IREE::VM::Exp2F64Op>,
      UnaryArithmeticOpConversion<math::ExpM1Op, IREE::VM::ExpM1F32Op,
                                  IREE::VM::ExpM1F64Op>,
      UnaryArithmeticOpConversion<math::LogOp, IREE::VM::LogF32Op,
                                  IREE::VM::LogF64Op>,
      UnaryArithmeticOpConversion<math::Log10Op, IREE::VM::Log10F32Op,
                                  IREE::VM::Log10F64Op>,
      UnaryArithmeticOpConversion<math::Log1pOp, IREE::VM::Log1pF32Op,
                                  IREE::VM::Log1pF64Op>,
      UnaryArithmeticOpConversion<math::Log2Op, IREE::VM::Log2F32Op,
                                  IREE::VM::Log2F64Op>,
      BinaryArithmeticOpConversion<math::PowFOp, IREE::VM::PowF32Op,
                                   IREE::VM::PowF64Op>,
      // Using BinaryArithmeticOp for fpowi op, since the int is
      // coded to only be 64 bits, as this has been the only usecase
      // so far. So a check of lhs (the float value) is sufficient.
      BinaryArithmeticOpConversion<math::FPowIOp, IREE::VM::FPowI32Op,
                                   IREE::VM::FPowI64Op>,
      TernaryArithmeticOpConversion<math::FmaOp, IREE::VM::FMAF32Op,
                                    IREE::VM::FMAF64Op>,
      UnaryArithmeticOpConversion<math::RsqrtOp, IREE::VM::RsqrtF32Op,
                                  IREE::VM::RsqrtF64Op>,
      UnaryArithmeticOpConversion<math::SqrtOp, IREE::VM::SqrtF32Op,
                                  IREE::VM::SqrtF64Op>,
      UnaryArithmeticOpConversion<math::TanhOp, IREE::VM::TanhF32Op,
                                  IREE::VM::TanhF64Op>,
      UnaryArithmeticOpConversion<math::ErfOp, IREE::VM::ErfF32Op,
                                  IREE::VM::ErfF64Op>,
      UnaryArithmeticOpConversion<math::CountLeadingZerosOp,
                                  IREE::VM::CtlzI32Op, IREE::VM::CtlzI64Op>>(
      typeConverter, context);
}

} // namespace mlir::iree_compiler
