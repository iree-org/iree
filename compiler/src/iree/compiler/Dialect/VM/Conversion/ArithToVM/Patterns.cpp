// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/VM/Conversion/ArithToVM/Patterns.h"

#include <limits>

#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "iree/compiler/Dialect/VM/Conversion/ConversionTarget.h"
#include "iree/compiler/Dialect/VM/Conversion/ImportUtils.h"
#include "iree/compiler/Dialect/VM/Conversion/TargetOptions.h"
#include "iree/compiler/Dialect/VM/Conversion/TypeConverter.h"
#include "iree/compiler/Dialect/VM/IR/VMOps.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler {

namespace {

struct ConstantOpConversion final : OpConversionPattern<arith::ConstantOp> {
  TypeConverter &typeConverter;
  ConstantOpConversion(MLIRContext *context, TypeConverter &typeConverter)
      : OpConversionPattern(context), typeConverter(typeConverter) {}
  LogicalResult
  matchAndRewrite(arith::ConstantOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto targetType = typeConverter.convertType(srcOp.getType());
    if (!targetType) {
      return srcOp.emitError() << "could not convert type: " << srcOp.getType()
                               << " (check -iree-vm-target-* options)";
    }
    if (isa<IntegerType>(targetType)) {
      return replaceWithIntegerConstant(srcOp, targetType, rewriter);
    }
    if (isa<FloatType>(targetType)) {
      return replaceWithFloatConstant(srcOp, targetType, rewriter);
    }
    return rewriter.notifyMatchFailure(srcOp, "unsupported type");
  }

private:
  // Returns the integer value of `value` in `targetType`: the integer itself,
  // or the storage bits of a narrow float held in a VM integer register.
  static IntegerAttr getIntegerConstantAttr(Attribute value, Type targetType,
                                            Builder &builder) {
    if (auto floatAttr = dyn_cast<FloatAttr>(value)) {
      return builder.getIntegerAttr(
          targetType, floatAttr.getValue().bitcastToAPInt().zextOrTrunc(
                          targetType.getIntOrFloatBitWidth()));
    }
    return dyn_cast<IntegerAttr>(value);
  }

  static LogicalResult
  replaceWithIntegerConstant(arith::ConstantOp srcOp, Type targetType,
                             ConversionPatternRewriter &rewriter) {
    IntegerAttr integerAttr =
        getIntegerConstantAttr(srcOp.getValue(), targetType, rewriter);
    if (!integerAttr) {
      return srcOp.emitRemark() << "unsupported const type for dialect";
    }
    switch (targetType.getIntOrFloatBitWidth()) {
    case 1:
    case 32:
      if (integerAttr.getInt()) {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstI32Op>(
            srcOp,
            integerAttr.getType().isInteger(1) ? 1 : integerAttr.getInt());
      } else {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstI32ZeroOp>(srcOp);
      }
      return success();
    case 64:
      if (integerAttr.getInt()) {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstI64Op>(srcOp,
                                                          integerAttr.getInt());
      } else {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstI64ZeroOp>(srcOp);
      }
      return success();
    default:
      return srcOp.emitRemark()
             << "unsupported const integer bit width for dialect";
    }
  }

  static LogicalResult
  replaceWithFloatConstant(arith::ConstantOp srcOp, Type targetType,
                           ConversionPatternRewriter &rewriter) {
    auto floatAttr = dyn_cast<FloatAttr>(srcOp.getValue());
    if (!floatAttr) {
      return srcOp.emitRemark() << "unsupported const type for dialect";
    }
    // The zero ops produce +0.0; -0.0 keeps its sign through a value
    // constant.
    switch (targetType.getIntOrFloatBitWidth()) {
    case 32:
      if (floatAttr.getValue().isPosZero()) {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstF32ZeroOp>(srcOp);
      } else {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstF32Op>(srcOp, floatAttr);
      }
      return success();
    case 64:
      if (floatAttr.getValue().isPosZero()) {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstF64ZeroOp>(srcOp);
      } else {
        rewriter.replaceOpWithNewOp<IREE::VM::ConstF64Op>(srcOp, floatAttr);
      }
      return success();
    default:
      return srcOp.emitRemark()
             << "unsupported const floating-point bit width for dialect";
    }
  }
};

struct CmpI32OpConversion : OpConversionPattern<arith::CmpIOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::CmpIOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!adaptor.getLhs().getType().isInteger(32)) {
      return failure();
    }
    auto returnType = rewriter.getIntegerType(32);
    switch (srcOp.getPredicate()) {
    case arith::CmpIPredicate::eq:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpEQI32Op>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ne:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpNEI32Op>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::slt:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTI32SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::sle:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEI32SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::sgt:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTI32SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::sge:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEI32SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ult:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTI32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ule:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEI32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ugt:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTI32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::uge:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEI32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    default:
      return failure();
    }
  }
};

struct CmpI64OpConversion : OpConversionPattern<arith::CmpIOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::CmpIOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!adaptor.getLhs().getType().isInteger(64)) {
      return failure();
    }
    auto returnType = rewriter.getIntegerType(32);
    switch (srcOp.getPredicate()) {
    case arith::CmpIPredicate::eq:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpEQI64Op>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ne:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpNEI64Op>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::slt:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTI64SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::sle:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEI64SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::sgt:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTI64SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::sge:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEI64SOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ult:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTI64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ule:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEI64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::ugt:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTI64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    case arith::CmpIPredicate::uge:
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEI64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      return success();
    default:
      return failure();
    }
  }
};

struct CmpF32OpConversion : OpConversionPattern<arith::CmpFOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::CmpFOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!adaptor.getLhs().getType().isF32()) {
      return failure();
    }
    auto returnType = rewriter.getIntegerType(32);
    switch (srcOp.getPredicate()) {
    case arith::CmpFPredicate::AlwaysFalse: // 0
      rewriter.replaceOpWithNewOp<IREE::VM::ConstI32ZeroOp>(srcOp);
      break;
    case arith::CmpFPredicate::AlwaysTrue: // 1
      rewriter.replaceOpWithNewOp<IREE::VM::ConstI32Op>(srcOp, 1);
      break;
    case arith::CmpFPredicate::UNO: // isnan(lhs) || isnan(rhs)
      rewriter.replaceOpWithNewOp<IREE::VM::OrI32Op>(
          srcOp, returnType,
          rewriter.createOrFold<IREE::VM::CmpNaNF32Op>(
              srcOp.getLoc(), returnType, adaptor.getLhs()),
          rewriter.createOrFold<IREE::VM::CmpNaNF32Op>(
              srcOp.getLoc(), returnType, adaptor.getRhs()));
      break;
    case arith::CmpFPredicate::ORD: // !(isnan(lhs) || isnan(rhs))
      rewriter.replaceOpWithNewOp<IREE::VM::XorI32Op>(
          srcOp, returnType,
          rewriter.createOrFold<IREE::VM::ConstI32Op>(srcOp.getLoc(), 1),
          rewriter.createOrFold<IREE::VM::AndI32Op>(
              srcOp.getLoc(), returnType,
              rewriter.createOrFold<IREE::VM::CmpNaNF32Op>(
                  srcOp.getLoc(), returnType, adaptor.getLhs()),
              rewriter.createOrFold<IREE::VM::CmpNaNF32Op>(
                  srcOp.getLoc(), returnType, adaptor.getRhs())));
      break;
    case arith::CmpFPredicate::OEQ: // ordered and equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpEQF32OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OGT: // ordered and greater than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTF32OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OGE: // ordered and greater than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEF32OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OLT: // ordered and less than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTF32OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OLE: // ordered and less than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEF32OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::ONE: // ordered and not equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpNEF32OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UEQ: // unordered or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpEQF32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UGT: // unordered or greater than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTF32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UGE: // unordered or greater than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEF32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::ULT: // unordered or less than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTF32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::ULE: // unordered or less than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEF32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UNE: // unordered or not equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpNEF32UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    default:
      return rewriter.notifyMatchFailure(srcOp,
                                         "unhandled arith::CmpFPredicate");
    }
    return success();
  }
};

struct CmpF64OpConversion : OpConversionPattern<arith::CmpFOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::CmpFOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!adaptor.getLhs().getType().isF64()) {
      return failure();
    }
    auto returnType = rewriter.getIntegerType(32);
    switch (srcOp.getPredicate()) {
    case arith::CmpFPredicate::AlwaysFalse: // 0
      rewriter.replaceOpWithNewOp<IREE::VM::ConstI32ZeroOp>(srcOp);
      break;
    case arith::CmpFPredicate::AlwaysTrue: // 1
      rewriter.replaceOpWithNewOp<IREE::VM::ConstI32Op>(srcOp, 1);
      break;
    case arith::CmpFPredicate::UNO: // isnan(lhs) || isnan(rhs)
      rewriter.replaceOpWithNewOp<IREE::VM::OrI32Op>(
          srcOp, returnType,
          rewriter.createOrFold<IREE::VM::CmpNaNF64Op>(
              srcOp.getLoc(), returnType, adaptor.getLhs()),
          rewriter.createOrFold<IREE::VM::CmpNaNF64Op>(
              srcOp.getLoc(), returnType, adaptor.getRhs()));
      break;
    case arith::CmpFPredicate::ORD: // !(isnan(lhs) || isnan(rhs))
      rewriter.replaceOpWithNewOp<IREE::VM::XorI32Op>(
          srcOp, returnType,
          rewriter.createOrFold<IREE::VM::ConstI32Op>(srcOp.getLoc(), 1),
          rewriter.createOrFold<IREE::VM::AndI32Op>(
              srcOp.getLoc(), returnType,
              rewriter.createOrFold<IREE::VM::CmpNaNF64Op>(
                  srcOp.getLoc(), returnType, adaptor.getLhs()),
              rewriter.createOrFold<IREE::VM::CmpNaNF64Op>(
                  srcOp.getLoc(), returnType, adaptor.getRhs())));
      break;
    case arith::CmpFPredicate::OEQ: // ordered and equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpEQF64OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OGT: // ordered and greater than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTF64OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OGE: // ordered and greater than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEF64OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OLT: // ordered and less than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTF64OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::OLE: // ordered and less than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEF64OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::ONE: // ordered and not equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpNEF64OOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UEQ: // unordered or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpEQF64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UGT: // unordered or greater than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTF64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UGE: // unordered or greater than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpGTEF64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::ULT: // unordered or less than
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTF64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::ULE: // unordered or less than or equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpLTEF64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpFPredicate::UNE: // unordered or not equal
      rewriter.replaceOpWithNewOp<IREE::VM::CmpNEF64UOp>(
          srcOp, returnType, adaptor.getLhs(), adaptor.getRhs());
      break;
    default:
      return rewriter.notifyMatchFailure(srcOp,
                                         "unhandled arith::CmpFPredicate");
    }
    return success();
  }
};

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
struct UnaryArithmeticOpConversion final : OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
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
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }
    return success();
  }
};

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
struct BinaryArithmeticOpConversion final : OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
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
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }
    return success();
  }
};

// A narrow integer lives in the low bits of a 32-bit register, so ops that
// read the high bits first extend their operands; the high bits hold a zero or
// sign extension or carries.
template <typename SrcOpTy, typename ExtOpTy>
struct NarrowIntegerOpConversion final : OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(srcOp.getType());
    if (!type || type.getWidth() >= 32) {
      return rewriter.notifyMatchFailure(srcOp, "not a narrow integer");
    }
    Location loc = srcOp.getLoc();
    Type i32 = rewriter.getI32Type();
    Value lhs = ExtOpTy::create(rewriter, loc, i32, srcOp.getLhs());
    Value rhs = ExtOpTy::create(rewriter, loc, i32, srcOp.getRhs());
    Value wide = SrcOpTy::create(rewriter, loc, lhs, rhs);
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(srcOp, type, wide);
    return success();
  }
};

struct NarrowCmpIOpConversion final : OpConversionPattern<arith::CmpIOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::CmpIOp srcOp, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(srcOp.getLhs().getType());
    if (!type || type.getWidth() >= 32) {
      return rewriter.notifyMatchFailure(srcOp, "not a narrow integer");
    }
    bool isSigned = false;
    switch (srcOp.getPredicate()) {
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::sge:
      isSigned = true;
      break;
    default:
      break;
    }
    Location loc = srcOp.getLoc();
    Type i32 = rewriter.getI32Type();
    auto extend = [&rewriter, loc, i32, isSigned](Value value) -> Value {
      if (isSigned) {
        return arith::ExtSIOp::create(rewriter, loc, i32, value);
      }
      return arith::ExtUIOp::create(rewriter, loc, i32, value);
    };
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(srcOp, srcOp.getPredicate(),
                                               extend(srcOp.getLhs()),
                                               extend(srcOp.getRhs()));
    return success();
  }
};

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
struct ShiftArithmeticOpConversion : OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value amount = adaptor.getRhs();
    if (amount.getType().getIntOrFloatBitWidth() > 32) {
      // Shift amounts are always 32-bit in the VM.
      amount = rewriter.createOrFold<arith::TruncIOp>(
          srcOp.getLoc(), rewriter.getI32Type(), amount);
    }
    switch (adaptor.getLhs().getType().getIntOrFloatBitWidth()) {
    case 32:
      rewriter.replaceOpWithNewOp<Dst32OpTy>(srcOp, rewriter.getI32Type(),
                                             adaptor.getLhs(), amount);
      break;
    case 64:
      rewriter.replaceOpWithNewOp<Dst64OpTy>(srcOp, rewriter.getI64Type(),
                                             adaptor.getLhs(), amount);
      break;
    default:
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }
    return success();
  }
};

template <typename OpTy, typename ExtOpTy>
struct IndexCastOpConversion : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(OpTy srcOp, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO(jpienaar): Audit and fix if needed.
    auto srcType = adaptor.getIn().getType();
    auto dstType =
        this->getTypeConverter()->convertType(srcOp.getResult().getType());
    if (srcType == dstType) {
      rewriter.replaceOp(srcOp, adaptor.getOperands());
    } else if (srcType.getIntOrFloatBitWidth() <
               dstType.getIntOrFloatBitWidth()) {
      rewriter.replaceOpWithNewOp<ExtOpTy>(srcOp, dstType, adaptor.getIn());
    } else {
      rewriter.replaceOpWithNewOp<arith::TruncIOp>(srcOp, dstType,
                                                   adaptor.getIn());
    }
    return success();
  }
};

struct ZeroExtendIOpConversion : OpConversionPattern<arith::ExtUIOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::ExtUIOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = dyn_cast<IntegerType>(srcOp.getIn().getType());
    auto dstType = getTypeConverter()->convertType(srcOp.getResult().getType());
    if (!srcType || !dstType || !isa<IntegerType>(dstType)) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported integer extension");
    }
    unsigned srcBits = srcType.getWidth();

    // Other narrow widths share i32 registers but have no dedicated VM cast.
    if (srcBits < 32 && srcBits != 8 && srcBits != 16) {
      if (!dstType.isInteger(32) && !dstType.isInteger(64)) {
        return rewriter.notifyMatchFailure(srcOp, "unsupported extension");
      }
      int64_t mask = (int64_t{1} << srcBits) - 1;
      auto maskedValue = rewriter.createOrFold<IREE::VM::AndI32Op>(
          srcOp.getLoc(), rewriter.getI32Type(), adaptor.getIn(),
          rewriter.createOrFold<IREE::VM::ConstI32Op>(srcOp.getLoc(), mask));
      if (dstType.isInteger(32)) {
        rewriter.replaceOp(srcOp, maskedValue);
      } else {
        rewriter.replaceOpWithNewOp<IREE::VM::ExtI32I64UOp>(srcOp, dstType,
                                                            maskedValue);
      }
    } else if (srcType.isInteger(8) && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI8I32UOp>(srcOp, dstType,
                                                         adaptor.getIn());
    } else if (srcType.isInteger(8) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI8I64UOp>(srcOp, dstType,
                                                         adaptor.getIn());
    } else if (srcType.isInteger(16) && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI16I32UOp>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(16) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI16I64UOp>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(32) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI32I64UOp>(srcOp, dstType,
                                                          adaptor.getIn());
    } else {
      return rewriter.notifyMatchFailure(srcOp, "unsupported zero extension");
    }
    return success();
  }
};

struct SignExtendIOpConversion : OpConversionPattern<arith::ExtSIOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::ExtSIOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = dyn_cast<IntegerType>(srcOp.getIn().getType());
    auto dstType = getTypeConverter()->convertType(srcOp.getResult().getType());
    if (!srcType || !dstType || !isa<IntegerType>(dstType)) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported integer extension");
    }
    unsigned srcBits = srcType.getWidth();

    // Isolate the original sign bit even if arithmetic left nonzero high
    // bits in the register. This also handles carried i1 values correctly.
    if (srcBits < 32 && srcBits != 8 && srcBits != 16) {
      if (!dstType.isInteger(32) && !dstType.isInteger(64)) {
        return rewriter.notifyMatchFailure(srcOp, "unsupported sign extension");
      }
      // Sign extend by shifting left then arithmetic right.
      // This puts the sign bit in the MSB, then propagates it.
      unsigned shiftAmount = 32 - srcBits;
      auto shiftConst = rewriter.createOrFold<IREE::VM::ConstI32Op>(
          srcOp.getLoc(), shiftAmount);
      auto shifted = rewriter.createOrFold<IREE::VM::ShlI32Op>(
          srcOp.getLoc(), rewriter.getI32Type(), adaptor.getIn(), shiftConst);
      Value result = IREE::VM::ShrI32SOp::create(
          rewriter, srcOp.getLoc(), rewriter.getI32Type(), shifted, shiftConst);
      if (dstType.isInteger(64)) {
        result = IREE::VM::ExtI32I64SOp::create(rewriter, srcOp.getLoc(),
                                                dstType, result);
      }
      rewriter.replaceOp(srcOp, result);
    } else if (srcType.isInteger(8) && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI8I32SOp>(srcOp, dstType,
                                                         adaptor.getIn());
    } else if (srcType.isInteger(8) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI8I64SOp>(srcOp, dstType,
                                                         adaptor.getIn());
    } else if (srcType.isInteger(16) && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI16I32SOp>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(16) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI16I64SOp>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(32) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::ExtI32I64SOp>(srcOp, dstType,
                                                          adaptor.getIn());
    } else {
      return rewriter.notifyMatchFailure(srcOp, "unsupported sign extension");
    }
    return success();
  }
};

struct TruncateIOpConversion : OpConversionPattern<arith::TruncIOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::TruncIOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = dyn_cast<IntegerType>(srcOp.getIn().getType());
    auto resultType = dyn_cast<IntegerType>(srcOp.getResult().getType());
    if (!srcType || !resultType) {
      return rewriter.notifyMatchFailure(srcOp, "not a scalar integer cast");
    }
    auto dstType = getTypeConverter()->convertType(resultType);
    if (!dstType) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported integer width");
    }
    unsigned resultBits = resultType.getWidth();

    // Handle sub-byte results (i1, i2, i4) by masking.
    // These are all represented as i32 in VM.
    if (llvm::isPowerOf2_32(resultBits) && resultBits < 8) {
      auto value = adaptor.getIn();
      if (srcType.isInteger(64)) {
        value = rewriter.createOrFold<IREE::VM::TruncI64I32Op>(srcOp.getLoc(),
                                                               dstType, value);
      }
      unsigned mask = (1u << resultBits) - 1;
      rewriter.replaceOpWithNewOp<IREE::VM::AndI32Op>(
          srcOp, dstType, value,
          rewriter.createOrFold<IREE::VM::ConstI32Op>(srcOp.getLoc(), mask));
    } else if (srcType.isInteger(16) && resultType.isInteger(8)) {
      rewriter.replaceOpWithNewOp<IREE::VM::TruncI16I8Op>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(32) && resultType.isInteger(8)) {
      rewriter.replaceOpWithNewOp<IREE::VM::TruncI32I8Op>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(32) && resultType.isInteger(16)) {
      rewriter.replaceOpWithNewOp<IREE::VM::TruncI32I16Op>(srcOp, dstType,
                                                           adaptor.getIn());
    } else if (srcType.isInteger(64) && resultType.isInteger(8)) {
      rewriter.replaceOpWithNewOp<IREE::VM::TruncI64I8Op>(srcOp, dstType,
                                                          adaptor.getIn());
    } else if (srcType.isInteger(64) && resultType.isInteger(16)) {
      rewriter.replaceOpWithNewOp<IREE::VM::TruncI64I16Op>(srcOp, dstType,
                                                           adaptor.getIn());
    } else if (srcType.isInteger(64) && resultType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::TruncI64I32Op>(srcOp, dstType,
                                                           adaptor.getIn());
    } else if (resultBits < 32) {
      Value value = adaptor.getIn();
      if (srcType.isInteger(64)) {
        value = rewriter.createOrFold<IREE::VM::TruncI64I32Op>(srcOp.getLoc(),
                                                               dstType, value);
      }
      int64_t mask = (int64_t{1} << resultBits) - 1;
      rewriter.replaceOpWithNewOp<IREE::VM::AndI32Op>(
          srcOp, dstType, value,
          rewriter.createOrFold<IREE::VM::ConstI32Op>(srcOp.getLoc(), mask));
    } else {
      return rewriter.notifyMatchFailure(srcOp, "unsupported truncation");
    }
    return success();
  }
};

struct ExtendFOpConversion : OpConversionPattern<arith::ExtFOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::ExtFOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = dyn_cast_if_present<FloatType>(srcOp.getIn().getType());
    auto resultType = dyn_cast_if_present<FloatType>(srcOp.getType());
    if (!srcType || !resultType) {
      return failure();
    }
    auto dstType = getTypeConverter()->convertType(resultType);
    auto srcBits = srcType.getWidth();
    auto resultBits = resultType.getWidth();
    if (srcBits != 32 || resultBits != 64) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported extf conversion");
    }
    rewriter.replaceOpWithNewOp<IREE::VM::ExtF32F64Op>(srcOp, dstType,
                                                       adaptor.getIn());
    return success();
  }
};

struct TruncateFOpConversion final : OpConversionPattern<arith::TruncFOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::TruncFOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = dyn_cast_if_present<FloatType>(srcOp.getIn().getType());
    auto resultType = dyn_cast_if_present<FloatType>(srcOp.getType());
    if (!srcType || !resultType || !srcType.isF64() || !resultType.isF32()) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported truncf conversion");
    }
    auto roundingMode = srcOp.getRoundingModeAttr();
    if (roundingMode &&
        roundingMode.getValue() != arith::RoundingMode::to_nearest_even) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported truncf rounding mode");
    }

    auto dstType = getTypeConverter()->convertType(resultType);
    if (!dstType || !dstType.isF32()) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported result type");
    }
    Value input = adaptor.getIn();
    if (input.getType().isF32()) {
      rewriter.replaceOp(srcOp, input);
      return success();
    }
    if (!input.getType().isF64()) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported input type");
    }
    rewriter.replaceOpWithNewOp<IREE::VM::TruncF64F32Op>(srcOp, dstType, input);
    return success();
  }
};

struct SIToFPOpConversion final : OpConversionPattern<arith::SIToFPOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::SIToFPOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto input = srcOp.getIn();
    auto srcType = input.getType();
    auto resultType = getTypeConverter()->convertType(srcOp.getType());

    if (!resultType || !(resultType.isF32() || resultType.isF64())) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }

    if (srcType.isSignedInteger(64) || srcType.isSignlessInteger(64)) {
      if (resultType.isF32()) {
        rewriter.replaceOpWithNewOp<IREE::VM::CastSI64F32Op>(srcOp, resultType,
                                                             input);
      } else {
        rewriter.replaceOpWithNewOp<IREE::VM::CastSI64F64Op>(srcOp, resultType,
                                                             input);
      }
      return success();
    }

    unsigned srcBits = srcType.getIntOrFloatBitWidth();
    if (srcBits > 32) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported integer width");
    }
    if (resultType.isF64()) {
      input = arith::ExtSIOp::create(rewriter, srcOp.getLoc(),
                                     IntegerType::get(this->getContext(), 64),
                                     input);
      rewriter.replaceOpWithNewOp<IREE::VM::CastSI64F64Op>(srcOp, resultType,
                                                           input);
      return success();
    }
    if (srcBits < 32) {
      input = arith::ExtSIOp::create(rewriter, srcOp.getLoc(),
                                     IntegerType::get(this->getContext(), 32),
                                     input);
    }

    rewriter.replaceOpWithNewOp<IREE::VM::CastSI32F32Op>(srcOp, resultType,
                                                         input);
    return success();
  }
};

struct UIToFPOpConversion final : OpConversionPattern<arith::UIToFPOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::UIToFPOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto input = srcOp.getIn();
    auto srcType = input.getType();
    auto resultType = getTypeConverter()->convertType(srcOp.getType());

    if (!resultType || !(resultType.isF32() || resultType.isF64())) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }

    if (srcType.isUnsignedInteger(64) || srcType.isSignlessInteger(64)) {
      if (resultType.isF32()) {
        rewriter.replaceOpWithNewOp<IREE::VM::CastUI64F32Op>(srcOp, resultType,
                                                             input);
        return success();
      }

      rewriter.replaceOpWithNewOp<IREE::VM::CastUI64F64Op>(srcOp, resultType,
                                                           input);
      return success();
    }

    unsigned srcBits = srcType.getIntOrFloatBitWidth();
    if (srcBits > 32) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported integer width");
    }
    if (resultType.isF64()) {
      input = arith::ExtUIOp::create(rewriter, srcOp.getLoc(),
                                     IntegerType::get(this->getContext(), 64),
                                     input);
      rewriter.replaceOpWithNewOp<IREE::VM::CastUI64F64Op>(srcOp, resultType,
                                                           input);
      return success();
    }
    if (srcBits < 32) {
      input = arith::ExtUIOp::create(rewriter, srcOp.getLoc(),
                                     IntegerType::get(this->getContext(), 32),
                                     input);
    }

    rewriter.replaceOpWithNewOp<IREE::VM::CastUI32F32Op>(srcOp, resultType,
                                                         input);
    return success();
  }
};

template <typename CeilOp, typename FloorOp, typename CmpLTOp,
          typename SelectOp, typename ZeroOp>
static Value truncateFloat(Location loc, Value input,
                           ConversionPatternRewriter &rewriter) {
  Type type = input.getType();
  auto zero = ZeroOp::create(rewriter, loc);
  auto negative =
      CmpLTOp::create(rewriter, loc, rewriter.getI32Type(), input, zero);
  auto ceil = CeilOp::create(rewriter, loc, type, input);
  auto floor = FloorOp::create(rewriter, loc, type, input);
  return SelectOp::create(rewriter, loc, type, negative, ceil, floor);
}

// vm.cast.f64.ui64 rounds through a signed integer, so values from 2^63 up
// convert without 2^63 and get the top bit back.
static Value castF64ToUI64(Location loc, Value input,
                           ConversionPatternRewriter &rewriter) {
  Type i32Type = rewriter.getI32Type();
  Type i64Type = rewriter.getI64Type();
  Value limit = IREE::VM::ConstF64Op::create(rewriter, loc,
                                             rewriter.getF64FloatAttr(0x1p63));
  Value upper =
      IREE::VM::CmpLTEF64OOp::create(rewriter, loc, i32Type, limit, input);
  Value dropped =
      IREE::VM::SubF64Op::create(rewriter, loc, input.getType(), input, limit);
  Value low = IREE::VM::SelectF64Op::create(rewriter, loc, input.getType(),
                                            upper, dropped, input);
  Value integer = IREE::VM::CastF64UI64Op::create(rewriter, loc, i64Type, low);
  Value topBit = IREE::VM::ConstI64Op::create(
      rewriter, loc, std::numeric_limits<int64_t>::min());
  Value restored =
      IREE::VM::XorI64Op::create(rewriter, loc, i64Type, integer, topBit);
  return IREE::VM::SelectI64Op::create(rewriter, loc, i64Type, upper, restored,
                                       integer);
}

template <typename SourceOp, bool isUnsigned>
struct FPToIntegerOpConversion final : OpConversionPattern<SourceOp> {
  using Base = OpConversionPattern<SourceOp>;
  using Base::Base;
  using OpAdaptor = typename SourceOp::Adaptor;

  LogicalResult
  matchAndRewrite(SourceOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getIn();
    Type sourceType = input.getType();
    // This uses the resultType rather than dstType as any truncation
    // required will be handled via interpretation by consumer.
    Type resultType =
        this->getTypeConverter()->convertType(srcOp.getResult().getType());
    if ((!sourceType.isF32() && !sourceType.isF64()) || !resultType ||
        (!resultType.isInteger(32) && !resultType.isInteger(64))) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }

    // VM casts round away at ties; Arith requires rounding toward zero.
    Location loc = srcOp.getLoc();
    Value result;
    if (sourceType.isF32()) {
      input = truncateFloat<IREE::VM::CeilF32Op, IREE::VM::FloorF32Op,
                            IREE::VM::CmpLTF32OOp, IREE::VM::SelectF32Op,
                            IREE::VM::ConstF32ZeroOp>(loc, input, rewriter);
      if (resultType.isInteger(32)) {
        if constexpr (isUnsigned) {
          result =
              IREE::VM::CastF32UI32Op::create(rewriter, loc, resultType, input);
        } else {
          result =
              IREE::VM::CastF32SI32Op::create(rewriter, loc, resultType, input);
        }
      } else {
        if constexpr (isUnsigned) {
          result =
              IREE::VM::CastF32UI64Op::create(rewriter, loc, resultType, input);
        } else {
          result =
              IREE::VM::CastF32SI64Op::create(rewriter, loc, resultType, input);
        }
      }
    } else {
      input = truncateFloat<IREE::VM::CeilF64Op, IREE::VM::FloorF64Op,
                            IREE::VM::CmpLTF64OOp, IREE::VM::SelectF64Op,
                            IREE::VM::ConstF64ZeroOp>(loc, input, rewriter);
      if constexpr (isUnsigned) {
        result = resultType.isInteger(64)
                     ? castF64ToUI64(loc, input, rewriter)
                     : IREE::VM::CastF64UI64Op::create(
                           rewriter, loc, rewriter.getI64Type(), input);
      } else {
        result = IREE::VM::CastF64SI64Op::create(rewriter, loc,
                                                 rewriter.getI64Type(), input);
      }
      if (resultType.isInteger(32)) {
        result =
            IREE::VM::TruncI64I32Op::create(rewriter, loc, resultType, result);
      }
    }
    rewriter.replaceOp(srcOp, result);
    return success();
  }
};

using FPToSIOpConversion = FPToIntegerOpConversion<arith::FPToSIOp, false>;
using FPToUIOpConversion = FPToIntegerOpConversion<arith::FPToUIOp, true>;

template <typename RemOp, typename AbsOp, typename NegOp, typename AddOp,
          typename CmpLTOp, typename CmpNZOp, typename SelectOp,
          typename ZeroOp>
static Value buildTruncatingRemainder(Location loc, Value lhs, Value rhs,
                                      ConversionPatternRewriter &rewriter) {
  Type type = lhs.getType();
  Type i32Type = rewriter.getI32Type();
  auto remainder = RemOp::create(rewriter, loc, type, lhs, rhs);
  auto zero = ZeroOp::create(rewriter, loc);
  auto lhsNegative = CmpLTOp::create(rewriter, loc, i32Type, lhs, zero);
  auto remainderNegative =
      CmpLTOp::create(rewriter, loc, i32Type, remainder, zero);
  auto differentSigns = IREE::VM::XorI32Op::create(
      rewriter, loc, i32Type, lhsNegative, remainderNegative);
  auto nonzero = CmpNZOp::create(rewriter, loc, i32Type, remainder);
  auto adjust = IREE::VM::AndI32Op::create(rewriter, loc, i32Type,
                                           differentSigns, nonzero);
  auto magnitude = AbsOp::create(rewriter, loc, type, rhs);
  auto negativeMagnitude = NegOp::create(rewriter, loc, type, magnitude);
  auto signedDivisor = SelectOp::create(rewriter, loc, type, lhsNegative,
                                        negativeMagnitude, magnitude);
  auto adjusted = AddOp::create(rewriter, loc, type, remainder, signedDivisor);
  return SelectOp::create(rewriter, loc, type, adjust, adjusted, remainder);
}

struct RemFOpConversion final : OpConversionPattern<arith::RemFOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::RemFOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = adaptor.getLhs().getType();
    if (!type.isF32() && !type.isF64()) {
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }
    // Correct the sign of IEEE remainder to obtain truncating remainder.
    Value result;
    if (type.isF32()) {
      result = buildTruncatingRemainder<
          IREE::VM::RemF32Op, IREE::VM::AbsF32Op, IREE::VM::NegF32Op,
          IREE::VM::AddF32Op, IREE::VM::CmpLTF32OOp, IREE::VM::CmpNZF32OOp,
          IREE::VM::SelectF32Op, IREE::VM::ConstF32ZeroOp>(
          srcOp.getLoc(), adaptor.getLhs(), adaptor.getRhs(), rewriter);
    } else {
      result = buildTruncatingRemainder<
          IREE::VM::RemF64Op, IREE::VM::AbsF64Op, IREE::VM::NegF64Op,
          IREE::VM::AddF64Op, IREE::VM::CmpLTF64OOp, IREE::VM::CmpNZF64OOp,
          IREE::VM::SelectF64Op, IREE::VM::ConstF64ZeroOp>(
          srcOp.getLoc(), adaptor.getLhs(), adaptor.getRhs(), rewriter);
    }
    rewriter.replaceOp(srcOp, result);
    return success();
  }
};

// vm.max/vm.min return the left operand on NaN; maxnumf/minnumf want the other.
template <typename MinMaxOp, typename CmpNaNOp, typename SelectOp>
static Value buildNumericMinMax(Location loc, Value lhs, Value rhs,
                                ConversionPatternRewriter &rewriter) {
  Type type = lhs.getType();
  Type i32Type = rewriter.getI32Type();
  Value result = MinMaxOp::create(rewriter, loc, type, lhs, rhs);
  Value rhsNaN = CmpNaNOp::create(rewriter, loc, i32Type, rhs);
  result = SelectOp::create(rewriter, loc, type, rhsNaN, lhs, result);
  Value lhsNaN = CmpNaNOp::create(rewriter, loc, i32Type, lhs);
  return SelectOp::create(rewriter, loc, type, lhsNaN, rhs, result);
}

template <typename SrcOpTy, typename Dst32OpTy, typename Dst64OpTy>
struct NumericMinMaxOpConversion final : OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(SrcOpTy srcOp, typename SrcOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = adaptor.getLhs().getType();
    Value result;
    if (type.isF32()) {
      result = buildNumericMinMax<Dst32OpTy, IREE::VM::CmpNaNF32Op,
                                  IREE::VM::SelectF32Op>(
          srcOp.getLoc(), adaptor.getLhs(), adaptor.getRhs(), rewriter);
    } else if (type.isF64()) {
      result = buildNumericMinMax<Dst64OpTy, IREE::VM::CmpNaNF64Op,
                                  IREE::VM::SelectF64Op>(
          srcOp.getLoc(), adaptor.getLhs(), adaptor.getRhs(), rewriter);
    } else {
      return rewriter.notifyMatchFailure(srcOp, "unsupported type");
    }
    rewriter.replaceOp(srcOp, result);
    return success();
  }
};

struct BitcastOpConversion : OpConversionPattern<arith::BitcastOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::BitcastOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = srcOp.getIn().getType();
    auto dstType = srcOp.getResult().getType();
    auto convertedSrcType = getTypeConverter()->convertType(srcType);
    auto resultType = getTypeConverter()->convertType(dstType);

    // If both source and destination types convert to the same type,
    // the bitcast is a no-op (e.g., f8 -> i8 both become i32).
    if (convertedSrcType == resultType) {
      rewriter.replaceOp(srcOp, adaptor.getOperands()[0]);
      return success();
    }

    if (srcType.isF32() && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::BitcastF32I32Op>(
          srcOp, resultType, adaptor.getOperands()[0]);
    } else if (srcType.isInteger(32) && dstType.isF32()) {
      rewriter.replaceOpWithNewOp<IREE::VM::BitcastI32F32Op>(
          srcOp, resultType, adaptor.getOperands()[0]);
    } else if (srcType.isF64() && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::BitcastF64I64Op>(
          srcOp, resultType, adaptor.getOperands()[0]);
    } else if (srcType.isInteger(64) && dstType.isF64()) {
      rewriter.replaceOpWithNewOp<IREE::VM::BitcastI64F64Op>(
          srcOp, resultType, adaptor.getOperands()[0]);
    } else {
      return rewriter.notifyMatchFailure(srcOp, "unsupported bitcast");
    }
    return success();
  }
};

struct SelectOpConversion : OpConversionPattern<arith::SelectOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::SelectOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto valueType = adaptor.getTrueValue().getType();
    if (valueType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<IREE::VM::SelectI32Op>(
          srcOp, valueType, adaptor.getCondition(), adaptor.getTrueValue(),
          adaptor.getFalseValue());
      return success();
    } else if (valueType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<IREE::VM::SelectI64Op>(
          srcOp, valueType, adaptor.getCondition(), adaptor.getTrueValue(),
          adaptor.getFalseValue());
      return success();
    } else if (valueType.isF32()) {
      rewriter.replaceOpWithNewOp<IREE::VM::SelectF32Op>(
          srcOp, valueType, adaptor.getCondition(), adaptor.getTrueValue(),
          adaptor.getFalseValue());
      return success();
    } else if (valueType.isF64()) {
      rewriter.replaceOpWithNewOp<IREE::VM::SelectF64Op>(
          srcOp, valueType, adaptor.getCondition(), adaptor.getTrueValue(),
          adaptor.getFalseValue());
      return success();
    } else if (isa<IREE::VM::RefType>(valueType)) {
      rewriter.replaceOpWithNewOp<IREE::VM::SelectRefOp>(
          srcOp, valueType, adaptor.getCondition(), adaptor.getTrueValue(),
          adaptor.getFalseValue());
      return success();
    } else {
      return rewriter.notifyMatchFailure(srcOp,
                                         "unsupported select element type");
    }
  }
};

} // namespace

void populateArithToVMPatterns(MLIRContext *context,
                               TypeConverter &typeConverter,
                               RewritePatternSet &patterns) {
  // TODO(#2878): figure out how to pass the type converter in a supported way.
  // Right now if we pass the type converter as the first argument - triggering
  // the ConversionPattern stuff - it'll do weird things.
  patterns.insert<ConstantOpConversion>(context, typeConverter);

  // Comparison.
  patterns.insert<CmpI32OpConversion, CmpI64OpConversion, CmpF32OpConversion,
                  CmpF64OpConversion, SelectOpConversion>(typeConverter,
                                                          context);

  // Casting and conversion.
  patterns.insert<IndexCastOpConversion<arith::IndexCastOp, arith::ExtSIOp>,
                  IndexCastOpConversion<arith::IndexCastUIOp, arith::ExtUIOp>,
                  ZeroExtendIOpConversion, SignExtendIOpConversion,
                  ExtendFOpConversion, TruncateFOpConversion,
                  TruncateIOpConversion>(typeConverter, context);

  // Integer arithmetic ops.
  patterns
      .insert<BinaryArithmeticOpConversion<arith::AddIOp, IREE::VM::AddI32Op,
                                           IREE::VM::AddI64Op>,
              BinaryArithmeticOpConversion<arith::DivSIOp, IREE::VM::DivI32SOp,
                                           IREE::VM::DivI64SOp>,
              BinaryArithmeticOpConversion<arith::DivUIOp, IREE::VM::DivI32UOp,
                                           IREE::VM::DivI64UOp>,
              BinaryArithmeticOpConversion<arith::MulIOp, IREE::VM::MulI32Op,
                                           IREE::VM::MulI64Op>,
              BinaryArithmeticOpConversion<arith::RemSIOp, IREE::VM::RemI32SOp,
                                           IREE::VM::RemI64SOp>,
              BinaryArithmeticOpConversion<arith::RemUIOp, IREE::VM::RemI32UOp,
                                           IREE::VM::RemI64UOp>,
              BinaryArithmeticOpConversion<arith::MinSIOp, IREE::VM::MinI32SOp,
                                           IREE::VM::MinI64SOp>,
              BinaryArithmeticOpConversion<arith::MinUIOp, IREE::VM::MinI32UOp,
                                           IREE::VM::MinI64UOp>,
              BinaryArithmeticOpConversion<arith::MaxSIOp, IREE::VM::MaxI32SOp,
                                           IREE::VM::MaxI64SOp>,
              BinaryArithmeticOpConversion<arith::MaxUIOp, IREE::VM::MaxI32UOp,
                                           IREE::VM::MaxI64UOp>,
              BinaryArithmeticOpConversion<arith::SubIOp, IREE::VM::SubI32Op,
                                           IREE::VM::SubI64Op>,
              BinaryArithmeticOpConversion<arith::AndIOp, IREE::VM::AndI32Op,
                                           IREE::VM::AndI64Op>,
              BinaryArithmeticOpConversion<arith::OrIOp, IREE::VM::OrI32Op,
                                           IREE::VM::OrI64Op>,
              BinaryArithmeticOpConversion<arith::XOrIOp, IREE::VM::XorI32Op,
                                           IREE::VM::XorI64Op>>(typeConverter,
                                                                context);

  // Floating-point arithmetic ops.
  patterns.insert<
      BinaryArithmeticOpConversion<arith::AddFOp, IREE::VM::AddF32Op,
                                   IREE::VM::AddF64Op>,
      BinaryArithmeticOpConversion<arith::DivFOp, IREE::VM::DivF32Op,
                                   IREE::VM::DivF64Op>,
      BinaryArithmeticOpConversion<arith::MulFOp, IREE::VM::MulF32Op,
                                   IREE::VM::MulF64Op>,
      UnaryArithmeticOpConversion<arith::NegFOp, IREE::VM::NegF32Op,
                                  IREE::VM::NegF64Op>,
      RemFOpConversion,
      BinaryArithmeticOpConversion<arith::SubFOp, IREE::VM::SubF32Op,
                                   IREE::VM::SubF64Op>,
      BinaryArithmeticOpConversion<arith::MinimumFOp, IREE::VM::MinF32Op,
                                   IREE::VM::MinF64Op>,
      BinaryArithmeticOpConversion<arith::MaximumFOp, IREE::VM::MaxF32Op,
                                   IREE::VM::MaxF64Op>,
      NumericMinMaxOpConversion<arith::MinNumFOp, IREE::VM::MinF32Op,
                                IREE::VM::MinF64Op>,
      NumericMinMaxOpConversion<arith::MaxNumFOp, IREE::VM::MaxF32Op,
                                IREE::VM::MaxF64Op>>(typeConverter, context);

  // Floating-point conversion ops.
  patterns.insert<SIToFPOpConversion, UIToFPOpConversion, FPToSIOpConversion,
                  FPToUIOpConversion, BitcastOpConversion>(typeConverter,
                                                           context);

  // Narrow integer ops that read the high bits, ahead of the 32-bit patterns.
  patterns.insert<NarrowIntegerOpConversion<arith::DivUIOp, arith::ExtUIOp>,
                  NarrowIntegerOpConversion<arith::RemUIOp, arith::ExtUIOp>,
                  NarrowIntegerOpConversion<arith::ShRUIOp, arith::ExtUIOp>,
                  NarrowIntegerOpConversion<arith::MinUIOp, arith::ExtUIOp>,
                  NarrowIntegerOpConversion<arith::MaxUIOp, arith::ExtUIOp>,
                  NarrowIntegerOpConversion<arith::DivSIOp, arith::ExtSIOp>,
                  NarrowIntegerOpConversion<arith::RemSIOp, arith::ExtSIOp>,
                  NarrowIntegerOpConversion<arith::ShRSIOp, arith::ExtSIOp>,
                  NarrowIntegerOpConversion<arith::MinSIOp, arith::ExtSIOp>,
                  NarrowIntegerOpConversion<arith::MaxSIOp, arith::ExtSIOp>,
                  NarrowCmpIOpConversion>(typeConverter, context,
                                          /*benefit=*/2);

  // Shift ops.
  patterns
      .insert<ShiftArithmeticOpConversion<arith::ShLIOp, IREE::VM::ShlI32Op,
                                          IREE::VM::ShlI64Op>,
              ShiftArithmeticOpConversion<arith::ShRSIOp, IREE::VM::ShrI32SOp,
                                          IREE::VM::ShrI64SOp>,
              ShiftArithmeticOpConversion<arith::ShRUIOp, IREE::VM::ShrI32UOp,
                                          IREE::VM::ShrI64UOp>>(typeConverter,
                                                                context);
}

} // namespace mlir::iree_compiler
