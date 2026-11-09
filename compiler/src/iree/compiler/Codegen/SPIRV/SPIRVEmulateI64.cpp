// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
// This file implements a pass to emulate 64-bit integer operations with 32-bit
// ones.
//
//===----------------------------------------------------------------------===//

#include <utility>

#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/SPIRV/Passes.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Arith/Transforms/WideIntEmulationConverter.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-spirv-emulate-i64"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_SPIRVEMULATEI64PASS
#include "iree/compiler/Codegen/SPIRV/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Conversion patterns
//===----------------------------------------------------------------------===//

struct ConvertHalInterfaceBindingSubspan final
    : OpConversionPattern<IREE::HAL::InterfaceBindingSubspanOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceBindingSubspanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultTy = getTypeConverter()->convertType(op.getType());
    if (!newResultTy) {
      return rewriter.notifyMatchFailure(
          op->getLoc(),
          llvm::formatv("failed to legalize memref type: {}", op.getType()));
    }

    auto newOp =
        rewriter.replaceOpWithNewOp<IREE::HAL::InterfaceBindingSubspanOp>(
            op, newResultTy, adaptor.getLayout(), adaptor.getBinding(),
            adaptor.getByteOffset(), adaptor.getDynamicDims(),
            adaptor.getAlignmentAttr(), adaptor.getDescriptorFlagsAttr());
    LLVM_DEBUG(llvm::dbgs()
               << "WideIntegerEmulation: new op: " << newOp << "\n");
    (void)newOp;
    return success();
  }
};

/// Rewrite away assumptions on integers. If the input to the operation is the
/// result of an extui (so usually it's an i32 that's been extended to an i64)
/// we port the assumptions over to the underlying 32-bit value. Otherwise, if
/// there's a type conversion, we drop the assumptions.
struct ConvertUtilAssumeIntOp final
    : OpConversionPattern<IREE::Util::AssumeIntOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(IREE::Util::AssumeIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> replacements;
    SmallVector<Value> newArgs;
    SmallVector<ArrayAttr> newAssumptions;
    for (auto [result, oldArg, newArg, assumeList] :
         llvm::zip_equal(op.getResults(), op.getOperands(),
                         adaptor.getOperands(), op.getAssumptions())) {
      if (auto isExt = oldArg.getDefiningOp<arith::ExtUIOp>()) {
        Value smallerOp = rewriter.getRemappedValue(isExt.getIn());
        newArgs.push_back(smallerOp);
        newAssumptions.push_back(cast<ArrayAttr>(assumeList));
        replacements.push_back(nullptr);
      } else if (oldArg.getType() == newArg.getType()) {
        newArgs.push_back(newArg);
        newAssumptions.push_back(cast<ArrayAttr>(assumeList));
        replacements.push_back(nullptr);
      } else {
        replacements.push_back(newArg);
      }
    }

    if (!newArgs.empty()) {
      auto newOp = IREE::Util::AssumeIntOp::create(rewriter, op.getLoc(),
                                                   newArgs, newAssumptions);
      LLVM_DEBUG(llvm::dbgs()
                 << "WideIntegerEmulation: new op: " << newOp << "\n");

      unsigned replacementLoc = 0;
      for (auto result : newOp.getResults()) {
        while (replacements[replacementLoc] != nullptr) {
          replacementLoc++;
        }
        Value replacement = result;
        Type newType = getTypeConverter()->convertType(
            op.getResult(replacementLoc).getType());
        if (auto vecType = dyn_cast_if_present<VectorType>(newType)) {
          Value zeros = arith::ConstantOp::create(
              rewriter, op.getLoc(), newType, rewriter.getZeroAttr(newType));
          replacement = vector::InsertOp::create(rewriter, op.getLoc(), result,
                                                 zeros, ArrayRef<int64_t>{0});
        }
        replacements[replacementLoc] = replacement;
      }
    }

    rewriter.replaceOp(op, replacements);
    return success();
  }
};

// Tensor constants remain tensors until final SPIR-V conversion. Preserve both
// words of each extracted i64 instead of requesting an unresolved scalar cast.
struct ConvertConstantTensorExtract final
    : OpConversionPattern<tensor::ExtractOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(tensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    DenseIntElementsAttr constant;
    if (!op.getType().isInteger(64) ||
        !matchPattern(op.getTensor(), m_Constant(&constant))) {
      return rewriter.notifyMatchFailure(op,
                                         "not a constant i64 tensor extract");
    }
    auto resultType = getTypeConverter()->convertType<VectorType>(op.getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op,
                                         "expected an emulated integer type");
    }
    Type wordType = resultType.getElementType();
    unsigned wordWidthInBits = wordType.getIntOrFloatBitWidth();
    bool fitsSignedWord = llvm::all_of(
        constant.getValues<APInt>(), [wordWidthInBits](const APInt &value) {
          return value.isSignedIntN(wordWidthInBits);
        });
    auto lowAttr =
        constant.mapValues(wordType, [wordWidthInBits](const APInt &value) {
          return value.trunc(wordWidthInBits);
        });
    Location loc = op.getLoc();
    Value lowTensor = arith::ConstantOp::create(rewriter, loc, lowAttr);
    Value low = tensor::ExtractOp::create(rewriter, loc, lowTensor,
                                          adaptor.getIndices());
    Value high;
    if (fitsSignedWord) {
      // A signed word needs only one table read; its high word is the sign.
      Value shift = arith::ConstantIntOp::create(
          rewriter, loc, wordWidthInBits - 1, wordWidthInBits);
      high = arith::ShRSIOp::create(rewriter, loc, low, shift);
    } else {
      auto highAttr =
          constant.mapValues(wordType, [wordWidthInBits](const APInt &value) {
            return value.lshr(wordWidthInBits).trunc(wordWidthInBits);
          });
      Value highTensor = arith::ConstantOp::create(rewriter, loc, highAttr);
      high = tensor::ExtractOp::create(rewriter, loc, highTensor,
                                       adaptor.getIndices());
    }
    rewriter.replaceOpWithNewOp<vector::FromElementsOp>(op, resultType,
                                                        ValueRange{low, high});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Rewrite patterns
//===----------------------------------------------------------------------===//

// Tries to flatten `type` to a 1-D vector type. Returns `nullptr` on failure.
static VectorType flattenVectorType(Type type) {
  auto vecTy = dyn_cast<VectorType>(type);
  if (!vecTy) {
    return nullptr;
  }

  if (vecTy.isScalable() || vecTy.getRank() <= 1) {
    return nullptr;
  }

  int64_t totalElements = vecTy.getNumElements();
  return VectorType::get(llvm::ArrayRef(totalElements), vecTy.getElementType());
}

// Flattens 2+-D elementwise vector ops into ops over 1-D vectors by inserting
// shape casts, e.g.:
// ```mlir
// %x = arith.muli %a, %b : vector<4x1xi32>
//  ==>
// %flat_a = vector.shape_cast %a : vector<4x1xi32> to vector<4xi32>
// %flat_b = vector.shape_cast %b : vector<4x1xi32> to vector<4xi32>
// %flat_x = arith.muli %flat_a, %flat_b : vector<4xi32>
// %x = vector.shape_cast %flat_x : vector<4xi32> to vector<4x1xi32>
// ```
//
// The shape casts cancel out and can be removed by subsequent canonicalization
// patterns.
struct FlattenElementwisePattern final : RewritePattern {
  FlattenElementwisePattern(MLIRContext *context, PatternBenefit benefit = 1)
      : RewritePattern(MatchAnyOpTypeTag{}, benefit, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (!OpTrait::hasElementwiseMappableTraits(op)) {
      return failure();
    }

    auto newResultTypes = llvm::to_vector_of<Type>(
        llvm::map_range(op->getResultTypes(), flattenVectorType));
    if (llvm::any_of(newResultTypes, [](Type type) { return !type; })) {
      return failure();
    }

    Location loc = op->getLoc();

    // Shape cast operands.
    auto operands = llvm::to_vector_of<Value, 2>(op->getOperands());
    for (Value &operand : operands) {
      VectorType newOperandTy = flattenVectorType(operand.getType());
      if (!newOperandTy) {
        return failure();
      }

      operand = rewriter.createOrFold<vector::ShapeCastOp>(loc, newOperandTy,
                                                           operand);
    }

    Operation *newOp =
        op->clone(Operation::CloneOptions().withResultTypes(newResultTypes));
    newOp->setOperands(operands);
    rewriter.insert(newOp);

    // Shape cast results.
    for (auto [oldResult, newResult] :
         llvm::zip_equal(op->getResults(), newOp->getResults())) {
      Value cast = vector::ShapeCastOp::create(rewriter, loc,
                                               oldResult.getType(), newResult);
      rewriter.replaceAllUsesWith(oldResult, cast);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

static void
populateIreeI64EmulationPatterns(arith::WideIntEmulationConverter &converter,
                                 RewritePatternSet &patterns) {
  patterns.add<ConvertHalInterfaceBindingSubspan, ConvertUtilAssumeIntOp,
               ConvertConstantTensorExtract>(converter, patterns.getContext());
}

// Integer power tests exponent parity with a signed remainder. For this
// comparison only the low bit matters, including for negative exponents.
// Replace `(x % 2) == 0` with `(x & 1) == 0` before general division
// expansion to avoid its 64-step loop for this parity query.
struct ExpandI64ParityComparison final : OpRewritePattern<arith::CmpIOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::CmpIOp op,
                                PatternRewriter &rewriter) const override {
    Value compared = op.getLhs();
    // Integer range narrowing may truncate the remainder before comparing.
    auto truncate = compared.getDefiningOp<arith::TruncIOp>();
    if (truncate) {
      compared = truncate.getIn();
    }
    auto remainder = compared.getDefiningOp<arith::RemSIOp>();
    APInt divisor;
    if (!remainder || !remainder.getType().isInteger(64) ||
        (op.getPredicate() != arith::CmpIPredicate::eq &&
         op.getPredicate() != arith::CmpIPredicate::ne) ||
        !matchPattern(remainder.getRhs(), m_ConstantInt(&divisor)) ||
        divisor != 2 || !matchPattern(op.getRhs(), m_Zero())) {
      return rewriter.notifyMatchFailure(op, "not an i64 parity comparison");
    }
    Value one = arith::ConstantIntOp::create(rewriter, op.getLoc(), 1, 64);
    Value parity =
        arith::AndIOp::create(rewriter, op.getLoc(), remainder.getLhs(), one);
    if (truncate) {
      parity = arith::TruncIOp::create(rewriter, op.getLoc(),
                                       truncate.getType(), parity);
    }
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, op.getPredicate(), parity,
                                               op.getRhs());
    return success();
  }
};

// Split scalar population counts before wide-integer conversion; each word's
// count fits i32 and their sum is at most 64.
struct ExpandI64PopulationCount final : OpRewritePattern<math::CtPopOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(math::CtPopOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getType().isInteger(64)) {
      return rewriter.notifyMatchFailure(op,
                                         "not a scalar i64 population count");
    }
    Location loc = op.getLoc();
    Value low = arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                        op.getOperand());
    Value shift = arith::ConstantIntOp::create(rewriter, loc, 32, 64);
    Value high = arith::TruncIOp::create(
        rewriter, loc, rewriter.getI32Type(),
        arith::ShRUIOp::create(rewriter, loc, op.getOperand(), shift));
    Value count = arith::AddIOp::create(
        rewriter, loc, math::CtPopOp::create(rewriter, loc, low),
        math::CtPopOp::create(rewriter, loc, high));
    rewriter.replaceOpWithNewOp<arith::ExtUIOp>(op, rewriter.getI64Type(),
                                                count);
    return success();
  }
};

/// Returns (quotient, remainder) of i64 |numerator| / |denominator| as
/// unsigned values, one bit per step, in ops wide integer emulation supports.
static std::pair<Value, Value> buildUnsignedDivRem(OpBuilder &builder,
                                                   Location loc,
                                                   Value numerator,
                                                   Value denominator) {
  Type i64Type = builder.getI64Type();
  Type i32Type = builder.getI32Type();
  auto buildI64Constant = [&builder, loc, i64Type](int64_t value) -> Value {
    return arith::ConstantIntOp::create(builder, loc, i64Type, value);
  };
  Value zero = buildI64Constant(0);
  Value one = buildI64Constant(1);
  Value lb = arith::ConstantIntOp::create(builder, loc, i32Type, 0);
  Value ub = arith::ConstantIntOp::create(builder, loc, i32Type, 64);
  Value step = arith::ConstantIntOp::create(builder, loc, i32Type, 1);
  auto loop = scf::ForOp::create(
      builder, loc, lb, ub, step, ValueRange{zero, zero},
      [i64Type, i32Type, numerator, denominator,
       one](OpBuilder &b, Location l, Value iv, ValueRange iterArgs) {
        Value quotient = iterArgs[0];
        Value remainder = iterArgs[1];
        Value bit = arith::ExtUIOp::create(
            b, l, i64Type,
            arith::SubIOp::create(
                b, l, arith::ConstantIntOp::create(b, l, i32Type, 63), iv));
        Value numeratorBit = arith::AndIOp::create(
            b, l, arith::ShRUIOp::create(b, l, numerator, bit), one);
        Value shifted = arith::OrIOp::create(
            b, l, arith::ShLIOp::create(b, l, remainder, one), numeratorBit);
        Value fits = arith::CmpIOp::create(b, l, arith::CmpIPredicate::uge,
                                           shifted, denominator);
        Value nextRemainder = arith::SelectOp::create(
            b, l, fits, arith::SubIOp::create(b, l, shifted, denominator),
            shifted);
        Value nextQuotient = arith::SelectOp::create(
            b, l, fits,
            arith::OrIOp::create(b, l, quotient,
                                 arith::ShLIOp::create(b, l, one, bit)),
            quotient);
        scf::YieldOp::create(b, l, ValueRange{nextQuotient, nextRemainder});
      });
  return {loop.getResult(0), loop.getResult(1)};
}

// Divide unsigned magnitudes, then apply quotient and remainder signs.
// Division by zero and signed division overflow retain the source operations'
// undefined behaviour.
static std::pair<Value, Value> buildSignedDivRem(OpBuilder &builder,
                                                 Location loc, Value numerator,
                                                 Value denominator) {
  Type i64Type = builder.getI64Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i64Type, 0);
  Value numeratorNegative = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::slt, numerator, zero);
  Value denominatorNegative = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::slt, denominator, zero);
  auto buildConditionalNegation = [&builder, loc,
                                   zero](Value value, Value negative) -> Value {
    return arith::SelectOp::create(
        builder, loc, negative,
        arith::SubIOp::create(builder, loc, zero, value), value);
  };
  auto [quotient, remainder] = buildUnsignedDivRem(
      builder, loc, buildConditionalNegation(numerator, numeratorNegative),
      buildConditionalNegation(denominator, denominatorNegative));
  Value quotientNegative = arith::XOrIOp::create(
      builder, loc, numeratorNegative, denominatorNegative);
  return {buildConditionalNegation(quotient, quotientNegative),
          buildConditionalNegation(remainder, numeratorNegative)};
}

// Expand scalar division before wide-integer conversion. The emitted loop
// contains only arithmetic and region operations supported by that conversion.
static void expandUnsupportedI64Division(FunctionOpInterface function) {
  SmallVector<Operation *> divisions;
  function.walk([&divisions](Operation *op) {
    if (isa<arith::DivUIOp, arith::RemUIOp, arith::DivSIOp, arith::RemSIOp>(
            op) &&
        op->getResult(0).getType().isInteger(64)) {
      divisions.push_back(op);
    }
  });
  IRRewriter rewriter(function.getContext());
  for (Operation *op : divisions) {
    rewriter.setInsertionPoint(op);
    Value numerator = op->getOperand(0);
    Value denominator = op->getOperand(1);
    bool isUnsigned = isa<arith::DivUIOp, arith::RemUIOp>(op);
    auto [quotient, remainder] =
        isUnsigned
            ? buildUnsignedDivRem(rewriter, op->getLoc(), numerator,
                                  denominator)
            : buildSignedDivRem(rewriter, op->getLoc(), numerator, denominator);
    bool isDivision = isa<arith::DivUIOp, arith::DivSIOp>(op);
    rewriter.replaceOp(op, isDivision ? quotient : remainder);
  }
}

// Wide-integer shift expansion forms a cross-word shift by 32 when the
// original amount is zero. Handle that identity explicitly before conversion.
// This runs once: a greedy pattern would repeatedly wrap its own stand-in.
static void guardZeroWideShifts(FunctionOpInterface function) {
  SmallVector<Operation *> shifts;
  function.walk([&shifts](Operation *op) {
    if (!isa<arith::ShLIOp, arith::ShRUIOp, arith::ShRSIOp>(op) ||
        !getElementTypeOrSelf(op->getResult(0).getType()).isInteger(64)) {
      return;
    }
    APInt amount;
    if (matchPattern(op->getOperand(1), m_ConstantInt(&amount)) &&
        !amount.isZero()) {
      return;
    }
    shifts.push_back(op);
  });
  IRRewriter rewriter(function.getContext());
  for (Operation *shift : shifts) {
    Value operand = shift->getOperand(0);
    Value amount = shift->getOperand(1);
    APInt constantAmount;
    if (matchPattern(amount, m_ConstantInt(&constantAmount))) {
      rewriter.replaceOp(shift, operand);
      continue;
    }
    Location loc = shift->getLoc();
    rewriter.setInsertionPoint(shift);
    Type type = amount.getType();
    Value isZero = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::eq, amount,
        createScalarOrSplatConstant(rewriter, loc, type, 0));
    Value standIn = arith::SelectOp::create(
        rewriter, loc, isZero,
        createScalarOrSplatConstant(rewriter, loc, type, 1), amount);
    rewriter.modifyOpInPlace(
        shift, [shift, standIn] { shift->setOperand(1, standIn); });
    rewriter.setInsertionPointAfter(shift);
    auto selected = arith::SelectOp::create(rewriter, loc, isZero, operand,
                                            shift->getResult(0));
    shift->getResult(0).replaceAllUsesExcept(selected, selected);
  }
}

static bool supportsI64(IREE::GPU::TargetAttr target) {
  return IREE::GPU::bitEnumContainsAll(target.getWgp().getCompute().getValue(),
                                       IREE::GPU::ComputeBitwidths::Int64);
}

//===----------------------------------------------------------------------===//
// Main pass
//===----------------------------------------------------------------------===//

struct SPIRVEmulateI64Pass final
    : impl::SPIRVEmulateI64PassBase<SPIRVEmulateI64Pass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect, scf::SCFDialect,
                    tensor::TensorDialect, vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::FunctionOpInterface op = getOperation();
    auto target = getGPUTargetAttr(op);
    if (!target) {
      op.emitOpError("requires a GPU target for integer capability selection");
      return signalPassFailure();
    }
    if (supportsI64(target)) {
      return;
    }
    RewritePatternSet expansionPatterns(&getContext());
    expansionPatterns.add<ExpandI64ParityComparison, ExpandI64PopulationCount>(
        &getContext());
    if (failed(applyPatternsGreedily(op, std::move(expansionPatterns)))) {
      return signalPassFailure();
    }
    expandUnsupportedI64Division(op);
    guardZeroWideShifts(op);

    arith::WideIntEmulationConverter typeConverter(32);
    memref::populateMemRefWideIntEmulationConversions(typeConverter);

    MLIRContext *ctx = &getContext();

    // Run the main emulation pass.
    {
      ConversionTarget target(*ctx);
      target.addDynamicallyLegalOp<func::FuncOp>([&typeConverter](
                                                     Operation *op) {
        return typeConverter.isLegal(cast<func::FuncOp>(op).getFunctionType());
      });
      target.addDynamicallyLegalDialect<
          arith::ArithDialect, func::FuncDialect, IREE::HAL::HALDialect,
          memref::MemRefDialect, vector::VectorDialect,
          IREE::Util::UtilDialect>([&typeConverter](Operation *op) {
        bool legal = typeConverter.isLegal(op);
        LLVM_DEBUG(if (!legal) llvm::dbgs()
                   << "WideIntegerEmulation: illegal op: " << *op << "\n");
        return legal;
      });

      target.addDynamicallyLegalOp<tensor::ExtractOp>(
          [&typeConverter](Operation *op) {
            return typeConverter.isLegal(op);
          });

      RewritePatternSet patterns(ctx);
      arith::populateArithWideIntEmulationPatterns(typeConverter, patterns);
      memref::populateMemRefWideIntEmulationPatterns(typeConverter, patterns);
      populateIreeI64EmulationPatterns(typeConverter, patterns);
      scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter,
                                                           patterns, target);

      if (failed(applyPartialConversion(op, target, std::move(patterns)))) {
        return signalPassFailure();
      }
    }

    // Clean up any new 2-D vectors. We need to do it here because later passed
    // may expect any n-D vectors to have been already broken down into 1-D
    // ones.
    {
      RewritePatternSet patterns(ctx);
      patterns.add<FlattenElementwisePattern>(ctx, 100);
      vector::ExtractOp::getCanonicalizationPatterns(patterns, ctx);
      vector::ExtractStridedSliceOp::getCanonicalizationPatterns(patterns, ctx);
      vector::InsertOp::getCanonicalizationPatterns(patterns, ctx);
      vector::InsertStridedSliceOp::getCanonicalizationPatterns(patterns, ctx);
      vector::ShapeCastOp::getCanonicalizationPatterns(patterns, ctx);

      if (failed(applyPatternsGreedily(op, std::move(patterns)))) {
        return signalPassFailure();
      }
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler
