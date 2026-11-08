// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Preserves exact f32/f64 conversion bridges while using
// the shared storage conversion for all f64 data movement.

#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/SPIRV/Passes.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::iree_compiler {
#define GEN_PASS_DEF_SPIRVEMULATEF64BITCASTSPASS
#include "iree/compiler/Codegen/SPIRV/Passes.h.inc"
namespace {

// Integer arithmetic on scalars or vectors of one shape.
struct IntBuilder final {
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
static Value buildWidenedF64Bits(ImplicitLocOpBuilder &b, Value value) {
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
static Value buildRoundedF32(ImplicitLocOpBuilder &b, Value bits,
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

struct SPIRVEmulateF64BitcastsPass final
    : impl::SPIRVEmulateF64BitcastsPassBase<SPIRVEmulateF64BitcastsPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect,
                    vector::VectorDialect>();
    createSPIRVEmulateF64StoragePass()->getDependentDialects(registry);
  }

  void runOnOperation() override {
    FunctionOpInterface function = getOperation();
    IREE::GPU::TargetAttr target = getGPUTargetAttr(function);
    if (!target ||
        IREE::GPU::bitEnumContainsAll(target.getWgp().getCompute().getValue(),
                                      IREE::GPU::ComputeBitwidths::FP64)) {
      return;
    }

    SmallVector<Operation *> bridges;
    WalkResult validation = function.walk([&bridges](Operation *op) {
      auto extend = dyn_cast<arith::ExtFOp>(op);
      auto truncate = dyn_cast<arith::TruncFOp>(op);
      bool widensF32 = extend &&
                       getElementTypeOrSelf(extend.getIn().getType()).isF32() &&
                       getElementTypeOrSelf(extend.getType()).isF64();
      bool narrowsF64 =
          truncate &&
          getElementTypeOrSelf(truncate.getIn().getType()).isF64() &&
          getElementTypeOrSelf(truncate.getType()).isF32();
      if (!widensF32 && !narrowsF64) {
        return WalkResult::advance();
      }
      if (!isa<FloatType, VectorType>(op->getResult(0).getType())) {
        op->emitError("f64 cast emulation requires scalar or vector values");
        return WalkResult::interrupt();
      }
      if (narrowsF64 && truncate.getRoundingmode() &&
          *truncate.getRoundingmode() != arith::RoundingMode::to_nearest_even) {
        op->emitError("f64 cast emulation requires round-to-nearest-even");
        return WalkResult::interrupt();
      }
      bridges.push_back(op);
      return WalkResult::advance();
    });
    if (validation.wasInterrupted()) {
      return signalPassFailure();
    }

    // These casts observe numerical values. Express their bit computations
    // before the shared converter changes only storage and data-movement types.
    for (Operation *op : bridges) {
      ImplicitLocOpBuilder builder(op->getLoc(), op);
      if (auto extend = dyn_cast<arith::ExtFOp>(op)) {
        Value bits = buildWidenedF64Bits(builder, extend.getIn());
        Value value = arith::BitcastOp::create(builder, extend.getType(), bits);
        extend.replaceAllUsesWith(value);
        extend.erase();
      } else {
        auto truncate = cast<arith::TruncFOp>(op);
        IntBuilder integers{builder, truncate.getIn().getType()};
        Value bits = arith::BitcastOp::create(builder, integers.type(64),
                                              truncate.getIn());
        Value value = buildRoundedF32(builder, bits, truncate.getType());
        truncate.replaceAllUsesWith(value);
        truncate.erase();
      }
    }

    OpPassManager storage(function->getName().getStringRef());
    storage.addPass(createSPIRVEmulateF64StoragePass());
    if (failed(runPipeline(storage, function))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler
