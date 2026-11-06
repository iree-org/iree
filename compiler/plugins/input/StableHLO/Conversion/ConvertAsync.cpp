// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Lowers stablehlo.async_start/async_done. A future becomes its payload and a
// fence signalled when the payload is ready; the start never waits.

#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOHALUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

// Runs the wrapped collective or slice and joins its result into a fence.
struct AsyncStartOpConversion final
    : OpConversionPattern<mlir::stablehlo::AsyncStartOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::AsyncStartOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Block &body = op.getBody().front();
    Value returned = body.getTerminator()->getOperand(0);
    Type payloadType = getTypeConverter()->convertType(returned.getType());
    if (!isa_and_present<RankedTensorType>(payloadType)) {
      return rewriter.notifyMatchFailure(op, "unsupported payload type");
    }
    IRMapping mapping;
    mapping.map(body.getArguments(), op.getOperands());
    rewriter.clone(body.front(), mapping);
    // The region returns one value, not necessarily the op's first result.
    Value payload = mapping.lookupOrDefault(returned);
    // The wrapped op may not have converted yet. Bridge its tensor result to
    // the converted type until that rewrite replaces the cast's input. Target
    // materializers need not support tensor-to-tensor conversions.
    if (payloadType != payload.getType()) {
      payload = UnrealizedConversionCastOp::create(rewriter, op.getLoc(),
                                                   payloadType, payload)
                    .getResult(0);
    }
    Location loc = op.getLoc();
    DeviceValues device = resolveDevice(op, rewriter);
    Value fence = IREE::HAL::FenceCreateOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::FenceType>(), device.device,
        IREE::HAL::FenceFlagBitfield::None);
    auto barrier = IREE::HAL::TensorBarrierOp::create(
        rewriter, loc, ValueRange{payload}, fence);
    rewriter.replaceOpWithMultiple(
        op, {SmallVector<Value>{barrier.getResult(0), fence}});
    return success();
  }
};

// Waits for the payload, failing the invocation if its work failed.
struct AsyncDoneOpConversion final
    : OpConversionPattern<mlir::stablehlo::AsyncDoneOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::AsyncDoneOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange future = adaptor.getOperand();
    if (future.size() != 2) {
      return rewriter.notifyMatchFailure(op, "expected a payload and a fence");
    }
    awaitFence(op.getLoc(), future.back(), "async_done failed", rewriter);
    rewriter.replaceOp(op, future.front());
    return success();
  }
};

} // namespace

void populateStableHloAsyncConversionPatterns(MLIRContext *context,
                                              TypeConverter &typeConverter,
                                              RewritePatternSet *patterns) {
  patterns->add<AsyncStartOpConversion, AsyncDoneOpConversion>(typeConverter,
                                                               context);
}

} // namespace mlir::iree_compiler::stablehlo
