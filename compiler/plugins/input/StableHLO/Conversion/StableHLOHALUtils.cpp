// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOHALUtils.h"

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::iree_compiler::stablehlo {

DeviceValues resolveDevice(Operation *op, OpBuilder &builder) {
  // Preserve promises and optimal sets until the shared Stream-to-HAL context
  // resolver selects a device. Resolving only concrete affinities here would
  // silently send an optimal placement to the default device.
  auto affinity = IREE::Stream::AffinityAttr::lookup(op);
  auto resolve = IREE::Stream::ContextResolveOp::create(
      builder, op->getLoc(),
      TypeRange{builder.getType<IREE::HAL::DeviceType>(),
                builder.getType<IREE::HAL::AllocatorType>(),
                builder.getI64Type()},
      affinity);
  return {resolve.getResult(0), resolve.getResult(1), resolve.getResult(2)};
}

void awaitFence(Location loc, Value fence, StringRef message,
                OpBuilder &builder) {
  auto timeout = arith::ConstantIntOp::create(builder, loc, -1, 32);
  auto wait = IREE::HAL::FenceAwaitOp::create(
      builder, loc, builder.getI32Type(), timeout,
      IREE::HAL::WaitFlagBitfield::None, ValueRange{fence});
  IREE::Util::StatusCheckOkOp::create(builder, loc, wait.getStatus(), message);
}

} // namespace mlir::iree_compiler::stablehlo
