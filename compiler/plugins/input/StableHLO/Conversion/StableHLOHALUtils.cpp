// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOHALUtils.h"

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::iree_compiler::stablehlo {

DeviceValues resolveDevice(Operation *op, OpBuilder &builder) {
  // Work in a function placed on a device stays on that device. Placement
  // states it as a promise, whose device it has already checked.
  IREE::Stream::AffinityAttr placed = IREE::Stream::AffinityAttr::lookup(op);
  auto affinity = dyn_cast_if_present<IREE::HAL::DeviceAffinityAttr>(placed);
  if (auto promise =
          dyn_cast_if_present<IREE::HAL::DevicePromiseAttr>(placed)) {
    affinity = IREE::HAL::DeviceAffinityAttr::get(
        builder.getContext(), FlatSymbolRefAttr::get(promise.getDevice()),
        promise.getQueueMask());
  }
  auto resolve = IREE::HAL::DeviceResolveOp::create(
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
