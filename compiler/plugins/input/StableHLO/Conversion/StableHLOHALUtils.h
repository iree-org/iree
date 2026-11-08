// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOHALUTILS_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOHALUTILS_H_

#include "mlir/IR/Builders.h"

namespace mlir::iree_compiler::stablehlo {

struct DeviceValues {
  Value device;
  Value allocator;
  Value queueAffinity;
};

// Builds a device, allocator and queue query preserving the current affinity.
DeviceValues resolveDevice(Operation *op, OpBuilder &builder);

// Waits on `fence` and fails the invocation with `message` on error.
void awaitFence(Location loc, Value fence, StringRef message,
                OpBuilder &builder);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOHALUTILS_H_
