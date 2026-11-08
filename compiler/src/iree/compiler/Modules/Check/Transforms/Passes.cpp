// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Modules/Check/Transforms/Passes.h"

#include "mlir/Pass/PassRegistry.h"

namespace mlir::iree_compiler::IREE::Check {

namespace {
#define GEN_PASS_REGISTRATION
#include "iree/compiler/Modules/Check/Transforms/Passes.h.inc" // IWYU pragma: export
} // namespace

void registerCheckPasses() {
  // Generated.
  registerPasses();
}

} // namespace mlir::iree_compiler::IREE::Check
