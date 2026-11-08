// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_MODULES_CHECK_TRANSFORMS_PASSES_H_
#define IREE_COMPILER_MODULES_CHECK_TRANSFORMS_PASSES_H_

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::Check {

#define GEN_PASS_DECL
#include "iree/compiler/Modules/Check/Transforms/Passes.h.inc" // IWYU pragma: keep

void registerCheckPasses();

} // namespace mlir::iree_compiler::IREE::Check

#endif // IREE_COMPILER_MODULES_CHECK_TRANSFORMS_PASSES_H_
