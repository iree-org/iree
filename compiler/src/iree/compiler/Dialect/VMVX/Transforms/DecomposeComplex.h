// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_VMVX_TRANSFORMS_DECOMPOSECOMPLEX_H_
#define IREE_COMPILER_DIALECT_VMVX_TRANSFORMS_DECOMPOSECOMPLEX_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::IREE::VMVX {

// Replaces every complex value in |moduleOp| with its real and imaginary
// components. The VM has no complex type. Fails on a complex signature of a
// function that is public or called other than directly.
LogicalResult decomposeComplexTypes(ModuleOp moduleOp);

} // namespace mlir::iree_compiler::IREE::VMVX

#endif // IREE_COMPILER_DIALECT_VMVX_TRANSFORMS_DECOMPOSECOMPLEX_H_
