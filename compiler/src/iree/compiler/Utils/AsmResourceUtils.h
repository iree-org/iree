// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_UTILS_ASMRESOURCEUTILS_H_
#define IREE_COMPILER_UTILS_ASMRESOURCEUTILS_H_

#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Operation.h"

namespace mlir::iree_compiler {

// Appends the `{-# dialect_resources #-}` section for the dialect resources
// that printing `op` with `state` referenced. Operation::print writes this file
// metadata only on its top-level path (a parentless op without local scope, or
// any op with alwaysUseAliases); call this after printing `op` with local scope
// or as a nested op so the output parses on its own. Prints nothing when
// Operation::print already wrote the metadata or no resource was referenced.
void appendReferencedDialectResources(Operation *op, AsmState &state,
                                      llvm::raw_ostream &os);

} // namespace mlir::iree_compiler

#endif // IREE_COMPILER_UTILS_ASMRESOURCEUTILS_H_
