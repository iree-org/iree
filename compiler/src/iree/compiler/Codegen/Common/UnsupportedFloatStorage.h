// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_CODEGEN_COMMON_UNSUPPORTEDFLOATSTORAGE_H_
#define IREE_COMPILER_CODEGEN_COMMON_UNSUPPORTEDFLOATSTORAGE_H_

namespace mlir {
class Operation;
namespace iree_compiler {

struct F64StorageInfo {
  bool containsF64 = false;
  Operation *unsupportedOp = nullptr;
};

// Reports f64/complex<f64> uses, preferring unsupported arithmetic over other
// unsupported operations for useful diagnostics. Null unsupportedOp means
// every such use only moves or reinterprets bits. The query inspects root and
// nested operations without mutating IR; returned handles borrow that IR.
F64StorageInfo getF64StorageInfo(Operation *root);

} // namespace iree_compiler
} // namespace mlir

#endif // IREE_COMPILER_CODEGEN_COMMON_UNSUPPORTEDFLOATSTORAGE_H_
