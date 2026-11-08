// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_INPUTCONVERSION_COMMON_DEMOTEDF64BITCASTS_H_
#define IREE_COMPILER_INPUTCONVERSION_COMMON_DEMOTEDF64BITCASTS_H_

namespace mlir {
class RewritePatternSet;
namespace iree_compiler::InputConversion {

// Preserves the f64 representation observed at bitcast boundaries of demoted
// f32 values. Rewrites f32 -> f64 -> i64 and i64 -> f64 -> f32 with integer
// arithmetic, including subnormals on execution paths that flush them during
// floating-point conversion. Narrowing requires nearest-even rounding.
// Supports scalars, vectors and ranked tensors, including dynamic extents.
void populateDemotedF64BitcastPatterns(RewritePatternSet &patterns);

} // namespace iree_compiler::InputConversion
} // namespace mlir

#endif // IREE_COMPILER_INPUTCONVERSION_COMMON_DEMOTEDF64BITCASTS_H_
