// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_CODEGEN_INTERFACES_VECTORIZABLE_OP_INTERFACE_H_
#define IREE_COMPILER_CODEGEN_INTERFACES_VECTORIZABLE_OP_INTERFACE_H_

#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"

// clang-format off
#include "iree/compiler/Codegen/Interfaces/VectorizableOpInterface.h.inc" // IWYU pragma: export
// clang-format on

namespace mlir::iree_compiler {

/// Option of the linalg structured op model (a bool, false by default). When
/// true, the caller guarantees that the size of every dynamic loop of the op
/// equals the corresponding (possibly scalable) vector size, and the op is
/// vectorized without masks for those loops (forwarded to
/// `linalg::vectorize()` as `assumeDynamicDimsMatchVecSizes`). Setting it for
/// an op with a partial tile drops the masks the tile needs.
inline constexpr StringLiteral kAssumeDynamicDimsMatchVecSizes =
    "assumeDynamicDimsMatchVecSizes";

/// Registers external models for VectorizableOpInterface.
void registerVectorizableOpInterfaceExternalModels(DialectRegistry &registry);

} // namespace mlir::iree_compiler

#endif // IREE_COMPILER_CODEGEN_INTERFACES_VECTORIZABLE_OP_INTERFACE_H_
