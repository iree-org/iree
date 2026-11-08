// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LINALGEXT_ENUMS
#define IREE_DIALECT_LINALGEXT_ENUMS

include "mlir/IR/EnumAttr.td"

// How a triangular solve applies its coefficient matrix.
def IREELinalgExt_TransposeMode : I32EnumAttr<"TransposeMode",
    "coefficient matrix transpose mode", [
      I32EnumAttrCase<"NoTranspose", 0, "no_transpose">,
      I32EnumAttrCase<"Transpose", 1, "transpose">,
      I32EnumAttrCase<"Adjoint", 2, "adjoint">,
    ]> {
  let cppNamespace = "::mlir::iree_compiler::IREE::LinalgExt";
  let genSpecializedAttr = 0;
}

#endif // IREE_DIALECT_LINALGEXT_ENUMS
