// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HEXAGONATTRS_H
#define IREE_HEXAGON_CODEGEN_IR_HEXAGONATTRS_H

#include <cstdint>
#include <limits>

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dialect.h"

namespace mlir::iree_compiler::IREE::Hexagon {

class IREEHexagonDialect;

}  // namespace mlir::iree_compiler::IREE::Hexagon

#define GET_ATTRDEF_CLASSES
#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.h.inc"

#endif  // IREE_HEXAGON_CODEGEN_IR_HEXAGONATTRS_H
