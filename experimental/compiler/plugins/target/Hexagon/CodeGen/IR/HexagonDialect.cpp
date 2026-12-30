// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonDialect.h"

#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.h"
#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonDialect.cpp.inc"

namespace mlir::iree_compiler::IREE::Hexagon {

void IREEHexagonDialect::initialize() { registerAttributes(); }

}  // namespace mlir::iree_compiler::IREE::Hexagon
