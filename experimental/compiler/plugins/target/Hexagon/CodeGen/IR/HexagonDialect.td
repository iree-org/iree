// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HEXAGONDIALECT
#define IREE_HEXAGON_CODEGEN_IR_HEXAGONDIALECT

include "mlir/IR/AttrTypeBase.td"

//===----------------------------------------------------------------------===//
// Dialect definition.
//===----------------------------------------------------------------------===//

def IREEHexagon_Dialect : Dialect {
  let name = "iree_hexagon";
  let summary = "New Hexagon dialect used for prototyping.";
  let description = [{
    A lightweight dialect that hosts attributes and operations used by
    the custom Hexagon backend. It includes, for example, memory-staging
    information for VTCM management.
  }];
  let cppNamespace = "::mlir::iree_compiler::IREE::Hexagon";
  let extraClassDeclaration = [{
    void registerAttributes();
  }];

  let useDefaultAttributePrinterParser = 1;
}

#endif // IREE_HEXAGON_CODEGEN_IR_HEXAGONDIALECT
