// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.h"

#include <cstdint>

#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonDialect.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Support/LogicalResult.h"

#define GET_ATTRDEF_CLASSES
#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.cpp.inc"

using namespace mlir;

namespace mlir::iree_compiler::IREE::Hexagon {

LogicalResult DispatchResourcesAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, bool hvx, bool hmx,
    int64_t threads, int64_t vtcmBytes) {
  if (threads < 1)
    return emitError() << "threads must be at least 1, got " << threads;
  if (vtcmBytes < 0)
    return emitError() << "vtcm_bytes must be nonnegative, got " << vtcmBytes;
  return success();
}

}  // namespace mlir::iree_compiler::IREE::Hexagon

void mlir::iree_compiler::IREE::Hexagon::IREEHexagonDialect::
    registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonAttrs.cpp.inc"
      >();
}
