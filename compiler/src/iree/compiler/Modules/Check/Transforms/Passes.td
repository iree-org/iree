// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_MODULES_CHECK_PASSES
#define IREE_MODULES_CHECK_PASSES

include "mlir/Pass/PassBase.td"

def ExportTensorOperandsPass :
    Pass<"iree-check-export-tensor-operands", "mlir::ModuleOp"> {
  let summary = "Exports the tensor operands of check ops to buffer views.";
  let description = [{
    Rewrites constant checks into their tensor forms, then exports each ranked
    tensor operand of a check op with `hal.tensor.export`, carrying its
    encoding and dynamic dimensions. Scalar operands and existing buffer
    views remain unchanged.
  }];
  let dependentDialects = [
    "IREE::HAL::HALDialect",
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // IREE_MODULES_CHECK_PASSES
