// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BINDINGS_NATIVE_TRANSFORMS_PASSES
#define IREE_BINDINGS_NATIVE_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// IREE Native ABI bindings support
//===----------------------------------------------------------------------===//

def ConvertStreamableOpsPass :
    Pass<"iree-abi-convert-streamable-ops", "mlir::ModuleOp"> {
  let summary = "Converts streamable ops in input dialects into their IREE dialect forms.";
  let description = [{
    Converts external util.func declarations marked iree.abi.streamable to
    flow.func and their util.call users to flow.call with explicit dynamic
    dimensions and ties. Payload call slot metadata stays on the flow.call.

    A custom iree.abi.result_dims helper computes result dimensions before the
    asynchronous payload call. Nested helpers and their private defined call
    dependencies are validated and cloned into the host symbol scope, with
    recursive references remapped. Original helper definitions remain intact.
    Dimension calls do not inherit payload result-slot metadata.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
    "IREE::Flow::FlowDialect",
    "IREE::Util::UtilDialect",
  ];
}

def WrapEntryPointsPass :
    Pass<"iree-abi-wrap-entry-points", "mlir::ModuleOp"> {
  let summary = "Wraps all entry points in functions compatible with the native IREE ABI.";
  let description = [{
    Wraps all exported and imported functions in wrapper functions that are
    compatible with the expected invocation semantics of bindings following the
    native IREE ABI.

    The wrapper functions handle:
    * Marshaling arguments and results between ABI types and internal representations
    * Managing execution models (sync vs fenced)
    * Preserving internal function types while exposing ABI-compatible interfaces

    The original functions are made private and renamed with a leading
    underscore.

    Imports may tie a result to an argument (iree.abi.tied or tied_operands).
    Exports may not, and a tied export is diagnosed: a caller provides result
    storage with iree.abi.output on an argument instead.

    When a wrapper waits on an import's signal fence, it checks the wait's
    status, so a failed import fails the invocation whatever the frontend.
    Imports the wrapper does not wait on gain no wait.

    A tied result of an import with explicit await_completion returns the
    private writable storage prepared for its operand. The native import must
    preserve the allocation and byte range, allowing reshaped views of the
    same elements, and finish all access before signalling completion;
    the wrapper consumes the returned storage without copying it again.
    Results sharing a prepared operand share one imported tensor value, with
    reshapes for distinct dynamic views and transfers for explicit placement.
  }];
  let options = [
    Option<"invocationModel", "invocation-model",
           "IREE::ABI::InvocationModel",
           /*default=*/"IREE::ABI::InvocationModel::Sync",
           "Specifies the execution model used for invocations.",
           [{::llvm::cl::values(
               clEnumValN(IREE::ABI::InvocationModel::Sync,
                          "sync",
                          "Fully synchronous behavior with no fences."),
               clEnumValN(IREE::ABI::InvocationModel::CoarseFences,
                          "coarse-fences",
                          "Exposes one wait fence for all inputs and one signal "
                          "fence for all outputs."))}]>,
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
    "IREE::Flow::FlowDialect",
    "IREE::HAL::HALDialect",
    "IREE::Util::UtilDialect",
  ];
}

#endif // IREE_BINDINGS_NATIVE_TRANSFORMS_PASSES
