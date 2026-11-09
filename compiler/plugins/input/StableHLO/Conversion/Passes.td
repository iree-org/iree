// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PASSES
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// IREE-specific passes
//===----------------------------------------------------------------------===//

def ConvertStableHloToIreeInputDialects :
    Pass<"iree-stablehlo-to-iree-input", "ModuleOp"> {
  let summary = "Convert StableHLO ops to IREE input dialects ops";
  let description = [{
    Converts StableHLO input to IREE input dialects. These include: Linalg,
    Arith, Tensor, Complex, Shape, ML Program, Flow, and Util.

    Private futures become a payload and a completion fence. Slot attributes
    and alias/tie indices on other values follow their converted slots on
    functions and calls. Metadata on an expanded future slot, or references to
    that slot, are unsupported and diagnosed before conversion.
  }];
}

def ConvertStableHloToLinalgExt :
    InterfacePass<"iree-stablehlo-to-linalg-ext", "mlir::FunctionOpInterface"> {
  let summary =
      "Converts from StableHLO ops to LinalgExt ops and distribute to Flow ops";
}

def VerifyTorchQuantizationPrecisionPass :
    Pass<"iree-stablehlo-verify-torch-quantization-precision", "ModuleOp"> {
  let summary = "Verifies the precision required by quantization composites";
  let description = [{
    Diagnoses type-demotion settings that conflict with the arithmetic required
    by recognized Torch and PT2E quantization schemas and their data assertions.
    Affine quantization arithmetic and its parameter producers retain their
    specified precision under f64 demotion. Other f64 computations, including
    dynamic quantization and explicit f64 assertions, require demotion disabled.
    Unrecognized schemas retain their ordinary decomposition behaviour.
  }];
  let options = [
    Option<"demoteF32ToF16", "demote-f32-to-f16", "bool", "false",
           "Whether f32 arithmetic will be demoted to f16">,
    Option<"demoteF64ToF32", "demote-f64-to-f32", "bool", "false",
           "Whether f64 arithmetic will be demoted to f32">
  ];
}

//===----------------------------------------------------------------------===//
// General passes
//===----------------------------------------------------------------------===//

def LegalizeDynamicReduceWindow :
    Pass<"iree-stablehlo-legalize-dynamic-reduce-window", "ModuleOp"> {
  let summary =
      "Lowers stablehlo.dynamic_reduce_window custom calls that compute scans";
  let description = [{
    Converts recognized dynamic prefix and suffix windows to LinalgExt scans.
    After a
    successful conversion, removes only private reducers proven unused in the
    containing symbol scope. Externally visible reducers remain callable.
  }];
}

def LegalizeControlFlow :
    InterfacePass<"iree-stablehlo-legalize-control-flow", "mlir::FunctionOpInterface"> {
  let summary = "Legalizes from StableHLO control flow to SCF control flow";
}

def LegalizeStableHLOCustomCalls :
    InterfacePass<"iree-stablehlo-legalize-custom-calls", "mlir::FunctionOpInterface"> {
  let summary = "Legalizes specialized custom calls to decomposed implementations";
  let description = [{
    Lowers supported custom calls to their IREE implementations. Shape assertions
    describe the export's supported input domain and are dropped after extracting
    supported dimension equalities, affine ties, bounds and divisibility facts.
    Facts are analyzed without modifying IR, then materialized after the
    assertions establishing them. Only dominated original uses are rewritten.
    Unsupported or overflowing proofs add no facts. Callers must satisfy the
    exported shape constraints; this pass does not add runtime validation.
  }];
}

def LegalizeShapeComputations :
    InterfacePass<"iree-stablehlo-legalize-shape-computations", "mlir::FunctionOpInterface"> {
  let summary = "Legalizes StableHLO shape operations to core-mlir operations";
  let description = [{
    Recognizes scalar and vector shape computations and expands elementwise
    operations with statically shaped results into scalar arithmetic. Dynamic
    results and integer operations with explicit signedness remain available
    for ordinary tensor lowering.
  }];
}

def VerifyCompilerStableHloInputLegality :
    Pass<"iree-stablehlo-verify-compiler-input-legality", "ModuleOp"> {
  let summary =
      "Verifies that only supported IR constructs are passed to the compiler";
}

def CheckVHLOStableHloMixUsage :
    Pass<"iree-check-vhlostablehlo-mix-usage", "ModuleOp"> {
  let summary =
      "Check and report an error when VHLO and StableHLO are used in the same module";
}


def ConvertStableHLOBuffersToHALPass :
    Pass<"iree-stablehlo-convert-buffers-to-hal", "ModuleOp"> {
  let summary =
      "Lowers the memrefs of registered StableHLO buffer targets to HAL buffer views";
  let description = [{
    Validates buffer types, function ABI metadata and direct-call users, and
    marked snapshot ownership before physical conversion. Validation uses one
    ordered walk without mutating IR; tuple folding and complex-type checks
    precede that walk. An immutable snapshot exposes a marked fresh allocation
    with one preceding initializing copy and only permitted observing users.

    CreateBuffer, Pin and Unpin require has_side_effect = true: allocation,
    snapshots and release of mutable storage cannot be treated as pure calls.
    Buffer-bearing tuple signatures admit only empty expanded slot attributes;
    indexed ABI metadata on those signatures is unsupported. Complex scalar
    signatures must be private and directly called; advisory attributes are
    projected to both components, while indexed ABI metadata is diagnosed.
    Dimensions and byte counts must fit the eventual target index width before
    allocation. Negative dimensions are rejected even for empty shapes.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::cf::ControlFlowDialect",
    "::mlir::complex::ComplexDialect",
    "::mlir::func::FuncDialect",
    "::mlir::iree_compiler::IREE::HAL::HALDialect",
    "::mlir::iree_compiler::IREE::Stream::StreamDialect",
    "::mlir::iree_compiler::IREE::Util::UtilDialect",
    "::mlir::math::MathDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::stablehlo::StablehloDialect",
    "::mlir::tensor::TensorDialect",
  ];
}


def VerifyUnresolvedAliasesPass :
    Pass<"iree-stablehlo-verify-unresolved-aliases", "ModuleOp"> {
  let summary =
      "Diagnoses custom calls whose output_operand_aliases no lowering accepted";
}


def InlineShapeAssertionHelpers :
    Pass<"iree-stablehlo-inline-shape-assertion-helpers", "ModuleOp"> {
  let summary =
      "Inlines the private scalar helpers computing shape_assertion operands";
  let description = [{
    Analyzes private, pure, single-block scalar-integer helper closures without
    changing IR. Rejects recursive dependencies and preserves no-inline and
    affinity boundaries on functions and calls. Applies eligible calls in
    dependency order with a pass-wide cloning allowance of eight times the
    original module operation count plus 4096 operations. Expanded-body
    estimates saturate and count each call occurrence, including nested-region
    operations. Over-budget or failed inlining leaves valid calls and runtime
    assertions intact; the allowance limits this optimization, not input size.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
}

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PASSES
