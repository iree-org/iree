// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PREPROCESSING_PASSES
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PREPROCESSING_PASSES

include "mlir/Pass/PassBase.td"

def StableHLOToStableHLOPreprocessing :
    Pass<"iree-stablehlo-to-stablehlo-preprocessing", "ModuleOp"> {
  let summary = "Applies IREE-specific stablehlo to stablehlo preprocessing transformations";
  let options = [
    Option<"orderConvFeatures", "order-conv-features", "bool", /*default=*/"true",
           "Guarantees input/output features ordered from conv kernel">,
    Option<"demoteF32ToF16", "demote-f32-to-f16", "bool", /*default=*/"false",
           "Whether IREE later demotes f32 to f16">,
    Option<"demoteF64ToF32", "demote-f64-to-f32", "bool", /*default=*/"false",
           "Whether IREE later demotes f64 to f32">,
    Option<"promoteF16ToF32", "promote-f16-to-f32", "bool", /*default=*/"false",
           "Whether IREE later promotes f16 to f32">,
    Option<"promoteBF16ToF32", "promote-bf16-to-f32", "bool", /*default=*/"false",
           "Whether IREE later promotes bf16 to f32">,
    Option<"demoteContractionInputsOperations",
           "demote-contraction-inputs-operations",
           "mlir::iree_compiler::GlobalOptimization::DemoteOperation",
           /*default=*/
           "mlir::iree_compiler::GlobalOptimization::DemoteOperation::None",
           "Contraction ops whose f32 inputs IREE later demotes",
           [{::llvm::cl::values(
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::All,
                        "all", "Demote all contraction ops."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::Conv,
                        "conv", "Only demote convolution ops."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::Matmul,
                        "matmul", "Only demote matmul ops."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::None,
                        "none", "Demote no contraction ops."))}]>
  ];
}

def QuantizedReductionToStoragePass :
    Pass<"iree-stablehlo-quantized-reduction-to-storage", "func::FuncOp"> {
  let summary = "Preserves quantized storage and rounding";
  let description = [{
    Expresses per-tensor quantized reductions and selection/scatter regions with
    integer storage boundaries and explicit floating-point quantization steps.
    Equal parameter types retain their storage bits without requantization.
    Data-movement collectives and peer transfers carry storage values, retaining
    quantized types at their boundaries. Unmatched collective participants receive
    the quantized representation of zero.
  }];
  let dependentDialects = [
    "mlir::chlo::ChloDialect",
    "mlir::iree_compiler::IREE::LinalgExt::IREELinalgExtDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::shape::ShapeDialect",
    "mlir::stablehlo::StablehloDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def ReportResultAccuracyPass :
    Pass<"iree-stablehlo-preprocessing-report-result-accuracy", "func::FuncOp"> {
  let summary = "Rejects result_accuracy requests other than DEFAULT";
  let description = [{
    Accepts DEFAULT or absent result_accuracy requests on StableHLO operations.
    Diagnoses explicit HIGHEST and TOLERANCE requests, whose accuracy contracts
    are unsupported. Attributes on operations from other dialects and
    dot/convolution precision_config are unaffected.
  }];
}

def StableHLOCanonicalize :
    InterfacePass<"iree-stablehlo-canonicalize", "mlir::FunctionOpInterface"> {
  let summary = "Canonicalizes StableHLO operations";
}

def DotGeneralToDot :
    InterfacePass<"iree-stablehlo-preprocessing-dot-general-to-dot", "mlir::FunctionOpInterface"> {
  let summary = "Lowers general dot to a non-batched dot when possible";
  let dependentDialects = ["mlir::chlo::ChloDialect"];
}

def EinsumToDotGeneral :
    InterfacePass<"iree-stablehlo-preprocessing-einsum-to-dot-general", "mlir::FunctionOpInterface"> {
  let summary = "Legalizes einsum ops to general dot ops";
}

def FlattenTuplesInCFG :
    Pass<"iree-stablehlo-preprocessing-flatten-cfg-tuples", "ModuleOp"> {
  let summary = "Flattens tuples in the CFG form of StableHLO";
  let description = [{
    Tuple arguments and results become their leaves in depth-first order.
    Per-value metadata follows non-tuple slots, including remapped alias and
    tie references. Attributes on tuple slots and ties to tuple slots are
    unsupported. Tuple signatures support direct calls and result-dimension
    helper references; other symbol uses and indirect tuple calls are rejected.
  }];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::cf::ControlFlowDialect",
    "::mlir::stablehlo::StablehloDialect",
  ];
}

def FlattenPublicTupleSignatures :
    Pass<"iree-stablehlo-preprocessing-flatten-public-tuple-signatures",
         "ModuleOp"> {
  let summary = "Flattens tuples in public function signatures";
  let description = [{
    Public tuple arguments and results become their leaves in depth-first
    order, and empty tuples vanish. The source signature is kept in
    `iree.abi.declaration`, with token leaves shown as the fences they become.
    Per-value metadata follows non-tuple slots, including remapped alias and
    tie references. Attributes on tuple slots and ties to tuple slots are
    unsupported. Symbol users must be direct calls to the function.
  }];
  let dependentDialects = [
    "::mlir::iree_compiler::IREE::HAL::HALDialect",
    "::mlir::stablehlo::StablehloDialect",
  ];
}

def FlattenTuplesInSCF :
    Pass<"iree-stablehlo-preprocessing-flatten-scf-tuples", "ModuleOp"> {
  let summary = "Flattens tuples in the SCF form of StableHLO";
}

def GatherToTorchIndexSelect :
    InterfacePass<"iree-stablehlo-preprocessing-gather-to-torch-index-select", "mlir::FunctionOpInterface"> {
  let summary = "Legalizes gathers to a torch index select";
}

def LowerBounds :
    Pass<"iree-stablehlo-preprocessing-lower-bounds", "func::FuncOp"> {
  let summary = "Lowers the bounds encoding to util.assume.int and tie_shape";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
    "mlir::iree_compiler::IREE::Flow::FlowDialect",
    "mlir::iree_compiler::IREE::Util::UtilDialect",
  ];
}

def LowerComplex :
    InterfacePass<"iree-stablehlo-preprocessing-lower-complex", "mlir::FunctionOpInterface"> {
  let summary = "Lowers complex operations into non-complex operations";
}

def UnfuseBatchNorm :
    InterfacePass<"iree-stablehlo-preprocessing-unfuse-batch-norm", "mlir::FunctionOpInterface"> {
  let summary = "Materializes 'broadcast_dimensions' attributes";
}


def SpecializeCompositeAffinities :
    Pass<"iree-stablehlo-preprocessing-specialize-composite-affinities", "ModuleOp"> {
  let summary = "Copies the helpers of placed functions once per placement";
  let description = [{
    A function with `stream.affinity` keeps its helpers on its device through
    inlining: each unplaced helper it reaches by direct calls is cloned per
    affinity, and every call into a placed function becomes `no_inline`.
    Indirect calls and opaque tensor imports in placed code are diagnosed.
    Tensor tuples at placed call boundaries are flattened.
  }];
  let dependentDialects = ["::mlir::stablehlo::StablehloDialect"];
}

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PREPROCESSING_PASSES
