// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_INPUTCONVERSION_COMMON_PASSES
#define IREE_COMPILER_INPUTCONVERSION_COMMON_PASSES

include "mlir/Pass/PassBase.td"

def IREEImportPublicPass :
    Pass<"iree-import-public", "ModuleOp"> {
  let summary = "Imports IREE public dialect to internal implementation.";
}

def ImportMLProgramPass :
    Pass<"iree-import-ml-program", "ModuleOp"> {
  let summary = "Imports MLProgram dialect to IREE Equivalents.";
}

def SanitizeModuleNamesPass :
    Pass<"iree-sanitize-module-names", "ModuleOp"> {
  let summary = "Sanitizes module names for uniformity across target implementations.";
}

def AutoInputConversionPipelinePass :
    Pass<"iree-auto-input-conversion", "ModuleOp"> {
  let summary = "Analyzes and runs appropriate input pipeline.";
  let description = [{
    Analyzes the input program to determine which input pipeline, or part of input
    conversion to run, then run that conversion.
  }];
  let options = [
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

//===----------------------------------------------------------------------===//
// Type Conversion
//===----------------------------------------------------------------------===//

def DemoteI64ToI32Pass : Pass<"iree-input-conversion-demote-i64-to-i32", "mlir::ModuleOp"> {
  let summary = "Demotes i64 types to i32 types.";
}

def DemoteF32ToF16Pass : Pass<"iree-input-conversion-demote-f32-to-f16", "mlir::ModuleOp"> {
  let summary = "Demotes f32 types to f16 types.";
}

def DemoteF64ToF32Pass : Pass<"iree-input-conversion-demote-f64-to-f32", "mlir::ModuleOp"> {
  let summary = "Demotes f64 types to f32 types.";
  let description = [{
    Converts f64 arithmetic and function signatures to f32. Bitcasts preserve
    the f64 representation at the boundary: f32 values are widened exactly
    before their bits are observed, and f64 bit patterns round to nearest-even
    f32. These boundaries preserve subnormals and signed zero independently of
    floating-point conversion modes. NaNs retain their sign and representable
    payload bits and become quiet during conversion.

    HAL tensor imports, exports and barriers retain their original storage
    types and layout metadata. Logical values convert at those boundaries,
    with export conversion completing before the barrier signals its fence.
    Complex values convert their real and imaginary components separately.

    Affine quantization operations and the producers of their scale and zero
    point retain their specified precision. Other uses of these values receive
    converted copies.
  }];
}

def PromoteF16ToF32Pass : Pass<"iree-input-conversion-promote-f16-to-f32", "mlir::ModuleOp"> {
  let summary = "Promotes f16 types to f32 types.";
}

def PromoteBF16ToF32Pass : Pass<"iree-input-conversion-promote-bf16-to-f32", "mlir::ModuleOp"> {
  let summary = "Promotes bf16 types to f32 types.";
}

#endif // IREE_COMPILER_INPUTCONVERSION_COMMON_PASSES
