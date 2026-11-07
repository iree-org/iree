// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PASSES_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PASSES_H_

#include "compiler/plugins/input/StableHLO/Conversion/PassDetail.h"
#include "iree/compiler/Pipelines/Options.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::stablehlo {

// Later IREE demotions that an exact dot algorithm must not meet.
struct StableHloOptions : PassPipelineOptions<StableHloOptions> {
  Option<bool> demoteF32ToF16{
      *this,
      "demote-f32-to-f16",
      llvm::cl::desc("Whether IREE later demotes f32 to f16."),
      llvm::cl::init(false),
  };
  Option<bool> demoteF64ToF32{
      *this,
      "demote-f64-to-f32",
      llvm::cl::desc("Whether IREE later demotes f64 to f32."),
      llvm::cl::init(false),
  };
  Option<bool> promoteF16ToF32{
      *this,
      "promote-f16-to-f32",
      llvm::cl::desc("Whether IREE later promotes f16 to f32."),
      llvm::cl::init(false),
  };
  Option<bool> promoteBF16ToF32{
      *this,
      "promote-bf16-to-f32",
      llvm::cl::desc("Whether IREE later promotes bf16 to f32."),
      llvm::cl::init(false),
  };
  Option<GlobalOptimization::DemoteOperation> demoteContractionInputsOperations{
      *this,
      "demote-contraction-inputs-operations",
      llvm::cl::desc("Contraction ops whose f32 inputs IREE later demotes."),
      llvm::cl::init(GlobalOptimization::DemoteOperation::None),
      llvm::cl::values(clEnumValN(GlobalOptimization::DemoteOperation::All,
                                  "all", "Demote all contraction ops."),
                       clEnumValN(GlobalOptimization::DemoteOperation::Conv,
                                  "conv", "Only demote convolution ops."),
                       clEnumValN(GlobalOptimization::DemoteOperation::Matmul,
                                  "matmul", "Only demote matmul ops."),
                       clEnumValN(GlobalOptimization::DemoteOperation::None,
                                  "none", "Demote no contraction ops.")),
  };
};

//===----------------------------------------------------------------------===//
// Pipelines
//===----------------------------------------------------------------------===//

void buildStableHLOInputConversionPassPipeline(OpPassManager &passManager,
                                               const StableHloOptions &options);

// Performs input legalization on programs that may have originated from an XLA
// import (or made to interop with it).
void buildStableHLOXLAInputConversionPassPipeline(
    OpPassManager &passManager, const StableHloOptions &options);

//===----------------------------------------------------------------------===//
// Register all Passes
//===----------------------------------------------------------------------===//

void registerStableHLOConversionPasses();

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_PASSES_H_
