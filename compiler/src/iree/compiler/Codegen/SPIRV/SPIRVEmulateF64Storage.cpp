// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Common/UnsupportedFloatStorage.h"
#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/SPIRV/Passes.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::iree_compiler {
#define GEN_PASS_DEF_SPIRVEMULATEF64STORAGEPASS
#include "iree/compiler/Codegen/SPIRV/Passes.h.inc"
namespace {

static OpPassManager buildF64StoragePipeline(StringRef anchor) {
  OpPassManager pipeline(anchor);
  ConvertUnsupportedFloatToIntBuffersPassOptions storage;
  storage.includeBf16 = false;
  storage.includeF8E5M2 = false;
  storage.includeF8E4M3FN = false;
  storage.includeF8E5M2FNUZ = false;
  storage.includeF8E4M3FNUZ = false;
  storage.includeF8E8M0FNU = false;
  storage.includeF64 = true;
  pipeline.addPass(createConvertUnsupportedFloatToIntBuffersPass(storage));
  pipeline.addPass(createCanonicalizerPass());
  return pipeline;
}

static LogicalResult reportF64Requirement(Operation *op, StringRef arch) {
  bool arithmetic =
      !op->hasTrait<OpTrait::ConstantLike>() &&
      isa<arith::ArithDialect, math::MathDialect, complex::ComplexDialect>(
          op->getDialect());
  auto diag = op->emitError() << "requires 64-bit "
                              << (arithmetic ? "float arithmetic" : "floats")
                              << ", which target '" << arch
                              << "' lacks (the Float64 capability)";
  op->getLoc()->walk([&diag](Location loc) {
    if (auto name = dyn_cast<NameLoc>(loc)) {
      diag.attachNote() << "from " << name.getName().getValue();
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure();
}

struct SPIRVEmulateF64StoragePass final
    : impl::SPIRVEmulateF64StoragePassBase<SPIRVEmulateF64StoragePass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    buildF64StoragePipeline("func.func").getDependentDialects(registry);
  }
  void runOnOperation() override {
    FunctionOpInterface function = getOperation();
    IREE::GPU::TargetAttr target = getGPUTargetAttr(function);
    if (!target ||
        IREE::GPU::bitEnumContainsAll(target.getWgp().getCompute().getValue(),
                                      IREE::GPU::ComputeBitwidths::FP64)) {
      return;
    }
    // Validate all uses before changing any type. Arithmetic must not be
    // accidentally reinterpreted as integer arithmetic by storage conversion.
    F64StorageInfo storage = getF64StorageInfo(function);
    if (!storage.containsF64) {
      return;
    }
    if (Operation *unsupported = storage.unsupportedOp) {
      (void)reportF64Requirement(unsupported, target.getArch());
      return signalPassFailure();
    }
    OpPassManager pipeline =
        buildF64StoragePipeline(function->getName().getStringRef());
    if (failed(runPipeline(pipeline, function))) {
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace mlir::iree_compiler
