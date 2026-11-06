// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_REPORTRESULTACCURACYPASS
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h.inc"

namespace {

struct ReportResultAccuracyPass final
    : impl::ReportResultAccuracyPassBase<ReportResultAccuracyPass> {
  void runOnOperation() override {
    bool hasUnsupportedRequest = false;
    auto *stablehloDialect =
        getContext().getLoadedDialect<mlir::stablehlo::StablehloDialect>();
    getOperation().walk([&hasUnsupportedRequest,
                         stablehloDialect](Operation *op) {
      if (op->getDialect() != stablehloDialect) {
        return;
      }
      auto accuracy = op->getAttrOfType<mlir::stablehlo::ResultAccuracyAttr>(
          "result_accuracy");
      if (!accuracy) {
        return;
      }
      mlir::stablehlo::ResultAccuracyMode mode = accuracy.getMode().getValue();
      if (mode == mlir::stablehlo::ResultAccuracyMode::DEFAULT) {
        return;
      }
      InFlightDiagnostic diagnostic =
          op->emitError("result_accuracy ")
          << mlir::stablehlo::stringifyResultAccuracyMode(mode);
      if (mode == mlir::stablehlo::ResultAccuracyMode::TOLERANCE) {
        diagnostic << " (atol = " << accuracy.getAtol().convertToDouble()
                   << ", rtol = " << accuracy.getRtol().convertToDouble()
                   << ", ulps = " << accuracy.getUlps() << ")";
      }
      diagnostic << " is not supported: IREE has no implementation of this op "
                    "selected for an explicit accuracy request";
      hasUnsupportedRequest = true;
    });
    if (hasUnsupportedRequest) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::stablehlo
