// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <optional>
#include <string>

#include "compiler/plugins/input/StableHLO/Conversion/PassDetail.h"
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
#define GEN_PASS_DEF_VERIFYUNRESOLVEDALIASESPASS
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h.inc"

namespace {
struct VerifyUnresolvedAliasesPass final
    : impl::VerifyUnresolvedAliasesPassBase<VerifyUnresolvedAliasesPass> {
  void runOnOperation() override {
    bool unresolved = false;
    getOperation().walk([&](mlir::stablehlo::CustomCallOp op) {
      if (op.getOutputOperandAliases().empty() || isOpTriviallyDead(op)) {
        return;
      }
      std::optional<std::string> reason = getUnsupportedAliasReason(
          op, /*allowTensorAliases=*/true, /*allowBufferAliases=*/true);
      InFlightDiagnostic diag =
          op.emitError() << "custom call '" << op.getCallTargetName()
                         << "' has unresolved output_operand_aliases: "
                         << reason.value_or("no applicable alias-aware "
                                            "lowering accepted this call");
      for (Attribute attr : op.getOutputOperandAliases()) {
        auto alias = cast<mlir::stablehlo::OutputOperandAliasAttr>(attr);
        Diagnostic &note = diag.attachNote();
        note << "output [";
        llvm::interleaveComma(alias.getOutputTupleIndices(), note);
        note << "] aliases operand " << alias.getOperandIndex() << " [";
        llvm::interleaveComma(alias.getOperandTupleIndices(), note);
        note << "]";
      }
      unresolved = true;
    });
    if (unresolved) {
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace mlir::iree_compiler::stablehlo
