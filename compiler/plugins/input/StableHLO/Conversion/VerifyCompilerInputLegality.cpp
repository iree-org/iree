// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/PassDetail.h"
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_VERIFYCOMPILERSTABLEHLOINPUTLEGALITY
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h.inc"

namespace {

static bool isInputDialect(Dialect &dialect) {
  return isa<mlir::stablehlo::StablehloDialect, mlir::chlo::ChloDialect,
             mlir::vhlo::VhloDialect, mlir::shape::ShapeDialect>(dialect);
}

// Container types and encodings can retain input dialect data after their
// defining operations have been eliminated.
static bool hasInputDialectData(Type type) {
  bool hasInputDialect = false;
  type.walk(
      [&hasInputDialect](Type nestedType) {
        hasInputDialect |= isInputDialect(nestedType.getDialect());
      },
      [&hasInputDialect](Attribute nestedAttr) {
        hasInputDialect |= isInputDialect(nestedAttr.getDialect());
      });
  return hasInputDialect;
}

static bool hasIllegalAbiEncoding(DictionaryAttr attrs) {
  if (!attrs) {
    return false;
  }
  // ABI encodings carry types. Unrelated function metadata is not executable
  // type information and may retain arbitrary dialect attributes.
  auto encoding = attrs.getAs<TypeAttr>("iree.abi.encoding");
  return encoding && hasInputDialectData(encoding.getValue());
}

static bool hasLegalFunctionTypes(FunctionOpInterface funcOp) {
  auto isLegal = [](Type type) { return !hasInputDialectData(type); };
  if (!llvm::all_of(funcOp.getArgumentTypes(), isLegal) ||
      !llvm::all_of(funcOp.getResultTypes(), isLegal)) {
    return false;
  }
  for (unsigned i = 0, e = funcOp.getNumArguments(); i < e; ++i) {
    if (hasIllegalAbiEncoding(funcOp.getArgAttrDict(i))) {
      return false;
    }
  }
  for (unsigned i = 0, e = funcOp.getNumResults(); i < e; ++i) {
    if (hasIllegalAbiEncoding(funcOp.getResultAttrDict(i))) {
      return false;
    }
  }
  return true;
}

static bool hasLegalInputTypes(Operation *op) {
  auto isLegal = [](Type type) { return !hasInputDialectData(type); };
  if (!llvm::all_of(op->getOperandTypes(), isLegal) ||
      !llvm::all_of(op->getResultTypes(), isLegal)) {
    return false;
  }
  if (auto funcOp = dyn_cast<FunctionOpInterface>(op);
      funcOp && !hasLegalFunctionTypes(funcOp)) {
    return false;
  }
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      if (!llvm::all_of(block.getArgumentTypes(), isLegal)) {
        return false;
      }
    }
  }
  return true;
}

struct VerifyCompilerStableHloInputLegality final
    : impl::VerifyCompilerStableHloInputLegalityBase<
          VerifyCompilerStableHloInputLegality> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ConversionTarget conversionTarget(*context);
    RewritePatternSet conversionPatterns(context);

    // Note that we would prefer allow-lists of what we positively support.
    // However, it is so common to sneak input-level ops into the pipeline
    // that we explicitly deny the dialects we know about.
    conversionTarget.addIllegalDialect<mlir::stablehlo::StablehloDialect>();
    conversionTarget.addIllegalDialect<mlir::chlo::ChloDialect>();
    conversionTarget.addIllegalDialect<mlir::vhlo::VhloDialect>();
    conversionTarget.addIllegalDialect<mlir::shape::ShapeDialect>();
    conversionTarget.markUnknownOpDynamicallyLegal(hasLegalInputTypes);

    // NOTE: It is not fully illegal to tunnel input dialect ops through to
    // backends that expect them. When such situations arise, the container
    // op should be marked recursively legal here.
    SmallVector<Diagnostic> failures;
    {
      ScopedDiagnosticHandler diag(context,
                                   [&](Diagnostic &d) -> LogicalResult {
                                     failures.push_back(std::move(d));
                                     return success();
                                   });
      if (succeeded(applyPartialConversion(getOperation(), conversionTarget,
                                           std::move(conversionPatterns)))) {
        return;
      }
    }

    // Error fall-through. Attach all reported issues as notes.
    InFlightDiagnostic errorDiag =
        emitError(getOperation().getLoc())
        << "one or more illegal operations or types were found in the compiler "
           "input "
           "(are you missing an --iree-input-type= flag, or did you mean to "
           "pre-process through an IREE importer frontend?)";
    for (Diagnostic &failureDiag : failures) {
      Diagnostic &note = errorDiag.attachNote(failureDiag.getLocation());
      for (auto &arg : failureDiag.getArguments()) {
        note.append(arg);
      }
    }

    signalPassFailure();
  }
};

} // namespace
} // namespace mlir::iree_compiler::stablehlo
