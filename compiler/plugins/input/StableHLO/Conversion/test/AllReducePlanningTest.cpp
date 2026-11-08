// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

struct InsertionCounter : RewriterBase::Listener {
  void notifyOperationInserted(Operation *, OpBuilder::InsertPoint) override {
    ++insertions;
  }
  unsigned insertions = 0;
};

TEST(AllReducePlanningTest, RejectedLaterOperandCreatesNoIRWithoutRollback) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, arith::ArithDialect,
                      linalg::LinalgDialect, scf::SCFDialect,
                      tensor::TensorDialect, IREE::Flow::FlowDialect,
                      IREE::HAL::HALDialect, IREE::Util::UtilDialect,
                      mlir::stablehlo::StablehloDialect>();
  // The first operand admits ordered byte transport. The second needs an
  // unsupported equal-width float conversion. Both are verifier-valid inputs.
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @reject(%first: tensor<2xf8E5M2>,
                        %second: tensor<3xf8E4M3FN>)
          -> (tensor<2xf8E5M2>, tensor<3xf8E5M2>) {
        %a, %b = "stablehlo.all_reduce"(%first, %second) ({
          ^bb0(%x: tensor<f8E5M2>, %y: tensor<f8E5M2>):
            %v = stablehlo.add %x, %y : tensor<f8E5M2>
            stablehlo.return %v : tensor<f8E5M2>
        }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
          : (tensor<2xf8E5M2>, tensor<3xf8E4M3FN>)
            -> (tensor<2xf8E5M2>, tensor<3xf8E5M2>)
        return %a, %b : tensor<2xf8E5M2>, tensor<3xf8E5M2>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  std::string before;
  llvm::raw_string_ostream beforeStream(before);
  module->print(beforeStream);

  TypeConverter converter;
  converter.addConversion([](Type type) { return type; });
  RewritePatternSet patterns(&context);
  populateStableHloCollectivesConversionPatterns(&context, converter,
                                                 &patterns);
  ConversionTarget target(context);
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  target.addIllegalOp<mlir::stablehlo::AllReduceOp>();
  InsertionCounter counter;
  ConversionConfig config;
  config.listener = &counter;
  // A rollback would hide insertion-before-failure bugs. With rollback
  // disabled a mutating failed pattern is an error, even if later IR is erased.
  config.allowPatternRollback = false;
  ScopedDiagnosticHandler diagnostics(&context,
                                      [](Diagnostic &) { return success(); });
  EXPECT_TRUE(failed(
      applyPartialConversion(*module, target, std::move(patterns), config)));
  EXPECT_EQ(counter.insertions, 0u);
  std::string after;
  llvm::raw_string_ostream afterStream(after);
  module->print(afterStream);
  EXPECT_EQ(after, before);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
