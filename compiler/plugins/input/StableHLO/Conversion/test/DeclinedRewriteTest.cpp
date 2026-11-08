// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A pattern that returns failure must leave the IR as it found it; greedy
// drivers do not roll back.

#include <string>

#include <gtest/gtest.h>

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOTorchAttention.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class DeclinedRewriteTest : public ::testing::Test {
protected:
  DeclinedRewriteTest() {
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        IREE::HAL::HALDialect, IREE::Util::UtilDialect,
                        mlir::stablehlo::StablehloDialect>();
  }

  std::string print(ModuleOp module) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    module.print(stream);
    return text;
  }

  MLIRContext context;
};

// Causal attention with an unknown embedding width and no scale declines
// before building its causal mask.
TEST_F(DeclinedRewriteTest, AttentionWithoutComputableScale) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%q: tensor<2x4x?xf32>, %k: tensor<2x5x?xf32>,
                      %v: tensor<2x5x3xf32>) -> tensor<2x4x3xf32> {
        %r = stablehlo.composite "torch.scaled_dot_product_attention" %q, %k, %v {
          composite_attributes = {enable_gqa = false, is_causal = true},
          decomposition = @decomposition, version = 1 : i32
        } : (tensor<2x4x?xf32>, tensor<2x5x?xf32>, tensor<2x5x3xf32>) -> tensor<2x4x3xf32>
        return %r : tensor<2x4x3xf32>
      }
      func.func private @decomposition(%q: tensor<2x4x?xf32>, %k: tensor<2x5x?xf32>,
                                       %v: tensor<2x5x3xf32>) -> tensor<2x4x3xf32> {
        %zero = stablehlo.constant dense<0.0> : tensor<2x4x3xf32>
        return %zero : tensor<2x4x3xf32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(populateTorchAttentionTargetRegistry(registry)));
  const TargetRegistry::CompositeHandler *handler =
      registry.lookupComposite("torch.scaled_dot_product_attention", 1);
  ASSERT_TRUE(handler);
  std::string original = print(*module);
  mlir::stablehlo::CompositeOp composite;
  module->walk([&](mlir::stablehlo::CompositeOp op) { composite = op; });
  ASSERT_TRUE(composite);
  PatternRewriter rewriter(&context);
  rewriter.setInsertionPoint(composite);
  EXPECT_TRUE(failed((*handler)(composite, rewriter)));
  EXPECT_EQ(print(*module), original);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
