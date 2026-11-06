// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class MixedTokenTensorCustomCallTest : public ::testing::Test {
protected:
  MixedTokenTensorCustomCallTest() {
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  }

  OwningOpRef<ModuleOp> parseModule(StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    if (module) {
      EXPECT_TRUE(succeeded(verify(*module)));
    }
    return module;
  }

  bool run(ModuleOp module, const TargetRegistry &registry) {
    PassManager manager(&context);
    manager.addPass(
        createRewriteRegisteredCustomCallsAndCompositesPass(registry));
    return succeeded(manager.run(module));
  }

  std::string print(ModuleOp module) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    module.print(stream);
    return text;
  }

  TargetRegistry::CustomCallHandler
  makeHandler(StringRef callee, std::vector<std::string> &trace,
              unsigned *successfulRewrites = nullptr) {
    return [callee = callee.str(), &trace,
            successfulRewrites](mlir::stablehlo::CustomCallOp op,
                                PatternRewriter &rewriter) -> LogicalResult {
      trace.push_back(op.getCallTargetName().str());
      ModuleOp module = op->getParentOfType<ModuleOp>();
      SmallVector<Value> dataOperands;
      SmallVector<Value> tokenOperands;
      SmallVector<Type> dataResults;
      for (Value operand : op.getOperands()) {
        if (isa<mlir::stablehlo::TokenType>(operand.getType())) {
          tokenOperands.push_back(operand);
        } else {
          dataOperands.push_back(operand);
        }
      }
      for (Type type : op.getResultTypes()) {
        if (!isa<mlir::stablehlo::TokenType>(type)) {
          dataResults.push_back(type);
        }
      }

      auto functionType = rewriter.getFunctionType(ValueRange(dataOperands),
                                                   TypeRange(dataResults));
      auto import = module.lookupSymbol<func::FuncOp>(callee);
      if (!import) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        import =
            func::FuncOp::create(rewriter, op.getLoc(), callee, functionType);
        import.setPrivate();
        import->setAttr("iree.abi.model",
                        rewriter.getStringAttr("coarse-fences"));
        import->setAttr("iree.abi.await_completion", rewriter.getUnitAttr());
        if (!op.getOutputOperandAliases().empty()) {
          import.setResultAttr(0, "iree.abi.tied",
                               rewriter.getI64IntegerAttr(0));
        }
      } else if (import.getFunctionType() != functionType) {
        return failure();
      }
      auto call = func::CallOp::create(rewriter, op.getLoc(), callee,
                                       dataResults, dataOperands);
      if (!op.getOutputOperandAliases().empty()) {
        call->setAttr("iree.abi.tied_operands",
                      rewriter.getArrayAttr({rewriter.getIndexAttr(0)}));
      }

      SmallVector<Value> replacements;
      size_t dataResultIndex = 0;
      size_t tokenResultIndex = 0;
      for (Type type : op.getResultTypes()) {
        if (isa<mlir::stablehlo::TokenType>(type)) {
          if (tokenResultIndex < tokenOperands.size()) {
            replacements.push_back(tokenOperands[tokenResultIndex++]);
          } else {
            replacements.push_back(
                mlir::stablehlo::CreateTokenOp::create(rewriter, op.getLoc()));
          }
        } else {
          replacements.push_back(call.getResult(dataResultIndex++));
        }
      }
      rewriter.replaceOp(op, replacements);
      if (successfulRewrites) {
        ++*successfulRewrites;
      }
      return success();
    };
  }

  MLIRContext context;
};

TEST_F(MixedTokenTensorCustomCallTest,
       InterleavedTokenSlotsPreserveTensorAlias) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %first = stablehlo.create_token : !stablehlo.token
        %second = stablehlo.create_token : !stablehlo.token
        %first_out, %updated, %second_out = stablehlo.custom_call @test.alias(
            %first, %input, %second) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1], operand_index = 1,
            operand_tuple_indices = []>]
        } : (!stablehlo.token, tensor<4xi32>, !stablehlo.token) ->
            (!stablehlo.token, tensor<4xi32>, !stablehlo.token)
        %joined = stablehlo.after_all %first_out, %second_out
            : !stablehlo.token
        func.return %updated : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.alias", makeHandler("effects.alias", trace), {},
      TargetRegistry::AliasSupport::Tensor)));
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
  EXPECT_EQ(trace, (std::vector<std::string>{"test.alias"}));

  auto import = module->lookupSymbol<func::FuncOp>("effects.alias");
  ASSERT_TRUE(import);
  ASSERT_EQ(import.getArgumentTypes().size(), 1u);
  ASSERT_EQ(import.getResultTypes().size(), 1u);
  EXPECT_EQ(import.getArgumentTypes().front(),
            RankedTensorType::get({4}, IntegerType::get(&context, 32)));
  auto tie = import.getResultAttrOfType<IntegerAttr>(0, "iree.abi.tied");
  ASSERT_TRUE(tie);
  EXPECT_EQ(tie.getInt(), 0);
  func::CallOp call;
  module->walk([&](func::CallOp candidate) { call = candidate; });
  ASSERT_TRUE(call);
  auto callTies = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(callTies);
  ASSERT_EQ(callTies.size(), 1u);
  EXPECT_EQ(cast<IntegerAttr>(callTies[0]).getInt(), 0);
  EXPECT_EQ(import->getAttrOfType<StringAttr>("iree.abi.model").getValue(),
            "coarse-fences");
  EXPECT_TRUE(import->hasAttr("iree.abi.await_completion"));
}

TEST_F(MixedTokenTensorCustomCallTest,
       SupportsMultipleTokenOperandsAndTokenlessSideOfCall) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @consume(%input: tensor<2xi32>) -> tensor<2xi32> {
        %first = stablehlo.create_token : !stablehlo.token
        %second = stablehlo.create_token : !stablehlo.token
        %output = stablehlo.custom_call @test.consume(%input, %first, %second) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<2xi32>, !stablehlo.token, !stablehlo.token) -> tensor<2xi32>
        return %output : tensor<2xi32>
      }
      func.func public @produce(%input: tensor<2xi32>) {
        %token = stablehlo.custom_call @test.produce(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<2xi32>) -> !stablehlo.token
        return
      }
      func.func public @data_only(%input: tensor<2xi32>) -> tensor<2xi32> {
        %output = stablehlo.custom_call @test.data_only(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<2xi32>) -> tensor<2xi32>
        return %output : tensor<2xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.consume", makeHandler("effects.consume", trace))));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.produce", makeHandler("effects.produce", trace))));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.data_only", makeHandler("effects.data_only", trace))));
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));

  auto consume = module->lookupSymbol<func::FuncOp>("effects.consume");
  ASSERT_TRUE(consume);
  EXPECT_EQ(consume.getNumArguments(), 1u);
  EXPECT_EQ(consume.getNumResults(), 1u);
  auto produce = module->lookupSymbol<func::FuncOp>("effects.produce");
  ASSERT_TRUE(produce);
  EXPECT_EQ(produce.getNumArguments(), 1u);
  EXPECT_TRUE(produce.getResultTypes().empty());
  auto dataOnly = module->lookupSymbol<func::FuncOp>("effects.data_only");
  ASSERT_TRUE(dataOnly);
  EXPECT_EQ(dataOnly.getNumArguments(), 1u);
  EXPECT_EQ(dataOnly.getNumResults(), 1u);
}

TEST_F(MixedTokenTensorCustomCallTest, DataOnlySynchronousTargetUsesFastPath) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @run(%input: tensor<2xi32>) -> tensor<2xi32> {
        %output = stablehlo.custom_call @test.data_only(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<2xi32>) -> tensor<2xi32>
        return %output : tensor<2xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.data_only", makeHandler("effects.data_only", trace))));
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(trace, (std::vector<std::string>{"test.data_only"}));
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
}

TEST_F(MixedTokenTensorCustomCallTest,
       TensorAliasesRequireSynchronousTensorOptIn) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @run(%input: tensor<4xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %updated = stablehlo.custom_call @test.alias(%input, %token) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>, !stablehlo.token) -> tensor<4xi32>
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string original = print(*module);
  for (bool synchronous : {false, true}) {
    OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone()));
    std::vector<std::string> trace;
    TargetRegistry registry;
    if (synchronous) {
      ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
          "test.alias", makeHandler("effects.alias", trace))));
    } else {
      ASSERT_TRUE(succeeded(registry.addCustomCall(
          "test.alias", makeHandler("effects.alias", trace), {},
          TargetRegistry::AliasSupport::Tensor)));
    }
    EXPECT_FALSE(run(*clone, registry));
    EXPECT_TRUE(trace.empty());
    EXPECT_EQ(print(*clone), original);
    EXPECT_FALSE(clone->lookupSymbol<func::FuncOp>("effects.alias"));
  }
}

TEST_F(MixedTokenTensorCustomCallTest,
       DeclinedAliasCallRollsBackEarlierTokenizedRewrite) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @run(%input: tensor<4xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %next, %updated = stablehlo.custom_call @test.alias(%token, %input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1], operand_index = 1,
            operand_tuple_indices = []>]
        } : (!stablehlo.token, tensor<4xi32>) ->
            (!stablehlo.token, tensor<4xi32>)
        %done = stablehlo.custom_call @test.fail(%next) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string original = print(*module);
  std::vector<std::string> trace;
  unsigned successfulRewrites = 0;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.alias", makeHandler("effects.alias", trace, &successfulRewrites),
      {}, TargetRegistry::AliasSupport::Tensor)));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.fail",
      [&trace](mlir::stablehlo::CustomCallOp op,
               PatternRewriter &) -> LogicalResult {
        trace.push_back(op.getCallTargetName().str());
        return failure();
      })));
  EXPECT_FALSE(run(*module, registry));
  EXPECT_GT(successfulRewrites, 0u);
  EXPECT_TRUE(llvm::is_contained(trace, "test.fail"));
  EXPECT_EQ(print(*module), original);
}

// The call graph check walks a long chain without one C++ frame per call.
TEST_F(MixedTokenTensorCustomCallTest, AcceptsLongAcyclicTokenCallChain) {
  constexpr int kDepth = 20000;
  std::string source = R"mlir(
    module {
      func.func public @main(%input: tensor<2xi32>) -> tensor<2xi32> {
        %token = stablehlo.create_token : !stablehlo.token
        %output, %done = call @link0(%input, %token)
            : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
        return %output : tensor<2xi32>
      }
  )mlir";
  for (int i = 0; i < kDepth; ++i) {
    std::string next = i + 1 < kDepth ? "call @link" + std::to_string(i + 1) +
                                            "(%input, %token)"
                                      : "stablehlo.custom_call @test.consume("
                                        "%input, %token) {api_version = 4 : "
                                        "i32, backend_config = {}, "
                                        "has_side_effect = true}";
    source += "func.func private @link" + std::to_string(i) +
              "(%input: tensor<2xi32>, %token: !stablehlo.token) -> "
              "(tensor<2xi32>, !stablehlo.token) {\n"
              "  %output, %done = " +
              next +
              " : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, "
              "!stablehlo.token)\n"
              "  return %output, %done : tensor<2xi32>, !stablehlo.token\n"
              "}\n";
  }
  source += "}\n";
  auto module = parseModule(source);
  ASSERT_TRUE(module);
  std::vector<std::string> trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.consume", makeHandler("effects.consume", trace))));
  EXPECT_TRUE(run(*module, registry));
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
}

TEST_F(MixedTokenTensorCustomCallTest, RejectsRecursiveTokenCalls) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main(%input: tensor<2xi32>) -> tensor<2xi32> {
        %token = stablehlo.create_token : !stablehlo.token
        %output, %done = call @ping(%input, %token)
            : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
        return %output : tensor<2xi32>
      }
      func.func private @ping(%input: tensor<2xi32>, %token: !stablehlo.token)
          -> (tensor<2xi32>, !stablehlo.token) {
        %output, %done = call @pong(%input, %token)
            : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
        return %output, %done : tensor<2xi32>, !stablehlo.token
      }
      func.func private @pong(%input: tensor<2xi32>, %token: !stablehlo.token)
          -> (tensor<2xi32>, !stablehlo.token) {
        %value, %next = stablehlo.custom_call @test.consume(%input, %token) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
        %output, %done = call @ping(%value, %next)
            : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
        return %output, %done : tensor<2xi32>, !stablehlo.token
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.consume", makeHandler("effects.consume", trace))));
  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });
  EXPECT_FALSE(run(*module, registry));
  EXPECT_NE(diagnostics.find("recursive token call graphs are unsupported"),
            std::string::npos);
}

TEST_F(MixedTokenTensorCustomCallTest, AcceptsTokenFreeCycles) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main(%input: tensor<2xi32>, %count: tensor<i32>)
          -> tensor<2xi32> {
        %token = stablehlo.create_token : !stablehlo.token
        %output, %done = stablehlo.custom_call @test.consume(%input, %token) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<2xi32>, !stablehlo.token) -> (tensor<2xi32>, !stablehlo.token)
        %even = call @even(%count) : (tensor<i32>) -> tensor<i1>
        return %output : tensor<2xi32>
      }
      func.func private @even(%count: tensor<i32>) -> tensor<i1> {
        %odd = call @odd(%count) : (tensor<i32>) -> tensor<i1>
        return %odd : tensor<i1>
      }
      func.func private @odd(%count: tensor<i32>) -> tensor<i1> {
        %even = call @even(%count) : (tensor<i32>) -> tensor<i1>
        return %even : tensor<i1>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.consume", makeHandler("effects.consume", trace))));
  EXPECT_TRUE(run(*module, registry));
  EXPECT_EQ(trace, (std::vector<std::string>{"test.consume"}));
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
