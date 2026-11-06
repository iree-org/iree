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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class TokenStructuredControlFlowTest : public ::testing::Test {
protected:
  TokenStructuredControlFlowTest() {
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  }

  OwningOpRef<ModuleOp> parseModule(StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    if (module) {
      EXPECT_TRUE(succeeded(verify(*module)));
    }
    return module;
  }

  bool run(ModuleOp module, TargetRegistry &registry) {
    PassManager manager(&context);
    manager.addPass(
        createRewriteRegisteredCustomCallsAndCompositesPass(registry));
    return succeeded(manager.run(module));
  }

  std::string print(ModuleOp module) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    module.print(stream);
    stream.flush();
    return text;
  }

  TargetRegistry makeRegistry(std::vector<std::string> &rewrittenTargets) {
    TargetRegistry registry;
    for (StringRef target :
         {"test.effect.first", "test.effect.second", "test.effect.third"}) {
      auto result = registry.addSynchronousTokenCustomCall(
          target,
          [targetName = target.str(),
           &rewrittenTargets](mlir::stablehlo::CustomCallOp op,
                              PatternRewriter &rewriter) -> LogicalResult {
            rewrittenTargets.push_back(op.getCallTargetName().str());
            ModuleOp module = op->getParentOfType<ModuleOp>();
            std::string calleeStorage =
                (Twine("effects.") + StringRef(targetName).drop_front(12))
                    .str();
            StringRef callee = calleeStorage;
            auto import = module.lookupSymbol<func::FuncOp>(callee);
            if (!import) {
              OpBuilder::InsertionGuard guard(rewriter);
              rewriter.setInsertionPointToStart(module.getBody());
              import = func::FuncOp::create(rewriter, op.getLoc(), callee,
                                            rewriter.getFunctionType({}, {}));
              import.setPrivate();
            }
            func::CallOp::create(rewriter, op.getLoc(), callee, TypeRange{},
                                 ValueRange{});
            rewriter.replaceOp(op, op.getOperand(0));
            return success();
          });
      if (failed(result)) {
        return registry;
      }
    }
    return registry;
  }

  MLIRContext context;
};

TEST_F(TokenStructuredControlFlowTest, ProjectsIfTokenResultsAndRegions) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @choose(%pred: tensor<i1>, %value: tensor<i32>)
          -> tensor<i32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %token, %result = "stablehlo.if"(%pred) ({
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next, %value) :
              (!stablehlo.token, tensor<i32>) -> ()
        }, {
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.second", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next, %value) :
              (!stablehlo.token, tensor<i32>) -> ()
        }) : (tensor<i1>) -> (!stablehlo.token, tensor<i32>)
        func.return %result : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> rewrittenTargets;
  TargetRegistry registry = makeRegistry(rewrittenTargets);
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto choose = module->lookupSymbol<func::FuncOp>("choose");
  ASSERT_TRUE(choose);
  auto ifOp = *choose.getBody().front().getOps<mlir::stablehlo::IfOp>().begin();
  EXPECT_EQ(ifOp.getNumResults(), 1u);
  EXPECT_EQ(ifOp.getResult(0).getType(), choose.getResultTypes().front());
  EXPECT_EQ(ifOp.getTrueBranch().front().getTerminator()->getNumOperands(), 1u);
  EXPECT_EQ(ifOp.getFalseBranch().front().getTerminator()->getNumOperands(),
            1u);
  EXPECT_EQ(rewrittenTargets.size(), 2u);
  EXPECT_TRUE(llvm::is_contained(rewrittenTargets, "test.effect.first"));
  EXPECT_TRUE(llvm::is_contained(rewrittenTargets, "test.effect.second"));
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
}

TEST_F(TokenStructuredControlFlowTest, ProjectsCaseTokenResults) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @choose(%index: tensor<i32>, %value: tensor<i32>)
          -> tensor<i32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %token, %result = "stablehlo.case"(%index) ({
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next, %value) :
              (!stablehlo.token, tensor<i32>) -> ()
        }, {
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.second", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next, %value) :
              (!stablehlo.token, tensor<i32>) -> ()
        }, {
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.third", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next, %value) :
              (!stablehlo.token, tensor<i32>) -> ()
        }) : (tensor<i32>) -> (!stablehlo.token, tensor<i32>)
        func.return %result : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> rewrittenTargets;
  TargetRegistry registry = makeRegistry(rewrittenTargets);
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto choose = module->lookupSymbol<func::FuncOp>("choose");
  ASSERT_TRUE(choose);
  auto caseOp =
      *choose.getBody().front().getOps<mlir::stablehlo::CaseOp>().begin();
  EXPECT_EQ(caseOp.getNumResults(), 1u);
  EXPECT_EQ(caseOp.getBranches().size(), 3u);
  for (Region &branch : caseOp.getBranches()) {
    EXPECT_EQ(branch.front().getTerminator()->getNumOperands(), 1u);
  }
  EXPECT_EQ(rewrittenTargets.size(), 3u);
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
}

TEST_F(TokenStructuredControlFlowTest, ProjectsWhileTokenState) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @loop(%init: tensor<i32>) -> tensor<i32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %index, %token = stablehlo.while(%iter = %init, %tok = %seed)
            : tensor<i32>, !stablehlo.token cond {
          %next = "stablehlo.custom_call"(%tok) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          %false = stablehlo.constant dense<false> : tensor<i1>
          stablehlo.return %false : tensor<i1>
        } do {
          %next = "stablehlo.custom_call"(%tok) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.second", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          stablehlo.return %iter, %next : tensor<i32>, !stablehlo.token
        }
        func.return %index : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> rewrittenTargets;
  TargetRegistry registry = makeRegistry(rewrittenTargets);
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto loop = module->lookupSymbol<func::FuncOp>("loop");
  ASSERT_TRUE(loop);
  auto whileOp =
      *loop.getBody().front().getOps<mlir::stablehlo::WhileOp>().begin();
  EXPECT_EQ(whileOp.getNumOperands(), 1u);
  EXPECT_EQ(whileOp.getNumResults(), 1u);
  EXPECT_EQ(whileOp.getCond().front().getNumArguments(), 1u);
  EXPECT_EQ(whileOp.getBody().front().getNumArguments(), 1u);
  EXPECT_EQ(whileOp.getCond().front().getTerminator()->getNumOperands(), 1u);
  EXPECT_EQ(whileOp.getBody().front().getTerminator()->getNumOperands(), 1u);
  EXPECT_EQ(rewrittenTargets.size(), 2u);
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
}

TEST_F(TokenStructuredControlFlowTest,
       ProjectsMixedWhileStateAndPreservesCondition) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @loop(%init: tensor<i32>) -> tensor<i32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %token, %index = stablehlo.while(%tok = %seed, %iter = %init)
            : !stablehlo.token, tensor<i32> cond {
          %next = "stablehlo.custom_call"(%tok) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          %continue = stablehlo.constant dense<true> : tensor<i1>
          stablehlo.return %continue : tensor<i1>
        } do {
          %next = "stablehlo.custom_call"(%tok) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.second", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          stablehlo.return %next, %iter : !stablehlo.token, tensor<i32>
        }
        func.return %index : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::vector<std::string> rewrittenTargets;
  TargetRegistry registry = makeRegistry(rewrittenTargets);
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto loop = module->lookupSymbol<func::FuncOp>("loop");
  ASSERT_TRUE(loop);
  auto whileOp =
      *loop.getBody().front().getOps<mlir::stablehlo::WhileOp>().begin();
  ASSERT_EQ(whileOp.getNumOperands(), 1u);
  ASSERT_EQ(whileOp.getNumResults(), 1u);
  EXPECT_EQ(whileOp.getOperands().front().getType(),
            loop.getArgument(0).getType());
  EXPECT_EQ(whileOp.getResult(0).getType(), loop.getResultTypes().front());
  ASSERT_EQ(whileOp.getCond().front().getNumArguments(), 1u);
  EXPECT_EQ(whileOp.getCond().front().getArgument(0).getType(),
            loop.getArgument(0).getType());
  auto conditionReturn = cast<mlir::stablehlo::ReturnOp>(
      whileOp.getCond().front().getTerminator());
  ASSERT_EQ(conditionReturn.getNumOperands(), 1u);
  EXPECT_EQ(conditionReturn.getOperand(0).getType(),
            RankedTensorType::get({}, IntegerType::get(&context, 1)));
  ASSERT_EQ(whileOp.getBody().front().getNumArguments(), 1u);
  EXPECT_EQ(whileOp.getBody().front().getArgument(0).getType(),
            loop.getArgument(0).getType());
  auto bodyReturn = cast<mlir::stablehlo::ReturnOp>(
      whileOp.getBody().front().getTerminator());
  ASSERT_EQ(bodyReturn.getNumOperands(), 1u);
  EXPECT_EQ(bodyReturn.getOperand(0), whileOp.getBody().front().getArgument(0));
  EXPECT_EQ(rewrittenTargets.size(), 2u);
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
}

TEST_F(TokenStructuredControlFlowTest,
       UnknownWhileConditionOrBodyConsumerDeclinesAtomically) {
  auto module = parseModule(R"mlir(
      module {
        func.func public @loop(%init: tensor<i32>) -> tensor<i32> {
          %seed = stablehlo.create_token : !stablehlo.token
          %index, %token = stablehlo.while(%iter = %init, %tok = %seed)
              : tensor<i32>, !stablehlo.token cond {
            %first = "stablehlo.custom_call"(%tok) {
              api_version = 4 : i32, backend_config = {},
              call_target_name = "test.effect.first", has_side_effect = true
            } : (!stablehlo.token) -> !stablehlo.token
            %next = "stablehlo.custom_call"(%first) {
              api_version = 4 : i32, backend_config = {},
              call_target_name = "test.unknown", has_side_effect = true
            } : (!stablehlo.token) -> !stablehlo.token
            %predicate = stablehlo.constant dense<false> : tensor<i1>
            stablehlo.return %predicate : tensor<i1>
          } do {
            %first = "stablehlo.custom_call"(%tok) {
              api_version = 4 : i32, backend_config = {},
              call_target_name = "test.effect.second", has_side_effect = true
            } : (!stablehlo.token) -> !stablehlo.token
            %next = "stablehlo.custom_call"(%first) {
              api_version = 4 : i32, backend_config = {},
              call_target_name = "test.unknown", has_side_effect = true
            } : (!stablehlo.token) -> !stablehlo.token
            stablehlo.return %iter, %next : tensor<i32>, !stablehlo.token
          }
          func.return %index : tensor<i32>
        }
      }
    )mlir");
  ASSERT_TRUE(module);
  const std::string original = print(*module);
  std::vector<std::string> rewrittenTargets;
  TargetRegistry registry = makeRegistry(rewrittenTargets);
  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(rewrittenTargets.empty());
  EXPECT_EQ(print(*module), original);
}

TEST_F(TokenStructuredControlFlowTest,
       DeclinedWhileRewriteRollsBackEarlierCloneChanges) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @loop(%init: tensor<i32>) -> tensor<i32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %index, %token = stablehlo.while(%iter = %init, %tok = %seed)
            : tensor<i32>, !stablehlo.token cond {
          %next = "stablehlo.custom_call"(%tok) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          %predicate = stablehlo.constant dense<false> : tensor<i1>
          stablehlo.return %predicate : tensor<i1>
        } do {
          %next = "stablehlo.custom_call"(%tok) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.second", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          stablehlo.return %iter, %next : tensor<i32>, !stablehlo.token
        }
        func.return %index : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string original = print(*module);
  std::vector<std::string> attemptedTargets;
  unsigned successfulRewrites = 0;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.first",
      [&attemptedTargets,
       &successfulRewrites](mlir::stablehlo::CustomCallOp op,
                            PatternRewriter &rewriter) -> LogicalResult {
        attemptedTargets.push_back(op.getCallTargetName().str());
        ModuleOp clone = op->getParentOfType<ModuleOp>();
        clone->setAttr("test.clone.mutated", rewriter.getUnitAttr());
        auto import = clone.lookupSymbol<func::FuncOp>("effects.first");
        if (!import) {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(clone.getBody());
          import = func::FuncOp::create(rewriter, op.getLoc(), "effects.first",
                                        rewriter.getFunctionType({}, {}));
          import.setPrivate();
        }
        func::CallOp::create(rewriter, op.getLoc(), "effects.first",
                             TypeRange{}, ValueRange{});
        rewriter.replaceOp(op, op.getOperand(0));
        ++successfulRewrites;
        return success();
      })));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.second",
      [&attemptedTargets](mlir::stablehlo::CustomCallOp op,
                          PatternRewriter &) -> LogicalResult {
        attemptedTargets.push_back(op.getCallTargetName().str());
        return failure();
      })));

  EXPECT_FALSE(run(*module, registry));
  EXPECT_GT(successfulRewrites, 0u);
  EXPECT_TRUE(llvm::is_contained(attemptedTargets, "test.effect.second"));
  EXPECT_EQ(print(*module), original);
}

TEST_F(TokenStructuredControlFlowTest,
       UnknownCapturedBranchConsumerDeclinesAtomically) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @choose(%pred: tensor<i1>) {
        %seed = stablehlo.create_token : !stablehlo.token
        %result = "stablehlo.if"(%pred) ({
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next) : (!stablehlo.token) -> ()
        }, {
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.unknown", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%next) : (!stablehlo.token) -> ()
        }) : (tensor<i1>) -> !stablehlo.token
        func.return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string original = print(*module);
  std::vector<std::string> rewrittenTargets;
  TargetRegistry registry = makeRegistry(rewrittenTargets);
  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(rewrittenTargets.empty());
  EXPECT_EQ(print(*module), original);
}

TEST_F(TokenStructuredControlFlowTest,
       DeclinedBranchRewriteRollsBackEarlierCloneChanges) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @choose(%pred: tensor<i1>) {
        %seed = stablehlo.create_token : !stablehlo.token
        %result = "stablehlo.if"(%pred) ({
          %next = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          %done = "stablehlo.custom_call"(%next) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.second", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%done) : (!stablehlo.token) -> ()
        }, {
          "stablehlo.return"(%seed) : (!stablehlo.token) -> ()
        }) : (tensor<i1>) -> !stablehlo.token
        func.return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string original = print(*module);
  std::vector<std::string> attemptedTargets;
  unsigned successfulRewrites = 0;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.first",
      [&attemptedTargets,
       &successfulRewrites](mlir::stablehlo::CustomCallOp op,
                            PatternRewriter &rewriter) -> LogicalResult {
        attemptedTargets.push_back(op.getCallTargetName().str());
        ModuleOp clone = op->getParentOfType<ModuleOp>();
        clone->setAttr("test.clone.mutated", rewriter.getUnitAttr());
        auto import = clone.lookupSymbol<func::FuncOp>("effects.first");
        if (!import) {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(clone.getBody());
          import = func::FuncOp::create(rewriter, op.getLoc(), "effects.first",
                                        rewriter.getFunctionType({}, {}));
          import.setPrivate();
        }
        func::CallOp::create(rewriter, op.getLoc(), "effects.first",
                             TypeRange{}, ValueRange{});
        rewriter.replaceOp(op, op.getOperand(0));
        ++successfulRewrites;
        return success();
      })));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.second",
      [&attemptedTargets](mlir::stablehlo::CustomCallOp op,
                          PatternRewriter &) -> LogicalResult {
        attemptedTargets.push_back(op.getCallTargetName().str());
        return failure();
      })));

  EXPECT_FALSE(run(*module, registry));
  EXPECT_GT(successfulRewrites, 0u);
  EXPECT_TRUE(llvm::is_contained(attemptedTargets, "test.effect.second"));
  EXPECT_EQ(print(*module), original);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
