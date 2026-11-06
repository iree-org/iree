// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"

#include <algorithm>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class TokenCustomCallTest : public ::testing::Test {
protected:
  TokenCustomCallTest() {
    context.loadDialect<func::FuncDialect, scf::SCFDialect,
                        mlir::stablehlo::StablehloDialect>();
  }

  OwningOpRef<ModuleOp> parseModule(StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    if (module) {
      EXPECT_TRUE(succeeded(verify(*module)));
    }
    return module;
  }

  std::string print(ModuleOp module) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    module.print(stream);
    return result;
  }

  bool run(ModuleOp module, const TargetRegistry &registry) {
    PassManager manager(&context);
    manager.addPass(
        createRewriteRegisteredCustomCallsAndCompositesPass(registry));
    return succeeded(manager.run(module));
  }

  MLIRContext context;
};

using CallbackTrace = std::vector<std::string>;

TargetRegistry::CustomCallHandler
makeSynchronousHandler(StringRef callee, CallbackTrace &trace,
                       bool decline = false,
                       unsigned *successfulRewrites = nullptr) {
  return [callee = callee.str(), &trace, decline,
          successfulRewrites](mlir::stablehlo::CustomCallOp op,
                              PatternRewriter &rewriter) -> LogicalResult {
    trace.push_back(op.getCallTargetName().str());
    if (decline) {
      return failure();
    }

    ModuleOp module = op->getParentOfType<ModuleOp>();
    module->setAttr("test.effect.rewritten", rewriter.getUnitAttr());
    auto type = rewriter.getFunctionType({}, {});
    auto import = module.lookupSymbol<func::FuncOp>(callee);
    if (!import) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      import = func::FuncOp::create(rewriter, op.getLoc(), callee, type);
      import.setPrivate();
    }
    func::CallOp::create(rewriter, op.getLoc(), callee, TypeRange{},
                         ValueRange{});
    rewriter.replaceOp(op, op.getOperand(0));
    if (successfulRewrites) {
      ++*successfulRewrites;
    }
    return success();
  };
}

void registerHandlers(TargetRegistry &registry, CallbackTrace &trace) {
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.first", makeSynchronousHandler("effects.first", trace))));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.second", makeSynchronousHandler("effects.second", trace))));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.fail", makeSynchronousHandler("effects.fail", trace))));
}

TEST_F(TokenCustomCallTest, ForkJoinAndMultipleAfterAllPreserveEffectOrder) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %left = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        %right = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.second", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        %joined = stablehlo.after_all %left, %right : !stablehlo.token
        %joined_empty = stablehlo.after_all : !stablehlo.token
        %ordered = stablehlo.after_all %joined, %joined_empty : !stablehlo.token
        %done = "stablehlo.custom_call"(%ordered) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(trace.size(), 3);
  EXPECT_EQ(std::count(trace.begin(), trace.end(), "test.effect.first"), 2);
  EXPECT_EQ(std::count(trace.begin(), trace.end(), "test.effect.second"), 1);
  EXPECT_TRUE(module->getOperation()->hasAttr("test.effect.rewritten"));
  EXPECT_EQ(print(*module).find("stablehlo.token"), std::string::npos);
  EXPECT_EQ(print(*module).find("stablehlo.after_all"), std::string::npos);
  EXPECT_EQ(print(*module).find("stablehlo.custom_call"), std::string::npos);
  std::vector<std::string> callees;
  module->walk(
      [&](func::CallOp call) { callees.push_back(call.getCallee().str()); });
  EXPECT_EQ(callees, (std::vector<std::string>{
                         "effects.first", "effects.second", "effects.first"}));
}

TEST_F(TokenCustomCallTest, EmptyAfterAllPreservesEffect) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main() {
        %empty = stablehlo.after_all : !stablehlo.token
        %done = "stablehlo.custom_call"(%empty) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.second", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(trace, (CallbackTrace{"test.effect.second"}));
  EXPECT_EQ(print(*module).find("!stablehlo.token"), std::string::npos);
  std::vector<std::string> callees;
  module->walk(
      [&](func::CallOp call) { callees.push_back(call.getCallee().str()); });
  EXPECT_EQ(callees, (std::vector<std::string>{"effects.second"}));
}

TEST_F(TokenCustomCallTest, UnknownConsumerDeclinesBeforeCallbacksOrMutation) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main(%data: tensor<2xf32>)
          -> (tensor<2xf32> {test.result = "retained"}) {
        %seed = stablehlo.create_token : !stablehlo.token
        %known = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        %unknown = "stablehlo.custom_call"(%known) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.unknown", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return %data : tensor<2xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
}

TEST_F(TokenCustomCallTest, PublicTokenFunctionBoundaryDeclinesAtomically) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @consume(%token: !stablehlo.token) -> !stablehlo.token {
        return %token : !stablehlo.token
      }
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %passed = func.call @consume(%seed) : (!stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%passed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
}

TEST_F(TokenCustomCallTest,
       RecursiveTokenClosureThroughTokenFreePublicHelperDeclinesAtomically) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @leaf(%token: !stablehlo.token)
          -> !stablehlo.token {
        func.call @bridge() : () -> ()
        return %token : !stablehlo.token
      }
      func.func public @bridge() {
        func.call @main() : () -> ()
        return
      }
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %leaf_result = func.call @leaf(%seed)
            : (!stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%leaf_result) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
}

TEST_F(TokenCustomCallTest,
       TokenFreeRecursiveCycleDoesNotBlockSynchronousTokenRewrite) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @cycle_a() {
        func.call @cycle_b() : () -> ()
        return
      }
      func.func public @cycle_b() {
        func.call @cycle_a() : () -> ()
        return
      }
      func.func public @main() {
        func.call @cycle_a() : () -> ()
        %seed = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(trace, (CallbackTrace{"test.effect.first"}));
  auto cycleA = module->lookupSymbol<func::FuncOp>("cycle_a");
  auto cycleB = module->lookupSymbol<func::FuncOp>("cycle_b");
  ASSERT_TRUE(cycleA);
  ASSERT_TRUE(cycleB);
  EXPECT_TRUE(cycleA.getFunctionType().getInputs().empty());
  EXPECT_TRUE(cycleA.getFunctionType().getResults().empty());
  EXPECT_TRUE(cycleB.getFunctionType().getInputs().empty());
  EXPECT_TRUE(cycleB.getFunctionType().getResults().empty());
}

TEST_F(TokenCustomCallTest, SCFTokenRegionDeclinesAtomically) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main(%condition: i1) {
        %token = scf.if %condition -> (!stablehlo.token) {
          %then_token = stablehlo.create_token : !stablehlo.token
          scf.yield %then_token : !stablehlo.token
        } else {
          %else_token = stablehlo.create_token : !stablehlo.token
          scf.yield %else_token : !stablehlo.token
        }
        %done = "stablehlo.custom_call"(%token) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
}

TEST_F(TokenCustomCallTest, SCFRegionContainingTokenEffectDeclinesAtomically) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main(%condition: i1) {
        scf.if %condition {
          %seed = stablehlo.create_token : !stablehlo.token
          %done = "stablehlo.custom_call"(%seed) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
        }
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
}

TEST_F(TokenCustomCallTest, CallbackDeclineRollsBackEarlierRewrite) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %first = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        %second = "stablehlo.custom_call"(%first) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.fail", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  unsigned successfulRewrites = 0;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.first",
      makeSynchronousHandler("effects.first", trace,
                             /*decline=*/false, &successfulRewrites))));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.fail", makeSynchronousHandler("effects.fail", trace,
                                                 /*decline=*/true))));

  EXPECT_FALSE(run(*module, registry));
  auto first = std::find(trace.begin(), trace.end(), "test.effect.first");
  auto failure = std::find(trace.begin(), trace.end(), "test.effect.fail");
  ASSERT_NE(first, trace.end());
  ASSERT_NE(failure, trace.end());
  EXPECT_GE(successfulRewrites, 1);
  EXPECT_EQ(print(*module), before);
  EXPECT_FALSE(module->getOperation()->hasAttr("test.effect.rewritten"));
}

TEST_F(TokenCustomCallTest, GenericRegistrationDoesNotOptIntoTokenFlow) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.effect.first", makeSynchronousHandler("effects.first", trace))));

  EXPECT_FALSE(run(*module, registry));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
}

TEST_F(TokenCustomCallTest,
       DirectPatternsCannotBypassSynchronousTokenPreflight) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.first", makeSynchronousHandler("effects.first", trace))));

  RewritePatternSet patterns(&context);
  populateTargetRewritePatterns(patterns, registry);
  ASSERT_TRUE(succeeded(applyPatternsGreedily(*module, std::move(patterns))));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(TokenCustomCallTest, DirectPatternsCannotDispatchGenericTokenHandler) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.custom_call"(%seed) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);
  CallbackTrace trace;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.effect.first", makeSynchronousHandler("effects.first", trace))));

  RewritePatternSet patterns(&context);
  populateTargetRewritePatterns(patterns, registry);
  ASSERT_TRUE(succeeded(applyPatternsGreedily(*module, std::move(patterns))));
  EXPECT_TRUE(trace.empty());
  EXPECT_EQ(print(*module), before);
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(TokenCustomCallTest, NonMatchingRegistriesDoNotActivateTokenPreflight) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @main(%condition: i1) {
        scf.if %condition {
          %unused = stablehlo.create_token : !stablehlo.token
        }
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  const std::string before = print(*module);

  CallbackTrace trace;
  TargetRegistry emptyRegistry;
  auto emptyModule = OwningOpRef<ModuleOp>(cast<ModuleOp>(module->clone()));
  EXPECT_TRUE(run(*emptyModule, emptyRegistry));
  const std::string emptyResult = print(*emptyModule);
  EXPECT_EQ(emptyResult.find("!stablehlo.token"), std::string::npos);
  EXPECT_EQ(emptyResult.find("scf.if"), std::string::npos);

  TargetRegistry compositeOnlyRegistry;
  ASSERT_TRUE(succeeded(compositeOnlyRegistry.addComposite(
      "test.composite", 1, [](mlir::stablehlo::CompositeOp, PatternRewriter &) {
        return failure();
      })));
  auto compositeOnlyModule =
      OwningOpRef<ModuleOp>(cast<ModuleOp>(module->clone()));
  EXPECT_TRUE(run(*compositeOnlyModule, compositeOnlyRegistry));
  EXPECT_EQ(print(*compositeOnlyModule), emptyResult);

  TargetRegistry unusedSyncRegistry;
  ASSERT_TRUE(succeeded(unusedSyncRegistry.addSynchronousTokenCustomCall(
      "test.effect.first", makeSynchronousHandler("effects.first", trace))));
  auto unusedSyncModule =
      OwningOpRef<ModuleOp>(cast<ModuleOp>(module->clone()));
  EXPECT_TRUE(run(*unusedSyncModule, unusedSyncRegistry));
  EXPECT_EQ(print(*unusedSyncModule), emptyResult);
  EXPECT_EQ(print(*module), before);
  EXPECT_TRUE(trace.empty());
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
