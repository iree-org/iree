// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/CarriedFenceAnalysis.h"
#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class CarriedFenceAnalysisTest : public ::testing::Test {
protected:
  CarriedFenceAnalysisTest() {
    context.loadDialect<arith::ArithDialect, cf::ControlFlowDialect,
                        func::FuncDialect, scf::SCFDialect,
                        IREE::Flow::FlowDialect, IREE::HAL::HALDialect,
                        IREE::Stream::StreamDialect, IREE::Util::UtilDialect>();
  }

  OwningOpRef<ModuleOp> parseLoop(StringRef helpers, StringRef body) {
    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << "module {\n"
           << helpers << R"mlir(
      func.func @main(%seed: !hal.fence, %device: !hal.device,
                      %cond: i1, %n: index) -> !hal.fence {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %out = scf.for %i = %c0 to %n step %c1
            iter_args(%state = %seed) -> (!hal.fence) {
          %fresh = hal.fence.create device(%device : !hal.device)
              flags("None") : !hal.fence
    )mlir" << body
           << R"mlir(
          scf.yield %result : !hal.fence
        }
        return %out : !hal.fence
      }
    })mlir";
    return parseSourceString<ModuleOp>(source, &context);
  }

  static scf::ForOp getLoop(ModuleOp module) {
    scf::ForOp result;
    module.walk([&](scf::ForOp loop) {
      if (!result) {
        result = loop;
      }
    });
    return result;
  }

  static std::string print(ModuleOp module) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    module.print(stream);
    return text;
  }

  void expectHelperFacts(StringRef helperBody, bool holds, bool grows) {
    std::string helpers = R"mlir(
      func.func private @helper(%carried: !hal.fence, %fresh: !hal.fence,
                                %cond: i1) -> !hal.fence {
    )mlir";
    helpers += helperBody;
    helpers += "}\n";
    auto module = parseLoop(helpers, R"mlir(
      %result = func.call @helper(%state, %fresh, %cond)
          : (!hal.fence, !hal.fence, i1) -> !hal.fence
    )mlir");
    ASSERT_TRUE(module);
    auto loop = getLoop(*module);
    Value value = loop.getBody()->getTerminator()->getOperand(0);
    std::string before = print(*module);
    auto facts = analyzeLoopCarriedFences(*loop.getBody(), ValueRange{value});
    ASSERT_TRUE(succeeded(facts));
    EXPECT_EQ(facts->lookup(value).holds, holds);
    EXPECT_EQ(facts->lookup(value).grows, grows);
    EXPECT_EQ(print(*module), before);
    // Check the consumer, too: a hidden growing join needs a provider call;
    // passing through or returning a fresh fence does not.
    ASSERT_TRUE(succeeded(consolidateLoopCarriedFences(*module)));
    unsigned consolidations = 0;
    module->walk([&](func::CallOp call) {
      consolidations += call.getCallee() == "stablehlo_io.consolidate_async";
    });
    EXPECT_EQ(consolidations, grows ? 1u : 0u);
    EXPECT_TRUE(succeeded(verify(*module)));
  }

  MLIRContext context;
};

TEST_F(CarriedFenceAnalysisTest, JoinThroughCFGBlockArgument) {
  expectHelperFacts(R"mlir(
    %joined = hal.fence.join at([%carried, %fresh]) flags("None") -> !hal.fence
    cf.br ^exit(%joined : !hal.fence)
  ^exit(%result: !hal.fence):
    return %result : !hal.fence
  )mlir",
                    true, true);
}

TEST_F(CarriedFenceAnalysisTest, ConditionalCFGMerge) {
  expectHelperFacts(R"mlir(
    cf.cond_br %cond, ^join, ^fresh_only
  ^join:
    %joined = hal.fence.join at([%carried, %fresh]) flags("None") -> !hal.fence
    cf.br ^exit(%joined : !hal.fence)
  ^fresh_only:
    cf.br ^exit(%fresh : !hal.fence)
  ^exit(%result: !hal.fence):
    return %result : !hal.fence
  )mlir",
                    true, true);
}

TEST_F(CarriedFenceAnalysisTest, MultipleReturns) {
  expectHelperFacts(R"mlir(
    cf.cond_br %cond, ^join, ^fresh_only
  ^join:
    %joined = hal.fence.join at([%carried, %fresh]) flags("None") -> !hal.fence
    return %joined : !hal.fence
  ^fresh_only:
    return %fresh : !hal.fence
  )mlir",
                    true, true);
}

TEST_F(CarriedFenceAnalysisTest, CyclicCFGReachesFixedPoint) {
  expectHelperFacts(R"mlir(
    cf.br ^cycle(%carried : !hal.fence)
  ^cycle(%value: !hal.fence):
    %joined = hal.fence.join at([%value, %fresh]) flags("None") -> !hal.fence
    cf.cond_br %cond, ^cycle(%joined : !hal.fence), ^exit(%joined : !hal.fence)
  ^exit(%result: !hal.fence):
    return %result : !hal.fence
  )mlir",
                    true, true);
}

TEST_F(CarriedFenceAnalysisTest, SelectionIsNotAJoin) {
  expectHelperFacts(R"mlir(
    cf.cond_br %cond, ^exit(%carried : !hal.fence), ^exit(%fresh : !hal.fence)
  ^exit(%result: !hal.fence):
    return %result : !hal.fence
  )mlir",
                    true, false);
}

TEST_F(CarriedFenceAnalysisTest, FreshOnlyCFGIsNotConsolidated) {
  expectHelperFacts(R"mlir(
    cf.br ^exit(%fresh : !hal.fence)
  ^exit(%result: !hal.fence):
    return %result : !hal.fence
  )mlir",
                    false, false);
}

TEST_F(CarriedFenceAnalysisTest, SharedSummaryKeepsCallSiteBindings) {
  auto module = parseLoop(R"mlir(
    func.func private @identity(%value: !hal.fence) -> !hal.fence {
      return %value : !hal.fence
    }
  )mlir",
                          R"mlir(
    %result = func.call @identity(%state) : (!hal.fence) -> !hal.fence
    %other = func.call @identity(%fresh) : (!hal.fence) -> !hal.fence
  )mlir");
  ASSERT_TRUE(module);
  auto loop = getLoop(*module);
  SmallVector<Value> values;
  loop.getBody()->walk(
      [&](func::CallOp call) { values.push_back(call.getResult(0)); });
  ASSERT_EQ(values.size(), 2u);
  CarriedFenceAnalysisStats stats;
  auto facts = analyzeLoopCarriedFences(*loop.getBody(), values, &stats);
  ASSERT_TRUE(succeeded(facts));
  EXPECT_TRUE(facts->lookup(values[0]).holds);
  EXPECT_FALSE(facts->lookup(values[0]).grows);
  EXPECT_FALSE(facts->lookup(values[1]).holds);
  EXPECT_FALSE(facts->lookup(values[1]).grows);
  EXPECT_EQ(stats.helperSummaries, 1u);
}

TEST_F(CarriedFenceAnalysisTest, UnsupportedProducerIsConservative) {
  context.allowUnregisteredDialects();
  expectHelperFacts(R"mlir(
    %result = "unknown.forward"(%carried) : (!hal.fence) -> !hal.fence
    return %result : !hal.fence
  )mlir",
                    true, true);
}

TEST_F(CarriedFenceAnalysisTest, RecursiveHelpersAreConservative) {
  auto module = parseLoop(R"mlir(
    func.func private @one(%value: !hal.fence) -> !hal.fence {
      %r = func.call @two(%value) : (!hal.fence) -> !hal.fence
      return %r : !hal.fence
    }
    func.func private @two(%value: !hal.fence) -> !hal.fence {
      %r = func.call @one(%value) : (!hal.fence) -> !hal.fence
      return %r : !hal.fence
    }
  )mlir",
                          R"mlir(
    %result = func.call @one(%state) : (!hal.fence) -> !hal.fence
  )mlir");
  ASSERT_TRUE(module);
  auto loop = getLoop(*module);
  Value value = loop.getBody()->getTerminator()->getOperand(0);
  CarriedFenceAnalysisStats stats;
  auto facts =
      analyzeLoopCarriedFences(*loop.getBody(), ValueRange{value}, &stats);
  ASSERT_TRUE(succeeded(facts));
  EXPECT_TRUE(facts->lookup(value).grows);
  EXPECT_EQ(stats.helperSummaries, 2u);
}

TEST_F(CarriedFenceAnalysisTest, DeepSelectAndBarrierChain) {
  constexpr unsigned depth = 8192;
  std::string body;
  llvm::raw_string_ostream stream(body);
  std::string previous = "%state";
  for (unsigned i = 0; i < depth; ++i) {
    stream << "%b" << i << " = util.optimization_barrier " << previous
           << " : !hal.fence\n"
           << "%s" << i << " = arith.select %cond, %b" << i
           << ", %fresh : !hal.fence\n";
    previous = "%s" + std::to_string(i);
  }
  stream << "%result = hal.fence.join at([" << previous
         << ", %fresh]) flags(\"None\") -> !hal.fence\n";
  auto module = parseLoop({}, body);
  ASSERT_TRUE(module);
  auto loop = getLoop(*module);
  Value value = loop.getBody()->getTerminator()->getOperand(0);
  CarriedFenceAnalysisStats stats;
  auto facts =
      analyzeLoopCarriedFences(*loop.getBody(), ValueRange{value}, &stats);
  ASSERT_TRUE(succeeded(facts));
  EXPECT_TRUE(facts->lookup(value).grows);
  EXPECT_LT(stats.operationVisits, 20u * depth);
  EXPECT_LT(stats.latticeUpdates, 20u * depth);
}

TEST_F(CarriedFenceAnalysisTest, DeepHelperChainSolvesEachSummaryOnce) {
  constexpr unsigned depth = 2048;
  std::string helpers;
  llvm::raw_string_ostream stream(helpers);
  for (unsigned i = 0; i < depth; ++i) {
    stream << "func.func private @h" << i
           << "(%a: !hal.fence, %b: !hal.fence) -> !hal.fence {\n";
    if (i + 1 == depth) {
      stream
          << "%r = hal.fence.join at([%a, %b]) flags(\"None\") -> !hal.fence\n";
    } else {
      stream << "%r = func.call @h" << i + 1
             << "(%a, %b) : (!hal.fence, !hal.fence) -> !hal.fence\n";
    }
    stream << "return %r : !hal.fence\n}\n";
  }
  auto module = parseLoop(helpers, R"mlir(
    %result = func.call @h0(%state, %fresh) : (!hal.fence, !hal.fence) -> !hal.fence
  )mlir");
  ASSERT_TRUE(module);
  auto loop = getLoop(*module);
  Value value = loop.getBody()->getTerminator()->getOperand(0);
  CarriedFenceAnalysisStats stats;
  auto facts =
      analyzeLoopCarriedFences(*loop.getBody(), ValueRange{value}, &stats);
  ASSERT_TRUE(succeeded(facts));
  EXPECT_TRUE(facts->lookup(value).grows);
  EXPECT_EQ(stats.helperSummaries, depth);
  EXPECT_EQ(stats.helperCallEdges, depth);
  EXPECT_LT(stats.callInstantiations, 20u * depth);
  EXPECT_LT(stats.latticeUpdates, 20u * depth);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
