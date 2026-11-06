// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/VM/Transforms/Passes.h"

#include <gtest/gtest.h>

#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

namespace mlir::iree_compiler {
namespace {

class ConversionOptionsTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { IREE::VM::registerVMPasses(); }

  ConversionOptionsTest() {
    context.loadDialect<IREE::HAL::HALDialect, IREE::Util::UtilDialect>();
  }

  static std::string printPipeline(OpPassManager &manager) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    manager.printAsTextualPipeline(stream);
    return text;
  }

  MLIRContext context;
};

TEST_F(ConversionOptionsTest, IndependentInstancesAndTextualRoundTrip) {
  // The same context shares dialect interfaces and cached import modules.
  // Switching policy between passes must not leave configuration on either.
  for (bool cooperative : {true, false, true}) {
    auto module = parseSourceString<ModuleOp>(R"mlir(
      module {
        util.func public @split(%base: !hal.channel, %color: i32, %key: i32)
            -> !hal.channel {
          %split = hal.channel.split<%base : !hal.channel>
                      color(%color) key(%key) flags("None") : !hal.channel
          util.return %split : !hal.channel
        }
      }
    )mlir",
                                              &context);
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));
    IREE::VM::ConversionPassOptions options;
    options.indexBits = 32;
    options.cooperativeChannelSplit = cooperative;
    PassManager original(&context, ModuleOp::getOperationName());
    original.addPass(IREE::VM::createConversionPass(options));
    std::string pipeline = printPipeline(original);
    EXPECT_NE(pipeline.find(cooperative ? "cooperative-channel-split=true"
                                        : "cooperative-channel-split=false"),
              std::string::npos);
    auto parsed = parsePassPipeline(pipeline);
    ASSERT_TRUE(succeeded(parsed));
    PassManager roundTripped(&context, ModuleOp::getOperationName());
    static_cast<OpPassManager &>(roundTripped) = std::move(*parsed);
    EXPECT_EQ(printPipeline(roundTripped), pipeline);
    ASSERT_TRUE(succeeded(roundTripped.run(*module)));
    ASSERT_TRUE(succeeded(verify(*module)));
    std::string output;
    llvm::raw_string_ostream stream(output);
    module->print(stream);
    EXPECT_NE(output.find(cooperative ? "vm.call @hal.channel.split.yieldable("
                                      : "vm.call @hal.channel.split("),
              std::string::npos);
  }
}

TEST_F(ConversionOptionsTest, ProgrammaticTargetOptionsReachConversionPass) {
  for (bool cooperative : {true, false}) {
    IREE::VM::TargetOptions options;
    options.cooperativeChannelSplit = cooperative;
    PassManager manager(&context);
    IREE::VM::buildVMTransformPassPipeline(manager, options);
    EXPECT_NE(printPipeline(manager).find(
                  cooperative ? "cooperative-channel-split=true"
                              : "cooperative-channel-split=false"),
              std::string::npos);
  }
}

} // namespace
} // namespace mlir::iree_compiler
