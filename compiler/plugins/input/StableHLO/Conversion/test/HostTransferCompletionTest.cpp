// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class HostTransferCompletionTest : public ::testing::Test {
protected:
  HostTransferCompletionTest() {
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  }
  MLIRContext context;
};

TEST_F(HostTransferCompletionTest, BothFunctionOrdersHaveLinearDiscovery) {
  constexpr unsigned depth = 1024;
  for (bool callerFirst : {true, false}) {
    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << "module {\n";
    for (unsigned ordinal = 0; ordinal < depth; ++ordinal) {
      unsigned i = callerFirst ? ordinal : depth - 1 - ordinal;
      stream << "func.func " << (i ? "private " : "") << "@h" << i << "() {\n";
      if (i + 1 < depth) {
        stream << "func.call @h" << i + 1 << "() : () -> ()\n";
      } else {
        stream << R"mlir(
          %t = stablehlo.create_token : !stablehlo.token
          %done = "stablehlo.outfeed"(%t) {outfeed_config = "last"}
              : (!stablehlo.token) -> !stablehlo.token
        )mlir";
      }
      stream << "return\n}\n";
    }
    stream << "func.func @unaffected() { return }\n}";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    HostTransferCompletionStats stats;
    ASSERT_TRUE(succeeded(threadHostTransferCompletion(*module, &stats)));
    ASSERT_TRUE(succeeded(verify(*module)));
    EXPECT_EQ(stats.functionBodies, depth + 1);
    EXPECT_EQ(stats.callEdges, depth - 1);
    EXPECT_EQ(stats.propagatedEdges, depth - 1);
    for (auto func : module->getOps<func::FuncOp>()) {
      bool effectful = func.getName() != "unaffected";
      EXPECT_EQ(func.getNumArguments(), effectful ? 1u : 0u);
      EXPECT_EQ(func.getNumResults(), effectful ? 1u : 0u);
      if (func.getName() == "h0") {
        EXPECT_TRUE(func.getArgAttr(0, "iree.abi.invocation_wait"));
        EXPECT_TRUE(func.getResultAttr(0, "iree.abi.completion"));
      }
    }
  }
}

TEST_F(HostTransferCompletionTest, SeededAndUnseededRecursiveComponents) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @a() {
        func.call @b() : () -> ()
        return
      }
      func.func private @b() {
        func.call @a() : () -> ()
        %t = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%t) {outfeed_config = "recursive"}
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
      func.func private @c() { func.call @d() : () -> () return }
      func.func private @d() { func.call @c() : () -> () return }
      func.func private @external()
      func.func @calls_external() { func.call @external() : () -> () return }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  HostTransferCompletionStats stats;
  ASSERT_TRUE(succeeded(threadHostTransferCompletion(*module, &stats)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(stats.functionBodies, 5u);
  EXPECT_EQ(stats.propagatedEdges, 2u);
  for (auto func : module->getOps<func::FuncOp>()) {
    EXPECT_EQ(func.getNumResults(),
              func.getName() == "a" || func.getName() == "b" ? 1u : 0u);
  }
}

TEST_F(HostTransferCompletionTest,
       NearestNestedSymbolDoesNotSelectOuterCallee) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @target() {
        %t = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%t) {outfeed_config = "outer"}
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
      module @nested {
        func.func private @target() { return }
        func.func @caller() { func.call @target() : () -> () return }
      }
      func.func @top() { return }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(threadHostTransferCompletion(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto nested = module->lookupSymbol<ModuleOp>("nested");
  EXPECT_EQ(nested.lookupSymbol<func::FuncOp>("caller").getNumResults(), 0u);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("target").getNumResults(), 1u);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("top").getNumResults(), 0u);
}

TEST_F(HostTransferCompletionTest, NestedEffectsKeepTheirOwnSymbolScope) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @target() { return }
      func.func @caller() { func.call @target() : () -> () return }
      module @nested {
        func.func private @target() {
          %token = stablehlo.create_token : !stablehlo.token
          %done = "stablehlo.outfeed"(%token) {outfeed_config = "nested"}
              : (!stablehlo.token) -> !stablehlo.token
          return
        }
        func.func @caller() { func.call @target() : () -> () return }
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(threadHostTransferCompletion(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("caller").getNumResults(), 0u);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("target").getNumResults(), 0u);
  auto nested = module->lookupSymbol<ModuleOp>("nested");
  auto caller = nested.lookupSymbol<func::FuncOp>("caller");
  EXPECT_EQ(caller.getNumArguments(), 1u);
  EXPECT_EQ(caller.getNumResults(), 1u);
  EXPECT_EQ(nested.lookupSymbol<func::FuncOp>("target").getNumResults(), 1u);
  func::CallOp call;
  caller.walk([&call](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  EXPECT_EQ(call.getOperand(0), caller.getArgument(0));
  auto returned = cast<func::ReturnOp>(caller.front().getTerminator());
  EXPECT_EQ(returned.getOperand(0), call.getResult(0));
}

TEST_F(HostTransferCompletionTest, UnresolvedCallIsNotAnEffectSeed) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module { func.func @main() { func.call @missing() : () -> () return } }
  )mlir",
                                            ParserConfig(&context, false));
  ASSERT_TRUE(module);
  HostTransferCompletionStats stats;
  ASSERT_TRUE(succeeded(threadHostTransferCompletion(*module, &stats)));
  EXPECT_EQ(stats.callEdges, 1u);
  EXPECT_EQ(stats.propagatedEdges, 0u);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("main").getNumResults(), 0u);
}

TEST_F(HostTransferCompletionTest, EffectfulMultiBlockDiagnosticIsRetained) {
  context.loadDialect<cf::ControlFlowDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        cf.br ^next
      ^next:
        %t = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%t) {outfeed_config = "bad"}
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &error) {
    llvm::raw_string_ostream stream(diagnostic);
    error.print(stream);
    return success();
  });
  EXPECT_TRUE(failed(threadHostTransferCompletion(*module)));
  EXPECT_NE(diagnostic.find("host transfers need a function with one block"),
            std::string::npos);
}

TEST_F(HostTransferCompletionTest, SymbolicFunctionUsersAreDiagnosed) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @effect() {
        %token = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%token) {outfeed_config = "effect"}
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
      func.func @address() -> (() -> ()) {
        %address = func.constant @effect : () -> ()
        return %address : () -> ()
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &error) {
    diagnostic = error.str();
    return success();
  });
  EXPECT_TRUE(failed(threadHostTransferCompletion(*module)));
  EXPECT_NE(diagnostic.find("require only direct call users"),
            std::string::npos);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("effect").getNumArguments(), 0u);
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(HostTransferCompletionTest, NonTokenWaitArgumentIsDiagnosed) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @effect(i32 {iree.abi.wait})
      func.func @run(%value: i32) {
        %token = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%token) {outfeed_config = "before"}
            : (!stablehlo.token) -> !stablehlo.token
        func.call @effect(%value) : (i32) -> ()
        return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &error) {
    diagnostic = error.str();
    return success();
  });
  EXPECT_TRUE(failed(threadHostTransferCompletion(*module)));
  EXPECT_NE(diagnostic.find("on direct token arguments"), std::string::npos);
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("run").getNumArguments(), 1u);
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(HostTransferCompletionTest,
       ReservedImportsRequireTheNativeStubContract) {
  context.loadDialect<IREE::HAL::HALDialect, IREE::Util::UtilDialect>();
  struct ImportCase {
    const char *attributes;
    const char *slotAttributes;
    bool accepted;
  };
  const ImportCase cases[] = {
      {"iree.abi.stub", "", true},
      {"", "", false},
      {"iree.abi.stub = \"invalid\"", "", false},
      {"iree.abi.stub, test.metadata", "", false},
      {"iree.abi.stub", "{test.metadata}", false},
  };
  for (const ImportCase &test : cases) {
    SCOPED_TRACE(test.attributes);
    SCOPED_TRACE(test.slotAttributes);
    std::string source =
        "module { func.func private @stablehlo_io.outfeed_async("
        "!util.buffer, !util.list<?>, !hal.fence ";
    source += test.slotAttributes;
    source += ", !hal.fence) attributes {";
    source += test.attributes;
    source += R"mlir(}
      func.func @run() {
        %token = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%token) {outfeed_config = "out"}
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
    })mlir";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    std::string diagnostic;
    ScopedDiagnosticHandler handler(&context, [&diagnostic](Diagnostic &error) {
      diagnostic += error.str();
      return success();
    });
    PassManager manager(&context);
    manager.addPass(createConvertStableHloToIreeInputDialects());
    EXPECT_EQ(succeeded(manager.run(*module)), test.accepted) << diagnostic;
    auto import =
        module->lookupSymbol<func::FuncOp>("stablehlo_io.outfeed_async");
    ASSERT_TRUE(import);
    EXPECT_EQ(import.getArgAttr(2, "test.metadata") != nullptr,
              StringRef(test.slotAttributes) != "");
    unsigned calls = 0;
    module->walk([&calls](func::CallOp call) {
      calls += call.getCallee() == "stablehlo_io.outfeed_async";
    });
    EXPECT_EQ(calls, test.accepted ? 1u : 0u);
    if (test.accepted) {
      EXPECT_TRUE(succeeded(verify(*module)));
    }
  }
}

TEST_F(HostTransferCompletionTest, ReservedImportRejectsNonFunctionSymbol) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      module @stablehlo_io.outfeed_async {}
      func.func @run() {
        %token = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.outfeed"(%token) {outfeed_config = "out"}
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ScopedDiagnosticHandler handler(&context,
                                  [](Diagnostic &) { return success(); });
  PassManager manager(&context);
  manager.addPass(createConvertStableHloToIreeInputDialects());
  EXPECT_TRUE(failed(manager.run(*module)));
  EXPECT_TRUE(module->lookupSymbol<ModuleOp>("stablehlo_io.outfeed_async"));
  unsigned calls = 0;
  module->walk([&calls](func::CallOp) { ++calls; });
  EXPECT_EQ(calls, 0u);
}

TEST_F(HostTransferCompletionTest, DroppedPeerFenceJoinsHaveBoundedTraversal) {
  // Forty-eight reconverging diamonds defeat path-by-path recursion, while a
  // long two-input tail also checks that native stack depth is independent.
  for (bool ordered : {false, true}) {
    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << R"mlir(
      module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
        func.func @main(%data: tensor<2x3xf32>, %a: !stablehlo.token,
                        %b: !stablehlo.token, %c: !stablehlo.token)
    )mlir" << (ordered ? "-> !stablehlo.token" : "")
           << R"mlir( {
          %sent = "stablehlo.send"(%data, %a) {
            channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
            is_host_transfer = false,
            source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
          } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    )mlir";
    std::string previous = "%sent";
    for (unsigned i = 0; i < 48; ++i) {
      stream << "%l" << i << " = stablehlo.after_all " << previous
             << ", %b : !stablehlo.token\n"
             << "%r" << i << " = stablehlo.after_all " << previous
             << ", %c : !stablehlo.token\n"
             << "%j" << i << " = stablehlo.after_all %l" << i << ", %r" << i
             << " : !stablehlo.token\n";
      previous = "%j" + std::to_string(i);
    }
    for (unsigned i = 0; i < 4096; ++i) {
      stream << "%t" << i << " = stablehlo.after_all " << previous
             << ", %b : !stablehlo.token\n";
      previous = "%t" + std::to_string(i);
    }
    stream << (ordered ? "return " + previous + " : !stablehlo.token"
                       : "return")
           << "\n}}";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    PassManager manager(&context);
    manager.addPass(createConvertStableHloToIreeInputDialects());
    ASSERT_TRUE(succeeded(manager.run(*module)));
    ASSERT_TRUE(succeeded(verify(*module)));
    unsigned awaits = 0;
    module->walk([&](IREE::HAL::FenceAwaitOp) { ++awaits; });
    EXPECT_EQ(awaits, ordered ? 0u : 1u);
  }
}

TEST_F(HostTransferCompletionTest, NestedImportsKeepTheirOwnWaitArguments) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @effect()
      module @nested {
        func.func private @effect()
        func.func @waiting(%token: !stablehlo.token) {
          func.call @effect() : () -> ()
          return
        }
        func.func @plain() {
          func.call @effect() : () -> ()
          return
        }
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto nested = module->lookupSymbol<ModuleOp>("nested");
  auto waiting = nested.lookupSymbol<func::FuncOp>("waiting");
  auto waitingCall = *waiting.front().getOps<func::CallOp>().begin();
  // The registry rewrite has already appended the wait to this call. The
  // signature update must find that call's import and its other consumers.
  waitingCall->insertOperands(0, waiting.getArgument(0));
  ASSERT_TRUE(succeeded(carrySynchronousCallWaits(*module, {waitingCall})));
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("effect").getNumArguments(), 0u);
  auto import = nested.lookupSymbol<func::FuncOp>("effect");
  ASSERT_EQ(import.getNumArguments(), 1u);
  EXPECT_TRUE(import.getArgAttrOfType<UnitAttr>(0, kWaitArgumentAttr));
  auto plain = nested.lookupSymbol<func::FuncOp>("plain");
  auto plainCall = *plain.front().getOps<func::CallOp>().begin();
  ASSERT_EQ(plainCall.getNumOperands(), 1u);
  EXPECT_TRUE(
      plainCall.getOperand(0).getDefiningOp<mlir::stablehlo::CreateTokenOp>());
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(HostTransferCompletionTest, FenceLoopsWithoutTransfersNeedNoIOModule) {
  context.loadDialect<arith::ArithDialect, scf::SCFDialect,
                      IREE::HAL::HALDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%seed: !hal.fence, %device: !hal.device,
                      %n: index) -> !hal.fence {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %out = scf.for %i = %c0 to %n step %c1
            iter_args(%state = %seed) -> (!hal.fence) {
          %fresh = hal.fence.create device(%device : !hal.device)
              flags("None") : !hal.fence
          %joined = hal.fence.join at([%state, %fresh]) flags("None") -> !hal.fence
          scf.yield %joined : !hal.fence
        }
        return %out : !hal.fence
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  PassManager manager(&context);
  manager.addPass(createConvertStableHloToIreeInputDialects());
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_FALSE(module->lookupSymbol("stablehlo_io.consolidate_async"));
  EXPECT_TRUE(succeeded(verify(*module)));
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
