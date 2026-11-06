// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Bindings/Native/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::iree_compiler::IREE::ABI {
namespace {

class ResultDimsHelpersTest : public ::testing::Test {
protected:
  ResultDimsHelpersTest() {
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        tensor::TensorDialect, IREE::Util::UtilDialect,
                        IREE::Flow::FlowDialect>();
  }

  bool run(ModuleOp module) {
    PassManager manager(&context);
    manager.addPass(createConvertStreamableOpsPass());
    return succeeded(manager.run(module));
  }

  static std::string print(ModuleOp module) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    module.print(stream);
    return text;
  }

  void expectRejectedWithoutMutation(StringRef source, StringRef diagnostic,
                                     bool verifySource = true) {
    ParserConfig config(&context, verifySource);
    auto module = parseSourceString<ModuleOp>(source, config);
    ASSERT_TRUE(module);
    std::string before = print(*module);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic &error) {
      llvm::raw_string_ostream stream(diagnostics);
      error.print(stream);
      return success();
    });
    EXPECT_FALSE(run(*module));
    EXPECT_NE(diagnostics.find(diagnostic.str()), std::string::npos);
    EXPECT_EQ(print(*module), before);
  }

  MLIRContext context;
};

TEST_F(ResultDimsHelpersTest, DeepPrivateChainUsesIterativeDiscovery) {
  constexpr int depth = 8192;
  std::string source;
  llvm::raw_string_ostream stream(source);
  stream << R"mlir(module {
    util.func private @native(%x: tensor<?xf32>) -> tensor<?xf32>
        attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@root}
    module @scope {
      func.func nested @root(%x: tensor<?xf32>) -> index {
        %d = func.call @h0(%x) : (tensor<?xf32>) -> index
        return %d : index
      }
  )mlir";
  for (int i = 0; i < depth; ++i) {
    stream << "func.func private @h" << i << "(%x: tensor<?xf32>) -> index {\n";
    if (i + 1 == depth) {
      stream << "%c0 = arith.constant 0 : index\n"
                "%d = tensor.dim %x, %c0 : tensor<?xf32>\n";
    } else {
      stream << "%d = func.call @h" << i + 1
             << "(%x) : (tensor<?xf32>) -> index\n";
    }
    stream << "return %d : index\n}\n";
  }
  stream << "}}";
  auto module = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(run(*module));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(module->lookupSymbol<IREE::Flow::FuncOp>("native"));
  EXPECT_EQ(std::distance(module->getOps<IREE::Util::FuncOp>().begin(),
                          module->getOps<IREE::Util::FuncOp>().end()),
            depth + 1);
  auto scope = module->lookupSymbol<ModuleOp>("scope");
  EXPECT_EQ(std::distance(scope.getOps<func::FuncOp>().begin(),
                          scope.getOps<func::FuncOp>().end()),
            depth + 1);
}

TEST_F(ResultDimsHelpersTest, PreorderDiamondAndRecursiveEdges) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      util.func private @native(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@root}
      module @scope {
        util.func nested @root(%n: index) -> index {
          %a = util.call @left(%n) : (index) -> index
          %b = util.call @right(%a) : (index) -> index
          util.return %b : index
        }
        util.func private @left(%n: index) -> index {
          %d = util.call @shared(%n) : (index) -> index
          util.return %d : index
        }
        util.func private @right(%n: index) -> index {
          %d = util.call @shared(%n) : (index) -> index
          util.return %d : index
        }
        util.func private @shared(%n: index) -> index {
          %d = util.call @root(%n) : (index) -> index
          util.return %d : index
        }
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(run(*module));
  ASSERT_TRUE(succeeded(verify(*module)));
  SmallVector<StringRef> names;
  for (auto func : module->getOps<IREE::Util::FuncOp>()) {
    names.push_back(func.getName());
  }
  EXPECT_EQ(names, (SmallVector<StringRef>{"__iree_result_dims_root_0",
                                           "__iree_result_dims_left_0",
                                           "__iree_result_dims_shared_0",
                                           "__iree_result_dims_right_0"}));
  auto shared =
      module->lookupSymbol<IREE::Util::FuncOp>("__iree_result_dims_shared_0");
  shared.walk([&](IREE::Util::CallOp call) {
    EXPECT_EQ(call.getCallee(), "__iree_result_dims_root_0");
  });
}

TEST_F(ResultDimsHelpersTest, SharedRootsAndSameNamedScopedDependencies) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      util.func private @first(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @one::@root}
      util.func private @shared(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @one::@root}
      util.func private @second(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @two::@root}
      module @one {
        util.func nested @root(%n: index) -> index {
          %d = util.call @leaf(%n) : (index) -> index
          util.return %d : index
        }
        util.func private @leaf(%n: index) -> index { util.return %n : index }
      }
      module @two {
        func.func nested @root(%n: index) -> index {
          %d = func.call @leaf(%n) : (index) -> index
          return %d : index
        }
        func.func private @leaf(%n: index) -> index { return %n : index }
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(run(*module));
  ASSERT_TRUE(succeeded(verify(*module)));
  SmallVector<StringRef> names;
  for (auto func : module->getOps<IREE::Util::FuncOp>()) {
    names.push_back(func.getName());
  }
  EXPECT_EQ(names, (SmallVector<StringRef>{"__iree_result_dims_root_0",
                                           "__iree_result_dims_leaf_0",
                                           "__iree_result_dims_root_1",
                                           "__iree_result_dims_leaf_1"}));
  for (unsigned i : {0u, 1u}) {
    auto root = module->lookupSymbol<IREE::Util::FuncOp>(
        "__iree_result_dims_root_" + std::to_string(i));
    root.walk([&](IREE::Util::CallOp call) {
      EXPECT_EQ(call.getCallee(),
                "__iree_result_dims_leaf_" + std::to_string(i));
    });
  }
}

TEST_F(ResultDimsHelpersTest, PriorRootMustStillBePrivateAsDependency) {
  expectRejectedWithoutMutation(
      R"mlir(
    module {
      util.func private @first(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@one}
      util.func private @second(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@two}
      module @scope {
        util.func nested @one(%n: index) -> index { util.return %n : index }
        util.func nested @two(%n: index) -> index {
          %d = util.call @one(%n) : (index) -> index
          util.return %d : index
        }
      }
    }
  )mlir",
      "result-dimension helper closure requires private defined functions");
}

TEST_F(ResultDimsHelpersTest, RejectsExternalDependencyWithoutMutation) {
  expectRejectedWithoutMutation(
      R"mlir(
    module {
      util.func private @native(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@root}
      module @scope {
        util.func nested @root(%n: index) -> index {
          %d = util.call @external(%n) : (index) -> index
          util.return %d : index
        }
        util.func private @external(%n: index) -> index
      }
    }
  )mlir",
      "result-dimension helper closure requires private defined functions");
}

TEST_F(ResultDimsHelpersTest, RejectsNonCallSymbolUseWithoutMutation) {
  expectRejectedWithoutMutation(
      R"mlir(
    module {
      util.func private @native(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@root}
      module @scope {
        util.func nested @root(%n: index) -> index {
          %d = arith.constant {test.symbol = @private} 0 : index
          util.return %d : index
        }
        util.func private @private(%n: index) -> index { util.return %n : index }
      }
    }
  )mlir",
      "result-dimension helper closure contains a non-call symbol use");
}

TEST_F(ResultDimsHelpersTest, RejectsUnresolvedDependencyWithoutMutation) {
  // Suppress initial symbol verification to exercise the collector's own error.
  expectRejectedWithoutMutation(
      R"mlir(
    module {
      util.func private @native(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@root}
      module @scope {
        util.func nested @root(%n: index) -> index {
          %d = util.call @missing(%n) : (index) -> index
          util.return %d : index
        }
      }
    }
  )mlir",
      "cannot resolve a result-dimension helper dependency", false);
}

TEST_F(ResultDimsHelpersTest, RejectsOpaqueSymbolUseBoundaryWithoutMutation) {
  context.allowUnregisteredDialects();
  expectRejectedWithoutMutation(
      R"mlir(
    module {
      util.func private @native(%n: index) -> tensor<?xf32>
          attributes {iree.abi.streamable, iree.abi.result_dims = @scope::@root}
      module @scope {
        util.func nested @root(%n: index) -> index {
          "unknown.scope"() ({}) : () -> ()
          util.return %n : index
        }
      }
    }
  )mlir",
      "cannot safely inspect result-dimension helper symbol uses");
}

} // namespace
} // namespace mlir::iree_compiler::IREE::ABI
