// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"

#include <gtest/gtest.h>

#include "compiler/plugins/input/StableHLO/Conversion/CompositePlacement.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

TargetRegistry::CustomCallHandler replaceWithI32(int32_t value) {
  return [value](mlir::stablehlo::CustomCallOp op,
                 PatternRewriter &rewriter) -> LogicalResult {
    auto type = cast<RankedTensorType>(op.getResult(0).getType());
    auto attr = DenseIntElementsAttr::get(type, APInt(32, value));
    auto constant =
        arith::ConstantOp::create(rewriter, op.getLoc(), type, attr);
    rewriter.replaceOp(op, constant.getResult());
    return success();
  };
}

class TargetRegistryTest : public ::testing::Test {
protected:
  TargetRegistryTest() {
    context.loadDialect<func::FuncDialect, arith::ArithDialect,
                        mlir::stablehlo::StablehloDialect>();
  }

  OwningOpRef<ModuleOp> parseModule(StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    if (module) {
      EXPECT_TRUE(succeeded(verify(*module)));
    }
    return module;
  }

  bool runRewritePass(ModuleOp module, const TargetRegistry &registry) {
    PassManager manager(&context);
    manager.addPass(
        createRewriteRegisteredCustomCallsAndCompositesPass(registry));
    return succeeded(manager.run(module));
  }

  std::string print(ModuleOp module) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    module.print(stream);
    return result;
  }

  std::optional<std::string> tensorAliasReason(StringRef source) {
    auto module = parseModule(source);
    if (!module) {
      return "parse failure";
    }
    mlir::stablehlo::CustomCallOp call;
    module->walk([&](mlir::stablehlo::CustomCallOp op) { call = op; });
    return getUnsupportedAliasReason(call, /*allowTensorAliases=*/true,
                                     /*allowBufferAliases=*/false);
  }

  MLIRContext context;
};

TEST_F(TargetRegistryTest, RejectsEmptyNamesAndNullHandlers) {
  TargetRegistry registry;
  auto compositeHandler = [](mlir::stablehlo::CompositeOp, PatternRewriter &) {
    return failure();
  };
  EXPECT_FALSE(succeeded(registry.addCustomCall("", replaceWithI32(1))));
  EXPECT_FALSE(succeeded(registry.addCustomCall("empty_handler", {})));
  EXPECT_FALSE(succeeded(registry.addComposite("", 0, compositeHandler)));
  EXPECT_FALSE(succeeded(registry.addComposite("empty_handler", 0, {})));
}

TEST_F(TargetRegistryTest, ExternalPatternsDeclineAliasesByDefault) {
  TargetRegistry registry;
  int calls = 0;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.alias",
      [&calls](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
        ++calls;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      })));
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%buffer: memref<4xi32>) -> memref<4xi32> {
        %r = stablehlo.custom_call @test.alias(%buffer) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (memref<4xi32>) -> memref<4xi32>
        return %r : memref<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  RewritePatternSet patterns(&context);
  populateTargetRewritePatterns(patterns, registry);
  ASSERT_TRUE(succeeded(applyPatternsGreedily(*module, std::move(patterns))));
  EXPECT_EQ(calls, 0);
  EXPECT_NE(print(*module).find("test.alias"), std::string::npos);
}

TEST_F(TargetRegistryTest, BufferAliasesRequireExplicitOptIn) {
  TargetRegistry registry;
  int calls = 0;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.alias",
      [&calls](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
        ++calls;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Buffer)));
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%buffer: memref<4xi32>) -> memref<4xi32> {
        %r = stablehlo.custom_call @test.alias(%buffer) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (memref<4xi32>) -> memref<4xi32>
        return %r : memref<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(print(*module).find("test.alias"), std::string::npos);
  auto function = module->lookupSymbol<func::FuncOp>("run");
  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  EXPECT_EQ(returnOp.getOperand(0), function.getArgument(0));
}

TEST_F(TargetRegistryTest, TensorAliasesRequireTensorOptIn) {
  TargetRegistry registry;
  int calls = 0;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.tensor_alias",
      [&calls](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
        ++calls;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Tensor)));
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.tensor_alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(print(*module).find("test.tensor_alias"), std::string::npos);
  auto function = module->lookupSymbol<func::FuncOp>("run");
  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  EXPECT_EQ(returnOp.getOperand(0), function.getArgument(0));
}

TEST_F(TargetRegistryTest, TensorAliasTypeMismatchDeclinesWithoutMutation) {
  TargetRegistry registry;
  int calls = 0;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.tensor_alias",
      [&calls](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
        ++calls;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Tensor)));
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.tensor_alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto function = module->lookupSymbol<func::FuncOp>("run");
  ASSERT_TRUE(function);
  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  auto customCall =
      returnOp.getOperand(0).getDefiningOp<mlir::stablehlo::CustomCallOp>();
  ASSERT_TRUE(customCall);
  // The StableHLO verifier rejects mismatched alias types. Mutate the result
  // after parsing so this directly exercises the registry's defensive guard.
  customCall.getResult(0).setType(
      RankedTensorType::get({2}, IntegerType::get(&context, 32)));
  auto before = print(*module);
  const auto *handler = registry.lookupCustomCall("test.tensor_alias");
  ASSERT_NE(handler, nullptr);
  PatternRewriter rewriter(&context);
  rewriter.setInsertionPoint(customCall);
  EXPECT_FALSE(succeeded((*handler)(customCall, rewriter)));
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(print(*module), before);
}

TEST_F(TargetRegistryTest, TensorAliasEncodedLeafDeclines) {
  EXPECT_EQ(tensorAliasReason(R"mlir(
    func.func @run(%input: tensor<4x3xi32, "enc">) -> tensor<4x3xi32, "enc"> {
      %result = stablehlo.custom_call @test.tensor_alias(%input) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [#stablehlo.output_operand_alias<
          output_tuple_indices = [], operand_index = 0,
          operand_tuple_indices = []>]
      } : (tensor<4x3xi32, "enc">) -> tensor<4x3xi32, "enc">
      return %result : tensor<4x3xi32, "enc">
    }
  )mlir"),
            "tensor leaf has an encoding");
}

TEST_F(TargetRegistryTest, TensorAliasWholeTupleDeclines) {
  EXPECT_EQ(tensorAliasReason(R"mlir(
    func.func @run(%input: tuple<tensor<4x3xi32>, tensor<2x5xf32>>)
        -> tuple<tensor<4x3xi32>, tensor<2x5xf32>> {
      %result = stablehlo.custom_call @test.tensor_alias(%input) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [#stablehlo.output_operand_alias<
          output_tuple_indices = [], operand_index = 0,
          operand_tuple_indices = []>]
      } : (tuple<tensor<4x3xi32>, tensor<2x5xf32>>)
          -> tuple<tensor<4x3xi32>, tensor<2x5xf32>>
      return %result : tuple<tensor<4x3xi32>, tensor<2x5xf32>>
    }
  )mlir"),
            "alias names a whole tuple");
}

TEST_F(TargetRegistryTest, TensorAliasTokenLeafDeclines) {
  EXPECT_EQ(tensorAliasReason(R"mlir(
    func.func @run(%token: !stablehlo.token) -> !stablehlo.token {
      %result = stablehlo.custom_call @test.tensor_alias(%token) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [#stablehlo.output_operand_alias<
          output_tuple_indices = [], operand_index = 0,
          operand_tuple_indices = []>]
      } : (!stablehlo.token) -> !stablehlo.token
      return %result : !stablehlo.token
    }
  )mlir"),
            "alias leaf is a token");
}

TEST_F(TargetRegistryTest, TensorAliasConflictingOutputDeclines) {
  EXPECT_EQ(tensorAliasReason(R"mlir(
    func.func @run(%lhs: tensor<4x3xi32>, %rhs: tensor<4x3xi32>)
        -> tensor<4x3xi32> {
      %result = stablehlo.custom_call @test.tensor_alias(%lhs, %rhs) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [
          #stablehlo.output_operand_alias<output_tuple_indices = [],
            operand_index = 0, operand_tuple_indices = []>,
          #stablehlo.output_operand_alias<output_tuple_indices = [],
            operand_index = 1, operand_tuple_indices = []>]
      } : (tensor<4x3xi32>, tensor<4x3xi32>) -> tensor<4x3xi32>
      return %result : tensor<4x3xi32>
    }
  )mlir"),
            "output leaf is aliased to different operands");
}

TEST_F(TargetRegistryTest, TensorAliasRepeatedOperandAndDuplicatePairAccepted) {
  EXPECT_EQ(tensorAliasReason(R"mlir(
    func.func @run(%input: tensor<4x3xi32>)
        -> (tensor<4x3xi32>, tensor<4x3xi32>) {
      %result:2 = stablehlo.custom_call @test.tensor_alias(%input, %input) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [
          #stablehlo.output_operand_alias<output_tuple_indices = [0],
            operand_index = 0, operand_tuple_indices = []>,
          #stablehlo.output_operand_alias<output_tuple_indices = [1],
            operand_index = 0, operand_tuple_indices = []>,
          #stablehlo.output_operand_alias<output_tuple_indices = [0],
            operand_index = 0, operand_tuple_indices = []>]
      } : (tensor<4x3xi32>, tensor<4x3xi32>)
          -> (tensor<4x3xi32>, tensor<4x3xi32>)
      return %result#0, %result#1 : tensor<4x3xi32>, tensor<4x3xi32>
    }
  )mlir"),
            std::nullopt);
}

TEST_F(TargetRegistryTest, TensorAliasDynamicShapeAccepted) {
  EXPECT_EQ(tensorAliasReason(R"mlir(
    func.func @run(%input: tensor<?x3xi32>) -> tensor<?x3xi32> {
      %result = stablehlo.custom_call @test.tensor_alias(%input) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [#stablehlo.output_operand_alias<
          output_tuple_indices = [], operand_index = 0,
          operand_tuple_indices = []>]
      } : (tensor<?x3xi32>) -> tensor<?x3xi32>
      return %result : tensor<?x3xi32>
    }
  )mlir"),
            std::nullopt);
}

TEST_F(TargetRegistryTest, TensorAliasEncodedLeafDeclinesWithoutMutation) {
  TargetRegistry registry;
  int calls = 0;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.tensor_alias",
      [&calls](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
        ++calls;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Tensor)));
  auto module = parseModule(R"mlir(
    func.func @run(%input: tensor<4x3xi32, "enc">) -> tensor<4x3xi32, "enc"> {
      %result = stablehlo.custom_call @test.tensor_alias(%input) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [#stablehlo.output_operand_alias<
          output_tuple_indices = [], operand_index = 0,
          operand_tuple_indices = []>]
      } : (tensor<4x3xi32, "enc">) -> tensor<4x3xi32, "enc">
      return %result : tensor<4x3xi32, "enc">
    }
  )mlir");
  ASSERT_TRUE(module);
  std::string before = print(*module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(print(*module), before);
}

TEST_F(TargetRegistryTest, LaterTensorAliasHookSeesOriginalAliases) {
  TargetRegistry unable;
  int unableCalls = 0;
  ASSERT_TRUE(succeeded(unable.addCustomCall(
      "test.tensor_alias", [&unableCalls](mlir::stablehlo::CustomCallOp op,
                                          PatternRewriter &rewriter) {
        ++unableCalls;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      })));
  TargetRegistry able;
  int ableCalls = 0;
  ArrayAttr seenAliases;
  ASSERT_TRUE(succeeded(able.addCustomCall(
      "test.tensor_alias",
      [&](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
        ++ableCalls;
        seenAliases = op.getOutputOperandAliases();
        rewriter.replaceOp(op, op.getOperand(1));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Tensor)));
  auto module = parseModule(R"mlir(
    func.func @run(%scale: tensor<2x5xf32>, %input: tensor<4x3xi32>)
        -> tensor<4x3xi32> {
      %result = stablehlo.custom_call @test.tensor_alias(%scale, %input) {
        api_version = 4 : i32, backend_config = {}, has_side_effect = true,
        output_operand_aliases = [#stablehlo.output_operand_alias<
          output_tuple_indices = [], operand_index = 1,
          operand_tuple_indices = []>]
      } : (tensor<2x5xf32>, tensor<4x3xi32>) -> tensor<4x3xi32>
      return %result : tensor<4x3xi32>
    }
  )mlir");
  ASSERT_TRUE(module);
  ArrayAttr original;
  module->walk([&](mlir::stablehlo::CustomCallOp op) {
    original = op.getOutputOperandAliases();
  });
  PassManager manager(&context);
  manager.addPass(createRewriteRegisteredCustomCallsAndCompositesPass(unable));
  manager.addPass(createRewriteRegisteredCustomCallsAndCompositesPass(able));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_EQ(unableCalls, 0);
  EXPECT_EQ(ableCalls, 1);
  EXPECT_EQ(seenAliases, original);
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasCreatesTiedImport) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto declaration = module->lookupSymbol<func::FuncOp>("native_alias.write");
  ASSERT_TRUE(declaration);
  EXPECT_TRUE(declaration.isExternal());
  EXPECT_TRUE(declaration.isPrivate());
  EXPECT_TRUE(declaration->hasAttr("iree.abi.streamable"));
  auto tied = declaration.getResultAttrOfType<IntegerAttr>(0, "iree.abi.tied");
  ASSERT_TRUE(tied);
  EXPECT_EQ(tied.getInt(), 0);
  func::CallOp call;
  module->walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  auto callTied = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(callTied);
  ASSERT_EQ(callTied.size(), 1);
  auto tiedOperand = cast<IntegerAttr>(callTied[0]);
  EXPECT_TRUE(tiedOperand.getType().isIndex());
  EXPECT_EQ(tiedOperand.getInt(), 0);
  unsigned customCallCount = 0;
  unsigned callCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  module->walk([&](func::CallOp) { ++callCount; });
  EXPECT_EQ(customCallCount, 0);
  EXPECT_EQ(callCount, 1);
}

TEST_F(TargetRegistryTest, PureStreamableAcceptsAbsentBackendConfig) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%input: tensor<3x5xf32>) -> tensor<3x5xf32> {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<3x5xf32>) -> tensor<3x5xf32>
        return %result : tensor<3x5xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  unsigned customCallCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  EXPECT_EQ(customCallCount, 0);
  EXPECT_TRUE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasFlattensNonzeroOperands) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%unused: tensor<1xi32>, %a: tensor<4xi32>,
                     %b: tensor<2xi32>)
          -> tuple<tensor<4xi32>, tensor<2xi32>> {
        %result = stablehlo.custom_call @test.alias(%unused, %a, %b) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [
            #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 1, operand_tuple_indices = []>,
            #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 2, operand_tuple_indices = []>]
        } : (tensor<1xi32>, tensor<4xi32>, tensor<2xi32>) ->
            tuple<tensor<4xi32>, tensor<2xi32>>
        return %result : tuple<tensor<4xi32>, tensor<2xi32>>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto declaration = module->lookupSymbol<func::FuncOp>("native_alias.write");
  ASSERT_TRUE(declaration);
  ASSERT_EQ(declaration.getNumArguments(), 3u);
  ASSERT_EQ(declaration.getNumResults(), 2u);
  EXPECT_EQ(declaration.getArgumentTypes()[0],
            RankedTensorType::get({1}, IntegerType::get(&context, 32)));
  for (unsigned i = 0; i < 2; ++i) {
    auto tied =
        declaration.getResultAttrOfType<IntegerAttr>(i, "iree.abi.tied");
    ASSERT_TRUE(tied);
    EXPECT_EQ(tied.getInt(), i + 1);
  }
  func::CallOp call;
  module->walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  ASSERT_EQ(call.getNumOperands(), 3u);
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 2u);
  EXPECT_EQ(cast<IntegerAttr>(ties[0]).getInt(), 1);
  EXPECT_EQ(cast<IntegerAttr>(ties[1]).getInt(), 2);
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasFlattensNestedTupleLeaves) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%unused: tensor<1xi32>, %sibling: tensor<3xi32>,
          %a: tensor<4xi32>, %b: tensor<2xi32>)
          -> (tensor<3xi32>, tensor<4xi32>, tensor<2xi32>) {
        %inner = stablehlo.tuple %a, %b : tuple<tensor<4xi32>, tensor<2xi32>>
        %input = stablehlo.tuple %sibling, %inner :
            tuple<tensor<3xi32>, tuple<tensor<4xi32>, tensor<2xi32>>>
        %result = stablehlo.custom_call @test.alias(%unused, %input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [
            #stablehlo.output_operand_alias<output_tuple_indices = [1, 0], operand_index = 1, operand_tuple_indices = [1, 0]>,
            #stablehlo.output_operand_alias<output_tuple_indices = [1, 1], operand_index = 1, operand_tuple_indices = [1, 1]>]
        } : (tensor<1xi32>, tuple<tensor<3xi32>, tuple<tensor<4xi32>, tensor<2xi32>>>) ->
            tuple<tensor<3xi32>, tuple<tensor<4xi32>, tensor<2xi32>>>
        %head = stablehlo.get_tuple_element %result[0] :
            (tuple<tensor<3xi32>, tuple<tensor<4xi32>, tensor<2xi32>>>) -> tensor<3xi32>
        %tail = stablehlo.get_tuple_element %result[1] :
            (tuple<tensor<3xi32>, tuple<tensor<4xi32>, tensor<2xi32>>>) -> tuple<tensor<4xi32>, tensor<2xi32>>
        %aout = stablehlo.get_tuple_element %tail[0] :
            (tuple<tensor<4xi32>, tensor<2xi32>>) -> tensor<4xi32>
        %bout = stablehlo.get_tuple_element %tail[1] :
            (tuple<tensor<4xi32>, tensor<2xi32>>) -> tensor<2xi32>
        return %head, %aout, %bout : tensor<3xi32>, tensor<4xi32>, tensor<2xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto declaration = module->lookupSymbol<func::FuncOp>("native_alias.write");
  ASSERT_TRUE(declaration);
  ASSERT_EQ(declaration.getNumArguments(), 4u);
  ASSERT_EQ(declaration.getNumResults(), 3u);
  EXPECT_EQ(declaration.getResultAttrDict(0).size(), 0u);
  for (unsigned i = 1; i < 3; ++i) {
    auto tied =
        declaration.getResultAttrOfType<IntegerAttr>(i, "iree.abi.tied");
    ASSERT_TRUE(tied);
    EXPECT_EQ(tied.getInt(), i + 1);
  }
  func::CallOp call;
  module->walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  ASSERT_EQ(call.getNumOperands(), 4u);
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 3u);
  EXPECT_EQ(cast<IntegerAttr>(ties[0]).getInt(), -1);
  EXPECT_EQ(cast<IntegerAttr>(ties[1]).getInt(), 2);
  EXPECT_EQ(cast<IntegerAttr>(ties[2]).getInt(), 3);
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasAllowsRepeatedInput) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%input: tensor<4xi32>)
          -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [
            #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>,
            #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tuple<tensor<4xi32>, tensor<4xi32>>
        %first = stablehlo.get_tuple_element %result[0] :
            (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
        %second = stablehlo.get_tuple_element %result[1] :
            (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
        return %input, %first, %second : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto declaration = module->lookupSymbol<func::FuncOp>("native_alias.write");
  ASSERT_TRUE(declaration);
  ASSERT_EQ(declaration.getNumArguments(), 1u);
  ASSERT_EQ(declaration.getNumResults(), 2u);
  for (unsigned i = 0; i < 2; ++i) {
    auto tied =
        declaration.getResultAttrOfType<IntegerAttr>(i, "iree.abi.tied");
    ASSERT_TRUE(tied);
    EXPECT_EQ(tied.getInt(), 0);
  }
  func::CallOp call;
  module->walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 2u);
  EXPECT_EQ(cast<IntegerAttr>(ties[0]).getInt(), 0);
  EXPECT_EQ(cast<IntegerAttr>(ties[1]).getInt(), 0);
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasDeduplicatesExactPair) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [
            #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>,
            #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto declaration = module->lookupSymbol<func::FuncOp>("native_alias.write");
  ASSERT_TRUE(declaration);
  ASSERT_EQ(declaration.getNumResults(), 1u);
  func::CallOp call;
  module->walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 1u);
  EXPECT_EQ(cast<IntegerAttr>(ties[0]).getInt(), 0);
}

TEST_F(TargetRegistryTest,
       PureStreamableTensorAliasDeclinesConflictingOutputs) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.alias(%a, %b) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [
            #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>,
            #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]
        } : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  mlir::stablehlo::CustomCallOp op;
  module->walk(
      [&](mlir::stablehlo::CustomCallOp candidate) { op = candidate; });
  ASSERT_TRUE(op);
  auto before = print(*module);
  const auto *handler = registry.lookupCustomCall("test.alias");
  ASSERT_NE(handler, nullptr);
  PatternRewriter rewriter(&context);
  rewriter.setInsertionPoint(op);
  EXPECT_FALSE(succeeded((*handler)(op, rewriter)));
  EXPECT_EQ(print(*module), before);
  EXPECT_FALSE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
}

TEST_F(TargetRegistryTest, PureStreamableAliasPathCannotCrossOperandRoots) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%a: tensor<4xi32>, %b: tuple<tensor<4xi32>>)
          -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.alias(%a, %b) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>, tuple<tensor<4xi32>>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  mlir::stablehlo::CustomCallOp op;
  module->walk(
      [&](mlir::stablehlo::CustomCallOp candidate) { op = candidate; });
  ASSERT_TRUE(op);

  auto malformedAlias = mlir::stablehlo::OutputOperandAliasAttr::get(
      &context, ArrayRef<int64_t>{}, 0, ArrayRef<int64_t>{0});
  op->setAttr("output_operand_aliases",
              ArrayAttr::get(&context, {malformedAlias}));
  auto before = print(*module);
  const auto *handler = registry.lookupCustomCall("test.alias");
  ASSERT_NE(handler, nullptr);
  PatternRewriter rewriter(&context);
  rewriter.setInsertionPoint(op);
  EXPECT_FALSE(succeeded((*handler)(op, rewriter)));
  EXPECT_EQ(print(*module), before);
  EXPECT_FALSE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasDeclinesUnsupportedCalls) {
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  const auto expectDeclined = [&](StringRef body) {
    std::string source = (Twine(R"mlir(
      module {
        func.func @run(%a: tensor<4xi32>, %b: tensor<4xi32>)
            -> tensor<4xi32> {
    )mlir") + body + R"mlir(
        }
      }
    )mlir")
                             .str();
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    mlir::stablehlo::CustomCallOp customCall;
    module->walk([&](mlir::stablehlo::CustomCallOp op) { customCall = op; });
    ASSERT_TRUE(customCall);
    const auto *handler = registry.lookupCustomCall("test.alias");
    ASSERT_NE(handler, nullptr);
    std::string before = print(*module);
    PatternRewriter rewriter(&context);
    rewriter.setInsertionPoint(customCall);
    EXPECT_FALSE(succeeded((*handler)(customCall, rewriter)));
    EXPECT_EQ(print(*module), before);
    EXPECT_FALSE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
  };

  expectDeclined(R"mlir(
    %r = stablehlo.custom_call @test.alias(%a) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
        output_tuple_indices = [], operand_index = 0,
        operand_tuple_indices = []>]
    } : (tensor<4xi32>) -> tensor<4xi32>
    return %r : tensor<4xi32>
  )mlir");
  expectDeclined(R"mlir(
    %r = stablehlo.custom_call @test.alias(%a) {
      api_version = 4 : i32, backend_config = {key = 1 : i32},
      has_side_effect = false,
      output_operand_aliases = [#stablehlo.output_operand_alias<
        output_tuple_indices = [], operand_index = 0,
        operand_tuple_indices = []>]
    } : (tensor<4xi32>) -> tensor<4xi32>
    return %r : tensor<4xi32>
  )mlir");
  expectDeclined(R"mlir(
    %r = stablehlo.custom_call @test.alias(%a) {
      api_version = 4 : i32, backend_config = {}, has_side_effect = false,
      is_stable = true,
      output_operand_aliases = [#stablehlo.output_operand_alias<
        output_tuple_indices = [], operand_index = 0,
        operand_tuple_indices = []>]
    } : (tensor<4xi32>) -> tensor<4xi32>
    return %r : tensor<4xi32>
  )mlir");
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasDeclinesShapeMismatch) {
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  mlir::stablehlo::CustomCallOp customCall;
  module->walk([&](mlir::stablehlo::CustomCallOp op) { customCall = op; });
  ASSERT_TRUE(customCall);
  customCall.getResult(0).setType(
      RankedTensorType::get({3}, IntegerType::get(&context, 32)));
  const auto *handler = registry.lookupCustomCall("test.alias");
  ASSERT_NE(handler, nullptr);
  std::string before = print(*module);
  PatternRewriter rewriter(&context);
  rewriter.setInsertionPoint(customCall);
  EXPECT_FALSE(succeeded((*handler)(customCall, rewriter)));
  EXPECT_EQ(print(*module), before);
  EXPECT_FALSE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
}

TEST_F(TargetRegistryTest, PureStreamableTensorAliasDeclinesConflictingSymbol) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @native_alias.write()
      func.func @run(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  mlir::stablehlo::CustomCallOp customCall;
  module->walk([&](mlir::stablehlo::CustomCallOp op) { customCall = op; });
  ASSERT_TRUE(customCall);
  const auto *handler = registry.lookupCustomCall("test.alias");
  ASSERT_NE(handler, nullptr);
  std::string before = print(*module);
  PatternRewriter rewriter(&context);
  rewriter.setInsertionPoint(customCall);
  EXPECT_FALSE(succeeded((*handler)(customCall, rewriter)));
  EXPECT_EQ(print(*module), before);
}

TEST_F(TargetRegistryTest, BufferOptInResolvesNestedMemrefLeaves) {
  TargetRegistry registry;
  int calls = 0;
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "test.alias",
      [&calls](mlir::stablehlo::CustomCallOp, PatternRewriter &) {
        ++calls;
        return failure();
      },
      {}, TargetRegistry::AliasSupport::Buffer)));
  auto module = parseModule(R"mlir(
    module {
      func.func @nested(
          %input: tuple<tensor<2xi32>, tuple<memref<4xi32>>>)
          -> tuple<tensor<2xi32>, tuple<memref<4xi32>>> {
        %r = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 0], operand_index = 0,
            operand_tuple_indices = [1, 0]>]
        } : (tuple<tensor<2xi32>, tuple<memref<4xi32>>>) ->
            tuple<tensor<2xi32>, tuple<memref<4xi32>>>
        return %r : tuple<tensor<2xi32>, tuple<memref<4xi32>>>
      }
      func.func @mixed(
          %input: tuple<tensor<2xi32>, tuple<memref<4xi32>>>)
          -> tuple<tensor<2xi32>, tuple<memref<4xi32>>> {
        %r = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [0], operand_index = 0,
            operand_tuple_indices = [0]>, #stablehlo.output_operand_alias<
            output_tuple_indices = [1, 0], operand_index = 0,
            operand_tuple_indices = [1, 0]>]
        } : (tuple<tensor<2xi32>, tuple<memref<4xi32>>>) ->
            tuple<tensor<2xi32>, tuple<memref<4xi32>>>
        return %r : tuple<tensor<2xi32>, tuple<memref<4xi32>>>
      }
      func.func @multiple(%input: memref<4xi32>)
          -> (tensor<2xi32>, memref<4xi32>) {
        %r:2 = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1], operand_index = 0,
            operand_tuple_indices = []>]
        } : (memref<4xi32>) -> (tensor<2xi32>, memref<4xi32>)
        return %r#0, %r#1 : tensor<2xi32>, memref<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_EQ(calls, 2);
  unsigned remaining = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++remaining; });
  EXPECT_EQ(remaining, 3u);
}

TEST_F(TargetRegistryTest, DuplicateCustomCallDoesNotReplaceHandler) {
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addCustomCall("target", replaceWithI32(1))));
  const auto *first = registry.lookupCustomCall("target");
  ASSERT_NE(first, nullptr);
  EXPECT_FALSE(succeeded(registry.addCustomCall("target", replaceWithI32(2))));
  EXPECT_EQ(registry.lookupCustomCall("target"), first);

  auto module = parseModule(R"mlir(
    module {
      func.func @run() -> tensor<i32> {
        %0 = stablehlo.custom_call @target() {has_side_effect = true}
            : () -> tensor<i32>
        return %0 : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_NE(print(*module).find("dense<1>"), std::string::npos);
}

TEST_F(TargetRegistryTest, CompositeVersionsAndCustomCallNamesAreIndependent) {
  TargetRegistry registry;
  auto compositeHandler = [](mlir::stablehlo::CompositeOp, PatternRewriter &) {
    return failure();
  };
  ASSERT_TRUE(succeeded(registry.addComposite("shared", 0, compositeHandler)));
  EXPECT_FALSE(succeeded(registry.addComposite("shared", 0, compositeHandler)));
  EXPECT_TRUE(succeeded(registry.addComposite("shared", 1, compositeHandler)));
  ASSERT_TRUE(succeeded(registry.addCustomCall("shared", replaceWithI32(3))));
  EXPECT_NE(registry.lookupComposite("shared", 0), nullptr);
  EXPECT_NE(registry.lookupComposite("shared", 1), nullptr);
  EXPECT_NE(registry.lookupCustomCall("shared"), nullptr);
}

TEST_F(TargetRegistryTest, OwnsTemporaryStringKeys) {
  TargetRegistry registry;
  {
    std::string key = "temporary_target";
    ASSERT_TRUE(succeeded(registry.addCustomCall(key, replaceWithI32(4))));
  }
  EXPECT_NE(registry.lookupCustomCall("temporary_target"), nullptr);
}

TEST_F(TargetRegistryTest, PassSnapshotsRegistryBeforeLaterRegistration) {
  TargetRegistry registry;
  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(registry));
  ASSERT_TRUE(
      succeeded(registry.addCustomCall("late_target", replaceWithI32(5))));

  auto module = parseModule(R"mlir(
    module {
      func.func @run() -> tensor<i32> {
        %0 = stablehlo.custom_call @late_target() {has_side_effect = true}
            : () -> tensor<i32>
        return %0 : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_NE(print(*module).find("stablehlo.custom_call @late_target"),
            std::string::npos);
}

TEST_F(TargetRegistryTest, ClonedPassOutlivesRegistry) {
  auto clonedPipeline = [&]() -> std::unique_ptr<OpPassManager> {
    TargetRegistry registry;
    if (failed(registry.addCustomCall("owned_target", replaceWithI32(7)))) {
      return nullptr;
    }
    OpPassManager original(ModuleOp::getOperationName());
    original.addPass(
        createRewriteRegisteredCustomCallsAndCompositesPass(registry));
    return std::make_unique<OpPassManager>(original);
  }();
  ASSERT_NE(clonedPipeline, nullptr);
  auto module = parseModule(R"mlir(
    module {
      func.func @run() -> tensor<i32> {
        %0 = stablehlo.custom_call @owned_target() {has_side_effect = true}
            : () -> tensor<i32>
        return %0 : tensor<i32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  PassManager manager(&context);
  static_cast<OpPassManager &>(manager) = *clonedPipeline;
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_NE(print(*module).find("dense<7>"), std::string::npos);
}

TEST_F(TargetRegistryTest, HandlerCanUseDependentDialect) {
  DialectRegistry dialectRegistry;
  dialectRegistry
      .insert<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  MLIRContext context(dialectRegistry);
  TargetRegistry registry;
  auto handler = [](mlir::stablehlo::CustomCallOp op,
                    PatternRewriter &rewriter) -> LogicalResult {
    auto type = cast<RankedTensorType>(op.getResult(0).getType());
    auto attr = DenseIntElementsAttr::get(type, APInt(32, 9));
    auto constant =
        arith::ConstantOp::create(rewriter, op.getLoc(), type, attr);
    rewriter.replaceOp(op, constant.getResult());
    return success();
  };
  ASSERT_TRUE(succeeded(registry.addCustomCall(
      "arith_target", handler, [](DialectRegistry &dialects) {
        dialects.insert<arith::ArithDialect>();
      })));
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run() -> tensor<i32> {
        %0 = stablehlo.custom_call @arith_target() {has_side_effect = true}
            : () -> tensor<i32>
        return %0 : tensor<i32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(registry));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_NE(context.getLoadedDialect<arith::ArithDialect>(), nullptr);
  std::string printed;
  llvm::raw_string_ostream stream(printed);
  module->print(stream);
  EXPECT_NE(printed.find("arith.constant dense<9>"), std::string::npos);
}

// The handler rewrites only the supported version with mode "identity".
// An unknown version skips the handler; an unsupported mode is declined by it.
// Both remain as composites until they are replaced by decomposition calls.
TEST_F(TargetRegistryTest,
       UnsupportedCompositeVersionsAndModesRemainForDecomposition) {
  TargetRegistry registry;
  int handlerCalls = 0;
  auto handler = [&handlerCalls](mlir::stablehlo::CompositeOp op,
                                 PatternRewriter &rewriter) -> LogicalResult {
    EXPECT_EQ(op.getVersion(), 1);
    ++handlerCalls;
    auto mode = op.getCompositeAttributes().getAs<StringAttr>("mode");
    if (!mode || mode.getValue() != "identity") {
      return failure();
    }
    rewriter.replaceOp(op, op.getInputs());
    return success();
  };
  ASSERT_TRUE(succeeded(registry.addComposite("test.identity", 1, handler)));
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%arg0: tensor<4xf32>)
          -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
        %exact = stablehlo.composite "test.identity" %arg0 {
          decomposition = @reference_identity,
          composite_attributes = {mode = "identity"},
          version = 1 : i32
        } : (tensor<4xf32>) -> tensor<4xf32>
        %unknown_version = stablehlo.composite "test.identity" %arg0 {
          decomposition = @reference_identity,
          composite_attributes = {mode = "identity"},
          version = 99 : i32
        } : (tensor<4xf32>) -> tensor<4xf32>
        %unsupported_mode = stablehlo.composite "test.identity" %arg0 {
          decomposition = @reference_identity,
          composite_attributes = {mode = "unsupported"},
          version = 1 : i32
        } : (tensor<4xf32>) -> tensor<4xf32>
        return %exact, %unknown_version, %unsupported_mode
            : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
      }
      func.func private @reference_identity(%arg0: tensor<4xf32>)
          -> tensor<4xf32> {
        return %arg0 : tensor<4xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_GE(handlerCalls, 2);
  int remainingComposites = 0;
  module->walk([&](mlir::stablehlo::CompositeOp) { ++remainingComposites; });
  EXPECT_EQ(remainingComposites, 2);

  PassManager manager(&context);
  manager.addNestedPass<func::FuncOp>(
      mlir::stablehlo::createStablehloLegalizeCompositeToCallPass(
          mlir::stablehlo::StablehloLegalizeCompositeToCallPassOptions{
              /*exceptListOption=*/{}}));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  remainingComposites = 0;
  module->walk([&](mlir::stablehlo::CompositeOp) { ++remainingComposites; });
  EXPECT_EQ(remainingComposites, 0);
  int referenceCalls = 0;
  module->walk([&](func::CallOp call) {
    if (call.getCallee() == "reference_identity") {
      ++referenceCalls;
    }
  });
  EXPECT_EQ(referenceCalls, 2);
}

// Handlers receive the JAX dimension and platform operands along with the data.
// The handler returns the data operand for accepted composites. If it declines,
// all operands remain available for decomposition.
TEST_F(TargetRegistryTest,
       HandlersReceiveDimensionAndPlatformOperandsAndDeclinesPreserveThem) {
  TargetRegistry registry;
  std::vector<size_t> inputCounts;
  auto handler = [&inputCounts](mlir::stablehlo::CompositeOp op,
                                PatternRewriter &rewriter) -> LogicalResult {
    inputCounts.push_back(op.getInputs().size());
    EXPECT_TRUE(succeeded(verify(op)));
    auto mode = op.getCompositeAttributes().getAs<StringAttr>("mode");
    if (!mode || mode.getValue() != "identity") {
      return failure();
    }
    rewriter.replaceOp(op, op.getInputs().take_back(1));
    return success();
  };
  ASSERT_TRUE(succeeded(registry.addComposite("test.identity", 1, handler)));
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%s: tensor<i64>, %p: tensor<i32>, %x: tensor<?x7xf32>)
          -> (tensor<?x7xf32>, tensor<?x7xf32>, tensor<?x7xf32>) {
        %one = stablehlo.composite "test.identity" %s, %x {
          decomposition = @dims_identity,
          composite_attributes = {mode = "identity"},
          version = 1 : i32
        } : (tensor<i64>, tensor<?x7xf32>) -> tensor<?x7xf32>
        %two = stablehlo.composite "test.identity" %p, %s, %x {
          decomposition = @platform_dims_identity,
          composite_attributes = {mode = "identity"},
          version = 1 : i32
        } : (tensor<i32>, tensor<i64>, tensor<?x7xf32>) -> tensor<?x7xf32>
        %declined = stablehlo.composite "test.identity" %s, %x {
          decomposition = @dims_identity,
          composite_attributes = {mode = "unsupported"},
          version = 1 : i32
        } : (tensor<i64>, tensor<?x7xf32>) -> tensor<?x7xf32>
        return %one, %two, %declined
            : tensor<?x7xf32>, tensor<?x7xf32>, tensor<?x7xf32>
      }
      func.func private @dims_identity(
          %arg0: tensor<i64> {jax.global_constant = "s"},
          %arg1: tensor<?x7xf32>) -> tensor<?x7xf32> {
        return %arg1 : tensor<?x7xf32>
      }
      func.func private @platform_dims_identity(
          %arg0: tensor<i32> {jax.global_constant = "_platform_index"},
          %arg1: tensor<i64> {jax.global_constant = "s"},
          %arg2: tensor<?x7xf32>) -> tensor<?x7xf32> {
        return %arg2 : tensor<?x7xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  ASSERT_TRUE(runRewritePass(*module, registry));
  ASSERT_FALSE(inputCounts.empty());
  for (size_t count : inputCounts) {
    EXPECT_TRUE(count == 2u || count == 3u);
  }
  auto run = module->lookupSymbol<func::FuncOp>("run");
  auto returned = cast<func::ReturnOp>(run.getBody().front().getTerminator());
  EXPECT_EQ(returned.getOperand(0), run.getArgument(2));
  EXPECT_EQ(returned.getOperand(1), run.getArgument(2));
  // The declined composite keeps every operand for its decomposition.
  SmallVector<mlir::stablehlo::CompositeOp> remaining;
  module->walk(
      [&](mlir::stablehlo::CompositeOp op) { remaining.push_back(op); });
  ASSERT_EQ(remaining.size(), 1u);
  EXPECT_EQ(remaining.front().getInputs().size(), 2u);
  EXPECT_EQ(returned.getOperand(2), remaining.front().getResult(0));
}

// Placement fixtures declare @npu as a device global; @dsp stays absent.
class CompositePlacementRewriteTest : public TargetRegistryTest {
protected:
  CompositePlacementRewriteTest() {
    context.loadDialect<IREE::HAL::HALDialect, IREE::Util::UtilDialect>();
    TargetRegistry::CompositeHandler handler =
        [this](mlir::stablehlo::CompositeOp op,
               PatternRewriter &rewriter) -> LogicalResult {
      ++handlerCalls;
      rewriter.replaceOp(op, op.getInputs());
      return success();
    };
    EXPECT_TRUE(succeeded(registry.addComposite("test.identity", 1, handler)));
  }

  // Wraps one composite named `name` with `attributes` in @main, in a module
  // carrying `moduleAttributes`.
  OwningOpRef<ModuleOp> parseComposite(StringRef name, StringRef attributes,
                                       StringRef moduleAttributes = "") {
    return parseModule((R"mlir(
      module attributes {)mlir" +
                        moduleAttributes + R"mlir(} {
        util.global private @npu : !hal.device
        util.global private @scalar : i32
        func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
          %0 = stablehlo.composite ")mlir" +
                        name + R"mlir(" %arg0 {
            decomposition = @reference,
            composite_attributes = {)mlir" +
                        attributes + R"mlir(},
            version = 1 : i32
          } : (tensor<2x3xf32>) -> tensor<2x3xf32>
          return %0 : tensor<2x3xf32>
        }
        func.func private @reference(%arg0: tensor<2x3xf32>)
            -> tensor<2x3xf32> {
          return %arg0 : tensor<2x3xf32>
        }
      }
    )mlir")
                           .str());
  }

  // Returns the function @main calls, or null.
  func::FuncOp getMainCallee(ModuleOp module, func::CallOp *callOut = nullptr) {
    auto main = module.lookupSymbol<func::FuncOp>("main");
    func::FuncOp callee;
    main.walk([&](func::CallOp call) {
      callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (callOut) {
        *callOut = call;
      }
    });
    return callee;
  }

  // Runs the module pass `runs` times, recording every diagnostic.
  bool runCapturing(ModuleOp module, int runs = 1) {
    ScopedDiagnosticHandler capture(&context, [&](Diagnostic &d) {
      diagnostics.push_back({d.getSeverity(), d.str()});
      return success();
    });
    PassManager manager(&context);
    for (int i = 0; i < runs; ++i) {
      manager.addPass(
          createRewriteRegisteredCustomCallsAndCompositesPass(registry));
    }
    return succeeded(manager.run(module));
  }

  SmallVector<std::string> diagnosticsOf(DiagnosticSeverity severity) {
    SmallVector<std::string> result;
    for (auto &[kind, message] : diagnostics) {
      if (kind == severity) {
        result.push_back(message);
      }
    }
    return result;
  }

  bool hasWrapper(ModuleOp module) {
    bool found = false;
    module.walk([&](func::FuncOp func) {
      found |= func.getSymName().starts_with("placed.");
    });
    return found;
  }

  TargetRegistry registry;
  int handlerCalls = 0;
  SmallVector<std::pair<DiagnosticSeverity, std::string>> diagnostics;
};

constexpr StringLiteral kStrict =
    R"(iree.stablehlo.placement_policy = "strict")";

TEST_F(CompositePlacementRewriteTest, PlacedRegisteredCompositeRunsInWrapper) {
  auto module = parseComposite("test.identity",
                               "iree.affinity = #hal.device.promise<@npu>");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runCapturing(*module));
  EXPECT_TRUE(diagnostics.empty());
  func::CallOp call;
  func::FuncOp wrapper = getMainCallee(*module, &call);
  ASSERT_TRUE(wrapper);
  EXPECT_TRUE(wrapper.isPrivate());
  EXPECT_EQ(wrapper->getAttr("stream.affinity"),
            parseAttribute("#hal.device.promise<@npu>", &context));
  EXPECT_TRUE(call.getNoInline());
  EXPECT_EQ(handlerCalls, 1);
  module->walk([&](mlir::stablehlo::CompositeOp op) { ADD_FAILURE(); });
}

TEST_F(CompositePlacementRewriteTest,
       PlacedUnknownCompositeKeepsDecompositionInWrapper) {
  auto module = parseComposite(
      "test.unknown",
      "alpha = 2 : i64, iree.affinity = #hal.device.affinity<@npu>");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  func::FuncOp wrapper = getMainCallee(*module);
  ASSERT_TRUE(wrapper);
  mlir::stablehlo::CompositeOp inner;
  wrapper.walk([&](mlir::stablehlo::CompositeOp op) { inner = op; });
  ASSERT_TRUE(inner);
  EXPECT_EQ(inner.getName(), "test.unknown");
  EXPECT_EQ(inner.getDecomposition(), "reference");
  EXPECT_TRUE(inner.getCompositeAttributes().get("alpha"));
  EXPECT_FALSE(inner.getCompositeAttributes().get(kCompositeAffinityName));

  PassManager manager(&context);
  manager.addNestedPass<func::FuncOp>(
      mlir::stablehlo::createStablehloLegalizeCompositeToCallPass(
          mlir::stablehlo::StablehloLegalizeCompositeToCallPassOptions{
              /*exceptListOption=*/{}}));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  bool callsReference = false;
  wrapper.walk([&](func::CallOp call) {
    callsReference |= call.getCallee() == "reference";
  });
  EXPECT_TRUE(callsReference);
}

// A placed composite in a nested module gets its wrapper in that module, named
// through the nested module's own symbol table.
TEST_F(CompositePlacementRewriteTest, NestedModuleWrapperStaysInItsModule) {
  auto module = parseModule(R"mlir(
    module {
      module @inner {
        util.global private @npu : !hal.device
        func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
          %0 = stablehlo.composite "test.identity" %arg0 {
            decomposition = @reference,
            composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
            version = 1 : i32
          } : (tensor<2x3xf32>) -> tensor<2x3xf32>
          return %0 : tensor<2x3xf32>
        }
        func.func private @reference(%arg0: tensor<2x3xf32>)
            -> tensor<2x3xf32> {
          return %arg0 : tensor<2x3xf32>
        }
        func.func private @placed.test.identity() {
          return
        }
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runCapturing(*module));
  auto inner = module->lookupSymbol<ModuleOp>("inner");
  ASSERT_TRUE(inner);
  func::FuncOp wrapper;
  inner.walk([&](func::FuncOp func) {
    if (func->hasAttr("stream.affinity")) {
      wrapper = func;
    }
  });
  ASSERT_TRUE(wrapper);
  // The existing @placed.test.identity of the inner module forces a rename.
  EXPECT_NE(wrapper.getSymName(), "placed.test.identity");
  EXPECT_EQ(wrapper->getParentOp(), inner.getOperation());
  EXPECT_FALSE(module->lookupSymbol(wrapper.getSymNameAttr()));
}

TEST_F(CompositePlacementRewriteTest,
       NestedModuleUsesItsOwnTargetConfiguration) {
  auto module = parseModule(R"mlir(
    module {
      module @inner attributes {hal.device.targets = {
          npu = #hal.device.alias<"local"> : !hal.device}} {
        func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
          %0 = stablehlo.composite "test.identity" %arg0 {
            decomposition = @reference,
            composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
            version = 1 : i32
          } : (tensor<2x3xf32>) -> tensor<2x3xf32>
          return %0 : tensor<2x3xf32>
        }
        func.func private @reference(%arg0: tensor<2x3xf32>)
            -> tensor<2x3xf32> {
          return %arg0 : tensor<2x3xf32>
        }
        func.func private @placed.test.identity() {
          return
        }
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runCapturing(*module));
  auto inner = module->lookupSymbol<ModuleOp>("inner");
  ASSERT_TRUE(inner);
  func::FuncOp wrapper;
  inner.walk([&](func::FuncOp func) {
    if (func->hasAttr("stream.affinity")) {
      wrapper = func;
    }
  });
  ASSERT_TRUE(wrapper);
  // The existing @placed.test.identity of the inner module forces a rename.
  EXPECT_NE(wrapper.getSymName(), "placed.test.identity");
  EXPECT_EQ(wrapper->getParentOp(), inner.getOperation());
  EXPECT_FALSE(module->lookupSymbol(wrapper.getSymNameAttr()));
}

TEST_F(CompositePlacementRewriteTest, MissingDeviceFallbackRemark) {
  auto module = parseComposite("test.identity",
                               "iree.affinity = #hal.device.promise<@dsp>");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runCapturing(*module));
  func::FuncOp callee = getMainCallee(*module);
  ASSERT_TRUE(callee);
  EXPECT_EQ(callee.getSymName(), "reference");
  EXPECT_EQ(handlerCalls, 0);
  SmallVector<std::string> remarks = diagnosticsOf(DiagnosticSeverity::Remark);
  ASSERT_EQ(remarks.size(), 1u);
  EXPECT_EQ(diagnostics.size(), 1u);
  EXPECT_NE(remarks[0].find("'test.identity' version 1"), std::string::npos);
  EXPECT_NE(remarks[0].find("#hal.device.promise<@dsp>"), std::string::npos);
  EXPECT_NE(remarks[0].find("enclosing placement context"), std::string::npos);
  EXPECT_NE(remarks[0].find("specialization bypassed"), std::string::npos);
}

TEST_F(CompositePlacementRewriteTest, MissingDeviceStrictError) {
  auto module = parseComposite(
      "test.identity", "iree.affinity = #hal.device.promise<@dsp>", kStrict);
  ASSERT_TRUE(module);
  EXPECT_FALSE(runCapturing(*module));
  EXPECT_EQ(handlerCalls, 0);
  SmallVector<std::string> errors = diagnosticsOf(DiagnosticSeverity::Error);
  ASSERT_EQ(errors.size(), 1u);
  EXPECT_NE(errors[0].find("#hal.device.promise<@dsp>"), std::string::npos);
  EXPECT_NE(errors[0].find("strict"), std::string::npos);
  EXPECT_TRUE(diagnosticsOf(DiagnosticSeverity::Remark).empty());
  EXPECT_FALSE(hasWrapper(*module));
  EXPECT_FALSE(getMainCallee(*module));
}

TEST_F(CompositePlacementRewriteTest, OptimalRetainsAvailableMember) {
  for (StringRef policy : {StringRef(), StringRef(kStrict)}) {
    handlerCalls = 0;
    diagnostics.clear();
    auto module = parseComposite(
        "test.identity",
        "iree.affinity = #hal.device.optimal<[#hal.device.affinity<@npu, "
        "[1]>, #hal.device.affinity<@dsp>]>",
        policy);
    ASSERT_TRUE(module);
    ASSERT_TRUE(runCapturing(*module));
    func::FuncOp wrapper = getMainCallee(*module);
    ASSERT_TRUE(wrapper);
    EXPECT_EQ(wrapper->getAttr("stream.affinity"),
              parseAttribute("#hal.device.optimal<[#hal.device.affinity<@npu, "
                             "[1]>]>",
                             &context));
    EXPECT_EQ(handlerCalls, 1);
    SmallVector<std::string> remarks =
        diagnosticsOf(DiagnosticSeverity::Remark);
    ASSERT_EQ(remarks.size(), 1u);
    EXPECT_EQ(diagnostics.size(), 1u);
    EXPECT_NE(remarks[0].find("missing #hal.device.affinity<@dsp>"),
              std::string::npos);
    EXPECT_NE(remarks[0].find("retained #hal.device.optimal"),
              std::string::npos);
  }
}

TEST_F(CompositePlacementRewriteTest, ReducedPlacementHandlerDecline) {
  int declines = 0;
  ASSERT_TRUE(succeeded(registry.addComposite(
      "test.declines", 1, [&](mlir::stablehlo::CompositeOp, PatternRewriter &) {
        ++declines;
        return failure();
      })));
  auto module = parseComposite(
      "test.declines",
      "iree.affinity = #hal.device.optimal<[#hal.device.promise<@dsp>, "
      "#hal.device.promise<@npu>]>");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runCapturing(*module));
  func::FuncOp wrapper = getMainCallee(*module);
  ASSERT_TRUE(wrapper);
  EXPECT_EQ(wrapper->getAttr("stream.affinity"),
            parseAttribute("#hal.device.optimal<[#hal.device.promise<@npu>]>",
                           &context));
  mlir::stablehlo::CompositeOp inner;
  wrapper.walk([&](mlir::stablehlo::CompositeOp op) { inner = op; });
  ASSERT_TRUE(inner);
  EXPECT_EQ(inner.getDecomposition(), "reference");
  EXPECT_FALSE(inner.getCompositeAttributes().get(kCompositeAffinityName));
  EXPECT_GE(declines, 1);

  PassManager manager(&context);
  manager.addNestedPass<func::FuncOp>(
      mlir::stablehlo::createStablehloLegalizeCompositeToCallPass(
          mlir::stablehlo::StablehloLegalizeCompositeToCallPassOptions{
              /*exceptListOption=*/{}}));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  bool callsReference = false;
  wrapper.walk([&](func::CallOp call) {
    callsReference |= call.getCallee() == "reference";
  });
  EXPECT_TRUE(callsReference);
}

TEST_F(CompositePlacementRewriteTest, OptimalAllMissing) {
  StringRef optimal =
      "iree.affinity = #hal.device.optimal<[#hal.device.promise<@dsp>, "
      "#hal.device.promise<@gpu>]>";
  auto module = parseComposite("test.identity", optimal);
  ASSERT_TRUE(module);
  ASSERT_TRUE(runCapturing(*module));
  func::FuncOp callee = getMainCallee(*module);
  ASSERT_TRUE(callee);
  EXPECT_EQ(callee.getSymName(), "reference");
  EXPECT_EQ(handlerCalls, 0);
  EXPECT_FALSE(hasWrapper(*module));
  ASSERT_EQ(diagnosticsOf(DiagnosticSeverity::Remark).size(), 1u);

  diagnostics.clear();
  module = parseComposite("test.identity", optimal, kStrict);
  ASSERT_TRUE(module);
  EXPECT_FALSE(runCapturing(*module));
  EXPECT_EQ(handlerCalls, 0);
  EXPECT_EQ(diagnosticsOf(DiagnosticSeverity::Error).size(), 1u);
  EXPECT_FALSE(hasWrapper(*module));
}

TEST_F(CompositePlacementRewriteTest, InvalidMemberNotHidden) {
  for (StringRef present :
       {"#hal.device.promise<@dsp>", "#hal.device.affinity<@npu>"}) {
    diagnostics.clear();
    auto module = parseComposite("test.identity",
                                 ("iree.affinity = #hal.device.optimal<[" +
                                  present + ", #hal.device.affinity<@scalar>]>")
                                     .str());
    ASSERT_TRUE(module);
    EXPECT_FALSE(runCapturing(*module));
    EXPECT_EQ(handlerCalls, 0);
    SmallVector<std::string> errors = diagnosticsOf(DiagnosticSeverity::Error);
    ASSERT_EQ(errors.size(), 1u);
    EXPECT_NE(errors[0].find("not a !hal.device global"), std::string::npos);
    EXPECT_FALSE(hasWrapper(*module));
  }
}

TEST_F(CompositePlacementRewriteTest, InvalidPlacementPolicy) {
  for (StringRef policy : {R"(iree.stablehlo.placement_policy = "lenient")",
                           "iree.stablehlo.placement_policy = 1 : i32"}) {
    diagnostics.clear();
    auto module = parseComposite(
        "test.identity", "iree.affinity = #hal.device.promise<@npu>", policy);
    ASSERT_TRUE(module);
    EXPECT_FALSE(runCapturing(*module));
    EXPECT_EQ(handlerCalls, 0);
    SmallVector<std::string> errors = diagnosticsOf(DiagnosticSeverity::Error);
    ASSERT_EQ(errors.size(), 1u);
    EXPECT_NE(errors[0].find("iree.stablehlo.placement_policy"),
              std::string::npos);
  }

  diagnostics.clear();
  auto nested = parseModule(R"mlir(
    module {
      module attributes {iree.stablehlo.placement_policy = "strict"} {
      }
    }
  )mlir");
  ASSERT_TRUE(nested);
  EXPECT_FALSE(runCapturing(*nested));
  SmallVector<std::string> errors = diagnosticsOf(DiagnosticSeverity::Error);
  ASSERT_EQ(errors.size(), 1u);
  EXPECT_NE(errors[0].find("top-level"), std::string::npos);
}

TEST_F(CompositePlacementRewriteTest, PlacementRemarkAcrossHooks) {
  auto module = parseComposite(
      "test.identity",
      "iree.affinity = #hal.device.optimal<[#hal.device.promise<@dsp>, "
      "#hal.device.promise<@npu>]>");
  ASSERT_TRUE(module);
  // The first hook knows no handler and leaves the placed composite in its
  // wrapper; the second rewrites it there.
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &d) {
    diagnostics.push_back({d.getSeverity(), d.str()});
    return success();
  });
  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(TargetRegistry()));
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(registry));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_EQ(diagnosticsOf(DiagnosticSeverity::Remark).size(), 1u);
  EXPECT_EQ(handlerCalls, 1);
  EXPECT_EQ(getMainCallee(*module)->getAttr("stream.affinity"),
            parseAttribute("#hal.device.optimal<[#hal.device.promise<@npu>]>",
                           &context));
}

TEST_F(CompositePlacementRewriteTest, TwoOccurrencesGetTwoWrappers) {
  auto module = parseModule(R"mlir(
    module {
      util.global private @npu : !hal.device
      func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.composite "test.unknown" %arg0 {
          decomposition = @reference,
          composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
          version = 1 : i32
        } : (tensor<2x3xf32>) -> tensor<2x3xf32>
        %1 = stablehlo.composite "test.unknown" %0 {
          decomposition = @reference,
          composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
          version = 1 : i32
        } : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %1 : tensor<2x3xf32>
      }
      func.func private @reference(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
        return %arg0 : tensor<2x3xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(runRewritePass(*module, registry));
  llvm::StringSet<> callees;
  module->lookupSymbol<func::FuncOp>("main").walk(
      [&](func::CallOp call) { callees.insert(call.getCallee()); });
  EXPECT_EQ(callees.size(), 2u);
}

TEST_F(CompositePlacementRewriteTest, InvalidPlacementFailsThePass) {
  auto module = parseComposite("test.identity", "iree.affinity = \"npu\"");
  ASSERT_TRUE(module);
  ScopedDiagnosticHandler silence(&context,
                                  [](Diagnostic &) { return success(); });
  EXPECT_FALSE(runRewritePass(*module, registry));
}

TEST_F(CompositePlacementRewriteTest, FunctionPatternsDeclinePlacement) {
  auto module = parseComposite("test.identity",
                               "iree.affinity = #hal.device.promise<@npu>");
  ASSERT_TRUE(module);
  RewritePatternSet patterns(&context);
  populateTargetRewritePatterns(patterns, registry);
  auto main = module->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(succeeded(applyPatternsGreedily(main, std::move(patterns))));
  int composites = 0;
  module->walk([&](mlir::stablehlo::CompositeOp) { ++composites; });
  EXPECT_EQ(composites, 1);
  EXPECT_EQ(handlerCalls, 0);
}

TEST_F(TargetRegistryTest, ChainedDeclinesPreserveDecompositionFallback) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%s: tensor<i64>, %x: tensor<?x7xf32>) -> tensor<?x7xf32> {
        %a = stablehlo.composite "test.identity" %s, %x {
          decomposition = @reference, version = 1 : i32
        } : (tensor<i64>, tensor<?x7xf32>) -> tensor<?x7xf32>
        %b = stablehlo.composite "test.identity" %s, %a {
          decomposition = @reference, version = 1 : i32
        } : (tensor<i64>, tensor<?x7xf32>) -> tensor<?x7xf32>
        return %b : tensor<?x7xf32>
      }
      func.func private @reference(
          %s: tensor<i64> {jax.global_constant = "s"},
          %x: tensor<?x7xf32>) -> tensor<?x7xf32> {
        return %x : tensor<?x7xf32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::string before = print(*module);
  TargetRegistry registry;
  unsigned calls = 0;
  ASSERT_TRUE(succeeded(
      registry.addComposite("test.identity", 1,
                            [&calls](mlir::stablehlo::CompositeOp op,
                                     PatternRewriter &) -> LogicalResult {
                              ++calls;
                              EXPECT_EQ(op.getInputs().size(), 2u);
                              EXPECT_TRUE(succeeded(verify(op)));
                              return failure();
                            })));
  ASSERT_TRUE(runRewritePass(*module, registry));
  EXPECT_GE(calls, 2u);
  EXPECT_EQ(print(*module), before);

  PassManager fallback(&context);
  fallback.addNestedPass<func::FuncOp>(
      mlir::stablehlo::createStablehloLegalizeCompositeToCallPass(
          mlir::stablehlo::StablehloLegalizeCompositeToCallPassOptions{
              /*exceptListOption=*/{}}));
  ASSERT_TRUE(succeeded(fallback.run(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));
  unsigned referenceCalls = 0;
  module->walk([&](func::CallOp call) {
    EXPECT_EQ(call.getCallee(), "reference");
    EXPECT_EQ(call.getNumOperands(), 2u);
    ++referenceCalls;
  });
  EXPECT_EQ(referenceCalls, 2u);
  module->walk([](mlir::stablehlo::CompositeOp) {
    ADD_FAILURE() << "Composite did not decompose";
  });
}

TEST_F(TargetRegistryTest, DeclinedRegionsRemainAvailableToLaterHandlers) {
  auto module = parseModule(R"mlir(
    module {
      func.func @run(%s: tensor<i64>, %x: tensor<f32>) -> tensor<f32> {
        %r = "stablehlo.composite"(%s, %x) ({
          ^bb0(%value: tensor<f32>):
            "stablehlo.return"(%value) : (tensor<f32>) -> ()
        }) {name = "test.region", decomposition = @reference,
            version = 1 : i32} : (tensor<i64>, tensor<f32>) -> tensor<f32>
        return %r : tensor<f32>
      }
      func.func private @reference(
          %s: tensor<i64> {jax.global_constant = "s"},
          %x: tensor<f32>) -> tensor<f32> {
        return %x : tensor<f32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  auto run = module->lookupSymbol<func::FuncOp>("run");
  auto original = *run.getOps<mlir::stablehlo::CompositeOp>().begin();
  Block *originalBody = &original->getRegion(0).front();
  std::string before = print(*module);
  TargetRegistry declining;
  unsigned declines = 0;
  ASSERT_TRUE(succeeded(declining.addComposite(
      "test.region", 1,
      [original, originalBody, &declines](mlir::stablehlo::CompositeOp op,
                                          PatternRewriter &) -> LogicalResult {
        ++declines;
        EXPECT_EQ(op, original);
        EXPECT_EQ(op.getInputs().size(), 2u);
        EXPECT_TRUE(succeeded(verify(op)));
        EXPECT_EQ(op->getNumRegions(), 1u);
        if (op->getNumRegions() == 1) {
          EXPECT_EQ(&op->getRegion(0).front(), originalBody);
        }
        return failure();
      })));
  ASSERT_TRUE(runRewritePass(*module, declining));
  EXPECT_GE(declines, 1u);
  EXPECT_EQ(print(*module), before);

  TargetRegistry accepting;
  unsigned calls = 0;
  ASSERT_TRUE(succeeded(accepting.addComposite(
      "test.region", 1,
      [original, originalBody,
       &calls](mlir::stablehlo::CompositeOp op,
               PatternRewriter &rewriter) -> LogicalResult {
        ++calls;
        EXPECT_EQ(op, original);
        EXPECT_TRUE(succeeded(verify(op)));
        EXPECT_EQ(op->getNumRegions(), 1u);
        if (op->getNumRegions() == 1) {
          EXPECT_EQ(&op->getRegion(0).front(), originalBody);
        }
        rewriter.replaceOp(op, op.getInputs().take_back(1));
        return success();
      })));
  ASSERT_TRUE(runRewritePass(*module, accepting));
  EXPECT_EQ(calls, 1u);
  EXPECT_TRUE(succeeded(verify(*module)));
  auto returned = cast<func::ReturnOp>(run.getBody().front().getTerminator());
  EXPECT_EQ(returned.getOperand(0), run.getArgument(1));
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
