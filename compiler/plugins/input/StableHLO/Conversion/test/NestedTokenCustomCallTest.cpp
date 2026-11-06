// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class NestedTokenCustomCallTest : public ::testing::Test {
protected:
  NestedTokenCustomCallTest() {
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  }

  OwningOpRef<ModuleOp> parse(StringRef source) {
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
    stream.flush();
    return text;
  }

  MLIRContext context;
};

TEST_F(NestedTokenCustomCallTest,
       CallbackSeesOriginalNestedTupleAndProjectsDataLeafTies) {
  auto module = parse(R"mlir(
    module {
      func.func private @helper(
          %packed: tuple<tensor<2xi32>, tuple<!stablehlo.token,
              tensor<4xi32>, tuple<>, tensor<0xi32>>>)
          -> (tuple<tensor<2xi32>, tuple<!stablehlo.token,
              tensor<4xi32>, tuple<>, tensor<0xi32>>> {iree.abi.tied = 0 : i64})
          attributes {no_inline} {
        %updated = stablehlo.custom_call @test.nested(%packed) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
        } : (tuple<tensor<2xi32>, tuple<!stablehlo.token,
               tensor<4xi32>, tuple<>, tensor<0xi32>>>) ->
            tuple<tensor<2xi32>, tuple<!stablehlo.token,
               tensor<4xi32>, tuple<>, tensor<0xi32>>>
        func.return %updated : tuple<tensor<2xi32>, tuple<!stablehlo.token,
            tensor<4xi32>, tuple<>, tensor<0xi32>>>
      }
      func.func public @run(%first: tensor<2xi32>, %payload: tensor<4xi32>,
                            %empty_sized: tensor<0xi32>)
          -> (tensor<2xi32>, tensor<4xi32>, tensor<0xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %empty = stablehlo.tuple : tuple<>
        %inner = stablehlo.tuple %token, %payload, %empty, %empty_sized :
            tuple<!stablehlo.token, tensor<4xi32>, tuple<>, tensor<0xi32>>
        %packed = stablehlo.tuple %first, %inner :
            tuple<tensor<2xi32>, tuple<!stablehlo.token,
              tensor<4xi32>, tuple<>, tensor<0xi32>>>
        %updated = func.call @helper(%packed)
            {iree.abi.tied_operands = [0 : index]}
            : (tuple<tensor<2xi32>, tuple<!stablehlo.token,
                tensor<4xi32>, tuple<>, tensor<0xi32>>>) ->
              tuple<tensor<2xi32>, tuple<!stablehlo.token,
                tensor<4xi32>, tuple<>, tensor<0xi32>>>
        %first_out = stablehlo.get_tuple_element %updated[0] :
            (tuple<tensor<2xi32>, tuple<!stablehlo.token,
             tensor<4xi32>, tuple<>, tensor<0xi32>>>) -> tensor<2xi32>
        %tail = stablehlo.get_tuple_element %updated[1] :
            (tuple<tensor<2xi32>, tuple<!stablehlo.token,
             tensor<4xi32>, tuple<>, tensor<0xi32>>>) ->
              tuple<!stablehlo.token, tensor<4xi32>, tuple<>, tensor<0xi32>>
        %payload_out = stablehlo.get_tuple_element %tail[1] :
            (tuple<!stablehlo.token, tensor<4xi32>, tuple<>, tensor<0xi32>>) ->
              tensor<4xi32>
        %sized_out = stablehlo.get_tuple_element %tail[3] :
            (tuple<!stablehlo.token, tensor<4xi32>, tuple<>, tensor<0xi32>>) ->
              tensor<0xi32>
        return %first_out, %payload_out, %sized_out :
            tensor<2xi32>, tensor<4xi32>, tensor<0xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);

  auto expectedLeaf = TupleType::get(
      &context,
      TypeRange{
          RankedTensorType::get({2}, IntegerType::get(&context, 32)),
          TupleType::get(&context,
                         TypeRange{mlir::stablehlo::TokenType::get(&context),
                                   RankedTensorType::get(
                                       {4}, IntegerType::get(&context, 32)),
                                   TupleType::get(&context, TypeRange{}),
                                   RankedTensorType::get(
                                       {0}, IntegerType::get(&context, 32))})});
  bool sawOriginalTree = false;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.nested",
      [&](mlir::stablehlo::CustomCallOp op,
          PatternRewriter &rewriter) -> LogicalResult {
        if (op.getNumOperands() != 1 || op.getNumResults() != 1 ||
            op.getOutputOperandAliases().size() != 1) {
          return failure();
        }
        EXPECT_EQ(op.getNumOperands(), 1u);
        EXPECT_EQ(op.getNumResults(), 1u);
        EXPECT_EQ(op.getOperand(0).getType(), expectedLeaf);
        EXPECT_EQ(op.getResult(0).getType(), expectedLeaf);
        auto alias = dyn_cast<mlir::stablehlo::OutputOperandAliasAttr>(
            op.getOutputOperandAliases()[0]);
        if (!alias) {
          return failure();
        }
        EXPECT_EQ(alias.getOperandIndex(), 0);
        EXPECT_EQ(alias.getOperandTupleIndices(), ArrayRef<int64_t>({1, 1}));
        EXPECT_EQ(alias.getOutputTupleIndices(), ArrayRef<int64_t>({1, 1}));
        sawOriginalTree = true;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Tensor)));

  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(sawOriginalTree);
  EXPECT_FALSE(hasStableHLOTokenTypes(*module));
  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(helper);
  EXPECT_TRUE(helper->hasAttr("no_inline"));
  ASSERT_EQ(helper.getNumArguments(), 3u);
  ASSERT_EQ(helper.getNumResults(), 3u);
  auto resultAttrs = helper.getAllResultAttrs();
  ASSERT_EQ(resultAttrs.size(), 3u);
  for (int64_t i = 0; i < 3; ++i) {
    auto tie = cast<DictionaryAttr>(resultAttrs[i])
                   .getAs<IntegerAttr>("iree.abi.tied");
    ASSERT_TRUE(tie);
    EXPECT_EQ(tie.getInt(), i);
  }
  func::CallOp call;
  module->walk([&](func::CallOp candidate) {
    if (candidate.getCallee() == "helper") {
      call = candidate;
    }
  });
  ASSERT_TRUE(call);
  ASSERT_EQ(call.getNumOperands(), 3u);
  ASSERT_EQ(call.getNumResults(), 3u);
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 3u);
  for (int64_t i = 0; i < 3; ++i) {
    EXPECT_EQ(cast<IntegerAttr>(ties[i]).getInt(), i);
  }
  auto main = module->lookupSymbol<func::FuncOp>("run");
  ASSERT_TRUE(main);
  EXPECT_EQ(main.getFunctionType().getNumInputs(), 3u);
  EXPECT_EQ(main.getFunctionType().getNumResults(), 3u);
  for (Type type : main.getFunctionType().getInputs()) {
    EXPECT_FALSE(isa<TupleType>(type));
  }
}

TEST_F(NestedTokenCustomCallTest, UnknownNestedConsumerDeclinesAtomically) {
  auto module = parse(R"mlir(
    module {
      func.func public @run(%data: tensor<4xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %known = stablehlo.custom_call @test.known(%token) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        %packed = stablehlo.tuple %data, %known :
            tuple<tensor<4xi32>, !stablehlo.token>
        %unknown = stablehlo.custom_call @test.unknown(%packed) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tuple<tensor<4xi32>, !stablehlo.token>) ->
            tuple<tensor<4xi32>, !stablehlo.token>
        return
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::string original = print(*module);
  unsigned callbacks = 0;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.known",
      [&](mlir::stablehlo::CustomCallOp, PatternRewriter &) -> LogicalResult {
        ++callbacks;
        return success();
      })));
  EXPECT_FALSE(run(*module, registry));
  EXPECT_EQ(callbacks, 0u);
  EXPECT_EQ(print(*module), original);
}

TEST_F(NestedTokenCustomCallTest,
       DecliningNestedHandlerRollsBackEarlierRewrite) {
  auto module = parse(R"mlir(
    module {
      func.func private @helper(
          %packed: tuple<tensor<2xi32>, tuple<!stablehlo.token,
              tensor<4xi32>, tuple<>>>)
          -> tuple<tensor<2xi32>, tuple<!stablehlo.token,
              tensor<4xi32>, tuple<>>> {
        %updated = stablehlo.custom_call @test.nested(%packed) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 1], operand_index = 0,
            operand_tuple_indices = [1, 1]>]
        } : (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
              tuple<>>>) ->
            tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
              tuple<>>>
        %inner = stablehlo.get_tuple_element %updated[1] :
            (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
             tuple<>>>) -> tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
        %token = stablehlo.get_tuple_element %inner[0] :
            (tuple<!stablehlo.token, tensor<4xi32>, tuple<>>) ->
              !stablehlo.token
        %failed = stablehlo.custom_call @test.decline(%token) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return %updated : tuple<tensor<2xi32>, tuple<!stablehlo.token,
            tensor<4xi32>, tuple<>>>
      }
      func.func public @run(%first: tensor<2xi32>, %payload: tensor<4xi32>)
          -> (tensor<2xi32>, tensor<4xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %empty = stablehlo.tuple : tuple<>
        %inner = stablehlo.tuple %token, %payload, %empty :
            tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
        %packed = stablehlo.tuple %first, %inner :
            tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
              tuple<>>>
        %updated = func.call @helper(%packed)
            : (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
                tuple<>>>) ->
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
                tuple<>>>
        %first_out = stablehlo.get_tuple_element %updated[0] :
            (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
             tuple<>>>) -> tensor<2xi32>
        %tail = stablehlo.get_tuple_element %updated[1] :
            (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>,
             tuple<>>>) -> tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
        %payload_out = stablehlo.get_tuple_element %tail[1] :
            (tuple<!stablehlo.token, tensor<4xi32>, tuple<>>) -> tensor<4xi32>
        return %first_out, %payload_out : tensor<2xi32>, tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  std::string original = print(*module);
  unsigned successfulRewrites = 0;
  unsigned declines = 0;
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.nested",
      [&](mlir::stablehlo::CustomCallOp op,
          PatternRewriter &rewriter) -> LogicalResult {
        ++successfulRewrites;
        rewriter.replaceOp(op, op.getOperand(0));
        return success();
      },
      {}, TargetRegistry::AliasSupport::Tensor)));
  ASSERT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.decline",
      [&](mlir::stablehlo::CustomCallOp, PatternRewriter &) -> LogicalResult {
        ++declines;
        return failure();
      })));
  EXPECT_FALSE(run(*module, registry));
  EXPECT_GT(successfulRewrites, 0u);
  EXPECT_GT(declines, 0u);
  EXPECT_EQ(print(*module), original);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
