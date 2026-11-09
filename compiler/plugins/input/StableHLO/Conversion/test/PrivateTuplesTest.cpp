// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"

#include <gtest/gtest.h>
#include <tuple>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

TEST(PrivateTuplesTest, ExpandsExactTreeTupleTies) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(
          %flat: tensor<2xi32> {frontend.arg = "kept"},
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>,
          %suffix: tensor<2xi32>)
          -> (tensor<2xi32> {frontend.result = "kept", iree.abi.tied = 2 : i64},
              tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
                {iree.abi.tied = 1 : i64}, tensor<1xi1>)
          attributes {frontend.func = "kept"} {
        %scratch = stablehlo.custom_call @test.alias(%flat) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false
        } : (tensor<2xi32>) -> tensor<2xi32>
        %untied = stablehlo.constant dense<false> : tensor<1xi1>
        func.return %suffix, %input, %untied : tensor<2xi32>,
          tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>, tensor<1xi1>
      }
      func.func private @caller(
          %flat: tensor<2xi32>,
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>,
          %suffix: tensor<2xi32>)
          -> (tensor<2xi32> {iree.abi.tied = 2 : i64},
              tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
                {iree.abi.tied = 1 : i64}, tensor<1xi1>) {
        %flat_result, %tuple_result, %untied = func.call @helper(%flat, %input, %suffix)
            {iree.abi.tied_operands = [2 : index, 1 : index, -1 : index],
             frontend.call = "kept"}
            : (tensor<2xi32>,
               tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>,
               tensor<2xi32>) ->
              (tensor<2xi32>,
               tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>,
               tensor<1xi1>)
        func.return %flat_result, %tuple_result, %untied : tensor<2xi32>,
          tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>, tensor<1xi1>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  func::CallOp originalCall;
  module->walk([&](func::CallOp op) { originalCall = op; });
  ASSERT_TRUE(originalCall);
  Builder builder(&context);
  auto argAttrs = builder.getArrayAttr(
      {builder.getDictionaryAttr({builder.getNamedAttr(
           "frontend.call_arg", builder.getStringAttr("kept"))}),
       builder.getDictionaryAttr({}), builder.getDictionaryAttr({})});
  auto resultAttrs = builder.getArrayAttr(
      {builder.getDictionaryAttr({builder.getNamedAttr(
           "frontend.call_result", builder.getStringAttr("kept"))}),
       builder.getDictionaryAttr({}), builder.getDictionaryAttr({})});
  originalCall.setArgAttrsAttr(argAttrs);
  originalCall.setResAttrsAttr(resultAttrs);
  originalCall->setAttr("frontend.call", builder.getStringAttr("kept"));
  std::string targetName = "test.alias";
  ASSERT_TRUE(succeeded(normalizeStableHLOPrivateTuples(
      *module, llvm::ArrayRef<std::string>(targetName))));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  auto caller = module->lookupSymbol<func::FuncOp>("caller");
  ASSERT_TRUE(helper);
  ASSERT_TRUE(caller);
  for (func::FuncOp funcOp : {helper, caller}) {
    EXPECT_EQ(funcOp.getNumArguments(), 5u);
    EXPECT_EQ(funcOp.getNumResults(), 5u);
    auto flatTie = funcOp.getResultAttrOfType<IntegerAttr>(0, "iree.abi.tied");
    ASSERT_TRUE(flatTie);
    EXPECT_EQ(flatTie.getInt(), 4);
    for (unsigned i = 1; i < 4; ++i) {
      auto tie = funcOp.getResultAttrOfType<IntegerAttr>(i, "iree.abi.tied");
      ASSERT_TRUE(tie);
      EXPECT_EQ(tie.getInt(), i);
    }
  }
  EXPECT_EQ(
      helper.getResultAttrOfType<StringAttr>(0, "frontend.result").getValue(),
      "kept");
  EXPECT_EQ(helper->getAttrOfType<StringAttr>("frontend.func").getValue(),
            "kept");
  EXPECT_EQ(helper.getArgAttrOfType<StringAttr>(0, "frontend.arg").getValue(),
            "kept");

  func::CallOp call;
  caller.walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  ASSERT_EQ(call.getNumOperands(), 5u);
  ASSERT_EQ(call.getNumResults(), 5u);
  ASSERT_TRUE(call.getArgAttrsAttr());
  ASSERT_EQ(call.getArgAttrsAttr().size(), 5u);
  EXPECT_EQ(cast<DictionaryAttr>(call.getArgAttrsAttr()[0])
                .getAs<StringAttr>("frontend.call_arg")
                .getValue(),
            "kept");
  EXPECT_TRUE(cast<DictionaryAttr>(call.getArgAttrsAttr()[1]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(call.getArgAttrsAttr()[2]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(call.getArgAttrsAttr()[3]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(call.getArgAttrsAttr()[4]).empty());
  ASSERT_TRUE(call.getResAttrsAttr());
  ASSERT_EQ(call.getResAttrsAttr().size(), 5u);
  EXPECT_EQ(cast<DictionaryAttr>(call.getResAttrsAttr()[0])
                .getAs<StringAttr>("frontend.call_result")
                .getValue(),
            "kept");
  EXPECT_TRUE(cast<DictionaryAttr>(call.getResAttrsAttr()[1]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(call.getResAttrsAttr()[2]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(call.getResAttrsAttr()[3]).empty());
  EXPECT_TRUE(cast<DictionaryAttr>(call.getResAttrsAttr()[4]).empty());
  EXPECT_EQ(call->getAttrOfType<StringAttr>("frontend.call").getValue(),
            "kept");
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 5u);
  EXPECT_EQ(cast<IntegerAttr>(ties[0]).getInt(), 4);
  EXPECT_EQ(cast<IntegerAttr>(ties[1]).getInt(), 1);
  EXPECT_EQ(cast<IntegerAttr>(ties[2]).getInt(), 2);
  EXPECT_EQ(cast<IntegerAttr>(ties[3]).getInt(), 3);
  EXPECT_EQ(cast<IntegerAttr>(ties[4]).getInt(), -1);
}

TEST(PrivateTuplesTest, RejectsTupleTieMetadataWithoutMutation) {
  for (StringRef tupleAttrs :
       {StringRef("iree.abi.tied = 0 : i64"),
        StringRef("frontend.result = \"unsupported\"")}) {
    DialectRegistry dialects;
    MLIRContext context(dialects);
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
    std::string source = R"mlir(
      module {
        func.func private @helper(
            %input: tuple<tensor<4xi32>, tensor<2xi32>>)
            -> (tuple<tensor<4xi32>, tensor<3xi32>> {)mlir";
    source += tupleAttrs.str();
    source += R"mlir(}) {
          %zero = stablehlo.constant dense<0> : tensor<3xi32>
          %scratch = stablehlo.custom_call @test.alias(%zero) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = false
          } : (tensor<3xi32>) -> tensor<3xi32>
          %first = stablehlo.get_tuple_element %input[0]
              : (tuple<tensor<4xi32>, tensor<2xi32>>) -> tensor<4xi32>
          %result = stablehlo.tuple %first, %scratch
              : tuple<tensor<4xi32>, tensor<3xi32>>
          func.return %result : tuple<tensor<4xi32>, tensor<3xi32>>
        }
      }
    )mlir";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    auto helper = module->lookupSymbol<func::FuncOp>("helper");
    ASSERT_TRUE(helper);
    FunctionType originalType = helper.getFunctionType();
    std::string targetName = "test.alias";
    EXPECT_FALSE(succeeded(normalizeStableHLOPrivateTuples(
        *module, llvm::ArrayRef<std::string>(targetName))));
    EXPECT_EQ(helper.getFunctionType(), originalType);
    unsigned customCallCount = 0;
    module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
    EXPECT_EQ(customCallCount, 1u);
  }
}

TEST(PrivateTuplesTest, RejectsConflictingTupleCallTiesWithoutMutation) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(%input: tuple<tensor<4xi32>, tensor<2xi32>>)
          -> (tuple<tensor<4xi32>, tensor<2xi32>> {iree.abi.tied = 0 : i64}) {
        %zero = stablehlo.constant dense<0> : tensor<1xi32>
        %scratch = stablehlo.custom_call @test.alias(%zero) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false
        } : (tensor<1xi32>) -> tensor<1xi32>
        func.return %input : tuple<tensor<4xi32>, tensor<2xi32>>
      }
      func.func private @caller(%input: tuple<tensor<4xi32>, tensor<2xi32>>)
          -> tuple<tensor<4xi32>, tensor<2xi32>> {
        %result = func.call @helper(%input)
            {iree.abi.tied_operands = [-1 : index]}
            : (tuple<tensor<4xi32>, tensor<2xi32>>) ->
              tuple<tensor<4xi32>, tensor<2xi32>>
        func.return %result : tuple<tensor<4xi32>, tensor<2xi32>>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  auto caller = module->lookupSymbol<func::FuncOp>("caller");
  ASSERT_TRUE(helper);
  ASSERT_TRUE(caller);
  FunctionType helperType = helper.getFunctionType();
  FunctionType callerType = caller.getFunctionType();
  std::string targetName = "test.alias";
  EXPECT_FALSE(succeeded(normalizeStableHLOPrivateTuples(
      *module, llvm::ArrayRef<std::string>(targetName))));
  EXPECT_EQ(helper.getFunctionType(), helperType);
  EXPECT_EQ(caller.getFunctionType(), callerType);
  func::CallOp call;
  caller.walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(ties);
  ASSERT_EQ(ties.size(), 1u);
  EXPECT_EQ(cast<IntegerAttr>(ties[0]).getInt(), -1);
  unsigned customCallCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  EXPECT_EQ(customCallCount, 1u);
}

TEST(PrivateTuplesTest, NormalizesStreamableResultDimsTupleDependency) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @calculate_dims(
          %prefix: tensor<2xi32>,
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
          -> (index, index) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        func.return %zero, %one : index, index
      }
      func.func private @calculate_dims_user(
          %prefix: tensor<2xi32>,
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
          -> index {
        %first, %second = func.call @calculate_dims(%prefix, %input)
            : (tensor<2xi32>,
               tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>) ->
              (index, index)
        func.return %first : index
      }
      func.func private @streamed(
          %prefix: tensor<2xi32>,
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
          -> (tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
                {iree.abi.tied = 1 : i64})
          attributes {iree.abi.streamable, iree.abi.result_dims = @calculate_dims}
      func.func private @entry(
          %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xi32>,
          %c: tensor<4xi8>, %input: tensor<1xi32>) -> tensor<1xi32> {
        %inner = stablehlo.tuple %b, %c
            : tuple<tensor<2x?xi32>, tensor<4xi8>>
        %tuple = stablehlo.tuple %a, %inner
            : tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
        %result = func.call @streamed(%prefix, %tuple)
            : (tensor<2xi32>,
               tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>) ->
              tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
        %custom = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false
        } : (tensor<1xi32>) -> tensor<1xi32>
        func.return %custom : tensor<1xi32>
      }
      func.func private @unrelated(
          %input: tuple<tensor<4xi32>, tensor<2xi32>>)
          -> tuple<tensor<4xi32>, tensor<2xi32>>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto streamed = module->lookupSymbol<func::FuncOp>("streamed");
  auto calculateDims = module->lookupSymbol<func::FuncOp>("calculate_dims");
  auto calculateDimsUser =
      module->lookupSymbol<func::FuncOp>("calculate_dims_user");
  auto unrelated = module->lookupSymbol<func::FuncOp>("unrelated");
  ASSERT_TRUE(streamed);
  ASSERT_TRUE(calculateDims);
  ASSERT_TRUE(calculateDimsUser);
  ASSERT_TRUE(unrelated);
  std::string targetName = "test.alias";
  auto entry = module->lookupSymbol<func::FuncOp>("entry");
  ASSERT_TRUE(entry);
  ASSERT_TRUE(succeeded(normalizeStableHLOPrivateTuples(
      *module, llvm::ArrayRef<std::string>(targetName))));
  ASSERT_TRUE(succeeded(verify(*module)));

  ASSERT_TRUE(streamed.isExternal());
  ASSERT_EQ(streamed.getNumArguments(), 4u);
  ASSERT_EQ(streamed.getNumResults(), 3u);
  EXPECT_TRUE(streamed->hasAttr("iree.abi.streamable"));
  auto dimsRef = streamed->getAttrOfType<SymbolRefAttr>("iree.abi.result_dims");
  ASSERT_TRUE(dimsRef);
  EXPECT_EQ(dimsRef.getRootReference().getValue(), "calculate_dims");
  for (unsigned i = 0; i < 3; ++i) {
    auto tied = streamed.getResultAttrOfType<IntegerAttr>(i, "iree.abi.tied");
    ASSERT_TRUE(tied);
    EXPECT_EQ(tied.getInt(), i + 1);
  }
  EXPECT_EQ(calculateDims.getNumArguments(), 4u);
  EXPECT_EQ(calculateDims.getNumResults(), 2u);
  EXPECT_EQ(calculateDims.getResultTypes()[0], IndexType::get(&context));
  EXPECT_EQ(calculateDims.getResultTypes()[1], IndexType::get(&context));
  EXPECT_EQ(calculateDimsUser.getNumArguments(), 4u);
  func::CallOp dimsCall;
  calculateDimsUser.walk([&](func::CallOp call) { dimsCall = call; });
  ASSERT_TRUE(dimsCall);
  EXPECT_EQ(dimsCall.getNumOperands(), 4u);
  EXPECT_FALSE(dimsCall->hasAttr("iree.abi.tied_operands"));
  EXPECT_TRUE(isa<TupleType>(unrelated.getFunctionType().getInput(0)));
  EXPECT_TRUE(isa<TupleType>(unrelated.getFunctionType().getResult(0)));

  func::CallOp streamedCall;
  entry.walk([&](func::CallOp call) { streamedCall = call; });
  ASSERT_TRUE(streamedCall);
  auto streamedTies =
      streamedCall->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(streamedTies);
  ASSERT_EQ(streamedTies.size(), 3u);
  EXPECT_EQ(cast<IntegerAttr>(streamedTies[0]).getInt(), 1);
  EXPECT_EQ(cast<IntegerAttr>(streamedTies[1]).getInt(), 2);
  EXPECT_EQ(cast<IntegerAttr>(streamedTies[2]).getInt(), 3);
}

TEST(PrivateTuplesTest, NormalizesNestedResultDimsSymbolReference) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @calculate_dims(
          %prefix: tensor<2xi32>,
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
          -> (index, index) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        func.return %zero, %one : index, index
      }
      module @inner {
        func.func nested @calculate_dims(
            %prefix: tensor<2xi32>,
            %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
            -> (index, index) {
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          func.return %zero, %one : index, index
        }
      }
      func.func private @streamed(
          %prefix: tensor<2xi32>,
          %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
          -> (tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
                {iree.abi.tied = 1 : i64})
          attributes {iree.abi.streamable,
                      iree.abi.result_dims = @inner::@calculate_dims}
      func.func private @entry(
          %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xi32>,
          %c: tensor<4xi8>, %input: tensor<1xi32>) -> tensor<1xi32> {
        %inner = stablehlo.tuple %b, %c
            : tuple<tensor<2x?xi32>, tensor<4xi8>>
        %tuple = stablehlo.tuple %a, %inner
            : tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
        %result = func.call @streamed(%prefix, %tuple)
            : (tensor<2xi32>,
               tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>) ->
              tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
        %custom = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false
        } : (tensor<1xi32>) -> tensor<1xi32>
        func.return %custom : tensor<1xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  OwningOpRef<ModuleOp> privateModule = cast<ModuleOp>(module->clone());
  auto privateInner = privateModule->lookupSymbol<ModuleOp>("inner");
  ASSERT_TRUE(privateInner);
  auto privateHelper =
      privateInner.lookupSymbol<func::FuncOp>("calculate_dims");
  ASSERT_TRUE(privateHelper);
  privateHelper.setSymVisibilityAttr(StringAttr::get(&context, "private"));
  std::string targetName = "test.alias";
  EXPECT_FALSE(succeeded(normalizeStableHLOPrivateTuples(
      *privateModule, llvm::ArrayRef<std::string>(targetName))));
  auto inaccessibleTarget =
      privateModule->lookupSymbol<func::FuncOp>("streamed");
  ASSERT_TRUE(inaccessibleTarget);
  EXPECT_TRUE(isa<TupleType>(inaccessibleTarget.getFunctionType().getInput(1)));

  ASSERT_TRUE(succeeded(normalizeStableHLOPrivateTuples(
      *module, llvm::ArrayRef<std::string>(targetName))));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto streamed = module->lookupSymbol<func::FuncOp>("streamed");
  ASSERT_TRUE(streamed);
  ASSERT_TRUE(streamed.isExternal());
  EXPECT_EQ(streamed.getNumArguments(), 4u);
  EXPECT_EQ(streamed.getNumResults(), 3u);
  auto dimsRef = streamed->getAttrOfType<SymbolRefAttr>("iree.abi.result_dims");
  ASSERT_TRUE(dimsRef);
  EXPECT_EQ(dimsRef.getRootReference().getValue(), "inner");
  ASSERT_EQ(dimsRef.getNestedReferences().size(), 1u);
  EXPECT_EQ(dimsRef.getNestedReferences()[0].getValue(), "calculate_dims");

  auto inner = module->lookupSymbol<ModuleOp>("inner");
  ASSERT_TRUE(inner);
  auto calculateDims = inner.lookupSymbol<func::FuncOp>("calculate_dims");
  ASSERT_TRUE(calculateDims);
  EXPECT_EQ(calculateDims.getNumArguments(), 4u);
  EXPECT_EQ(calculateDims.getNumResults(), 2u);
  auto decoy = module->lookupSymbol<func::FuncOp>("calculate_dims");
  ASSERT_TRUE(decoy);
  EXPECT_EQ(decoy.getNumArguments(), 2u);
}

TEST(PrivateTuplesTest, RejectsInvalidResultDimsDependencyWithoutMutation) {
  for (auto [helperArgs, helperResults, helperReturn, resultAttrs] :
       {std::make_tuple("%prefix: tensor<2xi32>, %input: tensor<?xf32>",
                        "index, index", "%zero, %one : index, index",
                        "iree.abi.tied = 1 : i64"),
        std::make_tuple("%prefix: tensor<2xi32>, %input: tuple<tensor<?xf32>, "
                        "tuple<tensor<2x?xi32>, tensor<4xi8>>>",
                        "index", "%zero : index", "iree.abi.tied = 1 : i64"),
        std::make_tuple("%prefix: tensor<2xi32>, %input: tuple<tensor<?xf32>, "
                        "tuple<tensor<2x?xi32>, tensor<4xi8>>>",
                        "index, index", "%zero, %one : index, index",
                        "frontend.result = \"unsupported\"")}) {
    DialectRegistry dialects;
    MLIRContext context(dialects);
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        mlir::stablehlo::StablehloDialect>();
    std::string source = R"mlir(
      module {
        func.func private @calculate_dims(HELPER_ARGS) -> (HELPER_RESULTS) {
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          func.return HELPER_RETURN
        }
        func.func private @streamed(
            %prefix: tensor<2xi32>,
            %input: tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>)
            -> (tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
                  {RESULT_ATTRS})
            attributes {iree.abi.streamable,
                        iree.abi.result_dims = @calculate_dims}
        func.func private @entry(
            %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xi32>,
            %c: tensor<4xi8>, %input: tensor<1xi32>) -> tensor<1xi32> {
          %inner = stablehlo.tuple %b, %c
              : tuple<tensor<2x?xi32>, tensor<4xi8>>
          %tuple = stablehlo.tuple %a, %inner
              : tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
          %result = func.call @streamed(%prefix, %tuple)
              : (tensor<2xi32>,
                 tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>) ->
                tuple<tensor<?xf32>, tuple<tensor<2x?xi32>, tensor<4xi8>>>
          %custom = stablehlo.custom_call @test.alias(%input) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = false
          } : (tensor<1xi32>) -> tensor<1xi32>
          func.return %custom : tensor<1xi32>
        }
      }
    )mlir";
    auto replaceOnce = [&](StringRef key, StringRef value) {
      size_t offset = source.find(key.str());
      EXPECT_NE(offset, std::string::npos);
      if (offset != std::string::npos) {
        source.replace(offset, key.size(), value.str());
      }
    };
    replaceOnce("HELPER_ARGS", helperArgs);
    replaceOnce("HELPER_RESULTS", helperResults);
    replaceOnce("HELPER_RETURN", helperReturn);
    replaceOnce("RESULT_ATTRS", resultAttrs);
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    auto streamed = module->lookupSymbol<func::FuncOp>("streamed");
    auto calculateDims = module->lookupSymbol<func::FuncOp>("calculate_dims");
    ASSERT_TRUE(streamed);
    ASSERT_TRUE(calculateDims);
    auto entry = module->lookupSymbol<func::FuncOp>("entry");
    ASSERT_TRUE(entry);
    func::CallOp call;
    entry.walk([&](func::CallOp op) { call = op; });
    ASSERT_TRUE(call);
    Builder builder(&context);
    call->setAttr("iree.abi.tied_operands",
                  builder.getArrayAttr({builder.getIndexAttr(1)}));
    FunctionType originalStreamedType = streamed.getFunctionType();
    FunctionType originalDimsType = calculateDims.getFunctionType();
    std::string targetName = "test.alias";
    EXPECT_FALSE(succeeded(normalizeStableHLOPrivateTuples(
        *module, llvm::ArrayRef<std::string>(targetName))));
    EXPECT_EQ(streamed.getFunctionType(), originalStreamedType);
    EXPECT_EQ(calculateDims.getFunctionType(), originalDimsType);
    EXPECT_TRUE(isa<TupleType>(streamed.getFunctionType().getInput(1)));
  }
}

TEST(PrivateTuplesTest, RejectsMalformedCallTieBeforeTupleMutation) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @streamed(
          %input: tuple<tensor<4xi32>, tensor<2xi32>>)
          -> (tuple<tensor<4xi32>, tensor<2xi32>> {iree.abi.tied = 0 : i64})
          attributes {iree.abi.streamable}
      func.func private @entry(%a: tensor<4xi32>, %b: tensor<2xi32>,
                               %input: tensor<1xi32>) -> tensor<1xi32> {
        %tuple = stablehlo.tuple %a, %b
            : tuple<tensor<4xi32>, tensor<2xi32>>
        %result = func.call @streamed(%tuple) {iree.abi.tied_operands = "bad"}
            : (tuple<tensor<4xi32>, tensor<2xi32>>) ->
              tuple<tensor<4xi32>, tensor<2xi32>>
        %custom = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false
        } : (tensor<1xi32>) -> tensor<1xi32>
        func.return %custom : tensor<1xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto streamed = module->lookupSymbol<func::FuncOp>("streamed");
  auto entry = module->lookupSymbol<func::FuncOp>("entry");
  ASSERT_TRUE(streamed);
  ASSERT_TRUE(entry);
  FunctionType originalType = streamed.getFunctionType();
  std::string targetName = "test.alias";
  EXPECT_FALSE(succeeded(normalizeStableHLOPrivateTuples(
      *module, llvm::ArrayRef<std::string>(targetName))));
  EXPECT_EQ(streamed.getFunctionType(), originalType);
  func::CallOp call;
  entry.walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  EXPECT_TRUE(isa<TupleType>(call.getOperand(0).getType()));
  EXPECT_EQ(call->getAttr("iree.abi.tied_operands"),
            StringAttr::get(&context, "bad"));
}

TEST(PrivateTuplesTest, PrivateTupleNormalizationSkipsUnrelatedModules) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @tuple_api(%arg: tuple<tensor<2xi32>>) -> tuple<tensor<2xi32>> {
        return %arg : tuple<tensor<2xi32>>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  FunctionType before =
      module->lookupSymbol<func::FuncOp>("tuple_api").getFunctionType();

  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));
  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(registry));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("tuple_api").getFunctionType(),
            before);
}

TEST(PrivateTuplesTest, PrivateTupleNormalizationRejectsExpandedAttributes) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(
          %input: tuple<tensor<4xi32>, tensor<4xi32>> {test.tag = "input"})
          -> tuple<tensor<4xi32>, tensor<4xi32>> {
        %updated = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [0], operand_index = 0,
            operand_tuple_indices = [0]>]
        } : (tuple<tensor<4xi32>, tensor<4xi32>>) ->
            tuple<tensor<4xi32>, tensor<4xi32>>
        return %updated : tuple<tensor<4xi32>, tensor<4xi32>>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));

  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(registry));
  EXPECT_TRUE(failed(manager.run(*module)));
  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(helper);
  EXPECT_TRUE(isa<TupleType>(helper.getFunctionType().getInput(0)));
  EXPECT_FALSE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
}

TEST(PrivateTuplesTest, PrivateTupleNormalizationResolvesNestedSymbols) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(%input: tuple<tensor<4xi32>>)
          -> tuple<tensor<4xi32>> attributes {no_inline} {
        return %input : tuple<tensor<4xi32>>
      }
      module @inner {
        func.func private @helper(%input: tuple<tensor<4xi32>>)
            -> tuple<tensor<4xi32>> {
          %updated = stablehlo.custom_call @test.alias(%input) {
            api_version = 4 : i32, backend_config = {},
            has_side_effect = false,
            output_operand_aliases = [#stablehlo.output_operand_alias<
              output_tuple_indices = [0], operand_index = 0,
              operand_tuple_indices = [0]>]
          } : (tuple<tensor<4xi32>>) -> tuple<tensor<4xi32>>
          return %updated : tuple<tensor<4xi32>>
        }
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetRegistry registry;
  ASSERT_TRUE(succeeded(registry.addPureStreamableCustomCall(
      "test.alias", "native_alias.write")));

  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(registry));
  ASSERT_TRUE(succeeded(manager.run(*module)));
  auto outerHelper = module->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(outerHelper);
  EXPECT_EQ(outerHelper.getFunctionType().getNumInputs(), 1);
  EXPECT_TRUE(isa<TupleType>(outerHelper.getFunctionType().getInput(0)));
  EXPECT_TRUE(outerHelper->hasAttr("no_inline"));
  auto innerModule = module->lookupSymbol<ModuleOp>("inner");
  ASSERT_TRUE(innerModule);
  auto innerHelper = innerModule.lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(innerHelper);
  EXPECT_EQ(innerHelper.getFunctionType().getNumInputs(), 1);
  EXPECT_EQ(innerHelper.getFunctionType().getInput(0),
            RankedTensorType::get({4}, IntegerType::get(&context, 32)));
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
