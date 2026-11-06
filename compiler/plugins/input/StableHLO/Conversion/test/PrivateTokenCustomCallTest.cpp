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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class PrivateTokenCustomCallTest : public ::testing::Test {
protected:
  PrivateTokenCustomCallTest() {
    context.loadDialect<arith::ArithDialect, func::FuncDialect,
                        tensor::TensorDialect,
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

  std::string print(func::FuncOp funcOp) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    funcOp.print(stream);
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

TargetRegistry::CustomCallHandler makeHandler(StringRef callee,
                                              CallbackTrace &trace) {
  return [callee = callee.str(), &trace](mlir::stablehlo::CustomCallOp op,
                                         PatternRewriter &rewriter) {
    trace.push_back(op.getCallTargetName().str());
    ModuleOp module = op->getParentOfType<ModuleOp>();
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
    return success();
  };
}

void registerHandlers(TargetRegistry &registry, CallbackTrace &trace) {
  EXPECT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.first", makeHandler("effects.first", trace))));
  EXPECT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.second", makeHandler("effects.second", trace))));
  EXPECT_TRUE(succeeded(registry.addSynchronousTokenCustomCall(
      "test.effect.fail", makeHandler("effects.fail", trace))));
}

TEST_F(PrivateTokenCustomCallTest,
       PublicTokenEntryRejectsUnsupportedMetadataBeforeCallbacks) {
  for (bool resultDims : {false, true}) {
    auto module = parseModule(resultDims ? R"mlir(
      module {
        func.func private @dims() -> index {
          %n = arith.constant 4 : index
          return %n : index
        }
        func.func public @run(%token: !stablehlo.token,
            %data: tensor<4xi32>) -> tensor<4xi32>
            attributes {iree.abi.result_dims = @dims} {
          %next = "stablehlo.custom_call"(%token) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          return %data : tensor<4xi32>
        }
      }
    )mlir"
                                         : R"mlir(
      module {
        func.func public @run(%token: !stablehlo.token,
            %data: tensor<4xi32>)
            -> (tensor<4xi32> {iree.abi.tied = 0 : i64}) {
          %next = "stablehlo.custom_call"(%token) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.first", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          return %data : tensor<4xi32>
        }
      }
    )mlir");
    ASSERT_TRUE(module);
    const std::string before = print(*module);
    CallbackTrace trace;
    TargetRegistry registry;
    registerHandlers(registry, trace);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&diagnostics](Diagnostic &diag) {
      llvm::raw_string_ostream stream(diagnostics);
      diag.print(stream);
      return success();
    });
    EXPECT_FALSE(run(*module, registry));
    EXPECT_NE(diagnostics.find(
                  resultDims ? "result_dims helpers on public token"
                             : "data result ties must reference retained"),
              std::string::npos);
    EXPECT_TRUE(trace.empty());
    EXPECT_EQ(print(*module), before);
  }
}

TEST_F(PrivateTokenCustomCallTest,
       PublicTokenEntryPreservesDataMetadataAndRemapsTies) {
  auto module = parseModule(R"mlir(
    module {
      func.func public @run(%token: !stablehlo.token,
          %data: tensor<4xi32> {frontend.arg = "data",
                                iree.abi.output = 1 : index})
          -> (!stablehlo.token,
              tensor<4xi32> {iree.abi.tied = 1 : i64,
                             frontend.result = "data"}) {
        %next = "stablehlo.custom_call"(%token) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return %next, %data : !stablehlo.token, tensor<4xi32>
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);
  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto entry = module->lookupSymbol<func::FuncOp>("run");
  ASSERT_TRUE(entry);
  EXPECT_EQ(entry.getResultAttrOfType<IntegerAttr>(1, "iree.abi.tied").getInt(),
            1);
  func::CallOp bodyCall;
  entry.walk([&bodyCall](func::CallOp call) { bodyCall = call; });
  ASSERT_TRUE(bodyCall);
  auto body = module->lookupSymbol<func::FuncOp>(bodyCall.getCallee());
  ASSERT_TRUE(body);
  ASSERT_EQ(body.getNumArguments(), 1u);
  ASSERT_EQ(body.getNumResults(), 1u);
  EXPECT_EQ(body.getArgAttrOfType<StringAttr>(0, "frontend.arg").getValue(),
            "data");
  EXPECT_EQ(
      body.getResultAttrOfType<StringAttr>(0, "frontend.result").getValue(),
      "data");
  EXPECT_EQ(body.getResultAttrOfType<IntegerAttr>(0, "iree.abi.tied").getInt(),
            0);
  EXPECT_EQ(entry.getArgAttrOfType<IntegerAttr>(1, "iree.abi.output").getInt(),
            1);
  EXPECT_EQ(body.getArgAttrOfType<IntegerAttr>(0, "iree.abi.output").getInt(),
            0);
  EXPECT_EQ(trace, (CallbackTrace{"test.effect.first"}));
}

TEST_F(PrivateTokenCustomCallTest,
       ProjectsTokenSlotsAcrossPrivateHelperChainAndPreservesDataABI) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @leaf(
          %prefix: tensor<2xi32> {frontend.arg = "prefix",
                                  iree.abi.output = 2 : index},
          %token: !stablehlo.token,
          %payload: tensor<4xi32> {frontend.arg = "payload"},
          %scale: i32)
          -> (tensor<4xi32> {iree.abi.tied = 2 : i64,
                             frontend.result = "payload"},
              !stablehlo.token,
              tensor<2xi32> {iree.abi.tied = 0 : i64}, i32)
          attributes {no_inline, noinline, frontend.func = "leaf"} {
        %first = "stablehlo.custom_call"(%token) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        func.return %payload, %first, %prefix, %scale
          : tensor<4xi32>, !stablehlo.token, tensor<2xi32>, i32
      }
      func.func private @middle(
          %scale: i32,
          %token: !stablehlo.token,
          %prefix: tensor<2xi32>,
          %payload: tensor<4xi32>)
          -> (tensor<4xi32> {iree.abi.tied = 3 : i64},
              !stablehlo.token,
              i32 {iree.abi.tied = 0 : i64},
              tensor<2xi32> {iree.abi.tied = 2 : i64})
          attributes {no_inline, noinline, frontend.func = "middle"} {
        %data, %next, %prefix_out, %scale_out = func.call @leaf(
            %prefix, %token, %payload, %scale)
            {iree.abi.tied_operands = [2 : index, -1 : index,
                                       0 : index, -1 : index],
             frontend.call = "leaf"}
            : (tensor<2xi32>, !stablehlo.token, tensor<4xi32>, i32) ->
              (tensor<4xi32>, !stablehlo.token, tensor<2xi32>, i32)
        %second = "stablehlo.custom_call"(%next) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.second", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        func.return %data, %second, %scale_out, %prefix_out
          : tensor<4xi32>, !stablehlo.token, i32, tensor<2xi32>
      }
      func.func public @main(%prefix: tensor<2xi32>, %payload: tensor<4xi32>,
                             %scale: i32)
          -> (tensor<4xi32>, tensor<2xi32>, i32) {
        %seed = stablehlo.create_token : !stablehlo.token
        %data, %next, %scale_out, %prefix_out = func.call @middle(
            %scale, %seed, %prefix, %payload)
            {iree.abi.tied_operands = [3 : index, -1 : index,
                                       0 : index, 2 : index],
             frontend.call = "middle"}
            : (i32, !stablehlo.token, tensor<2xi32>, tensor<4xi32>) ->
              (tensor<4xi32>, !stablehlo.token, i32, tensor<2xi32>)
        %done = "stablehlo.custom_call"(%next) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        func.return %data, %prefix_out, %scale_out
          : tensor<4xi32>, tensor<2xi32>, i32
      }
      func.func private @unrelated_token(%token: !stablehlo.token)
          -> !stablehlo.token {
        func.return %token : !stablehlo.token
      }
      module @unrelated_scope {
        func.func private @leaf(%token: !stablehlo.token)
            -> !stablehlo.token {
          func.return %token : !stablehlo.token
        }
      }
    }
  )mlir");
  ASSERT_TRUE(module);
  Builder builder(&context);
  func::CallOp originalLeafCall;
  func::CallOp originalMiddleCall;
  module->walk([&](func::CallOp op) {
    if (op.getCallee() == "leaf") {
      originalLeafCall = op;
    }
    if (op.getCallee() == "middle") {
      originalMiddleCall = op;
    }
  });
  ASSERT_TRUE(originalLeafCall);
  ASSERT_TRUE(originalMiddleCall);
  auto taggedArg = [&](StringRef name) {
    return builder.getDictionaryAttr({builder.getNamedAttr(
        "frontend.call_arg", builder.getStringAttr(name))});
  };
  auto taggedResult = [&](StringRef name) {
    return builder.getDictionaryAttr({builder.getNamedAttr(
        "frontend.call_result", builder.getStringAttr(name))});
  };
  originalLeafCall.setArgAttrsAttr(builder.getArrayAttr(
      {taggedArg("leaf"), builder.getDictionaryAttr({}),
       builder.getDictionaryAttr({}), builder.getDictionaryAttr({})}));
  originalLeafCall.setResAttrsAttr(builder.getArrayAttr(
      {taggedResult("leaf"), builder.getDictionaryAttr({}),
       builder.getDictionaryAttr({}), builder.getDictionaryAttr({})}));
  originalMiddleCall.setArgAttrsAttr(builder.getArrayAttr(
      {taggedArg("middle"), builder.getDictionaryAttr({}),
       builder.getDictionaryAttr({}), builder.getDictionaryAttr({})}));
  originalMiddleCall.setResAttrsAttr(builder.getArrayAttr(
      {taggedResult("middle"), builder.getDictionaryAttr({}),
       builder.getDictionaryAttr({}), builder.getDictionaryAttr({})}));
  auto callArgAttrs = llvm::to_vector(originalLeafCall.getArgAttrsAttr());
  NamedAttrList prefixAttrs(cast<DictionaryAttr>(callArgAttrs[0]));
  prefixAttrs.set("iree.abi.output", builder.getIndexAttr(2));
  callArgAttrs[0] = prefixAttrs.getDictionary(&context);
  originalLeafCall.setArgAttrsAttr(builder.getArrayAttr(callArgAttrs));
  auto callResultAttrs = llvm::to_vector(originalLeafCall.getResAttrsAttr());
  NamedAttrList payloadAttrs(cast<DictionaryAttr>(callResultAttrs[0]));
  payloadAttrs.set("iree.abi.tied", builder.getI64IntegerAttr(2));
  callResultAttrs[0] = payloadAttrs.getDictionary(&context);
  originalLeafCall.setResAttrsAttr(builder.getArrayAttr(callResultAttrs));
  CallbackTrace trace;
  TargetRegistry registry;
  registerHandlers(registry, trace);

  ASSERT_TRUE(run(*module, registry));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(trace.size(), 3u);
  EXPECT_EQ(std::count(trace.begin(), trace.end(), "test.effect.first"), 2);
  EXPECT_EQ(std::count(trace.begin(), trace.end(), "test.effect.second"), 1);
  auto leaf = module->lookupSymbol<func::FuncOp>("leaf");
  auto middle = module->lookupSymbol<func::FuncOp>("middle");
  auto main = module->lookupSymbol<func::FuncOp>("main");
  auto unrelated = module->lookupSymbol<func::FuncOp>("unrelated_token");
  auto unrelatedScope = module->lookupSymbol<ModuleOp>("unrelated_scope");
  ASSERT_TRUE(leaf);
  ASSERT_TRUE(middle);
  ASSERT_TRUE(main);
  ASSERT_TRUE(unrelated);
  ASSERT_TRUE(unrelatedScope);
  auto scopedLeaf = unrelatedScope.lookupSymbol<func::FuncOp>("leaf");
  ASSERT_TRUE(scopedLeaf);
  EXPECT_EQ(leaf.getNumArguments(), 3u);
  EXPECT_EQ(leaf.getNumResults(), 3u);
  EXPECT_EQ(middle.getNumArguments(), 3u);
  EXPECT_EQ(middle.getNumResults(), 3u);
  EXPECT_EQ(main.getNumArguments(), 3u);
  EXPECT_EQ(main.getNumResults(), 3u);
  EXPECT_EQ(unrelated.getNumArguments(), 1u);
  EXPECT_TRUE(
      isa<mlir::stablehlo::TokenType>(unrelated.getFunctionType().getInput(0)));
  EXPECT_EQ(print(leaf).find("stablehlo.token"), std::string::npos);
  EXPECT_EQ(print(middle).find("stablehlo.token"), std::string::npos);
  EXPECT_EQ(print(main).find("stablehlo.token"), std::string::npos);
  EXPECT_NE(print(unrelated).find("stablehlo.token"), std::string::npos);
  EXPECT_EQ(scopedLeaf.getFunctionType().getNumInputs(), 1u);
  EXPECT_TRUE(isa<mlir::stablehlo::TokenType>(
      scopedLeaf.getFunctionType().getInput(0)));
  EXPECT_TRUE(leaf->hasAttr("no_inline"));
  EXPECT_TRUE(middle->hasAttr("no_inline"));
  EXPECT_EQ(leaf->getAttrOfType<StringAttr>("frontend.func").getValue(),
            "leaf");
  EXPECT_EQ(middle->getAttrOfType<StringAttr>("frontend.func").getValue(),
            "middle");
  auto prefixAttr = leaf.getArgAttrOfType<StringAttr>(0, "frontend.arg");
  auto payloadAttr = leaf.getArgAttrOfType<StringAttr>(1, "frontend.arg");
  auto payloadResultAttr =
      leaf.getResultAttrOfType<StringAttr>(0, "frontend.result");
  ASSERT_TRUE(prefixAttr);
  ASSERT_TRUE(payloadAttr);
  ASSERT_TRUE(payloadResultAttr);
  EXPECT_EQ(leaf.getArgAttrOfType<IntegerAttr>(0, "iree.abi.output").getInt(),
            1);
  EXPECT_EQ(prefixAttr.getValue(), "prefix");
  EXPECT_EQ(payloadAttr.getValue(), "payload");
  EXPECT_EQ(payloadResultAttr.getValue(), "payload");
  auto tiedValue = [](func::FuncOp funcOp, unsigned result) {
    auto tie = funcOp.getResultAttrOfType<IntegerAttr>(result, "iree.abi.tied");
    EXPECT_TRUE(tie);
    return tie ? tie.getInt() : int64_t{-2};
  };
  EXPECT_EQ(tiedValue(leaf, 0), 1);
  EXPECT_EQ(tiedValue(leaf, 1), 0);
  EXPECT_EQ(tiedValue(middle, 0), 2);
  EXPECT_EQ(tiedValue(middle, 1), 0);
  EXPECT_EQ(tiedValue(middle, 2), 1);

  func::CallOp leafCall;
  middle.walk([&](func::CallOp op) {
    if (op.getCallee() == "leaf") {
      leafCall = op;
    }
  });
  ASSERT_TRUE(leafCall);
  EXPECT_EQ(leafCall.getNumOperands(), 3u);
  EXPECT_EQ(leafCall.getNumResults(), 3u);
  EXPECT_EQ(leafCall->getAttrOfType<StringAttr>("frontend.call").getValue(),
            "leaf");
  ArrayAttr callTies =
      leafCall->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(callTies);
  EXPECT_EQ(callTies.size(), 3u);
  EXPECT_EQ(cast<IntegerAttr>(callTies[0]).getInt(), 1);
  EXPECT_EQ(cast<IntegerAttr>(callTies[1]).getInt(), 0);
  EXPECT_EQ(cast<IntegerAttr>(callTies[2]).getInt(), -1);
  ASSERT_TRUE(leafCall.getArgAttrsAttr());
  ASSERT_EQ(leafCall.getArgAttrsAttr().size(), 3u);
  EXPECT_EQ(cast<DictionaryAttr>(leafCall.getArgAttrsAttr()[0])
                .getAs<StringAttr>("frontend.call_arg")
                .getValue(),
            "leaf");
  EXPECT_EQ(cast<DictionaryAttr>(leafCall.getArgAttrsAttr()[0])
                .getAs<IntegerAttr>("iree.abi.output")
                .getInt(),
            1);
  ASSERT_TRUE(leafCall.getResAttrsAttr());
  ASSERT_EQ(leafCall.getResAttrsAttr().size(), 3u);
  EXPECT_EQ(cast<DictionaryAttr>(leafCall.getResAttrsAttr()[0])
                .getAs<StringAttr>("frontend.call_result")
                .getValue(),
            "leaf");

  EXPECT_EQ(cast<DictionaryAttr>(leafCall.getResAttrsAttr()[0])
                .getAs<IntegerAttr>("iree.abi.tied")
                .getInt(),
            1);

  func::CallOp middleCall;
  main.walk([&](func::CallOp op) {
    if (op.getCallee() == "middle") {
      middleCall = op;
    }
  });
  ASSERT_TRUE(middleCall);
  auto middleTies =
      middleCall->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  ASSERT_TRUE(middleTies);
  ASSERT_EQ(middleTies.size(), 3u);
  EXPECT_EQ(cast<IntegerAttr>(middleTies[0]).getInt(), 2);
  EXPECT_EQ(cast<IntegerAttr>(middleTies[1]).getInt(), 0);
  EXPECT_EQ(cast<IntegerAttr>(middleTies[2]).getInt(), 1);
  ASSERT_TRUE(middleCall.getArgAttrsAttr());
  ASSERT_EQ(middleCall.getArgAttrsAttr().size(), 3u);
  EXPECT_EQ(cast<DictionaryAttr>(middleCall.getArgAttrsAttr()[0])
                .getAs<StringAttr>("frontend.call_arg")
                .getValue(),
            "middle");

  auto calleesIn = [](func::FuncOp funcOp) {
    std::vector<std::string> callees;
    funcOp.walk(
        [&](func::CallOp op) { callees.push_back(op.getCallee().str()); });
    return callees;
  };
  EXPECT_EQ(calleesIn(leaf), (std::vector<std::string>{"effects.first"}));
  EXPECT_EQ(calleesIn(middle),
            (std::vector<std::string>{"leaf", "effects.second"}));
  EXPECT_EQ(calleesIn(main),
            (std::vector<std::string>{"middle", "effects.first"}));
}

TEST_F(PrivateTokenCustomCallTest,
       RejectsAttributesOnRemovedTokenArgumentBeforeMutation) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @helper(
          %token: !stablehlo.token {frontend.token = "unsupported"},
          %data: tensor<4xi32>)
          -> (tensor<4xi32>,
              !stablehlo.token {frontend.token_result = "unsupported"}) {
        %done = "stablehlo.custom_call"(%token) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        func.return %data, %done : tensor<4xi32>, !stablehlo.token
      }
      func.func public @main(%data: tensor<4xi32>) -> tensor<4xi32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %data_result, %token_result = func.call @helper(%seed, %data)
            : (!stablehlo.token, tensor<4xi32>) ->
              (tensor<4xi32>, !stablehlo.token)
        func.return %data_result : tensor<4xi32>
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

TEST_F(PrivateTokenCustomCallTest,
       RejectsDataResultTiedToRemovedTokenArgumentBeforeMutation) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @helper(%token: !stablehlo.token)
          -> (tensor<4xi32> {iree.abi.tied = 0 : i64},
              !stablehlo.token) {
        %done = "stablehlo.custom_call"(%token) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        %data = stablehlo.constant dense<0> : tensor<4xi32>
        func.return %data, %done : tensor<4xi32>, !stablehlo.token
      }
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %data, %token = func.call @helper(%seed)
            : (!stablehlo.token) -> (tensor<4xi32>, !stablehlo.token)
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

TEST_F(PrivateTokenCustomCallTest,
       RejectsRecursiveTokenHelperCycleBeforeMutation) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @first(%token: !stablehlo.token)
          -> !stablehlo.token attributes {no_inline} {
        %next = func.call @second(%token)
            : (!stablehlo.token) -> !stablehlo.token
        return %next : !stablehlo.token
      }
      func.func private @second(%token: !stablehlo.token)
          -> !stablehlo.token attributes {no_inline} {
        %next = func.call @first(%token)
            : (!stablehlo.token) -> !stablehlo.token
        return %next : !stablehlo.token
      }
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %recursive = func.call @first(%seed)
            : (!stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%recursive) {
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

TEST_F(PrivateTokenCustomCallTest,
       RejectsResultDimsOnFunctionWithProjectedTokenSlots) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @helper(%token: !stablehlo.token,
                                %input: tensor<?xi32>)
          -> (tensor<?xi32>, !stablehlo.token)
          attributes {iree.abi.result_dims = @calculate_dims} {
        %done = "stablehlo.custom_call"(%token) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.first", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        func.return %input, %done : tensor<?xi32>, !stablehlo.token
      }
      func.func private @calculate_dims(%input: tensor<?xi32>) -> index {
        %zero = arith.constant 0 : index
        %dim = tensor.dim %input, %zero : tensor<?xi32>
        return %dim : index
      }
      func.func public @main(%input: tensor<?xi32>) -> tensor<?xi32> {
        %seed = stablehlo.create_token : !stablehlo.token
        %result, %token = func.call @helper(%seed, %input)
            : (!stablehlo.token, tensor<?xi32>) ->
              (tensor<?xi32>, !stablehlo.token)
        return %result : tensor<?xi32>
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

TEST_F(PrivateTokenCustomCallTest,
       RejectsExternalTokenFunctionBoundaryBeforeMutation) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @external(%token: !stablehlo.token)
          -> !stablehlo.token
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %external_result = func.call @external(%seed)
            : (!stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%external_result) {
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

TEST_F(PrivateTokenCustomCallTest,
       RejectsAddressTakenTokenFunctionBeforeMutation) {
  auto module = parseModule(R"mlir(
    module {
      func.func private @helper(%token: !stablehlo.token)
          -> !stablehlo.token {
        return %token : !stablehlo.token
      }
      func.func public @main() {
        %seed = stablehlo.create_token : !stablehlo.token
        %callee = func.constant @helper :
            (!stablehlo.token) -> !stablehlo.token
        %indirect = func.call_indirect %callee(%seed)
            : (!stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%indirect) {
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

} // namespace
} // namespace mlir::iree_compiler::stablehlo
