// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/CompositePlacement.h"
#include "compiler/plugins/input/StableHLO/Conversion/CustomCallAndCompositePreprocessing.h"
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOCustomCallMetadata.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "compiler/plugins/input/StableHLO/Conversion/test/TestCustomCallHandlers.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/HAL/Target/TargetDevice.h"
#include "iree/compiler/Dialect/HAL/Target/TargetRegistry.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "iree/compiler/InputConversion/Common/Passes.h"
#include "iree/compiler/Pipelines/Pipelines.h"
#include "iree/compiler/PluginAPI/Client.h"
#include "iree/compiler/PluginAPI/PluginManager.h"

#include <gtest/gtest.h>
#include <atomic>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/transforms/Passes.h"

namespace mlir::iree_compiler::stablehlo {
namespace {
using test::makeEffectfulScalarHandler;

static TargetRegistry::CustomCallHandler
makeEffectfulTensorCompletionHandler(std::string callee,
                                     bool tiedAlias = false) {
  return [callee = std::move(callee),
          tiedAlias](mlir::stablehlo::CustomCallOp op,
                     PatternRewriter &rewriter) -> LogicalResult {
    auto fail = [&](StringRef message) {
      return rewriter.notifyMatchFailure(op, message);
    };
    auto aliases = op.getOutputOperandAliases();
    auto alias =
        aliases.size() == 1
            ? dyn_cast<mlir::stablehlo::OutputOperandAliasAttr>(aliases[0])
            : mlir::stablehlo::OutputOperandAliasAttr{};
    bool validAliases = tiedAlias
                            ? alias && alias.getOutputTupleIndices().empty() &&
                                  alias.getOperandIndex() == 0 &&
                                  alias.getOperandTupleIndices().empty()
                            : aliases.empty();
    if (!op.getHasSideEffect() || !hasEmptyCustomCallMetadata(op) ||
        !validAliases) {
      return fail("unsupported effectful tensor custom-call metadata");
    }
    auto tensorType = RankedTensorType::get({4}, rewriter.getI32Type());
    if (op.getNumOperands() != 1 || op.getOperand(0).getType() != tensorType ||
        op.getNumResults() != 1 || op.getResult(0).getType() != tensorType) {
      return fail("expected tensor<4xi32> input and result");
    }

    FunctionType functionType =
        rewriter.getFunctionType({tensorType}, {tensorType});
    if (failed(
            test::ensureCoarseFenceImport(op, rewriter, callee, functionType,
                                          ArrayRef<int64_t>{tiedAlias ? 0 : -1},
                                          /*awaitCompletion=*/true))) {
      return failure();
    }
    auto call = func::CallOp::create(rewriter, op.getLoc(), callee,
                                     TypeRange{tensorType}, op.getInputs());
    rewriter.replaceOp(op, call.getResults());
    return success();
  };
}

static TargetRegistry::CustomCallHandler makeEffectfulTupleTensorAliasHandler(
    std::string callee, std::shared_ptr<std::atomic<unsigned>> callbackCount) {
  return [callee = std::move(callee), callbackCount = std::move(callbackCount)](
             mlir::stablehlo::CustomCallOp op,
             PatternRewriter &rewriter) -> LogicalResult {
    auto fail = [&](StringRef message) {
      return rewriter.notifyMatchFailure(op, message);
    };
    auto aliases = op.getOutputOperandAliases();
    auto alias =
        aliases.size() == 1
            ? dyn_cast<mlir::stablehlo::OutputOperandAliasAttr>(aliases[0])
            : mlir::stablehlo::OutputOperandAliasAttr{};
    if (!op.getHasSideEffect() || !hasEmptyCustomCallMetadata(op) ||
        op.getNumOperands() != 1 || op.getNumResults() != 1 || !alias ||
        alias.getOutputTupleIndices() != ArrayRef<int64_t>({1, 0}) ||
        alias.getOperandIndex() != 0 ||
        alias.getOperandTupleIndices() != ArrayRef<int64_t>({1, 0})) {
      return fail("unsupported effectful tuple tensor alias metadata");
    }

    auto i32 = rewriter.getI32Type();
    auto firstType = RankedTensorType::get({2}, i32);
    auto secondType = RankedTensorType::get({4}, i32);
    auto nestedType = TupleType::get(op.getContext(), TypeRange{secondType});
    auto tupleType =
        TupleType::get(op.getContext(), TypeRange{firstType, nestedType});
    if (op.getOperand(0).getType() != tupleType ||
        op.getResult(0).getType() != tupleType) {
      return fail("expected tuple<tensor<2xi32>, tuple<tensor<4xi32>>>");
    }

    auto flattenTuple = [&](Value value, SmallVectorImpl<Value> &leaves,
                            auto &&self) -> bool {
      if (isa<RankedTensorType>(value.getType())) {
        leaves.push_back(value);
        return true;
      }
      auto tupleType = dyn_cast<TupleType>(value.getType());
      auto tupleOp = value.getDefiningOp<mlir::stablehlo::TupleOp>();
      if (!tupleType || !tupleOp ||
          tupleType.size() != tupleOp.getNumOperands()) {
        return false;
      }
      for (Value element : tupleOp.getOperands()) {
        if (!self(element, leaves, self)) {
          return false;
        }
      }
      return true;
    };
    SmallVector<Value> flatInputs;
    if (!flattenTuple(op.getOperand(0), flatInputs, flattenTuple) ||
        flatInputs.size() != 2 ||
        op.getResult(0).getType() != op.getOperand(0).getType()) {
      return fail("expected a constructed nested tuple of ranked tensors");
    }
    for (Value value : flatInputs) {
      auto tensorType = dyn_cast<RankedTensorType>(value.getType());
      if (!tensorType || tensorType.getEncoding()) {
        return fail("expected ranked tensor leaves without encodings");
      }
    }

    SmallVector<Type> leafTypes;
    llvm::transform(flatInputs, std::back_inserter(leafTypes),
                    [](Value value) { return value.getType(); });
    auto functionType = rewriter.getFunctionType(leafTypes, leafTypes);
    if (failed(test::ensureCoarseFenceImport(op, rewriter, callee, functionType,
                                             {-1, 1},
                                             /*awaitCompletion=*/true))) {
      return failure();
    }

    callbackCount->fetch_add(1);
    auto call = func::CallOp::create(rewriter, op.getLoc(), callee, leafTypes,
                                     flatInputs);
    call->setAttr("iree.abi.tied_operands",
                  rewriter.getIndexArrayAttr({-1, 1}));
    size_t offset = 0;
    Value result =
        buildTupleFromLeaves(op.getResult(0).getType(), call.getResults(),
                             offset, op.getLoc(), rewriter);
    rewriter.replaceOp(op, result);
    return success();
  };
}

class TargetExtension final : public PipelineExtensions {
public:
  TargetExtension() : rewrites(std::make_shared<std::atomic<unsigned>>(0)) {
    auto count = rewrites;
    auto result = registry.addComposite(
        "test.identity", 1,
        [count](mlir::stablehlo::CompositeOp op,
                PatternRewriter &rewriter) -> LogicalResult {
          ++*count;
          rewriter.replaceOp(op, op.getInputs());
          return success();
        });
    EXPECT_TRUE(succeeded(result));
    result = registry.addPureStreamableCustomCall("test.alias",
                                                  "native_alias.write");
    EXPECT_TRUE(succeeded(result));
    result = registry.addCustomCall(
        "test.effects.step", makeEffectfulScalarHandler("effects.step", true));
    EXPECT_TRUE(succeeded(result));
    result = registry.addCustomCall(
        "test.effects.mark", makeEffectfulScalarHandler("effects.mark", false));
    EXPECT_TRUE(succeeded(result));
    result = registry.addCustomCall(
        "test.effect_tensor.complete",
        makeEffectfulTensorCompletionHandler("effects.complete"));
    EXPECT_TRUE(succeeded(result));
    result = registry.addCustomCall(
        "test.effect_tensor.complete_fail",
        makeEffectfulTensorCompletionHandler("effects.complete_fail"));
    EXPECT_TRUE(succeeded(result));
    result = registry.addCustomCall(
        "test.effect_tensor.alias",
        makeEffectfulTensorCompletionHandler("effects.alias", true), {},
        TargetRegistry::AliasSupport::Tensor);
    EXPECT_TRUE(succeeded(result));
    tupleAliasCallbacks = std::make_shared<std::atomic<unsigned>>(0);
    result =
        registry.addCustomCall("test.effect_tensor.tuple_alias",
                               makeEffectfulTupleTensorAliasHandler(
                                   "effects.tuple_alias", tupleAliasCallbacks),
                               {}, TargetRegistry::AliasSupport::Tensor);
    EXPECT_TRUE(succeeded(result));
    result = registry.addSynchronousTokenCustomCall(
        "test.effect.token_if",
        [](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
          auto backend = op.getBackendConfig();
          if (!op.getHasSideEffect() ||
              op.getApiVersion() != mlir::stablehlo::CustomCallApiVersion::
                                        API_VERSION_TYPED_FFI ||
              op.getNumOperands() != 1 || op.getNumResults() != 1 ||
              !isa<mlir::stablehlo::TokenType>(op.getOperand(0).getType()) ||
              !isa<mlir::stablehlo::TokenType>(op.getResult(0).getType()) ||
              !backend || !isa<DictionaryAttr>(*backend) ||
              !cast<DictionaryAttr>(*backend).empty() ||
              !op.getOutputOperandAliases().empty() ||
              !op->getDiscardableAttrs().empty()) {
            return failure();
          }
          if (failed(test::ensureCoarseFenceImport(
                  op, rewriter, "effects.token_if",
                  rewriter.getFunctionType({}, {}), {},
                  /*awaitCompletion=*/true))) {
            return failure();
          }
          func::CallOp::create(rewriter, op.getLoc(), "effects.token_if",
                               TypeRange{}, ValueRange{});
          rewriter.replaceOp(op, op.getOperand(0));
          return success();
        });
    EXPECT_TRUE(succeeded(result));
    // Calls a plain private function: no fence-capable submission.
    result = registry.addSynchronousTokenCustomCall(
        "test.effect.token_plain",
        [](mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter) {
          ModuleOp module = op->getParentOfType<ModuleOp>();
          if (!module.lookupSymbol<func::FuncOp>("effects.token_plain")) {
            OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(module.getBody());
            func::FuncOp::create(rewriter, op.getLoc(), "effects.token_plain",
                                 rewriter.getFunctionType({}, {}))
                .setPrivate();
          }
          func::CallOp::create(rewriter, op.getLoc(), "effects.token_plain",
                               TypeRange{}, ValueRange{});
          rewriter.replaceOp(op, op.getOperand(0));
          return success();
        });
    EXPECT_TRUE(succeeded(result));
    nestedRegionCallbacks = std::make_shared<std::atomic<unsigned>>(0);
    auto nestedCount = nestedRegionCallbacks;
    result = registry.addSynchronousTokenCustomCall(
        "test.effect.nested_region",
        [nestedCount](mlir::stablehlo::CustomCallOp op,
                      PatternRewriter &rewriter) -> LogicalResult {
          if (failed(test::matchNestedTokenAlias(op, rewriter))) {
            return failure();
          }
          if (failed(test::ensureCoarseFenceImport(
                  op, rewriter, "effects.nested_region",
                  rewriter.getFunctionType({}, {}),
                  /*tiedOperands=*/{},
                  /*awaitCompletion=*/true))) {
            return failure();
          }
          func::CallOp::create(rewriter, op.getLoc(), "effects.nested_region",
                               TypeRange{}, ValueRange{});
          ++*nestedCount;
          rewriter.replaceOp(op, op.getOperand(0));
          return success();
        },
        {}, TargetRegistry::AliasSupport::Tensor);
    EXPECT_TRUE(succeeded(result));
  }

  void extendInputConversionPreprocessingPassPipeline(
      OpPassManager &manager, InputDialectOptions::Type inputType) override {
    ++preprocessingCalls;
    buildCustomCallAndCompositePreprocessingPassPipeline(manager, registry);
  }

  bool
  extendCustomInputConversionPassPipeline(OpPassManager &manager,
                                          std::string_view mnemonic) override {
    if (mnemonic != "stablehlo" && mnemonic != "vhlo") {
      return false;
    }
    ++conversionCalls;
    buildStableHLOInputConversionPassPipeline(manager, StableHloOptions{});
    return true;
  }

  void populateDetectedCustomInputConversionTypes(
      ModuleOp &module, llvm::StringSet<> &mnemonics) override {
    ++detectionCalls;
    module.walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() == "stablehlo") {
        mnemonics.insert("stablehlo");
      }
    });
  }

  TargetRegistry registry;
  std::shared_ptr<std::atomic<unsigned>> rewrites;
  std::shared_ptr<std::atomic<unsigned>> tupleAliasCallbacks;
  std::shared_ptr<std::atomic<unsigned>> nestedRegionCallbacks;
  unsigned preprocessingCalls = 0;
  unsigned conversionCalls = 0;
  unsigned detectionCalls = 0;
};

// Runs the precompile pipeline from its start to input conversion, or to
// |end|.
static LogicalResult
runInputPipeline(ModuleOp module, TargetExtension &extension,
                 StringRef mnemonic = "stablehlo",
                 const IREE::HAL::TargetOptions &halOptions = {},
                 IREEVMPipelinePhase end = IREEVMPipelinePhase::Input) {
  IREEVMPipelineHooks hooks;
  hooks.pipelineExtensions = &extension;
  InputDialectOptions inputOptions;
  inputOptions.inputTypeMnemonic = mnemonic.str();
  IREE::HAL::TargetRegistry targets;
  PassManager manager(module.getContext());
  buildIREEPrecompileTransformPassPipeline(
      targets, {}, {}, inputOptions, {}, {}, {}, {}, {}, halOptions, hooks,
      manager, IREEVMPipelinePhase::Start, end);
  return manager.run(module);
}

// Each automatic pipeline must retain the options in effect at construction,
// including when a later pipeline is constructed through the same extension.
struct PrecisionPipelineExtension final : PipelineExtensions {
  using Configuration =
      std::tuple<bool, bool, bool, bool, GlobalOptimization::DemoteOperation>;
  SmallVector<Configuration> observed;

  void populateDetectedCustomInputConversionTypes(
      ModuleOp &, llvm::StringSet<> &mnemonics) override {
    mnemonics.insert("test.precision");
  }

  bool extendCustomInputConversionPassPipeline(
      OpPassManager &manager, std::string_view mnemonic,
      const InputConversionPrecisionOptions &precision) override {
    if (mnemonic != "test.precision") {
      return false;
    }
    observed.emplace_back(precision.demoteF32ToF16, precision.demoteF64ToF32,
                          precision.promoteF16ToF32, precision.promoteBF16ToF32,
                          precision.demoteContractionInputsOperations);
    manager.addPass(createCanonicalizerPass());
    return true;
  }
};

TEST(TargetPipelineOptionsTest, AutomaticPrecisionConfigurationIsIndependent) {
  MLIRContext context;
  PrecisionPipelineExtension extension;
  InputDialectOptions input;
  input.demoteF64ToF32 = true;
  input.promoteBF16ToF32 = true;
  GlobalOptimizationOptions global;
  global.demoteContractionInputsOperations =
      GlobalOptimization::DemoteOperation::Matmul;
  auto first = InputConversion::createAutoInputConversionPipelinePass(
      &extension, InputConversionPrecisionOptions(input, global));
  PassManager firstManager(&context);
  firstManager.addPass(std::move(first));
  PassManager clonedManager(&context);
  static_cast<OpPassManager &>(clonedManager) = firstManager;

  input.demoteF32ToF16 = true;
  input.demoteF64ToF32 = false;
  input.promoteF16ToF32 = true;
  input.promoteBF16ToF32 = false;
  global.demoteContractionInputsOperations =
      GlobalOptimization::DemoteOperation::Conv;
  auto second = InputConversion::createAutoInputConversionPipelinePass(
      &extension, InputConversionPrecisionOptions(input, global));

  std::string pipeline;
  llvm::raw_string_ostream stream(pipeline);
  firstManager.printAsTextualPipeline(stream);
  stream.flush();
  EXPECT_NE(pipeline.find("demote-f64-to-f32=true"), std::string::npos);
  EXPECT_NE(pipeline.find("promote-bf16-to-f32=true"), std::string::npos);
  EXPECT_NE(pipeline.find("demote-contraction-inputs-operations=matmul"),
            std::string::npos);

  PassManager secondManager(&context);
  secondManager.addPass(std::move(second));
  auto run = [&context](PassManager &manager) {
    auto module = ModuleOp::create(UnknownLoc::get(&context));
    LogicalResult result = manager.run(module);
    module.erase();
    return result;
  };
  ASSERT_TRUE(succeeded(run(firstManager)));
  ASSERT_TRUE(succeeded(run(secondManager)));
  ASSERT_TRUE(succeeded(run(clonedManager)));
  ASSERT_EQ(extension.observed.size(), 3u);
  auto firstConfiguration = std::make_tuple(
      false, true, false, true, GlobalOptimization::DemoteOperation::Matmul);
  auto secondConfiguration = std::make_tuple(
      true, false, true, false, GlobalOptimization::DemoteOperation::Conv);
  EXPECT_EQ(extension.observed[0], firstConfiguration);
  EXPECT_EQ(extension.observed[1], secondConfiguration);
  EXPECT_EQ(extension.observed[2], firstConfiguration);
}

class TargetPipelineTest : public ::testing::Test {
protected:
  void runPipeline(StringRef mnemonic, bool rawVhlo, bool includeFallback) {
    DialectRegistry dialects;
    func::registerInlinerExtension(dialects);
    MLIRContext context(dialects);
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
    std::string source = R"mlir(
      module {
        func.func @registered(%input: tensor<2xf32>) -> tensor<2xf32> {
          %result = stablehlo.composite "test.identity" %input {
            decomposition = @reference, version = 1 : i32
          } : (tensor<2xf32>) -> tensor<2xf32>
          return %result : tensor<2xf32>
        }
        func.func private @reference(%input: tensor<2xf32>) -> tensor<2xf32> {
          return %input : tensor<2xf32>
        }
      }
    )mlir";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    if (includeFallback) {
      auto registered = module->lookupSymbol<func::FuncOp>("registered");
      auto fallback = registered.clone();
      fallback.setName("fallback");
      fallback.walk([](mlir::stablehlo::CompositeOp op) { op.setVersion(99); });
      module->push_back(fallback);
    }
    if (rawVhlo) {
      PassManager serialization(&context);
      serialization.addPass(
          mlir::stablehlo::createStablehloLegalizeToVhloPass());
      ASSERT_TRUE(succeeded(serialization.run(*module)));
    }

    TargetExtension extension;
    ASSERT_TRUE(succeeded(runInputPipeline(*module, extension, mnemonic)));
    EXPECT_EQ(extension.preprocessingCalls, 1u);
    EXPECT_EQ(extension.rewrites->load(), 1u);
    EXPECT_EQ(extension.detectionCalls, mnemonic == "auto" ? 1u : 0u);
    EXPECT_EQ(extension.conversionCalls,
              mnemonic == "auto" && !includeFallback ? 0u : 1u);
    module->walk([&](Operation *op) {
      EXPECT_NE(op->getName().getDialectNamespace(), "vhlo");
      EXPECT_FALSE(isa<mlir::stablehlo::CompositeOp>(op));
    });
    for (StringRef name : {StringRef("registered"), StringRef("fallback")}) {
      auto function = module->lookupSymbol<func::FuncOp>(name);
      if (!function) {
        continue;
      }
      auto returned =
          cast<func::ReturnOp>(function.getBody().front().getTerminator());
      EXPECT_EQ(returned.getOperands().front(), function.getArgument(0));
    }
  }
};

TEST_F(TargetPipelineTest, ExplicitStablehloRunsPreprocessingBeforeFallback) {
  runPipeline("stablehlo", false, true);
}
TEST_F(TargetPipelineTest, ExplicitVhloRunsPreprocessingBeforeFallback) {
  runPipeline("vhlo", true, true);
}
TEST_F(TargetPipelineTest, AutoDetectsRemainingFallbackAfterPreprocessing) {
  runPipeline("auto", false, true);
}
TEST_F(TargetPipelineTest, AutoAcceptsFullyRewrittenGenericInput) {
  runPipeline("auto", false, false);
}
TEST_F(TargetPipelineTest, AutoNormalizesVhloBeforeDetection) {
  runPipeline("auto", true, true);
}

TEST_F(TargetPipelineTest, RewritesStructuredTokenEffectsInFullInputPipeline) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%predicate: tensor<i1>) {
        %token = stablehlo.create_token : !stablehlo.token
        %result = "stablehlo.if"(%predicate) ({
          %effect = "stablehlo.custom_call"(%token) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.token_if", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%effect) : (!stablehlo.token) -> ()
        }, {
          "stablehlo.return"(%token) : (!stablehlo.token) -> ()
        }) : (tensor<i1>) -> !stablehlo.token
        %joined = stablehlo.after_all %result : !stablehlo.token
        return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(extension.preprocessingCalls, 1u);
  bool hasEffectImport = false;
  bool hasEffectCall = false;
  module->walk([&](Operation *op) {
    EXPECT_NE(op->getName().getDialectNamespace(), "stablehlo");
    EXPECT_FALSE(hasStableHLOTokenTypes(op));
    if (auto import = dyn_cast<IREE::Util::FuncOp>(op)) {
      if (import.getSymName() == "effects.token_if") {
        hasEffectImport = true;
        EXPECT_TRUE(import.isDeclaration());
        EXPECT_TRUE(import.isPrivate());
        EXPECT_EQ(
            import->getAttrOfType<StringAttr>("iree.abi.model").getValue(),
            "coarse-fences");
        EXPECT_TRUE(
            import->getAttrOfType<UnitAttr>("iree.abi.await_completion"));
      }
    }
    if (auto call = dyn_cast<IREE::Util::CallOp>(op)) {
      hasEffectCall |= call.getCallee() == "effects.token_if";
    }
  });
  EXPECT_TRUE(hasEffectImport);
  EXPECT_TRUE(hasEffectCall);
}

TEST_F(TargetPipelineTest, AwaitsPublicTokenArgumentsBeforeEffects) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%token: !stablehlo.token, %predicate: tensor<i1>,
                     %other: !stablehlo.token)
          -> (tensor<i1>, !stablehlo.token) {
        %result = "stablehlo.if"(%predicate) ({
          %effect = "stablehlo.custom_call"(%token) {
            api_version = 4 : i32, backend_config = {},
            call_target_name = "test.effect.token_if", has_side_effect = true
          } : (!stablehlo.token) -> !stablehlo.token
          "stablehlo.return"(%effect) : (!stablehlo.token) -> ()
        }, {
          "stablehlo.return"(%token) : (!stablehlo.token) -> ()
        }) : (tensor<i1>) -> !stablehlo.token
        %joined = stablehlo.after_all %result, %other : !stablehlo.token
        return %predicate, %joined : tensor<i1>, !stablehlo.token
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto run = module->lookupSymbol<IREE::Util::FuncOp>("run");
  ASSERT_TRUE(run);
  auto fenceType = IREE::HAL::FenceType::get(&context);
  EXPECT_EQ(run.getFunctionType().getInput(0), fenceType);
  EXPECT_EQ(run.getFunctionType().getInput(2), fenceType);
  EXPECT_EQ(run.getFunctionType().getResult(1), fenceType);
  EXPECT_FALSE(run.getArgAttr(0, "iree.abi.encoding"));
  EXPECT_FALSE(run->hasAttr("iree.stablehlo.await_token_arguments"));

  // Both argument fences are joined and awaited before the effect runs.
  SmallVector<Operation *> order;
  run.walk([&](Operation *op) {
    if (isa<IREE::HAL::FenceAwaitOp>(op)) {
      auto await = cast<IREE::HAL::FenceAwaitOp>(op);
      ASSERT_EQ(await.getFences().size(), 1u);
      auto join =
          await.getFences().front().getDefiningOp<IREE::HAL::FenceJoinOp>();
      ASSERT_TRUE(join);
      EXPECT_EQ(llvm::to_vector(join.getFences()),
                (SmallVector<Value>{run.getArgument(0), run.getArgument(2)}));
      order.push_back(op);
    } else if (auto call = dyn_cast<IREE::Util::CallOp>(op)) {
      if (call.getCallee() == "effects.token_if") {
        order.push_back(op);
      }
    }
  });
  ASSERT_EQ(order.size(), 2u);
  EXPECT_TRUE(isa<IREE::HAL::FenceAwaitOp>(order.front()));
  // Synchronous effects completed before return, so the result is reached.
  auto returned =
      cast<IREE::Util::ReturnOp>(run.getBody().back().getTerminator());
  EXPECT_TRUE(returned.getOperand(1).getDefiningOp<IREE::Util::NullOp>());
}

TEST_F(TargetPipelineTest,
       RewritesNestedTupleTokenCallsInStructuredRegionsInFullPipeline) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @native_alias.nested_region(%a: tensor<2xi32>,
          %b: tensor<4xi32>) -> (tensor<2xi32>, tensor<4xi32> {iree.abi.tied = 1 : i64}) attributes {
        iree.abi.model = "coarse-fences", iree.abi.await_completion
      }
      func.func @run_if(%readonly: tensor<2xi32>, %writable: tensor<4xi32>,
                        %predicate: tensor<i1>)
          -> (tensor<2xi32>, tensor<4xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %branch_token, %first, %payload = "stablehlo.if"(%predicate) ({
          %empty = stablehlo.tuple : tuple<>
          %inner = stablehlo.tuple %token, %writable, %empty :
              tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
          %packed = stablehlo.tuple %readonly, %inner :
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>
          %updated = "stablehlo.custom_call"(%packed) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = true,
            call_target_name = "test.effect.nested_region",
            output_operand_aliases = [#stablehlo.output_operand_alias<
              output_tuple_indices = [1, 1], operand_index = 0,
              operand_tuple_indices = [1, 1]>]
          } : (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) ->
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>
          %first = stablehlo.get_tuple_element %updated[0] :
              (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) -> tensor<2xi32>
          %tail = stablehlo.get_tuple_element %updated[1] :
              (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) ->
                tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
          %payload = stablehlo.get_tuple_element %tail[1] :
              (tuple<!stablehlo.token, tensor<4xi32>, tuple<>>) -> tensor<4xi32>
          "stablehlo.return"(%token, %first, %payload) :
              (!stablehlo.token, tensor<2xi32>, tensor<4xi32>) -> ()
        }, {
          "stablehlo.return"(%token, %readonly, %writable) :
              (!stablehlo.token, tensor<2xi32>, tensor<4xi32>) -> ()
        }) : (tensor<i1>) -> (!stablehlo.token, tensor<2xi32>, tensor<4xi32>)
        return %first, %payload : tensor<2xi32>, tensor<4xi32>
      }

      func.func @run_case(%readonly: tensor<2xi32>, %writable: tensor<4xi32>,
                          %index: tensor<i32>)
          -> (tensor<2xi32>, tensor<4xi32>) {
        %token = stablehlo.create_token : !stablehlo.token
        %branch_token, %first, %payload = "stablehlo.case"(%index) ({
          %empty = stablehlo.tuple : tuple<>
          %inner = stablehlo.tuple %token, %writable, %empty :
              tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
          %packed = stablehlo.tuple %readonly, %inner :
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>
          %updated = "stablehlo.custom_call"(%packed) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = true,
            call_target_name = "test.effect.nested_region",
            output_operand_aliases = [#stablehlo.output_operand_alias<
              output_tuple_indices = [1, 1], operand_index = 0,
              operand_tuple_indices = [1, 1]>]
          } : (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) ->
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>
          %first = stablehlo.get_tuple_element %updated[0] :
              (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) -> tensor<2xi32>
          %tail = stablehlo.get_tuple_element %updated[1] :
              (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) ->
                tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
          %payload = stablehlo.get_tuple_element %tail[1] :
              (tuple<!stablehlo.token, tensor<4xi32>, tuple<>>) -> tensor<4xi32>
          "stablehlo.return"(%token, %first, %payload) :
              (!stablehlo.token, tensor<2xi32>, tensor<4xi32>) -> ()
        }, {
          "stablehlo.return"(%token, %readonly, %writable) :
              (!stablehlo.token, tensor<2xi32>, tensor<4xi32>) -> ()
        }) : (tensor<i32>) -> (!stablehlo.token, tensor<2xi32>, tensor<4xi32>)
        return %first, %payload : tensor<2xi32>, tensor<4xi32>
      }

      func.func @run_while(%readonly: tensor<2xi32>, %writable: tensor<4xi32>)
          -> (tensor<2xi32>, tensor<4xi32>) {
        %zero = stablehlo.constant dense<0> : tensor<i32>
        %one = stablehlo.constant dense<1> : tensor<i32>
        %token = stablehlo.create_token : !stablehlo.token
        %i, %rstate, %wstate, %tstate = stablehlo.while(
            %i = %zero, %r = %readonly, %w = %writable, %t = %token)
            : tensor<i32>, tensor<2xi32>, tensor<4xi32>, !stablehlo.token cond {
          %condition = stablehlo.compare LT, %i, %one : (tensor<i32>, tensor<i32>) -> tensor<i1>
          stablehlo.return %condition : tensor<i1>
        } do {
          %empty = stablehlo.tuple : tuple<>
          %inner = stablehlo.tuple %t, %w, %empty :
              tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
          %packed = stablehlo.tuple %r, %inner :
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>
          %updated = "stablehlo.custom_call"(%packed) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = true,
            call_target_name = "test.effect.nested_region",
            output_operand_aliases = [#stablehlo.output_operand_alias<
              output_tuple_indices = [1, 1], operand_index = 0,
              operand_tuple_indices = [1, 1]>]
          } : (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) ->
              tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>
          %first = stablehlo.get_tuple_element %updated[0] :
              (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) -> tensor<2xi32>
          %tail = stablehlo.get_tuple_element %updated[1] :
              (tuple<tensor<2xi32>, tuple<!stablehlo.token, tensor<4xi32>, tuple<>>>) ->
                tuple<!stablehlo.token, tensor<4xi32>, tuple<>>
          %payload = stablehlo.get_tuple_element %tail[1] :
              (tuple<!stablehlo.token, tensor<4xi32>, tuple<>>) -> tensor<4xi32>
          %next = stablehlo.add %i, %one : tensor<i32>
          stablehlo.return %next, %first, %payload, %t :
              tensor<i32>, tensor<2xi32>, tensor<4xi32>, !stablehlo.token
        }
        return %rstate, %wstate : tensor<2xi32>, tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));

  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(extension.preprocessingCalls, 1u);
  EXPECT_EQ(extension.nestedRegionCallbacks->load(), 3u);

  bool hasImport = false;
  unsigned callCount = 0;
  module->walk([&](Operation *op) {
    EXPECT_FALSE(hasStableHLOTokenTypes(op));
    EXPECT_NE(op->getName().getDialectNamespace(), "stablehlo");
    EXPECT_FALSE(isa<mlir::stablehlo::CustomCallOp>(op));
    if (auto import = dyn_cast<IREE::Util::FuncOp>(op)) {
      if (import.getSymName() == "effects.nested_region") {
        hasImport = true;
        EXPECT_TRUE(import.isDeclaration());
        EXPECT_TRUE(import.isPrivate());
        EXPECT_EQ(
            import->getAttrOfType<StringAttr>("iree.abi.model").getValue(),
            "coarse-fences");
        EXPECT_TRUE(
            import->getAttrOfType<UnitAttr>("iree.abi.await_completion"));
      }
    }
    if (auto call = dyn_cast<IREE::Util::CallOp>(op)) {
      if (call.getCallee() == "effects.nested_region") {
        ++callCount;
      }
    }
  });
  EXPECT_TRUE(hasImport);
  EXPECT_EQ(callCount, 3u);
}

TEST_F(TargetPipelineTest, PreservesAliasTiesThroughInputPipeline) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<cf::ControlFlowDialect, func::FuncDialect,
                      scf::SCFDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @run(%input: tensor<2xf32>) -> tensor<2xf32> {
        %result = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {},
          has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<2xf32>) -> tensor<2xf32>
        return %result : tensor<2xf32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);

  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(extension.preprocessingCalls, 1u);

  unsigned customCallCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  EXPECT_EQ(customCallCount, 0u);

  auto declaration =
      module->lookupSymbol<IREE::Util::FuncOp>("native_alias.write");
  ASSERT_TRUE(declaration);
  ASSERT_TRUE(declaration.isDeclaration());
  auto declarationTies = declaration->getAttrOfType<ArrayAttr>("tied_operands");
  ASSERT_TRUE(declarationTies);
  ASSERT_EQ(declarationTies.size(), 1u);
  EXPECT_EQ(cast<IntegerAttr>(declarationTies[0]).getInt(), 0);

  IREE::Util::CallOp call;
  module->walk([&](IREE::Util::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  auto callTies = call->getAttrOfType<ArrayAttr>("tied_operands");
  ASSERT_TRUE(callTies);
  ASSERT_EQ(callTies.size(), 1u);
  EXPECT_EQ(cast<IntegerAttr>(callTies[0]).getInt(), 0);
}

TEST_F(TargetPipelineTest, PreservesEffectfulScalarCallsThroughInputPipeline) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context
      .loadDialect<arith::ArithDialect, func::FuncDialect, scf::SCFDialect,
                   tensor::TensorDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @single() -> tensor<i32> {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %result = stablehlo.custom_call @test.effects.step(%one) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> tensor<i32>
        return %result : tensor<i32>
      }
      func.func @ordered() -> tensor<i32> {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %two = stablehlo.constant dense<2> : tensor<i32>
        %unused = stablehlo.custom_call @test.effects.step(%one) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> tensor<i32>
        %result = stablehlo.custom_call @test.effects.step(%two) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> tensor<i32>
        return %result : tensor<i32>
      }
      func.func @marks() {
        %four = stablehlo.constant dense<4> : tensor<i32>
        stablehlo.custom_call @test.effects.mark(%four) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> ()
        stablehlo.custom_call @test.effects.mark(%four) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> ()
        return
      }
      func.func @branch(%condition: tensor<i32>) {
        %condition_value = tensor.extract %condition[] : tensor<i32>
        %zero = arith.constant 0 : i32
        %take = arith.cmpi ne, %condition_value, %zero : i32
        %three = stablehlo.constant dense<3> : tensor<i32>
        scf.if %take {
          stablehlo.custom_call @test.effects.mark(%three) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = true
          } : (tensor<i32>) -> ()
        }
        return
      }
      func.func @fail_then_later() -> tensor<i32> {
        %bad = stablehlo.constant dense<-1> : tensor<i32>
        %nine = stablehlo.constant dense<9> : tensor<i32>
        %result = stablehlo.custom_call @test.effects.step(%bad) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> tensor<i32>
        stablehlo.custom_call @test.effects.mark(%nine) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> ()
        return %result : tensor<i32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);

  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(extension.preprocessingCalls, 1u);

  unsigned customCallCount = 0;
  unsigned flowCallCount = 0;
  unsigned stepCallCount = 0;
  unsigned markCallCount = 0;
  IREE::Util::CallOp firstOrderedStep;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  module->walk([&](Operation *op) {
    if (isa<IREE::Flow::CallOp>(op)) {
      ++flowCallCount;
    }
  });
  module->walk([&](IREE::Util::CallOp call) {
    if (call.getCallee() == "effects.step") {
      ++stepCallCount;
    }
    if (call.getCallee() == "effects.mark") {
      ++markCallCount;
    }
  });
  EXPECT_EQ(customCallCount, 0u);
  EXPECT_EQ(flowCallCount, 0u);
  EXPECT_EQ(stepCallCount, 4u);
  EXPECT_EQ(markCallCount, 4u);

  auto ordered = module->lookupSymbol<IREE::Util::FuncOp>("ordered");
  ASSERT_TRUE(ordered);
  unsigned orderedStepCount = 0;
  ordered.walk([&](IREE::Util::CallOp call) {
    if (call.getCallee() != "effects.step") {
      return;
    }
    if (orderedStepCount++ == 0) {
      EXPECT_TRUE(call.getResult(0).use_empty());
    } else {
      EXPECT_FALSE(call.getResult(0).use_empty());
    }
  });
  EXPECT_EQ(orderedStepCount, 2u);

  auto stepDecl = module->lookupSymbol<IREE::Util::FuncOp>("effects.step");
  auto markDecl = module->lookupSymbol<IREE::Util::FuncOp>("effects.mark");
  ASSERT_TRUE(stepDecl);
  ASSERT_TRUE(markDecl);
  EXPECT_TRUE(stepDecl.isDeclaration());
  EXPECT_TRUE(markDecl.isDeclaration());
  EXPECT_TRUE(stepDecl.isPrivate());
  EXPECT_TRUE(markDecl.isPrivate());
  auto i32Type = IntegerType::get(&context, 32);
  ASSERT_EQ(stepDecl.getFunctionType().getInputs().size(), 1u);
  ASSERT_EQ(stepDecl.getFunctionType().getResults().size(), 1u);
  ASSERT_EQ(markDecl.getFunctionType().getInputs().size(), 1u);
  EXPECT_EQ(stepDecl.getFunctionType().getInputs().front(), i32Type);
  EXPECT_EQ(stepDecl.getFunctionType().getResults().front(), i32Type);
  EXPECT_EQ(markDecl.getFunctionType().getInputs().front(), i32Type);
  EXPECT_TRUE(markDecl.getFunctionType().getResults().empty());
  for (IREE::Util::FuncOp declaration : {stepDecl, markDecl}) {
    EXPECT_FALSE(declaration->hasAttr("iree.abi.streamable"));
    EXPECT_FALSE(declaration->hasAttr("nosideeffects"));
    EXPECT_FALSE(declaration->hasAttr("tied_operands"));
    EXPECT_FALSE(declaration->hasAttr("arg_attrs"));
    EXPECT_FALSE(declaration->hasAttr("res_attrs"));
  }
  EXPECT_FALSE(stepDecl->hasAttr("res_attrs"));
  EXPECT_TRUE(markDecl.getResultTypes().empty());
}

TEST_F(TargetPipelineTest, PreservesEffectfulTensorCompletionImports) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, tensor::TensorDialect,
                      mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @invoke(%input: tensor<4xi32>) {
        %unused = stablehlo.custom_call @test.effect_tensor.complete(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<4xi32>) -> tensor<4xi32>
        %unused_again = stablehlo.custom_call @test.effect_tensor.complete(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<4xi32>) -> tensor<4xi32>
        %one = stablehlo.constant dense<1> : tensor<i32>
        stablehlo.custom_call @test.effects.mark(%one) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> ()
        return
      }
      func.func @invoke_fail(%input: tensor<4xi32>) {
        %unused = stablehlo.custom_call @test.effect_tensor.complete_fail(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<4xi32>) -> tensor<4xi32>
        %one = stablehlo.constant dense<1> : tensor<i32>
        stablehlo.custom_call @test.effects.mark(%one) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> ()
        return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);

  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(extension.preprocessingCalls, 1u);

  unsigned customCallCount = 0;
  unsigned flowCallCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  module->walk(
      [&](Operation *op) { flowCallCount += isa<IREE::Flow::CallOp>(op); });
  EXPECT_EQ(customCallCount, 0u);
  EXPECT_EQ(flowCallCount, 0u);

  auto tensorType = RankedTensorType::get({4}, IntegerType::get(&context, 32));
  for (StringRef name : {"effects.complete", "effects.complete_fail"}) {
    auto declaration = module->lookupSymbol<IREE::Util::FuncOp>(name);
    ASSERT_TRUE(declaration);
    ASSERT_TRUE(declaration.isDeclaration());
    EXPECT_TRUE(declaration.isPrivate());
    EXPECT_EQ(declaration.getFunctionType().getInputs().front(), tensorType);
    EXPECT_EQ(declaration.getFunctionType().getResults().front(), tensorType);
    auto model = declaration->getAttrOfType<StringAttr>("iree.abi.model");
    ASSERT_TRUE(model);
    EXPECT_EQ(model.getValue(), "coarse-fences");
    EXPECT_TRUE(
        declaration->getAttrOfType<UnitAttr>("iree.abi.await_completion"));
    EXPECT_FALSE(declaration->hasAttr("iree.abi.streamable"));
    EXPECT_FALSE(declaration->hasAttr("nosideeffects"));
    EXPECT_FALSE(declaration->hasAttr("tied_operands"));
  }

  unsigned completionCallCount = 0;
  unsigned markCallCount = 0;
  module->walk([&](IREE::Util::CallOp call) {
    completionCallCount += call.getCallee() == "effects.complete" ||
                           call.getCallee() == "effects.complete_fail";
    markCallCount += call.getCallee() == "effects.mark";
  });
  EXPECT_EQ(completionCallCount, 3u);
  EXPECT_EQ(markCallCount, 2u);
  auto invoke = module->lookupSymbol<IREE::Util::FuncOp>("invoke");
  ASSERT_TRUE(invoke);
  unsigned unusedCompletionResultCount = 0;
  invoke.walk([&](IREE::Util::CallOp call) {
    if (call.getCallee() == "effects.complete") {
      ASSERT_EQ(call.getNumResults(), 1u);
      unusedCompletionResultCount += call.getResult(0).use_empty();
    }
  });
  EXPECT_EQ(unusedCompletionResultCount, 2u);
}

TEST_F(TargetPipelineTest, PreservesEffectfulTensorAliasImport) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @invoke(%input: tensor<4xi32>)
          -> (tensor<4xi32>, tensor<4xi32>) {
        %first = stablehlo.custom_call @test.effect_tensor.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        %second = stablehlo.custom_call @test.effect_tensor.alias(%first) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %input, %second : tensor<4xi32>, tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));
  auto declaration = module->lookupSymbol<IREE::Util::FuncOp>("effects.alias");
  ASSERT_TRUE(declaration);
  EXPECT_TRUE(declaration.isPrivate());
  EXPECT_TRUE(declaration.isDeclaration());
  EXPECT_EQ(declaration.getTiedOperandsAttr(),
            Builder(&context).getIndexArrayAttr({0}));
  EXPECT_EQ(declaration->getAttrOfType<StringAttr>("iree.abi.model").getValue(),
            "coarse-fences");
  EXPECT_TRUE(
      declaration->getAttrOfType<UnitAttr>("iree.abi.await_completion"));
  EXPECT_FALSE(declaration->hasAttr("iree.abi.streamable"));
  unsigned calls = 0;
  module->walk([&](IREE::Util::CallOp call) {
    if (call.getCallee() == "effects.alias") {
      ++calls;
      EXPECT_EQ(call.getTiedOperandsAttr(), declaration.getTiedOperandsAttr());
    }
  });
  EXPECT_EQ(calls, 2u);
  EXPECT_EQ(extension.preprocessingCalls, 1u);
}

TEST_F(TargetPipelineTest, NormalizesTupleHelperForEffectfulTensorAlias) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @tuple_helper(
          %input: tuple<tensor<2xi32>, tuple<tensor<4xi32>>>)
          -> tuple<tensor<2xi32>, tuple<tensor<4xi32>>>
          attributes {no_inline} {
        %updated = stablehlo.custom_call @test.effect_tensor.tuple_alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 0], operand_index = 0,
            operand_tuple_indices = [1, 0]>]
        } : (tuple<tensor<2xi32>, tuple<tensor<4xi32>>>) ->
            tuple<tensor<2xi32>, tuple<tensor<4xi32>>>
        %again = stablehlo.custom_call @test.effect_tensor.tuple_alias(%updated) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [1, 0], operand_index = 0,
            operand_tuple_indices = [1, 0]>]
        } : (tuple<tensor<2xi32>, tuple<tensor<4xi32>>>) ->
            tuple<tensor<2xi32>, tuple<tensor<4xi32>>>
        return %again : tuple<tensor<2xi32>, tuple<tensor<4xi32>>>
      }
      func.func public @run(%first: tensor<2xi32>, %second: tensor<4xi32>)
          -> (tensor<2xi32>, tensor<4xi32>) {
        %inner = stablehlo.tuple %second : tuple<tensor<4xi32>>
        %input = stablehlo.tuple %first, %inner
            : tuple<tensor<2xi32>, tuple<tensor<4xi32>>>
        %updated = func.call @tuple_helper(%input)
            : (tuple<tensor<2xi32>, tuple<tensor<4xi32>>>) ->
              tuple<tensor<2xi32>, tuple<tensor<4xi32>>>
        %first_result = stablehlo.get_tuple_element %updated[0]
            : (tuple<tensor<2xi32>, tuple<tensor<4xi32>>>) -> tensor<2xi32>
        %inner_result = stablehlo.get_tuple_element %updated[1]
            : (tuple<tensor<2xi32>, tuple<tensor<4xi32>>>) ->
              tuple<tensor<4xi32>>
        %second_result = stablehlo.get_tuple_element %inner_result[0]
            : (tuple<tensor<4xi32>>) -> tensor<4xi32>
        return %first_result, %second_result : tensor<2xi32>, tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));

  auto helper = module->lookupSymbol<IREE::Util::FuncOp>("tuple_helper");
  ASSERT_TRUE(helper);
  EXPECT_EQ(helper.getFunctionType().getNumInputs(), 2);
  EXPECT_EQ(helper.getFunctionType().getNumResults(), 2);
  std::string inlinePolicy;
  llvm::raw_string_ostream inlinePolicyStream(inlinePolicy);
  helper->getAttr("inlining_policy").print(inlinePolicyStream);
  inlinePolicyStream.flush();
  EXPECT_EQ(inlinePolicy, "#util.inline.never");
  auto import = module->lookupSymbol<IREE::Util::FuncOp>("effects.tuple_alias");
  ASSERT_TRUE(import);
  EXPECT_EQ(import.getTiedOperandsAttr(),
            Builder(&context).getIndexArrayAttr({-1, 1}));
  EXPECT_EQ(import->getAttrOfType<StringAttr>("iree.abi.model").getValue(),
            "coarse-fences");
  EXPECT_TRUE(import->getAttrOfType<UnitAttr>("iree.abi.await_completion"));
  unsigned calls = 0;
  module->walk([&](IREE::Util::CallOp call) {
    if (call.getCallee() == "effects.tuple_alias") {
      ++calls;
      EXPECT_EQ(call.getTiedOperandsAttr(), import.getTiedOperandsAttr());
    }
  });
  EXPECT_EQ(calls, 2u);
  EXPECT_EQ(extension.tupleAliasCallbacks->load(), 2u);
  module->walk([&](Operation *op) {
    EXPECT_FALSE(isa<mlir::stablehlo::CustomCallOp>(op));
    EXPECT_FALSE(isa<mlir::stablehlo::TupleOp>(op));
    EXPECT_FALSE(isa<mlir::stablehlo::GetTupleElementOp>(op));
  });
}

TEST_F(TargetPipelineTest, EffectfulTensorCompletionDeclinesModelConflict) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @effects.complete(tensor<4xi32>) -> tensor<4xi32>
          attributes {iree.abi.model = "sync", iree.abi.await_completion}
      func.func @invoke(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.effect_tensor.complete(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto declaration = module->lookupSymbol<func::FuncOp>("effects.complete");
  ASSERT_TRUE(declaration);

  TargetExtension extension;
  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(extension.registry));
  ASSERT_TRUE(succeeded(manager.run(*module)));

  EXPECT_EQ(module->lookupSymbol<func::FuncOp>("effects.complete"),
            declaration);
  EXPECT_EQ(declaration->getAttrOfType<StringAttr>("iree.abi.model").getValue(),
            "sync");
  EXPECT_TRUE(declaration->hasAttr("iree.abi.await_completion"));
  unsigned customCallCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  EXPECT_EQ(customCallCount, 1u);
}

TEST_F(TargetPipelineTest, EffectfulTensorCompletionDeclinesUnknownImportAttr) {
  DialectRegistry dialects;
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @effects.complete(tensor<4xi32>) -> tensor<4xi32>
          attributes {iree.abi.model = "coarse-fences",
                      iree.abi.await_completion, frontend.semantic = "keep"}
      func.func @invoke(%input: tensor<4xi32>) -> tensor<4xi32> {
        %result = stablehlo.custom_call @test.effect_tensor.complete(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %result : tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto declaration = module->lookupSymbol<func::FuncOp>("effects.complete");
  ASSERT_TRUE(declaration);

  TargetExtension extension;
  PassManager manager(&context);
  manager.addPass(
      createRewriteRegisteredCustomCallsAndCompositesPass(extension.registry));
  ASSERT_TRUE(succeeded(manager.run(*module)));

  EXPECT_EQ(
      declaration->getAttrOfType<StringAttr>("frontend.semantic").getValue(),
      "keep");
  unsigned customCallCount = 0;
  module->walk([&](mlir::stablehlo::CustomCallOp) { ++customCallCount; });
  EXPECT_EQ(customCallCount, 1u);
}

// A declaration that names the same callee may still carry an incompatible
// completion contract. Declining it must preserve both operations.
TEST_F(TargetPipelineTest, EffectfulAliasDeclinesConflictingImportMetadata) {
  for (StringRef attributes : {
           StringRef("iree.abi.await_completion"),
           StringRef("iree.abi.model = \"coarse-fences\", "
                     "iree.abi.await_completion = false"),
       }) {
    SCOPED_TRACE(attributes.str());
    DialectRegistry dialects;
    MLIRContext context(dialects);
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
    std::string source = R"mlir(
      module {
        func.func private @effects.alias(tensor<4xi32>) ->
            (tensor<4xi32> {iree.abi.tied = 0 : i64}) attributes {
    )mlir";
    source += attributes.str();
    source += R"mlir(
        }
        func.func @invoke(%input: tensor<4xi32>) -> tensor<4xi32> {
          %result = stablehlo.custom_call @test.effect_tensor.alias(%input) {
            api_version = 4 : i32, backend_config = {}, has_side_effect = true,
            output_operand_aliases = [#stablehlo.output_operand_alias<
              output_tuple_indices = [], operand_index = 0,
              operand_tuple_indices = []>]
          } : (tensor<4xi32>) -> tensor<4xi32>
          return %result : tensor<4xi32>
        }
      }
    )mlir";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    std::string before;
    llvm::raw_string_ostream stream(before);
    module->print(stream);
    stream.flush();
    TargetExtension extension;
    PassManager manager(&context);
    manager.addPass(createRewriteRegisteredCustomCallsAndCompositesPass(
        extension.registry));
    ASSERT_TRUE(succeeded(manager.run(*module)));
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    afterStream.flush();
    EXPECT_EQ(before, after);
  }
}

TEST_F(TargetPipelineTest, NormalizesPrivateTupleHelperAtCustomCallBoundary) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<arith::ArithDialect, cf::ControlFlowDialect,
                      func::FuncDialect, scf::SCFDialect,
                      mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(
          %input: tuple<tensor<4xi32>, tensor<4xi32>>,
          %cond: i1, %cond_if: i1)
          -> tuple<tensor<4xi32>, tensor<4xi32>>
          attributes {no_inline, noinline} {
        cf.cond_br %cond, ^left, ^right
      ^left:
        cf.br ^merge(%input : tuple<tensor<4xi32>, tensor<4xi32>>)
      ^right:
        %right0 = stablehlo.get_tuple_element %input[0]
            : (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
        %right1 = stablehlo.get_tuple_element %input[1]
            : (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
        %right_tuple = stablehlo.tuple %right1, %right0
            : tuple<tensor<4xi32>, tensor<4xi32>>
        cf.br ^merge(%right_tuple : tuple<tensor<4xi32>, tensor<4xi32>>)
      ^merge(%tuple: tuple<tensor<4xi32>, tensor<4xi32>>):
        %selected = scf.if %cond_if
            -> (tuple<tensor<4xi32>, tensor<4xi32>>) {
          scf.yield %tuple : tuple<tensor<4xi32>, tensor<4xi32>>
        } else {
          %else0 = stablehlo.get_tuple_element %tuple[0]
              : (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
          %else1 = stablehlo.get_tuple_element %tuple[1]
              : (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
          %else_tuple = stablehlo.tuple %else1, %else0
              : tuple<tensor<4xi32>, tensor<4xi32>>
          scf.yield %else_tuple : tuple<tensor<4xi32>, tensor<4xi32>>
        }
        %updated = stablehlo.custom_call @test.alias(%selected) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [0], operand_index = 0,
            operand_tuple_indices = [0]>]
        } : (tuple<tensor<4xi32>, tensor<4xi32>>) ->
            tuple<tensor<4xi32>, tensor<4xi32>>
        return %updated : tuple<tensor<4xi32>, tensor<4xi32>>
      }
      func.func @live(%a: tensor<4xi32>, %b: tensor<4xi32>,
                      %cond: i1, %cond_if: i1)
          -> (tensor<4xi32>, tensor<4xi32>) {
        %tuple = stablehlo.tuple %a, %b
            : tuple<tensor<4xi32>, tensor<4xi32>>
        %pair = func.call @helper(%tuple, %cond, %cond_if)
            : (tuple<tensor<4xi32>, tensor<4xi32>>, i1, i1) ->
              tuple<tensor<4xi32>, tensor<4xi32>>
        %first = stablehlo.get_tuple_element %pair[0]
            : (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
        %second = stablehlo.get_tuple_element %pair[1]
            : (tuple<tensor<4xi32>, tensor<4xi32>>) -> tensor<4xi32>
        return %first, %second : tensor<4xi32>, tensor<4xi32>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);

  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));

  auto helper = module->lookupSymbol<IREE::Util::FuncOp>("helper");
  ASSERT_TRUE(helper);
  EXPECT_EQ(helper.getFunctionType().getNumInputs(), 4);
  EXPECT_EQ(helper.getFunctionType().getNumResults(), 2);
  std::string inlinePolicy;
  llvm::raw_string_ostream inlinePolicyStream(inlinePolicy);
  helper->getAttr("inlining_policy").print(inlinePolicyStream);
  inlinePolicyStream.flush();
  EXPECT_EQ(inlinePolicy, "#util.inline.never");
  EXPECT_TRUE(module->lookupSymbol<IREE::Util::FuncOp>("native_alias.write"));
  bool foundTuple = false;
  bool foundGetTupleElement = false;
  bool foundCustomCall = false;
  bool foundUnrealizedCast = false;
  module->walk([&](Operation *op) {
    foundTuple |= isa<mlir::stablehlo::TupleOp>(op);
    foundGetTupleElement |= isa<mlir::stablehlo::GetTupleElementOp>(op);
    foundCustomCall |= isa<mlir::stablehlo::CustomCallOp>(op);
    foundUnrealizedCast |= isa<UnrealizedConversionCastOp>(op);
  });
  EXPECT_FALSE(foundTuple);
  EXPECT_FALSE(foundGetTupleElement);
  EXPECT_FALSE(foundCustomCall);
  EXPECT_FALSE(foundUnrealizedCast);
}

TEST_F(TargetPipelineTest, NormalizesPrivateTupleResultForFlatAliasTarget) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<cf::ControlFlowDialect, func::FuncDialect,
                      scf::SCFDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(%input: tensor<4xi32>)
          -> tuple<tensor<4xi32>> attributes {no_inline, noinline} {
        %updated = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [0], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tuple<tensor<4xi32>>
        return %updated : tuple<tensor<4xi32>>
      }
      func.func @live(%input: tensor<4xi32>) -> tensor<4xi32> {
        %pair = func.call @helper(%input)
            : (tensor<4xi32>) -> tuple<tensor<4xi32>>
        %leaf = stablehlo.get_tuple_element %pair[0]
            : (tuple<tensor<4xi32>>) -> tensor<4xi32>
        return %leaf : tensor<4xi32>
      }
      func.func @unrelated_tuple(%a: tensor<4xi32>, %b: tensor<4xi32>,
                                %cond: i1)
          -> tuple<tensor<4xi32>, tensor<4xi32>> {
        %pair = stablehlo.tuple %a, %b
            : tuple<tensor<4xi32>, tensor<4xi32>>
        %selected = scf.if %cond
            -> (tuple<tensor<4xi32>, tensor<4xi32>>) {
          scf.yield %pair : tuple<tensor<4xi32>, tensor<4xi32>>
        } else {
          scf.yield %pair : tuple<tensor<4xi32>, tensor<4xi32>>
        }
        return %selected : tuple<tensor<4xi32>, tensor<4xi32>>
      }
      func.func @unrelated_cf(
          %left: tuple<tensor<4xi32>, tensor<4xi32>>,
          %right: tuple<tensor<4xi32>, tensor<4xi32>>, %cond: i1)
          -> tuple<tensor<4xi32>, tensor<4xi32>> {
        cf.cond_br %cond,
            ^left(%left : tuple<tensor<4xi32>, tensor<4xi32>>),
            ^right(%right : tuple<tensor<4xi32>, tensor<4xi32>>)
      ^left(%left_pair: tuple<tensor<4xi32>, tensor<4xi32>>):
        return %left_pair : tuple<tensor<4xi32>, tensor<4xi32>>
      ^right(%right_pair: tuple<tensor<4xi32>, tensor<4xi32>>):
        return %right_pair : tuple<tensor<4xi32>, tensor<4xi32>>
      }
      func.func private @flat_alias(%input: tensor<4xi32>)
          -> tensor<4xi32> {
        %updated = stablehlo.custom_call @test.alias(%input) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false,
          output_operand_aliases = [#stablehlo.output_operand_alias<
            output_tuple_indices = [], operand_index = 0,
            operand_tuple_indices = []>]
        } : (tensor<4xi32>) -> tensor<4xi32>
        return %updated : tensor<4xi32>
      }
      func.func private @tuple_caller(
          %pair: tuple<tensor<4xi32>>) -> tuple<tensor<4xi32>> {
        %leaf = stablehlo.get_tuple_element %pair[0]
            : (tuple<tensor<4xi32>>) -> tensor<4xi32>
        %updated = func.call @flat_alias(%leaf)
            : (tensor<4xi32>) -> tensor<4xi32>
        %result = stablehlo.tuple %updated : tuple<tensor<4xi32>>
        return %result : tuple<tensor<4xi32>>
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

  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(helper);
  EXPECT_EQ(helper.getFunctionType().getNumInputs(), 1);
  EXPECT_EQ(helper.getFunctionType().getNumResults(), 1);
  EXPECT_EQ(helper.getResultTypes().front(),
            RankedTensorType::get({4}, IntegerType::get(&context, 32)));
  EXPECT_TRUE(module->lookupSymbol<func::FuncOp>("native_alias.write"));
  bool foundCustomCall = false;
  bool foundUnrealizedCast = false;
  for (StringRef name : {"helper", "live", "flat_alias", "tuple_caller"}) {
    auto funcOp = module->lookupSymbol<func::FuncOp>(name);
    ASSERT_TRUE(funcOp);
    funcOp.walk([&](Operation *op) {
      foundCustomCall |= isa<mlir::stablehlo::CustomCallOp>(op);
      foundUnrealizedCast |= isa<UnrealizedConversionCastOp>(op);
    });
  }
  EXPECT_FALSE(foundCustomCall);
  EXPECT_FALSE(foundUnrealizedCast);

  auto unrelated = module->lookupSymbol<func::FuncOp>("unrelated_tuple");
  ASSERT_TRUE(unrelated);
  EXPECT_TRUE(isa<TupleType>(unrelated.getFunctionType().getResult(0)));
  scf::IfOp unrelatedIf;
  unrelated.walk([&](scf::IfOp op) { unrelatedIf = op; });
  ASSERT_TRUE(unrelatedIf);
  EXPECT_TRUE(isa<TupleType>(unrelatedIf->getResult(0).getType()));
  auto unrelatedCf = module->lookupSymbol<func::FuncOp>("unrelated_cf");
  ASSERT_TRUE(unrelatedCf);
  EXPECT_TRUE(isa<TupleType>(unrelatedCf.getFunctionType().getInput(0)));
  cf::CondBranchOp unrelatedCondBranch;
  unrelatedCf.walk([&](cf::CondBranchOp op) { unrelatedCondBranch = op; });
  ASSERT_TRUE(unrelatedCondBranch);
  ASSERT_EQ(unrelatedCondBranch.getTrueDestOperands().size(), 1);
  EXPECT_TRUE(isa<TupleType>(
      unrelatedCondBranch.getTrueDestOperands().front().getType()));
  auto tupleCaller = module->lookupSymbol<func::FuncOp>("tuple_caller");
  ASSERT_TRUE(tupleCaller);
  EXPECT_EQ(tupleCaller.getFunctionType().getNumInputs(), 1);
  EXPECT_EQ(tupleCaller.getFunctionType().getNumResults(), 1);
  EXPECT_TRUE(isa<RankedTensorType>(tupleCaller.getFunctionType().getInput(0)));
  EXPECT_TRUE(
      isa<RankedTensorType>(tupleCaller.getFunctionType().getResult(0)));
  EXPECT_TRUE(module->lookupSymbol<func::FuncOp>("flat_alias"));
}

TEST_F(TargetPipelineTest, EffectfulScalarHandlerDeclinesUnsupportedInputs) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, tensor::TensorDialect,
                      mlir::stablehlo::StablehloDialect>();
  TargetExtension extension;
  const auto expectDeclined = [&](StringRef source) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    mlir::stablehlo::CustomCallOp op;
    module->walk(
        [&](mlir::stablehlo::CustomCallOp candidate) { op = candidate; });
    ASSERT_TRUE(op);
    std::string before;
    llvm::raw_string_ostream stream(before);
    module->print(stream);
    stream.flush();
    const auto *handler =
        extension.registry.lookupCustomCall("test.effects.step");
    ASSERT_NE(handler, nullptr);
    PatternRewriter rewriter(&context);
    rewriter.setInsertionPoint(op);
    EXPECT_FALSE(succeeded((*handler)(op, rewriter)));
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    afterStream.flush();
    EXPECT_EQ(after, before);
  };

  expectDeclined(R"mlir(
    module {
      func.func @run(%arg: tensor<i32>) -> tensor<i32> {
        %result = stablehlo.custom_call @test.effects.step(%arg) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = false
        } : (tensor<i32>) -> tensor<i32>
        return %result : tensor<i32>
      }
    }
  )mlir");
  expectDeclined(R"mlir(
    module {
      func.func @run(%arg: tensor<i32>) -> tensor<i32> {
        %result = stablehlo.custom_call @test.effects.step(%arg) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true,
          extra = true
        } : (tensor<i32>) -> tensor<i32>
        return %result : tensor<i32>
      }
    }
  )mlir");
  expectDeclined(R"mlir(
    module {
      func.func private @effects.step(i32) -> i32 attributes {iree.abi.streamable}
      func.func @run(%arg: tensor<i32>) -> tensor<i32> {
        %result = stablehlo.custom_call @test.effects.step(%arg) {
          api_version = 4 : i32, backend_config = {}, has_side_effect = true
        } : (tensor<i32>) -> tensor<i32>
        return %result : tensor<i32>
      }
    }
  )mlir");
}

TEST_F(TargetPipelineTest, LowersHostStreamingToAsyncImportsWithoutAWait) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @step(%token: !stablehlo.token)
          -> (tensor<2x3xf32>, !stablehlo.token) {
        %in:3 = "stablehlo.infeed"(%token) {infeed_config = "inputs"}
            : (!stablehlo.token) -> (tensor<2x3xf32>, tensor<2x3xf32>, !stablehlo.token)
        %sum = stablehlo.add %in#0, %in#1 : tensor<2x3xf32>
        %t1 = "stablehlo.outfeed"(%sum, %in#2) {outfeed_config = "sums"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %t2 = "stablehlo.send"(%sum, %t1) {
          channel_handle = #stablehlo.channel_handle<handle = 7, type = 2>,
          is_host_transfer = true
        } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %scale:2 = "stablehlo.recv"(%t2) {
          channel_handle = #stablehlo.channel_handle<handle = 8, type = 3>,
          is_host_transfer = true
        } : (!stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token)
        %scaled = stablehlo.multiply %sum, %scale#0 : tensor<2x3xf32>
        return %scaled, %scale#1 : tensor<2x3xf32>, !stablehlo.token
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));

  MLIRContext *ctx = &context;
  auto list = IREE::Util::ListType::get(IREE::Util::VariantType::get(ctx));
  auto buffer = IREE::Util::BufferType::get(ctx);
  auto i64 = IntegerType::get(ctx, 64);
  auto functionType = [&](ArrayRef<Type> inputs, ArrayRef<Type> results) {
    return FunctionType::get(ctx, inputs, results);
  };
  auto fence = IREE::HAL::FenceType::get(ctx);
  const std::pair<StringRef, FunctionType> imports[] = {
      {"stablehlo_io.infeed_async",
       functionType({buffer, fence, fence}, {list})},
      {"stablehlo_io.outfeed_async",
       functionType({buffer, list, fence, fence}, {})},
      {"stablehlo_io.send_async",
       functionType({i64, i64, list, fence, fence}, {})},
      {"stablehlo_io.recv_async",
       functionType({i64, i64, fence, fence}, {list})},
  };
  for (auto [name, type] : imports) {
    auto import = module->lookupSymbol<IREE::Util::FuncOp>(name);
    ASSERT_TRUE(import) << name.str();
    EXPECT_TRUE(import.isDeclaration());
    EXPECT_TRUE(import->hasAttr("iree.abi.stub")) << name.str();
    EXPECT_EQ(import.getFunctionType(), type) << name.str();
  }

  // The entry takes its invocation wait last and returns its completion last.
  auto step = module->lookupSymbol<IREE::Util::FuncOp>("step");
  ASSERT_TRUE(step);
  FunctionType stepType = step.getFunctionType();
  ASSERT_EQ(stepType.getNumInputs(), 2u);
  EXPECT_EQ(stepType.getInput(0), fence);
  EXPECT_TRUE(step.getArgAttr(1, "iree.abi.invocation_wait"));
  ASSERT_EQ(stepType.getNumResults(), 3u);
  EXPECT_TRUE(step.getResultAttr(2, "iree.abi.completion"));
  SmallVector<StringRef> order;
  step.walk([&](Operation *op) {
    EXPECT_FALSE(isa<IREE::HAL::FenceAwaitOp>(op));
    if (auto call = dyn_cast<IREE::Util::CallOp>(op)) {
      order.push_back(call.getCallee());
    }
    EXPECT_NE(op->getName().getDialectNamespace(), "stablehlo");
  });
  EXPECT_EQ(order, (SmallVector<StringRef>{"stablehlo_io.infeed_async",
                                           "stablehlo_io.outfeed_async",
                                           "stablehlo_io.send_async",
                                           "stablehlo_io.recv_async"}));
}

TEST_F(TargetPipelineTest, TokenOnlyHostStreamingKeepsTheImportSignatures) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @step(%token: !stablehlo.token) -> !stablehlo.token {
        %t0 = "stablehlo.infeed"(%token) {infeed_config = "tick"}
            : (!stablehlo.token) -> !stablehlo.token
        %t1 = "stablehlo.outfeed"(%t0) {outfeed_config = "tock"}
            : (!stablehlo.token) -> !stablehlo.token
        %t2 = "stablehlo.send"(%t1) {
          channel_handle = #stablehlo.channel_handle<handle = 7, type = 2>,
          is_host_transfer = true
        } : (!stablehlo.token) -> !stablehlo.token
        %t3 = "stablehlo.recv"(%t2) {
          channel_handle = #stablehlo.channel_handle<handle = 8, type = 3>,
          is_host_transfer = true
        } : (!stablehlo.token) -> !stablehlo.token
        return %t3 : !stablehlo.token
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension)));
  ASSERT_TRUE(succeeded(verify(*module)));

  MLIRContext *ctx = &context;
  auto list = IREE::Util::ListType::get(IREE::Util::VariantType::get(ctx));
  auto buffer = IREE::Util::BufferType::get(ctx);
  auto i64 = IntegerType::get(ctx, 64);
  auto functionType = [&](ArrayRef<Type> inputs, ArrayRef<Type> results) {
    return FunctionType::get(ctx, inputs, results);
  };
  auto fence = IREE::HAL::FenceType::get(ctx);
  const std::pair<StringRef, FunctionType> imports[] = {
      {"stablehlo_io.infeed_async",
       functionType({buffer, fence, fence}, {list})},
      {"stablehlo_io.outfeed_async",
       functionType({buffer, list, fence, fence}, {})},
      {"stablehlo_io.send_async",
       functionType({i64, i64, list, fence, fence}, {})},
      {"stablehlo_io.recv_async",
       functionType({i64, i64, fence, fence}, {list})},
  };
  for (auto [name, type] : imports) {
    auto import = module->lookupSymbol<IREE::Util::FuncOp>(name);
    ASSERT_TRUE(import) << name.str();
    EXPECT_EQ(import.getFunctionType(), type) << name.str();
  }
}

// Returns the fences |fence| joins, itself when it joins none.
static SmallVector<Value> getJoinedFences(Value fence) {
  SmallVector<Value> pending{fence};
  llvm::DenseSet<Value> visited;
  SmallVector<Value> leaves;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!visited.insert(value).second) {
      continue;
    }
    if (auto join = value.getDefiningOp<IREE::HAL::FenceJoinOp>()) {
      llvm::append_range(pending, join.getFences());
    } else {
      leaves.push_back(value);
    }
  }
  return leaves;
}

// Compiles |source| to the ABI phase and checks the call to the native
// effects.token_if import in @step: its wait joins the signals of the outfeeds
// whose configs are in |consumed| and none of |unrelated|, no host wait comes
// before it, and its completion is awaited after it.
static void expectSynchronousCallWaits(StringRef source,
                                       ArrayRef<StringRef> consumed,
                                       ArrayRef<StringRef> unrelated) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  ASSERT_TRUE(succeeded(runInputPipeline(*module, extension, "stablehlo", {},
                                         IREEVMPipelinePhase::ABI)));

  auto step = module->lookupSymbol<IREE::Util::FuncOp>("step");
  ASSERT_TRUE(step);
  llvm::StringMap<Value> outfeedSignals;
  IREE::Util::CallOp effect;
  bool awaitedBefore = false;
  bool awaitedAfter = false;
  step.walk([&](Operation *op) {
    if (auto call = dyn_cast<IREE::Util::CallOp>(op)) {
      if (call.getCallee() == "stablehlo_io.outfeed_async") {
        auto config =
            call.getOperand(0).getDefiningOp<IREE::Util::BufferConstantOp>();
        ASSERT_TRUE(config);
        outfeedSignals[cast<StringAttr>(config.getValue()).getValue()] =
            call.getOperands().back();
      } else if (call.getCallee() == "effects.token_if") {
        effect = call;
      }
    } else if (auto await = dyn_cast<IREE::HAL::FenceAwaitOp>(op)) {
      if (!effect) {
        awaitedBefore = true;
      } else if (llvm::is_contained(await.getFences(),
                                    effect.getOperands().back())) {
        awaitedAfter = true;
      }
    }
  });
  ASSERT_TRUE(effect);
  EXPECT_FALSE(awaitedBefore);
  EXPECT_TRUE(awaitedAfter);
  ASSERT_EQ(effect.getNumOperands(), 2u);
  SmallVector<Value> waits = getJoinedFences(effect.getOperand(0));
  for (StringRef config : consumed) {
    ASSERT_TRUE(outfeedSignals.contains(config)) << config.str();
    EXPECT_TRUE(llvm::is_contained(waits, outfeedSignals[config]))
        << config.str();
  }
  for (StringRef config : unrelated) {
    ASSERT_TRUE(outfeedSignals.contains(config)) << config.str();
    EXPECT_FALSE(llvm::is_contained(waits, outfeedSignals[config]))
        << config.str();
  }
}

TEST_F(TargetPipelineTest, HostTransferFeedsSynchronousTokenCallWait) {
  expectSynchronousCallWaits(R"mlir(
    module {
      func.func @step(%x: tensor<2x3xf32>) {
        %t = stablehlo.create_token : !stablehlo.token
        %sent = "stablehlo.outfeed"(%x, %t) {outfeed_config = "before"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %other = "stablehlo.outfeed"(%x, %t) {outfeed_config = "other"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%sent) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_if", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                             {"before"}, {"other"});
}

TEST_F(TargetPipelineTest, JoinedHostTransfersFeedSynchronousTokenCallWait) {
  expectSynchronousCallWaits(R"mlir(
    module {
      func.func @step(%x: tensor<2x3xf32>, %y: tensor<4x5xf32>) {
        %t = stablehlo.create_token : !stablehlo.token
        %a = "stablehlo.outfeed"(%x, %t) {outfeed_config = "a"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %b = "stablehlo.outfeed"(%y, %t) {outfeed_config = "b"}
            : (tensor<4x5xf32>, !stablehlo.token) -> !stablehlo.token
        %c = "stablehlo.outfeed"(%x, %t) {outfeed_config = "c"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %both = stablehlo.after_all %a, %b : !stablehlo.token
        %done = "stablehlo.custom_call"(%both) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_if", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                             {"a", "b"}, {"c"});
}

TEST_F(TargetPipelineTest, SynchronousCallWithoutTransfersSharesWaitingImport) {
  expectSynchronousCallWaits(R"mlir(
    module {
      func.func @step(%x: tensor<2x3xf32>) {
        %t = stablehlo.create_token : !stablehlo.token
        %sent = "stablehlo.outfeed"(%x, %t) {outfeed_config = "before"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%sent) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_if", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
      func.func @plain() {
        %t = stablehlo.create_token : !stablehlo.token
        %done = "stablehlo.custom_call"(%t) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_if", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                             {"before"}, {});
}

// Runs the input pipeline on |source| and expects it to fail with |message|
// among its diagnostics.
static void expectInputDiagnostic(StringRef source, StringRef message) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  SmallVector<std::string> messages;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    messages.push_back(diagnostic.str());
    return success();
  });
  TargetExtension extension;
  EXPECT_TRUE(failed(runInputPipeline(*module, extension)));
  EXPECT_TRUE(llvm::is_contained(messages, message))
      << llvm::join(messages, "\n");
}

TEST_F(TargetPipelineTest,
       HostTransferBesideSynchronousCallWithoutFenceImportIsDiagnosed) {
  expectInputDiagnostic(R"mlir(
    module {
      func.func @step(%x: tensor<2x3xf32>) {
        %t = stablehlo.create_token : !stablehlo.token
        %sent = "stablehlo.outfeed"(%x, %t) {outfeed_config = "before"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%sent) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_plain", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                        "synchronous token custom call "
                        "'test.effect.token_plain' cannot wait on host "
                        "transfers: its handler must call one coarse-fences "
                        "import");
}

TEST_F(TargetPipelineTest,
       HostTransferInTokenSignatureBesideSynchronousCallIsDiagnosed) {
  expectInputDiagnostic(R"mlir(
    module {
      func.func private @send(%t: !stablehlo.token, %x: tensor<2x3xf32>)
          -> !stablehlo.token {
        %sent = "stablehlo.outfeed"(%x, %t) {outfeed_config = "before"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %done = "stablehlo.custom_call"(%sent) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_if", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return %done : !stablehlo.token
      }
      func.func @step(%x: tensor<2x3xf32>) {
        %t = stablehlo.create_token : !stablehlo.token
        %done = func.call @send(%t, %x)
            : (!stablehlo.token, tensor<2x3xf32>) -> !stablehlo.token
        return
      }
    }
  )mlir",
                        "host transfers cannot share a function that has "
                        "token arguments or results with a synchronous token "
                        "custom call");
}

TEST_F(TargetPipelineTest, HostTransferTokenPassedToClosureCallIsDiagnosed) {
  expectInputDiagnostic(R"mlir(
    module {
      func.func private @effect(%t: !stablehlo.token) -> !stablehlo.token {
        %done = "stablehlo.custom_call"(%t) {
          api_version = 4 : i32, backend_config = {},
          call_target_name = "test.effect.token_if", has_side_effect = true
        } : (!stablehlo.token) -> !stablehlo.token
        return %done : !stablehlo.token
      }
      func.func @step(%x: tensor<2x3xf32>) {
        %t = stablehlo.create_token : !stablehlo.token
        %sent = "stablehlo.outfeed"(%x, %t) {outfeed_config = "before"}
            : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
        %done = func.call @effect(%sent)
            : (!stablehlo.token) -> !stablehlo.token
        return
      }
    }
  )mlir",
                        "host transfers cannot share a function with a call "
                        "that passes tokens within a synchronous token "
                        "closure");
}

TEST_F(TargetPipelineTest, AssignsTargetDevicesBeforeInputConversion) {
  DialectRegistry dialects;
  func::registerInlinerExtension(dialects);
  MLIRContext context(dialects);
  context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @main(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
      return %a : tensor<2x3xf32>
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  TargetExtension extension;
  IREE::HAL::TargetOptions halOptions;
  halOptions.targetDevices = {"cpu=local[0]", "npu=local[1]"};
  ASSERT_TRUE(
      succeeded(runInputPipeline(*module, extension, "stablehlo", halOptions)));
  auto targetsAttr =
      (*module)->getAttrOfType<DictionaryAttr>("hal.device.targets");
  ASSERT_TRUE(targetsAttr);
  EXPECT_TRUE(targetsAttr.get("cpu"));
  EXPECT_TRUE(targetsAttr.get("npu"));
}

// Keep observations on each test module so compiler sessions share no test
// state.
struct PluginRecords {
  int64_t preprocessingCalls = 0;
  // The device names the module's effective configuration declares.
  std::vector<std::string> targetNames;
  // The placement the preprocessing pass resolved for each placed composite.
  std::vector<std::string> placements;
};

static PluginRecords getPluginRecords(ModuleOp module) {
  PluginRecords records;
  if (auto count =
          module->getAttrOfType<IntegerAttr>("test.preprocessing_calls")) {
    records.preprocessingCalls = count.getInt();
  }
  if (auto names = module->getAttrOfType<ArrayAttr>("test.target_names")) {
    for (Attribute name : names) {
      records.targetNames.push_back(cast<StringAttr>(name).getValue().str());
    }
  }
  if (auto placements = module->getAttrOfType<ArrayAttr>("test.placements")) {
    for (Attribute placement : placements) {
      records.placements.push_back(
          cast<StringAttr>(placement).getValue().str());
    }
  }
  return records;
}

static void setPluginRecords(ModuleOp module, const PluginRecords &records) {
  Builder builder(module.getContext());
  module->setAttr("test.preprocessing_calls",
                  builder.getI64IntegerAttr(records.preprocessingCalls));
  SmallVector<Attribute> names;
  for (const std::string &name : records.targetNames) {
    names.push_back(builder.getStringAttr(name));
  }
  module->setAttr("test.target_names", builder.getArrayAttr(names));
  SmallVector<Attribute> placements;
  for (const std::string &placement : records.placements) {
    placements.push_back(builder.getStringAttr(placement));
  }
  module->setAttr("test.placements", builder.getArrayAttr(placements));
}

class TestDevice final : public IREE::HAL::TargetDevice {
public:
  IREE::HAL::DeviceTargetAttr
  getDefaultDeviceTarget(MLIRContext *context,
                         const IREE::HAL::TargetRegistry &) const override {
    return IREE::HAL::DeviceTargetAttr::get(
        context, StringAttr::get(context, "test-npu"),
        DictionaryAttr::get(context), {});
  }
};

// Contributes a HAL device and nothing else.
struct DevicePluginSession
    : PluginSession<DevicePluginSession, EmptyPluginOptions,
                    PluginActivationPolicy::Explicit> {
  void populateHALTargetDevices(IREE::HAL::TargetDeviceList &list) override {
    list.add("test-npu", [] { return std::make_shared<TestDevice>(); });
  }
};

// Lowers placed composites to calls on the device the module's effective
// configuration resolves, as a vendor's target-aware preprocessing does.
struct ResolvePlacementsPass final
    : PassWrapper<ResolvePlacementsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ResolvePlacementsPass)
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    PluginRecords records;
    records.preprocessingCalls =
        getPluginRecords(module).preprocessingCalls + 1;
    FailureOr<llvm::StringSet<>> names =
        collectAndVerifyCompositeTargetNames(module);
    if (failed(names)) {
      return signalPassFailure();
    }
    for (const auto &name : *names) {
      records.targetNames.push_back(name.getKey().str());
    }
    llvm::sort(records.targetNames);
    SmallVector<mlir::stablehlo::CompositeOp> composites;
    module.walk(
        [&](mlir::stablehlo::CompositeOp op) { composites.push_back(op); });
    SymbolTableCollection symbols;
    for (mlir::stablehlo::CompositeOp op : composites) {
      FailureOr<IREE::Stream::AffinityAttr> affinity =
          parseAndVerifyCompositeAffinity(op);
      if (failed(affinity)) {
        return signalPassFailure();
      }
      if (!*affinity) {
        continue;
      }
      FailureOr<CompositePlacementResolution> resolution =
          resolveCompositePlacement(module, *affinity, *names, symbols);
      if (failed(resolution)) {
        return signalPassFailure();
      }
      std::string placement;
      llvm::raw_string_ostream os(placement);
      if (resolution->affinity) {
        os << resolution->affinity;
      }
      records.placements.push_back(placement);
      OpBuilder builder(op);
      auto call =
          func::CallOp::create(builder, op.getLoc(), op.getDecompositionAttr(),
                               op.getResultTypes(), op.getInputs());
      if (resolution->affinity) {
        call->setAttr("stream.affinity", resolution->affinity);
      }
      op.replaceAllUsesWith(call.getResults());
      op.erase();
    }
    setPluginRecords(module, records);
  }
};

// Configures target-aware input preprocessing for devices another plugin
// contributes.
struct PreprocessingPluginSession
    : PluginSession<PreprocessingPluginSession, EmptyPluginOptions,
                    PluginActivationPolicy::Explicit> {
  void extendInputConversionPreprocessingPassPipeline(
      OpPassManager &manager, InputDialectOptions::Type) override {
    manager.addPass(std::make_unique<ResolvePlacementsPass>());
  }
};

class PluginCompositionTest : public ::testing::Test {
protected:
  void SetUp() override {
    plugins.registerPlugin<DevicePluginSession>("test_device_plugin");
    plugins.registerPlugin<PreprocessingPluginSession>(
        "test_preprocessing_plugin");
    options.plugins = {"test_device_plugin", "test_preprocessing_plugin"};
    session = std::make_unique<PluginManagerSession>(plugins, binder, options);
    ASSERT_TRUE(succeeded(session->initializePlugins()));
    context.loadDialect<func::FuncDialect, mlir::stablehlo::StablehloDialect,
                        IREE::HAL::HALDialect>();
    ASSERT_TRUE(succeeded(session->activatePlugins(&context)));
    IREE::HAL::TargetDeviceList devices;
    session->populateHALTargetDevices(devices);
    targets.mergeFrom(devices);
  }

  LogicalResult compile(StringRef source,
                        const IREE::HAL::TargetOptions &halOptions) {
    module = parseSourceString<ModuleOp>(source, &context);
    if (!module) {
      return failure();
    }
    IREEVMPipelineHooks hooks;
    hooks.pipelineExtensions = session.get();
    // Preprocessing runs whatever the input type.
    InputDialectOptions inputOptions;
    inputOptions.inputTypeMnemonic = "none";
    PassManager manager(&context);
    buildIREEPrecompileTransformPassPipeline(
        targets, {}, {}, inputOptions, {}, {}, {}, {}, {}, halOptions, hooks,
        manager, IREEVMPipelinePhase::Start, IREEVMPipelinePhase::Input);
    return manager.run(*module);
  }

  PluginManager plugins;
  OptionsBinder binder = OptionsBinder::local();
  PluginManagerOptions options;
  std::unique_ptr<PluginManagerSession> session;
  MLIRContext context;
  IREE::HAL::TargetRegistry targets;
  OwningOpRef<ModuleOp> module;
};

// A composite the frontend placed on the vendor device `npu`.
constexpr const char *kPlacedBody = R"mlir(
    func.func @main(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
      %r = stablehlo.composite "vendor.op" %a {
        composite_attributes = {iree.affinity = "#hal.device.affinity<@npu>"},
        decomposition = @vendor_op
      } : (tensor<2x3xf32>) -> tensor<2x3xf32>
      return %r : tensor<2x3xf32>
    }
    func.func private @vendor_op(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
      return %a : tensor<2x3xf32>
    }
)mlir";

static std::string unconfiguredModule() {
  return (Twine("module {") + kPlacedBody + "}").str();
}

static std::string configuredModule() {
  return (Twine("module attributes {hal.device.targets = "
                "{npu = #hal.device.alias<\"test-npu\"> : !hal.device}} {") +
          kPlacedBody + "}")
      .str();
}

TEST_F(PluginCompositionTest, DevicePluginContributesItsDevice) {
  EXPECT_TRUE(targets.getTargetDevice("test-npu"));
}

TEST_F(PluginCompositionTest, CommandLineTargetReachesPreprocessing) {
  IREE::HAL::TargetOptions halOptions;
  halOptions.targetDevices = {"npu=test-npu"};
  ASSERT_TRUE(succeeded(compile(unconfiguredModule(), halOptions)));
  EXPECT_EQ(getPluginRecords(*module).preprocessingCalls, 1u);
  EXPECT_EQ(getPluginRecords(*module).targetNames,
            std::vector<std::string>{"npu"});
  EXPECT_EQ(getPluginRecords(*module).placements,
            std::vector<std::string>{"#hal.device.affinity<@npu>"});
}

TEST_F(PluginCompositionTest, ModuleTargetNeedsNoCommandLineDevice) {
  ASSERT_TRUE(succeeded(compile(configuredModule(), {})));
  EXPECT_EQ(getPluginRecords(*module).preprocessingCalls, 1u);
  EXPECT_EQ(getPluginRecords(*module).targetNames,
            std::vector<std::string>{"npu"});
  EXPECT_EQ(getPluginRecords(*module).placements,
            std::vector<std::string>{"#hal.device.affinity<@npu>"});
}

TEST_F(PluginCompositionTest, ModuleTargetTakesPrecedenceOverCommandLine) {
  IREE::HAL::TargetOptions halOptions;
  halOptions.targetDevices = {"cpu=local"};
  halOptions.defaultDevice = "cpu";
  ASSERT_TRUE(succeeded(compile(configuredModule(), halOptions)));
  EXPECT_EQ(getPluginRecords(*module).targetNames,
            std::vector<std::string>{"npu"});
  EXPECT_EQ(getPluginRecords(*module).placements,
            std::vector<std::string>{"#hal.device.affinity<@npu>"});
}

TEST_F(PluginCompositionTest,
       CommandLineTargetWithoutVendorDeviceLeavesItUnplaced) {
  IREE::HAL::TargetOptions halOptions;
  halOptions.targetDevices = {"cpu=local"};
  ASSERT_TRUE(succeeded(compile(unconfiguredModule(), halOptions)));
  EXPECT_EQ(getPluginRecords(*module).targetNames,
            std::vector<std::string>{"cpu"});
  EXPECT_EQ(getPluginRecords(*module).placements, std::vector<std::string>{""});
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
