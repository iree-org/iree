// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"

#include <gtest/gtest.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

struct InsertionCounter final : RewriterBase::Listener {
  void notifyOperationInserted(Operation *, OpBuilder::InsertPoint) override {
    ++insertions;
  }
  int64_t insertions = 0;
};

class ConversionPreflightTest : public testing::Test {
protected:
  void SetUp() override {
    context.loadDialect<func::FuncDialect, arith::ArithDialect,
                        linalg::LinalgDialect, scf::SCFDialect,
                        tensor::TensorDialect, quant::QuantDialect,
                        IREE::Flow::FlowDialect, IREE::HAL::HALDialect,
                        IREE::Stream::StreamDialect, IREE::Util::UtilDialect,
                        mlir::stablehlo::StablehloDialect>();
  }

  using PopulatePatterns = void (*)(MLIRContext *, TypeConverter &,
                                    RewritePatternSet *);

  // Only the selected conversion can insert IR: operand types are unchanged
  // by these test converters, so the driver needs no input materialization.
  template <typename Op>
  void expectDeclineWithoutMutation(StringRef source, TypeConverter &converter,
                                    PopulatePatterns populate) {
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));
    std::string before;
    llvm::raw_string_ostream beforeStream(before);
    module->print(beforeStream);
    RewritePatternSet patterns(&context);
    populate(&context, converter, &patterns);
    ConversionTarget target(context);
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addIllegalOp<Op>();
    InsertionCounter counter;
    ConversionConfig config;
    config.allowPatternRollback = false;
    config.listener = &counter;
    ScopedDiagnosticHandler diagnostics(&context,
                                        [](Diagnostic &) { return success(); });
    EXPECT_TRUE(failed(
        applyPartialConversion(*module, target, std::move(patterns), config)));
    EXPECT_EQ(counter.insertions, 0);
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    EXPECT_EQ(after, before);
  }

  template <typename Op>
  void expectImportConflict(StringRef declaration, StringRef operation) {
    std::string source = "module {\n" + declaration.str() +
                         "\nfunc.func @reject(%token: !stablehlo.token, "
                         "%input: tensor<2xf32>) {\n" +
                         operation.str() + "\nreturn\n}\n}";
    TypeConverter converter;
    converter.addConversion([](Type type) { return type; });
    expectDeclineWithoutMutation<Op>(
        source, converter, populateStableHloHostTransferConversionPatterns);
  }

  MLIRContext context;
};

TEST_F(ConversionPreflightTest,
       BroadcastRejectsLaterOperandBeforeChannelCreation) {
  TypeConverter converter;
  converter.addConversion([](Type type) { return type; });
  expectDeclineWithoutMutation<mlir::stablehlo::CollectiveBroadcastOp>(
      R"mlir(
    func.func @reject(%a: tensor<2xf32>,
                      %b: tensor<3x!quant.uniform<i8:f32, 0.5>>) {
      %r:2 = "stablehlo.collective_broadcast"(%a, %b) {
        replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
      } : (tensor<2xf32>, tensor<3x!quant.uniform<i8:f32, 0.5>>)
          -> (tensor<2xf32>, tensor<3x!quant.uniform<i8:f32, 0.5>>)
      return
    }
  )mlir",
      converter, populateStableHloCollectivesConversionPatterns);
}

TEST_F(ConversionPreflightTest, OutfeedImportConflictPrecedesTensorExports) {
  expectImportConflict<mlir::stablehlo::OutfeedOp>(
      "func.func private @stablehlo_io.outfeed_async(i32)", R"mlir(
        %r = "stablehlo.outfeed"(%input, %token) {outfeed_config = ""}
          : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
      )mlir");
}

TEST_F(ConversionPreflightTest, InfeedImportConflictPrecedesConfigAndFence) {
  expectImportConflict<mlir::stablehlo::InfeedOp>(
      "func.func private @stablehlo_io.infeed_async(i32)", R"mlir(
        %r:2 = "stablehlo.infeed"(%token) {infeed_config = ""}
          : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
      )mlir");
}

TEST_F(ConversionPreflightTest, SendImportConflictPrecedesChannelArguments) {
  expectImportConflict<mlir::stablehlo::SendOp>(
      "func.func private @stablehlo_io.send_async(i32)", R"mlir(
        %r = "stablehlo.send"(%input, %token) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
          is_host_transfer = true
        } : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
      )mlir");
}

TEST_F(ConversionPreflightTest, RecvImportConflictPrecedesChannelArguments) {
  expectImportConflict<mlir::stablehlo::RecvOp>(
      "func.func private @stablehlo_io.recv_async(i32)", R"mlir(
        %r:2 = "stablehlo.recv"(%token) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 3>,
          is_host_transfer = true
        } : (!stablehlo.token) -> (tensor<2xf32>, !stablehlo.token)
      )mlir");
}

TEST_F(ConversionPreflightTest, ImportNameOccupiedByGlobalIsRejected) {
  expectImportConflict<mlir::stablehlo::OutfeedOp>(
      "util.global private @stablehlo_io.outfeed_async : i32", R"mlir(
        %r = "stablehlo.outfeed"(%input, %token) {outfeed_config = ""}
          : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
      )mlir");
}

constexpr StringLiteral kAsyncSlice = R"mlir(
  func.func @slice(%input: tensor<4xui32>) {
    %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<4xui32>):
      %r = "stablehlo.slice"(%x) {start_indices = array<i64: 0>,
        limit_indices = array<i64: 2>, strides = array<i64: 1>}
        : (tensor<4xui32>) -> tensor<2xui32>
      "stablehlo.return"(%r) : (tensor<2xui32>) -> ()
    }) : (tensor<4xui32>) -> !stablehlo.future<tensor<2xui32>>
    return
  }
)mlir";

TEST_F(ConversionPreflightTest, UnsupportedAsyncPayloadDeclinesBeforeCloning) {
  TypeConverter converter;
  converter.addConversion([](Type type) { return type; });
  converter.addConversion([&](RankedTensorType type) -> Type {
    return type.getShape() == ArrayRef<int64_t>{2}
               ? Type(IntegerType::get(&context, 32))
               : Type(type);
  });
  expectDeclineWithoutMutation<mlir::stablehlo::AsyncStartOp>(
      kAsyncSlice, converter, populateStableHloAsyncConversionPatterns);
}

TEST_F(ConversionPreflightTest,
       AsyncPayloadBridgeDoesNotRequireMaterialization) {
  auto module = parseSourceString<ModuleOp>(kAsyncSlice, &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  TypeConverter converter;
  converter.addConversion([](Type type) { return type; });
  converter.addConversion([&](RankedTensorType type) -> Type {
    return type.getShape() == ArrayRef<int64_t>{2}
               ? type.clone(IntegerType::get(&context, 32))
               : type;
  });
  converter.addConversion(
      [&](mlir::stablehlo::FutureType type, SmallVectorImpl<Type> &converted) {
        if (failed(converter.convertTypes(type.getTypes(), converted))) {
          return failure();
        }
        converted.push_back(IREE::HAL::FenceType::get(&context));
        return success();
      });
  RewritePatternSet patterns(&context);
  populateStableHloAsyncConversionPatterns(&context, converter, &patterns);
  ConversionTarget target(context);
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  target.addIllegalOp<mlir::stablehlo::AsyncStartOp>();
  ConversionConfig config;
  config.allowPatternRollback = false;
  ASSERT_TRUE(succeeded(
      applyPartialConversion(*module, target, std::move(patterns), config)));
  ASSERT_TRUE(succeeded(verify(*module)));
  int64_t bridges = 0;
  module->walk([&](UnrealizedConversionCastOp cast) {
    EXPECT_EQ(cast.getNumOperands(), 1u);
    EXPECT_TRUE(
        cast.getOperand(0).getType() ==
        RankedTensorType::get(
            {2}, IntegerType::get(&context, 32, IntegerType::Unsigned)));
    EXPECT_TRUE(cast.getResult(0).getType() ==
                RankedTensorType::get({2}, IntegerType::get(&context, 32)));
    ++bridges;
  });
  EXPECT_EQ(bridges, 1);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
