// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Test-only plugin: lowers nested tuple/token custom calls to native_alias
// coarse-fence imports through the registry preprocessing hook.

#include "compiler/plugins/input/StableHLO/Conversion/CustomCallAndCompositePreprocessing.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "compiler/plugins/input/StableHLO/Conversion/test/TestCustomCallHandlers.h"
#include "iree/compiler/PluginAPI/Client.h"
#include "iree/compiler/PluginAPI/PluginEntryPoint.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

struct NativeAliasTestSession final
    : PluginSession<NativeAliasTestSession, EmptyPluginOptions,
                    PluginActivationPolicy::Explicit> {
  NativeAliasTestSession() {
    auto registerDialects = [](DialectRegistry &dialects) {
      dialects.insert<func::FuncDialect, tensor::TensorDialect>();
    };
    // A plugin that registers nothing would make every test using it vacuous.
    auto require = [](LogicalResult registered, const Twine &name) {
      if (failed(registered)) {
        llvm::report_fatal_error("failed to register " + name);
      }
    };
    for (StringRef name : {"produce", "mutate"}) {
      std::string target = ("test.native_alias." + name).str();
      require(registry.addSynchronousTokenCustomCall(
                  target,
                  test::makeNestedNativeAliasHandler(
                      ("native_alias." + name).str()),
                  registerDialects, TargetRegistry::AliasSupport::Tensor),
              target);
    }
    require(registry.addCustomCall("test.native_alias.mark",
                                   test::makeEffectfulScalarHandler(
                                       "native_alias.mark",
                                       /*returnsValue=*/false, "coarse-fences"),
                                   registerDialects),
            "test.native_alias.mark");
  }

  void extendInputConversionPreprocessingPassPipeline(
      OpPassManager &passManager, InputDialectOptions::Type) override {
    buildCustomCallAndCompositePreprocessingPassPipeline(passManager, registry);
  }

  TargetRegistry registry;
};

} // namespace
} // namespace mlir::iree_compiler::stablehlo

static bool
registerNativeAliasTest(mlir::iree_compiler::PluginRegistrar *registrar) {
  registrar
      ->registerPlugin<mlir::iree_compiler::stablehlo::NativeAliasTestSession>(
          "stablehlo_native_alias_test");
  return true;
}

IREE_DEFINE_COMPILER_PLUGIN(stablehlo_native_alias_test,
                            registerNativeAliasTest, "0.1")
