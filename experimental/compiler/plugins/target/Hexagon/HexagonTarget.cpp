// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/Target/TargetRegistry.h"
#include "iree/compiler/PluginAPI/Client.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

class HexagonTargetDevice final : public TargetDevice {
 public:
  DeviceTargetAttr getDefaultDeviceTarget(
      MLIRContext *context,
      const TargetRegistry &targetRegistry) const override {
    auto backend = targetRegistry.getTargetBackend("hexagon");
    if (!backend) {
      return {};
    }
    Builder builder(context);
    SmallVector<ExecutableTargetAttr> targets;
    backend->getDefaultExecutableTargets(
        context, "hexagon", builder.getDictionaryAttr({}), targets);
    return DeviceTargetAttr::get(context, builder.getStringAttr("hexagon"), {},
                                 targets);
  }

  Value buildDeviceTargetMatch(Location loc, Value device,
                               DeviceTargetAttr target,
                               OpBuilder &builder) const override {
    return DeviceTargetAttr::buildDeviceIDAndExecutableFormatsMatch(
        loc, device, "hexagon*", target.getExecutableTargets(), builder);
  }
};

struct UnsupportedTranslationPass final
    : PassWrapper<UnsupportedTranslationPass,
                  OperationPass<ExecutableVariantOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnsupportedTranslationPass)
  void runOnOperation() override {
    getOperation().emitOpError(
        "Hexagon executable lowering is not implemented");
    signalPassFailure();
  }
};

class HexagonTargetBackend final : public TargetBackend {
 public:
  std::string getLegacyDefaultDeviceID() const override { return "hexagon"; }

  void getDefaultExecutableTargets(
      MLIRContext *context, StringRef deviceID, DictionaryAttr deviceConfig,
      SmallVectorImpl<ExecutableTargetAttr> &targets) const override {
    Builder builder(context);
    targets.push_back(
        ExecutableTargetAttr::get(context, builder.getStringAttr("hexagon"),
                                  builder.getStringAttr("embedded-elf-hexagon"),
                                  builder.getDictionaryAttr({})));
  }

  void buildTranslationPassPipeline(ExecutableTargetAttr target,
                                    OpPassManager &passManager) override {
    passManager.addPass(std::make_unique<UnsupportedTranslationPass>());
  }

  LogicalResult serializeExecutable(const SerializationOptions &options,
                                    ExecutableVariantOp variant,
                                    OpBuilder &builder) override {
    return variant.emitOpError(
        "Hexagon executable serialization is not implemented");
  }
};

struct HexagonSession final
    : PluginSession<HexagonSession, EmptyPluginOptions,
                    PluginActivationPolicy::DefaultActivated> {
  void populateHALTargetDevices(TargetDeviceList &targets) override {
    targets.add("hexagon",
                [] { return std::make_shared<HexagonTargetDevice>(); });
  }
  void populateHALTargetBackends(TargetBackendList &targets) override {
    targets.add("hexagon",
                [] { return std::make_shared<HexagonTargetBackend>(); });
  }
};

}  // namespace
}  // namespace mlir::iree_compiler::IREE::HAL

extern "C" bool iree_register_compiler_plugin_hal_target_hexagon(
    mlir::iree_compiler::PluginRegistrar *registrar) {
  registrar->registerPlugin<mlir::iree_compiler::IREE::HAL::HexagonSession>(
      "hal_target_hexagon");
  return true;
}
