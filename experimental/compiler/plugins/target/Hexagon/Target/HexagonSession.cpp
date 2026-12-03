// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonSession.h"

#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonOptions.h"
#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonTargetBackend.h"
#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonTargetDevice.h"
#include "iree/compiler/Dialect/HAL/Target/TargetRegistry.h"
#include "iree/compiler/Utils/OptionUtils.h"

namespace mlir::iree_compiler::hexagon::target {
namespace {
namespace HAL = mlir::iree_compiler::IREE::HAL;

struct HexagonSession
    : public mlir::iree_compiler::PluginSession<
          HexagonSession, HexagonOptions,
          mlir::iree_compiler::PluginActivationPolicy::DefaultActivated> {
  void populateHALTargetDevices(HAL::TargetDeviceList &targets) override {
    targets.add("hexagon", [options = options]() {
      return createHexagonTargetDevice(options);
    });
  }

  void populateHALTargetBackends(HAL::TargetBackendList &targets) override {
    targets.add("hexagon", [options = options]() {
      return createHexagonTargetBackend(options);
    });
  }
};

}  // namespace

bool registerHexagonPlugin(mlir::iree_compiler::PluginRegistrar *registrar) {
  registrar->registerPlugin<HexagonSession>("hal_target_hexagon");
  return true;
}

}  // namespace mlir::iree_compiler::hexagon::target

IREE_DEFINE_COMPILER_OPTION_FLAGS(
    ::mlir::iree_compiler::hexagon::target::HexagonOptions);
