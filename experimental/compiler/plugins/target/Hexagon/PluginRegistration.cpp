// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonSession.h"

extern "C" bool iree_register_compiler_plugin_hal_target_hexagon(
    mlir::iree_compiler::PluginRegistrar *registrar) {
  return mlir::iree_compiler::hexagon::target::registerHexagonPlugin(registrar);
}
