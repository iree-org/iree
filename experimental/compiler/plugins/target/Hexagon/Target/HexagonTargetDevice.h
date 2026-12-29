// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_HAL_HEXAGONTARGETDEVICE_H_
#define IREE_HEXAGON_HAL_HEXAGONTARGETDEVICE_H_

#include <memory>

#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonOptions.h"
#include "iree/compiler/Dialect/HAL/Target/TargetDevice.h"
namespace mlir::iree_compiler::hexagon::target {

std::shared_ptr<mlir::iree_compiler::IREE::HAL::TargetDevice>
createHexagonTargetDevice(const HexagonOptions& options);

}  // namespace mlir::iree_compiler::hexagon::target

#endif  // IREE_HEXAGON_HAL_HEXAGONTARGETDEVICE_H_
