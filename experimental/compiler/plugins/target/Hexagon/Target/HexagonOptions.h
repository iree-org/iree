// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_HAL_HEXAGONOPTIONS_H_
#define IREE_HEXAGON_HAL_HEXAGONOPTIONS_H_

#include <string>

#include "iree/compiler/Utils/OptionUtils.h"

namespace mlir::iree_compiler::hexagon::target {

struct HexagonOptions {
  std::string version = "79";
  std::string features = "";
  std::string linker = "";

  void bindOptions(mlir::iree_compiler::OptionsBinder& binder);
};

}  // namespace mlir::iree_compiler::hexagon::target

#endif  // IREE_HEXAGON_HAL_HEXAGONOPTIONS_H_
