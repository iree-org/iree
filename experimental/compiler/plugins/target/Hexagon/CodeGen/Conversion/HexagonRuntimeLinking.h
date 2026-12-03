// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_CONVERSION_HEXAGONRUNTIMELINKING_H_
#define IREE_HEXAGON_CODEGEN_CONVERSION_HEXAGONRUNTIMELINKING_H_

#include "llvm/ADT/StringRef.h"

namespace mlir::iree_compiler::hexagon::codegen {

// This is meant to be used as an attribute marker for a hal.executable.variant.
// It will be used during serialization to allow for undefined symbols.
inline constexpr llvm::StringLiteral kNativeRuntimeLinkVariantAttrName =
    "hexagon.native_runtime_linking";

}  // namespace mlir::iree_compiler::hexagon::codegen

#endif  // IREE_HEXAGON_CODEGEN_CONVERSION_HEXAGONRUNTIMELINKING_H_
