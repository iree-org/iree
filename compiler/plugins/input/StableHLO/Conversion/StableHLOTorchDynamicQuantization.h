// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOTORCHDYNAMICQUANTIZATION_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOTORCHDYNAMICQUANTIZATION_H_

#include "mlir/Support/LogicalResult.h"

namespace mlir::stablehlo {
class CompositeOp;
}

namespace mlir::iree_compiler::stablehlo {

class TargetRegistry;

// Shared, non-mutating schema preflight for rewriting and precision validation.
bool matchesTorchDynamicQuantization(::mlir::stablehlo::CompositeOp op);

LogicalResult
populateTorchDynamicQuantizationTargetRegistry(TargetRegistry &registry);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOTORCHDYNAMICQUANTIZATION_H_
