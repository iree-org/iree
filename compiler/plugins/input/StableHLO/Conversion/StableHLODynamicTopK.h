// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLODYNAMICTOPK_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLODYNAMICTOPK_H_

#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::stablehlo {
class TargetRegistry;

// Registers stablehlo.dynamic_top_k for ranked integer/floating-point tensors.
// Selects the largest k values along the last dimension, using floating-point
// total order and increasing original indices to break ties. k is a scalar
// signless i32/i64; result indices are signless i32. The call must be pure,
// unencoded and have no backend configuration, layouts or called computations.
// The optional boolean is_stable attribute is accepted; selection is stable.
// Invalid k, mismatched runtime result dimensions and last-axis extents above
// 2**31 fail with FailedPrecondition before allocating the results.
LogicalResult populateDynamicTopKTargetRegistry(TargetRegistry &registry);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLODYNAMICTOPK_H_
