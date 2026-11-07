// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOGENERALSELECTANDSCATTER_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOGENERALSELECTANDSCATTER_H_

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

// Builds an iree_linalg_ext.general_select_and_scatter with the window, strides
// and padding of |op|, writing into a |resultType| tensor filled with the
// scalar |init|. Preserves discardable attributes, including placement. The
// select and scatter regions are left empty. Window dimensions must be positive
// constants; empty stride and padding attributes retain the StableHLO defaults.
IREE::LinalgExt::GeneralSelectAndScatterOp createGeneralSelectAndScatter(
    OpBuilder &builder, mlir::stablehlo::SelectAndScatterOp op, Value operand,
    Value source, Value init, RankedTensorType resultType);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOGENERALSELECTANDSCATTER_H_
