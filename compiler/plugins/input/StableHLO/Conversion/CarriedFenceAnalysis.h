// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_CARRIEDFENCEANALYSIS_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_CARRIEDFENCEANALYSIS_H_

#include <cstddef>

#include "llvm/ADT/DenseMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::stablehlo {

struct CarriedFenceFacts {
  // May contain timepoints from a fence argument of the analyzed loop body.
  bool holds = false;
  // May combine those timepoints with others; implies holds.
  bool grows = false;
};

// Optional work counters for focused analysis scaling tests. Counts exclude
// symbol resolution, generic solver bookkeeping, and emitted IR.
struct CarriedFenceAnalysisStats {
  size_t helperSummaries = 0;
  size_t helperCallEdges = 0;
  size_t operationVisits = 0;
  size_t regionVisits = 0;
  size_t callInstantiations = 0;
  size_t latticeUpdates = 0;
};

// Computes a read-only snapshot for the requested values. Uses symbolic helper
// summaries instantiated at each call and sparse fixed-point propagation for
// SSA, CFG and structured regions. Unsupported provenance is conservative.
// Fence arguments of body are the carried roots; nested loops start from their
// inits because their own consolidation bounds their backedges. The snapshot
// must be discarded before subsequent loop mutations are analyzed.
FailureOr<llvm::DenseMap<Value, CarriedFenceFacts>>
analyzeLoopCarriedFences(Block &body, ValueRange values,
                         CarriedFenceAnalysisStats *stats = nullptr);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_CARRIEDFENCEANALYSIS_H_
