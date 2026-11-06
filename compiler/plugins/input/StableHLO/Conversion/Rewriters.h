// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_REWRITERS_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_REWRITERS_H_

#include <cstddef>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler::stablehlo {

//===----------------------------------------------------------------------===//
// General StableHLO/CHLO lowering patterns.
//===----------------------------------------------------------------------===//

/// Collection of rewrite patterns for lowering of StableHLO ops to SCF control
/// flow ops.
void populateLegalizeControlFlowPatterns(MLIRContext *context,
                                         RewritePatternSet *patterns);

/// Collection of rewrite patterns for lowering of StableHLO dim operations.
void populateLegalizeShapeComputationPatterns(MLIRContext *context,
                                              RewritePatternSet *patterns);

//===----------------------------------------------------------------------===//
// IREE-specific patterns.
//===----------------------------------------------------------------------===//

/// Populates the patterns that convert from StableHLO to LinalgExt.
void populateStableHloToLinalgExtConversionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns);

/// Populates patterns that lower StableHLO asynchronous operations.
void populateStableHloAsyncConversionPatterns(MLIRContext *context,
                                              TypeConverter &typeConverter,
                                              RewritePatternSet *patterns);

/// Lowers infeed, outfeed and host send/recv to the asynchronous
/// `stablehlo_io` imports. Import signatures and symbol kinds are validated
/// before transfer arguments or completion IR are built.
void populateStableHloHostTransferConversionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns);

// Optional discovery work counters, excluding symbol resolution and mutation.
struct HostTransferCompletionStats {
  size_t functionBodies = 0;
  size_t callEdges = 0;
  size_t propagatedEdges = 0;
};

/// Adds a trailing entry token argument and completion token result to each
/// function holding a host transfer, directly or through calls, and threads
/// them through calls and scf regions. Existing slot attributes and ties are
/// retained, and the appended completion result is untied. Public functions
/// mark the new slots with iree.abi.invocation_wait and iree.abi.completion.
LogicalResult
threadHostTransferCompletion(ModuleOp module,
                             HostTransferCompletionStats *stats = nullptr);

/// Bounds the fences scf loops carry: a yielded fence that may combine a
/// carried fence with others is replaced by one stablehlo_io.consolidate_async
/// admits and signals after it, unless the carried fences were already
/// reached. Analysis follows CFG/region mappings and per-call helper summaries;
/// unknown provenance is conservative. Each loop is planned before mutation.
LogicalResult consolidateLoopCarriedFences(Operation *root);

/// Validates peer-transfer contracts before the conversion mutates IR.
LogicalResult verifyPeerTransfer(Operation *op);

/// Resolves mesh axes to explicit replica groups, declining invalid references
/// before replacing any group attribute.
LogicalResult flattenMeshAxesReplicaGroups(Operation *root);

/// Populates the patterns that convert from StableHLO collective ops to Flow
/// ops.
void populateStableHloCollectivesConversionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns);

/// Populates patterns that take precedence over the upstream
/// StableHLO-to-Linalg lowerings: ops whose shapes are known only at runtime,
/// pads with negative or interior padding, and gathers and slices with wide or
/// unsigned indices.
void populateDynamicShapeConversionPatterns(MLIRContext *context,
                                            TypeConverter &typeConverter,
                                            RewritePatternSet *patterns);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_REWRITERS_H_
