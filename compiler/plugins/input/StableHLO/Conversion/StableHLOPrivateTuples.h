// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOPRIVATETUPLES_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOPRIVATETUPLES_H_

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
class Pass;
class ModuleOp;
class DialectRegistry;

namespace iree_compiler::stablehlo {

// Flattens tensor-tuple carriers in private direct-call functions while
// preserving tuple values at StableHLO custom-call boundaries.
std::unique_ptr<Pass>
createNormalizeStableHLOPrivateTuplesPass(std::vector<std::string> targetNames);
LogicalResult
normalizeStableHLOPrivateTuples(ModuleOp module,
                                llvm::ArrayRef<std::string> targetNames);
// Flattens tensor tuples in the call closure of functions with
// `stream.affinity`.
LogicalResult normalizeStableHLOPlacedFunctionTuples(ModuleOp module);
void registerStableHLOPrivateTupleDialects(DialectRegistry &registry);

// Per-slot attributes of a converted func.func signature; null keeps them.
using SlotAttrConversion =
    std::function<FailureOr<ArrayAttr>(func::FuncOp, const TypeConverter &)>;

// Adds 1:N conversions that flatten stablehlo.tuple and get_tuple_element and
// convert func.func signatures and bodies. Tuple ops are flattened only where
// `flattens` holds for the tuple type; `argAttrs` and `resultAttrs` remap the
// signature's per-slot attributes.
void populateTupleFlatteningPatterns(const TypeConverter &converter,
                                     RewritePatternSet &patterns,
                                     std::function<bool(Type)> flattens,
                                     SlotAttrConversion argAttrs,
                                     SlotAttrConversion resultAttrs);

// Rebuilds a value of `type` with stablehlo.tuple ops from its depth-first
// non-tuple leaves, consuming `leaves` from `nextLeaf`.
Value buildTupleFromLeaves(Type type, ValueRange leaves, size_t &nextLeaf,
                           Location loc, OpBuilder &builder);

} // namespace iree_compiler::stablehlo
} // namespace mlir

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOPRIVATETUPLES_H_
