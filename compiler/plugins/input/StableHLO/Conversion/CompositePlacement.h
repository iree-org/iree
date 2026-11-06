// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_COMPOSITEPLACEMENT_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_COMPOSITEPLACEMENT_H_

// Flow placement uses the Stream affinity interface implemented by HAL device
// attributes. Using this interface does not introduce Stream operations.
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

// Name of the placement entry in composite_attributes.
inline constexpr StringLiteral kCompositeAffinityName = "iree.affinity";

// Name of the top-level module attribute choosing what happens when no
// requested device is available.
inline constexpr StringLiteral kPlacementPolicyName =
    "iree.stablehlo.placement_policy";

enum class PlacementPolicy {
  // Remark and decompose in the enclosing placement context.
  Fallback,
  // Diagnose and fail.
  Strict,
};

// Returns the placement policy set on `top`, the module the placement pass runs
// on: "fallback" (also when absent) or "strict". Other values, other types and
// the attribute on any module nested in `top` are diagnosed.
FailureOr<PlacementPolicy> parseAndVerifyPlacementPolicy(ModuleOp top);

// Returns the device placement a producer stated for `op`, or null when it
// stated none. The entry holds #hal.device.affinity, #hal.device.promise or
// #hal.device.optimal, as an attribute or as its text: producers such as JAX
// can only pass strings, whose parsing needs the HAL dialect loaded. Anything
// else is diagnosed on `op`.
FailureOr<IREE::Stream::AffinityAttr>
parseAndVerifyCompositeAffinity(mlir::stablehlo::CompositeOp op);

// The part of a requested placement that `module` can honour.
struct CompositePlacementResolution {
  // The request with absent optimal members removed; null when no requested
  // device is declared.
  IREE::Stream::AffinityAttr affinity;
  // The requested leaves that name no declared device, in request order.
  SmallVector<IREE::Stream::AffinityAttr> missing;
};

// Resolves `affinity` against `module`'s effective configuration: a !hal.device
// global, or a hal.device.targets entry for a flat name. Every member is
// validated before any is filtered, so malformed targets, non-device symbols
// and target names colliding with other symbols are diagnosed even beside a
// usable member.
FailureOr<CompositePlacementResolution>
resolveCompositePlacement(ModuleOp module, IREE::Stream::AffinityAttr affinity,
                          SymbolTableCollection &symbols);

// Collects the device names declared by hal.device.targets, diagnosing
// malformed targets and names that collide with a non-device symbol.
FailureOr<llvm::StringSet<>>
collectAndVerifyCompositeTargetNames(ModuleOp module);

// As above, with `targetNames` from collectAndVerifyCompositeTargetNames
// computed once.
FailureOr<CompositePlacementResolution>
resolveCompositePlacement(ModuleOp module, IREE::Stream::AffinityAttr affinity,
                          const llvm::StringSet<> &targetNames,
                          SymbolTableCollection &symbols);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_COMPOSITEPLACEMENT_H_
