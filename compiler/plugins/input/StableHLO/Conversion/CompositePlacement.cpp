// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/CompositePlacement.h"

#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/HAL/Target/TargetOptions.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/AsmParser/AsmParser.h"

namespace mlir::iree_compiler::stablehlo {

FailureOr<IREE::Stream::AffinityAttr>
parseAndVerifyCompositeAffinity(mlir::stablehlo::CompositeOp op) {
  Attribute entry = op.getCompositeAttributes().get(kCompositeAffinityName);
  if (!entry) {
    return IREE::Stream::AffinityAttr();
  }
  Attribute affinity = entry;
  if (auto text = dyn_cast<StringAttr>(entry)) {
    // The parser reports its own error; the diagnostic below names the entry.
    affinity = parseAttribute(text.getValue(), op.getContext());
  }
  if (!isa_and_present<IREE::HAL::DeviceAffinityAttr,
                       IREE::HAL::DevicePromiseAttr,
                       IREE::HAL::DeviceOptimalAttr>(affinity)) {
    return op.emitOpError()
           << "expects '" << kCompositeAffinityName
           << "' in composite_attributes to be #hal.device.affinity, "
              "#hal.device.promise or #hal.device.optimal, found "
           << entry;
  }
  return cast<IREE::Stream::AffinityAttr>(affinity);
}

FailureOr<PlacementPolicy> parseAndVerifyPlacementPolicy(ModuleOp top) {
  WalkResult nested = top.walk([&](ModuleOp inner) {
    if (inner != top && inner->hasAttr(kPlacementPolicyName)) {
      inner.emitError() << "'" << kPlacementPolicyName
                        << "' is only accepted on the top-level module";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (nested.wasInterrupted()) {
    return failure();
  }
  Attribute value = top->getAttr(kPlacementPolicyName);
  if (!value) {
    return PlacementPolicy::Fallback;
  }
  auto text = dyn_cast<StringAttr>(value);
  if (text && text.getValue() == "fallback") {
    return PlacementPolicy::Fallback;
  }
  if (text && text.getValue() == "strict") {
    return PlacementPolicy::Strict;
  }
  return top.emitError() << "expects '" << kPlacementPolicyName
                         << "' to be \"fallback\" or \"strict\", found "
                         << value;
}

// Collects the flat device names hal.device.targets declares, validated as HAL
// will materialise them.
FailureOr<llvm::StringSet<>>
collectAndVerifyCompositeTargetNames(ModuleOp module) {
  llvm::StringSet<> names;
  Attribute targetsAttr = module->getAttr("hal.device.targets");
  if (!targetsAttr) {
    return names;
  }
  auto add = [&](StringAttr name, Attribute value) -> LogicalResult {
    if (failed(IREE::HAL::normalizeDeviceTargetAttr(module.getLoc(), value))) {
      return failure();
    }
    if (Operation *existing = SymbolTable::lookupSymbolIn(module, name)) {
      auto global = dyn_cast<IREE::Util::GlobalOpInterface>(existing);
      if (!global || !isa<IREE::HAL::DeviceType>(global.getGlobalType())) {
        return module.emitError() << "hal.device.targets entry '" << name
                                  << "' collides with an existing symbol";
      }
    }
    names.insert(name);
    return success();
  };
  if (failed(IREE::HAL::forEachTargetDevice(module, targetsAttr, add))) {
    return failure();
  }
  return names;
}

FailureOr<CompositePlacementResolution>
resolveCompositePlacement(ModuleOp module, IREE::Stream::AffinityAttr affinity,
                          SymbolTableCollection &symbols) {
  FailureOr<llvm::StringSet<>> targetNames =
      collectAndVerifyCompositeTargetNames(module);
  if (failed(targetNames)) {
    return failure();
  }
  return resolveCompositePlacement(module, affinity, *targetNames, symbols);
}

FailureOr<CompositePlacementResolution>
resolveCompositePlacement(ModuleOp module, IREE::Stream::AffinityAttr affinity,
                          const llvm::StringSet<> &targetNames,
                          SymbolTableCollection &symbols) {
  // A declared symbol must be a device global; only flat names can still be
  // targets awaiting materialisation.
  auto isDeclared = [&](SymbolRefAttr ref) -> FailureOr<bool> {
    Operation *symbol = symbols.lookupSymbolIn(module, ref);
    if (!symbol) {
      return ref.getNestedReferences().empty() &&
             targetNames.contains(ref.getRootReference().getValue());
    }
    auto global = dyn_cast<IREE::Util::GlobalOpInterface>(symbol);
    if (!global || !isa<IREE::HAL::DeviceType>(global.getGlobalType())) {
      return symbol->emitError() << "placement names " << ref
                                 << ", which is not a !hal.device global";
    }
    return true;
  };
  auto isLeafDeclared = [&](IREE::Stream::AffinityAttr leaf) {
    if (auto device = dyn_cast<IREE::HAL::DeviceAffinityAttr>(leaf)) {
      return isDeclared(device.getDevice());
    }
    return isDeclared(FlatSymbolRefAttr::get(
        cast<IREE::HAL::DevicePromiseAttr>(leaf).getDevice()));
  };
  auto optimal = dyn_cast<IREE::HAL::DeviceOptimalAttr>(affinity);
  ArrayRef<IREE::Stream::AffinityAttr> leaves =
      optimal ? optimal.getAffinities() : ArrayRef(affinity);
  SmallVector<IREE::Stream::AffinityAttr> retained;
  CompositePlacementResolution resolution;
  for (IREE::Stream::AffinityAttr leaf : leaves) {
    FailureOr<bool> declared = isLeafDeclared(leaf);
    if (failed(declared)) {
      return failure();
    }
    (*declared ? retained : resolution.missing).push_back(leaf);
  }
  if (resolution.missing.empty()) {
    resolution.affinity = affinity;
  } else if (!retained.empty()) {
    resolution.affinity =
        IREE::HAL::DeviceOptimalAttr::get(affinity.getContext(), retained);
  }
  return resolution;
}

} // namespace mlir::iree_compiler::stablehlo
