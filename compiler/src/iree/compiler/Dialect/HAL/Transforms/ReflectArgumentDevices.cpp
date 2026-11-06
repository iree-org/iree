// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/Transforms/Passes.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::iree_compiler::IREE::HAL {

#define GEN_PASS_DEF_REFLECTARGUMENTDEVICESPASS
#include "iree/compiler/Dialect/HAL/Transforms/Passes.h.inc"

namespace {

// Returns the device affinity every import of |arg| uses, or null.
static IREE::HAL::DeviceAffinityAttr getImportAffinity(BlockArgument arg) {
  IREE::HAL::DeviceAffinityAttr importAffinity;
  for (Operation *user : arg.getUsers()) {
    auto importOp = dyn_cast<IREE::Stream::TensorImportOp>(user);
    if (!importOp) {
      continue;
    }
    auto affinityAttr = dyn_cast_if_present<IREE::HAL::DeviceAffinityAttr>(
        importOp.getAffinityAttr());
    if (!affinityAttr || (importAffinity && importAffinity != affinityAttr)) {
      return {};
    }
    importAffinity = affinityAttr;
  }
  return importAffinity;
}

// Adds `<name>$argument_devices` returning the device each argument of
// |funcOp| is imported on and names it in the reflection.
static void reflectArgumentDevices(IREE::Util::FuncOp funcOp,
                                   SymbolTable &symbolTable) {
  SmallVector<IREE::HAL::DeviceAffinityAttr> affinities;
  for (BlockArgument arg : funcOp.getArguments()) {
    affinities.push_back(getImportAffinity(arg));
  }
  if (llvm::all_of(affinities, [](auto attr) { return !attr; })) {
    return;
  }

  MLIRContext *context = funcOp.getContext();
  OpBuilder builder(funcOp);
  builder.setInsertionPointAfter(funcOp);
  Location loc = funcOp.getLoc();
  Type deviceType = builder.getType<IREE::HAL::DeviceType>();
  SmallVector<Type> resultTypes(affinities.size(), deviceType);
  auto queryOp = IREE::Util::FuncOp::create(
      builder, loc, (funcOp.getName() + "$argument_devices").str(),
      builder.getFunctionType({}, resultTypes));
  queryOp.setPublic();
  symbolTable.insert(queryOp);
  OpBuilder bodyBuilder = OpBuilder::atBlockBegin(queryOp.addEntryBlock());
  Value none = IREE::Util::NullOp::create(bodyBuilder, loc, deviceType);
  SmallVector<Value> devices;
  for (IREE::HAL::DeviceAffinityAttr affinityAttr : affinities) {
    devices.push_back(affinityAttr ? IREE::HAL::DeviceResolveOp::create(
                                         bodyBuilder, loc,
                                         TypeRange{deviceType}, affinityAttr)
                                         .getResult(0)
                                   : none);
  }
  IREE::Util::ReturnOp::create(bodyBuilder, loc, devices);

  NamedAttrList reflection(
      funcOp->getAttrOfType<DictionaryAttr>("iree.reflection"));
  reflection.set("iree.abi.argument_devices",
                 StringAttr::get(context, queryOp.getName()));
  funcOp->setAttr("iree.reflection", reflection.getDictionary(context));
}

struct ReflectArgumentDevicesPass
    : public IREE::HAL::impl::ReflectArgumentDevicesPassBase<
          ReflectArgumentDevicesPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    // With one device the caller's default device is the import device.
    int deviceCount = 0;
    for (auto globalOp : moduleOp.getOps<IREE::Util::GlobalOpInterface>()) {
      if (isa<IREE::HAL::DeviceType>(globalOp.getGlobalType())) {
        ++deviceCount;
      }
    }
    if (deviceCount < 2) {
      return;
    }
    SymbolTable symbolTable(moduleOp);
    for (auto funcOp : llvm::to_vector(moduleOp.getOps<IREE::Util::FuncOp>())) {
      if (funcOp.isPublic() && funcOp->hasAttr("iree.abi.stub") &&
          !funcOp.isExternal()) {
        reflectArgumentDevices(funcOp, symbolTable);
      }
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::HAL
