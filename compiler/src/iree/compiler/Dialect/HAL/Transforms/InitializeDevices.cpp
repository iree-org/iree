// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::HAL {

#define GEN_PASS_DEF_INITIALIZEDEVICESPASS
#include "iree/compiler/Dialect/HAL/Transforms/Passes.h.inc"

namespace {

// Converts an initialized device global to one with a util.initializer that
// performs the device initialization. The initializer is added immediately
// following the global in its parent op.
static void initializeDeviceGlobal(
    IREE::Util::GlobalOpInterface globalOp,
    IREE::HAL::DeviceInitializationAttrInterface initialValue,
    const IREE::HAL::TargetRegistry &targetRegistry) {
  auto loc = globalOp.getLoc();

  // Clear the initial value as we'll be initializing from the initializer.
  globalOp.setGlobalInitialValue({});

  // Build a new util.initializer.
  OpBuilder moduleBuilder(globalOp);
  moduleBuilder.setInsertionPointAfter(globalOp);
  auto initializerOp = IREE::Util::InitializerOp::create(moduleBuilder, loc);
  auto *block = moduleBuilder.createBlock(&initializerOp.getBody());
  auto initializerBuilder = OpBuilder::atBlockBegin(block);

  // Get the device from the attribute builder; note that it may be null.
  Value enumeratedDevice = initialValue.buildDeviceEnumeration(
      loc,
      [&](Location loc, Value device, IREE::HAL::DeviceTargetAttr targetAttr,
          OpBuilder &builder) {
        auto targetDevice =
            targetRegistry.getTargetDevice(targetAttr.getDeviceID());
        return targetDevice ? targetDevice->buildDeviceTargetMatch(
                                  loc, device, targetAttr, builder)
                            : Value{};
      },
      initializerBuilder);

  // Check if the device is null and error out. We could support optional
  // devices that are allowed to be null but don't support that anywhere else in
  // the compiler today and may never want to. If selecting from multiple
  // devices queries can be used to detect what the selected device was and
  // those will be memoized.
  Value nullDevice = IREE::Util::NullOp::create(initializerBuilder, loc,
                                                enumeratedDevice.getType());
  Value isNull = IREE::Util::CmpEQOp::create(initializerBuilder, loc,
                                             enumeratedDevice, nullDevice);
  scf::IfOp::create(
      initializerBuilder, loc, isNull,
      [&](OpBuilder &thenBuilder, Location thenLoc) {
        Value status = arith::ConstantIntOp::create(
            thenBuilder, thenLoc,
            static_cast<int64_t>(IREE::Util::StatusCode::Incompatible), 32);
        std::string str;
        {
          llvm::raw_string_ostream os(str);
          os << "HAL device `" << globalOp.getGlobalName().getValue()
             << "` not found or unavailable: ";
          initialValue.printStatusDescription(os);
        }
        IREE::Util::StatusCheckOkOp::create(thenBuilder, thenLoc, status, str);
        scf::YieldOp::create(thenBuilder, thenLoc);
      });

  // Store the device back to the global to complete initialization.
  globalOp.createStoreOp(loc, enumeratedDevice, initializerBuilder);
  IREE::Util::ReturnOp::create(initializerBuilder, loc);
}

//===----------------------------------------------------------------------===//
// --iree-hal-initialize-devices
//===----------------------------------------------------------------------===//

static void
foldExecutableFormatQueries(IREE::Util::GlobalOpInterface globalOp,
                            IREE::HAL::DeviceTargetAttr targetAttr) {
  auto executableTargets = targetAttr.getExecutableTargets();
  if (globalOp.isGlobalMutable() || executableTargets.empty()) {
    return;
  }
  auto format = executableTargets.front().getFormat().getValue();
  // Selection requires any listed format, not all of them.
  if (!llvm::all_of(executableTargets, [&](auto target) {
        return target.getFormat().getValue() == format;
      })) {
    return;
  }
  auto uses = SymbolTable::getSymbolUses(globalOp, globalOp->getParentOp());
  if (!uses) {
    return;
  }
  for (auto use : *uses) {
    auto loadOp = dyn_cast<IREE::Util::GlobalLoadOpInterface>(use.getUser());
    if (!loadOp) {
      continue;
    }
    for (auto *user :
         llvm::make_early_inc_range(loadOp.getLoadedGlobalValue().getUsers())) {
      auto queryOp = dyn_cast<IREE::HAL::DeviceQueryOp>(user);
      if (!queryOp || queryOp.getCategory() != "hal.executable.format" ||
          queryOp.getKey() != format ||
          !queryOp.getValue().getType().isSignlessInteger(1)) {
        continue;
      }
      OpBuilder builder(queryOp);
      Value trueValue =
          arith::ConstantIntOp::create(builder, queryOp.getLoc(), 1, 1);
      queryOp.replaceAllUsesWith(ValueRange{trueValue, trueValue});
      queryOp.erase();
    }
  }
}

struct InitializeDevicesPass
    : IREE::HAL::impl::InitializeDevicesPassBase<InitializeDevicesPass> {
  using IREE::HAL::impl::InitializeDevicesPassBase<
      InitializeDevicesPass>::InitializeDevicesPassBase;
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    for (auto globalOp : moduleOp.getOps<IREE::Util::GlobalOpInterface>()) {
      auto initialValue =
          dyn_cast_if_present<IREE::HAL::DeviceInitializationAttrInterface>(
              globalOp.getGlobalInitialValue());
      if (initialValue) {
        initializeDeviceGlobal(globalOp, initialValue, *targetRegistry.value);
        if (auto targetAttr =
                dyn_cast<IREE::HAL::DeviceTargetAttr>(initialValue)) {
          foldExecutableFormatQueries(globalOp, targetAttr);
        }
      }
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::HAL
