// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_SPECIALIZECOMPOSITEAFFINITIES
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h.inc"

namespace {

constexpr StringLiteral kAffinityName = "stream.affinity";

using PlacedFunction = std::pair<Operation *, Attribute>;

// Clones the unplaced helpers a placed function calls, once per placement, so
// each runs under its caller's affinity; shared originals stay unplaced.
struct SpecializeCompositeAffinities final
    : impl::SpecializeCompositeAffinitiesBase<SpecializeCompositeAffinities> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbolTable(module);
    llvm::DenseMap<PlacedFunction, func::FuncOp> clones;
    llvm::DenseSet<PlacedFunction> visited;
    SmallVector<std::pair<func::FuncOp, IREE::Stream::AffinityAttr>> worklist;
    for (auto funcOp : module.getOps<func::FuncOp>()) {
      if (auto affinity = funcOp->getAttrOfType<IREE::Stream::AffinityAttr>(
              kAffinityName)) {
        worklist.push_back({funcOp, affinity});
      }
    }

    bool failedAny = false;
    auto specializeCall = [&](func::CallOp call) {
      auto callee = symbolTable.lookup<func::FuncOp>(call.getCallee());
      if (!callee) {
        call.emitOpError("calls across symbol tables in placed computation");
        failedAny = true;
        return;
      }
      if (callee.isExternal()) {
        bool tensors =
            llvm::any_of(call->getOperandTypes(), llvm::IsaPred<TensorType>) ||
            llvm::any_of(call->getResultTypes(), llvm::IsaPred<TensorType>);
        if (tensors &&
            !callee->getAttrOfType<UnitAttr>("iree.abi.streamable")) {
          call.emitOpError("opaque tensor call in placed computation");
          failedAny = true;
        }
        return;
      }
      if (auto own = callee->getAttrOfType<IREE::Stream::AffinityAttr>(
              kAffinityName)) {
        call.setNoInline(true);
        worklist.push_back({callee, own});
        return;
      }
      auto affinity = IREE::Stream::AffinityAttr::lookup(call);
      func::FuncOp &clone = clones[{callee, affinity}];
      if (!clone) {
        clone = callee.clone();
        clone.setPrivate();
        clone->setAttr(kAffinityName, affinity);
        symbolTable.insert(clone, ++Block::iterator(callee));
        worklist.push_back({clone, affinity});
      }
      call.setCallee(clone.getSymName());
      call.setNoInline(true);
    };

    while (!worklist.empty()) {
      auto [funcOp, affinity] = worklist.pop_back_val();
      if (!visited.insert({funcOp, affinity}).second) {
        continue;
      }
      funcOp.walk([&](Operation *op) {
        if (isa<func::CallIndirectOp>(op)) {
          op->emitOpError("indirect call in placed computation");
          failedAny = true;
        } else if (auto call = dyn_cast<func::CallOp>(op)) {
          specializeCall(call);
        }
      });
    }

    // Calls from unplaced code into placed functions keep their placement too.
    module.walk([&](func::CallOp call) {
      auto callee = symbolTable.lookup<func::FuncOp>(call.getCallee());
      if (callee && callee->hasAttr(kAffinityName)) {
        call.setNoInline(true);
      }
    });
    if (failedAny || failed(normalizeStableHLOPlacedFunctionTuples(module))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::stablehlo
