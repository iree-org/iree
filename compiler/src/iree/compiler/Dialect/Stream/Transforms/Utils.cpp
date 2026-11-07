// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Stream/Transforms/Utils.h"

#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Encoding/Utils/Utils.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Threading.h"

#define DEBUG_TYPE "iree-stream-transforms-utils"

namespace mlir::iree_compiler::IREE::Stream {

LogicalResult
runOnFunctionLikeOps(ModuleOp moduleOp,
                     llvm::function_ref<LogicalResult(Operation *)> callback) {
  SmallVector<Operation *> functionLikeOps;
  for (Operation &op : moduleOp.getBody()->getOperations()) {
    if (isa<func::FuncOp, IREE::Util::FuncOp, IREE::Util::InitializerOp>(op)) {
      functionLikeOps.push_back(&op);
    }
  }
  return failableParallelForEach(moduleOp.getContext(), functionLikeOps,
                                 callback);
}

SmallVector<Attribute> getBindingLayoutAttrs(TensorDispatchOp dispatchOp) {
  SmallVector<int64_t> tiedOperands(dispatchOp.getNumResults(),
                                    IREE::Util::TiedOpInterface::kUntiedIndex);
  if (std::optional<ArrayAttr> tiedOperandsAttr =
          dispatchOp.getTiedOperands()) {
    tiedOperands =
        llvm::map_to_vector(tiedOperandsAttr.value(), [](Attribute intAttr) {
          return cast<IntegerAttr>(intAttr).getInt();
        });
  }

  SmallVector<Attribute> result(dispatchOp.getOperandEncodings().getValue());
  for (auto [resultEncoding, tiedOperand] : llvm::zip_equal(
           dispatchOp.getResultEncodings().getValue(), tiedOperands)) {
    if (tiedOperand != IREE::Util::TiedOpInterface::kUntiedIndex) {
      continue;
    }
    result.push_back(resultEncoding);
  }

  return result;
}

bool recognizeDispatchEntryPoints(ModuleOp moduleOp, SymbolTable &symbolTable,
                                  TensorDispatchOp dispatchOp) {
  bool result = true;
  dispatchOp.forEachEntryPointAttr([&](SymbolRefAttr entryPoint) {
    if (!result) {
      return;
    }
    auto exportOp = dyn_cast_if_present<ExecutableExportOp>(
        symbolTable.lookupSymbolIn(moduleOp, entryPoint));
    if (!exportOp) {
      result = false;
      return;
    }
    auto executableOp = exportOp->getParentOfType<ExecutableOp>();
    if (!executableOp) {
      result = false;
      return;
    }

    auto funcOp = cast<mlir::FunctionOpInterface>(symbolTable.lookupSymbolIn(
        executableOp.getInnerModule(), exportOp.getSymName()));
    for (auto arg : funcOp.getArguments()) {
      if (!isa<BindingType>(arg.getType())) {
        continue;
      }
      for (Operation *user : arg.getUsers()) {
        auto subspanOp = dyn_cast<BindingSubspanOp>(user);
        if (!subspanOp) {
          result = false;
          return;
        }
        auto encodingTypeInterface =
            dyn_cast<IREE::Encoding::EncodingTypeInterface>(
                subspanOp.getType());
        if (!encodingTypeInterface) {
          result = false;
          return;
        }
      }
    }
  });
  return result;
}

LogicalResult
updateBindingEncodings(FunctionOpInterface funcOp,
                       ArrayRef<Attribute> bindingLayoutTypeAttrs) {
  Region &region = funcOp.getFunctionBody();
  for (auto [arg, newTypeAttr] :
       llvm::zip_equal(region.getArguments(), bindingLayoutTypeAttrs)) {
    if (!isa<BindingType>(arg.getType())) {
      continue;
    }
    auto newType =
        dyn_cast<RankedTensorType>(cast<TypeAttr>(newTypeAttr).getValue());
    if (!newType) {
      LLVM_DEBUG(llvm::dbgs()
                 << "Skip, the new type is not RankedTensorType.\n");
      continue;
    }
    auto encodingAttr = IREE::Encoding::getSerializableAttr(newType);
    if (!encodingAttr) {
      LLVM_DEBUG(llvm::dbgs() << "Skip, the binding layout attribute is not "
                                 "SerializableAttr, which means that the type "
                                 "does not have a valid encoding.\n");
      continue;
    }
    for (Operation *user : arg.getUsers()) {
      auto subspanOp = cast<BindingSubspanOp>(user);
      auto encodingTypeInterface =
          cast<IREE::Encoding::EncodingTypeInterface>(subspanOp.getType());
      subspanOp.getResult().setType(
          encodingTypeInterface.updateEncoding(encodingAttr));
    }
  }
  return success();
}

LogicalResult
duplicateExecutablesPerLayoutVariant(ModuleOp moduleOp,
                                     SymbolTable &symbolTable,
                                     ArrayRef<TensorDispatchOp> candidates) {
  MLIRContext *ctx = moduleOp.getContext();
  IRRewriter rewriter(ctx);

  //===--------------------------------------------------------------------===//
  // Gather per-export [binding layouts] map. A function in an executable can be
  // run with different affinities. The function arguments, where the types are
  // `!stream.binding`, are consumed by `stream.binding.subspan` ops, and the op
  // returns a tensor type. The binding layouts indicate the resolved layouts
  // for those tensor types. The map records the mapping between an export op
  // and the possible binding layouts.
  //===--------------------------------------------------------------------===//
  DenseMap<ExecutableExportOp, SetVector<ArrayAttr>>
      bindingLayoutSetPerExportOp;

  // Records the binding layouts for a dispatch op.
  llvm::MapVector<TensorDispatchOp, SmallVector<Attribute>>
      dispatchOpBindingLayouts;
  for (auto dispatchOp : candidates) {
    SmallVector<Attribute> bindingLayoutAttrs =
        getBindingLayoutAttrs(dispatchOp);
    dispatchOpBindingLayouts[dispatchOp] = bindingLayoutAttrs;
    dispatchOp.forEachEntryPointAttr([&](SymbolRefAttr entryPoint) {
      auto exportOp = cast<ExecutableExportOp>(
          symbolTable.lookupSymbolIn(moduleOp, entryPoint));
      bindingLayoutSetPerExportOp[exportOp].insert(
          rewriter.getArrayAttr(bindingLayoutAttrs));
    });
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Dump of bindingLayoutSetPerExportOp\n";
    for (auto [exportOp, layoutSet] : bindingLayoutSetPerExportOp) {
      llvm::dbgs() << "  ExportOp: " << exportOp.getSymName() << "\n";
      for (auto [idx, attr] : llvm::enumerate(layoutSet)) {
        llvm::dbgs() << "    binding_layouts #" << idx << ": " << attr << "\n ";
      }
    }
  });

  //===--------------------------------------------------------------------===//
  // Duplicate executables for each unique binding layouts.
  //===--------------------------------------------------------------------===//
  // Mapping from [export op, binding layouts] to the executable op. So we can
  // use it to update dispatch sites later on.
  using ExportAndBindingLayouts = std::pair<ExecutableExportOp, ArrayAttr>;
  DenseMap<ExportAndBindingLayouts, ExecutableOp> dispatchSiteToExecutableOp;
  for (auto [exportOp, layoutSet] : bindingLayoutSetPerExportOp) {
    int64_t dupId = -1;
    auto executableOp = exportOp->getParentOfType<ExecutableOp>();
    for (ArrayAttr bindingLayoutTypeAttrs : layoutSet) {
      rewriter.setInsertionPointAfter(executableOp);
      ExecutableOp dupOp = executableOp;
      if (dupId != -1) {
        auto symName = std::string(executableOp.getSymName());
        symName += "_dup" + std::to_string(dupId);
        dupOp = rewriter.cloneWithoutRegions(executableOp);
        rewriter.modifyOpInPlace(dupOp, [&] {
          dupOp.setSymName(symName);
          IRMapping mapping;
          executableOp.getRegion().cloneInto(&dupOp.getRegion(), mapping);
        });
      }

      // Update the binding encodings within the cloned executable op.
      auto funcOp = cast<mlir::FunctionOpInterface>(symbolTable.lookupSymbolIn(
          dupOp.getInnerModule(), exportOp.getSymName()));
      if (failed(updateBindingEncodings(funcOp,
                                        bindingLayoutTypeAttrs.getValue()))) {
        return funcOp->emitOpError("failed to update encodings for bindings");
      }
      dispatchSiteToExecutableOp[ExportAndBindingLayouts(
          exportOp, bindingLayoutTypeAttrs)] = dupOp;
      dupId++;
    }
  }

  //===--------------------------------------------------------------------===//
  // Update dispatch sites, i.e., point dispatch entry points to corresponding
  // duplicated executables.
  //===--------------------------------------------------------------------===//
  for (auto dispatchOp : candidates) {
    SmallVector<Attribute> newEntryPoints;
    SmallVector<Attribute> bindingLayoutAttrs =
        dispatchOpBindingLayouts[dispatchOp];
    dispatchOp.forEachEntryPointAttr([&](SymbolRefAttr entryPoint) {
      auto exportOp = cast<ExecutableExportOp>(
          symbolTable.lookupSymbolIn(moduleOp, entryPoint));
      auto info = ExportAndBindingLayouts(
          exportOp, rewriter.getArrayAttr(bindingLayoutAttrs));
      assert(dispatchSiteToExecutableOp.count(info));

      auto executableOp = dispatchSiteToExecutableOp[info];
      auto newSym = SymbolRefAttr::get(executableOp.getNameAttr(),
                                       entryPoint.getNestedReferences());
      newEntryPoints.push_back(newSym);
    });

    rewriter.modifyOpInPlace(dispatchOp, [&] {
      dispatchOp.setEntryPointsAttr(rewriter.getArrayAttr(newEntryPoints));
    });
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Slice Packing Utilities
//===----------------------------------------------------------------------===//

std::optional<int64_t> getStaticSliceSize(Value sizeValue) {
  if (auto constantOp = dyn_cast_if_present<arith::ConstantIndexOp>(
          sizeValue.getDefiningOp())) {
    return constantOp.value();
  }
  return std::nullopt;
}

int64_t getMaxAllocationSizeOrUnlimited(
    IREE::Stream::ResourceConfigAttr resourceConfig) {
  int64_t maxAllocationSize = resourceConfig.getMaxAllocationSize();
  return maxAllocationSize > 0 ? maxAllocationSize : INT64_MAX;
}

int64_t StaticSlicePacker::findOffset(int64_t lifetimeStart,
                                      int64_t lifetimeEnd, int64_t size) const {
  static constexpr int64_t UNASSIGNED = INT64_MAX;
  int64_t alignedSize = IREE::Util::align(size, rangeAlignment);
  int64_t bestOffset = UNASSIGNED;
  int64_t bestOffsetFit = UNASSIGNED;

  // Iterate through reservations (sorted by ascending offset) and identify
  // gaps in which the slice will fit. To reduce wastage we want to find the
  // smallest gap.
  int64_t currentOffset = 0;
  for (const auto &reservation : reservations) {
    bool intersects = reservation.lifetimeEnd >= lifetimeStart &&
                      lifetimeEnd >= reservation.lifetimeStart;
    if (!intersects) {
      // Non-overlapping - we can reuse the currentOffset (assuming we find
      // no better place).
      continue;
    }

    // If we found a gap >= the required size and smaller than
    // previous best fit take it.
    int64_t alignedOffset = IREE::Util::align(currentOffset, offsetAlignment);
    if (alignedOffset + alignedSize <= reservation.offset &&
        reservation.offset - alignedOffset < bestOffsetFit) {
      bestOffset = alignedOffset;
      bestOffsetFit = reservation.offset - currentOffset;
    }
    currentOffset =
        std::max(currentOffset, reservation.offset + reservation.alignedSize);
  }
  if (bestOffset == UNASSIGNED) {
    bestOffset = IREE::Util::align(currentOffset, offsetAlignment);
  }
  return bestOffset;
}

int64_t StaticSlicePacker::getTotalSizeWith(int64_t lifetimeStart,
                                            int64_t lifetimeEnd,
                                            int64_t size) const {
  int64_t offset = findOffset(lifetimeStart, lifetimeEnd, size);
  int64_t end = offset + IREE::Util::align(size, rangeAlignment);
  return IREE::Util::align(std::max(highwaterMark, end), rangeAlignment);
}

int64_t StaticSlicePacker::add(int64_t lifetimeStart, int64_t lifetimeEnd,
                               int64_t size) {
  Reservation reservation;
  reservation.lifetimeStart = lifetimeStart;
  reservation.lifetimeEnd = lifetimeEnd;
  reservation.offset = findOffset(lifetimeStart, lifetimeEnd, size);
  reservation.alignedSize = IREE::Util::align(size, rangeAlignment);

  // Insert before the first reservation at the same or a higher offset.
  auto insertionIt = llvm::find_if(reservations, [&](const Reservation &r) {
    return r.offset >= reservation.offset;
  });
  reservations.insert(insertionIt, reservation);

  // Update highwater mark indicating how much memory needs to be allocated
  // for the entire slab.
  highwaterMark =
      std::max(highwaterMark, reservation.offset + reservation.alignedSize);
  return reservation.offset;
}

int64_t StaticSlicePacker::getTotalSize() const {
  return IREE::Util::align(highwaterMark, rangeAlignment);
}

} // namespace mlir::iree_compiler::IREE::Stream
