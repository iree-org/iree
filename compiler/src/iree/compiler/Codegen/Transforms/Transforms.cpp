// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===- Transforms.cpp - Transformations common to all backends ------------===//
//
// Defines transformations that are common to backends
//
//===----------------------------------------------------------------------===//

#include "iree/compiler/Codegen/Transforms/Transforms.h"
#include <cassert>
#include <cstdint>

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/UKernelOps.h"
#include "iree/compiler/Codegen/Interfaces/HoistableRegionOpInterface.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/ScalableValueBoundsConstraintSet.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/IndexingMapOpInterface.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

#define DEBUG_TYPE "iree-codegen-transforms"

namespace mlir::iree_compiler {

static bool sliceFilter(Operation *op, ValueRange nonIndexComputationOperands,
                        Operation *baseOp) {
  for (auto val : nonIndexComputationOperands) {
    if (op == val.getDefiningOp()) {
      return false;
    }
  }
  if (op->isProperAncestor(baseOp)) {
    return false;
  }
  return !isa<IREE::HAL::InterfaceConstantLoadOp>(op);
}

static SliceAndDynamicDims cloneOffsetsSizesAndStridesImpl(
    OpBuilder &builder, Operation *baseOp,
    ValueRange nonIndexComputationOperands, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides,
    ValueRange dynamicDims) {
  BackwardSliceOptions options;
  options.filter = [&](Operation *op) {
    return sliceFilter(op, nonIndexComputationOperands, baseOp);
  };
  SetVector<Operation *> slice;
  [[maybe_unused]] LogicalResult ret =
      getBackwardSlice(baseOp, &slice, options);
  assert(ret.succeeded());
  IRMapping bvm;
  for (auto origOp : slice) {
    builder.clone(*origOp, bvm);
  }
  auto remapOpFoldResult = [&bvm](ArrayRef<OpFoldResult> ofrs) {
    SmallVector<OpFoldResult> clonedOfrs;
    clonedOfrs.reserve(ofrs.size());
    for (auto ofr : ofrs) {
      if (isa<Attribute>(ofr)) {
        clonedOfrs.push_back(ofr);
      } else {
        clonedOfrs.push_back(bvm.lookupOrDefault(cast<Value>(ofr)));
      }
    }
    return clonedOfrs;
  };
  auto remapValues = [&bvm](ValueRange vals) {
    SmallVector<Value> clonedVals;
    clonedVals.reserve(vals.size());
    for (auto val : vals) {
      clonedVals.push_back(bvm.lookupOrDefault(val));
    }
    return clonedVals;
  };

  SliceAndDynamicDims clonedVals;
  clonedVals.offsets = remapOpFoldResult(offsets);
  clonedVals.sizes = remapOpFoldResult(sizes);
  clonedVals.strides = remapOpFoldResult(strides);
  clonedVals.dynamicDims = remapValues(dynamicDims);
  return clonedVals;
}

SliceAndDynamicDims
cloneOffsetsSizesAndStrides(OpBuilder &builder,
                            IREE::TensorExt::DispatchTensorStoreOp storeOp) {
  return cloneOffsetsSizesAndStridesImpl(
      builder, storeOp, ValueRange{storeOp.getValue(), storeOp.getTarget()},
      storeOp.getMixedOffsets(), storeOp.getMixedSizes(),
      storeOp.getMixedStrides(), storeOp.getTargetDims());
}

SliceAndDynamicDims
cloneOffsetsSizesAndStrides(OpBuilder &builder,
                            IREE::TensorExt::DispatchTensorLoadOp loadOp) {
  return cloneOffsetsSizesAndStridesImpl(
      builder, loadOp, ValueRange{loadOp.getSource()}, loadOp.getMixedOffsets(),
      loadOp.getMixedSizes(), loadOp.getMixedStrides(), loadOp.getSourceDims());
}

template <typename AllocLikeOpType>
std::optional<Value> hoistOneStaticallyBoundAllocation(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder, Location loc,
    MemRefType allocLikeType, ValueRange dynamicSizes,
    std::optional<uint64_t> alignment,
    std::optional<vector::VscaleRange> vscaleRange) {
  IntegerAttr alignmentAttr =
      alignment ? builder.getI64IntegerAttr(alignment.value()) : nullptr;
  // For static case just create a new allocation in the entry block of the same
  // size. No need to insert a subview.
  if (dynamicSizes.empty()) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(&funcOp.getFunctionBody().front());
    Value allocation =
        AllocLikeOpType::create(builder, loc, allocLikeType, alignmentAttr);
    if (std::is_same<AllocLikeOpType, memref::AllocOp>::value) {
      builder.setInsertionPoint(
          funcOp.getFunctionBody().front().getTerminator());
      memref::DeallocOp::create(builder, loc, allocation);
    }
    return allocation;
  }

  Value vscale = nullptr;
  // Use the given vscale range (if provided); otherwise look at the target
  // information.
  if (!vscaleRange.has_value()) {
    auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(funcOp);
    vscaleRange = getVscaleRange(targetAttr);
  }

  auto computeAllocationBound = [&](Value value) -> FailureOr<OpFoldResult> {
    if (vscaleRange.has_value()) {
      // Scalability supported: Allocations could be scalable.
      FailureOr<vector::ConstantOrScalableBound> ub =
          vector::ScalableValueBoundsConstraintSet::computeScalableBound(
              value, std::nullopt, vscaleRange->vscaleMin,
              vscaleRange->vscaleMax, presburger::BoundType::UB);
      if (failed(ub)) {
        return failure();
      }

      if (ub->map.isSingleConstant()) {
        auto constantBound = ub->map.getSingleConstantResult();
        return OpFoldResult(builder.getIndexAttr(constantBound));
      }

      if (!vscale) {
        vscale = vector::VectorScaleOp::create(builder, loc);
      }
      return affine::materializeComputedBound(
          builder, loc, ub->map, {std::make_pair(vscale, std::nullopt)});
    }
    // Non-scalable target: Assume everything is fixed-size.
    auto ub = ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::UB, {value, std::nullopt},
        /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
    if (failed(ub)) {
      return failure();
    }

    return OpFoldResult(builder.getIndexAttr(*ub));
  };

  /// For the dynamic but bounded case, insert an allocation of the shape of the
  /// bounds, and a subview of the required size to be used as a replacement.

  SmallVector<OpFoldResult> allocSizes;
  SmallVector<OpFoldResult> subviewSizes;
  allocSizes.reserve(allocLikeType.getRank());
  subviewSizes.reserve(allocLikeType.getRank());

  Value allocation;
  {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(&funcOp.getFunctionBody().front());

    int index = 0;
    for (auto dimSize : allocLikeType.getShape()) {
      if (ShapedType::isStatic(dimSize)) {
        auto dimSizeAttr = builder.getIndexAttr(dimSize);
        allocSizes.push_back(dimSizeAttr);
        subviewSizes.push_back(dimSizeAttr);
        continue;
      }

      Value dynamicSize = dynamicSizes[index++];
      auto ub = computeAllocationBound(dynamicSize);
      if (failed(ub)) {
        return std::nullopt;
      }

      allocSizes.push_back(*ub);
      subviewSizes.push_back(dynamicSize);
    }

    // Refuse to hoist when the bounded shape is implausibly large. An
    // unconstrained `index` operand carries the trivial type-level upper bound
    // (~2^53), so a single `affine.apply` can turn it into a multi-petabyte
    // static dimension. Materializing that as a static alloca silently
    // overflows the downstream stride/size computation (see #24483); leaving
    // the allocation dynamic lets it be handled or diagnosed later instead.
    constexpr int64_t kMaxHoistedAllocationElements = int64_t(1) << 32;
    int64_t numElements = 1;
    for (OpFoldResult allocSize : allocSizes) {
      std::optional<int64_t> dim = getConstantIntValue(allocSize);
      if (!dim) {
        // A scalable bound (vscale >= 1) only grows the allocation, so the
        // product of the constant bounds is still a valid lower bound.
        continue;
      }
      if (*dim > 0 && numElements > kMaxHoistedAllocationElements / *dim) {
        return std::nullopt;
      }
      numElements *= *dim;
    }

    // FIXME: The `AllocLikeOp::build()` method for OpFoldResult drops the
    // layout, so we have to resolve the static/dynamic values here.
    SmallVector<int64_t> staticShape;
    SmallVector<Value> dynamicSizes;
    dispatchIndexOpFoldResults(allocSizes, dynamicSizes, staticShape);
    auto allocationType = allocLikeType.clone(staticShape);

    allocation = AllocLikeOpType::create(builder, loc, allocationType,
                                         dynamicSizes, alignmentAttr);
  }

  SmallVector<OpFoldResult> offsets(allocLikeType.getRank(),
                                    builder.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(allocLikeType.getRank(),
                                    builder.getIndexAttr(1));
  Value subviewOp = memref::SubViewOp::create(builder, loc, allocation, offsets,
                                              subviewSizes, strides);

  // Cast it back to the original types to prevent consumer op's verification
  // error. It could happen when the consumer op is a memref.subview op.
  if (subviewOp.getType() != allocLikeType) {
    subviewOp = memref::CastOp::create(builder, loc, allocLikeType, subviewOp);
  }

  if (std::is_same<AllocLikeOpType, memref::AllocOp>::value) {
    builder.setInsertionPoint(funcOp.getFunctionBody().front().getTerminator());
    memref::DeallocOp::create(builder, loc, allocation);
  }

  return subviewOp;
}

template <typename AllocLikeOpType>
std::optional<Value> hoistOneStaticallyBoundAllocation(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder,
    AllocLikeOpType allocLikeOp,
    std::optional<vector::VscaleRange> vscaleRange) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(allocLikeOp);
  return hoistOneStaticallyBoundAllocation<AllocLikeOpType>(
      funcOp, builder, allocLikeOp.getLoc(), allocLikeOp.getType(),
      allocLikeOp.getDynamicSizes(), allocLikeOp.getAlignment(), vscaleRange);
}

/// Some uses of a AllocLike can be replaced with a `memref.subview`
/// easily. Other uses (like a use in a `scf.yield` or `func.return`) are
/// non-trivial because of compatibility between types of different SSA values.
static bool isUseReplaceableWithSubview(OpOperand &use) {
  Operation *user = use.getOwner();
  return isa<linalg::LinalgOp, memref::DeallocOp, memref::StoreOp,
             memref::SubViewOp>(user);
}

template <typename AllocLikeOpType>
void hoistStaticallyBoundAllocationsInFunc(
    RewriterBase &rewriter, mlir::FunctionOpInterface funcOp,
    std::optional<vector::VscaleRange> vscaleRange) {
  SmallVector<AllocLikeOpType> allocLikeOps;

  // Collect all allocLikes that are hoistable.
  funcOp.walk([&](AllocLikeOpType allocLikeOp) {
    if (allocLikeOp->getBlock() == &funcOp.getFunctionBody().front()) {
      return;
    }
    if (allocLikeOp.getDynamicSizes().empty()) {
      allocLikeOps.push_back(allocLikeOp);
      return;
    }
    if (llvm::all_of(allocLikeOp->getUses(), [](OpOperand &use) {
          return isUseReplaceableWithSubview(use);
        })) {
      allocLikeOps.push_back(allocLikeOp);
      return;
    }
  });

  // Hoist the allocLikes and replace all uses.
  for (auto allocLikeOp : allocLikeOps) {
    // Record potential memref::DeallocOps to clean up after hoisting occurs.
    SmallVector<memref::DeallocOp> deallocOps;
    for (Operation *user : allocLikeOp->getUsers()) {
      auto dealloc = dyn_cast<memref::DeallocOp>(user);
      if (dealloc) {
        deallocOps.push_back(dealloc);
      }
    }

    LLVM_DEBUG({
      llvm::dbgs() << "Alloca Op : ";
      allocLikeOp->dump();
      int numUses = std::distance(allocLikeOp.getResult().use_begin(),
                                  allocLikeOp.getResult().use_end());
      llvm::dbgs() << " num Uses : " << numUses;
    });
    std::optional<Value> replacement = hoistOneStaticallyBoundAllocation(
        funcOp, rewriter, allocLikeOp, vscaleRange);
    if (!replacement) {
      continue;
    }
    LLVM_DEBUG({
      llvm::dbgs() << "Replacement : ";
      replacement->dump();
    });
    Value replacementVal = replacement.value();
    rewriter.replaceOp(allocLikeOp, replacementVal);

    for (memref::DeallocOp deallocOp : deallocOps) {
      rewriter.eraseOp(deallocOp);
    }
  }
}

/// Explicit instantiations for `hoistStaticallyBoundAllocationsInFunc` and
/// dependent functions.
template std::optional<Value>
hoistOneStaticallyBoundAllocation<memref::AllocOp>(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder, Location loc,
    MemRefType allocLikeType, ValueRange dynamicSizes,
    std::optional<uint64_t> alignment,
    std::optional<vector::VscaleRange> vscaleRange);
template std::optional<Value>
hoistOneStaticallyBoundAllocation<memref::AllocaOp>(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder, Location loc,
    MemRefType allocLikeType, ValueRange dynamicSizes,
    std::optional<uint64_t> alignment,
    std::optional<vector::VscaleRange> vscaleRange);
template std::optional<Value>
hoistOneStaticallyBoundAllocation<memref::AllocOp>(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder,
    memref::AllocOp allocLikeOp,
    std::optional<vector::VscaleRange> vscaleRange);
template std::optional<Value>
hoistOneStaticallyBoundAllocation<memref::AllocaOp>(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder,
    memref::AllocaOp allocLikeOp,
    std::optional<vector::VscaleRange> vscaleRange);
template void hoistStaticallyBoundAllocationsInFunc<memref::AllocOp>(
    RewriterBase &rewriter, mlir::FunctionOpInterface funcOp,
    std::optional<vector::VscaleRange> vscaleRange);
template void hoistStaticallyBoundAllocationsInFunc<memref::AllocaOp>(
    RewriterBase &rewriter, mlir::FunctionOpInterface funcOp,
    std::optional<vector::VscaleRange> vscaleRange);

//===---------------------------------------------------------------------===//
// Lowering `iree_tensor_ext.dispatch.workgroup_count_from_slice` operation.
//===---------------------------------------------------------------------===//

LogicalResult materializeSliceFromOrdinals(
    RewriterBase &rewriter, IRMapping &map, ValueRange workloadVals,
    ArrayRef<IREE::TensorExt::DispatchWorkloadOrdinalOp> ordinals,
    ArrayRef<Operation *> slice) {
  for (auto ordinalOp : ordinals) {
    // Map `tensor_ext.dispatch.workload.ordinal` op with the corresponding
    // workload value.
    int64_t ordinal = ordinalOp.getOrdinal().getSExtValue();
    if (ordinal >= static_cast<int64_t>(workloadVals.size())) {
      return ordinalOp.emitOpError(
          "ordinal number is higher than the number of workloads captured in "
          "the workgroup count region");
    }
    map.map(ordinalOp.getResult(), workloadVals[ordinal]);
  }
  for (auto op : slice) {
    // TODO(#13038) This is a WAR for these ops ending up in workgroup count
    // computation. They should not. Some pre-processing at MaterializeEncoding
    // time might make these go away.
    if (isa<IREE::Codegen::QueryTileSizesOp>(op)) {
      Value constVal =
          arith::ConstantIndexOp::create(rewriter, op->getLoc(), 16);
      for (auto result : op->getResults()) {
        map.map(result, constVal);
      }
      continue;
    }
    // Same WAR as above, but for the lowered ukernel form. When ukernels are
    // enabled, CPULowerToUKernelsPass lowers QueryTileSizesOp to
    // iree_codegen.ukernel.generic before this point.
    if (auto ukernelOp = dyn_cast<IREE::Codegen::UKernelGenericOp>(op)) {
      if (ukernelOp.getUKernelFnName().contains("query_tile_sizes")) {
        Value constVal =
            arith::ConstantIndexOp::create(rewriter, op->getLoc(), 16);
        for (auto result : op->getResults()) {
          map.map(result, constVal);
        }
        continue;
      }
    }

    // TODO(#21317, #21590): Currently, we cannot evaluate `vector.vscale` ops
    // at host-side. Therefore, we map these values to the user-specified
    // constants here at compile-time.
    if (isa<vector::VectorScaleOp>(op)) {
      Value constVal = arith::ConstantIndexOp::create(rewriter, op->getLoc(),
                                                      getUserVscaleValue());
      map.map(op->getResult(0), constVal);
      continue;
    }
    rewriter.clone(*op, map);
  }
  return success();
}

FailureOr<SmallVector<OpFoldResult>> materializeWorkgroupCountComputation(
    RewriterBase &rewriter, mlir::FunctionOpInterface entryPointFn,
    ArrayRef<OpFoldResult> workgroupCount, ValueRange workloadVals) {
  // Compute the backward slice of the workgroup count operations.
  BackwardSliceOptions options;
  SmallVector<IREE::TensorExt::DispatchWorkloadOrdinalOp> leaves;
  options.filter = [&leaves](Operation *op) {
    if (auto ordinalOp =
            dyn_cast<IREE::TensorExt::DispatchWorkloadOrdinalOp>(op)) {
      leaves.push_back(ordinalOp);
      return false;
    }
    return true;
  };
  options.inclusive = true;
  llvm::SetVector<Operation *> slice;
  for (auto ofr : workgroupCount) {
    if (auto val = dyn_cast<Value>(ofr)) {
      [[maybe_unused]] LogicalResult result =
          getBackwardSlice(val, &slice, options);
      assert(result.succeeded());
    }
  }
  // Since there are more than one slices, sort the operations again.
  auto slicedOps = llvm::to_vector(slice);
  mlir::computeTopologicalSorting(slicedOps);

  // Insert the slice into workgroup count region with all ordinal operations
  // replaced with the corresponding workload values.
  IRMapping map;
  if (failed(materializeSliceFromOrdinals(rewriter, map, workloadVals, leaves,
                                          slicedOps))) {
    return failure();
  }
  SmallVector<OpFoldResult> results;
  // Since the workgroup count at HAL level is in x, y, z form, process the
  // workload in reverse.
  for (auto ofr : llvm::reverse(workgroupCount)) {
    if (auto val = dyn_cast<Value>(ofr)) {
      results.push_back(getAsOpFoldResult(map.lookup(val)));
    } else {
      results.push_back(ofr);
    }
  }
  return results;
}

LogicalResult lowerWorkgroupCountFromSliceOp(
    RewriterBase &rewriter,
    IREE::TensorExt::DispatchWorkgroupCountFromSliceOp workgroupCountOp,
    mlir::FunctionOpInterface entryPointFn,
    ArrayRef<OpFoldResult> workgroupCount, int maxWorkgroupParallelDims) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(workgroupCountOp);

  SmallVector<OpFoldResult> results;
  {
    FailureOr<SmallVector<OpFoldResult>> resultsOr =
        materializeWorkgroupCountComputation(rewriter, entryPointFn,
                                             workgroupCount,
                                             workgroupCountOp.getOperands());
    if (failed(resultsOr)) {
      return failure();
    }
    std::swap(results, resultsOr.value());
  }

  // The `maxWorkgroupParallelDims` represents the maximum dimension number
  // used for distribution. The rest of the workgroups get folded into the
  // `maxWorkgroupParallelDims`
  Location loc = workgroupCountOp.getLoc();
  if (results.size() > maxWorkgroupParallelDims) {
    MutableArrayRef<OpFoldResult> resultsRef =
        llvm::MutableArrayRef<OpFoldResult>(results);
    assert(maxWorkgroupParallelDims != 0 &&
           "unexpected max parallel dimensions being 0");
    AffineExpr s0, s1;
    bindSymbols(rewriter.getContext(), s0, s1);
    AffineMap foldMap = AffineMap::get(0, 2, s0 * s1);
    for (auto [index, foldedResult] : llvm::enumerate(
             resultsRef.take_back(results.size() - maxWorkgroupParallelDims))) {
      resultsRef[maxWorkgroupParallelDims - 1] =
          affine::makeComposedFoldedAffineApply(
              rewriter, loc, foldMap,
              {resultsRef[maxWorkgroupParallelDims - 1],
               resultsRef[maxWorkgroupParallelDims + index]});
    }
    results.resize(maxWorkgroupParallelDims);
  }

  // Fill out the remaining results with 1.
  if (results.size() < workgroupCountOp.getNumResults()) {
    results.resize(workgroupCountOp.getNumResults(), rewriter.getIndexAttr(1));
  }
  rewriter.replaceOp(workgroupCountOp,
                     getValueOrCreateConstantIndexOp(rewriter, loc, results));
  return success();
}

LogicalResult lowerWorkgroupCountFromSliceOp(
    RewriterBase &rewriter, mlir::FunctionOpInterface entryPointFn,
    ArrayRef<OpFoldResult> workgroupCount, int maxWorkgroupParallelDims) {
  auto moduleOp = entryPointFn->getParentOfType<ModuleOp>();
  if (!moduleOp) {
    return entryPointFn.emitOpError("could not find parent module");
  }
  IREE::Codegen::DispatchConfigOp configOp;
  for (auto op : moduleOp.getOps<IREE::Codegen::DispatchConfigOp>()) {
    if (op.getFunctionRef() == entryPointFn.getName()) {
      configOp = op;
      break;
    }
  }
  if (!configOp) {
    return entryPointFn.emitOpError("could not find dispatch_config for '")
           << entryPointFn.getName() << "'";
  }
  auto countOps =
      configOp.getBody()
          .getOps<IREE::TensorExt::DispatchWorkgroupCountFromSliceOp>();
  if (countOps.empty()) {
    // If there are no `flow.dispatch.workgroup_count_default` operations
    // do nothing.
    return success();
  }
  if (!llvm::hasSingleElement(countOps)) {
    return configOp->emitOpError(
        "unexpected multiple flow.dispatch.workgroup_count_default operations "
        "in body");
  }
  return lowerWorkgroupCountFromSliceOp(rewriter, *countOps.begin(),
                                        entryPointFn, workgroupCount,
                                        maxWorkgroupParallelDims);
}

LogicalResult createWorkgroupCountHint(RewriterBase &rewriter, Location loc,
                                       ArrayRef<OpFoldResult> workgroupCount,
                                       int maxWorkgroupParallelDims,
                                       bool reverse) {
  SmallVector<OpFoldResult> results =
      llvm::to_vector(llvm::reverse_conditionally(workgroupCount, reverse));
  if (results.size() > maxWorkgroupParallelDims) {
    MutableArrayRef<OpFoldResult> resultsRef =
        llvm::MutableArrayRef<OpFoldResult>(results);
    assert(maxWorkgroupParallelDims != 0 &&
           "unexpected max parallel dimensions being 0");
    AffineExpr s0, s1;
    bindSymbols(rewriter.getContext(), s0, s1);
    AffineMap foldMap = AffineMap::get(0, 2, s0 * s1);
    for (auto [index, foldedResult] : llvm::enumerate(
             resultsRef.take_back(results.size() - maxWorkgroupParallelDims))) {
      resultsRef[maxWorkgroupParallelDims - 1] =
          affine::makeComposedFoldedAffineApply(
              rewriter, loc, foldMap,
              {resultsRef[maxWorkgroupParallelDims - 1],
               resultsRef[maxWorkgroupParallelDims + index]});
    }
    results.resize(maxWorkgroupParallelDims);
  }

  // Hint resolution pads the list of counts with 1s, no need to do this here.
  IREE::Codegen::WorkgroupCountHintOp::create(rewriter, loc, results);
  return success();
}

/// Pattern to fold `scf.forall` created from split reduction with an
/// `scf.forall` created by workgroup distribution
namespace {

// Given a list of workgroup mappings, finds the highest workgroup mapping
// in the list and returns the workgroup mapping "one more" than the highest.
static IREE::Codegen::WorkgroupMappingAttr
getNextWorkgroupMapping(IREE::Codegen::WorkgroupMappingAttr mapping) {
  MLIRContext *context = mapping.getContext();
  switch (mapping.getId()) {
  case IREE::Codegen::WorkgroupId::IdX:
    return IREE::Codegen::WorkgroupMappingAttr::get(
        context, IREE::Codegen::WorkgroupId::IdY);
  case IREE::Codegen::WorkgroupId::IdY:
    return IREE::Codegen::WorkgroupMappingAttr::get(
        context, IREE::Codegen::WorkgroupId::IdZ);
  case IREE::Codegen::WorkgroupId::IdZ:
    return IREE::Codegen::WorkgroupMappingAttr::get(
        context, IREE::Codegen::WorkgroupId::IdZ,
        mapping.getDelinearizedDim() + 1);
  }
  llvm_unreachable("Unhandled WorkgroupId case");
}

static SmallVector<Attribute> appendSplitReductionMappingToWorkgroupMapping(
    ArrayRef<Attribute> currWorkgroupMapping,
    ArrayRef<Attribute> splitReductionMapping) {
  auto castedCurrWorkgroupMapping =
      llvm::map_to_vector(currWorkgroupMapping, [](Attribute attr) {
        return cast<IREE::Codegen::WorkgroupMappingAttr>(attr);
      });
  llvm::sort(castedCurrWorkgroupMapping);

  auto castedSplitReductionMapping =
      llvm::map_to_vector(splitReductionMapping, [](Attribute attr) {
        return cast<IREE::LinalgExt::SplitReductionMappingAttr>(attr);
      });
  llvm::sort(castedSplitReductionMapping);

  IREE::Codegen::WorkgroupMappingAttr currHighestMapping =
      castedCurrWorkgroupMapping.back();
  DenseMap<IREE::LinalgExt::SplitReductionMappingAttr,
           IREE::Codegen::WorkgroupMappingAttr>
      splitToWorkgroupMap;

  for (IREE::LinalgExt::SplitReductionMappingAttr mapping :
       castedSplitReductionMapping) {
    IREE::Codegen::WorkgroupMappingAttr nextHighestMapping =
        getNextWorkgroupMapping(currHighestMapping);
    splitToWorkgroupMap[mapping] = nextHighestMapping;
    currHighestMapping = nextHighestMapping;
  }

  auto combinedMapping = llvm::map_to_vector(
      splitReductionMapping, [&](Attribute attr) -> Attribute {
        return splitToWorkgroupMap.lookup(
            cast<IREE::LinalgExt::SplitReductionMappingAttr>(attr));
      });
  llvm::append_range(combinedMapping, currWorkgroupMapping);
  return combinedMapping;
}

// Pattern to fold the `scf.forall` produced by split reduction
// and the one produced by workgroup distribution. The newly created
// `scf.forall` has rank equal to the sum of the two `scf.forall`s merged,
// with the higher dimensions corresponding to the split-reduction loop
// and lower corresponding to the workgoup mapping. The newly created
// loop also has workgroup mapping.
struct FoldSplitReductionForallWithWorkgroupForall
    : OpRewritePattern<scf::ForallOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(scf::ForallOp forallOp,
                                PatternRewriter &rewriter) const override {
    if (forallOp.getNumResults() != 0) {
      return rewriter.notifyMatchFailure(
          forallOp, "unhandled operation with return values");
    }

    std::optional<ArrayAttr> mappingAttr = forallOp.getMapping();
    if (!mappingAttr) {
      return rewriter.notifyMatchFailure(forallOp,
                                         "not split reduction scf.forall");
    }
    if (failed(IREE::LinalgExt::SplitReductionMappingAttr::verifyAttrList(
            rewriter.getContext(), forallOp.getLoc(), mappingAttr->getValue(),
            /*emitDiagnosticsErrors =*/false))) {
      return rewriter.notifyMatchFailure(
          forallOp, "invalid split reduction mapping attribute list");
    }

    // Get all workgroup mapping loops. It is assumed that the workgroup mapping
    // loop is nested within the split reduction loop.
    auto nestedForallOps = forallOp.getOps<scf::ForallOp>();

    // For now bail on more than one scf.forall ops.
    if (!llvm::hasSingleElement(nestedForallOps)) {
      return rewriter.notifyMatchFailure(
          forallOp, "unhandled multiple `scf.forall` ops nested within the "
                    "split-reduction loop");
    }
    scf::ForallOp workgroupLoop = *nestedForallOps.begin();
    if (workgroupLoop.getNumResults() != 0) {
      return rewriter.notifyMatchFailure(
          workgroupLoop, "unhandled merging of workgourp mapping loop with "
                         "results and split reduction mapped loop");
    }
    std::optional<ArrayAttr> workgroupMapping = workgroupLoop.getMapping();
    if (!workgroupMapping ||
        !llvm::all_of(workgroupMapping->getValue(),
                      llvm::IsaPred<IREE::Codegen::WorkgroupMappingAttr>)) {
      return rewriter.notifyMatchFailure(
          workgroupLoop, "nested loop is not a workgroup mapping loop");
    }

    SmallVector<OpFoldResult> newLbs, newUbs, newSteps;
    newLbs = forallOp.getMixedLowerBound();
    newUbs = forallOp.getMixedUpperBound();
    newSteps = forallOp.getMixedStep();
    llvm::append_range(newLbs, workgroupLoop.getMixedLowerBound());
    llvm::append_range(newUbs, workgroupLoop.getMixedUpperBound());
    llvm::append_range(newSteps, workgroupLoop.getMixedStep());

    SmallVector<Attribute> newMapping =
        appendSplitReductionMappingToWorkgroupMapping(
            workgroupMapping->getValue(), mappingAttr->getValue());

    auto newMappingAttr = rewriter.getArrayAttr(newMapping);
    auto newForallOp = scf::ForallOp::create(
        rewriter, forallOp.getLoc(), newLbs, newUbs, newSteps,
        /*outputs=*/ValueRange{}, newMappingAttr,
        [](OpBuilder &, Location, ValueRange) {});
    Block *oldBlock = forallOp.getBody();
    Block *newForallBody = newForallOp.getBody();
    SmallVector<Value> newInductionVars = newForallOp.getInductionVars();
    ArrayRef<Value> newInductionVarsRef(newInductionVars);

    rewriter.mergeBlocks(oldBlock, newForallBody,
                         newInductionVarsRef.take_front(forallOp.getRank()));
    rewriter.eraseOp(forallOp);

    Block *workgroupLoopBody = workgroupLoop.getBody();
    rewriter.eraseOp(workgroupLoopBody->getTerminator());
    rewriter.inlineBlockBefore(
        workgroupLoopBody, workgroupLoop,
        newInductionVarsRef.take_back(workgroupLoop.getRank()));
    rewriter.eraseOp(workgroupLoop);

    return success();
  }
};

} // namespace

void populateFoldSplitReductionAndWorkgroupMappingLoops(
    RewritePatternSet &patterns) {
  patterns.insert<FoldSplitReductionForallWithWorkgroupForall>(
      patterns.getContext());
}

//===---------------------------------------------------------------------===//
// Helper to perform LICM on loops that are guaranteed at least one trip.
//===---------------------------------------------------------------------===//

void moveLoopInvariantCodeFromGuaranteedLoops(Operation *target) {
  // Walk through all operations in a function in innermost-op-first order. This
  // way, we first LICM from the inner operation, and place the ops in
  // the outer operation, which in turn can be further LICM'ed.
  //
  // Hoisting is only performed on operations with guaranteed non-zero trip
  // counts.
  target->walk([&](Operation *hoistable) {
    llvm::TypeSwitch<Operation *>(hoistable)
        .Case<LoopLikeOpInterface>([&](LoopLikeOpInterface loopLike) {
          // `scf.forall` ops with mapping attributes can never be proven to
          // have a non-zero trip count until the loop is resolved and is
          // blanket included here.
          if (auto forallOp = dyn_cast<scf::ForallOp>(*loopLike)) {
            if (forallOp.getMapping()) {
              return;
            }
          }

          // Skip loops without lower/upper bounds. There is no generic way to
          // verify whether a loop has at least one trip so new loop types of
          // interest can be added as needed. For example, `scf.while` needs
          // non-trivial analysis of its condition region to know that it has at
          // least one trip.
          std::optional<SmallVector<OpFoldResult>> maybeLowerBounds =
              loopLike.getLoopLowerBounds();
          std::optional<SmallVector<OpFoldResult>> maybeUpperBounds =
              loopLike.getLoopUpperBounds();
          std::optional<SmallVector<Value>> maybeIvs =
              loopLike.getLoopInductionVars();
          if (!maybeLowerBounds || !maybeUpperBounds || !maybeIvs) {
            return;
          }

          // If any lower + upper bound pair cannot be definitely verified as lb
          // < ub then the loop may have a zero trip count.
          for (auto [lb, ub, iv] : llvm::zip_equal(
                   *maybeLowerBounds, *maybeUpperBounds, *maybeIvs)) {
            if (iv.getType().isIndex()) {
              if (!ValueBoundsConstraintSet::compare(
                      lb, ValueBoundsConstraintSet::LT, ub)) {
                return;
              }
            } else {
              // Weaker test for non-`index` operands to some loops
              // like scf.for, since the value bounds interface requires index
              // types.
              auto maybeLb = getConstantIntValue(lb);
              auto maybeUb = getConstantIntValue(ub);
              if (!maybeLb || !maybeUb) {
                return;
              }
              if (*maybeLb >= *maybeUb) {
                return;
              }
            }
          }

          moveLoopInvariantCode(loopLike);
        })
        .Case<IREE::Codegen::HoistableRegionOpInterface>(
            [&](IREE::Codegen::HoistableRegionOpInterface hoistableOp) {
              moveLoopInvariantCode(
                  hoistableOp.getHoistableRegions(),
                  [&](Value value, Region *) {
                    return hoistableOp.isDefinedOutsideOfRegions(value);
                  },
                  [&](Operation *op, Region *) {
                    return hoistableOp.isHoistable(op);
                  },
                  [&](Operation *op, Region *) {
                    op->moveBefore(hoistableOp);
                  });
            });
  });
}

//===--------------------------------------------------------------------====//
// Pattern to reduce dependencies from memref::AssumeAlignmentOp
//===--------------------------------------------------------------------====//

void analyseAllocsForPacking(mlir::FunctionOpInterface funcOp,
                             ArrayRef<Operation *> allocs,
                             SmallVector<AliasGroup> &aliasGroups) {
  // Represent of a group of allocations with overlapping liverange and the
  // liveness of the overall group.
  struct AllocGroup {
    SmallVector<Operation *> allocs;
    // Keep track of every operation where any of the alloc in the group is
    // live.
    // Liveness is represent as a set of Operations where the alloc is alive.
    // To make it merge liveranges and check if a given Operation interferes
    // with the liverange we store it as a DenseSet.
    llvm::DenseSet<Operation *> liveness;
  };
  Liveness liveness(funcOp);
  SmallVector<AllocGroup> groups;
  for (Operation *alloc : allocs) {
    SmallVector<size_t> aliasGroups;
    for (size_t i : llvm::seq<size_t>(0, groups.size())) {
      AllocGroup &group = groups[i];
      for (Operation *user : alloc->getUsers()) {
        // Skip the whole analysis if any user is a subview.
        // TODO: This could be extended if needed by recursively merging
        // liveness.
        if (isa<memref::SubViewOp>(user)) {
          return;
        }
        if (group.liveness.count(user)) {
          aliasGroups.push_back(i);
          break;
        }
      }
    }
    if (aliasGroups.empty()) {
      // If we didn't find any alias group create a new one.
      AllocGroup &newGroup = groups.emplace_back();
      newGroup.allocs.push_back(alloc);
      Liveness::OperationListT liveInfo =
          liveness.resolveLiveness(alloc->getResult(0));
      newGroup.liveness.insert(liveInfo.begin(), liveInfo.end());
    } else {
      // Merge the alloc into the first alias group it interferes with.
      AllocGroup &mergeGroup = groups[aliasGroups[0]];
      mergeGroup.allocs.push_back(alloc);
      Liveness::OperationListT liveInfo =
          liveness.resolveLiveness(alloc->getResult(0));
      mergeGroup.liveness.insert(liveInfo.begin(), liveInfo.end());
      // Then merge all the other alias groups into the first group.
      for (size_t i = 1, e = aliasGroups.size(); i < e; i++) {
        AllocGroup &group = groups[aliasGroups[i]];
        mergeGroup.allocs.insert(mergeGroup.allocs.end(), group.allocs.begin(),
                                 group.allocs.end());
        mergeGroup.liveness.insert(group.liveness.begin(),
                                   group.liveness.end());
        // For simplicity we leave the group empty and don't remove it.
        group.allocs.clear();
        group.liveness.clear();
      }
    }
  }

  LLVM_DEBUG({
    for (size_t i = 0; i < groups.size(); i++) {
      llvm::dbgs() << "Alias group " << i << ":\n";
      for (Operation *op : groups[i].allocs) {
        op->dump();
      }
    }
  });

  for (size_t i = 0; i < groups.size(); i++) {
    if (groups[i].allocs.empty()) {
      continue;
    }
    aliasGroups.push_back(std::move(groups[i].allocs));
  }
}

static int64_t getAllocSize(Operation *op, DataLayout &dataLayout) {
  auto allocOp = cast<memref::AllocOp>(op);
  int64_t numElements = allocOp.getType().getNumElements();
  return (dataLayout.getTypeSizeInBits(allocOp.getType().getElementType()) *
          numElements) /
         8;
}

void packAllocs(OpBuilder &builder, mlir::FunctionOpInterface funcOp,
                ArrayRef<AliasGroup> aliasGroups) {
  if (aliasGroups.empty()) {
    return;
  }
  DataLayout dataLayout = DataLayout::closest(funcOp);
  builder.setInsertionPointToStart(&(*funcOp.getFunctionBody().begin()));
  int64_t maxAlloc = 0;
  for (size_t i = 0; i < aliasGroups.size(); i++) {
    int64_t allocSize = 0;
    for (Operation *alloc : aliasGroups[i]) {
      allocSize += getAllocSize(alloc, dataLayout);
    }
    maxAlloc = std::max(maxAlloc, allocSize);
  }
  Attribute memorySpace =
      cast<MemRefType>(aliasGroups[0][0]->getResultTypes()[0]).getMemorySpace();
  MemRefType allocType = MemRefType::get({maxAlloc}, builder.getI8Type(),
                                         AffineMap(), memorySpace);
  Value packedAlloc =
      memref::AllocOp::create(builder, funcOp.getLoc(), allocType);
  for (size_t i = 0; i < aliasGroups.size(); i++) {
    int64_t offset = 0;
    for (Operation *alloc : aliasGroups[i]) {
      Location loc = alloc->getLoc();
      builder.setInsertionPoint(alloc);
      Value offsetValue = arith::ConstantIndexOp::create(builder, loc, offset);
      Value newAlloc = memref::ViewOp::create(
          builder, packedAlloc.getLoc(), alloc->getResultTypes()[0],
          packedAlloc, offsetValue, ArrayRef<Value>({}));
      offset += getAllocSize(alloc, dataLayout);
      alloc->replaceAllUsesWith(ArrayRef<Value>({newAlloc}));
      alloc->erase();
    }
  }
}

LogicalResult tileLinalgOpsWithFilter(mlir::FunctionOpInterface funcOp,
                                      scf::SCFTilingOptions options,
                                      LinalgTransformationFilter filter) {
  IRRewriter rewriter(funcOp.getContext());
  SmallVector<Operation *> candidates;
  funcOp.walk([&](linalg::LinalgOp op) {
    if (succeeded(filter.checkAndNotify(rewriter, op))) {
      candidates.push_back(op);
    }
  });

  for (auto op : candidates) {
    auto target = cast<TilingInterface>(op);

    // tileUsingSCFForOp requires the op is not able to tile op with no
    // iteration domain. Skip the tiling on the op. Otherwise it returns a
    // failure.
    if (target.getLoopIteratorTypes().empty()) {
      continue;
    }

    FailureOr<scf::SCFTilingResult> tiledResults =
        scf::tileUsingSCF(rewriter, target, options);
    if (failed(tiledResults)) {
      return failure();
    }
    for (auto tiledOp : tiledResults->tiledOps) {
      filter.replaceLinalgTransformationFilter(rewriter, tiledOp);
    }
    rewriter.replaceOp(op, tiledResults->replacements);
  }

  return success();
}

LogicalResult
distributeLinalgOpsWithFilter(mlir::FunctionOpInterface funcOp,
                              linalg::LinalgTilingOptions tilingOptions,
                              LinalgTransformationFilter filter) {
  IRRewriter rewriter(funcOp.getContext());
  SmallVector<linalg::LinalgOp> candidates;
  funcOp.walk([&](linalg::LinalgOp op) {
    if (succeeded(filter.checkAndNotify(rewriter, op))) {
      candidates.push_back(op);
    }
  });

  for (auto op : candidates) {
    // TODO: Tile and distribute LinalgOps using interface methods.
    FailureOr<linalg::TiledLinalgOp> res =
        linalg::tileLinalgOp(rewriter, op, tilingOptions);
    if (failed(res)) {
      return failure();
    }
    filter.replaceLinalgTransformationFilter(rewriter, res->op);
    if (res->tensorResults.empty()) {
      rewriter.eraseOp(op);
    } else {
      rewriter.replaceOp(op, res->tensorResults);
    }
  }

  return success();
}

//===--------------------------------------------------------------------====//
// Loop hoisting pattern
//===--------------------------------------------------------------------====//

namespace {
struct HoistForallFromFor : OpRewritePattern<scf::ForOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const final {
    if (loop.getBody()->getOperations().size() == 1) {
      return rewriter.notifyMatchFailure(loop,
                                         "Loop only contains a terminator");
    }

    if (loop.getNumResults() != 1) {
      return rewriter.notifyMatchFailure(
          loop, "unimplemented: multi-result hoisting");
    }

    auto forallOp = dyn_cast<scf::ForallOp>(
        loop.getBody()->getTerminator()->getOperand(0).getDefiningOp());
    if (!forallOp || forallOp.getNumResults() != loop->getNumResults()) {
      return rewriter.notifyMatchFailure(
          loop, "Single for loop return value is not forall result");
    }

    // Verify that all other operations within the loop are only used by
    // implicit capture within the scf.forall.
    Block *loopBody = loop.getBody();
    Value iterArg = loop.getRegionIterArg(0);
    SmallVector<Operation *> operationsToMove;
    for (Operation &op : loopBody->getOperations()) {
      if (&op == forallOp || &op == loopBody->getTerminator()) {
        continue;
      }

      if (op.getNumRegions() != 0 || isa<TilingInterface>(&op)) {
        return rewriter.notifyMatchFailure(
            loop, "unimplemented: hoisting of tilable or region ops.");
      }

      for (Value operand : op.getOperands()) {
        if (operand == iterArg) {
          return rewriter.notifyMatchFailure(
              loop, "Found non forall op that depends on loop iter arg.");
        }
      }

      for (Operation *user : op.getUsers()) {
        if (user == forallOp) {
          return rewriter.notifyMatchFailure(
              loop, "Operation within loop body used by forall op.");
        }
      }
      operationsToMove.push_back(&op);
    }

    // Step 1. Move all other operations into the body of the scf.forall op.
    Block *forallBody = forallOp.getBody();
    for (auto op : llvm::reverse(operationsToMove)) {
      rewriter.moveOpBefore(op, &forallBody->getOperations().front());
    }

    bool isSingleTripLoop = forallOp.isNormalized() &&
                            llvm::all_of(forallOp.getStaticUpperBound(),
                                         [](int64_t i) { return i == 1; });

    // Step 2. Collect the set of tensor.parallel_insert_slice ops in the
    // terminator and their paired extract_slice ops from the for loop iter
    // arg.
    SmallVector<Operation *> sliceOperandProducers;

    BackwardSliceOptions backwardOptions;
    backwardOptions.inclusive = true;
    backwardOptions.filter = [&](Operation *op) -> bool {
      return forallOp->isProperAncestor(op);
    };
    SetVector<Operation *> slice;

    scf::InParallelOp parallelTerminator = forallOp.getTerminator();
    SmallVector<tensor::ParallelInsertSliceOp> terminators(
        forallOp.getNumResults());
    SmallVector<std::optional<tensor::ExtractSliceOp>> pairedSlices(
        forallOp.getNumResults(), std::nullopt);
    int64_t numInductionVars = forallOp.getInductionVars().size();
    for (auto &yieldingOp : parallelTerminator.getYieldingOps()) {
      auto parallelInsert = cast<tensor::ParallelInsertSliceOp>(&yieldingOp);
      BlockArgument destBbArg = cast<BlockArgument>(parallelInsert.getDest());
      tensor::ExtractSliceOp destSlice;
      for (auto user : destBbArg.getUsers()) {
        if (user == parallelInsert) {
          continue;
        }
        auto maybeSlice = dyn_cast<tensor::ExtractSliceOp>(user);
        if (!maybeSlice) {
          // Fail if the destination has more users than a direct insert and
          // extract slice unless it is a single trip loop.
          if (!isSingleTripLoop) {
            return failure();
          }
          continue;
        }
        // Require at most one extract per destination.
        if (destSlice) {
          return failure();
        }
        destSlice = maybeSlice;
      }

      // Verify they operate on equivalent subsets, ensuring the slices are
      // hoistable. It is still possible to hoist the loop if this is not
      // true, however in such cases we likely formed the loops in the wrong
      // order.
      if (destSlice && !cast<SubsetOpInterface>(*destSlice)
                            .operatesOnEquivalentSubset(
                                cast<SubsetOpInterface>(*parallelInsert),
                                [](Value v1, Value v2) { return v1 == v2; })) {
        return failure();
      }

      auto isOverwritingFullDestination =
          [](tensor::ParallelInsertSliceOp insert) {
            // TODO: Handle rank reducing case.
            if (insert.getSourceType().getRank() !=
                insert.getDestType().getRank()) {
              return false;
            }
            for (auto [dim, size] : llvm::enumerate(insert.getMixedSizes())) {
              FailureOr<bool> equalDimSize = ValueBoundsConstraintSet::areEqual(
                  {size}, {insert.getDest(), static_cast<int64_t>(dim)});
              if (failed(equalDimSize) || !*equalDimSize) {
                return false;
              }
            }
            return true;
          };

      // For single trip loops, verify that the parallel_insert_slice is
      // overwriting the full destination.
      if (!destSlice && !isOverwritingFullDestination(parallelInsert)) {
        return failure();
      }

      int64_t argId = destBbArg.getArgNumber() - numInductionVars;
      terminators[argId] = parallelInsert;
      if (destSlice) {
        pairedSlices[argId] = destSlice;
      }

      // Collect all of the offset/size/stride operands for both slices and
      // compute a backwards slice of the program from them. Fail if any of
      // them depend on the serial loop iterator.
      llvm::SmallDenseSet<Value> sliceOperands;
      sliceOperands.insert(
          parallelInsert.getOperands().begin() +
              parallelInsert.getOffsetSizeAndStrideStartOperandIndex(),
          parallelInsert.getOperands().end());
      if (destSlice) {
        sliceOperands.insert(
            destSlice.getOperands().begin() +
                destSlice.getOffsetSizeAndStrideStartOperandIndex(),
            destSlice.getOperands().end());
      }
      for (Value operand : sliceOperands) {
        if (auto bbArg = dyn_cast<BlockArgument>(operand)) {
          if (bbArg.getOwner()->getParentOp() == loop) {
            return rewriter.notifyMatchFailure(
                loop, "Slice operand producers depend on loop");
          }
        }
        SetVector<Operation *> tmpBackwardSlice;
        [[maybe_unused]] LogicalResult result =
            getBackwardSlice(operand, &tmpBackwardSlice, backwardOptions);
        assert(result.succeeded());
        slice.set_union(tmpBackwardSlice);
      }
    }

    // An operation is safe to hoist if it is speculatable and none of its
    // operands depend on the serial loop.
    auto isSafeToHoist = [&](Operation *op) {
      return op->getBlock() == forallOp.getBody() && isMemoryEffectFree(op) &&
             isSpeculatable(op) &&
             llvm::none_of(op->getOperands(), [&](Value operand) {
               if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
                 return blockArg.getOwner() == loop.getBody();
               }
               return false;
             });
    };

    if (!llvm::all_of(slice, isSafeToHoist)) {
      return rewriter.notifyMatchFailure(
          loop, "Slice operand producers not safe to hoist out of loop");
    }

    // Sort the backwards slice of the producers for the
    // insertion/extraction indices by the block order in the scf.forall
    // body. This ensures that we hoist operations in the same order they
    // started. Any topological ordering would work too because the
    // operations are speculatable.
    slice = mlir::topologicalSort(slice);

    // Step 3. Create the ForallOp.
    Location loc = forallOp.getLoc();
    scf::ForallOp newForallOp = scf::ForallOp::create(
        rewriter, loc, forallOp.getMixedLowerBound(),
        forallOp.getMixedUpperBound(), forallOp.getMixedStep(),
        loop.getInitArgs(), forallOp.getMappingAttr());

    {
      // RAII guard, inserting within forallOp, before terminator.
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPoint(newForallOp.getTerminator());
      SmallVector<Value> newInits;
      for (auto [iterArgId, slice] : llvm::enumerate(pairedSlices)) {
        if (slice) {
          newInits.push_back(slice.value().getResult());
          continue;
        }

        // If there is no paired slice (for a single trip count loop) then
        // use the iter arg of the forall op directly.
        newInits.push_back(newForallOp.getRegionIterArgs()[iterArgId]);
      }
      // Step 4. Create a new for loop with new inits for the result of the
      // extracted slices.
      auto newLoop =
          scf::ForOp::create(rewriter, loop.getLoc(), loop.getLowerBound(),
                             loop.getUpperBound(), loop.getStep(), newInits,
                             [](OpBuilder &, Location, Value, ValueRange) {});

      {
        // Step 5. Inline the body of the original forall into the new for
        // loop.
        OpBuilder::InsertionGuard g2(rewriter);
        SmallVector<Value> argReplacements(newForallOp.getInductionVars());
        for (auto [forallIterArg, forIterArg, maybeSlice] :
             llvm::zip_equal(newForallOp.getRegionIterArgs(),
                             newLoop.getRegionIterArgs(), pairedSlices)) {
          if (maybeSlice) {
            argReplacements.push_back(forallIterArg);
          } else {
            argReplacements.push_back(forIterArg);
          }
        }
        rewriter.mergeBlocks(forallOp.getBody(), newLoop.getBody(),
                             argReplacements);
        rewriter.replaceAllUsesWith(loop.getInductionVar(),
                                    newLoop.getInductionVar());
        // Replace the users of the to-be-hoisted slices with the loop iter
        // args.
        for (auto [hoistedSlice, iterArg] :
             llvm::zip_equal(pairedSlices, newLoop.getRegionIterArgs())) {
          if (hoistedSlice) {
            rewriter.replaceAllUsesExcept(hoistedSlice.value(), iterArg,
                                          newLoop);
          }
        }

        // Create the terminator for the new loop using the sources of the
        // parallel inserts.
        SmallVector<Value> newYields;
        for (auto parallelSlice : terminators) {
          newYields.push_back(parallelSlice.getSource());
        }
        rewriter.setInsertionPointToEnd(newLoop.getBody());
        scf::YieldOp::create(rewriter, loop.getLoc(), newYields);
      }

      // Move all producers for the indices of the slices outside of the
      // body of the loop (and the extract_slice ops themselves).
      for (auto sliceOperandProducer : slice) {
        rewriter.moveOpBefore(sliceOperandProducer, newLoop);
      }
      for (auto slice : pairedSlices) {
        if (slice) {
          rewriter.moveOpBefore(slice.value(), newLoop);
        }
      }

      // Create the new terminator for the hoisted forall loop using the
      // results of the new for loop.
      rewriter.setInsertionPointToEnd(newForallOp.getTerminator().getBody());
      for (auto [parallelSlice, source, dest] :
           llvm::zip_equal(terminators, newLoop.getResults(),
                           newForallOp.getRegionIterArgs())) {
        tensor::ParallelInsertSliceOp::create(
            rewriter, parallelSlice.getLoc(), source, dest,
            parallelSlice.getOffsets(), parallelSlice.getSizes(),
            parallelSlice.getStrides(), parallelSlice.getStaticOffsets(),
            parallelSlice.getStaticSizes(), parallelSlice.getStaticStrides());
      }
    }

    // Step 6. Erase the original terminator and replace the loop with
    // the hoisted loop.
    for (auto parallelSlice : terminators) {
      rewriter.eraseOp(parallelSlice);
    }
    rewriter.eraseOp(parallelTerminator);
    rewriter.replaceOp(loop, newForallOp);
    return success();
  }
};
} // namespace

void populateForallLoopHoistingPattern(RewritePatternSet &patterns) {
  patterns.insert<HoistForallFromFor>(patterns.getContext());
}

//===---------------------------------------------------------------------===//
// ApplyFoldFillIntoPadPatternsOp
//===---------------------------------------------------------------------===//

namespace {
/// Fold `tensor.pad(cst, tensor.extract*(linalg.fill(cst)))` into
/// `linalg.fill(cst, empty)` when the padding constant and the fill
/// constant are the same. This seems generally desirable as a folding but
/// may be too intrusive, so we only apply it selectively for now.
// TODO: atm hardcoded on linalg.fill but we could take any result of any
// generic that yields a constant in that result.
struct FoldFillIntoPad : OpRewritePattern<tensor::PadOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(tensor::PadOp padOp,
                                PatternRewriter &rewriter) const final {
    Operation *currentOp = padOp.getSource().getDefiningOp();
    auto maybeExtractSlice =
        dyn_cast_if_present<tensor::ExtractSliceOp>(currentOp);
    while (currentOp && maybeExtractSlice) {
      currentOp = maybeExtractSlice.getSource().getDefiningOp();
      maybeExtractSlice =
          dyn_cast_if_present<tensor::ExtractSliceOp>(currentOp);
    }
    auto fillOp = dyn_cast_if_present<linalg::FillOp>(currentOp);
    if (!fillOp) {
      return rewriter.notifyMatchFailure(
          padOp, "not coming from a linalg.fill op via tensor.extract_slice*");
    }

    Value padValue = padOp.getConstantPaddingValue();
    RankedTensorType resultType = padOp.getResultType();
    if (!padValue ||
        getAsOpFoldResult(padValue) !=
            getAsOpFoldResult(fillOp.getDpsInputOperand(0)->get())) {
      return rewriter.notifyMatchFailure(
          padOp, "not a constant value matching the fill value");
    }

    Location loc = padOp.getLoc();
    auto emptyOp = tensor::EmptyOp::create(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, padOp),
        resultType.getElementType());
    rewriter.replaceOpWithNewOp<linalg::FillOp>(padOp, padValue,
                                                emptyOp.getResult());

    return success();
  }
};
} // namespace

void populateFoldFillIntoPadPattern(RewritePatternSet &patterns) {
  patterns.insert<FoldFillIntoPad>(patterns.getContext());
}

/// Returns true if `paddedSize` is provably at least the size of dimension
/// `dim` of `tensor`.
static bool isProvablyAtLeastDimSize(OpFoldResult paddedSize, Value tensor,
                                     int64_t dim) {
  std::optional<int64_t> paddedConst = getConstantIntValue(paddedSize);
  int64_t size = cast<RankedTensorType>(tensor.getType()).getDimSize(dim);
  if (paddedConst && ShapedType::isStatic(size)) {
    return *paddedConst >= size;
  }
  return ValueBoundsConstraintSet::compare(
      ValueBoundsConstraintSet::Variable(paddedSize),
      ValueBoundsConstraintSet::GE,
      ValueBoundsConstraintSet::Variable(tensor, dim));
}

/// Returns the dimensions of `tensor` that are not provably within
/// `paddedShape`.
static llvm::SmallBitVector getDimsToCrop(Value tensor,
                                          ArrayRef<OpFoldResult> paddedShape) {
  int64_t rank = cast<RankedTensorType>(tensor.getType()).getRank();
  assert(static_cast<int64_t>(paddedShape.size()) == rank &&
         "expected one padded size per tensor dimension");
  llvm::SmallBitVector cropDims(rank);
  for (int64_t dim = 0; dim < rank; ++dim) {
    cropDims[dim] = !isProvablyAtLeastDimSize(paddedShape[dim], tensor, dim);
  }
  return cropDims;
}

/// Returns a slice of `tensor` cropped to `paddedShape` in `cropDims`.
static Value createCropToPaddedShape(OpBuilder &builder, Location loc,
                                     Value tensor,
                                     ArrayRef<OpFoldResult> paddedShape,
                                     const llvm::SmallBitVector &cropDims) {
  int64_t rank = cast<RankedTensorType>(tensor.getType()).getRank();
  AffineMap minMap = AffineMap::getMultiDimIdentityMap(2, builder.getContext());
  SmallVector<OpFoldResult> croppedSizes;
  croppedSizes.reserve(rank);
  for (int64_t dim = 0; dim < rank; ++dim) {
    OpFoldResult size = tensor::getMixedSize(builder, loc, tensor, dim);
    if (!cropDims[dim]) {
      croppedSizes.push_back(size);
      continue;
    }
    croppedSizes.push_back(affine::makeComposedFoldedAffineMin(
        builder, loc, minMap, {size, paddedShape[dim]}));
  }
  SmallVector<OpFoldResult> offsets(rank, builder.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(rank, builder.getIndexAttr(1));
  return tensor::ExtractSliceOp::create(builder, loc, tensor, offsets,
                                        croppedSizes, strides);
}

/// Returns true if `expr` is a sum of dimensions, dimensions times constants
/// and constants, the only form `linalg::computePaddedShape` sizes correctly.
static bool isPaddedShapeComputable(AffineExpr expr) {
  switch (expr.getKind()) {
  case AffineExprKind::DimId:
  case AffineExprKind::Constant:
    return true;
  case AffineExprKind::Add: {
    auto add = cast<AffineBinaryOpExpr>(expr);
    return isPaddedShapeComputable(add.getLHS()) &&
           isPaddedShapeComputable(add.getRHS());
  }
  case AffineExprKind::Mul: {
    auto mul = cast<AffineBinaryOpExpr>(expr);
    return isa<AffineDimExpr>(mul.getLHS()) &&
           isa<AffineConstantExpr>(mul.getRHS());
  }
  default:
    return false;
  }
}

/// Returns true if the padded shape of `operand` covers every element its
/// owner reads.
static bool isPaddedShapeComputable(OpOperand &operand) {
  auto indexingOp = dyn_cast<IndexingMapOpInterface>(operand.getOwner());
  if (!indexingOp) {
    return false;
  }
  AffineMap map = indexingOp.getMatchingIndexingMap(&operand);
  return llvm::all_of(map.getResults(), [](AffineExpr expr) {
    return isPaddedShapeComputable(expr);
  });
}

namespace {
/// A DPS input to crop, with its padded shape and the dimensions to crop.
struct InputCrop {
  OpOperand *input;
  SmallVector<OpFoldResult> paddedShape;
  llvm::SmallBitVector cropDims;
};
} // namespace

/// Replaces each DPS input of `op` that extends beyond its padded shape with a
/// slice of the region the padded op reads. Fails without changing `op` when
/// such an input has an indexing map whose padded shape cannot be trusted.
static LogicalResult
cropInputsToPaddedShapes(OpBuilder &builder, TilingInterface op,
                         const linalg::PadTilingInterfaceOptions &options,
                         const linalg::PadSizeComputationFunction &computeFn) {
  auto dpsOp = dyn_cast<DestinationStyleOpInterface>(op.getOperation());
  if (!dpsOp) {
    return success();
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(op);
  SmallVector<Range> iterationDomain = op.getIterationDomain(builder);
  SmallVector<InputCrop> crops;
  for (OpOperand *input : dpsOp.getDpsInputOperands()) {
    if (!isa<RankedTensorType>(input->get().getType())) {
      continue;
    }
    // A failure here also fails the padding that follows, which reports it.
    FailureOr<SmallVector<OpFoldResult>> paddedShape =
        computeFn(builder, *input, iterationDomain, options);
    if (failed(paddedShape)) {
      continue;
    }
    llvm::SmallBitVector cropDims = getDimsToCrop(input->get(), *paddedShape);
    if (cropDims.none()) {
      continue;
    }
    // A wrong padded shape would crop away elements the op reads.
    if (!isPaddedShapeComputable(*input)) {
      return failure();
    }
    crops.push_back({input, std::move(*paddedShape), std::move(cropDims)});
  }
  if (crops.empty()) {
    return success();
  }
  for (InputCrop &crop : crops) {
    crop.input->set(createCropToPaddedShape(builder, op.getLoc(),
                                            crop.input->get(), crop.paddedShape,
                                            crop.cropDims));
  }
  if (auto *listener =
          dyn_cast_if_present<RewriterBase::Listener>(builder.getListener())) {
    listener->notifyOperationModified(op);
  }
  return success();
}

FailureOr<linalg::PadTilingInterfaceResult> cropAndPadTilingInterfaceOp(
    OpBuilder &builder, TilingInterface op,
    const linalg::PadTilingInterfaceOptions &options,
    const linalg::PadSizeComputationFunction &computePaddingSizeFn) {
  if (failed(cropInputsToPaddedShapes(builder, op, options,
                                      computePaddingSizeFn))) {
    return failure();
  }
  return linalg::rewriteAsPaddedOp(builder, op, options, computePaddingSizeFn);
}

} // namespace mlir::iree_compiler
