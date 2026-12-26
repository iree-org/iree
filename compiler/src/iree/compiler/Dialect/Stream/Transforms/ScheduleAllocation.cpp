// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Stream/Analysis/Affinity.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h"
#include "iree/compiler/Dialect/Stream/Transforms/Utils.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/Repeated.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/Debug.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

#define DEBUG_TYPE "iree-stream-schedule-allocation"

namespace mlir::iree_compiler::IREE::Stream {

#define GEN_PASS_DEF_SCHEDULEALLOCATIONPASS
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Alias analysis
//===----------------------------------------------------------------------===//

// Disjoint-set data structure holding non-overlapping sets of aliasing values.
class ValueAliasingSet {
public:
  void addAlias(Value aliasee, Value aliaser) {
    valueAliasing.unionSets(aliasee, aliaser);
  }

  SmallVector<SmallVector<Value>> getValueAliasSets() const {
    SmallVector<SmallVector<Value>> result;
    for (auto it = valueAliasing.begin(); it != valueAliasing.end(); ++it) {
      if (!(*it)->isLeader()) {
        continue; // Ignore non-leader sets.
      }
      auto &aliasSet = result.emplace_back();
      for (auto mi = valueAliasing.member_begin(**it);
           mi != valueAliasing.member_end(); ++mi) {
        aliasSet.push_back(*mi);
      }
    }
    return result;
  }

  auto getValueAliases(Value value) const {
    return llvm::make_filter_range(
        llvm::make_range(valueAliasing.findLeader(value),
                         valueAliasing.member_end()),
        [=](Value aliaser) { return aliaser != value; });
  }

private:
  llvm::EquivalenceClasses<Value> valueAliasing;
};

// Builds a map of value aliases from aliasee to a set of aliasers.
// Only values that alias will be present in the map. The map may contain
// values nested within the |regionOp|.
static void computeRegionValueAliases(Operation *regionOp,
                                      ValueAliasingSet &valueAliases) {
  auto *block = &regionOp->getRegion(0).front();

  // Filter out to only resource results - some regions may return additional
  // things like stream.async.execute returning a timepoint.
  auto resourceResults =
      llvm::filter_to_vector(regionOp->getResults(), [](OpResult result) {
        return isa<IREE::Stream::ResourceType>(result.getType());
      });

  // Start with outputs so that we handle tied values that may lead all the way
  // back up the chain to the stream inputs.
  auto tiedStreamOp = cast<IREE::Util::TiedOpInterface>(regionOp);
  auto yieldOp = cast<IREE::Stream::YieldOp>(block->getTerminator());
  for (auto [outerResult, innerResult] :
       llvm::zip_equal(resourceResults, yieldOp.getResourceOperands())) {
    auto tiedOperandIndex =
        tiedStreamOp.getTiedResultOperandIndex(outerResult.getResultNumber());
    if (tiedOperandIndex.has_value()) {
      auto arg = block->getArgument(tiedOperandIndex.value());
      valueAliases.addAlias(innerResult, arg);
    }
  }

  for (auto &op : *block) {
    // Recurse into regions to build the alias map. This will introduce aliases
    // that are outside of the parent block scope but they should only be
    // present for in-place operations. If we want to allocate within the nested
    // scopes we'll need to fix up the subsequent liveness analysis code to
    // handle ops in differing scopes by walking parent chains.
    if (isa<mlir::RegionBranchOpInterface>(op)) {
      computeRegionValueAliases(&op, valueAliases);
    }

    // A reuse transfer has a distinct SSA result for the device handoff, but
    // both values occupy the same storage. Include it in liveness and range
    // propagation before planning local transient allocations.
    if (auto transferOp = dyn_cast<IREE::Stream::AsyncTransferOp>(op)) {
      if (transferOp.getEffectiveStorage() == TransferStorage::Reuse) {
        valueAliases.addAlias(transferOp.getResult(), transferOp.getSource());
      }
    }

    // Tied results reuse their operand buffer.
    auto tiedOp = dyn_cast<IREE::Util::TiedOpInterface>(op);
    for (auto result : op.getResults()) {
      if (!isa<IREE::Stream::ResourceType>(result.getType())) {
        continue;
      }
      if (tiedOp) {
        auto tiedOperand = tiedOp.getTiedResultOperand(result);
        if (tiedOperand) {
          valueAliases.addAlias(result, tiedOperand);
        }
      }
    }
  }
}

// Builds a set of aliasing sets. Only values that alias will be present in the
// set. The set may contain values nested within the |executeOp|.
static ValueAliasingSet
computeExecutionRegionValueAliases(IREE::Stream::AsyncExecuteOp executeOp) {
  ValueAliasingSet valueAliases;
  computeRegionValueAliases(executeOp, valueAliases);
  return valueAliases;
}

//===----------------------------------------------------------------------===//
// Liveness interval analysis
//===----------------------------------------------------------------------===//

static constexpr int LIVE_IN = INT_MIN;
static constexpr int LIVE_OUT = INT_MAX;
struct LivenessInterval {
  int start = 0;
  int end = 0;
  int ordinal = -1; // unique per value
  Value value;
  bool operator<(const LivenessInterval &rhs) const {
    return ordinal < rhs.ordinal;
  }
};
using LivenessIntervalMap = DenseMap<Value, LivenessInterval>;
using LivenessIntervalList = SmallVector<LivenessInterval>;

// Computes the liveness intervals for each value in the execution region.
// Returns a closed range over an arbitrary operation ordering. The LIVE_IN and
// LIVE_OUT sentinels will be used to indicate values that are live-in and
// live-out to the execution region (captured input arguments and escaping
// output results).
//
// All values will have a range with aliased values sharing the union of their
// constituent ranges - including block arguments. Note that not all values will
// have buffers allocated to them - we are just tracking transitive SSA value
// lifetime.
static LivenessIntervalList
computeExecutionRegionLivenessIntervals(IREE::Stream::AsyncExecuteOp executeOp,
                                        const ValueAliasingSet &valueAliases) {
  // Perform a liveness analysis on the execution region.
  // Fragments have a single block and as such the live-in/live-out block
  // information derived here applies to the entire stream region.
  assert(executeOp.getBody().getBlocks().size() == 1);
  auto *streamBlock = &executeOp.getBody().front();
  Liveness streamLiveness(executeOp);
  auto *livenessInfo = streamLiveness.getLiveness(streamBlock);

  // Operations don't allow us to get their already computed order so we make up
  // our own. We have a single block and thus the ordering is complete.
  DenseMap<Operation *, int> opOrdering;
  for (auto &op : *streamBlock) {
    opOrdering[&op] = opOrdering.size();
  }

  // Liveness doesn't track return values as live-outs so we do that here.
  SmallPtrSet<Value, 16> liveOuts;
  auto yieldOp = cast<IREE::Stream::YieldOp>(streamBlock->back());
  for (auto returnValue : yieldOp.getResourceOperands()) {
    if (!isa<IREE::Stream::ResourceType>(returnValue.getType())) {
      continue;
    }
    liveOuts.insert(returnValue);
  }

  // Compute live-in intervals by hand as we won't catch them in the op walk
  // below since they are block arguments.
  LivenessIntervalMap valueIntervals;
  int ordinal = 0;
  for (Value value : streamBlock->getArguments()) {
    if (!isa<IREE::Stream::ResourceType>(value.getType())) {
      continue;
    }
    LivenessInterval interval;
    interval.start = LIVE_IN;
    if (liveOuts.contains(value)) {
      interval.end = LIVE_OUT;
    } else {
      auto *endOp = livenessInfo->getEndOperation(value, &streamBlock->front());
      interval.end = opOrdering[endOp];
    }
    interval.value = value;
    interval.ordinal = ++ordinal;
    valueIntervals[value] = interval;
  }

  // Compute ranges for all values independently (ignoring aliasing).
  for (auto &op : *streamBlock) {
    int start = opOrdering[&op];
    if (auto concurrentOp = dyn_cast<IREE::Stream::AsyncConcurrentOp>(op)) {
      // HACK: allocation planning currently only works on the top-level
      // execute op but sometimes we need to allocate locals inside of
      // concurrent regions. The real fix here is to make allocation planning
      // handle arbitrary nesting but for now we do a quick walk through the
      // regions to see if there are any locals that need to be marked live for
      // the duration of the region.
      concurrentOp.walk([&](Operation *op) {
        for (auto value : op->getResults()) {
          if (!isa<IREE::Stream::ResourceType>(value.getType())) {
            continue;
          }
          if (auto tiedOp = dyn_cast<Util::TiedOpInterface>(op)) {
            // Skip tied results as their liveness is determined by the tied
            // operand.
            if (tiedOp.getTiedResultOperand(value)) {
              continue;
            }
          }
          if (!value.use_empty()) {
            continue;
          }
          LivenessInterval interval;
          interval.start = start;
          interval.end = start;
          interval.value = value;
          interval.ordinal = -1;
          valueIntervals[value] = interval;
        }
      });
    }
    for (auto value : op.getResults()) {
      if (!isa<IREE::Stream::ResourceType>(value.getType())) {
        continue;
      }
      LivenessInterval interval;
      interval.start = start;
      if (liveOuts.contains(value)) {
        interval.end = LIVE_OUT;
      } else {
        interval.end = start;
        for (auto &use : value.getUses()) {
          interval.end = std::max(interval.end, opOrdering[use.getOwner()]);
        }
      }
      interval.value = value;
      interval.ordinal = ++ordinal;
      valueIntervals[value] = interval;
    }
  }

  // Walk the alias set and union intervals and propagate back.
  for (auto &aliasSet : valueAliases.getValueAliasSets()) {

    // Return true if value is nested  somewhere within the current scope.
    auto isNested = [&](Value value) -> bool {
      return valueIntervals[value].ordinal == -1;
    };

    // We'd need to update this analysis to handle the nesting in order to
    // compute the ranges here but that's not (currently) required as all
    // allocated values roll up to the parent scope by way of the yields.
    if (llvm::all_of(aliasSet, isNested)) {
      continue;
    }

    assert((llvm::all_of(aliasSet, isNested) ||
            llvm::none_of(aliasSet, isNested)) &&
           "nested values can't alias values in the current scope");

    auto &aliaseeInterval = valueIntervals[aliasSet.front()];
    int start = aliaseeInterval.start;
    int end = aliaseeInterval.end;

    auto aliasers = ArrayRef(aliasSet).drop_front(1);
    for (Value aliaser : aliasers) {
      auto &aliaserInterval = valueIntervals[aliaser];
      start = std::min(start, aliaserInterval.start);
      end = std::max(end, aliaserInterval.end);
    }

    // Propagate interval back to all values in the aliasing set.
    for (Value aliaser : aliasSet) {
      auto &aliaserInterval = valueIntervals[aliaser];
      aliaserInterval.start = start;
      aliaserInterval.end = end;
    }
  }

  // Sort all intervals by lifetime start. This makes the intervals easier to
  // read and deterministic across runs.
  SmallVector<LivenessInterval> sortedIntervals;
  sortedIntervals.reserve(valueIntervals.size());
  for (auto it : valueIntervals) {
    // Filter out values we couldn't analyze.
    if (it.second.value) {
      sortedIntervals.push_back(it.second);
    }
  }
  llvm::stable_sort(sortedIntervals);
  return sortedIntervals;
}

//===----------------------------------------------------------------------===//
// Execution region allocation state
//===----------------------------------------------------------------------===//

struct ResourceRange {
  ResourceRange() = default;
  explicit ResourceRange(Value resource, Value resourceSize)
      : resource(resource), resourceSize(resourceSize) {}
  explicit ResourceRange(Value resource, Value resourceSize, Value offset,
                         Value length)
      : resource(resource), resourceSize(resourceSize), offset(offset),
        length(length) {}

  Value resource = nullptr;
  Value resourceSize = nullptr;
  Value offset = nullptr;
  Value length = nullptr;

  void print(llvm::raw_ostream &os, AsmState &asmState) {
    if (!resource) {
      os << "(null)";
      return;
    }
    resource.printAsOperand(os, asmState);
    os << "{";
    resourceSize.printAsOperand(os, asmState);
    os << "}";
    if (offset) {
      os << "[";
      offset.printAsOperand(os, asmState);
      os << " for ";
      length.printAsOperand(os, asmState);
      os << "]";
    }
  }
};

static std::unique_ptr<AsmState> getRootAsmState(Operation *rootOp) {
  LLVM_DEBUG(return std::make_unique<AsmState>(rootOp));
  return nullptr;
}

struct AllocationScope {
  explicit AllocationScope(IREE::Stream::AsyncExecuteOp rootAsyncOp)
      : rootOp(rootAsyncOp),
        valueAliases(computeExecutionRegionValueAliases(rootAsyncOp)) {}

  // Execution region being allocated.
  Operation *getRootOp() const { return rootOp; }

  // Aliasing set for the entire root op, indicating which values are tied.
  const ValueAliasingSet &getValueAliases() const { return valueAliases; }

  // TODO(benvanik): rework this so that we don't do a switcheroo right in the
  // middle of processing.
  void replaceRootOp(IREE::Stream::CmdExecuteOp newOp) {
    auto *oldOp = rootOp;
    rootOp = newOp;
    oldOp->erase();
  }

  // Returns a memoized ConstantIndexOp of |value|.
  Value lookupOrCreateIndex(int64_t value) {
    auto it = indexConstantMap.find(value);
    if (it != indexConstantMap.end()) {
      return it->second;
    }
    auto constantValue = OpBuilder(rootOp).createOrFold<arith::ConstantIndexOp>(
        rootOp->getLoc(), value);
    indexConstantMap.insert(std::make_pair(value, constantValue));
    return constantValue;
  }

  // Performs a memoized add (as many adds of offsets or lengths are redundant).
  Value add(Location loc, Value lhs, Value rhs) {
    // TODO(benvanik): memoize - if worth it. Needs profiling.
    if (matchPattern(lhs, m_Zero())) {
      return rhs;
    }
    if (matchPattern(rhs, m_Zero())) {
      return lhs;
    }
    auto result = OpBuilder(rootOp).createOrFold<arith::AddIOp>(loc, lhs, rhs);
    return result;
  }

  // Maps |resource| to the storage range defined by |resourceRange|.
  // All aliases of |resource| will also be mapped.
  void mapResourceRange(Value resource, ResourceRange resourceRange,
                        AsmState *asmState) {
    if (resourceRangeMap.contains(resource)) {
      return;
    }

    if (!resourceRange.offset && !resourceRange.length) {
      resourceRange.offset = lookupOrCreateIndex(0);
      resourceRange.length = resourceRange.resourceSize;
    }

    resourceRangeMap.insert(std::make_pair(resource, resourceRange));
    LLVM_DEBUG({
      llvm::dbgs() << " -> mapping ";
      resource.printAsOperand(llvm::dbgs(), *asmState);
      llvm::dbgs() << " = ";
      resourceRange.print(llvm::dbgs(), *asmState);
      llvm::dbgs() << "\n";
    });

    // Propagate alias subranges when present.
    mapResourceAliases(resource, resourceRange, asmState);
  }

  // Returns a storage range backing the given stream |resource|.
  ResourceRange lookupResourceRange(Value resource) const {
    auto it = resourceRangeMap.find(resource);
    LLVM_DEBUG({
      if (it == resourceRangeMap.end()) {
        AsmState asmState(rootOp->getParentOp());
        llvm::dbgs() << "!! storage not pre-allocated for resource ";
        resource.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "\n";
        resource.getDefiningOp()->print(llvm::dbgs(), asmState);
        llvm::dbgs() << "\ncurrent mappings:\n";
        for (auto mapping : resourceRangeMap) {
          llvm::dbgs() << "  * mapping ";
          mapping.first.printAsOperand(llvm::dbgs(), asmState);
          llvm::dbgs() << " -> ";
          mapping.second.print(llvm::dbgs(), asmState);
          llvm::dbgs() << "\n";
        }
      }
    });
    assert(it != resourceRangeMap.end() &&
           "storage not pre-allocated for resource");
    return it->second;
  }

  // Returns true if the given |resource| has a storage range mapped to it.
  bool hasResourceRange(Value resource) const {
    return resourceRangeMap.contains(resource) != 0;
  }

  // Calls |callback| for |resource| and each value aliasing it.
  void forEachResourceAlias(Value resource,
                            std::function<void(Value)> callback) const {
    callback(resource);
    for (Value alias : valueAliases.getValueAliases(resource)) {
      callback(alias);
    }
  }

private:
  // Map tied operands before their results so each alias inherits its source's
  // allocated buffer and offset.
  void mapResourceAliases(Value resource, const ResourceRange &baseRange,
                          AsmState *asmState) {
    SmallVector<Value> worklist;
    for (auto alias : valueAliases.getValueAliases(resource)) {
      worklist.push_back(alias);
    }

    while (!worklist.empty()) {
      Value alias = worklist.back();
      if (resourceRangeMap.contains(alias)) {
        worklist.pop_back();
        continue;
      }

      ResourceRange aliasRange = baseRange;
      Value source;
      if (auto tiedOp = dyn_cast_if_present<IREE::Util::TiedOpInterface>(
              alias.getDefiningOp())) {
        source = tiedOp.getTiedResultOperand(alias);
      }
      if (auto transferOp =
              alias.getDefiningOp<IREE::Stream::AsyncTransferOp>()) {
        if (transferOp.getEffectiveStorage() == TransferStorage::Reuse) {
          source = transferOp.getSource();
        }
      }
      if (source) {
        // Resolve the source first in case this alias leads through a subview.
        auto it = resourceRangeMap.find(source);
        if (it == resourceRangeMap.end()) {
          worklist.push_back(source);
          continue;
        }
        aliasRange = it->second;
      }

      mapResourceAlias(alias, aliasRange, asmState);
      worklist.pop_back();
    }
  }

  // Map one alias using its source's allocated range.
  void mapResourceAlias(Value alias, ResourceRange aliasRange,
                        AsmState *asmState) {
    if (auto subviewOp =
            alias.getDefiningOp<IREE::Stream::ResourceSubviewOp>()) {
      // Keep the resolved buffer and its total size for the event that the
      // original SSA value is not the final allocated buffer. Only adjust the
      // view's range.
      aliasRange.offset = add(subviewOp.getLoc(), aliasRange.offset,
                              subviewOp.getSubrangeOffset());
      aliasRange.length = subviewOp.getSubrangeLength();
    }

    resourceRangeMap.insert(std::make_pair(alias, aliasRange));
    LLVM_DEBUG({
      llvm::dbgs() << "   = alias ";
      alias.printAsOperand(llvm::dbgs(), *asmState);
      llvm::dbgs() << " = ";
      aliasRange.print(llvm::dbgs(), *asmState);
      llvm::dbgs() << "\n";
    });
  }

  Operation *rootOp;

  // Disjoint-set of values that alias each other. That two things alias does
  // not imply the values can be treated as equivalent: some values may be
  // subranges of others.
  ValueAliasingSet valueAliases;

  // Index value -> std.constant index value.
  DenseMap<int64_t, Value> indexConstantMap;

  // Maps resource values inside the stream to a storage range.
  DenseMap<Value, ResourceRange> resourceRangeMap;
};

static LogicalResult
applyResourceSubviewOp(IREE::Stream::ResourceSubviewOp asyncOp,
                       AllocationScope &scope, OpBuilder builder) {
  // Allocation should have taken care of this by propagating the range.
  // By the time we walk to this op there should be no more users.
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncAllocaOp(IREE::Stream::AsyncAllocaOp asyncOp,
                                        AllocationScope &scope,
                                        OpBuilder builder) {
  // Allocation should have taken care of this and hoisted the alloc outside.
  // By the time we walk to this op there should be no more users.
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncConstantOp(IREE::Stream::AsyncConstantOp asyncOp,
                                          AllocationScope &scope,
                                          OpBuilder builder) {
  // Allocation should have taken care of this and hoisted the constant upload
  // outside. By the time we walk to this op there should be no more users.
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncSplatOp(IREE::Stream::AsyncSplatOp asyncOp,
                                       AllocationScope &scope,
                                       OpBuilder builder) {
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  IREE::Stream::CmdFillOp::create(
      builder, asyncOp.getLoc(), targetRange.resource, targetRange.resourceSize,
      targetRange.offset, targetRange.length, asyncOp.getValue());
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncCloneOp(IREE::Stream::AsyncCloneOp asyncOp,
                                       AllocationScope &scope,
                                       OpBuilder builder) {
  auto sourceRange = scope.lookupResourceRange(asyncOp.getSource());
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  IREE::Stream::CmdCopyOp::create(
      builder, asyncOp.getLoc(), sourceRange.resource, sourceRange.resourceSize,
      sourceRange.offset, targetRange.resource, targetRange.resourceSize,
      targetRange.offset, targetRange.length);
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncSliceOp(IREE::Stream::AsyncSliceOp asyncOp,
                                       AllocationScope &scope,
                                       OpBuilder builder) {
  auto sourceRange = scope.lookupResourceRange(asyncOp.getSource());
  auto sourceOffset = scope.add(asyncOp.getLoc(), sourceRange.offset,
                                asyncOp.getSourceOffset());
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  IREE::Stream::CmdCopyOp::create(
      builder, asyncOp.getLoc(), sourceRange.resource, sourceRange.resourceSize,
      sourceOffset, targetRange.resource, targetRange.resourceSize,
      targetRange.offset, asyncOp.getResultSize());
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncFillOp(IREE::Stream::AsyncFillOp asyncOp,
                                      AllocationScope &scope,
                                      OpBuilder builder) {
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  auto targetOffset = scope.add(asyncOp.getLoc(), targetRange.offset,
                                asyncOp.getTargetOffset());
  IREE::Stream::CmdFillOp::create(
      builder, asyncOp.getLoc(), targetRange.resource, targetRange.resourceSize,
      targetOffset, asyncOp.getTargetLength(), asyncOp.getValue());
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncUpdateOp(IREE::Stream::AsyncUpdateOp asyncOp,
                                        AllocationScope &scope,
                                        OpBuilder builder) {
  auto sourceRange = scope.lookupResourceRange(asyncOp.getUpdate());
  auto sourceOffset = sourceRange.offset;
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  auto targetOffset = scope.add(asyncOp.getLoc(), targetRange.offset,
                                asyncOp.getTargetOffset());
  IREE::Stream::CmdCopyOp::create(
      builder, asyncOp.getLoc(), sourceRange.resource, sourceRange.resourceSize,
      sourceOffset, targetRange.resource, targetRange.resourceSize,
      targetOffset, asyncOp.getUpdateSize());
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncCopyOp(IREE::Stream::AsyncCopyOp asyncOp,
                                      AllocationScope &scope,
                                      OpBuilder builder) {
  auto sourceRange = scope.lookupResourceRange(asyncOp.getSource());
  auto sourceOffset = scope.add(asyncOp.getLoc(), sourceRange.offset,
                                asyncOp.getSourceOffset());
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  auto targetOffset = scope.add(asyncOp.getLoc(), targetRange.offset,
                                asyncOp.getTargetOffset());
  IREE::Stream::CmdCopyOp::create(
      builder, asyncOp.getLoc(), sourceRange.resource, sourceRange.resourceSize,
      sourceOffset, targetRange.resource, targetRange.resourceSize,
      targetOffset, asyncOp.getLength());
  asyncOp.erase();
  return success();
}

static LogicalResult
applyAsyncCollectiveOp(IREE::Stream::AsyncCollectiveOp asyncOp,
                       AllocationScope &scope, OpBuilder builder) {
  SmallVector<Value> newResources;
  SmallVector<Value> newResourceSizes;
  SmallVector<Value> newResourceOffsets;
  SmallVector<Value> newResourceLengths;
  SmallVector<Attribute> newResourceAccesses;

  // TODO(#11249): support in-place collectives by a r/w resource? it may be
  // fine to leave them separate as then we get unique invalidation ranges.

  auto sourceRange = scope.lookupResourceRange(asyncOp.getSource());
  auto sourceOffset = scope.add(asyncOp.getLoc(), sourceRange.offset,
                                asyncOp.getSourceOffset());
  auto sourceLength = sourceRange.length;
  newResources.push_back(sourceRange.resource);
  newResourceSizes.push_back(sourceRange.resourceSize);
  newResourceOffsets.push_back(sourceOffset);
  newResourceLengths.push_back(sourceLength);
  newResourceAccesses.push_back(IREE::Stream::ResourceAccessBitfieldAttr::get(
      builder.getContext(), IREE::Stream::ResourceAccessBitfield::Read));

  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());
  auto targetOffset = scope.add(asyncOp.getLoc(), targetRange.offset,
                                asyncOp.getTargetOffset());
  auto targetLength = targetRange.length;
  newResources.push_back(targetRange.resource);
  newResourceSizes.push_back(targetRange.resourceSize);
  newResourceOffsets.push_back(targetOffset);
  newResourceLengths.push_back(targetLength);
  newResourceAccesses.push_back(IREE::Stream::ResourceAccessBitfieldAttr::get(
      builder.getContext(), IREE::Stream::ResourceAccessBitfield::Write));

  IREE::Stream::CmdCollectiveOp::create(
      builder, asyncOp.getLoc(), asyncOp.getOp(), asyncOp.getChannel(),
      asyncOp.getElementCount(), asyncOp.getParam(), newResources,
      newResourceSizes, newResourceOffsets, newResourceLengths,
      builder.getArrayAttr(newResourceAccesses));
  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncBarrierOp(IREE::Stream::AsyncBarrierOp barrierOp,
                                         AllocationScope &scope,
                                         OpBuilder builder) {
  // TODO: barriers are being treated as copies, they should just be metadata
  // operations but currently it's causing failures to be removed.
  auto sourceRange = scope.lookupResourceRange(barrierOp.getSource());
  auto targetRange = scope.lookupResourceRange(barrierOp.getResult());

  // Perform the copy.
  IREE::Stream::CmdCopyOp::create(
      builder, barrierOp.getLoc(), sourceRange.resource,
      sourceRange.resourceSize, sourceRange.offset, targetRange.resource,
      targetRange.resourceSize, targetRange.offset, sourceRange.length);

  barrierOp.erase();
  return success();
}

static LogicalResult
applyAsyncTransferOp(IREE::Stream::AffinityAttr executionAffinityAttr,
                     IREE::Stream::AsyncTransferOp asyncOp,
                     AllocationScope &scope, OpBuilder builder) {
  // Lookup the affinity for where we are executing. This lets us determine if
  // this transfer is incoming or outgoing.
  auto isStaging = [](Value value) {
    return cast<IREE::Stream::ResourceType>(value.getType()).getLifetime() ==
           IREE::Stream::Lifetime::Staging;
  };
  auto sourceAffinityAttr = asyncOp.getSourceAffinityAttr();
  auto resultAffinityAttr = asyncOp.getResultAffinityAttr();
  const bool transferIn =
      (sourceAffinityAttr && sourceAffinityAttr != executionAffinityAttr) ||
      isStaging(asyncOp.getSource());
  const bool transferOut =
      (resultAffinityAttr && resultAffinityAttr != executionAffinityAttr) ||
      isStaging(asyncOp.getResult());

  auto sourceRange = scope.lookupResourceRange(asyncOp.getSource());
  auto targetRange = scope.lookupResourceRange(asyncOp.getResult());

  const bool reuse = asyncOp.getEffectiveStorage() == TransferStorage::Reuse;
  if (reuse && (sourceRange.resource != targetRange.resource ||
                sourceRange.offset != targetRange.offset ||
                sourceRange.length != targetRange.length)) {
    return asyncOp.emitOpError()
           << "reuse transfer must map to the source backing range";
  }

  // Incoming transfers need invalidation.
  if (transferIn) {
    IREE::Stream::CmdInvalidateOp::create(
        builder, asyncOp.getLoc(), sourceRange.resource,
        sourceRange.resourceSize, sourceRange.offset, sourceRange.length,
        asyncOp.getSourceAffinityAttr());
  }

  if (!reuse) {
    IREE::Stream::CmdCopyOp::create(
        builder, asyncOp.getLoc(), sourceRange.resource,
        sourceRange.resourceSize, sourceRange.offset, targetRange.resource,
        targetRange.resourceSize, targetRange.offset, sourceRange.length);
  }

  // Outgoing transfers need flushes.
  if (transferOut) {
    IREE::Stream::CmdFlushOp::create(
        builder, asyncOp.getLoc(), targetRange.resource,
        targetRange.resourceSize, targetRange.offset, targetRange.length,
        asyncOp.getResultAffinityAttr());
  }

  asyncOp.erase();
  return success();
}

static LogicalResult applyAsyncDispatchOp(IREE::Stream::AsyncDispatchOp asyncOp,
                                          AllocationScope &scope,
                                          OpBuilder builder) {
  SmallVector<Value> newOperands;
  SmallVector<Value> newResources;
  SmallVector<Value> newResourceSizes;
  SmallVector<Value> newResourceOffsets;
  SmallVector<Value> newResourceLengths;
  SmallVector<Attribute> newResourceAccesses;

  unsigned resourceIndex = 0;
  for (auto it : llvm::enumerate(asyncOp.getResourceOperands())) {
    auto operand = it.value();
    if (!isa<IREE::Stream::ResourceType>(operand.getType())) {
      // Primitive operand.
      newOperands.push_back(operand);
      continue;
    }

    // Read-only or read-write. Write-only are untied results below.
    unsigned operandIdx =
        asyncOp.getTiedOperandsIndexAndLength().first + it.index();
    auto accessBits = IREE::Stream::ResourceAccessBitfield::Read;
    if (asyncOp.isOperandTied(operandIdx)) {
      accessBits = accessBits | IREE::Stream::ResourceAccessBitfield::Write;
    }

    auto resourceRange = scope.lookupResourceRange(operand);
    auto resourceOffset =
        scope.add(asyncOp.getLoc(), resourceRange.offset,
                  asyncOp.getResourceOperandOffsets()[resourceIndex]);
    auto resourceLength = asyncOp.getResourceOperandLengths()[resourceIndex];
    auto resourceAccess = IREE::Stream::ResourceAccessBitfieldAttr::get(
        builder.getContext(), accessBits);
    newResources.push_back(resourceRange.resource);
    newResourceSizes.push_back(resourceRange.resourceSize);
    newResourceOffsets.push_back(resourceOffset);
    newResourceLengths.push_back(resourceLength);
    newResourceAccesses.push_back(resourceAccess);
    ++resourceIndex;
  }

  for (auto result : asyncOp.getResults()) {
    auto tiedOperand = asyncOp.getTiedResultOperand(result);
    if (tiedOperand) {
      // All tied results are handled above as read-write.
      continue;
    }
    auto resourceRange = scope.lookupResourceRange(result);
    auto resourceOffset = resourceRange.offset;
    auto resourceLength = asyncOp.getResultSize(result.getResultNumber());
    auto resourceAccess = IREE::Stream::ResourceAccessBitfieldAttr::get(
        builder.getContext(), IREE::Stream::ResourceAccessBitfield::Write);
    newResources.push_back(resourceRange.resource);
    newResourceSizes.push_back(resourceRange.resourceSize);
    newResourceOffsets.push_back(resourceOffset);
    newResourceLengths.push_back(resourceLength);
    newResourceAccesses.push_back(resourceAccess);
  }

  auto newOp = IREE::Stream::CmdDispatchOp::create(
      builder, asyncOp.getLoc(), asyncOp.getWorkload(),
      asyncOp.getEntryPointsAttr(), newOperands, newResources, newResourceSizes,
      newResourceOffsets, newResourceLengths,
      builder.getArrayAttr(newResourceAccesses));
  newOp->setDialectAttrs(asyncOp->getDialectAttrs());
  asyncOp.erase();
  return success();
}

// Converts an stream.async.func op into a stream.cmd.func op.
// Result resources are appended to the end of the operands and resources each
// get an offset and length of their subrange.
static void convertAsyncFuncOp(IREE::Stream::AsyncFuncOp asyncOp) {
  auto indexType = IndexType::get(asyncOp.getContext());
  auto oldFunctionType = asyncOp.getFunctionType();

  SmallVector<Type> newInputs;
  SmallVector<DictionaryAttr> newArgAttrs;
  for (auto [i, oldInput] : llvm::enumerate(oldFunctionType.getInputs())) {
    auto oldArgAttr = asyncOp.getArgAttrDict(i);
    if (isa<IREE::Stream::ResourceType>(oldInput)) {
      newInputs.push_back(oldInput); // resource
      newArgAttrs.push_back(oldArgAttr);
      newInputs.push_back(indexType); // offset
      newArgAttrs.push_back(nullptr);
      newInputs.push_back(indexType); // length
      newArgAttrs.push_back(nullptr);
    } else {
      newInputs.push_back(oldInput);
      newArgAttrs.push_back(oldArgAttr);
    }
  }

  SmallVector<Type> newResults;
  SmallVector<DictionaryAttr> newResultAttrs;
  for (auto [i, oldResult] : llvm::enumerate(oldFunctionType.getResults())) {
    auto oldResultAttr = asyncOp.getResultAttrDict(i);
    if (isa<IREE::Stream::ResourceType>(oldResult)) {
      if (asyncOp.isResultTied(i)) {
        // Tied results reuse the operands they are tied to.
        continue;
      }
      newInputs.push_back(oldResult); // resource
      newArgAttrs.push_back(oldResultAttr);
      newInputs.push_back(indexType); // offset
      newArgAttrs.push_back(nullptr);
      newInputs.push_back(indexType); // length
      newArgAttrs.push_back(nullptr);
    } else {
      newResults.push_back(oldResult);
      newResultAttrs.push_back(oldResultAttr);
    }
  }

  auto newFunctionType =
      FunctionType::get(asyncOp.getContext(), newInputs, newResults);

  OpBuilder builder(asyncOp);
  auto cmdOp = IREE::Stream::CmdFuncOp::create(
      builder, asyncOp.getLoc(), asyncOp.getName(), newFunctionType,
      newArgAttrs, newResultAttrs);
  cmdOp->setDialectAttrs(asyncOp->getDialectAttrs());
  asyncOp.erase();
}

static LogicalResult applyAsyncCallOp(IREE::Stream::AsyncCallOp asyncOp,
                                      AllocationScope &scope,
                                      OpBuilder builder) {
  SmallVector<Value> newResourceOperands;
  SmallVector<Value> newResourceSizes;
  SmallVector<Value> newResourceOffsets;
  SmallVector<Value> newResourceLengths;
  SmallVector<Attribute> newResourceAccesses;
  SmallVector<Type> newResultTypes;

  unsigned resourceIndex = 0;
  for (auto [i, operand] : llvm::enumerate(asyncOp.getResourceOperands())) {
    if (!isa<IREE::Stream::ResourceType>(operand.getType())) {
      // Primitive operand.
      newResourceOperands.push_back(operand);
      continue;
    }

    // Read-only or read-write. Write-only are untied results below.
    unsigned operandIdx = asyncOp.getTiedOperandsIndexAndLength().first + i;
    auto accessBits = IREE::Stream::ResourceAccessBitfield::Read;
    if (asyncOp.isOperandTied(operandIdx)) {
      accessBits = accessBits | IREE::Stream::ResourceAccessBitfield::Write;
    }

    auto resourceRange = scope.lookupResourceRange(operand);
    auto resourceOffset =
        scope.add(asyncOp.getLoc(), resourceRange.offset,
                  asyncOp.getResourceOperandOffsets()[resourceIndex]);
    auto resourceLength = asyncOp.getResourceOperandLengths()[resourceIndex];
    auto resourceAccess = IREE::Stream::ResourceAccessBitfieldAttr::get(
        builder.getContext(), accessBits);
    newResourceOperands.push_back(resourceRange.resource);
    newResourceSizes.push_back(resourceRange.resourceSize);
    newResourceOffsets.push_back(resourceOffset);
    newResourceLengths.push_back(resourceLength);
    newResourceAccesses.push_back(resourceAccess);
    ++resourceIndex;
  }

  for (auto result : asyncOp.getResults()) {
    if (!isa<IREE::Stream::ResourceType>(result.getType())) {
      // Primitive result.
      newResultTypes.push_back(result.getType());
      continue;
    }

    auto tiedOperand = asyncOp.getTiedResultOperand(result);
    if (tiedOperand) {
      // All tied results are handled above as read-write.
      continue;
    }

    auto resourceRange = scope.lookupResourceRange(result);
    auto resourceOffset = resourceRange.offset;
    auto resourceLength = asyncOp.getResultSize(result.getResultNumber());
    auto resourceAccess = IREE::Stream::ResourceAccessBitfieldAttr::get(
        builder.getContext(), IREE::Stream::ResourceAccessBitfield::Write);
    newResourceOperands.push_back(resourceRange.resource);
    newResourceSizes.push_back(resourceRange.resourceSize);
    newResourceOffsets.push_back(resourceOffset);
    newResourceLengths.push_back(resourceLength);
    newResourceAccesses.push_back(resourceAccess);
  }

  auto newOp = IREE::Stream::CmdCallOp::create(
      builder, asyncOp.getLoc(), newResultTypes, asyncOp.getCalleeAttr(),
      newResourceOperands, newResourceSizes, newResourceOffsets,
      newResourceLengths,
      /*result_sizes=*/ValueRange{},
      /*tied_operands=*/nullptr, asyncOp.getArgAttrsAttr(),
      asyncOp.getResAttrsAttr(), builder.getArrayAttr(newResourceAccesses));
  newOp->setDialectAttrs(asyncOp->getDialectAttrs());
  asyncOp.erase();
  return success();
}

static LogicalResult
applyAsyncAllocations(IREE::Stream::AffinityAttr executionAffinityAttr,
                      Region &region, AllocationScope &scope);

static LogicalResult
applyAsyncConcurrentOp(IREE::Stream::AffinityAttr executionAffinityAttr,
                       IREE::Stream::AsyncConcurrentOp asyncOp,
                       AllocationScope &scope, OpBuilder builder) {
  // Remove operands from the yield now that we aren't returning anything.
  // Must do this before we recurse so that the ops we are transforming have no
  // uses.
  auto yieldOp =
      cast<IREE::Stream::YieldOp>(asyncOp.getBody().front().getTerminator());
  yieldOp->eraseOperands(0, yieldOp.getNumOperands());

  // Recurse into the wave ops to process the async ops within.
  // Resources are captured inside of the region and need to be mapped back to
  // the parent scope where they will be captured after lowering into
  // stream.cmd.execute.
  if (failed(applyAsyncAllocations(executionAffinityAttr, asyncOp.getBody(),
                                   scope))) {
    return failure();
  }

  // Explicit variant has no args/operands
  auto &block = asyncOp.getBody().front();
  block.eraseArguments([&](auto arg) { return true; });

  // Rewrite wave op to remove results.
  auto newOp = IREE::Stream::CmdConcurrentOp::create(builder, asyncOp.getLoc());
  newOp.getBody().takeBody(asyncOp.getBody());
  asyncOp.erase();
  return success();
}

// Converts async operations to explicit commands using the allocation mappings
// in |scope|. Upon successful return the region should have no more defined
// values.
static LogicalResult
applyAsyncAllocations(IREE::Stream::AffinityAttr executionAffinityAttr,
                      Region &region, AllocationScope &scope) {
  // Walk the ops backwards so that we can delete them, freeing uses so that
  // producers can be deleted in turn.
  auto &block = region.getBlocks().front();
  auto ops = llvm::map_to_vector(llvm::reverse(block),
                                 [&](Operation &op) { return &op; });
  for (auto *op : ops) {
    if (op->hasTrait<OpTrait::IsTerminator>()) {
      continue;
    }
    if (failed(TypeSwitch<Operation *, LogicalResult>(op)
                   .Case([&](IREE::Stream::ResourceSubviewOp op) {
                     return applyResourceSubviewOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncAllocaOp op) {
                     return applyAsyncAllocaOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncConstantOp op) {
                     return applyAsyncConstantOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncSplatOp op) {
                     return applyAsyncSplatOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncCloneOp op) {
                     return applyAsyncCloneOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncSliceOp op) {
                     return applyAsyncSliceOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncFillOp op) {
                     return applyAsyncFillOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncUpdateOp op) {
                     return applyAsyncUpdateOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncCopyOp op) {
                     return applyAsyncCopyOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncCollectiveOp op) {
                     return applyAsyncCollectiveOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncBarrierOp op) {
                     return applyAsyncBarrierOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncTransferOp op) {
                     return applyAsyncTransferOp(executionAffinityAttr, op,
                                                 scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncDispatchOp op) {
                     return applyAsyncDispatchOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncCallOp op) {
                     return applyAsyncCallOp(op, scope, OpBuilder(op));
                   })
                   .Case([&](IREE::Stream::AsyncConcurrentOp op) {
                     return applyAsyncConcurrentOp(executionAffinityAttr, op,
                                                   scope, OpBuilder(op));
                   })
                   .Default(failure()))) {
      return region.getParentOp()->emitError()
             << "unhandled async op " << op->getName().getStringRef()
             << " during allocation (should have been removed earlier)";
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Execution region local transient allocation
//===----------------------------------------------------------------------===//

struct TransientAllocation {
  // Timepoint that indicates availability of the allocation.
  // Execution must await on this value before using the memory.
  Value awaitTimepoint = nullptr;
  // Reservation storage of the total slab size.
  Value reservation = nullptr;
  // Size of the reservation storage.
  Value reservationSize = nullptr;
  // Entry block argument of the captured reservation.
  BlockArgument capturedArg = nullptr;
};

// Returns the resource config that --iree-stream-layout-slices will use for a
// stream.resource.pack op with |affinityAttr| that is inserted right before
// |executeOp|. This computes the config ResourceConfigAttr::lookup will return
// for that pack op once it is created, so that slab sizes predicted here are
// computed with the same constraints the slices are later packed with. A
// stream.resources override on |executeOp| itself is not visible to the pack
// op and is therefore intentionally ignored.
static IREE::Stream::ResourceConfigAttr
lookupPackResourceConfig(IREE::Stream::AffinityAttr affinityAttr,
                         IREE::Stream::AsyncExecuteOp executeOp) {
  if (affinityAttr) {
    if (auto resourceConfig = affinityAttr.getResourceConfigAttr()) {
      return resourceConfig;
    }
  }
  return IREE::Stream::ResourceConfigAttr::lookup(executeOp->getParentOp());
}

// A local transient value that needs a range within a transient slab.
struct TransientValue {
  Value value;
  // Size of the value in bytes; may be static or dynamic.
  Value allocationSize;
  // Inclusive lifetime interval of the value within the execution region.
  int64_t lifetimeStart;
  int64_t lifetimeEnd;
};

// A set of local transients packed into a single slab allocation.
struct TransientSlab {
  explicit TransientSlab(IREE::Stream::ResourceConfigAttr resourceConfig)
      : packer(resourceConfig.getMinBufferOffsetAlignment(),
               resourceConfig.getMinBufferRangeAlignment()) {}

  // Values in the slab in the order they become slices of the pack op.
  SmallVector<TransientValue> values;
  // Tracks the layout of the static slices in the order they will be packed
  // by --iree-stream-layout-slices to compute the slab size.
  StaticSlicePacker packer;
};

// Assigns a transient value to a slab such that the packed size of the slab
// stays within the max allocation size of |resourceConfig|. Statically-sized
// values are placed into the first slab they fit into (first-fit) and a new
// slab is created if they don't fit anywhere. A value that by itself exceeds
// the limit gets a slab of its own; later values may still be placed into such
// an oversized slab if they don't grow it (e.g. by aliasing with a value of
// disjoint lifetime). Dynamically-sized values are placed into the first slab
// as their size is unknown at compile time; they are not accounted for when
// limiting the slab size.
//
// NOTE: a size is considered static only if it is an index constant at this
// point. A size that is folded to a constant only after this pass (but before
// --iree-stream-layout-slices) is treated as dynamic here and not counted
// against the limit, so the resulting slab may exceed it.
static void
assignToTransientSlab(const TransientValue &transientValue,
                      IREE::Stream::ResourceConfigAttr resourceConfig,
                      SmallVectorImpl<TransientSlab> &slabs) {
  TransientSlab *slab = nullptr;
  std::optional<int64_t> staticSize =
      getStaticSliceSize(transientValue.allocationSize);
  if (!staticSize) {
    if (slabs.empty()) {
      slabs.emplace_back(resourceConfig);
    }
    slab = &slabs.front();
  } else {
    int64_t maxAllocationSize = getMaxAllocationSizeOrUnlimited(resourceConfig);
    for (auto &candidateSlab : slabs) {
      // Slabs already exceeding the limit (due to a single oversized value)
      // may take more values as long as they don't grow any further.
      int64_t sizeLimit =
          std::max(maxAllocationSize, candidateSlab.packer.getTotalSize());
      if (candidateSlab.packer.empty() ||
          candidateSlab.packer.getTotalSizeWith(transientValue.lifetimeStart,
                                                transientValue.lifetimeEnd,
                                                *staticSize) <= sizeLimit) {
        slab = &candidateSlab;
        break;
      }
    }
    if (!slab) {
      slab = &slabs.emplace_back(resourceConfig);
    }
    slab->packer.add(transientValue.lifetimeStart, transientValue.lifetimeEnd,
                     *staticSize);
  }
  slab->values.push_back(transientValue);
}

// Performs allocation for all local transients in the execution region (those
// !stream.resource<transient> values that don't escape). Transients are packed
// into one or more slabs such that no slab exceeds the max allocation size of
// the resource config. A new allocation op per slab will be inserted using
// |externalBuilder| and mappings added to |scope|.
static SmallVector<TransientAllocation>
allocateLocalTransients(IREE::Stream::AsyncExecuteOp executeOp,
                        AllocationScope &scope, OpBuilder &externalBuilder) {
  // Track which values we've already reserved. This makes it easier to early-
  // exit on aliased values.
  SmallPtrSet<Value, 16> coveredValues;

  // Gather all of the transient values we need to allocate buffers for.
  SmallVector<TransientValue> transientValues;
  auto livenessIntervals = computeExecutionRegionLivenessIntervals(
      executeOp, scope.getValueAliases());
  for (auto valueInterval : livenessIntervals) {
    auto value = valueInterval.value;
    assert(value && "must have value for interval");
    auto valueType = dyn_cast<IREE::Stream::ResourceType>(value.getType());
    if (!valueType) {
      continue;
    }

    // Only handle transient buffers (created/used/dropped within the stream).
    if (valueInterval.start == LIVE_IN || valueInterval.end == LIVE_OUT) {
      continue;
    }

    // Ignore covered values.
    if (scope.hasResourceRange(value) || coveredValues.contains(value)) {
      continue;
    }

    // Compute the allocation size for the value.
    auto allocationSize = IREE::Util::SizeAwareTypeInterface::findSizeValue(
        value, executeOp->getBlock(), Block::iterator(executeOp));
    assert(allocationSize && "must have computable size");
    transientValues.push_back(
        {value, allocationSize, valueInterval.start, valueInterval.end});

    // Mark as covered so we don't allocate it again.
    scope.forEachResourceAlias(
        value, [&](Value alias) { coveredValues.insert(alias); });
  }

  // Assign the transient values to slabs. The values are assigned in the order
  // the stream.resource.pack canonicalizer sorts slices (stable by lifetime
  // interval) so that the slab sizes computed during assignment match the
  // layout --iree-stream-layout-slices produces later on.
  llvm::stable_sort(transientValues, [](const TransientValue &lhs,
                                        const TransientValue &rhs) {
    return std::make_pair(lhs.lifetimeStart, lhs.lifetimeEnd) <
           std::make_pair(rhs.lifetimeStart, rhs.lifetimeEnd);
  });
  auto resourceConfig =
      lookupPackResourceConfig(executeOp.getAffinityAttr(), executeOp);
  SmallVector<TransientSlab, 1> slabs;
  for (auto &transientValue : transientValues) {
    assignToTransientSlab(transientValue, resourceConfig, slabs);
  }

  SmallVector<TransientAllocation> allocations;
  auto indexType = externalBuilder.getIndexType();
  auto transientType = externalBuilder.getType<IREE::Stream::ResourceType>(
      IREE::Stream::Lifetime::Transient);
  auto timepointType = externalBuilder.getType<IREE::Stream::TimepointType>();
  auto asmState = getRootAsmState(executeOp->getParentOp());
  for (auto &slab : slabs) {
    // Insert the stream.resource.pack op to compute the slices and total size
    // of the transient allocation required. The op takes the slices as
    // parallel lists with the lifetime intervals flattened to
    // [start0, end0, start1, end1, ...].
    SmallVector<Location> locs;
    SmallVector<int64_t> lifetimeIntervals;
    SmallVector<Value> dynamicSliceSizes;
    for (auto &transientValue : slab.values) {
      locs.push_back(transientValue.value.getLoc());
      lifetimeIntervals.push_back(transientValue.lifetimeStart);
      lifetimeIntervals.push_back(transientValue.lifetimeEnd);
      dynamicSliceSizes.push_back(transientValue.allocationSize);
    }
    auto fusedLoc = externalBuilder.getFusedLoc(locs);
    llvm::Repeated<Type> packedOffsetTypes(dynamicSliceSizes.size(), indexType);
    auto packOp = IREE::Stream::ResourcePackOp::create(
        externalBuilder, fusedLoc, indexType, packedOffsetTypes,
        /*offset=*/nullptr,
        externalBuilder.getIndexArrayAttr(lifetimeIntervals), dynamicSliceSizes,
        executeOp.getAffinityAttr());

    // Allocate the transient storage for the entire packed slab.
    auto allocaOp = IREE::Stream::ResourceAllocaOp::create(
        externalBuilder, fusedLoc, transientType, timepointType,
        packOp.getTotalLength(),
        /*indeterminate_lifetime=*/UnitAttr{}, executeOp.getAwaitTimepoint(),
        executeOp.getAffinityAttr());
    TransientAllocation allocation;
    allocation.awaitTimepoint = allocaOp.getResultTimepoint();
    allocation.reservation = allocaOp.getResult();
    allocation.reservationSize = allocaOp.getStorageSize();
    allocation.capturedArg = executeOp.getBody().front().addArgument(
        allocation.reservation.getType(), allocation.reservation.getLoc());

    // Map values to their ranges within the slab.
    for (auto [transientValue, offset, length] :
         llvm::zip_equal(slab.values, packOp.getPackedOffsets(),
                         packOp.getDynamicSliceSizes())) {
      auto resourceRange = ResourceRange(
          allocation.capturedArg, allocation.reservationSize, offset, length);
      scope.mapResourceRange(transientValue.value, resourceRange,
                             asmState.get());
    }

    allocations.push_back(allocation);
  }
  return allocations;
}

//===----------------------------------------------------------------------===//
// Affinity utilities
//===----------------------------------------------------------------------===//

// Flatten optimal sets before joining them. Joining two complete optimal sets
// can otherwise retain a nested set, which is not a valid allocation device
// list for Stream-to-HAL's allocator selection.
static IREE::Stream::AffinityAttr
joinAllocationAffinities(ArrayRef<IREE::Stream::AffinityAttr> affinities) {
  SmallVector<IREE::Stream::AffinityAttr> leaves;
  std::function<void(IREE::Stream::AffinityAttr)> appendLeaves =
      [&](IREE::Stream::AffinityAttr affinity) {
        if (!affinity) {
          return;
        }
        if (auto optimal = dyn_cast<IREE::HAL::DeviceOptimalAttr>(affinity)) {
          for (auto child : optimal.getAffinities()) {
            appendLeaves(child);
          }
        } else if (!llvm::is_contained(leaves, affinity)) {
          leaves.push_back(affinity);
        }
      };
  for (auto affinity : affinities) {
    appendLeaves(affinity);
  }
  return IREE::Stream::AffinityAttr::joinOR(leaves);
}

// Walks up the use-def chain to find an affinity the given local value is
// pinned to. May return nullptr if there's no assigned affinity and the
// enclosing execution region affinity should be used.
//
// TODO(benvanik): change this to use an affinity analysis on the escaping
// value instead. The local value may not have a transfer associated with it.
static IREE::Stream::AffinityAttr findLocalValueAffinity(Value value) {
  while (value) {
    auto definingOp = value.getDefiningOp();
    if (!definingOp) {
      // Block argument or something we don't track locally.
      return {};
    } else if (auto transferOp =
                   dyn_cast<IREE::Stream::AsyncTransferOp>(definingOp)) {
      return transferOp.getResultAffinityAttr();
    } else if (auto regionOp = dyn_cast<RegionBranchOpInterface>(definingOp)) {
      // A region op with a yielded value (like stream.async.concurrent).
      // Note that we always want to check for tied ops first as that will let
      // us skip over the region entirely.
      if (auto tiedOp = dyn_cast<IREE::Util::TiedOpInterface>(definingOp)) {
        if (auto tiedValue = tiedOp.getTiedResultOperand(value)) {
          value = tiedValue;
          continue;
        }
      }
      unsigned resultIndex = cast<OpResult>(value).getResultNumber();
      auto &block = regionOp.getOperation()->getRegion(0).front();
      auto terminatorOp =
          cast<RegionBranchTerminatorOpInterface>(block.getTerminator());
      value = terminatorOp.getSuccessorOperands(
          RegionSuccessor(regionOp.getOperation()))[resultIndex];
    } else if (auto tiedOp =
                   dyn_cast<IREE::Util::TiedOpInterface>(definingOp)) {
      // If the producer is tied then try to get the operand.
      value = tiedOp.getTiedResultOperand(value);
    } else {
      // Analysis blocked.
      break;
    }
  }
  return {};
}

// Finds an execution region result value for the given region value, if any.
// This will recursively walk tied values to try to reach the region yield.
static Value findEscapingResultValue(Value regionValue) {
  SmallVector<OpOperand *> worklist;
  llvm::append_range(worklist, llvm::make_pointer_range(regionValue.getUses()));
  while (!worklist.empty()) {
    auto *use = worklist.pop_back_val();
    if (auto yieldOp = dyn_cast<IREE::Stream::YieldOp>(use->getOwner())) {
      Value parentValue =
          yieldOp->getParentOp()->getResult(use->getOperandNumber());
      if (isa<IREE::Stream::AsyncExecuteOp>(parentValue.getDefiningOp())) {
        // TODO(benvanik): return a set if multiple escapes?
        return parentValue;
      }
      llvm::append_range(worklist,
                         llvm::make_pointer_range(parentValue.getUses()));
    } else if (auto tiedOp =
                   dyn_cast<IREE::Util::TiedOpInterface>(use->getOwner())) {
      for (auto tiedResult :
           tiedOp.getOperandTiedResults(use->getOperandNumber())) {
        llvm::append_range(worklist,
                           llvm::make_pointer_range(tiedResult.getUses()));
      }
    }
  }
  return {};
}

// Attempts to derive an allocation affinity for a result of an execution op.
// This will be a combination of the producer (the execute op) and all analyzed
// users and transfer targets.
static IREE::Stream::AffinityAttr
deriveResultAffinity(IREE::Stream::AffinityOpInterface executeOp,
                     Value resultValue, Value regionValue,
                     AffinityAnalysis &affinityAnalysis) {
  SmallVector<IREE::Stream::AffinityAttr> usageAffinities;
  if (affinityAnalysis.tryLookupPinnedAffinities(resultValue,
                                                 usageAffinities)) {
    LLVM_DEBUG({
      llvm::dbgs() << "  => affinity analysis provided pinned op affinities: ";
      IREE::Stream::AffinityAttr::joinOR(usageAffinities).print(llvm::dbgs());
      llvm::dbgs() << "\n";
    });
  } else if (affinityAnalysis.tryLookupResourceUsageAffinity(resultValue,
                                                             usageAffinities)) {
    LLVM_DEBUG({
      llvm::dbgs() << "  => affinity analysis provided allocation affinities: ";
      IREE::Stream::AffinityAttr::joinOR(usageAffinities).print(llvm::dbgs());
      llvm::dbgs() << "\n";
    });
  }
  if (auto localAllocationAffinity = findLocalValueAffinity(regionValue)) {
    usageAffinities.push_back(localAllocationAffinity);
    LLVM_DEBUG({
      llvm::dbgs() << "  => merging local value affinity: ";
      localAllocationAffinity.print(llvm::dbgs());
      llvm::dbgs() << "\n";
    });
  } else {
    usageAffinities.push_back(executeOp.getAffinityAttr());
    LLVM_DEBUG({
      llvm::dbgs() << "  => merging execution affinity: ";
      executeOp.getAffinityAttr().print(llvm::dbgs());
      llvm::dbgs() << "\n";
    });
  }
  auto allocationAffinity = IREE::Stream::AffinityAttr::joinOR(usageAffinities);
  LLVM_DEBUG({
    llvm::dbgs() << "  => final affinity: ";
    allocationAffinity.print(llvm::dbgs());
    llvm::dbgs() << "\n";
  });
  return allocationAffinity;
}

//===----------------------------------------------------------------------===//
// Constant allocation
//===----------------------------------------------------------------------===//

struct ConstantReservation {
  IREE::Stream::AsyncConstantOp constantOp;
  Value resource;
  Value resourceSize;
  // NOTE: may be nullptr if the constant is not used within the region.
  BlockArgument capturedArg;
};

struct ConstantAllocation {
  IREE::Stream::ResourceConstantsOp constantsOp;
  SmallVector<ConstantReservation> reservations;
};

// Returns true if |value| has one use and it is a stream.yield op.
static bool isOnlyUseYield(Value value) {
  for (auto *user : value.getUsers()) {
    if (!isa<IREE::Stream::YieldOp>(user)) {
      return false;
    }
  }
  return true;
}

static ConstantAllocation
allocateConstantBatch(IREE::Stream::AsyncExecuteOp executeOp,
                      IREE::Stream::AffinityAttr affinityAttr,
                      ArrayRef<IREE::Stream::AsyncConstantOp> constantOps,
                      OpBuilder &externalBuilder) {
  // Allocate a new constant upload op and insert a subview for each constant.
  SmallVector<Location> locs;
  SmallVector<Type> resultTypes;
  SmallVector<Attribute> initialValues;
  SmallVector<Value> resultSizes;
  for (auto constantOp : constantOps) {
    locs.push_back(constantOp.getLoc());
    resultTypes.push_back(constantOp.getResult().getType());
    initialValues.push_back(constantOp.getValue());
    resultSizes.push_back(constantOp.getResultSize());
  }
  auto timepointType = externalBuilder.getType<IREE::Stream::TimepointType>();
  ConstantAllocation allocation;
  allocation.constantsOp = IREE::Stream::ResourceConstantsOp::create(
      externalBuilder, externalBuilder.getFusedLoc(locs), resultTypes,
      timepointType, externalBuilder.getArrayAttr(initialValues), resultSizes,
      affinityAttr);

  // Remap original constants to reservations.
  auto &entryBlock = executeOp.getBody().front();
  for (auto it : llvm::enumerate(constantOps)) {
    unsigned idx = static_cast<unsigned>(it.index());
    auto constantOp = it.value();
    ConstantReservation reservation;
    reservation.constantOp = constantOp;

    // Grab the returned resource from the upload op. This will later likely
    // be subviewed but all we know here is what the subview result will be.
    reservation.resource = allocation.constantsOp.getResults()[idx];
    reservation.resourceSize = allocation.constantsOp.getResultSizes()[idx];

    // Capture the subview resource and switch all uses of the internal op if
    // there are any. Otherwise, if it's just yield, we can avoid the capture
    // and implicit dependency.
    if (!constantOp.use_empty() && !isOnlyUseYield(constantOp.getResult())) {
      reservation.capturedArg = entryBlock.addArgument(
          constantOp.getResult().getType(), constantOp.getLoc());
    }

    allocation.reservations.push_back(reservation);
  }

  return allocation;
}

// Extracts stream.async.constant ops with the given lifetime from |executeOp|
// into their own dedicated stream.resource.constants upload op. The uploaded
// constants will be captured by the region for use within as if they had still
// existed in there.
static SmallVector<ConstantAllocation> extractConstantsWithLifetime(
    IREE::Stream::AsyncExecuteOp executeOp, IREE::Stream::Lifetime lifetime,
    AffinityAnalysis &affinityAnalysis, OpBuilder &externalBuilder) {
  SmallVector<ConstantAllocation> constantAllocations;

  [[maybe_unused]] std::unique_ptr<AsmState> asmState;
  LLVM_DEBUG(asmState = std::make_unique<AsmState>(executeOp->getParentOp()));

  // Bucket constant ops by affinity and whether they are global (from our
  // perspective, in that they escape into the global program) or local (only
  // used within this region and guaranteed dead by the end).
  using ConstantsForAffinityMap =
      llvm::MapVector<IREE::Stream::AffinityAttr,
                      SmallVector<IREE::Stream::AsyncConstantOp>>;
  ConstantsForAffinityMap globalConstantOps;
  ConstantsForAffinityMap localConstantOps;
  for (auto constantOp : executeOp.getOps<IREE::Stream::AsyncConstantOp>()) {
    // Match only the lifetime being requested.
    Value regionValue = constantOp.getResult();
    if (cast<IREE::Stream::ResourceType>(regionValue.getType()).getLifetime() !=
        lifetime) {
      continue;
    }

    // Try to find the escaping result value in the parent of the execution
    // region. This may fail if the value never escapes, indicating that its
    // affinity is local to the region.
    Value resultValue = findEscapingResultValue(regionValue);

    LLVM_DEBUG({
      llvm::dbgs() << "Bucketing ";
      llvm::dbgs() << (resultValue ? "escaping (globalish)"
                                   : "non-escaping (local)");
      llvm::dbgs() << " constant op for lifetime based on affinity: ";
      constantOp.print(llvm::dbgs(), *asmState);
      llvm::dbgs() << "\n";
    });

    // Find a pinned affinity for the value or inherit the execution region
    // affinity.
    IREE::Stream::AffinityAttr allocationAffinity;
    if (resultValue) {
      allocationAffinity = deriveResultAffinity(executeOp, resultValue,
                                                regionValue, affinityAnalysis);
      LLVM_DEBUG({
        llvm::dbgs() << "  => derived constant result affinity: ";
        allocationAffinity.print(llvm::dbgs());
        llvm::dbgs() << "\n";
      });
    } else {
      if (auto localAllocationAffinity = findLocalValueAffinity(regionValue)) {
        allocationAffinity = localAllocationAffinity;
        LLVM_DEBUG({
          llvm::dbgs() << "  => using local value affinity (non-escaping): ";
          allocationAffinity.print(llvm::dbgs());
          llvm::dbgs() << "\n";
        });
      } else {
        allocationAffinity = executeOp.getAffinityAttr();
        LLVM_DEBUG({
          llvm::dbgs()
              << "  => using execution affinity (non-escaping, unannotated): ";
          allocationAffinity.print(llvm::dbgs());
          llvm::dbgs() << "\n";
        });
      }
    }

    // Append to affinity bucket.
    if (resultValue) {
      globalConstantOps[allocationAffinity].push_back(constantOp);
    } else {
      localConstantOps[allocationAffinity].push_back(constantOp);
    }
  }

  // Allocate constant upload ops per unique affinity.
  // TODO(benvanik): rewrite this file (or handle constants in a new earlier
  // pass) so that we can use transient allocations for localConstantOps. Today
  // we run all initializers to completion and are (as much as we can be) pretty
  // sure the non-transient allocation gets released by the time we get back to
  // user code.
  for (auto [affinityAttr, constantOps] : globalConstantOps) {
    constantAllocations.push_back(allocateConstantBatch(
        executeOp, affinityAttr, constantOps, externalBuilder));
  }
  for (auto [affinityAttr, constantOps] : localConstantOps) {
    constantAllocations.push_back(allocateConstantBatch(
        executeOp, affinityAttr, constantOps, externalBuilder));
  }

  return constantAllocations;
}

// Extracts stream.async.constant ops from |executeOp| into their own dedicated
// stream.resource.constants upload ops per lifetime. The uploaded constants
// will be captured by the region for use within as if they had still existed in
// there.
static SmallVector<ConstantAllocation>
extractConstants(IREE::Stream::AsyncExecuteOp executeOp,
                 AffinityAnalysis &affinityAnalysis,
                 OpBuilder &externalBuilder) {
  SmallVector<ConstantAllocation> allocations;
  llvm::append_range(
      allocations,
      extractConstantsWithLifetime(executeOp, IREE::Stream::Lifetime::Constant,
                                   affinityAnalysis, externalBuilder));
  llvm::append_range(
      allocations,
      extractConstantsWithLifetime(executeOp, IREE::Stream::Lifetime::Variable,
                                   affinityAnalysis, externalBuilder));
  return allocations;
}

//===----------------------------------------------------------------------===//
// Execution region result allocation
//===----------------------------------------------------------------------===//

struct ResultReservation {
  // Location of the result used for attribution.
  Location loc;
  // Original execution region result.
  Value result;
  // Resource type to allocate.
  IREE::Stream::ResourceType resultType;
  // Size of the result resource in bytes.
  Value resultSize;
  // Value passed to the stream.yield inside of the execution region.
  Value yieldValue;
};

struct ResultReservationSet {
  SmallVector<ResultReservation> reservations;
  // Locations of all reservations.
  SmallVector<Location> reservationLocs;
  // Types of all reservations.
  SmallVector<Type> reservationTypes;
  // Size of each resource reservation.
  SmallVector<Value> reservationSizes;
};

struct ResultAllocation {
  // Affinity for the allocations.
  IREE::Stream::AffinityAttr affinityAttr;
  // Reservations bucketed by lifetime.
  SmallVector<ResultReservationSet> reservationSets;
};

// A map of allocation placement affinities to the alloc reservations requested.
using ResultAllocationMap =
    llvm::MapVector<IREE::Stream::AffinityAttr, SmallVector<ResultReservation>>;

// Splits |reservations| (all with the same affinity and lifetime) into one or
// more sets such that the packed size of each set stays within the max
// allocation size of |resourceConfig|. The packed size is computed with the
// same algorithm --iree-stream-layout-slices uses for the stream.resource.pack
// op created for each set; all reservations of a set have overlapping
// lifetimes. A reservation that by itself exceeds the limit gets a set of its
// own. Dynamically-sized reservations are not accounted for as their size is
// unknown at compile time (see the NOTE on assignToTransientSlab about sizes
// that only become constant later on). Order of the reservations is preserved.
static void
appendSizeLimitedSets(MutableArrayRef<ResultReservation> reservations,
                      IREE::Stream::ResourceConfigAttr resourceConfig,
                      SmallVectorImpl<ResultReservationSet> &sets) {
  int64_t maxAllocationSize = getMaxAllocationSizeOrUnlimited(resourceConfig);
  ResultReservationSet *set = nullptr;
  std::optional<StaticSlicePacker> packer;
  for (auto &reservation : reservations) {
    std::optional<int64_t> staticSize =
        getStaticSliceSize(reservation.resultSize);
    if (!set ||
        (staticSize && !packer->empty() &&
         packer->getTotalSizeWith(0, 0, *staticSize) > maxAllocationSize)) {
      set = &sets.emplace_back();
      packer.emplace(resourceConfig.getMinBufferOffsetAlignment(),
                     resourceConfig.getMinBufferRangeAlignment());
    }
    if (staticSize) {
      packer->add(0, 0, *staticSize);
    }
    set->reservationLocs.push_back(reservation.loc);
    set->reservationTypes.push_back(reservation.resultType);
    set->reservationSizes.push_back(reservation.resultSize);
    set->reservations.push_back(std::move(reservation));
  }
}

// Produces parameters for one or more result allocations composed of an ordered
// set of |reservations| with matching lifetimes. Allocations will be bucketed
// both by their allocation affinity (where they should be placed) and their
// lifetime (how long they're expected to live). Each bucket is further split
// so that no allocation exceeds the max allocation size of the resource config
// of the allocation affinity.
static std::vector<ResultAllocation>
reserveResultAllocations(ResultAllocationMap &reservationMap,
                         IREE::Stream::AsyncExecuteOp executeOp) {
  std::vector<ResultAllocation> result;
  for (auto &[affinityAttr, reservations] : reservationMap) {
    // The allocation (and its stream.resource.pack op) is placed on
    // |affinityAttr|, which may differ from the affinity of |executeOp|.
    auto resourceConfig = lookupPackResourceConfig(affinityAttr, executeOp);

    // We want deterministic ordering of the allocations for each lifetime type
    // so we bucket by lifetime here and then only emit non-empty buckets.
    SmallVector<SmallVector<ResultReservation>> lifetimeBuckets(
        IREE::Stream::getMaxEnumValForLifetime() + 1);
    for (auto &reservation : reservations) {
      lifetimeBuckets[static_cast<unsigned>(
                          reservation.resultType.getLifetime())]
          .push_back(std::move(reservation));
    }
    SmallVector<ResultReservationSet> sets;
    for (auto &lifetimeBucket : lifetimeBuckets) {
      appendSizeLimitedSets(lifetimeBucket, resourceConfig, sets);
    }
    result.push_back(ResultAllocation{affinityAttr, std::move(sets)});
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Execution region allocation
//===----------------------------------------------------------------------===//

// Walks the use-def chain to find a transitive escape of |seedValue| and
// returns the outer region result (if any).
static Value findTiedYieldResult(Value seedValue) {
  auto regionOp =
      cast<RegionBranchOpInterface>(seedValue.getParentRegion()->getParentOp());
  SmallVector<RegionSuccessor> regions;
  regionOp.getSuccessorRegions(regionOp->getRegion(0), regions);
  auto results = regionOp.getSuccessorInputs(regions.front());
  SmallVector<Value> worklist;
  worklist.push_back(seedValue);
  while (!worklist.empty()) {
    auto value = worklist.pop_back_val();
    for (auto &use : value.getUses()) {
      if (auto tiedOp = dyn_cast<IREE::Util::TiedOpInterface>(use.getOwner())) {
        worklist.append(tiedOp.getOperandTiedResults(use.getOperandNumber()));
      } else if (isa<IREE::Stream::YieldOp>(use.getOwner())) {
        // Escaping through a yield.
        return results[use.getOperandNumber()];
      }
    }
  }
  return {};
}

// Returns a reversed list of subrange operations that lead from an initial
// resource down a sequence to |derivedValue|. The first element in the list
// will be the last subview of |derivedValue| and the last element will be the
// first subview.
static SmallVector<IREE::Util::SubrangeOperand>
gatherSubranges(Value derivedValue) {
  SmallVector<IREE::Util::SubrangeOperand> subrangeStack;
  Value baseValue = derivedValue;
  while (auto definingOp = dyn_cast_if_present<IREE::Util::TiedOpInterface>(
             baseValue.getDefiningOp())) {
    auto tiedValue = definingOp.getTiedResultOperand(baseValue);
    if (!tiedValue) {
      break;
    }
    if (auto subrangeOp = dyn_cast<IREE::Util::SubrangeOpInterface>(
            definingOp.getOperation())) {
      if (subrangeOp.getSubrangeResource() == tiedValue) {
        subrangeStack.push_back(IREE::Util::SubrangeOperand{
            subrangeOp.getSubrangeResource(),
            subrangeOp.getSubrangeResourceSize(),
            subrangeOp.getSubrangeOffset(), subrangeOp.getSubrangeLength()});
      }
    }
    baseValue = tiedValue;
  }
  return subrangeStack;
}

// Returns a resource range for |resultValue| mapping to the base resource.
//
// Example:
//   %0 = resource
//   %1 = subview %0[%a for %a_length]
//   %2 = subview %0[%b for %b_length]
//   return %3 <- result
// -> range(%0[(%a + %b) for %b_length])
static ResourceRange deriveResourceRangeFromResult(Value resultValue,
                                                   Value resultSize,
                                                   OpBuilder &builder) {
  auto subranges = gatherSubranges(resultValue);
  if (subranges.empty()) {
    return ResourceRange(resultValue, resultSize);
  }

  // TODO(benvanik): switch to affine.apply when fully supported.
  Value offset;
  for (auto subrange : llvm::reverse(subranges)) {
    if (offset) {
      offset = builder.createOrFold<arith::AddIOp>(resultValue.getLoc(), offset,
                                                   subrange.offset);
    } else {
      offset = subrange.offset;
    }
  }

  return ResourceRange(subranges.back().resource, subranges.back().resourceSize,
                       offset, resultSize);
}

// Returns true if |op| is guaranteed to only be executed once in the program.
// This naively checks that the op is in the entry block of an initializer. If
// we really wanted to do this analysis we should do it in a dedicated pass that
// checks the whole call graph in order to detect if the op is in a function
// called from an initializer or in a conditional.
static bool isExecutedOnce(Operation *op) {
  auto parentOp =
      dyn_cast<IREE::Util::InitializerOpInterface>(op->getParentOp());
  return parentOp && op->getBlock() == &parentOp.getInitializerRegion().front();
}

// Follow an inner concurrent capture back to the execution region operand.
static Value resolveExecutionCapture(Value value,
                                     IREE::Stream::AsyncExecuteOp executeOp) {
  value = IREE::Util::TiedOpInterface::findTiedBaseValue(value);
  while (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &executeOp.getBody().front()) {
      return arg;
    }
    auto concurrentOp = dyn_cast<IREE::Stream::AsyncConcurrentOp>(
        arg.getOwner()->getParentOp());
    if (!concurrentOp) {
      break;
    }
    value = IREE::Util::TiedOpInterface::findTiedBaseValue(
        concurrentOp.getResourceOperands()[arg.getArgNumber()]);
  }
  return value;
}

// A concurrent region may yield a reusable transfer without tying its result.
// Follow that yield when deciding whether an execute result needs storage.
static IREE::Stream::AsyncTransferOp findReusableTransfer(Value value) {
  value = IREE::Util::TiedOpInterface::findTiedBaseValue(value);
  while (auto concurrentOp =
             value.getDefiningOp<IREE::Stream::AsyncConcurrentOp>()) {
    auto yieldOp = cast<IREE::Stream::YieldOp>(
        concurrentOp.getBody().front().getTerminator());
    value = IREE::Util::TiedOpInterface::findTiedBaseValue(
        yieldOp.getResourceOperands()[cast<OpResult>(value).getResultNumber()]);
  }
  auto transferOp = value.getDefiningOp<IREE::Stream::AsyncTransferOp>();
  if (!transferOp ||
      transferOp.getEffectiveStorage() != TransferStorage::Reuse) {
    return {};
  }
  return transferOp;
}

// A reuse transfer is a storage handoff, not a request to allocate a buffer on
// the target. Check that the existing allocation can be used at both endpoints
// before changing the allocation plan. In particular, a topology link alone
// says nothing about an imported buffer or a buffer allocated for one device.
static LogicalResult
verifyReusableTransfer(IREE::Stream::AsyncTransferOp transferOp,
                       IREE::Stream::AsyncExecuteOp executeOp,
                       DenseMap<Value, IREE::Stream::AffinityAttr>
                           &localReuseAllocationAffinities) {
  if (transferOp.getEffectiveStorage() != TransferStorage::Reuse) {
    return success();
  }
  if (transferOp.getSource().getType() != transferOp.getResult().getType()) {
    return transferOp.emitOpError()
           << "reuse across resource lifetimes is not supported by allocation "
              "scheduling";
  }
  if (transferOp.getSourceSize() != transferOp.getResultSize()) {
    return transferOp.emitOpError()
           << "reuse requires the source and result to have the same size";
  }

  auto sourceAffinity = transferOp.getSourceAffinityAttr();
  auto targetAffinity = transferOp.getResultAffinityAttr();
  auto executionAffinity =
      IREE::Stream::AffinityAttr::lookupOrDefault(executeOp);
  Value source = resolveExecutionCapture(transferOp.getSource(), executeOp);
  auto sourceArg = dyn_cast<BlockArgument>(source);
  Value outerBase;
  if (sourceArg && sourceArg.getOwner() == &executeOp.getBody().front()) {
    outerBase = executeOp.getResourceOperands()[sourceArg.getArgNumber()];
    // Imports are tied to their HAL source, but their affinity assertion is
    // attached to the import itself. Stop there while following subviews and
    // other forwarding resource values.
    while (outerBase && !isa_and_nonnull<IREE::Stream::TensorImportOp,
                                         IREE::Stream::ResourceAllocaOp,
                                         IREE::Stream::ResourceAllocOp>(
                            outerBase.getDefiningOp())) {
      auto tiedOp = dyn_cast_if_present<IREE::Util::TiedOpInterface>(
          outerBase.getDefiningOp());
      if (!tiedOp) {
        break;
      }
      Value tiedValue = tiedOp.getTiedResultOperand(outerBase);
      if (!tiedValue) {
        break;
      }
      outerBase = tiedValue;
    }
  }
  IREE::Stream::AffinityAttr allocationAffinity;
  IREE::Stream::AffinityAttr importAffinity;
  bool hasKnownAllocation = false;
  bool hasKnownImport = false;
  if (outerBase) {
    if (auto allocaOp =
            outerBase.getDefiningOp<IREE::Stream::ResourceAllocaOp>()) {
      hasKnownAllocation = true;
      allocationAffinity =
          IREE::Stream::AffinityAttr::lookupOrDefault(allocaOp);
    } else if (auto allocOp =
                   outerBase.getDefiningOp<IREE::Stream::ResourceAllocOp>()) {
      hasKnownAllocation = true;
      allocationAffinity = IREE::Stream::AffinityAttr::lookupOrDefault(allocOp);
    } else if (auto importOp =
                   outerBase.getDefiningOp<IREE::Stream::TensorImportOp>()) {
      hasKnownImport = true;
      importAffinity = IREE::Stream::AffinityAttr::lookupOrDefault(importOp);
    }
  }
  if (!sourceAffinity && outerBase) {
    sourceAffinity = importAffinity;
  }
  sourceAffinity = sourceAffinity ? sourceAffinity : executionAffinity;
  targetAffinity = targetAffinity ? targetAffinity : executionAffinity;
  if (!sourceAffinity || !targetAffinity) {
    return transferOp.emitOpError()
           << "reuse requires resolved source and target affinities";
  }
  if (hasKnownAllocation && !allocationAffinity) {
    return transferOp.emitOpError()
           << "reuse source allocation has unresolved affinity";
  }
  if (hasKnownImport && !importAffinity) {
    return transferOp.emitOpError()
           << "reuse imported buffer has unresolved affinity";
  }
  if (importAffinity && sourceAffinity != importAffinity) {
    return transferOp.emitOpError()
           << "reuse source affinity differs from its imported buffer";
  }
  if (allocationAffinity &&
      allocationAffinity !=
          IREE::Stream::AffinityAttr::joinOR(
              {allocationAffinity, sourceAffinity, targetAffinity})) {
    return transferOp.emitOpError()
           << "reuse source allocation is not accessible to both devices";
  }
  if (!sourceArg && source.getDefiningOp() &&
      source.getParentRegion() == &executeOp.getBody()) {
    auto producerAffinity = findLocalValueAffinity(source);
    producerAffinity = producerAffinity ? producerAffinity : executionAffinity;
    if (!producerAffinity || sourceAffinity != producerAffinity) {
      return transferOp.emitOpError()
             << "reuse local source affinity differs from its producer";
    }
  }
  if (sourceAffinity == targetAffinity) {
    return success();
  }

  auto moduleOp = executeOp->getParentOfType<ModuleOp>();
  auto topology =
      moduleOp->getAttrOfType<IREE::Stream::AffinityTopologyAttrInterface>(
          "stream.topology");
  if (!topology ||
      (!topology.hasUnifiedMemory(sourceAffinity, targetAffinity) &&
       !topology.hasTransparentAccess(sourceAffinity, targetAffinity))) {
    return transferOp.emitOpError()
           << "reuse requires shared access between source and target devices";
  }

  if (!sourceArg || sourceArg.getOwner() != &executeOp.getBody().front()) {
    // A local transient producer can use the escaping result reservation as
    // its backing storage. Place that reservation on an optimal affinity set
    // containing both endpoints. Stream-to-HAL's allocator.select requires
    // its chosen allocator to service every device in the set; the topology
    // link above only establishes that sharing is semantically permitted.
    auto sourceType = cast<IREE::Stream::ResourceType>(source.getType());
    auto yieldOp = cast<IREE::Stream::YieldOp>(
        executeOp.getBody().front().getTerminator());
    bool directlyEscapes = llvm::is_contained(yieldOp.getResourceOperands(),
                                              transferOp.getResult());
    if (sourceType.getLifetime() != IREE::Stream::Lifetime::Transient ||
        source != transferOp.getSource() || !source.getDefiningOp() ||
        source.getParentRegion() != &executeOp.getBody() || !directlyEscapes) {
      return transferOp.emitOpError()
             << "cross-device reuse requires a captured shared allocation "
                "or a directly escaping local transient producer";
    }
    auto &allocationAffinity = localReuseAllocationAffinities[source];
    allocationAffinity = joinAllocationAffinities(
        {allocationAffinity, sourceAffinity, targetAffinity});
    if (!allocationAffinity) {
      return transferOp.emitOpError()
             << "reuse cannot form a shared allocation affinity";
    }
    return success();
  }
  if (!allocationAffinity) {
    return transferOp.emitOpError()
           << "reuse source allocation is not accessible to both devices";
  }
  return success();
}

// TODO(benvanik): find a way to split this up. We could probably do this in
// several passes each time pulling out different resource types, however the
// analysis we perform needs to see the original form and getting a shared
// analysis that is durable across passes is difficult. We could at least not
// have a giant function in here. The split between constants and results (which
// includes variables) also creates suboptimal IR as with initialized variables
// we end up with two independent allocations that could otherwise be one.

// Performs allocation for all results and local region transients of the given
// |executeOp| region. IR will be inserted around the op in its parent block.
static LogicalResult
allocateExecutionRegion(IREE::Stream::AsyncExecuteOp executeOp,
                        AffinityAnalysis &affinityAnalysis) {
  LLVM_DEBUG(llvm::dbgs() << "[[ Allocating execution region ]]\n");

  DenseMap<Value, IREE::Stream::AffinityAttr> localReuseAllocationAffinities;
  WalkResult reuseCheck =
      executeOp.getBody().walk([&](IREE::Stream::AsyncTransferOp transferOp) {
        return failed(verifyReusableTransfer(transferOp, executeOp,
                                             localReuseAllocationAffinities))
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      });
  if (reuseCheck.wasInterrupted()) {
    return failure();
  }

  AllocationScope scope(executeOp);

  OpBuilder externalBuilder(executeOp);

  auto &entryBlock = executeOp.getBody().front();
  auto yieldOp = cast<IREE::Stream::YieldOp>(entryBlock.back());

  // We're going to allocate transients - if we do, we need to insert
  // corresponding deallocs. This tracks the (resource, resource_size) for
  // insertion below.
  SmallVector<std::pair<Value, Value>> pendingReleases;

  SmallVector<Value> newAwaitTimepoints;
  SmallVector<Value> newOperands;
  SmallVector<Value> newOperandSizes;
  SmallVector<std::pair<Value, Value>> resultReplacements;
  SetVector<Value> handledResults;
  if (executeOp.getAwaitTimepoint()) {
    newAwaitTimepoints.push_back(executeOp.getAwaitTimepoint());
  }
  llvm::append_range(newOperands, executeOp.getResourceOperands());
  llvm::append_range(newOperandSizes, executeOp.getResourceOperandSizes());
  SmallVector<Value> joinTimepoints;

  // TODO(#11249): pre-scan region for collectives and handle in-place behavior
  // where send aliases recv. We probably want to do this early in case both
  // values are produced locally and escape the region.

  // First find all constants and pull them out into a dedicated constant upload
  // op. We'll then capture the result and use that to initialize variables and
  // constants within the region. Note that this removes ops from the region and
  // as such we want to run it first before we go allocate transients.
  auto constantAllocations =
      extractConstants(executeOp, affinityAnalysis, externalBuilder);
  for (auto &constantAllocation : constantAllocations) {
    bool anyCaptured = false;
    for (auto &reservation : constantAllocation.reservations) {
      if (reservation.capturedArg) {
        newOperands.push_back(reservation.resource);
        newOperandSizes.push_back(reservation.resourceSize);
        anyCaptured = true;
      }
      LLVM_DEBUG({
        AsmState asmState(executeOp->getParentOp());
        llvm::dbgs() << "    ";
        reservation.resource.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "{";
        reservation.resourceSize.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "}";
        if (reservation.capturedArg) {
          llvm::dbgs() << " captured as ";
          reservation.capturedArg.printAsOperand(llvm::dbgs(), asmState);
        }
        llvm::dbgs() << "\n";
      });
    }

    auto awaitTimepoint = constantAllocation.constantsOp.getResultTimepoint();
    if (anyCaptured) {
      // The execute region must depend on the constant upload as one or more
      // constants are used. All this code could be much more clever about
      // separating ones that have deps and ones that don't so that we minimize
      // the dependency chain.
      newAwaitTimepoints.push_back(awaitTimepoint);
      auto asmState = getRootAsmState(executeOp->getParentOp());
      LLVM_DEBUG({
        llvm::dbgs() << "  + adding await on dependent constant upload ";
        awaitTimepoint.printAsOperand(llvm::dbgs(), *asmState);
        llvm::dbgs() << "\n";
      });
      for (auto &reservation : constantAllocation.reservations) {
        auto resourceRange =
            ResourceRange(reservation.capturedArg, reservation.resourceSize);
        scope.mapResourceRange(reservation.constantOp, resourceRange,
                               asmState.get());
      }
    } else {
      // No deps within the execute op but we need to keep the dependency chain
      // valid: consumers of the execute op are expecting the constants to be
      // ready.
      joinTimepoints.push_back(awaitTimepoint);
      LLVM_DEBUG({
        AsmState asmState(executeOp->getParentOp());
        llvm::dbgs() << "  + adding join on non-dependent constant upload ";
        awaitTimepoint.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "\n";
      });
    }

    // Replace results of escaping uploads with the upload values.
    for (auto &reservation : constantAllocation.reservations) {
      auto result = findTiedYieldResult(reservation.constantOp.getResult());
      if (!result) {
        continue;
      }
      result.replaceAllUsesWith(reservation.resource);
      handledResults.insert(result);
      LLVM_DEBUG({
        AsmState asmState(executeOp->getParentOp());
        llvm::dbgs() << "  = replacing result ";
        result.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << " with upload ";
        reservation.resource.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "\n";
      });
    }
  }

  // Compute an updated set of operands/results. After allocation all results
  // must be tied to operands; it's possible though that this is already the
  // case by construction.
  auto asmState = getRootAsmState(executeOp->getParentOp());
  for (auto operand : llvm::enumerate(executeOp.getResourceOperands())) {
    unsigned operandIdx =
        executeOp.getTiedOperandsIndexAndLength().first + operand.index();
    auto operandSize = executeOp.getOperandSize(operandIdx);
    auto arg = entryBlock.getArgument(operand.index());
    LLVM_DEBUG({
      AsmState asmState(executeOp->getParentOp());
      llvm::dbgs() << "  - tying argument ";
      arg.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << " = ";
      operand.value().printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << "\n";
    });
    auto resourceRange = ResourceRange(arg, operandSize);
    scope.mapResourceRange(arg, resourceRange, asmState.get());
  }
  ResultAllocationMap resultReservations;
  SmallPtrSet<Value, 8> reusableSources;
  executeOp.getBody().walk([&](IREE::Stream::AsyncTransferOp transferOp) {
    if (transferOp.getEffectiveStorage() == TransferStorage::Reuse) {
      reusableSources.insert(transferOp.getSource());
    }
  });
  DenseMap<Value, Value> pendingSourceReservations;
  SmallVector<std::pair<Value, Value>> pendingReuseResultAliases;
  for (auto [resultValue, resultSize] :
       llvm::zip_equal(executeOp.getResults(), executeOp.getResultSizes())) {
    auto resultType = cast<IREE::Stream::ResourceType>(resultValue.getType());
    if (handledResults.contains(resultValue)) {
      resultReplacements.push_back(std::make_pair(resultValue, Value{}));
      continue;
    }

    // Find the internal op that defined the result.
    auto yieldValue =
        yieldOp.getResourceOperands()[resultValue.getResultNumber()];

    // Early-exit if we are tied to an operand and have storage already.
    auto tiedOperandIndex =
        executeOp.getTiedResultOperandIndex(resultValue.getResultNumber());
    if (tiedOperandIndex.has_value()) {
      // Already tied; no need to modify just map.
      auto tiedOperand = executeOp.getOperand(tiedOperandIndex.value());
      LLVM_DEBUG({
        auto arg = entryBlock.getArgument(tiedOperandIndex.value());
        AsmState asmState(executeOp->getParentOp());
        llvm::dbgs() << "  - tying operand ";
        tiedOperand.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << " = arg ";
        arg.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << " = ";
        resultValue.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "\n";
        auto subrangeStack = gatherSubranges(yieldValue);
        if (!subrangeStack.empty()) {
          llvm::dbgs() << "    -> subranges:\n";
          for (auto subrange : llvm::reverse(subrangeStack)) {
            llvm::dbgs() << "       ";
            subrange.resource.printAsOperand(llvm::dbgs(), asmState);
            llvm::dbgs() << "{";
            subrange.resourceSize.printAsOperand(llvm::dbgs(), asmState);
            llvm::dbgs() << "}[";
            subrange.offset.printAsOperand(llvm::dbgs(), asmState);
            llvm::dbgs() << " for ";
            subrange.length.printAsOperand(llvm::dbgs(), asmState);
            llvm::dbgs() << "]\n";
          }
        }
      });
      auto resourceRange = deriveResourceRangeFromResult(yieldValue, resultSize,
                                                         externalBuilder);
      scope.mapResourceRange(yieldValue, resourceRange, asmState.get());
      if (resourceRange.offset) {
        auto resultSubviewOp = IREE::Stream::ResourceSubviewOp::create(
            externalBuilder, yieldValue.getLoc(), tiedOperand,
            resourceRange.resourceSize, resourceRange.offset,
            resourceRange.length);
        resultReplacements.push_back(
            std::make_pair(resultValue, resultSubviewOp.getResult()));
      } else {
        resultReplacements.push_back(std::make_pair(resultValue, tiedOperand));
      }
      continue;
    }

    auto definingValue =
        IREE::Util::TiedOpInterface::findTiedBaseValue(yieldValue);
    auto *definingOp = definingValue.getDefiningOp();

    if (auto transferOp = findReusableTransfer(yieldValue)) {
      Value source = transferOp.getSource();
      if (transferOp->getParentRegion() != &executeOp.getBody()) {
        if (IREE::Util::TiedOpInterface::findTiedBaseValue(source) != source) {
          return transferOp.emitOpError()
                 << "reuse of a subview inside a concurrent region is not "
                    "supported";
        }
        source = resolveExecutionCapture(source, executeOp);
      }
      if (scope.hasResourceRange(source)) {
        auto sourceRange = scope.lookupResourceRange(source);
        auto resultRange = sourceRange;
        if (scope.hasResourceRange(yieldValue)) {
          resultRange = scope.lookupResourceRange(yieldValue);
        } else {
          for (auto subrange : llvm::reverse(gatherSubranges(yieldValue))) {
            resultRange.offset = scope.add(transferOp.getLoc(),
                                           resultRange.offset, subrange.offset);
            resultRange.length = subrange.length;
          }
        }
        auto sourceArg = dyn_cast<BlockArgument>(sourceRange.resource);
        if (!sourceArg || sourceArg.getOwner() != &entryBlock) {
          return transferOp.emitOpError()
                 << "reuse source has no captured backing allocation";
        }
        Value outerSource = newOperands[sourceArg.getArgNumber()];
        Value replacement = outerSource;
        if (!matchPattern(resultRange.offset, m_Zero()) ||
            resultRange.length != resultRange.resourceSize) {
          replacement = IREE::Stream::ResourceSubviewOp::create(
                            externalBuilder, transferOp.getLoc(), outerSource,
                            resultRange.resourceSize, resultRange.offset,
                            resultRange.length)
                            .getResult();
        }
        scope.mapResourceRange(yieldValue, resultRange, asmState.get());
        resultReplacements.emplace_back(resultValue, replacement);
        continue;
      }

      if (yieldValue != transferOp.getResult()) {
        return transferOp.emitOpError()
               << "reuse of a locally produced concurrent result is not "
                  "supported";
      }
      // A locally produced source can be allocated directly into the one
      // escaping reservation. Map the source first so the reuse result picks
      // up the same range through the alias set.
      if (IREE::Util::TiedOpInterface::findTiedBaseValue(source) != source) {
        return transferOp.emitOpError()
               << "reuse of a locally produced subview is not supported";
      }
      if (auto it = pendingSourceReservations.find(source);
          it != pendingSourceReservations.end()) {
        pendingReuseResultAliases.emplace_back(resultValue, it->second);
        continue;
      }
      auto allocationAffinity = deriveResultAffinity(
          executeOp, resultValue, yieldValue, affinityAnalysis);
      if (auto it = localReuseAllocationAffinities.find(source);
          it != localReuseAllocationAffinities.end()) {
        allocationAffinity =
            joinAllocationAffinities({allocationAffinity, it->second});
        if (!allocationAffinity) {
          return transferOp.emitOpError()
                 << "reuse cannot place the local source allocation";
        }
      }
      pendingSourceReservations[source] = resultValue;
      resultReservations[allocationAffinity].push_back(
          {transferOp.getLoc(), resultValue, resultType, resultSize, source});
      continue;
    }
    if (!definingOp) {
      // Directly returning an operand; this usually gets canonicalized away but
      // may be introduced by intermediate transformations.
      auto arg = cast<BlockArgument>(definingValue);
      auto operand = newOperands[arg.getArgNumber()];
      LLVM_DEBUG({
        AsmState asmState(executeOp->getParentOp());
        llvm::dbgs() << "  - passing through operand ";
        operand.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << " = arg ";
        arg.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << " = ";
        resultValue.printAsOperand(llvm::dbgs(), asmState);
        llvm::dbgs() << "\n";
      });
      resultReplacements.push_back(std::make_pair(resultValue, operand));
      continue;
    }

    // The full local source must own the reservation shared with a reuse
    // result. Reserving an escaping subview first would size that backing
    // allocation to the view and then alias the full transfer result to it.
    if (reusableSources.contains(definingValue) &&
        !gatherSubranges(yieldValue).empty()) {
      return executeOp.emitOpError()
             << "reuse of a locally produced escaping subview is not "
                "supported";
    }

    if (auto it = pendingSourceReservations.find(definingValue);
        it != pendingSourceReservations.end()) {
      pendingReuseResultAliases.emplace_back(resultValue, it->second);
      continue;
    }

    // Find a pinned affinity for the value or inherit the execution region
    // affinity.
    auto allocationAffinity = deriveResultAffinity(
        executeOp, resultValue, yieldValue, affinityAnalysis);
    if (auto it = localReuseAllocationAffinities.find(definingValue);
        it != localReuseAllocationAffinities.end()) {
      allocationAffinity =
          joinAllocationAffinities({allocationAffinity, it->second});
      if (!allocationAffinity) {
        return executeOp.emitOpError()
               << "reuse cannot place the local source allocation";
      }
    }

    // Queue up the allocation for packing.
    ResultReservation resultReservation = {
        definingOp->getLoc(), resultValue, resultType, resultSize, yieldValue,
    };
    LLVM_DEBUG({
      AsmState asmState(executeOp->getParentOp());
      llvm::dbgs() << "  + queuing pending result reservation allocation for ";
      resultReservation.result.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << "\n";
    });
    resultReservations[allocationAffinity].push_back(resultReservation);
    if (reusableSources.contains(definingValue)) {
      pendingSourceReservations[definingValue] = resultValue;
    }
  }
  for (auto &resultAllocation :
       reserveResultAllocations(resultReservations, executeOp)) {
    for (auto &reservationSet : resultAllocation.reservationSets) {
      // Allocate and tie an operand to the result.
      auto timepointType =
          externalBuilder.getType<IREE::Stream::TimepointType>();
      auto [allocaOp, suballocations] =
          IREE::Stream::ResourceAllocaOp::createSuballocations(
              timepointType, reservationSet.reservationTypes.front(),
              reservationSet.reservationLocs, reservationSet.reservationSizes,
              executeOp.getAwaitTimepoint(), resultAllocation.affinityAttr,
              externalBuilder);
      newAwaitTimepoints.push_back(allocaOp.getResultTimepoint());

      auto asmState = getRootAsmState(executeOp->getParentOp());
      LLVM_DEBUG({
        llvm::dbgs() << "  + alloc for result reservation set: ";
        allocaOp.print(llvm::dbgs(), *asmState);
        llvm::dbgs() << ":\n";
      });

      for (auto [reservation, suballocation] :
           llvm::zip_equal(reservationSet.reservations, suballocations)) {
        newOperands.push_back(suballocation);
        newOperandSizes.push_back(reservation.resultSize);
        resultReplacements.push_back(
            std::make_pair(reservation.result, suballocation));

        // Insert entry arg for the new operand tied all the way to the yield.
        auto arg =
            entryBlock.addArgument(reservation.resultType, reservation.loc);

        LLVM_DEBUG({
          llvm::dbgs() << "    + adding entry arg for reservation ";
          reservation.result.printAsOperand(llvm::dbgs(), *asmState);
          llvm::dbgs() << "{";
          reservation.resultSize.printAsOperand(llvm::dbgs(), *asmState);
          llvm::dbgs() << "} from ";
          reservation.yieldValue.printAsOperand(llvm::dbgs(), *asmState);
          llvm::dbgs() << " as ";
          arg.printAsOperand(llvm::dbgs(), *asmState);
          llvm::dbgs() << "\n";
        });

        // Map into scope, updating all aliases.
        auto resourceRange = ResourceRange(arg, reservation.resultSize);
        scope.mapResourceRange(reservation.yieldValue, resourceRange,
                               asmState.get());
      }
    }
  }

  // Multiple escaping SSA values may share a reused source. They all replace
  // with the one reservation selected above.
  for (auto [aliasResult, allocatedResult] : pendingReuseResultAliases) {
    auto it = llvm::find_if(resultReplacements, [&](auto replacement) {
      return replacement.first == allocatedResult;
    });
    assert(it != resultReplacements.end() && it->second &&
           "reused source reservation must have a replacement");
    resultReplacements.emplace_back(aliasResult, it->second);
  }

  // Allocate local transients that are scoped entirely within the region.
  // All locals are packed into slabs (usually a single one, more only if the
  // max allocation size requires it) and each slab is reserved as one.
  // Note that not all regions need transients.
  auto transientAllocations =
      allocateLocalTransients(executeOp, scope, externalBuilder);
  for (auto &transientAllocation : transientAllocations) {
    auto awaitTimepoint = transientAllocation.awaitTimepoint;
    auto reservation = transientAllocation.reservation;
    auto reservationSize = transientAllocation.reservationSize;
    newAwaitTimepoints.push_back(awaitTimepoint);
    newOperands.push_back(reservation);
    newOperandSizes.push_back(reservationSize);
    pendingReleases.push_back(std::make_pair(reservation, reservationSize));
    LLVM_DEBUG({
      AsmState asmState(executeOp->getParentOp());
      llvm::dbgs() << "  + adding await on transient alloca ";
      awaitTimepoint.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << " -> ";
      reservation.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << "{";
      reservationSize.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << "} captured as ";
      transientAllocation.capturedArg.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << "\n";
    });
  }
  if (transientAllocations.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "  - no local transients found\n");
  }

  // If we have any waits then we attach them to the execution region.
  OpBuilder executeBuilder(executeOp);
  Value newAwaitTimepoint;
  if (newAwaitTimepoints.size() == 1) {
    newAwaitTimepoint = newAwaitTimepoints.front();
  } else if (newAwaitTimepoints.size() > 1) {
    newAwaitTimepoint = IREE::Stream::TimepointJoinOp::join(
        executeOp.getLoc(), newAwaitTimepoints, executeBuilder);
  }

  // Recreate the execution op with all the new arguments. Note that we drop
  // the results (besides the timepoint) as they are all aliased.
  IREE::Stream::AffinityAttr executionAffinityAttr =
      executeOp.getAffinityAttr();
  auto newExecuteOp = IREE::Stream::CmdExecuteOp::create(
      executeBuilder, executeOp.getLoc(), newAwaitTimepoint, newOperands,
      newOperandSizes);
  newExecuteOp.setOnce(isExecutedOnce(executeOp));
  newExecuteOp.setAffinityAttr(executionAffinityAttr);
  newExecuteOp.getBody().takeBody(executeOp.getBody());
  executeOp.getResultTimepoint().replaceAllUsesWith(
      newExecuteOp.getResultTimepoint());
  for (auto replacement : resultReplacements) {
    if (!replacement.second) {
      continue; // handled already
    }
    LLVM_DEBUG({
      AsmState asmState(newExecuteOp->getParentOp());
      llvm::dbgs() << "  == replacing region result ";
      replacement.first.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << " -> ";
      replacement.second.printAsOperand(llvm::dbgs(), asmState);
      llvm::dbgs() << "\n";
    });
    replacement.first.replaceAllUsesWith(replacement.second);
  }
  scope.replaceRootOp(newExecuteOp);

  // Drop the operands on the yield op now that all are aliased.
  OpBuilder yieldOpBuilder(yieldOp);
  IREE::Stream::YieldOp::create(yieldOpBuilder, yieldOp.getLoc());
  yieldOp.erase();

  // Apply mappings from the parent execute op into all waves; as we allocate
  // and convert to stream.cmd.concurrent we are removing all wave
  // operands/results and taking whatever we established above as the true
  // ranges.
  asmState = getRootAsmState(newExecuteOp->getParentOp());
  newExecuteOp.getBody().walk<WalkOrder::PreOrder>(
      [&](IREE::Stream::AsyncConcurrentOp concurrentOp) {
        for (auto [outerValue, innerValue] :
             llvm::zip_equal(concurrentOp.getResourceOperands(),
                             concurrentOp.getBody().getArguments())) {
          LLVM_DEBUG({
            llvm::dbgs() << "  = shady alias of wave operand ";
            outerValue.printAsOperand(llvm::dbgs(), *asmState);
            llvm::dbgs() << " to wave arg ";
            innerValue.printAsOperand(llvm::dbgs(), *asmState);
            llvm::dbgs() << "\n";
          });
          scope.mapResourceRange(innerValue,
                                 scope.lookupResourceRange(outerValue),
                                 asmState.get());
        }
        auto yieldOp = cast<IREE::Stream::YieldOp>(
            concurrentOp.getBody().front().getTerminator());
        for (auto [innerValue, outerValue] : llvm::zip_equal(
                 yieldOp.getResourceOperands(), concurrentOp.getResults())) {
          LLVM_DEBUG({
            llvm::dbgs() << "  = shady alias of wave result ";
            innerValue.printAsOperand(llvm::dbgs(), *asmState);
            llvm::dbgs() << " to stream value ";
            outerValue.printAsOperand(llvm::dbgs(), *asmState);
            llvm::dbgs() << "\n";
          });
          scope.mapResourceRange(innerValue,
                                 scope.lookupResourceRange(outerValue),
                                 asmState.get());
        }
      });

  // Apply the scope to the region and convert ops.
  if (failed(applyAsyncAllocations(executionAffinityAttr,
                                   newExecuteOp.getBody(), scope))) {
    return newExecuteOp.emitError()
           << "failed to apply allocations/issue commands";
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Allocation of execution region complete:\n";
    newExecuteOp.print(llvm::dbgs());
    llvm::dbgs() << "\n";
  });

  OpBuilder builder(newExecuteOp);
  builder.setInsertionPointAfter(newExecuteOp);

  // Insert transient deallocations.
  SetVector<Operation *> executeTimepointUsers;
  for (auto &release : pendingReleases) {
    auto reservation = release.first;
    auto reservationSize = release.second;
    auto deallocaOp = IREE::Stream::ResourceDeallocaOp::create(
        builder, reservation.getLoc(), reservation, reservationSize,
        /*prefer_origin=*/false, newExecuteOp.getResultTimepoint(),
        newExecuteOp.getAffinityAttr());
    joinTimepoints.push_back(deallocaOp.getResultTimepoint());
    executeTimepointUsers.insert(deallocaOp);
  }

  // If we have any timepoints that we need to join with we do that now such
  // that the original timepoint dependency chain is preserved even if we make
  // local changes here.
  if (!joinTimepoints.empty()) {
    joinTimepoints.push_back(newExecuteOp.getResultTimepoint());
    auto fusedLoc = builder.getFusedLoc(llvm::map_to_vector(
        joinTimepoints, [](auto timepoint) { return timepoint.getLoc(); }));
    Value joinedTimepoint =
        IREE::Stream::TimepointJoinOp::join(fusedLoc, joinTimepoints, builder);
    // Only replace uses if a join was actually created (size > 1).
    if (joinedTimepoint != newExecuteOp.getResultTimepoint()) {
      executeTimepointUsers.insert(joinedTimepoint.getDefiningOp());
      newExecuteOp.getResultTimepoint().replaceUsesWithIf(
          joinedTimepoint, [&](OpOperand &operand) {
            return !executeTimepointUsers.contains(operand.getOwner());
          });
    }
  }

  return success();
}

static LogicalResult convertAsyncLoadOp(IREE::Stream::AsyncLoadOp asyncOp) {
  OpBuilder builder(asyncOp);
  auto newOp = IREE::Stream::ResourceLoadOp::create(
      builder, asyncOp.getLoc(), asyncOp.getResult().getType(),
      asyncOp.getSource(), asyncOp.getSourceSize(), asyncOp.getSourceOffset());
  asyncOp.replaceAllUsesWith(newOp.getResult());
  asyncOp.erase();
  return success();
}

static LogicalResult convertAsyncStoreOp(IREE::Stream::AsyncStoreOp asyncOp) {
  OpBuilder builder(asyncOp);
  auto newOp = IREE::Stream::ResourceStoreOp::create(
      builder, asyncOp.getLoc(), asyncOp.getTarget(), asyncOp.getTargetSize(),
      asyncOp.getTargetOffset(), asyncOp.getValue());
  asyncOp.replaceAllUsesWith(newOp.getTarget());
  asyncOp.erase();
  return success();
}

static LogicalResult
convertAsyncParameterLoadOp(IREE::Stream::AsyncParameterLoadOp asyncOp) {
  OpBuilder builder(asyncOp);
  SmallVector<Type> resultTypes = {asyncOp.getResult().getType()};
  SmallVector<Value> resultSizes = {asyncOp.getResultSize()};
  SmallVector<Value> sourceKeys = {asyncOp.getSourceKey()};
  SmallVector<Value> sourceOffsets = {asyncOp.getSourceOffset()};
  auto cmdOp = IREE::Stream::CmdParameterLoadOp::create(
      builder, asyncOp.getLoc(), resultTypes,
      builder.getType<IREE::Stream::TimepointType>(), asyncOp.getSourceScope(),
      sourceKeys, sourceOffsets, resultSizes, asyncOp.getAwaitTimepoint(),
      asyncOp.getAffinityAttr());
  asyncOp.getResult().replaceAllUsesWith(cmdOp.getResults()[0]);
  asyncOp.getResultTimepoint().replaceAllUsesWith(cmdOp.getResultTimepoint());
  asyncOp.erase();
  return success();
}

static LogicalResult
convertAsyncParameterReadOp(IREE::Stream::AsyncParameterReadOp asyncOp) {
  OpBuilder builder(asyncOp);
  auto cmdOp = IREE::Stream::CmdParameterReadOp::create(
      builder, asyncOp.getLoc(), builder.getType<IREE::Stream::TimepointType>(),
      asyncOp.getSourceScope(), asyncOp.getSourceKey(),
      asyncOp.getSourceOffset(), asyncOp.getTarget(), asyncOp.getTargetSize(),
      asyncOp.getTargetOffset(), asyncOp.getTargetLength(),
      asyncOp.getAwaitTimepoint(), asyncOp.getAffinityAttr());
  asyncOp.getResult().replaceAllUsesWith(asyncOp.getTarget());
  asyncOp.getResultTimepoint().replaceAllUsesWith(cmdOp.getResultTimepoint());
  asyncOp.erase();
  return success();
}

static LogicalResult
convertAsyncParameterWriteOp(IREE::Stream::AsyncParameterWriteOp asyncOp) {
  OpBuilder builder(asyncOp);
  auto cmdOp = IREE::Stream::CmdParameterWriteOp::create(
      builder, asyncOp.getLoc(), builder.getType<IREE::Stream::TimepointType>(),
      asyncOp.getSource(), asyncOp.getSourceSize(), asyncOp.getSourceOffset(),
      asyncOp.getSourceLength(), asyncOp.getTargetScope(),
      asyncOp.getTargetKey(), asyncOp.getTargetOffset(),
      asyncOp.getAwaitTimepoint(), asyncOp.getAffinityAttr());
  asyncOp.getResult().replaceAllUsesWith(asyncOp.getSource());
  asyncOp.getResultTimepoint().replaceAllUsesWith(cmdOp.getResultTimepoint());
  asyncOp.erase();
  return success();
}

static LogicalResult
convertAsyncParameterGatherOp(IREE::Stream::AsyncParameterGatherOp asyncOp) {
  OpBuilder builder(asyncOp);
  auto cmdOp = IREE::Stream::CmdParameterGatherOp::create(
      builder, asyncOp.getLoc(), builder.getType<IREE::Stream::TimepointType>(),
      asyncOp.getSourceScope(), asyncOp.getSourceKeys(),
      asyncOp.getSourceOffsets(), asyncOp.getTarget(), asyncOp.getTargetSize(),
      asyncOp.getTargetOffsets(), asyncOp.getTargetLengths(),
      asyncOp.getAwaitTimepoint(), asyncOp.getAffinityAttr());
  asyncOp.getResult().replaceAllUsesWith(asyncOp.getTarget());
  asyncOp.getResultTimepoint().replaceAllUsesWith(cmdOp.getResultTimepoint());
  asyncOp.erase();
  return success();
}

static LogicalResult
convertAsyncParameterScatterOp(IREE::Stream::AsyncParameterScatterOp asyncOp) {
  OpBuilder builder(asyncOp);
  auto cmdOp = IREE::Stream::CmdParameterScatterOp::create(
      builder, asyncOp.getLoc(), builder.getType<IREE::Stream::TimepointType>(),
      asyncOp.getSource(), asyncOp.getSourceSize(), asyncOp.getSourceOffsets(),
      asyncOp.getSourceLengths(), asyncOp.getTargetScope(),
      asyncOp.getTargetKeys(), asyncOp.getTargetOffsets(),
      asyncOp.getAwaitTimepoint(), asyncOp.getAffinityAttr());
  asyncOp.getResult().replaceAllUsesWith(asyncOp.getSource());
  asyncOp.getResultTimepoint().replaceAllUsesWith(cmdOp.getResultTimepoint());
  asyncOp.erase();
  return success();
}

//===----------------------------------------------------------------------===//
// --iree-stream-schedule-allocation
//===----------------------------------------------------------------------===//

struct ScheduleAllocationPass
    : IREE::Stream::impl::ScheduleAllocationPassBase<ScheduleAllocationPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();

    AffinityAnalysis affinityAnalysis(moduleOp);
    if (failed(affinityAnalysis.run())) {
      llvm::errs() << "affinity analysis failed to converge; the input IR may "
                      "not be correct\n";
      return signalPassFailure();
    }

    for (auto &parentOp : llvm::make_early_inc_range(moduleOp.getOps())) {
      if (auto asyncFuncOp = dyn_cast<IREE::Stream::AsyncFuncOp>(parentOp)) {
        convertAsyncFuncOp(asyncFuncOp);
        continue;
      }
      auto callableOp = dyn_cast<CallableOpInterface>(parentOp);
      if (!callableOp || !callableOp.getCallableRegion() ||
          callableOp.getCallableRegion()->empty()) {
        continue;
      }

      llvm::SmallVector<Operation *> operations;
      callableOp.walk([&](Operation *op) { operations.push_back(op); });

      for (auto op : operations) {
        if (failed(TypeSwitch<Operation *, LogicalResult>(op)
                       .Case([&](IREE::Stream::AsyncExecuteOp op) {
                         return allocateExecutionRegion(op, affinityAnalysis);
                       })
                       .Case([&](IREE::Stream::AsyncLoadOp op) {
                         return convertAsyncLoadOp(op);
                       })
                       .Case([&](IREE::Stream::AsyncStoreOp op) {
                         return convertAsyncStoreOp(op);
                       })
                       .Case([&](IREE::Stream::AsyncParameterLoadOp op) {
                         return convertAsyncParameterLoadOp(op);
                       })
                       .Case([&](IREE::Stream::AsyncParameterReadOp op) {
                         return convertAsyncParameterReadOp(op);
                       })
                       .Case([&](IREE::Stream::AsyncParameterWriteOp op) {
                         return convertAsyncParameterWriteOp(op);
                       })
                       .Case([&](IREE::Stream::AsyncParameterGatherOp op) {
                         return convertAsyncParameterGatherOp(op);
                       })
                       .Case([&](IREE::Stream::AsyncParameterScatterOp op) {
                         return convertAsyncParameterScatterOp(op);
                       })
                       .Default(success()))) {
          return signalPassFailure();
        }
      }
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::Stream
