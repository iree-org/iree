// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "iree/compiler/GlobalOptimization/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/TilingInterface.h"

#define DEBUG_TYPE "iree-global-opt-split-large-computed-tensors"

namespace mlir::iree_compiler::GlobalOptimization {

#define GEN_PASS_DEF_SPLITLARGECOMPUTEDTENSORSPASS
#include "iree/compiler/GlobalOptimization/Passes.h.inc"

namespace {

/// Ops connected through oversized computed values, in program order. `values`
/// are all values that exist only one shard at a time: the oversized ones and
/// smaller ones used only inside the group. `sinks` are the ops whose results
/// are used outside and are materialized as a whole.
struct Group {
  SmallVector<Operation *> ops;
  llvm::SetVector<Value> values;
  llvm::SetVector<Operation *> sinks;
};

struct SplitPlan {
  /// The loop of each op that indexes the split dimension.
  llvm::SmallDenseMap<Operation *, unsigned> loops;
  int64_t extent = 0;
  int64_t shardExtent = 0;
  int64_t getNumShards() const { return extent / shardExtent; }
};

static bool isSupportedOp(Operation *op) {
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    return linalgOp.hasPureTensorSemantics() && isa<TilingInterface>(op);
  }
  if (auto softmaxOp = dyn_cast<linalg::SoftmaxOp>(op)) {
    return softmaxOp.hasPureTensorSemantics();
  }
  return false;
}

/// Returns whether `op`, which is not a supported op, stores its result in a
/// new tensor. Reshapes and the like only alias their operand. A decomposed
/// concatenation counts once, at the first slice inserted into the new tensor.
static bool isUnsupportedProducer(Operation *op) {
  if (auto insertOp = dyn_cast<tensor::InsertSliceOp>(op)) {
    return isa_and_present<tensor::EmptyOp, linalg::FillOp>(
        insertOp.getDest().getDefiningOp());
  }
  return isa<TilingInterface, tensor::ConcatOp, tensor::GenerateOp>(op);
}

/// The map from the loops of `op` to the dimensions of an operand or result.
static AffineMap getOperandMap(Operation *op, OpOperand &operand) {
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    return linalgOp.getMatchingIndexingMap(&operand);
  }
  auto type = cast<RankedTensorType>(operand.get().getType());
  return AffineMap::getMultiDimIdentityMap(type.getRank(), op->getContext());
}

static AffineMap getResultMap(Operation *op, OpResult result) {
  return getOperandMap(
      op, *cast<DestinationStyleOpInterface>(op).getTiedOpOperand(result));
}

static bool isParallelLoop(Operation *op, unsigned loop) {
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    return linalgOp.getIteratorTypesArray()[loop] ==
           utils::IteratorType::parallel;
  }
  return cast<linalg::SoftmaxOp>(op).getDimension() != loop;
}

/// Returns the one dimension that `loop` indexes on its own, if there is one.
static std::optional<unsigned> getIndexedDim(AffineMap map, unsigned loop) {
  std::optional<unsigned> dim;
  for (auto [index, expr] : llvm::enumerate(map.getResults())) {
    if (!expr.isFunctionOfDim(loop)) {
      continue;
    }
    if (dim || !isa<AffineDimExpr>(expr)) {
      return std::nullopt;
    }
    dim = index;
  }
  return dim;
}

/// Returns whether an indexing map of `op` divides the index of `loop`, e.g.
/// `d0 floordiv 4`. Such a loop can only be tiled by some sizes.
static bool isDividedLoop(Operation *op, unsigned loop) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  if (!linalgOp) {
    return false;
  }
  bool isDivided = false;
  for (AffineMap map : linalgOp.getIndexingMapsArray()) {
    map.walkExprs([&](AffineExpr expr) {
      isDivided |=
          llvm::is_contained({AffineExprKind::Mod, AffineExprKind::FloorDiv,
                              AffineExprKind::CeilDiv},
                             expr.getKind()) &&
          expr.isFunctionOfDim(loop);
    });
  }
  return isDivided;
}

/// Returns the bytes needed to store `value`, or 0 if they are not known: for
/// dynamic shapes and for element types without a fixed storage size.
static int64_t getStorageSize(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape()) {
    return 0;
  }
  Type elementType = type.getElementType();
  if (auto complexType = dyn_cast<ComplexType>(elementType)) {
    elementType = complexType.getElementType();
  }
  if (!elementType.isIntOrFloat() ||
      IREE::Util::getTypeBitWidth(type.getElementType()) > 64) {
    return 0;
  }
  return IREE::Util::getRoundedPhysicalStorageSize(type);
}

/// Follows `loop` of `start` through the values of the group to all its ops.
/// Returns the loop of each op and the extent they share, or std::nullopt if
/// the loop is not parallel everywhere or does not index exactly one dimension
/// of every value. Sets `reason` if only an indexing map prevents the split.
static std::optional<SplitPlan> propagateSplit(const Group &group,
                                               Operation *start, unsigned loop,
                                               std::string &reason) {
  SplitPlan plan;
  llvm::SmallDenseMap<Value, unsigned> dims;
  SmallVector<Operation *> worklist = {start};
  plan.loops[start] = loop;

  auto assignLoop = [&](Operation *op, AffineMap map, unsigned dim) {
    auto expr = dyn_cast<AffineDimExpr>(map.getResult(dim));
    if (!expr) {
      return false;
    }
    auto [it, inserted] = plan.loops.try_emplace(op, expr.getPosition());
    if (inserted) {
      worklist.push_back(op);
    }
    return it->second == expr.getPosition();
  };
  auto assignDim = [&](Value value, AffineMap map, unsigned opLoop) {
    std::optional<unsigned> dim = getIndexedDim(map, opLoop);
    if (!dim) {
      return false;
    }
    auto [it, inserted] = dims.try_emplace(value, *dim);
    if (!inserted) {
      return it->second == *dim;
    }
    plan.extent = cast<RankedTensorType>(value.getType()).getDimSize(*dim);
    auto result = cast<OpResult>(value);
    if (!assignLoop(result.getOwner(), getResultMap(result.getOwner(), result),
                    *dim)) {
      return false;
    }
    return llvm::all_of(value.getUses(), [&](OpOperand &use) {
      return assignLoop(use.getOwner(), getOperandMap(use.getOwner(), use),
                        *dim);
    });
  };

  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    unsigned opLoop = plan.loops[op];
    if (!isParallelLoop(op, opLoop)) {
      return std::nullopt;
    }
    if (isDividedLoop(op, opLoop)) {
      reason = "an indexing map divides the index of its parallel dimension";
      return std::nullopt;
    }
    for (OpResult result : op->getResults()) {
      AffineMap map = getResultMap(op, result);
      if (group.values.contains(result) ? !assignDim(result, map, opLoop)
                                        : !getIndexedDim(map, opLoop)) {
        return std::nullopt;
      }
    }
    for (OpOperand &operand : op->getOpOperands()) {
      if (group.values.contains(operand.get()) &&
          !assignDim(operand.get(), getOperandMap(op, operand), opLoop)) {
        return std::nullopt;
      }
    }
  }
  if (plan.loops.size() != group.ops.size()) {
    return std::nullopt;
  }
  return plan;
}

/// Picks the outermost loop of a sink that splits the whole group: the further
/// out the split dimension, the more likely a shard is a contiguous byte range.
/// Sets `reason` if there is none.
static std::optional<SplitPlan> planSplit(const Group &group, int64_t maxSize,
                                          std::string &reason) {
  reason = "no parallel dimension reaches all ops that use it";
  int64_t largest = 0;
  for (Value value : group.values) {
    largest = std::max(largest, getStorageSize(value));
  }
  Operation *sink = group.sinks.front();
  unsigned numLoops = cast<TilingInterface>(sink).getLoopIteratorTypes().size();
  for (unsigned loop = 0; loop < numLoops; ++loop) {
    std::optional<SplitPlan> plan = propagateSplit(group, sink, loop, reason);
    if (!plan || plan->extent <= 1) {
      continue;
    }
    // Equal shards keep all shapes static and let the shards share code.
    plan->shardExtent = std::min<int64_t>(
        maxSize / llvm::divideCeil(largest, plan->extent), plan->extent);
    while (plan->shardExtent > 0 && plan->extent % plan->shardExtent != 0) {
      --plan->shardExtent;
    }
    if (plan->shardExtent != 0) {
      return plan;
    }
    reason = "a single index of its parallel dimension is still too large";
  }
  return std::nullopt;
}

/// Computes the shard at `offset` of the whole group. Returns `dests`, one per
/// result of the sinks, with the results of the shard inserted.
static FailureOr<SmallVector<Value>>
emitShard(RewriterBase &rewriter, const Group &group, const SplitPlan &plan,
          OpFoldResult offset, ValueRange dests) {
  llvm::SmallDenseMap<Value, Value> shards;
  SmallVector<Value> results(dests);
  unsigned nextResult = 0;
  for (Operation *op : group.ops) {
    auto tilingOp = cast<TilingInterface>(op);
    SmallVector<OpFoldResult> offsets, sizes;
    for (const Range &range : tilingOp.getIterationDomain(rewriter)) {
      offsets.push_back(range.offset);
      sizes.push_back(range.size);
    }
    unsigned loop = plan.loops.lookup(op);
    offsets[loop] = offset;
    sizes[loop] = rewriter.getIndexAttr(plan.shardExtent);
    FailureOr<TilingResult> tiled =
        tilingOp.getTiledImplementation(rewriter, offsets, sizes);
    if (failed(tiled) || tiled->tiledOps.size() != 1) {
      return op->emitError("failed to split along loop ") << loop;
    }
    Operation *tiledOp = tiled->tiledOps.front();
    for (OpOperand &operand : tiledOp->getOpOperands()) {
      auto sliceOp = operand.get().getDefiningOp<tensor::ExtractSliceOp>();
      if (!sliceOp) {
        continue;
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(tiledOp);
      Value source = sliceOp.getSource();
      RankedTensorType type = sliceOp.getType();
      Value replacement = shards.lookup(source);
      if (!replacement) {
        // Undefined and filled tensors are created per shard, not sliced.
        auto fillOp = source.getDefiningOp<linalg::FillOp>();
        if (!type.hasStaticShape() ||
            (!fillOp && !source.getDefiningOp<tensor::EmptyOp>())) {
          continue;
        }
        replacement = tensor::EmptyOp::create(
            rewriter, op->getLoc(), type.getShape(), type.getElementType());
        if (fillOp) {
          replacement = linalg::FillOp::create(rewriter, fillOp.getLoc(),
                                               fillOp.getInputs(), replacement)
                            .getResult(0);
        }
      }
      if (replacement.getType() != type) {
        // The op reads only a part of the other dimensions, such as a strided
        // convolution that does not reach the last row. Along the split
        // dimension it reads the whole shard.
        unsigned dim = *getIndexedDim(
            getOperandMap(op, op->getOpOperand(operand.getOperandNumber())),
            loop);
        SmallVector<OpFoldResult> sliceOffsets = sliceOp.getMixedOffsets();
        sliceOffsets[dim] = rewriter.getIndexAttr(0);
        replacement = tensor::ExtractSliceOp::create(
            rewriter, op->getLoc(), type, replacement, sliceOffsets,
            sliceOp.getMixedSizes(), sliceOp.getMixedStrides());
      }
      rewriter.modifyOpInPlace(tiledOp, [&] { operand.set(replacement); });
      if (sliceOp.use_empty()) {
        rewriter.eraseOp(sliceOp);
      }
    }
    rewriter.setInsertionPointAfter(tiledOp);
    for (auto [index, value] : llvm::enumerate(tiled->tiledValues)) {
      if (!group.sinks.contains(op)) {
        shards[op->getResult(index)] = value;
        continue;
      }
      SmallVector<OpFoldResult> resultOffsets, resultSizes;
      if (failed(tilingOp.getResultTilePosition(rewriter, index, offsets, sizes,
                                                resultOffsets, resultSizes))) {
        return op->emitError("failed to compute the position of result ")
               << index;
      }
      SmallVector<OpFoldResult> strides(resultOffsets.size(),
                                        rewriter.getIndexAttr(1));
      Value &dest = results[nextResult++];
      dest = tensor::InsertSliceOp::create(rewriter, op->getLoc(), value, dest,
                                           resultOffsets, resultSizes, strides);
    }
  }
  return results;
}

struct SplitLargeComputedTensorsPass
    : impl::SplitLargeComputedTensorsPassBase<SplitLargeComputedTensorsPass> {
  using Base::Base;

  void runOnOperation() override {
    FunctionOpInterface funcOp = getOperation();
    int64_t limit =
        IREE::Stream::ResourceConfigAttr::lookup(funcOp).getMaxAllocationSize();
    // Find the oversized values first: splitting changes the function.
    SmallVector<Operation *> roots, unsupportedProducers;
    funcOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
      // Fills are recomputed per shard, they do not need a split on their own.
      if (!isa<linalg::FillOp>(op) &&
          llvm::any_of(op->getResults(), [&](Value result) {
            return getStorageSize(result) > limit;
          })) {
        if (isSupportedOp(op)) {
          roots.push_back(op);
        } else if (isUnsupportedProducer(op)) {
          unsupportedProducers.push_back(op);
        }
      }
      // Skip the bodies of ops that become dispatches: tensors in there are
      // local to the dispatch and never allocated on their own.
      return isa<TilingInterface, tensor::GenerateOp>(op)
                 ? WalkResult::skip()
                 : WalkResult::advance();
    });
    llvm::SmallDenseSet<Operation *> warnedOps;
    auto warn = [&](Operation *op, const Twine &reason) {
      if (warnedOps.insert(op).second) {
        op->emitWarning("cannot split a computed tensor that exceeds the max "
                        "allocation size of ")
            << limit << " bytes: " << reason;
      }
    };

    IRRewriter rewriter(&getContext());
    llvm::SmallDenseSet<Operation *> visited;
    for (Operation *root : roots) {
      if (visited.contains(root)) {
        continue;
      }
      // Next to an oversized value, values just below the limit are split as
      // well. Otherwise an f32 tensor would be split but stored whole in f16
      // between two ops. Fall back to the oversized values alone if one of the
      // other ops cannot be split.
      Group group;
      std::optional<SplitPlan> plan;
      for (int64_t threshold : {limit / 4, limit}) {
        group = Group();
        std::string reason;
        Operation *culprit = root;
        if (collectGroup(root, threshold, group, culprit, reason)) {
          plan = planSplit(group, limit, reason);
          culprit = group.sinks.front();
        }
        if (plan) {
          break;
        }
        if (threshold == limit) {
          warn(culprit, reason);
        }
      }
      visited.insert_range(group.ops);
      if (plan && failed(splitGroup(rewriter, group, *plan))) {
        return signalPassFailure();
      }
    }
    // These ops are neither part of a group nor in the body of one, so they
    // still exist.
    for (Operation *op : unsupportedProducers) {
      warn(op, "unsupported producer");
    }
  }

  /// Collects the ops connected to `root` through values larger than
  /// `threshold` bytes. On failure returns the op that prevents the split.
  /// An op with larger results and smaller results used outside the group is
  /// not supported yet.
  bool collectGroup(Operation *root, int64_t threshold, Group &group,
                    Operation *&culprit, std::string &reason) {
    auto isLarge = [&](Value value) {
      return getStorageSize(value) > threshold;
    };
    auto fail = [&](Operation *op, StringRef message) {
      culprit = op;
      reason = message.str();
      return false;
    };
    llvm::SetVector<Operation *> ops;
    ops.insert(root);
    auto release = llvm::scope_exit([&] { group.ops = ops.takeVector(); });
    for (unsigned i = 0; i < ops.size(); ++i) {
      Operation *op = ops[i];
      for (Value operand : op->getOperands()) {
        // Values not computed here (arguments, globals) are read in slices,
        // and fills are recomputed per shard.
        Operation *producer = operand.getDefiningOp();
        if (isLarge(operand) && producer && isSupportedOp(producer) &&
            producer->getBlock() == root->getBlock() &&
            !isa<linalg::FillOp>(producer)) {
          ops.insert(producer);
        }
      }
      for (Value result : op->getResults()) {
        if (!isLarge(result)) {
          // Narrow the result per shard, not after it was stored whole.
          if (Operation *cast = getNarrowingUser(result)) {
            ops.insert(cast);
          }
          continue;
        }
        group.values.insert(result);
        for (Operation *user : result.getUsers()) {
          if (!isSupportedOp(user) || user->getBlock() != root->getBlock()) {
            return fail(user, "unsupported user");
          }
          ops.insert(user);
        }
      }
    }
    // A smaller value used only inside the group, such as the sum of a
    // decomposed softmax, also needs to exist only one shard at a time.
    auto isInterior = [&](Value value) {
      return llvm::all_of(value.getUsers(),
                          [&](Operation *user) { return ops.contains(user); });
    };
    for (Operation *op : ops) {
      if (llvm::all_of(op->getResults(), [&](Value result) {
            return isLarge(result) || isInterior(result);
          })) {
        group.values.insert_range(op->getResults());
      } else if (llvm::any_of(op->getResults(), isLarge)) {
        // TODO: Sinks are tracked per op, so one op cannot keep one result
        // per shard and assemble another whole. Tracking sink results
        // instead of sink ops would lift this.
        return fail(op, "its op also has smaller results used outside the "
                        "group");
      } else {
        group.sinks.insert(op);
      }
    }
    if (group.sinks.empty()) {
      return fail(root, "no op reduces it to a smaller tensor");
    }
    // Shards have static shapes, and so have the tensors they are inserted in.
    for (Operation *op : ops) {
      auto isStatic = [](Type type) {
        auto tensorType = dyn_cast<RankedTensorType>(type);
        return !tensorType || tensorType.hasStaticShape();
      };
      if (!llvm::all_of(op->getOperandTypes(), isStatic) ||
          !llvm::all_of(op->getResultTypes(), isStatic)) {
        return fail(op, "dynamic shapes are not supported");
      }
    }
    // The results of the sinks are complete only after the last shard, which
    // is computed in place of the last op. Users may be nested in an op.
    Operation *last =
        *llvm::max_element(ops, [](Operation *lhs, Operation *rhs) {
          return lhs->isBeforeInBlock(rhs);
        });
    for (Operation *sink : group.sinks) {
      for (Operation *user : sink->getUsers()) {
        Operation *ancestor = last->getBlock()->findAncestorOpInBlock(*user);
        if (ancestor &&
            (ops.contains(ancestor) || ancestor->isBeforeInBlock(last))) {
          return fail(ancestor, "uses a result before all shards are computed");
        }
      }
    }
    return true;
  }

  /// Returns the only user of `value` if it is an elementwise op that stores
  /// it in fewer bytes.
  static Operation *getNarrowingUser(Value value) {
    if (!value.hasOneUse()) {
      return nullptr;
    }
    auto user = dyn_cast<linalg::GenericOp>(*value.getUsers().begin());
    if (!user || user.getNumDpsInputs() != 1 || user->getNumResults() != 1 ||
        user->getBlock() != value.getDefiningOp()->getBlock() ||
        !isSupportedOp(user) || !linalg::isElementwise(user) ||
        getStorageSize(user->getResult(0)) >= getStorageSize(value)) {
      return nullptr;
    }
    return user;
  }

  LogicalResult splitGroup(IRRewriter &rewriter, Group &group,
                           const SplitPlan &plan) {
    llvm::sort(group.ops, [](Operation *lhs, Operation *rhs) {
      return lhs->isBeforeInBlock(rhs);
    });
    LLVM_DEBUG(llvm::dbgs() << "splitting " << group.ops.size() << " ops into "
                            << plan.getNumShards() << " shards\n");
    // All inputs are defined before the last op of the group.
    Operation *last = group.ops.back();
    Location loc = last->getLoc();
    SmallVector<Value> sinkResults, dests;
    for (Operation *op : group.ops) {
      if (group.sinks.contains(op)) {
        llvm::append_range(sinkResults, op->getResults());
      }
    }
    rewriter.setInsertionPoint(last);
    for (Value result : sinkResults) {
      auto type = cast<RankedTensorType>(result.getType());
      dests.push_back(tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                              type.getElementType()));
    }

    if (plan.getNumShards() <= maxUnrolledShards) {
      for (int64_t offset = 0; offset < plan.extent;
           offset += plan.shardExtent) {
        FailureOr<SmallVector<Value>> results = emitShard(
            rewriter, group, plan, rewriter.getIndexAttr(offset), dests);
        if (failed(results)) {
          return failure();
        }
        dests = std::move(*results);
      }
    } else {
      Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
      Value extent = arith::ConstantIndexOp::create(rewriter, loc, plan.extent);
      Value step =
          arith::ConstantIndexOp::create(rewriter, loc, plan.shardExtent);
      auto forOp = scf::ForOp::create(rewriter, loc, zero, extent, step, dests);
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(forOp.getBody());
      FailureOr<SmallVector<Value>> results =
          emitShard(rewriter, group, plan, forOp.getInductionVar(),
                    forOp.getRegionIterArgs());
      if (failed(results)) {
        return failure();
      }
      scf::YieldOp::create(rewriter, loc, *results);
      dests = llvm::to_vector_of<Value>(forOp.getResults());
    }

    for (auto [result, dest] : llvm::zip_equal(sinkResults, dests)) {
      rewriter.replaceAllUsesWith(result, dest);
    }
    for (Operation *op : llvm::reverse(group.ops)) {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

} // namespace
} // namespace mlir::iree_compiler::GlobalOptimization
