// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Util/Analysis/IntegerDivisibilityAnalysis.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/Transforms/Passes.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-util-optimize-int-arithmetic"
using llvm::dbgs;

using namespace mlir::dataflow;

namespace mlir::iree_compiler::IREE::Util {

#define GEN_PASS_DEF_OPTIMIZEINTARITHMETICPASS
#include "iree/compiler/Dialect/Util/Transforms/Passes.h.inc"

namespace {

// An index_cast from i64 to index is a no-op on targets where index is
// 64 bits. But on targets where index is 32bits, it is a truncate. On these
// platforms, demoting to an index is only conservatively correct if all
// operands and all results are within the unsigned 32bit bounds.
// While there is a good chance that such arithmetic that exceeds these
// bounds is simply wrong/overflow-ridden, we opt to do no harm and preserve
// the exact results. This optimization is targeted at "small" sequences
// anyway and this catches everything known to exist. If needed, this rule
// could be dropped if it is ever appropriate to unconditionally assume
// 64bit semantics.
static constexpr uint64_t SAFE_INDEX_UNSIGNED_MAX_VALUE =
    std::numeric_limits<uint32_t>::max();

/// Copies inferred integer range and divisibility lattice states from `oldVal`
/// to `newVal` when both values represent the same numerical value.
static void copyDataFlowStates(DataFlowSolver &solver, Value oldVal,
                               Value newVal) {
  if (ConstantIntRanges::getStorageBitwidth(oldVal.getType()) ==
      ConstantIntRanges::getStorageBitwidth(newVal.getType())) {
    if (auto *oldRange = solver.lookupState<IntegerValueRangeLattice>(oldVal);
        oldRange && !oldRange->getValue().isUninitialized()) {
      (void)solver.getOrCreateState<IntegerValueRangeLattice>(newVal)->join(
          *oldRange);
    }
  }
  if (auto *oldDiv = solver.lookupState<IntegerDivisibilityLattice>(oldVal);
      oldDiv && !oldDiv->getValue().isUninitialized()) {
    (void)solver.getOrCreateState<IntegerDivisibilityLattice>(newVal)->join(
        *oldDiv);
  }
}

//===----------------------------------------------------------------------===//
// Signed -> Unsigned patterns
// Note that there is an upstream UnsignedWhenEquivalent pass but it uses
// DialectConversion and legality vs simple patterns, so we cannot use it.
// Some support code has been adapted from that pass, though.
//===----------------------------------------------------------------------===//

/// Succeeds when a value is statically non-negative in that it has a lower
/// bound on its value (if it is treated as signed) and that bound is
/// non-negative.
static bool staticallyLegalToConvertToUnsigned(DataFlowSolver &solver, Value v,
                                               bool indexIsI64) {
  auto *result = solver.lookupState<IntegerValueRangeLattice>(v);
  if (!result || result->getValue().isUninitialized()) {
    return false;
  }
  const ConstantIntRanges &range = result->getValue().getValue();
  bool isNonNegative = range.smin().isNonNegative();
  Type type = v.getType();
  if (isa<IndexType>(type) && !indexIsI64) {
    bool canSafelyTruncate =
        range.umin().getZExtValue() <= SAFE_INDEX_UNSIGNED_MAX_VALUE &&
        range.umax().getZExtValue() <= SAFE_INDEX_UNSIGNED_MAX_VALUE;
    return isNonNegative && canSafelyTruncate;
  }
  return isNonNegative;
}

/// Succeeds if an op can be converted to its unsigned equivalent without
/// changing its semantics. This is the case when none of its operands or
/// results can be below 0 when analyzed from a signed perspective.
static LogicalResult
staticallyLegalToConvertToUnsignedOp(DataFlowSolver &solver, Operation *op,
                                     bool indexIsI64) {
  auto nonNegativePred = [&](Value v) -> bool {
    return staticallyLegalToConvertToUnsigned(solver, v, indexIsI64);
  };
  return success(llvm::all_of(op->getOperands(), nonNegativePred) &&
                 llvm::all_of(op->getResults(), nonNegativePred));
}

template <typename Signed, typename Unsigned>
struct ConvertOpToUnsigned : OpRewritePattern<Signed> {
  ConvertOpToUnsigned(MLIRContext *context, DataFlowSolver &solver,
                      bool indexIsI64)
      : OpRewritePattern<Signed>(context, /*benefit=*/2), solver(solver),
        indexIsI64(indexIsI64) {}

  LogicalResult matchAndRewrite(Signed op,
                                PatternRewriter &rewriter) const override {
    if (failed(staticallyLegalToConvertToUnsignedOp(solver, op, indexIsI64))) {
      return failure();
    }
    OperationState state(op.getLoc(), Unsigned::getOperationName(),
                         op->getOperands(), op->getResultTypes(),
                         op->getDiscardableAttrDictionary().getValue());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    Operation *newOp = rewriter.create(state);
    for (auto [oldRes, newRes] :
         llvm::zip_equal(op->getResults(), newOp->getResults())) {
      copyDataFlowStates(solver, oldRes, newRes);
    }
    rewriter.replaceOp(op, newOp);
    return success();
  }

  DataFlowSolver &solver;
  bool indexIsI64;
};

//===----------------------------------------------------------------------===//
// Int64 -> unsigned index demotion
// Torch does a lot of indexy manipulation using scalar i64 ops. We undo these
// here and treat them as index when safe to do so. Since the casts can block
// optimizations, it can be useful to eliminate them when possible.
//===----------------------------------------------------------------------===//

// Matches IR like:
//   %5 = arith.addi %0, %1 : int64
//   %6 = arith.index_castui %5 : int64 to index
//
// And moves the index_castui to the producer's operands:
//   %3 = arith.index_castui %0 : int64 to index
//   %4 = arith.index_castui %1 : int64 to index
//   %5 = arith.addi %3, %4 : index
//
struct ConvertUnsignedI64IndexCastProducerToIndex
    : OpRewritePattern<arith::IndexCastUIOp> {
  ConvertUnsignedI64IndexCastProducerToIndex(MLIRContext *context,
                                             DataFlowSolver &solver,
                                             bool indexIsI64)
      : OpRewritePattern(context), solver(solver), indexIsI64(indexIsI64) {}

  LogicalResult matchAndRewrite(arith::IndexCastUIOp origIndexOp,
                                PatternRewriter &rewriter) const override {
    Type inType = origIndexOp.getIn().getType();
    Type outType = origIndexOp.getOut().getType();
    if (!inType.isSignlessInteger(64) || !isa<IndexType>(outType)) {
      return failure();
    }

    Operation *producer = origIndexOp.getIn().getDefiningOp();
    if (!producer) {
      return failure();
    }
    auto producerResult = producer->getResult(0);
    if (!producerResult.hasOneUse()) {
      return failure();
    }

    auto pred = [&](Value v) -> bool {
      if (indexIsI64) {
        return true;
      }
      auto *result = solver.lookupState<IntegerValueRangeLattice>(v);
      if (!result || result->getValue().isUninitialized()) {
        return false;
      }
      const ConstantIntRanges &range = result->getValue().getValue();
      bool isInBounds =
          range.umin().getZExtValue() <= SAFE_INDEX_UNSIGNED_MAX_VALUE &&
          range.umax().getZExtValue() <= SAFE_INDEX_UNSIGNED_MAX_VALUE;
      return isInBounds;
    };
    auto isOpStaticallyLegal = [&](Operation *op) -> bool {
      return llvm::all_of(op->getOperands(), pred) &&
             llvm::all_of(op->getResults(), pred);
    };

    if (!isa_and_present<arith::AddIOp, arith::CeilDivUIOp, arith::DivUIOp,
                         arith::MaxUIOp, arith::MinUIOp, arith::MulIOp,
                         arith::RemUIOp, arith::SubIOp>(producer)) {
      return failure();
    }
    if (!isOpStaticallyLegal(producer)) {
      return failure();
    }

    // Save lattice states from origIndexOp's result before modifying producer
    // in place (which erases producer's states via the listener).
    std::optional<IntegerValueRange> savedRange;
    if (auto *oldRange =
            solver.lookupState<IntegerValueRangeLattice>(origIndexOp.getOut());
        oldRange && !oldRange->getValue().isUninitialized()) {
      savedRange = oldRange->getValue();
    }
    std::optional<IntegerDivisibility> savedDiv;
    if (auto *oldDiv = solver.lookupState<IntegerDivisibilityLattice>(
            origIndexOp.getOut());
        oldDiv && !oldDiv->getValue().isUninitialized()) {
      savedDiv = oldDiv->getValue();
    }

    // Erase producer's old i64 lattice states before changing its type in
    // place.
    solver.eraseState(producerResult);

    // Make modifications.
    rewriter.modifyOpInPlace(producer, [&]() {
      rewriter.setInsertionPoint(producer);
      for (auto &operand : producer->getOpOperands()) {
        if (operand.get().getType() != inType) {
          continue;
        }
        Value oldOperand = operand.get();
        Value newOperand = arith::IndexCastUIOp::create(
            rewriter, producer->getLoc(), outType, oldOperand);
        copyDataFlowStates(solver, oldOperand, newOperand);
        operand.set(newOperand);
      }
      producer->getResult(0).setType(outType);
    });
    Value newProducerResult = producer->getResult(0);
    if (savedRange) {
      (void)solver
          .getOrCreateState<IntegerValueRangeLattice>(newProducerResult)
          ->join(*savedRange);
    }
    if (savedDiv) {
      (void)solver
          .getOrCreateState<IntegerDivisibilityLattice>(newProducerResult)
          ->join(*savedDiv);
    }
    rewriter.replaceOp(origIndexOp, newProducerResult);

    return success();
  }

  DataFlowSolver &solver;
  bool indexIsI64;
};

//===----------------------------------------------------------------------===//
// Index -> int32 assumption narrowing
// If we're narrowing `index` values to `i32`, a `util.assume.int` on `index`
// introduces unnecessary zero-extensions and truncations to/from `index`
// when introducing assumptions.
//===----------------------------------------------------------------------===//
struct RemoveIndexCastForAssumeOfI32 : OpRewritePattern<Util::AssumeIntOp> {
  RemoveIndexCastForAssumeOfI32(MLIRContext *context, DataFlowSolver &solver)
      : OpRewritePattern(context), solver(solver) {}

  LogicalResult matchAndRewrite(Util::AssumeIntOp op,
                                PatternRewriter &rewriter) const override {
    llvm::SmallBitVector needNarrowing(op.getNumOperands(), false);
    for (auto [idx, arg] : llvm::enumerate(op.getOperands())) {
      if (!arg.getType().isIndex()) {
        continue;
      }
      auto castOp = arg.getDefiningOp<arith::IndexCastUIOp>();
      if (!castOp) {
        continue;
      }
      Value castIn = castOp.getIn();
      Type intType = castIn.getType();
      if (intType.getIntOrFloatBitWidth() > 32) {
        continue;
      }

      needNarrowing[idx] = true;
    }
    if (needNarrowing.none()) {
      return failure();
    }

    SmallVector<Value> newArgs;
    newArgs.reserve(op.getNumOperands());
    for (auto [idx, arg] : llvm::enumerate(op.getOperands())) {
      if (!needNarrowing[idx]) {
        newArgs.push_back(arg);
        continue;
      }
      newArgs.push_back(arg.getDefiningOp<arith::IndexCastUIOp>().getIn());
    }
    ArrayAttr assumptions = op.getAssumptionsAttr();
    auto newOp = Util::AssumeIntOp::create(
        rewriter, op.getLoc(), ValueTypeRange<ArrayRef<Value>>{newArgs},
        newArgs, assumptions);
    SmallVector<Value> replacements(newOp.getResults());
    for (auto [newRes, oldRes] :
         llvm::zip_equal(replacements, op.getResults())) {
      if (newRes.getType() != oldRes.getType()) {
        newRes = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                              oldRes.getType(), newRes);
      }
      // Preserve assumption state.
      copyDataFlowStates(solver, oldRes, newRes);
    }
    rewriter.replaceOp(op, replacements);
    return success();
  }

  DataFlowSolver &solver;
};

//===----------------------------------------------------------------------===//
// vector.broadcast cast commutation
// Rewrites broadcast(cast(x)) → cast(broadcast(x)) so that the broadcast
// operates on the narrower type.  This is a purely structural rewrite —
// no range analysis needed.  It enables downstream patterns (e.g. NarrowCmpI)
// to fold away intermediate casts.
//===----------------------------------------------------------------------===//

struct NarrowVectorBroadcast : OpRewritePattern<vector::BroadcastOp> {
  NarrowVectorBroadcast(MLIRContext *context, DataFlowSolver *solver = nullptr)
      : OpRewritePattern(context), solver(solver) {}

  LogicalResult matchAndRewrite(vector::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    // The broadcast source must be defined by a widening cast op.
    Value source = op.getSource();
    Operation *castOp = source.getDefiningOp();
    if (!castOp || !isa<arith::IndexCastOp, arith::IndexCastUIOp>(castOp)) {
      return failure();
    }

    // The broadcast must operate on index type and the cast source must be
    // a non-index type (i.e. we are narrowing from index to integer).
    Value castInput = castOp->getOperand(0);
    Type srcElemTy = getElementTypeOrSelf(castInput.getType());
    if (!isa<IndexType>(getElementTypeOrSelf(source.getType())) ||
        isa<IndexType>(srcElemTy)) {
      return failure();
    }

    VectorType resultType = cast<VectorType>(op.getResult().getType());
    Location loc = op.getLoc();

    // Broadcast in the narrower (input) type.
    VectorType narrowBcastType =
        VectorType::get(resultType.getShape(), srcElemTy);
    Value narrowBcast =
        vector::BroadcastOp::create(rewriter, loc, narrowBcastType, castInput);

    // Re-apply the same cast on the broadcast result.
    Value result = TypeSwitch<Operation *, Value>(castOp)
                       .Case([&](arith::IndexCastOp) {
                         return arith::IndexCastOp::create(
                             rewriter, loc, resultType, narrowBcast);
                       })
                       .Case([&](arith::IndexCastUIOp) {
                         return arith::IndexCastUIOp::create(
                             rewriter, loc, resultType, narrowBcast);
                       });

    if (solver) {
      copyDataFlowStates(*solver, op.getResult(), result);
    }
    rewriter.replaceOp(op, result);
    return success();
  }

  DataFlowSolver *solver;
};

//===----------------------------------------------------------------------===//
// scf.for induction variable range narrowing
// If the induction variable of an scf.for can be represented as an I32,
// make that change to save on registers etc.
//===----------------------------------------------------------------------===//
struct NarrowSCFForIvToI32 : OpRewritePattern<scf::ForOp> {
  NarrowSCFForIvToI32(MLIRContext *context, DataFlowSolver &solver)
      : OpRewritePattern(context), solver(solver) {}

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    Location loc = forOp.getLoc();
    Value iv = forOp.getInductionVar();
    Type srcType = iv.getType();
    if (!srcType.isIndex() && !srcType.isInteger(64)) {
      return rewriter.notifyMatchFailure(forOp, "IV isn't an index or i64");
    }
    // Note: we pass index-is-i64=false here to use this truncation correctness
    // helper as a way to check if the index typ falls inside 32 bits.
    if (!staticallyLegalToConvertToUnsigned(solver, iv,
                                            /*indexIsI64=*/false)) {
      return rewriter.notifyMatchFailure(forOp, "IV isn't non-negative");
    }
    if (!staticallyLegalToConvertToUnsigned(solver, forOp.getStep(),
                                            /*indexIsI64=*/false)) {
      return rewriter.notifyMatchFailure(forOp, "Step isn't non-negative");
    }
    auto *ivState = solver.lookupState<IntegerValueRangeLattice>(iv);
    if (ivState->getValue().getValue().smax().getActiveBits() > 31) {
      return rewriter.notifyMatchFailure(forOp, "IV won't fit in signed int32");
    }

    Type i32 = rewriter.getI32Type();
    auto doCastDown = [&](Value v) -> Value {
      if (srcType.isIndex()) {
        return arith::IndexCastUIOp::create(rewriter, loc, i32, v);
      } else {
        return arith::TruncIOp::create(rewriter, loc, i32, v);
      }
    };
    Value newLb = doCastDown(forOp.getLowerBound());
    Value newUb = doCastDown(forOp.getUpperBound());
    Value newStep = doCastDown(forOp.getStep());
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(&forOp.getRegion().front());
      Value castBackOp;
      if (srcType.isIndex()) {
        castBackOp =
            arith::IndexCastUIOp::create(rewriter, iv.getLoc(), srcType, iv);
      } else {
        castBackOp = arith::ExtUIOp::create(rewriter, iv.getLoc(), srcType, iv);
      }
      copyDataFlowStates(solver, iv, castBackOp);
      rewriter.replaceAllUsesExcept(iv, castBackOp, castBackOp.getDefiningOp());
    }
    solver.eraseState(iv);
    rewriter.modifyOpInPlace(forOp, [&]() {
      iv.setType(i32);
      forOp.getLowerBoundMutable().assign(newLb);
      forOp.getUpperBoundMutable().assign(newUb);
      forOp.getStepMutable().assign(newStep);
    });
    return success();
  }

  DataFlowSolver &solver;
};

//===----------------------------------------------------------------------===//
// Divisibility
//===----------------------------------------------------------------------===//

static LogicalResult getDivisibility(DataFlowSolver &solver, Operation *op,
                                     Value value, PatternRewriter &rewriter,
                                     ConstantIntDivisibility &out) {
  auto *div = solver.lookupState<IntegerDivisibilityLattice>(value);
  if (!div || div->getValue().isUninitialized()) {
    return rewriter.notifyMatchFailure(op,
                                       "divisibility could not be determined");
  }

  out = div->getValue().getValue();
  LLVM_DEBUG(dbgs() << "  * Resolved divisibility: " << out << "\n");
  return success();
}

struct RemUIDivisibilityByConstant : OpRewritePattern<arith::RemUIOp> {
  RemUIDivisibilityByConstant(MLIRContext *context, DataFlowSolver &solver)
      : OpRewritePattern(context), solver(solver) {}

  LogicalResult matchAndRewrite(arith::RemUIOp op,
                                PatternRewriter &rewriter) const override {
    APInt rhsConstant;
    if (!matchPattern(op.getRhs(), m_ConstantInt(&rhsConstant))) {
      return rewriter.notifyMatchFailure(op, "rhs is not constant");
    }

    ConstantIntDivisibility lhsDiv;
    if (failed(getDivisibility(solver, op, op.getLhs(), rewriter, lhsDiv))) {
      return failure();
    }

    uint64_t rhsValue = rhsConstant.getZExtValue();
    if (rhsValue > 0 && lhsDiv.udiv() > 0) {
      if (lhsDiv.udiv() % rhsValue != 0) {
        return rewriter.notifyMatchFailure(op, "rhs does not divide lhs");
      }

      auto zeroOp = arith::ConstantOp::create(
          rewriter, op.getLoc(),
          rewriter.getZeroAttr(op.getResult().getType()));
      unsigned width =
          ConstantIntRanges::getStorageBitwidth(op.getResult().getType());
      if (width > 0) {
        (void)solver.getOrCreateState<IntegerValueRangeLattice>(zeroOp)->join(
            ConstantIntRanges::constant(APInt::getZero(width)));
      }
      (void)solver.getOrCreateState<IntegerDivisibilityLattice>(zeroOp)->join(
          ConstantIntDivisibility(/*udiv=*/0, /*sdiv=*/0));
      rewriter.replaceOp(op, zeroOp);
      return success();
    }

    return failure();
  }

  DataFlowSolver &solver;
};

//===----------------------------------------------------------------------===//
// Affine expansion
// affine.apply expansion can fail after producing a lot of IR. Since this is
// a bad thing to be doing as part of our overall iteration, we do it as a
// preprocessing walk. This also lets it be well behaved with respect to
// error messaging, etc. We will likely replace this with a more integrated
// version at some point which can use the bounds analysis to avoid corners
// of the original.
//===----------------------------------------------------------------------===//

void expandAffineOps(Operation *rootOp) {
  IRRewriter rewriter(rootOp->getContext());
  rootOp->walk([&](affine::AffineApplyOp op) {
    LLVM_DEBUG(dbgs() << "** Expand affine.apply: " << op << "\n");
    rewriter.setInsertionPoint(op);
    auto maybeExpanded =
        mlir::affine::expandAffineMap(rewriter, op.getLoc(), op.getAffineMap(),
                                      llvm::to_vector<4>(op.getOperands()));
    if (!maybeExpanded) {
      LLVM_DEBUG(dbgs() << "** ERROR: Failed to expand affine.apply\n");
      return;
    }
    rewriter.replaceOp(op, *maybeExpanded);
  });
}

//===----------------------------------------------------------------------===//
// General optimization patterns
//===----------------------------------------------------------------------===//

struct ElideTruncOfIndexCast : OpRewritePattern<arith::TruncIOp> {
  ElideTruncOfIndexCast(MLIRContext *context, DataFlowSolver *solver = nullptr)
      : OpRewritePattern(context), solver(solver) {}

  LogicalResult matchAndRewrite(arith::TruncIOp truncOp,
                                PatternRewriter &rewriter) const override {
    Operation *producer = truncOp.getOperand().getDefiningOp();
    if (!producer) {
      return failure();
    }
    if (!isa<arith::IndexCastOp, arith::IndexCastUIOp>(producer)) {
      return failure();
    }
    Value newVal = arith::IndexCastUIOp::create(rewriter, truncOp.getLoc(),
                                                truncOp.getResult().getType(),
                                                producer->getOperand(0));
    if (solver) {
      copyDataFlowStates(*solver, truncOp.getResult(), newVal);
    }
    rewriter.replaceOp(truncOp, newVal);
    return success();
  }

  DataFlowSolver *solver;
};

//===----------------------------------------------------------------------===//
// Pass setup
//===----------------------------------------------------------------------===//

class DataFlowListener : public RewriterBase::Listener {
public:
  DataFlowListener(DataFlowSolver &s, bool checkDivisibility)
      : s(s), checkDivisibility(checkDivisibility) {}

  void reset() { needsResolve = false; }
  bool shouldResolve() const { return needsResolve; }

protected:
  using RewriterBase::Listener::notifyOperationReplaced;

  void notifyOperationErased(Operation *op) override {
    s.eraseState(s.getProgramPointAfter(op));
    for (Value res : op->getResults()) {
      s.eraseState(res);
    }
  }

  void notifyOperationModified(Operation *op) override {
    // Re-solve when control-flow ops are updated (e.g. a materialized constant
    // condition on scf.if/cf.cond_br or an in-place scf.for IV narrowing),
    // without erasing lattice states on ordinary arithmetic users.
    if (isa<BranchOpInterface, RegionBranchOpInterface>(op)) {
      needsResolve = true;
    }
  }

  void notifyBlockErased(Block *block) override {
    s.eraseState(s.getProgramPointBefore(block));
    for (BlockArgument arg : block->getArguments()) {
      s.eraseState(arg);
    }
    needsResolve = true;
  }

  void notifyOperationReplaced(Operation *op, ValueRange replacement) override {
    if (op->getNumResults() != replacement.size()) {
      needsResolve = true;
      return;
    }
    for (auto [oldRes, newRes] :
         llvm::zip_equal(op->getResults(), replacement)) {
      if (!newRes || !getElementTypeOrSelf(oldRes.getType()).isIntOrIndex()) {
        continue;
      }
      if (oldRes.getType() != newRes.getType()) {
        needsResolve = true;
        continue;
      }
      auto rangesEqual = [](const IntegerValueRangeLattice *a,
                            const IntegerValueRangeLattice *b) {
        bool aUninit = !a || a->getValue().isUninitialized();
        bool bUninit = !b || b->getValue().isUninitialized();
        if (aUninit && bUninit) {
          return true;
        }
        if (aUninit != bUninit) {
          return false;
        }
        return a->getValue() == b->getValue();
      };
      if (!rangesEqual(s.lookupState<IntegerValueRangeLattice>(oldRes),
                       s.lookupState<IntegerValueRangeLattice>(newRes))) {
        needsResolve = true;
      }
      if (checkDivisibility) {
        auto divsEqual = [](const IntegerDivisibilityLattice *a,
                            const IntegerDivisibilityLattice *b) {
          bool aUninit = !a || a->getValue().isUninitialized();
          bool bUninit = !b || b->getValue().isUninitialized();
          if (aUninit && bUninit) {
            return true;
          }
          if (aUninit != bUninit) {
            return false;
          }
          return a->getValue() == b->getValue();
        };
        if (!divsEqual(s.lookupState<IntegerDivisibilityLattice>(oldRes),
                       s.lookupState<IntegerDivisibilityLattice>(newRes))) {
          needsResolve = true;
        }
      }
    }
  }

  DataFlowSolver &s;
  bool checkDivisibility;
  bool needsResolve = false;
};

/// Collects nested `IsolatedFromAbove` units (e.g. functions) when `rootOp` is
/// a container like `builtin.module` containing only inert declarations and
/// isolated ops, falling back to `rootOp` itself otherwise.
static void collectIsolatedUnits(Operation *rootOp,
                                 SmallVectorImpl<Operation *> &units) {
  if (isa<FunctionOpInterface>(rootOp) || rootOp->getNumRegions() == 0) {
    units.push_back(rootOp);
    return;
  }

  SmallVector<Operation *> childIsolated;
  bool hasNonInertDirectOp = false;
  for (Region &region : rootOp->getRegions()) {
    for (Block &block : region) {
      for (Operation &child : block) {
        if (child.hasTrait<OpTrait::IsIsolatedFromAbove>()) {
          if (child.getNumRegions() > 0) {
            bool hasBody = llvm::any_of(child.getRegions(),
                                        [](Region &r) { return !r.empty(); });
            if (hasBody) {
              childIsolated.push_back(&child);
            }
          }
        } else if (child.getNumRegions() > 0 || child.getNumOperands() > 0 ||
                   child.getNumResults() > 0) {
          hasNonInertDirectOp = true;
          break;
        }
      }
      if (hasNonInertDirectOp) {
        break;
      }
    }
    if (hasNonInertDirectOp) {
      break;
    }
  }

  if (hasNonInertDirectOp || childIsolated.empty()) {
    units.push_back(rootOp);
    return;
  }

  // Preserve interprocedural DataFlowSolver propagation when a symbol table
  // contains an internal call to a private defined callable.
  if (rootOp->hasTrait<OpTrait::SymbolTable>()) {
    llvm::SmallDenseSet<StringAttr> privateDefinedCallables;
    for (Operation *child : childIsolated) {
      auto sym = dyn_cast<SymbolOpInterface>(child);
      auto callable = dyn_cast<CallableOpInterface>(child);
      if (sym && callable && sym.isPrivate()) {
        Region *body = callable.getCallableRegion();
        if (body && !body->empty()) {
          privateDefinedCallables.insert(sym.getNameAttr());
        }
      }
    }
    if (!privateDefinedCallables.empty()) {
      bool hasInternalPrivateCall = false;
      for (Operation *child : childIsolated) {
        child->walk([&](CallOpInterface callOp) {
          if (auto symRef = dyn_cast_if_present<SymbolRefAttr>(
                  callOp.getCallableForCallee())) {
            if (privateDefinedCallables.contains(symRef.getRootReference())) {
              hasInternalPrivateCall = true;
              return WalkResult::interrupt();
            }
          }
          return WalkResult::advance();
        });
        if (hasInternalPrivateCall) {
          break;
        }
      }
      if (hasInternalPrivateCall) {
        units.push_back(rootOp);
        return;
      }
    }
  }

  for (Operation *child : childIsolated) {
    collectIsolatedUnits(child, units);
  }
}

class OptimizeIntArithmeticPass
    : public impl::OptimizeIntArithmeticPassBase<OptimizeIntArithmeticPass> {
  using Base::Base;

  LogicalResult
  runOnIsolatedOp(Operation *unitOp,
                  const FrozenRewritePatternSet &structuralPatterns,
                  ArrayRef<RegisteredOperationName> arithOps) {
    MLIRContext *ctx = unitOp->getContext();

    expandAffineOps(unitOp);

    // Pre-loop structural canonicalization so purely structural cleanups do not
    // force unnecessary DataFlowSolver iterations. Disable region
    // simplification here so CFG blocks are not merged before DeadCodeAnalysis
    // can fold constant branch conditions.
    GreedyRewriteConfig preStructuralConfig;
    preStructuralConfig.setUseTopDownTraversal().setRegionSimplificationLevel(
        GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(unitOp, structuralPatterns,
                                     preStructuralConfig))) {
      emitError(unitOp->getLoc())
          << "int arithmetic pre-pass canonicalization failed to converge";
      return failure();
    }

    // Single pass scan to determine whether dataflow analysis is needed and
    // whether IntegerDivisibilityAnalysis has any consumers.
    bool hasOptimizableIntOp = false;
    bool needsDivisibility = false;
    Dialect *arithDialect = ctx->getLoadedDialect<arith::ArithDialect>();
    unitOp->walk([&](Operation *nested) {
      if (nested == unitOp) {
        return;
      }
      if (isa<arith::RemUIOp, arith::RemSIOp>(nested)) {
        needsDivisibility = true;
        hasOptimizableIntOp = true;
        return;
      }
      if (nested->getDialect() == arithDialect ||
          isa<Util::AssumeIntOp, scf::ForOp>(nested)) {
        hasOptimizableIntOp = true;
        return;
      }
      for (Type resType : nested->getResultTypes()) {
        if (getElementTypeOrSelf(resType).isIntOrIndex()) {
          hasOptimizableIntOp = true;
          return;
        }
      }
    });

    if (!hasOptimizableIntOp) {
      return success();
    }

    DataFlowSolver solver;
    // Needed to make the dead code analysis not be too conservative.
    solver.load<SparseConstantPropagation>();
    solver.load<DeadCodeAnalysis>();
    solver.load<IntegerRangeAnalysis>();
    if (needsDivisibility) {
      solver.load<IntegerDivisibilityAnalysis>();
    }
    DataFlowListener listener(solver, needsDivisibility);
    RewritePatternSet patterns(ctx);

    // Populate upstream arith patterns.
    arith::populateIntRangeOptimizationsPatterns(patterns, solver);

    if (narrowToI32) {
      arith::populateIntRangeNarrowingPatterns(patterns, solver, {32});
      patterns.add<NarrowSCFForIvToI32, RemoveIndexCastForAssumeOfI32>(ctx,
                                                                       solver);
      patterns.add<NarrowVectorBroadcast>(ctx, &solver);
    }

    // Populate canonicalization patterns.
    for (const RegisteredOperationName &name : arithOps) {
      name.getCanonicalizationPatterns(patterns, ctx);
    }

    // General optimization patterns.
    patterns.add<ElideTruncOfIndexCast>(ctx, &solver);

    // Populate unsigned conversion patterns.
    patterns.add<ConvertUnsignedI64IndexCastProducerToIndex,
                 ConvertOpToUnsigned<arith::CeilDivSIOp, arith::CeilDivUIOp>,
                 ConvertOpToUnsigned<arith::DivSIOp, arith::DivUIOp>,
                 ConvertOpToUnsigned<arith::FloorDivSIOp, arith::DivUIOp>,
                 ConvertOpToUnsigned<arith::IndexCastOp, arith::IndexCastUIOp>,
                 ConvertOpToUnsigned<arith::RemSIOp, arith::RemUIOp>,
                 ConvertOpToUnsigned<arith::MinSIOp, arith::MinUIOp>,
                 ConvertOpToUnsigned<arith::MaxSIOp, arith::MaxUIOp>,
                 ConvertOpToUnsigned<arith::ExtSIOp, arith::ExtUIOp>>(
        ctx, solver, indexIsI64);

    // Populate divisibility patterns only when divisibility analysis is loaded.
    if (needsDivisibility) {
      patterns.add<RemUIDivisibilityByConstant>(ctx, solver);
    }

    GreedyRewriteConfig config;
    // Results in fewer recursive data flow flushes/cycles on modification.
    // Disable region simplification while the DataFlowSolver is live so
    // dead-arg/block elimination cannot free and reuse block argument addresses
    // (see https://github.com/iree-org/iree/issues/20636).
    config.setUseTopDownTraversal()
        .setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled)
        .setListener(&listener);

    FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    bool anyDataflowChange = false;
    for (int i = 0;; ++i) {
      LLVM_DEBUG(dbgs() << "  * Starting iteration: " << i << "\n");
      solver.eraseAllStates();
      if (failed(solver.initializeAndRun(unitOp))) {
        emitError(unitOp->getLoc()) << "failed to perform int range analysis";
        return failure();
      }

      LLVM_DEBUG(
          dbgs() << "  * Finished Running Solver -- Applying Patterns\n");
      listener.reset();
      bool changed = false;
      if (failed(applyPatternsGreedily(unitOp, frozenPatterns, config,
                                       &changed))) {
        emitError(unitOp->getLoc())
            << "int arithmetic optimization failed to converge on iteration "
            << i;
        return failure();
      }

      anyDataflowChange |= changed;
      if (!changed || !listener.shouldResolve()) {
        break;
      }
    }

    // Final lightweight structural cleanup (with region simplification enabled)
    // when dataflow rewrites modified the IR.
    if (anyDataflowChange) {
      GreedyRewriteConfig postStructuralConfig;
      postStructuralConfig.setUseTopDownTraversal();
      if (failed(applyPatternsGreedily(unitOp, structuralPatterns,
                                       postStructuralConfig))) {
        emitError(unitOp->getLoc())
            << "int arithmetic post-pass canonicalization failed to converge";
        return failure();
      }
    }

    return success();
  }

  void runOnOperation() override {
    Operation *op = getOperation();
    MLIRContext *ctx = op->getContext();

    SmallVector<RegisteredOperationName> arithOps;
    auto arithDialect = ctx->getOrLoadDialect<arith::ArithDialect>();
    for (const RegisteredOperationName &name : ctx->getRegisteredOperations()) {
      if (&name.getDialect() == arithDialect) {
        arithOps.push_back(name);
      }
    }

    RewritePatternSet structuralPatternSet(ctx);
    for (const RegisteredOperationName &name : arithOps) {
      name.getCanonicalizationPatterns(structuralPatternSet, ctx);
    }
    structuralPatternSet.add<ElideTruncOfIndexCast>(ctx);
    if (narrowToI32) {
      structuralPatternSet.add<NarrowVectorBroadcast>(ctx);
    }
    FrozenRewritePatternSet structuralPatterns(std::move(structuralPatternSet));

    SmallVector<Operation *> units;
    collectIsolatedUnits(op, units);
    if (failed(mlir::failableParallelForEach(ctx, units, [&](Operation *unit) {
          return runOnIsolatedOp(unit, structuralPatterns, arithOps);
        }))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::Util
