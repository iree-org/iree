// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <numeric>

#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBMatchers.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::IREE::Util {

//===----------------------------------------------------------------------===//
// util.assume.int
//===----------------------------------------------------------------------===//

static std::optional<uint64_t>
getIntAssumptionFixedValue(ArrayAttr assumptions) {
  if (assumptions.size() != 1) {
    return std::nullopt;
  } else if (auto assumption = dyn_cast<IREE::Util::IntAssumptionAttr>(
                 assumptions.getValue().front())) {
    if (assumption.getUmin().has_value() && assumption.getUmax().has_value() &&
        assumption.getUmin() == assumption.getUmax()) {
      return assumption.getUmin();
    }
  }
  return std::nullopt;
}

static LogicalResult canonicalizeAssumeIntOp(AssumeIntOp op,
                                             PatternRewriter &rewriter) {
  bool needsRewrite = false;
  ArrayAttr assumptions = op.getAssumptions();

  // We do a fast check for the canonical form here, making any in-place updates
  // we can and signalling needsRewrite=true when the op needs to be updated
  // to a new canonical form.
  for (auto [idx, operand] : llvm::enumerate(op.getOperands())) {
    // Match constant.
    if (matchPattern(operand, m_Constant())) {
      needsRewrite = true;
      rewriter.replaceAllUsesWith(op.getResult(idx), operand);
      continue;
    }

    // Detect whether assumptions need to be normalized or can fold to a single
    // value.
    ArrayAttr assumptionRow = cast<ArrayAttr>(assumptions[idx]);
    if (assumptionRow.size() > 1) {
      bool allAssumptionsSame = true;
      for (unsigned i = 1; i < assumptionRow.size(); ++i) {
        if (assumptionRow[i] != assumptionRow[0]) {
          allAssumptionsSame = false;
          break;
        }
      }
      if (allAssumptionsSame) {
        // May _also_ fold to a single fixed value once normalized below.
        needsRewrite = true;
      }
    } else if (getIntAssumptionFixedValue(assumptionRow).has_value()) {
      needsRewrite = true;
    }
  }
  if (!needsRewrite) {
    return failure();
  }

  // Need to rewrite the assumption.
  auto normalizeAssumptions = [](Attribute row, bool &madeChange) {
    auto rowArray = cast<ArrayAttr>(row);
    if (rowArray.size() <= 1) {
      return rowArray;
    }

    bool allSame = true;
    for (unsigned i = 1; i < rowArray.size(); ++i) {
      if (rowArray[0] != rowArray[i]) {
        allSame = false;
        break;
      }
    }

    if (!allSame) {
      return rowArray;
    }

    // All entries are the same: compress down to a single column.
    madeChange = true;
    return ArrayAttr::get(row.getContext(), {rowArray[0]});
  };
  SmallVector<ArrayAttr> newAssumptions;
  SmallVector<Value> newOperands;
  SmallVector<Value> retainedResults;
  bool madeChange = false;
  for (auto [idx, operand] : llvm::enumerate(op.getOperands())) {
    Value result = op.getResult(idx);

    // If the result has no uses, do not retain it.
    if (result.use_empty()) {
      madeChange = true;
      continue;
    }

    // If the assumption expresses a single possible value then replace all uses
    // with that constant value and do not retain it.
    auto newAssumption = normalizeAssumptions(assumptions[idx], madeChange);
    auto fixedValue = getIntAssumptionFixedValue(newAssumption);
    if (fixedValue.has_value()) {
      Value constantValue;
      if (result.getType().isIndex()) {
        constantValue =
            arith::ConstantIndexOp::create(rewriter, op.getLoc(), *fixedValue);
      } else {
        constantValue = arith::ConstantIntOp::create(
            rewriter, op.getLoc(), result.getType(), *fixedValue);
      }
      rewriter.replaceAllUsesWith(result, constantValue);
      madeChange = true;
      continue;
    }

    newAssumptions.push_back(newAssumption);
    newOperands.push_back(operand);
    retainedResults.push_back(result);
  }

  // It is important to avoid canonicalizer looping that if we determined at
  // the top that a rewrite was needed, that we actually made a change.
  (void)madeChange;
  assert(madeChange && "util.assume.int canonicalizer signaled a rewrite was "
                       "needed but it produced the same op");

  if (!newOperands.empty()) {
    auto newOp =
        AssumeIntOp::create(rewriter, op.getLoc(), newOperands, newAssumptions);
    rewriter.replaceAllUsesWith(retainedResults, newOp.getResults());
  }

  rewriter.eraseOp(op);
  return success();
}

static IntAssumptionAttr getUnionedRange(IntAssumptionAttr l,
                                         IntAssumptionAttr r) {
  // Min is the larger minimum between the two ranges.
  std::optional<int64_t> newMin =
      l.getUmin() ? std::max(r.getUmin().value_or(*l.getUmin()), *l.getUmin())
                  : r.getUmin();
  // Max is the smaller maximum between the two ranges.
  std::optional<int64_t> newMax =
      l.getUmax() ? std::min(r.getUmax().value_or(*l.getUmax()), *l.getUmax())
                  : r.getUmax();
  // Divisible by both means divisible by the lcm.
  std::optional<int64_t> newDiv =
      l.getUdiv() ? std::lcm(r.getUdiv().value_or(*l.getUdiv()), *l.getUdiv())
                  : r.getUdiv();
  return IntAssumptionAttr::get(l.getContext(), newMin, newMax, newDiv);
}

static ArrayAttr getZippedAssumeRange(Builder &b, ArrayAttr l, ArrayAttr r) {
  assert(l && "unexpected null lhs");
  if (!r || l == r) {
    return l;
  }

  int64_t lSize = l.size();
  int64_t rSize = r.size();
  // Shortcut for both unit ranges.
  if (lSize == rSize && lSize == 1) {
    return b.getArrayAttr({getUnionedRange(cast<IntAssumptionAttr>(l[0]),
                                           cast<IntAssumptionAttr>(r[0]))});
  }

  int64_t resultSize = std::max(lSize, rSize);
  assert((lSize == resultSize || lSize == 1) &&
         "invalid assume range size mismatch");
  assert((rSize == resultSize || rSize == 1) &&
         "invalid assume range size mismatch");
  SmallVector<Attribute> newRanges;
  newRanges.reserve(resultSize);
  // At this point we're guaranteed that at least one of the ranges is non-unit.
  // Broadcast the unit range if present by not incrementing it's iterator.
  for (int i = 0, j = 0; i < resultSize && j < resultSize;
       i += (lSize != 1), j += (rSize != 1)) {
    newRanges.push_back(getUnionedRange(cast<IntAssumptionAttr>(l[i]),
                                        cast<IntAssumptionAttr>(r[j])));
  }
  return b.getArrayAttr(newRanges);
}

namespace {

/// Deduplicates operands, merging assume ranges along the way.
struct DeduplicateOperands : OpRewritePattern<AssumeIntOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(AssumeIntOp op,
                                PatternRewriter &rewriter) const override {
    ArrayAttr assumptions = op.getAssumptions();

    llvm::SmallDenseMap<Value, ArrayAttr> assumptionReplacements;
    for (auto [idx, operand] : llvm::enumerate(op.getOperands())) {
      auto currentRow = cast<ArrayAttr>(assumptions[idx]);
      auto existingRow = dyn_cast_if_present<ArrayAttr>(
          assumptionReplacements.lookup_or(operand, ArrayAttr()));
      ArrayAttr zippedRow =
          getZippedAssumeRange(rewriter, currentRow, existingRow);

      // Update the entry if present and different, or add a new entry with the
      // zippedRow == currentRow if not present.
      if ((existingRow && existingRow != zippedRow) || !existingRow) {
        assumptionReplacements[operand] = zippedRow;
      }
    }

    // If the map contains an entry per operand, no duplicates present.
    if (assumptionReplacements.size() == op->getNumOperands()) {
      return failure();
    }

    SmallVector<ArrayAttr> newRanges;
    SmallVector<Value> newOperands;
    llvm::SmallDenseMap<Value, int64_t> resultReplacementMap;
    SmallVector<Value> valuesToReplace;
    valuesToReplace.reserve(assumptionReplacements.size());
    for (auto [idx, operand] : llvm::enumerate(op.getOperands())) {
      auto [existingIdx, didInsert] =
          resultReplacementMap.insert({operand, idx});
      if (didInsert) {
        valuesToReplace.push_back(op.getResult(idx));
        newRanges.push_back(assumptionReplacements[operand]);
        newOperands.push_back(operand);
      } else {
        // Replace all the uses of deleted results now to avoid the need to
        // re-iterate over results after constructing the new assume.
        rewriter.replaceAllUsesWith(op.getResult(idx),
                                    op.getResult(existingIdx->getSecond()));
      }
    }

    auto newOp =
        AssumeIntOp::create(rewriter, op.getLoc(), newOperands, newRanges);
    rewriter.replaceAllUsesWith(valuesToReplace, newOp.getResults());
    rewriter.eraseOp(op);
    return success();
  }
};

/// Folds sequences of cancelling multiplications and divisions based on
/// assumes, i.e.
///
/// %0 = util.assume.int ... <[..., udiv = Y]>
/// %1 = arith.divui %0, X
/// %2 = arith.muli %1, X
///
/// Where X | Y.
struct FoldDivMulOfAssume : OpRewritePattern<arith::MulIOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::MulIOp mulOp,
                                PatternRewriter &rewriter) const override {
    APInt mulConstantInt;
    if (!matchPattern(mulOp.getRhs(), m_ConstantInt(&mulConstantInt))) {
      return rewriter.notifyMatchFailure(mulOp, "non-constant mul rhs");
    }

    auto divOp = mulOp.getLhs().getDefiningOp<arith::DivUIOp>();
    if (!divOp) {
      return rewriter.notifyMatchFailure(mulOp, "non-div lhs producer");
    }

    APInt divConstantInt;
    if (!matchPattern(divOp.getRhs(), m_ConstantInt(&divConstantInt))) {
      return rewriter.notifyMatchFailure(mulOp, "non-constant div rhs");
    }

    if (mulConstantInt != divConstantInt) {
      return rewriter.notifyMatchFailure(mulOp,
                                         "div and mul factors do not match");
    }

    auto assumeOp = divOp.getLhs().getDefiningOp<AssumeIntOp>();
    if (!assumeOp) {
      return rewriter.notifyMatchFailure(mulOp, "non-assume div lhs producer");
    }

    std::optional<int64_t> maybeUdiv = assumeOp.getUnionedUnsignedDivisor(
        cast<OpResult>(divOp.getLhs()).getResultNumber());
    if (!maybeUdiv || maybeUdiv.value() % divConstantInt.getZExtValue() != 0) {
      return rewriter.notifyMatchFailure(
          mulOp, "assume divisibility does not equal cancelling mul-div");
    }

    rewriter.replaceOp(mulOp, divOp.getLhs());
    return success();
  }
};

} // namespace

void AssumeIntOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                              MLIRContext *context) {
  results.add<DeduplicateOperands, FoldDivMulOfAssume>(context);
  results.add(canonicalizeAssumeIntOp);
}

//===----------------------------------------------------------------------===//
// util.null
//===----------------------------------------------------------------------===//

OpFoldResult NullOp::fold(FoldAdaptor operands) {
  return IREE::Util::NullAttr::get(getContext(), getType());
}

//===----------------------------------------------------------------------===//
// util.cast
//===----------------------------------------------------------------------===//

OpFoldResult CastOp::fold(FoldAdaptor operands) {
  if (auto castOp = dyn_cast_if_present<CastOp>(getOperand().getDefiningOp())) {
    if (castOp.getOperand().getType() == getResult().getType()) {
      return castOp.getOperand();
    }
  }
  return {};
}

namespace {

/// Folds cast ops into the result of other ops.
/// Only safe to apply to ops that don't care about their types.
struct FoldCastIntoNullOp : OpRewritePattern<CastOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(CastOp castOp,
                                PatternRewriter &rewriter) const override {
    auto nullOp =
        dyn_cast_if_present<NullOp>(castOp.getOperand().getDefiningOp());
    if (!nullOp) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<NullOp>(castOp, castOp.getResult().getType());
    return success();
  }
};

} // namespace

void CastOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                         MLIRContext *context) {
  results.add<FoldCastIntoNullOp>(context);
}

//===----------------------------------------------------------------------===//
// util.cmp.eq
//===----------------------------------------------------------------------===//

OpFoldResult CmpEQOp::fold(FoldAdaptor operands) {
  auto makeBool = [&](bool value) {
    return IntegerAttr::get(IntegerType::get(getContext(), 1), value ? 1 : 0);
  };
  if (getLhs() == getRhs()) {
    // SSA values are exactly the same.
    return makeBool(true);
  } else if (operands.getLhs() && operands.getRhs() &&
             operands.getLhs() == operands.getRhs()) {
    // Folded attributes are equal but may come from separate ops.
    return makeBool(true);
  }
  // TODO(benvanik): we could add some interfaces for comparing, but this is
  // likely good enough for now.
  return {};
}

//===----------------------------------------------------------------------===//
// util.cmp.ne
//===----------------------------------------------------------------------===//

OpFoldResult CmpNEOp::fold(FoldAdaptor operands) {
  auto makeBool = [&](bool value) {
    return IntegerAttr::get(IntegerType::get(getContext(), 1), value ? 1 : 0);
  };
  if (getLhs() == getRhs()) {
    // SSA values are exactly the same.
    return makeBool(false);
  } else if (operands.getLhs() && operands.getRhs() &&
             operands.getLhs() == operands.getRhs()) {
    // Folded attributes are equal but may come from separate ops.
    return makeBool(false);
  }
  // TODO(benvanik): we could add some interfaces for comparing, but this is
  // likely good enough for now.
  return {};
}

//===----------------------------------------------------------------------===//
// util.range.min/max
//===----------------------------------------------------------------------===//

static int64_t xmin(int64_t a, int64_t b) { return std::min(a, b); }
static int64_t xmax(int64_t a, int64_t b) { return std::max(a, b); }

template <int64_t initialValue, int64_t expr(int64_t, int64_t)>
static OpFoldResult foldRangeOp(Type type, ValueRange operands,
                                ArrayRef<Attribute> attrOperands) {
  // One operand is a pass-through.
  if (operands.size() == 1) {
    return operands.front();
  }

  // If all operands are constant then fold into a constant.
  int64_t value = initialValue;
  for (auto operand : attrOperands) {
    auto intValue = dyn_cast_if_present<IntegerAttr>(operand);
    if (!intValue) {
      return {};
    }
    value = expr(value, intValue.getValue().getSExtValue());
  }
  return IntegerAttr::get(type, value);
}

OpFoldResult RangeMinOp::fold(FoldAdaptor operands) {
  return foldRangeOp<INT64_MAX, xmin>(getType(), this->getOperands(),
                                      operands.getOperands());
}

OpFoldResult RangeMaxOp::fold(FoldAdaptor operands) {
  return foldRangeOp<INT64_MIN, xmax>(getType(), this->getOperands(),
                                      operands.getOperands());
}

namespace {

// Replaces util.range.min/max ops with the builtin min/max ops when possible.
//
// Example:
//  %min = util.range.min %0, %1 : index
// ->
//  %min = arith.minui %0, %1 : index
template <typename RangeOpT, typename StdOpT>
struct ExpandSimpleRangeOp : OpRewritePattern<RangeOpT> {
  using OpRewritePattern<RangeOpT>::OpRewritePattern;
  LogicalResult matchAndRewrite(RangeOpT op,
                                PatternRewriter &rewriter) const override {
    if (op.getOperands().size() == 1) {
      rewriter.replaceOp(op, {op.getOperands().front()});
      return success();
    } else if (op.getOperands().size() == 2) {
      rewriter.replaceOpWithNewOp<StdOpT>(op, op.getOperands().front(),
                                          op.getOperands().back());
      return success();
    }
    return failure();
  }
};

// Simplifies min/max ops by folding constants and deduplicating values.
//
// Example:
//  %min = util.range.min %0, %c1, %c2, %0, %1
// ->
//  %min = util.range.min %c1, %0, %1
template <typename OpT, int64_t initialValue, int64_t expr(int64_t, int64_t)>
struct SimplifyUniformRangeOp : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    SetVector<Value> operands;
    int64_t constantValue = initialValue;
    for (auto operand : op.getOperands()) {
      APInt constantInt;
      if (matchPattern(operand, m_ConstantInt(&constantInt))) {
        // Constant value.
        constantValue = expr(constantValue, constantInt.getSExtValue());
      } else {
        // Dynamic value.
        operands.insert(operand);
      }
    }
    if (operands.size() + (constantValue != initialValue ? 1 : 0) ==
        op.getOperands().size()) {
      // No change in operand count.
      return failure();
    }
    if (constantValue != initialValue) {
      operands.insert(arith::ConstantOp::create(
          rewriter, op.getLoc(), op.getResult().getType(),
          rewriter.getIntegerAttr(op.getResult().getType(), constantValue)));
    }
    rewriter.replaceOpWithNewOp<OpT>(op, op.getResult().getType(),
                                     operands.takeVector());
    return success();
  }
};

} // namespace

void RangeMinOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                             MLIRContext *context) {
  results.insert<ExpandSimpleRangeOp<RangeMinOp, arith::MinUIOp>>(context);
  results.insert<SimplifyUniformRangeOp<RangeMinOp, INT64_MAX, xmin>>(context);
}

void RangeMaxOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                             MLIRContext *context) {
  results.insert<ExpandSimpleRangeOp<RangeMaxOp, arith::MaxUIOp>>(context);
  results.insert<SimplifyUniformRangeOp<RangeMaxOp, INT64_MIN, xmax>>(context);
}

//===----------------------------------------------------------------------===//
// util.range.extents
//===----------------------------------------------------------------------===//

static Value makeRangeEnd(Location loc, Value offset, Value length, Value one,
                          OpBuilder &builder) {
  return arith::SubIOp::create(
      builder, loc, arith::AddIOp::create(builder, loc, offset, length), one);
}
static Value makeRangeEnd(Location loc, Value offset, Value length,
                          OpBuilder &builder) {
  return makeRangeEnd(
      loc, offset, length,
      arith::ConstantOp::create(builder, loc, offset.getType(),
                                builder.getIntegerAttr(offset.getType(), 1)),
      builder);
}

namespace {

struct FoldConstantRanges : OpRewritePattern<RangeExtentsOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(RangeExtentsOp op,
                                PatternRewriter &rewriter) const override {
    // Build a constant range for all we find and preserve the dynamic pairs.
    SmallVector<Value> offsets;
    SmallVector<Value> lengths;
    offsets.reserve(op.getOffsets().size());
    lengths.reserve(op.getLengths().size());
    int64_t constantMin = INT64_MAX;
    int64_t constantMax = INT64_MIN;
    for (auto [offset, length] :
         llvm::zip_equal(op.getOffsets(), op.getLengths())) {
      APInt rangeOffset, rangeLength;
      if (matchPattern(offset, m_ConstantInt(&rangeOffset)) &&
          matchPattern(length, m_ConstantInt(&rangeLength))) {
        // Both offset and length are constant so we can fold.
        constantMin = std::min(constantMin, rangeOffset.getSExtValue());
        constantMax = std::max(constantMax,
                               (rangeOffset + rangeLength - 1).getSExtValue());
      } else {
        // Dynamic value that we'll preserve.
        offsets.push_back(offset);
        lengths.push_back(length);
      }
    }
    if (offsets.size() == op.getOffsets().size()) {
      return failure();
    }

    // Preserve dynamic ranges.
    Value min;
    Value max;
    if (!offsets.empty()) {
      auto newOp =
          RangeExtentsOp::create(rewriter, op.getLoc(), op.getMin().getType(),
                                 op.getMax().getType(), offsets, lengths);
      min = newOp.getMin();
      max = newOp.getMax();
    }

    // Min/max with constant ranges. This allows for normal folding to happen
    // downstream of the op.
    auto constantMinOp = arith::ConstantOp::create(
        rewriter, op.getLoc(), op.getMin().getType(),
        rewriter.getIntegerAttr(op.getMin().getType(), constantMin));
    auto constantMaxOp = arith::ConstantOp::create(
        rewriter, op.getLoc(), op.getMax().getType(),
        rewriter.getIntegerAttr(op.getMax().getType(),
                                constantMax - constantMin + 1));
    min =
        min ? arith::MinUIOp::create(rewriter, op.getLoc(), min, constantMinOp)
                  .getResult()
            : constantMinOp.getResult();
    max =
        max ? arith::MaxUIOp::create(rewriter, op.getLoc(), max, constantMaxOp)
                  .getResult()
            : constantMaxOp.getResult();

    rewriter.replaceOp(op, {min, max});
    return success();
  }
};

struct ExpandSimpleRangeExtentsOp : OpRewritePattern<RangeExtentsOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(RangeExtentsOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value minValue, maxValue;
    if (op.getOffsets().size() == 1) {
      // Single range folds to the min/max of that one range.
      minValue = op.getOffsets().front();
      maxValue = makeRangeEnd(loc, op.getOffsets().front(),
                              op.getLengths().front(), rewriter);
    } else if (op.getOffsets().size() == 2) {
      // Two ranges turn into min/max.
      minValue = arith::MinUIOp::create(rewriter, loc, op.getOffsets().front(),
                                        op.getOffsets().back());
      auto one = arith::ConstantOp::create(
          rewriter, loc, op.getMin().getType(),
          rewriter.getIntegerAttr(op.getMin().getType(), 1));
      auto endLhs = makeRangeEnd(loc, op.getOffsets().front(),
                                 op.getLengths().front(), one, rewriter);
      auto endRhs = makeRangeEnd(loc, op.getOffsets().back(),
                                 op.getLengths().back(), one, rewriter);
      maxValue = arith::MaxUIOp::create(rewriter, loc, endLhs, endRhs);
    }
    if (!minValue || !maxValue) {
      return failure();
    }
    rewriter.replaceOp(op, {minValue, maxValue});
    return success();
  }
};

struct DeduplicateRangeExtentsOp : OpRewritePattern<RangeExtentsOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(RangeExtentsOp op,
                                PatternRewriter &rewriter) const override {
    // First filter out any pure duplicates. Note SetVector so order is
    // preserved.
    using Range = std::tuple<Value, Value>;
    SetVector<Range> ranges;
    for (auto range : llvm::zip_equal(op.getOffsets(), op.getLengths())) {
      ranges.insert(range);
    }
    if (ranges.size() == op.getOffsets().size()) {
      return failure();
    }

    // Recreate with the deduplicated ranges.
    SmallVector<Value> offsets;
    SmallVector<Value> lengths;
    offsets.reserve(ranges.size());
    lengths.reserve(ranges.size());
    for (auto [offset, length] : ranges) {
      offsets.push_back(offset);
      lengths.push_back(length);
    }
    rewriter.replaceOpWithNewOp<RangeExtentsOp>(
        op, op.getMin().getType(), op.getMax().getType(), offsets, lengths);
    return success();
  }
};

} // namespace

void RangeExtentsOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                 MLIRContext *context) {
  // TODO(benvanik): extract ranges with common offsets or lengths and move them
  // to min/max ops where they have a better chance of folding.
  results.insert<FoldConstantRanges>(context);
  results.insert<ExpandSimpleRangeExtentsOp>(context);
  results.insert<DeduplicateRangeExtentsOp>(context);
}

//===----------------------------------------------------------------------===//
// util.align
//===----------------------------------------------------------------------===//

// TODO(#5405): add canonicalizers that reach further in the IR or a dedicated
// pass for full potential-value-set analysis.

// Returns true if |value| is definitely aligned to at least |alignment|.
// Recursively checks up the source of the value to see if we can trivially
// prove the alignment either directly matches (when dynamic) or is >= the
// specified |alignment|. This does not walk across blocks or calls but catches
// a large majority of the cases we generate ourselves from packing/allocation.
static bool isAlignedTo(Value value, Value alignment) {
  APInt staticValue;
  bool hasStaticValue = matchPattern(value, m_ConstantInt(&staticValue));
  APInt staticAlignment;
  bool hasStaticAlignment =
      matchPattern(alignment, m_ConstantInt(&staticAlignment));
  if (hasStaticValue && hasStaticAlignment && !staticAlignment.isZero()) {
    // If this value is itself a multiple of the alignment then we can fold.
    if (staticValue.urem(staticAlignment).isZero()) {
      return true; // value % alignment == 0
    }
  }

  // If the value is produced by an align op we can check that.
  if (auto sourceAlignOp = value.getDefiningOp<IREE::Util::AlignOp>()) {
    // Check for same exact alignment - even if dynamic.
    if (sourceAlignOp.getAlignment() == alignment) {
      return true;
    }

    // If the alignments are constant we can compare them inline.
    APInt sourceAlignment;
    if (hasStaticAlignment && matchPattern(sourceAlignOp.getAlignment(),
                                           m_ConstantInt(&sourceAlignment))) {
      if (sourceAlignment.uge(staticAlignment) &&
          std::gcd(sourceAlignment.getZExtValue(),
                   staticAlignment.getZExtValue()) ==
              staticAlignment.getZExtValue()) {
        return true; // source alignment is >= our alignment
      }
    }

    // Recurse and check the alignment on the input to the align; if it was
    // aligned earlier we can rely on that as align will never shrink a value.
    return isAlignedTo(sourceAlignOp.getValue(), alignment);
  }

  // Affine apply ops producing the value to be aligned usually include
  // alignment already.
  if (auto affineOp = value.getDefiningOp<affine::AffineApplyOp>()) {
    if (hasStaticAlignment) {
      return (affineOp.getAffineMap().getLargestKnownDivisorOfMapExprs() %
              staticAlignment.getZExtValue()) == 0;
    }
  }

  // If we are sourced from add/mul we peephole check to see if what is being
  // added is also aligned. This should be part of a larger pass doing IPO but
  // as the common case is that we align+add+align this is worth having in a
  // folder. This single folder can avoid ever even materializing thousands of
  // ops.
  if (auto sourceAddOp = value.getDefiningOp<arith::AddIOp>()) {
    // Two aligned values added together are still aligned.
    if (isAlignedTo(sourceAddOp.getLhs(), alignment) &&
        isAlignedTo(sourceAddOp.getRhs(), alignment)) {
      return true;
    }
  } else if (auto sourceSubOp = value.getDefiningOp<arith::SubIOp>()) {
    // An aligned value subtracted from an aligned value is still aligned.
    if (isAlignedTo(sourceSubOp.getLhs(), alignment) &&
        isAlignedTo(sourceSubOp.getRhs(), alignment)) {
      return true;
    }
  } else if (auto sourceMulOp = value.getDefiningOp<arith::MulIOp>()) {
    // Two aligned values multiplied together are still aligned.
    if (isAlignedTo(sourceMulOp.getLhs(), alignment) ||
        isAlignedTo(sourceMulOp.getRhs(), alignment)) {
      return true;
    }
  }

  return false;
}

OpFoldResult AlignOp::fold(FoldAdaptor operands) {
  // If aligning an already-aligned value then fold if this is provably a
  // no-op. We can check this for equality even with dynamic alignments.
  if (isAlignedTo(getValue(), getAlignment())) {
    return getValue();
  }

  // If values are static we can perform the alignment here.
  APInt staticValue;
  APInt staticAlignment;
  if (matchPattern(getValue(), m_ConstantInt(&staticValue)) &&
      matchPattern(getAlignment(), m_ConstantInt(&staticAlignment))) {
    return IntegerAttr::get(getResult().getType(),
                            align(staticValue.getZExtValue(), staticAlignment));
  }

  return {};
}

//===----------------------------------------------------------------------===//
// util.sizeof
//===----------------------------------------------------------------------===//

OpFoldResult SizeOfOp::fold(FoldAdaptor operands) {
  Type t = getSizedType();
  if (isa<IntegerType, FloatType, ComplexType>(t)) {
    return IntegerAttr::get(IndexType::get(getContext()),
                            getRoundedElementByteWidth(t));
  }
  return {};
}

//===----------------------------------------------------------------------===//
// util.switch
//===----------------------------------------------------------------------===//

OpFoldResult SwitchOp::fold(FoldAdaptor operands) {
  APInt indexValue;
  if (matchPattern(getIndex(), m_ConstantInt(&indexValue))) {
    // Index is constant and we can resolve immediately.
    int64_t index = indexValue.getSExtValue();
    if (index < 0 || index >= getValues().size()) {
      return getDefaultValue();
    }
    return getValues()[index];
  }

  bool allValuesMatch = true;
  for (auto value : getValues()) {
    if (value != getDefaultValue()) {
      allValuesMatch = false;
      break;
    }
  }
  if (allValuesMatch) {
    // All values (and the default) are the same so just return it regardless of
    // the provided index.
    return getDefaultValue();
  }

  return {};
}

//===----------------------------------------------------------------------===//
// util.scf.unreachable
//===----------------------------------------------------------------------===//

// Returns true if |op| is directly nested within an SCF region.
// These regions require an scf.yield terminator.
static bool inSCFRegion(Operation *op) {
  Block *block = op->getBlock();
  Region *region = block->getParent();
  Operation *parentOp = region ? region->getParentOp() : nullptr;
  return parentOp && isa<scf::SCFDialect>(parentOp->getDialect());
}

// Returns true if |op| is directly nested within an SCF region with a single
// block. These regions require an scf.yield terminator.
static bool inSingleBlockSCFRegion(Operation *op) {
  Block *block = op->getBlock();
  Region *region = block->getParent();
  Operation *parentOp = region ? region->getParentOp() : nullptr;
  return parentOp && isa<scf::SCFDialect>(parentOp->getDialect()) &&
         region->hasOneBlock();
}

// Converts util.scf.unreachable to util.unreachable when not in an SCF region.
// This arises during SCF->CFG lowering and we don't control the pass so need
// to clean up what it produces. It may also be introduced by SCF simplification
// patterns that are always applied.
struct ConvertSCFUnreachableToTerminatorOp
    : OpRewritePattern<SCFUnreachableOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(SCFUnreachableOp op,
                                PatternRewriter &rewriter) const override {
    // Only handle if the parent region is not an SCF operation.
    // SCF operations (even multi-block ones like scf.execute_region) require
    // scf.yield as their terminator and cannot use util.unreachable.
    if (inSCFRegion(op)) {
      return rewriter.notifyMatchFailure(op, "in scf region");
    }

    // Not in SCF region or in multi-block region: convert to terminator if at
    // end of block.
    Block *block = op->getBlock();
    if (&block->back() == op.getOperation()) {
      rewriter.replaceOpWithNewOp<IREE::Util::UnreachableOp>(
          op, op.getMessageAttr());
      return success();
    }

    // Since util.scf.unreachable marks unreachable code we can safely delete
    // all operations after it even if they have side effects as the code is
    // unreachable at runtime. If the op produces any results we need to replace
    // them with poison values in case they escape the block.
    SmallVector<Operation *> deadOps;
    for (Operation *nextOp = op->getNextNode(); nextOp;
         nextOp = nextOp->getNextNode()) {
      deadOps.push_back(nextOp);
      rewriter.replaceAllOpUsesWith(
          nextOp, IREE::Util::SCFUnreachableOp::createPoisonValues(
                      rewriter, nextOp->getLoc(), nextOp->getResultTypes()));
    }
    for (auto *opToErase : deadOps) {
      rewriter.eraseOp(opToErase);
    }

    // Convert to terminator.
    rewriter.replaceOpWithNewOp<IREE::Util::UnreachableOp>(op,
                                                           op.getMessageAttr());
    return success();
  }
};

// Pattern to handle util.scf.unreachable inside single-block SCF regions by
// erasing subsequent operations and creating poison values.
struct SimplifySCFUnreachableInSCFRegionOp
    : OpRewritePattern<SCFUnreachableOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(SCFUnreachableOp op,
                                PatternRewriter &rewriter) const override {
    // Only handle if the parent region is in an SCF operation.
    // Multi-block SCF regions (like scf.execute_region with CFG) still require
    // scf.yield for any terminator that is return-like, so we can't use
    // util.unreachable there.
    if (!inSCFRegion(op)) {
      return rewriter.notifyMatchFailure(op, "not in scf region");
    }

    // We replace each yielded value with a poison to break the use-def chain
    // from the producers we are removing. This is only required if they aren't
    // already poisons.
    bool didChangeYield = false;
    if (auto yieldOp = dyn_cast_if_present<scf::YieldOp>(
            op->getBlock()->getTerminator())) {
      if (!llvm::all_of(yieldOp->getOperands(), [&](Value operand) {
            return matchPattern(operand, ub::m_Poison());
          })) {
        yieldOp->setOperands(IREE::Util::SCFUnreachableOp::createPoisonValues(
            rewriter, op.getLoc(), yieldOp.getOperandTypes()));
        didChangeYield = true;
      }
    }

    // Find all operations after the unreachable op in the same block, if any.
    // We need to remove them if they exist (except the terminator/poisons).
    SmallVector<Operation *> deadOps;
    for (Operation *nextOp = op->getNextNode();
         nextOp && !nextOp->hasTrait<OpTrait::IsTerminator>();
         nextOp = nextOp->getNextNode()) {
      if (!matchPattern(nextOp, ub::m_Poison())) {
        deadOps.push_back(nextOp);
      }
    }
    if (deadOps.empty()) {
      return didChangeYield ? success() : failure();
    }

    // Replace any results with poison values and erase non-terminator
    // operations.
    SmallVector<Value> poisonValues;
    for (auto *deadOp : llvm::reverse(deadOps)) {
      assert(deadOp->use_empty() && "should have dropped uses");
      rewriter.eraseOp(deadOp);
    }

    return success();
  }
};

void SCFUnreachableOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                   MLIRContext *context) {
  results.add<ConvertSCFUnreachableToTerminatorOp>(context);
  results.add<SimplifySCFUnreachableInSCFRegionOp>(context);
}

//===----------------------------------------------------------------------===//
// Compiler hints
//===----------------------------------------------------------------------===//

namespace {

struct ExpandUnfoldableConstantOp : OpRewritePattern<UnfoldableConstantOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(UnfoldableConstantOp op,
                                PatternRewriter &rewriter) const override {
    auto stdConst = arith::ConstantOp::create(rewriter, op.getLoc(),
                                              cast<TypedAttr>(op.getValue()));
    rewriter.replaceOpWithNewOp<OptimizationBarrierOp>(op,
                                                       stdConst.getResult());
    return success();
  }
};

} // namespace

void UnfoldableConstantOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.insert<ExpandUnfoldableConstantOp>(context);
}

//===----------------------------------------------------------------------===//
// Globals
//===----------------------------------------------------------------------===//

namespace {

// Deletes empty vm.initializer ops.
struct DropEmptyInitializerOp : OpRewritePattern<InitializerOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(InitializerOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getBody().getBlocks().size() != 1) {
      return failure();
    }
    auto &block = op.getBody().front();
    // Empty block or block with only a ReturnLike terminator.
    if (block.empty() || (block.getOperations().size() == 1 &&
                          block.front().hasTrait<OpTrait::ReturnLike>())) {
      rewriter.eraseOp(op);
      return success();
    }
    return failure();
  }
};

} // namespace

void InitializerOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                MLIRContext *context) {
  results.insert<DropEmptyInitializerOp>(context);
}

void GlobalOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                           MLIRContext *context) {}

namespace {

/// Turns util.global.address -> util.global.load.indirect into a direct load.
template <typename IndirectOpT, typename DirectOpT>
struct PropagateGlobalLoadAddress : OpRewritePattern<IndirectOpT> {
  using OpRewritePattern<IndirectOpT>::OpRewritePattern;
  LogicalResult matchAndRewrite(IndirectOpT op,
                                PatternRewriter &rewriter) const override {
    if (auto addressOp = dyn_cast_if_present<GlobalAddressOpInterface>(
            op.getGlobal().getDefiningOp())) {
      rewriter.replaceOpWithNewOp<DirectOpT>(
          op, op.getResult().getType(), addressOp.getGlobalAttr(),
          addressOp.isGlobalImmutable() ? rewriter.getUnitAttr() : UnitAttr{});
      return success();
    }
    return failure();
  }
};

} // namespace

void GlobalLoadIndirectOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.insert<PropagateGlobalLoadAddress<IREE::Util::GlobalLoadIndirectOp,
                                            IREE::Util::GlobalLoadOp>>(context);
}

namespace {

/// Erases util.global.store ops that are no-ops.
/// This can happen if there was a global load, some DCE'd usage, and a
/// store back to the same global: we want to be able to elide the entire load
/// and store.
struct EraseUnusedGlobalStoreOp : OpRewritePattern<GlobalStoreOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(GlobalStoreOp op,
                                PatternRewriter &rewriter) const override {
    if (auto loadOp = dyn_cast_if_present<GlobalLoadOpInterface>(
            op.getValue().getDefiningOp())) {
      if (loadOp.getGlobalName() == op.getGlobal()) {
        rewriter.eraseOp(op);
        return success();
      }
    }
    return failure();
  }
};

} // namespace

void GlobalStoreOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                MLIRContext *context) {
  results.insert<EraseUnusedGlobalStoreOp>(context);
}

namespace {

/// Turns util.global.address -> util.global.store.indirect into a direct store.
class PropagateGlobalStoreAddress
    : public OpRewritePattern<GlobalStoreIndirectOp> {
  using Base::Base;

public:
  LogicalResult matchAndRewrite(GlobalStoreIndirectOp op,
                                PatternRewriter &rewriter) const override {
    if (auto addressOp = dyn_cast_if_present<GlobalAddressOpInterface>(
            op.getGlobal().getDefiningOp())) {
      rewriter.replaceOpWithNewOp<GlobalStoreOp>(op, op.getValue(),
                                                 addressOp.getGlobalAttr());
      return success();
    }
    return failure();
  }
};

} // namespace

void GlobalStoreIndirectOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.insert<PropagateGlobalStoreAddress>(context);
}

//===----------------------------------------------------------------------===//
// util.buffer.alloc
//===----------------------------------------------------------------------===//

void BufferAllocOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                MLIRContext *context) {
  // TODO(benvanik): elide if only users are writes and dealloc.
}

//===----------------------------------------------------------------------===//
// util.buffer.subspan
//===----------------------------------------------------------------------===//

OpFoldResult BufferSubspanOp::fold(FoldAdaptor operands) {
  if (getSourceSize() == getResultSize()) {
    // Entire range is covered; return it all.
    return getSource();
  }
  return {};
}

namespace {

// Folds subspan -> subspan to point at the original source buffer with an
// updated range.
struct FoldBufferSubspanOps : OpRewritePattern<BufferSubspanOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(BufferSubspanOp op,
                                PatternRewriter &rewriter) const override {
    auto parentOp = BufferSubspanOp::findSubspanOp(op.getSource());
    if (!parentOp) {
      return failure();
    }
    auto fusedLoc = rewriter.getFusedLoc({parentOp.getLoc(), op.getLoc()});
    auto newOffset = rewriter.createOrFold<arith::AddIOp>(
        fusedLoc, parentOp.getSourceOffset(), op.getSourceOffset());
    auto newOp = BufferSubspanOp::create(
        rewriter, fusedLoc, parentOp.getSource(), parentOp.getSourceSize(),
        newOffset, op.getResultSize());
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

// Folds subspan ranges into consumer ranges.
//
// Example:
//  %0 = util.buffer.subspan %src[%subspan_offset] ... -> {%subspan_length}
//  %1 = util.buffer.subspan %dst[%subspan_offset] ... -> {%subspan_length}
//  util.buffer.copy %0[%offset], %1[%offset], %length
// ->
//  %new_offset = arith.addi %offset, %subspan_offset
//  util.buffer.copy %src[%new_offset], %dst[%new_offset], %subspan_length
struct FoldBufferSubspanOpsIntoConsumers : OpRewritePattern<BufferSubspanOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(BufferSubspanOp op,
                                PatternRewriter &rewriter) const override {
    bool didUpdateAny = false;
    for (auto &use : llvm::make_early_inc_range(op.getResult().getUses())) {
      auto subrangeOp =
          dyn_cast<IREE::Util::SubrangeOperandOpInterface>(use.getOwner());
      if (!subrangeOp) {
        continue;
      }
      didUpdateAny = true;
      rewriter.setInsertionPoint(subrangeOp);
      auto oldRange = subrangeOp.getSubrangeOperand(use.getOperandNumber());
      auto fusedLoc =
          rewriter.getFusedLoc({op.getLoc(), use.getOwner()->getLoc()});
      auto newOffset = rewriter.createOrFold<arith::AddIOp>(
          fusedLoc, op.getSourceOffset(), oldRange.offset);
      auto newRange = SubrangeOperand{op.getSource(), op.getSourceSize(),
                                      newOffset, oldRange.length};
      rewriter.modifyOpInPlace(subrangeOp, [&]() {
        subrangeOp.setSubrangeOperand(use.getOperandNumber(), newRange);
      });
    }
    return success(didUpdateAny);
  }
};

// Turns selects of subspans of a buffer into selects of the offset.
// This only works if the subspan sizes match.
//
// Example:
//  %subspan0 = util.buffer.subspan %src[%offset0]
//  %subspan1 = util.buffer.subspan %src[%offset1]
//  %subspan = select %cond, %subspan0, %subspan1 : !util.buffer
// ->
//  %offset = select %cond, %offset0, %offset1 : index
//  %subspan = util.buffer.subspan %src[%offset]
struct SinkSubspanAcrossSelectOps : OpRewritePattern<mlir::arith::SelectOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(mlir::arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<IREE::Util::BufferType>(op.getType())) {
      return failure();
    }
    auto trueSubspan = dyn_cast_if_present<IREE::Util::BufferSubspanOp>(
        op.getTrueValue().getDefiningOp());
    auto falseSubspan = dyn_cast_if_present<IREE::Util::BufferSubspanOp>(
        op.getFalseValue().getDefiningOp());
    if (!trueSubspan || !falseSubspan) {
      return failure();
    }
    if (trueSubspan.getSource() != falseSubspan.getSource() ||
        trueSubspan.getResultSize() != falseSubspan.getResultSize()) {
      return failure();
    }
    auto offsetSelectOp = mlir::arith::SelectOp::create(
        rewriter, op.getLoc(), op.getCondition(), trueSubspan.getSourceOffset(),
        falseSubspan.getSourceOffset());
    rewriter.replaceOpWithNewOp<IREE::Util::BufferSubspanOp>(
        op, op.getResult().getType(), trueSubspan.getSource(),
        trueSubspan.getSourceSize(), offsetSelectOp.getResult(),
        trueSubspan.getResultSize());
    return success();
  }
};

} // namespace

void BufferSubspanOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                  MLIRContext *context) {
  results.insert<FoldBufferSubspanOps>(context);
  results.insert<FoldBufferSubspanOpsIntoConsumers>(context);
  results.insert<SinkSubspanAcrossSelectOps>(context);
}

//===----------------------------------------------------------------------===//
// util.buffer.size
//===----------------------------------------------------------------------===//

OpFoldResult BufferSizeOp::fold(FoldAdaptor operands) {
  // Try to find the size in the use-def chain.
  // If it's out of the local scope we'll need IPO to help out.
  // During A->B->C dialect conversion, the type may not be legal so be
  // defensive.
  auto operand = getOperand();
  if (auto sizeAwareType =
          dyn_cast<IREE::Util::SizeAwareTypeInterface>(operand.getType())) {
    Operation *op = this->getOperation();
    if (auto sizeValue = sizeAwareType.findSizeValue(operand, op->getBlock(),
                                                     Block::iterator(op))) {
      return sizeValue;
    }
  }

  // If the source is a constant then we can calculate that immediately.
  if (auto constantOp = dyn_cast_if_present<IREE::Util::BufferConstantOp>(
          operand.getDefiningOp())) {
    if (auto storageAttr = dyn_cast_if_present<IREE::Util::SizedStorageAttr>(
            constantOp.getValue())) {
      return IntegerAttr::get(IndexType::get(storageAttr.getContext()),
                              storageAttr.getStorageSize());
    }
  }

  return {};
}

namespace {

// Propagates buffer sizes through select ops by selecting on the sizes of the
// select operands.
//
// Example:
//  %a = util.buffer... : !util.buffer{%a_sz}
//  %b = util.buffer... : !util.buffer{%b_sz}
//  %c = select %cond, %a, %b : !util.buffer
//  %c_sz = util.buffer.size %c : !util.buffer
// ->
//  %c = select %cond, %a, %b : !util.buffer
//  %c_sz = select %cond, %a_sz, %b_sz : index
struct SelectBufferSizeOp : OpRewritePattern<BufferSizeOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(BufferSizeOp op,
                                PatternRewriter &rewriter) const override {
    auto selectOp = op.getOperand().getDefiningOp<mlir::arith::SelectOp>();
    if (!selectOp) {
      return failure();
    }
    auto trueSize = rewriter.createOrFold<IREE::Util::BufferSizeOp>(
        op.getLoc(), selectOp.getTrueValue());
    auto falseSize = rewriter.createOrFold<IREE::Util::BufferSizeOp>(
        op.getLoc(), selectOp.getFalseValue());
    rewriter.replaceOpWithNewOp<mlir::arith::SelectOp>(
        op, selectOp.getCondition(), trueSize, falseSize);
    return success();
  }
};

} // namespace

void BufferSizeOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                               MLIRContext *context) {
  results.insert<SelectBufferSizeOp>(context);
}

//===----------------------------------------------------------------------===//
// util.buffer.storage
//===----------------------------------------------------------------------===//

namespace {

// Folds subspan ranges into storage ranges.
//
// Example:
//  %0 = util.buffer.subspan %src[%subspan_offset] ... -> {%subspan_length}
//  %storage, %offset = util.buffer.storage %0
// ->
//  %storage, %raw_offset = util.buffer.storage %src
//  %offset = arith.addi %raw_offset, %subspan_offset
struct FoldSubspansIntoStorageOp : OpRewritePattern<BufferStorageOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(BufferStorageOp op,
                                PatternRewriter &rewriter) const override {
    auto subspanOp = BufferSubspanOp::findSubspanOp(op.getOperand());
    if (!subspanOp) {
      return failure();
    }
    auto fusedLoc = rewriter.getFusedLoc({subspanOp.getLoc(), op.getLoc()});
    rewriter.setInsertionPointAfter(op);
    auto newOffset = rewriter.createOrFold<arith::AddIOp>(
        fusedLoc, subspanOp.getSourceOffset(), op.getOffset());
    rewriter.modifyOpInPlace(op, [&]() {
      op.getOperandMutable().assign(subspanOp.getSource());
      op.getOperandSizeMutable().assign(subspanOp.getSourceSize());
      SmallPtrSet<Operation *, 2> exceptions;
      exceptions.insert(op);
      if (auto newOffsetOp = newOffset.getDefiningOp()) {
        exceptions.insert(newOffsetOp);
      }
      op.getOffset().replaceAllUsesExcept(newOffset, exceptions);
    });
    return success();
  }
};

} // namespace

void BufferStorageOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                  MLIRContext *context) {
  results.insert<FoldSubspansIntoStorageOp>(context);
}

//===----------------------------------------------------------------------===//
// util.buffer.load
//===----------------------------------------------------------------------===//

OpFoldResult BufferLoadOp::fold(FoldAdaptor operands) {
  // TODO(benvanik): if source is a constant then perform the load.
  return {};
}

//===----------------------------------------------------------------------===//
// String formatting helpers (mirrored from UtilOps.cpp for fold/canonicalize)
//===----------------------------------------------------------------------===//

namespace {

struct FormatSegment {
  enum Kind { Literal, Arg };
  Kind kind;
  std::string literal;
  unsigned argIndex;
};

} // namespace

static FailureOr<SmallVector<FormatSegment>>
parseFormatString(StringRef format, unsigned argCount) {
  SmallVector<FormatSegment> segments;
  bool hasSequential = false;
  bool hasExplicit = false;
  unsigned nextSequentialIndex = 0;
  unsigned maxArgIndex = 0;
  bool hasAnyArg = false;

  std::string currentLiteral;
  size_t i = 0;
  while (i < format.size()) {
    char c = format[i];
    if (c == '{') {
      if (i + 1 < format.size() && format[i + 1] == '{') {
        currentLiteral += '{';
        i += 2;
        continue;
      }
      if (!currentLiteral.empty()) {
        segments.push_back({FormatSegment::Literal, currentLiteral, 0});
        currentLiteral.clear();
      }
      size_t closePosition = format.find('}', i + 1);
      if (closePosition == StringRef::npos) {
        return failure();
      }
      StringRef content = format.slice(i + 1, closePosition);
      if (content.empty()) {
        hasSequential = true;
        hasAnyArg = true;
        if (nextSequentialIndex > 0) {
          maxArgIndex = std::max(maxArgIndex, nextSequentialIndex);
        }
        segments.push_back({FormatSegment::Arg, {}, nextSequentialIndex});
        ++nextSequentialIndex;
      } else {
        unsigned index;
        if (content.getAsInteger(10, index)) {
          return failure();
        }
        hasExplicit = true;
        hasAnyArg = true;
        maxArgIndex = std::max(maxArgIndex, index);
        segments.push_back({FormatSegment::Arg, {}, index});
      }
      i = closePosition + 1;
    } else if (c == '}') {
      if (i + 1 < format.size() && format[i + 1] == '}') {
        currentLiteral += '}';
        i += 2;
        continue;
      }
      return failure();
    } else {
      currentLiteral += c;
      ++i;
    }
  }
  if (!currentLiteral.empty()) {
    segments.push_back({FormatSegment::Literal, currentLiteral, 0});
  }

  if (hasSequential && hasExplicit) {
    return failure();
  }

  // Compute in 64-bit: an explicit placeholder can be as large as UINT_MAX, so
  // `maxArgIndex + 1` would wrap to 0 in 32-bit and spuriously match an empty
  // argument list, letting an out-of-range placeholder through to the indexing
  // below.
  uint64_t expectedArgCount =
      hasAnyArg ? (hasExplicit ? (static_cast<uint64_t>(maxArgIndex) + 1)
                               : nextSequentialIndex)
                : 0;
  if (expectedArgCount != argCount) {
    return failure();
  }

  return segments;
}

//===----------------------------------------------------------------------===//
// util.string.format
//===----------------------------------------------------------------------===//

OpFoldResult StringFormatOp::fold(FoldAdaptor operands) {
  // Fold when all arguments are constant: evaluate the format string and
  // return a StringAttr (materialized as util.buffer.constant).
  SmallVector<std::string> argStrings;
  for (auto [index, arg] : llvm::enumerate(getArgs())) {
    if (isa<IREE::Util::BufferType>(arg.getType())) {
      // Buffer arg: look through to a buffer constant with a string value.
      auto definingOp = arg.getDefiningOp<IREE::Util::BufferConstantOp>();
      if (!definingOp) {
        return {};
      }
      auto stringAttr = dyn_cast<StringAttr>(definingOp.getValue());
      if (!stringAttr) {
        return {};
      }
      argStrings.push_back(stringAttr.getValue().str());
    } else {
      // Integer arg: check the fold adaptor for a constant attribute.
      auto constantAttr =
          dyn_cast_or_null<IntegerAttr>(operands.getArgs()[index]);
      if (!constantAttr) {
        return {};
      }
      argStrings.push_back(
          std::to_string(constantAttr.getValue().getZExtValue()));
    }
  }

  // All args are constant. Parse and evaluate.
  auto segmentsOr = parseFormatString(getFormat(), getArgs().size());
  if (failed(segmentsOr)) {
    return {};
  }

  std::string result;
  for (const auto &segment : *segmentsOr) {
    if (segment.kind == FormatSegment::Literal) {
      result += segment.literal;
    } else {
      result += argStrings[segment.argIndex];
    }
  }

  return StringAttr::get(getContext(), result);
}

namespace {

// Partially folds constant arguments into the format string literal segments.
// When all arguments are constant, replaces the op with a buffer constant.
// When some arguments are constant, merges them into the format string and
// produces a new format op with fewer arguments.
struct PartialFoldStringFormat : OpRewritePattern<StringFormatOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(StringFormatOp op,
                                PatternRewriter &rewriter) const override {
    auto segmentsOr = parseFormatString(op.getFormat(), op.getArgs().size());
    if (failed(segmentsOr)) {
      return failure();
    }
    auto &segments = *segmentsOr;

    // Determine which arguments are constant.
    SmallVector<std::optional<std::string>> constantArgValues(
        op.getArgs().size());
    bool anyConstant = false;
    for (auto [index, arg] : llvm::enumerate(op.getArgs())) {
      if (isa<IREE::Util::BufferType>(arg.getType())) {
        auto definingOp = arg.getDefiningOp<BufferConstantOp>();
        if (definingOp) {
          if (auto stringAttr = dyn_cast<StringAttr>(definingOp.getValue())) {
            constantArgValues[index] = stringAttr.getValue().str();
            anyConstant = true;
          }
        }
      } else {
        APInt value;
        if (matchPattern(arg, m_ConstantInt(&value))) {
          constantArgValues[index] = std::to_string(value.getZExtValue());
          anyConstant = true;
        }
      }
    }
    if (!anyConstant) {
      return failure();
    }

    // Check if ALL arguments are constant.
    bool allConstant = llvm::all_of(
        constantArgValues, [](const auto &v) { return v.has_value(); });

    if (allConstant) {
      // Evaluate fully and replace with a buffer constant.
      std::string result;
      for (const auto &segment : segments) {
        if (segment.kind == FormatSegment::Literal) {
          result += segment.literal;
        } else {
          result += *constantArgValues[segment.argIndex];
        }
      }
      rewriter.replaceOpWithNewOp<BufferConstantOp>(
          op, StringAttr::get(op.getContext(), result));
      return success();
    }

    // Partial fold: inline constant args as literal text, keep dynamic args.
    // First, build segments with constant args replaced by literals.
    SmallVector<FormatSegment> newSegments;
    for (const auto &segment : segments) {
      if (segment.kind == FormatSegment::Arg &&
          constantArgValues[segment.argIndex].has_value()) {
        newSegments.push_back(
            {FormatSegment::Literal, *constantArgValues[segment.argIndex], 0});
      } else {
        newSegments.push_back(segment);
      }
    }

    // Merge adjacent literal segments.
    SmallVector<FormatSegment> mergedSegments;
    for (const auto &segment : newSegments) {
      if (!mergedSegments.empty() &&
          mergedSegments.back().kind == FormatSegment::Literal &&
          segment.kind == FormatSegment::Literal) {
        mergedSegments.back().literal += segment.literal;
      } else {
        mergedSegments.push_back(segment);
      }
    }

    // Rebuild format string and args. Use sequential {} placeholders; each
    // arg reference pushes the corresponding SSA value into the new arg list
    // (duplicating if referenced multiple times, which is valid).
    std::string newFormat;
    SmallVector<Value> newArgs;
    for (const auto &segment : mergedSegments) {
      if (segment.kind == FormatSegment::Literal) {
        for (char c : segment.literal) {
          if (c == '{') {
            newFormat += "{{";
          } else if (c == '}') {
            newFormat += "}}";
          } else {
            newFormat += c;
          }
        }
      } else {
        newFormat += "{}";
        newArgs.push_back(op.getArgs()[segment.argIndex]);
      }
    }

    rewriter.replaceOpWithNewOp<StringFormatOp>(
        op, op.getResult().getType(), rewriter.getStringAttr(newFormat),
        newArgs);
    return success();
  }
};

// Eliminates identity format operations: util.string.format "{}"(%buf) -> %buf.
// When the format string contains only a single placeholder with no surrounding
// text and the argument is a buffer, the format is a no-op.
struct EliminateIdentityFormat : OpRewritePattern<StringFormatOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(StringFormatOp op,
                                PatternRewriter &rewriter) const override {
    // Only match single-argument formats.
    if (op.getArgs().size() != 1) {
      return failure();
    }

    // Parse the format string.
    auto segmentsOr = parseFormatString(op.getFormat(), op.getArgs().size());
    if (failed(segmentsOr)) {
      return failure();
    }
    auto &segments = *segmentsOr;

    // Check if format is exactly "{}": single arg segment, no literal segments
    // (or only empty literals).
    bool hasNonEmptyLiteral = false;
    bool hasArgSegment = false;
    for (const auto &segment : segments) {
      if (segment.kind == FormatSegment::Literal) {
        if (!segment.literal.empty()) {
          hasNonEmptyLiteral = true;
          break;
        }
      } else {
        hasArgSegment = true;
      }
    }

    if (hasNonEmptyLiteral || !hasArgSegment) {
      return failure();
    }

    // Only applies to buffer arguments (identity for buffer pass-through).
    Value arg = op.getArgs()[0];
    if (!isa<IREE::Util::BufferType>(arg.getType())) {
      return failure();
    }

    // Replace with the buffer argument directly.
    rewriter.replaceOp(op, arg);
    return success();
  }
};

// Simplifies single-integer-argument format to itoa:
// util.string.format "{}"(%num) -> util.string.itoa %num.
// More direct and itoa is simpler than format.
struct SimplifySingleIntFormatToItoa : OpRewritePattern<StringFormatOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(StringFormatOp op,
                                PatternRewriter &rewriter) const override {
    // Only match single-argument formats.
    if (op.getArgs().size() != 1) {
      return failure();
    }

    // Parse the format string.
    auto segmentsOr = parseFormatString(op.getFormat(), op.getArgs().size());
    if (failed(segmentsOr)) {
      return failure();
    }
    auto &segments = *segmentsOr;

    // Check if format is exactly "{}": single arg segment, no literal segments.
    bool hasNonEmptyLiteral = false;
    bool hasArgSegment = false;
    for (const auto &segment : segments) {
      if (segment.kind == FormatSegment::Literal) {
        if (!segment.literal.empty()) {
          hasNonEmptyLiteral = true;
          break;
        }
      } else {
        hasArgSegment = true;
      }
    }

    if (hasNonEmptyLiteral || !hasArgSegment) {
      return failure();
    }

    // Only applies to integer arguments.
    Value arg = op.getArgs()[0];
    if (isa<IREE::Util::BufferType>(arg.getType())) {
      return failure();
    }

    // Replace with itoa.
    rewriter.replaceOpWithNewOp<StringItoaOp>(op, op.getResult().getType(),
                                              arg);
    return success();
  }
};

// Normalizes ordinals in format strings to sequential placeholders.
// This handles explicit ordinals ("{0} {1}"), out-of-order ("{1} {0}"), and
// duplicates ("{0} {0}") even when all arguments are dynamic (which means
// PartialFoldStringFormat won't trigger).
struct NormalizeFormatOrdinals : OpRewritePattern<StringFormatOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(StringFormatOp op,
                                PatternRewriter &rewriter) const override {
    auto segmentsOr = parseFormatString(op.getFormat(), op.getArgs().size());
    if (failed(segmentsOr)) {
      return failure();
    }
    auto &segments = *segmentsOr;

    // Check if the format string uses sequential implicit "{}" placeholders
    // already. If so, no normalization needed.
    std::string currentFormat = op.getFormat().str();
    bool needsNormalization = false;

    // Simple heuristic: if we see any digits after '{', we have explicit
    // ordinals.
    for (size_t i = 0; i < currentFormat.size(); ++i) {
      if (currentFormat[i] == '{' && i + 1 < currentFormat.size() &&
          currentFormat[i + 1] != '{' && currentFormat[i + 1] != '}') {
        // Check if next char is a digit
        if (std::isdigit(currentFormat[i + 1])) {
          needsNormalization = true;
          break;
        }
      }
    }

    if (!needsNormalization) {
      return failure();
    }

    // Rebuild format string with sequential "{}" and reorder args.
    std::string newFormat;
    SmallVector<Value> newArgs;
    for (const auto &segment : segments) {
      if (segment.kind == FormatSegment::Literal) {
        for (char c : segment.literal) {
          if (c == '{') {
            newFormat += "{{";
          } else if (c == '}') {
            newFormat += "}}";
          } else {
            newFormat += c;
          }
        }
      } else {
        newFormat += "{}";
        newArgs.push_back(op.getArgs()[segment.argIndex]);
      }
    }

    rewriter.replaceOpWithNewOp<StringFormatOp>(
        op, op.getResult().getType(), rewriter.getStringAttr(newFormat),
        newArgs);
    return success();
  }
};

} // namespace

void StringFormatOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                 MLIRContext *context) {
  results.insert<PartialFoldStringFormat, EliminateIdentityFormat,
                 SimplifySingleIntFormatToItoa, NormalizeFormatOrdinals>(
      context);
}

//===----------------------------------------------------------------------===//
// util.string.itoa
//===----------------------------------------------------------------------===//

OpFoldResult StringItoaOp::fold(FoldAdaptor operands) {
  auto constantAttr = dyn_cast_or_null<IntegerAttr>(operands.getValue());
  if (!constantAttr) {
    return {};
  }
  uint64_t value = constantAttr.getValue().getZExtValue();
  return StringAttr::get(getContext(), std::to_string(value));
}

namespace {

// Folds itoa through zero-extending casts (extui, index_cast to wider type).
// Since itoa produces unsigned decimal representation, zero-extension doesn't
// change the string output, so we can fold through the cast.
struct FoldItoaThroughZeroExtend : OpRewritePattern<StringItoaOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(StringItoaOp op,
                                PatternRewriter &rewriter) const override {
    Value value = op.getValue();

    // Look through arith.extui (zero-extend).
    if (auto extui = value.getDefiningOp<mlir::arith::ExtUIOp>()) {
      // If the input is constant, fold completely.
      APInt constantValue;
      if (matchPattern(extui.getIn(), m_ConstantInt(&constantValue))) {
        rewriter.replaceOpWithNewOp<BufferConstantOp>(
            op, StringAttr::get(op.getContext(),
                                std::to_string(constantValue.getZExtValue())));
        return success();
      }
      // Otherwise, apply itoa to the narrow value directly.
      rewriter.replaceOpWithNewOp<StringItoaOp>(op, op.getResult().getType(),
                                                extui.getIn());
      return success();
    }

    // Look through arith.index_cast when the source is constant.
    // We can only fold if the input is constant because index_cast could be
    // widening or narrowing, and we don't know the bit width at compile time.
    if (auto indexCast = value.getDefiningOp<mlir::arith::IndexCastOp>()) {
      APInt constantValue;
      if (matchPattern(indexCast.getIn(), m_ConstantInt(&constantValue))) {
        rewriter.replaceOpWithNewOp<BufferConstantOp>(
            op, StringAttr::get(op.getContext(),
                                std::to_string(constantValue.getZExtValue())));
        return success();
      }
    }

    return failure();
  }
};

} // namespace

void StringItoaOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                               MLIRContext *context) {
  results.insert<FoldItoaThroughZeroExtend>(context);
}

} // namespace mlir::iree_compiler::IREE::Util
