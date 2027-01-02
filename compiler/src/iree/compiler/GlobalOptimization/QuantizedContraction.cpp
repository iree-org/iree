// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/GlobalOptimization/QuantizedContraction.h"

#include "iree/compiler/GlobalOptimization/QuantizationUtils.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"

namespace mlir::iree_compiler::GlobalOptimization::detail {

std::optional<QuantizedOperandRanges>
getOperandRanges(DequantizeAffineOp dequantize) {
  unsigned bitWidth =
      cast<IntegerType>(dequantize.getInputType().getElementType()).getWidth();
  std::optional<QuantMinMax> quantMinMax;
  if (auto quantMin = dequantize.getQuantMin()) {
    quantMinMax = QuantMinMax{*quantMin, *dequantize.getQuantMax()};
  }
  return getQuantizedOperandRanges(bitWidth, dequantize.getInputUnsigned(),
                                   quantMinMax, dequantize.isSymmetric());
}

/// Matches exactly two scalar operations: input multiplication and accumulator
/// addition, in either operand order. Casts and other intervening operations
/// prevent matching.
static bool hasPlainFloatMulAddBody(linalg::LinalgOp op) {
  Block *body = op.getBlock();
  if (body->getNumArguments() != 3 || body->getOperations().size() != 3) {
    return false;
  }
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1) {
    return false;
  }
  auto addition = yield.getValues()[0].getDefiningOp<arith::AddFOp>();
  if (!addition) {
    return false;
  }
  Value accumulator = body->getArgument(2);
  Value product;
  if (addition.getLhs() == accumulator) {
    product = addition.getRhs();
  } else if (addition.getRhs() == accumulator) {
    product = addition.getLhs();
  } else {
    return false;
  }
  auto multiplication = product.getDefiningOp<arith::MulFOp>();
  if (!multiplication) {
    return false;
  }
  Value lhs = body->getArgument(0);
  Value rhs = body->getArgument(1);
  return (multiplication.getLhs() == lhs && multiplication.getRhs() == rhs) ||
         (multiplication.getLhs() == rhs && multiplication.getRhs() == lhs);
}

/// Rebase dequantization indexing maps onto the original contraction's
/// iteration space. The inverse output map maps dequantized data space back to
/// the dequantization iteration space, accounting for folded permutations.
static QuantizedOperand getQuantizedOperand(DequantizeAffineOp dequantize,
                                            AffineMap operandMap) {
  AffineMap toDequantizeIteration =
      inversePermutation(dequantize.getOutputMap()).compose(operandMap);
  return {dequantize, dequantize.getInputMap().compose(toDequantizeIteration),
          dequantize.getScaleMap().compose(toDequantizeIteration),
          dequantize.isSymmetric()
              ? AffineMap()
              : dequantize.getZeroPointMap().compose(toDequantizeIteration)};
}

/// Returns the IntegerOutput that is the only use of `result`, if any.
static std::optional<IntegerOutput> getIntegerOutput(Value result) {
  IntegerOutput match;
  while (result.hasOneUse()) {
    Operation *user = *result.getUsers().begin();
    if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(user)) {
      break;
    }
    match.reshapes.push_back(user);
    result = user->getResult(0);
  }
  if (!result.hasOneUse()) {
    return std::nullopt;
  }
  auto conversion = dyn_cast<linalg::GenericOp>(*result.getUsers().begin());
  if (!conversion || conversion.getNumDpsInputs() != 1 ||
      conversion.getNumDpsInits() != 1 ||
      !llvm::all_of(conversion.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); })) {
    return std::nullopt;
  }
  Block *body = conversion.getBody();
  auto fpToSI = dyn_cast<arith::FPToSIOp>(&body->front());
  if (!fpToSI || body->getOperations().size() != 2 ||
      !fpToSI.getType().isInteger(kAccumulatorWidth) ||
      fpToSI.getIn() != body->getArgument(0) ||
      body->getTerminator()->getOperand(0) != fpToSI.getResult()) {
    return std::nullopt;
  }
  // The integer result replaces the conversion, so it needs the same type.
  if (conversion.getResult(0).getType() !=
      cast<RankedTensorType>(result.getType()).clone(fpToSI.getType())) {
    return std::nullopt;
  }
  match.conversion = conversion;
  return match;
}

FailureOr<QuantizedContraction> getQuantizedContraction(linalg::LinalgOp op) {
  if (op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1 ||
      !op.hasPureTensorSemantics() || !hasPlainFloatMulAddBody(op)) {
    return failure();
  }
  auto fill = op.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
  if (!fill || !matchPattern(fill.getInputs()[0], m_AnyZeroFloat())) {
    return failure();
  }

  auto lhs = op.getDpsInputs()[0].getDefiningOp<DequantizeAffineOp>();
  auto rhs = op.getDpsInputs()[1].getDefiningOp<DequantizeAffineOp>();
  if (!lhs || !rhs) {
    return failure();
  }
  QuantizedContraction detail;
  detail.lhs = getQuantizedOperand(
      lhs, op.getMatchingIndexingMap(op.getDpsInputOperand(0)));
  detail.rhs = getQuantizedOperand(
      rhs, op.getMatchingIndexingMap(op.getDpsInputOperand(1)));

  detail.outputMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
  // The output map has to be a projected permutation for the epilogue to be
  // expressible over the output data space and remaining reduction dimensions.
  if (!detail.outputMap.isProjectedPermutation()) {
    return failure();
  }

  auto lhsRanges = getOperandRanges(lhs);
  auto rhsRanges = getOperandRanges(rhs);
  if (!lhsRanges || !rhsRanges) {
    return failure();
  }

  SmallVector<utils::IteratorType> iteratorTypes = op.getIteratorTypesArray();
  SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
  SmallVector<int64_t> integerReductionExtents;
  for (auto [dim, iteratorType] : llvm::enumerate(iteratorTypes)) {
    if (iteratorType != utils::IteratorType::reduction) {
      continue;
    }
    // Require each reduction dim to select elements from both inputs that
    // contribute to the same output element, as k does in
    // C[m, n] = sum_k A[m, k] * B[k, n]. Reject other reduction structures.
    if (detail.outputMap.isFunctionOfDim(dim) ||
        !detail.lhs.inputMap.isFunctionOfDim(dim) ||
        !detail.rhs.inputMap.isFunctionOfDim(dim)) {
      return failure();
    }
    // Integer reduction requires scales and zero points to be invariant along
    // this dim, so scales can be applied after summation and zero points can
    // be factored into the operand-sum corrections. For example:
    //   sum_k ((Aq[k] - zA) * sA) * ((Bq[k] - zB) * sB)
    //     = sA * sB * sum_k (Aq[k] - zA) * (Bq[k] - zB).
    // If a parameter varies, retain this dim as a parallel dim in the integer
    // contraction, then scale and reduce its partial results in the floating-
    // point epilogue. For block quantization, the block dim takes this path,
    // while reduction within each block can still use integer arithmetic.
    // Symmetric operands have no zero-point map to inspect.
    if (detail.lhs.scaleMap.isFunctionOfDim(dim) ||
        detail.rhs.scaleMap.isFunctionOfDim(dim) ||
        (detail.lhs.zeroPointMap &&
         detail.lhs.zeroPointMap.isFunctionOfDim(dim)) ||
        (detail.rhs.zeroPointMap &&
         detail.rhs.zeroPointMap.isFunctionOfDim(dim))) {
      detail.floatingReductionDims.push_back(dim);
      continue;
    }
    detail.integerReductionDims.push_back(dim);
    integerReductionExtents.push_back(loopRanges[dim]);
  }
  std::optional<int64_t> reductionExtent = getBoundedReductionExtent(
      integerReductionExtents, llvm::maxIntN(kAccumulatorWidth));
  if (!reductionExtent) {
    return failure();
  }
  detail.reductionExtent = *reductionExtent;

  // With unit scales and no floating-point reduction, the contraction equals
  // D - correction, so an i32 conversion of it can be replaced by that integer
  // result, skipping the rounding to the floating-point type (e.g. f32 above
  // 2^24).
  if (detail.floatingReductionDims.empty() &&
      matchPattern(lhs.getScale(), m_OneFloat()) &&
      matchPattern(rhs.getScale(), m_OneFloat())) {
    detail.integerOutput = getIntegerOutput(op->getResult(0));
  }

  if (!fitsAccumulator(detail, *lhsRanges, *rhsRanges)) {
    return failure();
  }
  return detail;
}

bool fitsAccumulator(const QuantizedContraction &contraction,
                     const QuantizedOperandRanges &lhs,
                     const QuantizedOperandRanges &rhs) {
  // Beyond the bound, the i32 intermediates may wrap. The integer result is
  // still exact modulo 2^32, so it is the exact result whenever that fits in
  // the i32 output. A floating-point epilogue would scale the wrapped value, so
  // it needs the bound.
  return contraction.integerOutput ||
         contraction.reductionExtent <= getMaxReductionExtent(lhs, rhs);
}

IntegerContractionMaps
getIntegerContractionMaps(linalg::LinalgOp op,
                          const QuantizedContraction &detail) {
  MLIRContext *context = op.getContext();
  SmallVector<AffineExpr> resultExprs(detail.outputMap.getResults());
  SmallVector<utils::IteratorType> iteratorTypes = op.getIteratorTypesArray();
  for (unsigned dim : detail.floatingReductionDims) {
    resultExprs.push_back(getAffineDimExpr(dim, context));
    iteratorTypes[dim] = utils::IteratorType::parallel;
  }
  AffineMap resultMap =
      AffineMap::get(detail.outputMap.getNumDims(), 0, resultExprs, context);
  return {{detail.lhs.inputMap, detail.rhs.inputMap, resultMap},
          std::move(iteratorTypes)};
}

AffineMap getExplicitExtentDimsMap(ArrayRef<AffineMap> maps) {
  unsigned rank = maps.front().getNumDims();
  llvm::SmallBitVector namedDims(rank);
  for (AffineMap map : maps) {
    for (AffineExpr expr : map.getResults()) {
      if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
        namedDims.set(dimExpr.getPosition());
      }
    }
  }

  return AffineMap::getMultiDimIdentityMap(rank, maps.front().getContext())
      .dropResults(namedDims);
}

} // namespace mlir::iree_compiler::GlobalOptimization::detail
