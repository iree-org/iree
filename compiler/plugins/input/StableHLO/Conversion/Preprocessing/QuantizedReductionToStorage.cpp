// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <optional>

#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOGeneralSelectAndScatter.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_QUANTIZEDREDUCTIONTOSTORAGEPASS
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h.inc"

namespace {

static Type getStorageType(Type type) {
  auto tensorType = cast<RankedTensorType>(type);
  if (auto quantType =
          dyn_cast<quant::UniformQuantizedType>(tensorType.getElementType())) {
    return tensorType.clone(quantType.getStorageType());
  }
  return type;
}

static Value bitcastToStorage(Value value, PatternRewriter &rewriter) {
  Type storageType = getStorageType(value.getType());
  if (storageType == value.getType()) {
    return value;
  }
  return mlir::stablehlo::BitcastConvertOp::create(rewriter, value.getLoc(),
                                                   storageType, value);
}

// Keep the written float sequence; merging the two quantization steps changes
// nearest-even rounding for some representable storage values.
struct RequantizePattern final
    : OpRewritePattern<mlir::stablehlo::UniformQuantizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::UniformQuantizeOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(op.getOperand().getType());
    if (!inputType) {
      return failure();
    }
    auto quantType = dyn_cast<quant::QuantizedType>(inputType.getElementType());
    if (!quantType) {
      return failure();
    }
    auto expressedType = inputType.clone(quantType.getExpressedType());
    Value dequantized = mlir::stablehlo::UniformDequantizeOp::create(
        rewriter, op.getLoc(), expressedType, op.getOperand());
    rewriter.replaceOpWithNewOp<mlir::stablehlo::UniformQuantizeOp>(
        op, op.getType(), dequantized);
    return success();
  }
};

// Collective reducers share one scalar signature across all result lanes;
// reduce/scatter reducers have a pair of scalar arguments for every lane.
struct QuantizedReductionLayout {
  unsigned numResults;
  unsigned reducerLanes;
  bool isScatter;
  bool isCollective;
};

static bool matchesReductionLane(Operation *op, Block &body,
                                 QuantizedReductionLayout layout,
                                 unsigned lane) {
  auto inputType = dyn_cast<RankedTensorType>(op->getOperand(lane).getType());
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(lane).getType());
  if (!inputType || !resultType) {
    return false;
  }
  if (!layout.isCollective) {
    unsigned pairedIndex = lane + layout.numResults + layout.isScatter;
    auto pairedType =
        dyn_cast<RankedTensorType>(op->getOperand(pairedIndex).getType());
    if (!pairedType ||
        pairedType.getElementType() != inputType.getElementType()) {
      return false;
    }
  }
  bool inputQuantized = isa<quant::QuantizedType>(inputType.getElementType());
  bool resultQuantized = isa<quant::QuantizedType>(resultType.getElementType());
  if (inputQuantized != resultQuantized ||
      (inputQuantized &&
       (!isa<quant::UniformQuantizedType>(inputType.getElementType()) ||
        !isa<quant::UniformQuantizedType>(resultType.getElementType())))) {
    return false;
  }
  unsigned reducerLane = layout.isCollective ? 0 : lane;
  auto returnOp = cast<mlir::stablehlo::ReturnOp>(body.getTerminator());
  if (returnOp.getOperand(reducerLane).getType() !=
      body.getArgument(reducerLane).getType()) {
    return false;
  }
  for (unsigned argIndex : {reducerLane, reducerLane + layout.reducerLanes}) {
    auto argType =
        dyn_cast<RankedTensorType>(body.getArgument(argIndex).getType());
    if (!argType || argType.getRank() != 0 ||
        argType.getElementType() != resultType.getElementType()) {
      return false;
    }
  }
  return true;
}

// Matches the complete storage-boundary contract without changing the IR.
static std::optional<QuantizedReductionLayout>
matchQuantizedReduction(Operation *op) {
  bool isScatter = isa<mlir::stablehlo::ScatterOp>(op);
  bool isCollective =
      isa<mlir::stablehlo::AllReduceOp, mlir::stablehlo::ReduceScatterOp>(op);
  if (!isScatter && !isCollective && !isa<mlir::stablehlo::ReduceOp>(op)) {
    return std::nullopt;
  }
  unsigned numResults = op->getNumResults();
  unsigned numOperands = isCollective ? numResults : 2 * numResults + isScatter;
  if (!numResults || op->getNumOperands() != numOperands ||
      !op->getRegion(0).hasOneBlock()) {
    return std::nullopt;
  }
  Block &body = op->getRegion(0).front();
  auto returnOp = dyn_cast<mlir::stablehlo::ReturnOp>(body.getTerminator());
  unsigned reducerLanes = isCollective ? 1 : numResults;
  if (body.getNumArguments() != 2 * reducerLanes || !returnOp ||
      returnOp.getNumOperands() != reducerLanes) {
    return std::nullopt;
  }
  QuantizedReductionLayout layout{numResults, reducerLanes, isScatter,
                                  isCollective};
  bool hasQuantizedLane = false;
  for (unsigned lane = 0; lane < numResults; ++lane) {
    if (!matchesReductionLane(op, body, layout, lane)) {
      return std::nullopt;
    }
    hasQuantizedLane |= isa<quant::UniformQuantizedType>(
        getElementTypeOrSelf(op->getResult(lane).getType()));
  }
  return hasQuantizedLane ? std::optional(layout) : std::nullopt;
}

// Promotes inputs and initial values to each destination's quantization before
// crossing its storage boundary. Equal quantized types retain every bit.
static SmallVector<Value>
buildReductionStorageOperands(Operation *op, QuantizedReductionLayout layout,
                              PatternRewriter &rewriter) {
  SmallVector<Value> operands(op->getOperands());
  for (unsigned i = 0; i < layout.numResults; ++i) {
    auto elementType =
        cast<RankedTensorType>(op->getResult(i).getType()).getElementType();
    SmallVector<unsigned, 2> operandIndices{i};
    if (!layout.isCollective) {
      operandIndices.push_back(i + layout.numResults + layout.isScatter);
    }
    for (unsigned operandIndex : operandIndices) {
      Value value = operands[operandIndex];
      auto destinationType =
          cast<RankedTensorType>(value.getType()).clone(elementType);
      if (value.getType() != destinationType) {
        // Equal types bypass requantization to preserve every storage bit.
        if (isa<quant::UniformQuantizedType>(elementType)) {
          value = mlir::stablehlo::UniformQuantizeOp::create(
              rewriter, op->getLoc(), destinationType, value);
        } else {
          value = mlir::stablehlo::ConvertOp::create(rewriter, op->getLoc(),
                                                     destinationType, value);
        }
      }
      operands[operandIndex] = bitcastToStorage(value, rewriter);
    }
  }
  return operands;
}

// Clones the reducer with storage arguments and results, retaining quantized
// values inside the body until the arithmetic patterns lower them.
static void cloneReductionStorageBody(Operation *storageOp, Block &body,
                                      PatternRewriter &rewriter) {
  auto returnOp = cast<mlir::stablehlo::ReturnOp>(body.getTerminator());
  Block *storageBody = rewriter.createBlock(&storageOp->getRegion(0));
  IRMapping mapping;
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(storageBody);
    for (BlockArgument arg : body.getArguments()) {
      Value storageArg =
          storageBody->addArgument(getStorageType(arg.getType()), arg.getLoc());
      Value quantArg = storageArg;
      if (storageArg.getType() != arg.getType()) {
        quantArg = mlir::stablehlo::BitcastConvertOp::create(
            rewriter, arg.getLoc(), arg.getType(), storageArg);
      }
      mapping.map(arg, quantArg);
    }
    for (Operation &bodyOp : body.without_terminator()) {
      rewriter.clone(bodyOp, mapping);
    }
    SmallVector<Value> yields;
    for (Value value : returnOp.getOperands()) {
      yields.push_back(
          bitcastToStorage(mapping.lookupOrDefault(value), rewriter));
    }
    mlir::stablehlo::ReturnOp::create(rewriter, returnOp.getLoc(), yields);
  }
}

struct QuantizedReductionPattern final : RewritePattern {
  explicit QuantizedReductionPattern(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto matched = matchQuantizedReduction(op);
    if (!matched) {
      return rewriter.notifyMatchFailure(op,
                                         "requires per-tensor quantized lanes");
    }
    QuantizedReductionLayout layout = *matched;
    Block &body = op->getRegion(0).front();
    SmallVector<Value> operands =
        buildReductionStorageOperands(op, layout, rewriter);
    SmallVector<Type> resultTypes;
    for (Type type : op->getResultTypes()) {
      resultTypes.push_back(getStorageType(type));
    }
    OperationState state(op->getLoc(), op->getName(), operands, resultTypes,
                         op->getAttrs());
    state.addRegion();
    Operation *storageOp = rewriter.create(state);
    cloneReductionStorageBody(storageOp, body, rewriter);
    rewriter.setInsertionPointAfter(storageOp);
    SmallVector<Value> results;
    for (auto [storageResult, originalResult] :
         llvm::zip_equal(storageOp->getResults(), op->getResults())) {
      Value result = storageResult;
      if (result.getType() != originalResult.getType()) {
        result = mlir::stablehlo::BitcastConvertOp::create(
            rewriter, op->getLoc(), originalResult.getType(), result);
      }
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct QuantizedSelectAndScatterPattern final
    : OpRewritePattern<mlir::stablehlo::SelectAndScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::SelectAndScatterOp op,
                                PatternRewriter &rewriter) const override {
    if (llvm::any_of(
            op.getWindowDimensions().value_or(ArrayRef<int64_t>{}),
            [](int64_t extent) { return ShapedType::isDynamic(extent); })) {
      return rewriter.notifyMatchFailure(op,
                                         "requires positive static windows");
    }
    auto operandType = dyn_cast<RankedTensorType>(op.getOperand().getType());
    auto sourceType = dyn_cast<RankedTensorType>(op.getSource().getType());
    auto initType = dyn_cast<RankedTensorType>(op.getInitValue().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!operandType || !sourceType || !initType || !resultType ||
        !isa<quant::UniformQuantizedType>(operandType.getElementType()) ||
        !isa<quant::UniformQuantizedType>(resultType.getElementType()) ||
        sourceType.getElementType() != operandType.getElementType() ||
        initType.getElementType() != operandType.getElementType()) {
      return failure();
    }
    for (Region *region : {&op.getSelect(), &op.getScatter()}) {
      if (!region->hasOneBlock() || region->front().getNumArguments() != 2 ||
          !isa<mlir::stablehlo::ReturnOp>(region->front().getTerminator())) {
        return failure();
      }
    }
    Location loc = op.getLoc();
    auto promote = [&](Value value) -> Value {
      auto type = cast<RankedTensorType>(value.getType());
      auto destination = type.clone(resultType.getElementType());
      if (destination != type) {
        value = mlir::stablehlo::UniformQuantizeOp::create(rewriter, loc,
                                                           destination, value);
      }
      return bitcastToStorage(value, rewriter);
    };
    Value operand = bitcastToStorage(op.getOperand(), rewriter);
    Value source = promote(op.getSource());
    Value init = promote(op.getInitValue());
    auto storageResultType = cast<RankedTensorType>(getStorageType(resultType));
    Value scalarInit = tensor::ExtractOp::create(rewriter, loc, init);
    auto converted = createGeneralSelectAndScatter(
        rewriter, op, operand, source, scalarInit, storageResultType);
    for (auto [original, destination] :
         {std::pair<Region *, Region *>(&op.getSelect(),
                                        &converted.getSelect()),
          std::pair<Region *, Region *>(&op.getScatter(),
                                        &converted.getScatter())}) {
      Block &originalBlock = original->front();
      SmallVector<Type> argumentTypes;
      for (BlockArgument argument : originalBlock.getArguments()) {
        argumentTypes.push_back(
            getElementTypeOrSelf(getStorageType(argument.getType())));
      }
      OpBuilder::InsertionGuard guard(rewriter);
      Block *body = rewriter.createBlock(destination, {}, argumentTypes,
                                         SmallVector<Location>(2, loc));
      IRMapping mapping;
      for (auto [argument, scalar] : llvm::zip_equal(
               originalBlock.getArguments(), body->getArguments())) {
        auto tensorType =
            cast<RankedTensorType>(argument.getType()).clone(scalar.getType());
        Value wrapped = tensor::FromElementsOp::create(
            rewriter, loc, tensorType, ValueRange{scalar});
        wrapped = mlir::stablehlo::BitcastConvertOp::create(
            rewriter, loc, argument.getType(), wrapped);
        mapping.map(argument, wrapped);
      }
      for (Operation &operation : originalBlock.without_terminator()) {
        rewriter.clone(operation, mapping);
      }
      Value result =
          mapping.lookupOrDefault(originalBlock.getTerminator()->getOperand(0));
      result = bitcastToStorage(result, rewriter);
      Value scalar = tensor::ExtractOp::create(rewriter, loc, result);
      IREE::LinalgExt::YieldOp::create(rewriter, loc, scalar);
    }
    rewriter.setInsertionPointAfter(converted);
    Value result = mlir::stablehlo::BitcastConvertOp::create(
        rewriter, loc, resultType, converted.getResult(0));
    rewriter.replaceOp(op, result);
    return success();
  }
};

// A peer transfer moves bits, so quantized payloads travel as their storage.
static Type getPeerStorageType(Type type) {
  auto tensorType = cast<RankedTensorType>(type);
  if (auto quantType =
          dyn_cast<quant::QuantizedType>(tensorType.getElementType())) {
    return tensorType.clone(quantType.getStorageType());
  }
  return type;
}

struct QuantizedSendPattern final : OpRewritePattern<mlir::stablehlo::SendOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::SendOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs;
    for (Value input : op.getInputs()) {
      Type storageType = getPeerStorageType(input.getType());
      inputs.push_back(storageType == input.getType()
                           ? input
                           : mlir::stablehlo::BitcastConvertOp::create(
                                 rewriter, op.getLoc(), storageType, input));
    }
    if (llvm::equal(inputs, op.getInputs())) {
      return failure();
    }
    rewriter.modifyOpInPlace(op,
                             [&]() { op.getInputsMutable().assign(inputs); });
    return success();
  }
};

struct QuantizedRecvPattern final : OpRewritePattern<mlir::stablehlo::RecvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::stablehlo::RecvOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes = llvm::map_to_vector(
        TypeRange(op->getResultTypes()).drop_back(), getPeerStorageType);
    resultTypes.push_back(op.getResults().back().getType());
    if (TypeRange(resultTypes) == op->getResultTypes()) {
      return failure();
    }
    auto newOp = mlir::stablehlo::RecvOp::create(
        rewriter, op.getLoc(), resultTypes, op->getOperands(),
        op.getProperties(), op->getDiscardableAttrDictionary().getValue());
    SmallVector<Value> results;
    for (auto [oldResult, newResult] :
         llvm::zip_equal(op->getResults(), newOp->getResults())) {
      Value result = newResult;
      if (oldResult.getType() != newResult.getType()) {
        result = mlir::stablehlo::BitcastConvertOp::create(
            rewriter, op.getLoc(), oldResult.getType(), newResult);
      }
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

// Data-movement collectives move bits, so quantized payloads travel as their
// storage. A process that receives nothing gets quantize(0), the zero point:
// payloads offset by it in wrapping integer arithmetic yield exactly that.
template <typename OpTy, bool kOffsetByZeroPoint>
struct QuantizedMovementPattern final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    auto quantType = [](Type type) {
      return dyn_cast<quant::UniformQuantizedType>(getElementTypeOrSelf(type));
    };
    if (llvm::none_of(op->getOperandTypes(), quantType)) {
      return failure();
    }
    Location loc = op.getLoc();
    auto offset = [&](Value storage, quant::UniformQuantizedType type,
                      bool add) -> Value {
      Value zeroPoint = mlir::chlo::ConstantLikeOp::create(
          rewriter, loc,
          rewriter.getIntegerAttr(type.getStorageType(), type.getZeroPoint()),
          storage);
      if (add) {
        return mlir::stablehlo::AddOp::create(rewriter, loc, storage,
                                              zeroPoint);
      }
      return mlir::stablehlo::SubtractOp::create(rewriter, loc, storage,
                                                 zeroPoint);
    };
    SmallVector<Value> operands;
    for (Value operand : op->getOperands()) {
      Value storage = bitcastToStorage(operand, rewriter);
      if (auto type = quantType(operand.getType());
          type && kOffsetByZeroPoint) {
        storage = offset(storage, type, /*add=*/false);
      }
      operands.push_back(storage);
    }
    SmallVector<Type> resultTypes =
        llvm::map_to_vector(op->getResultTypes(), getStorageType);
    auto newOp =
        OpTy::create(rewriter, loc, resultTypes, operands, op.getProperties(),
                     op->getDiscardableAttrDictionary().getValue());
    SmallVector<Value> results;
    for (auto [oldResult, newResult] :
         llvm::zip_equal(op->getResults(), newOp->getResults())) {
      Value result = newResult;
      if (auto type = quantType(oldResult.getType())) {
        if (kOffsetByZeroPoint) {
          result = offset(result, type, /*add=*/true);
        }
        result = mlir::stablehlo::BitcastConvertOp::create(
            rewriter, loc, oldResult.getType(), result);
      }
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct QuantizedReductionToStoragePass final
    : impl::QuantizedReductionToStoragePassBase<
          QuantizedReductionToStoragePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<QuantizedReductionPattern, QuantizedSelectAndScatterPattern,
                 QuantizedRecvPattern, QuantizedSendPattern, RequantizePattern>(
        &getContext());
    patterns.add<
        QuantizedMovementPattern<mlir::stablehlo::AllGatherOp, false>,
        QuantizedMovementPattern<mlir::stablehlo::AllToAllOp, false>,
        QuantizedMovementPattern<mlir::stablehlo::CollectivePermuteOp, true>,
        QuantizedMovementPattern<mlir::stablehlo::CollectiveBroadcastOp, true>>(
        &getContext());
    populateQuantizedMathToStableHLOPatterns(&getContext(), &patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::stablehlo
