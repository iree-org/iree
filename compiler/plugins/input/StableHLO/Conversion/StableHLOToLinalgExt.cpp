// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Implements IREE-specific logic for lowering StableHLO/CHLO dialects to
// LinalgExt dialect.

#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>

#include "compiler/plugins/input/StableHLO/Conversion/LegalizeToLinalgUtils.h"
#include "compiler/plugins/input/StableHLO/Conversion/MapStableHLOToScalarOp.h"
#include "compiler/plugins/input/StableHLO/Conversion/PassDetail.h"
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOGeneralSelectAndScatter.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Transforms.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Repeated.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_CONVERTSTABLEHLOTOLINALGEXT
#define GEN_PASS_DEF_LEGALIZEDYNAMICREDUCEWINDOW
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h.inc"

namespace {

Type convertIntegerToSignless(IntegerType intType) {
  return IntegerType::get(intType.getContext(),
                          intType.getIntOrFloatBitWidth());
}

std::optional<Type> convertRank0TensorToScalar(RankedTensorType tensorType) {
  if (tensorType.getRank() != 0) {
    return std::nullopt;
  }
  Type elementType = tensorType.getElementType();
  if (auto intType = dyn_cast<IntegerType>(elementType)) {
    elementType = convertIntegerToSignless(intType);
  }
  return elementType;
}

Type convertShapedToSignless(ShapedType shapedType) {
  if (auto intType = dyn_cast<IntegerType>(shapedType.getElementType())) {
    return shapedType.clone(convertIntegerToSignless(intType));
  }
  return shapedType;
}

Value materializeCast(OpBuilder &builder, Type toType, ValueRange inputs,
                      Location loc) {
  assert(inputs.size() == 1 && "too many inputs to type conversion");
  Value fromValue = inputs[0];
  auto fromType = dyn_cast<RankedTensorType>(fromValue.getType());
  if (!fromType) {
    auto toTensorType = dyn_cast<RankedTensorType>(toType);
    if (!toTensorType || toTensorType.getRank() != 0) {
      return Value();
    }
    fromType = toTensorType.clone(fromValue.getType());
    fromValue = tensor::FromElementsOp::create(builder, loc, fromType, inputs);
  }

  if (auto intFromType = dyn_cast<IntegerType>(fromType.getElementType())) {
    Type castType = getElementTypeOrSelf(toType);
    if (auto shapedType = dyn_cast<ShapedType>(fromType)) {
      castType = shapedType.clone(castType);
    }

    if (castType != fromType) {
      fromValue =
          UnrealizedConversionCastOp::create(builder, loc, castType, fromValue)
              ->getResult(0);
    }
  }

  if (fromType.getRank() != 0 || isa<ShapedType>(toType)) {
    return fromValue;
  }

  Type extractType = getElementTypeOrSelf(toType);
  return builder.createOrFold<tensor::ExtractOp>(loc, extractType, fromValue);
}

/// Note: only designed to work for casts involving rank-0 tensors and scalars
/// implicitly captured within op regions.
struct StableHloToStdTypeConverter final : TypeConverter {
  StableHloToStdTypeConverter() {
    addConversion([](Type type) { return type; });

    addConversion(convertShapedToSignless);
    addConversion(convertRank0TensorToScalar);
    addConversion(convertIntegerToSignless);

    addSourceMaterialization(materializeCast);
    addTargetMaterialization(materializeCast);
  }
};

//===----------------------------------------------------------------------===//
// Utils
//===----------------------------------------------------------------------===//

static bool isInBodyOfLinalgExtOps(Operation *op) {
  Operation *parentOp = op->getParentOp();
  return parentOp &&
         isa<IREE::LinalgExt::IREELinalgExtDialect>(parentOp->getDialect());
}

static bool isNestedInLinalgExtOp(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (isa<IREE::LinalgExt::IREELinalgExtDialect>(parent->getDialect())) {
      return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Region operations lowering.
//===----------------------------------------------------------------------===//

template <typename OpTy>
struct LinalgExtRegionHLOOpConversion final : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isNestedInLinalgExtOp(op)) {
      return failure();
    }
    auto origRetType = dyn_cast<RankedTensorType>(op.getType());
    if (!origRetType || origRetType.getRank() != 0) {
      return rewriter.notifyMatchFailure(op, "expected a scalar tensor result");
    }
    SmallVector<Value> scalarArgs;
    Type newRetType = getElementTypeOrSelf(
        this->typeConverter->convertType(origRetType.getElementType()));
    Value result = mlir::stablehlo::StableHloOpToStdScalarOp::mapOp(
        op, newRetType, adaptor.getOperands(), &rewriter);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct LinalgExtRegionReturnOpConversion final
    : OpConversionPattern<mlir::stablehlo::ReturnOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isInBodyOfLinalgExtOps(op)) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<IREE::LinalgExt::YieldOp>(
        op, adaptor.getOperands());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// SortOp
//===----------------------------------------------------------------------===//

struct SortOpConversion final : OpConversionPattern<mlir::stablehlo::SortOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::SortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    Location loc = op.getLoc();

    llvm::SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(),
                                                resultTypes))) {
      return failure();
    };
    int64_t dimension = op.getDimension();
    if (dimension < 0) {
      dimension += cast<RankedTensorType>(op.getOperand(0).getType()).getRank();
    }
    SmallVector<Value> outputs;
    for (auto [input, resultType] :
         llvm::zip_equal(adaptor.getOperands(), resultTypes)) {
      auto resultTensorType = cast<RankedTensorType>(resultType);
      outputs.push_back(tensor::EmptyOp::create(
          rewriter, loc, tensor::getMixedSizes(rewriter, loc, input),
          resultTensorType.getElementType()));
    }
    auto sortOp = IREE::LinalgExt::SortOp::create(
        rewriter, loc, resultTypes, adaptor.getOperands(), outputs,
        dimension, op.getIsStable());
    rewriter.inlineRegionBefore(op.getComparator(), sortOp.getRegion(),
                                sortOp.getRegion().begin());
    Region &region = sortOp.getRegion();
    Block &block = region.front();
    TypeConverter::SignatureConversion signature_converter(
        block.getNumArguments());
    for (auto [idx, argument] : llvm::enumerate(block.getArguments())) {
      signature_converter.addInputs(
          idx, getTypeConverter()->convertType(
                   getElementTypeOrSelf(argument.getType())));
    }
    rewriter.applySignatureConversion(&region.front(), signature_converter);

    rewriter.replaceOp(op, sortOp->getResults());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ScatterOp
//===----------------------------------------------------------------------===//

struct ScatterOpConversion final
    : OpConversionPattern<mlir::stablehlo::ScatterOp> {
  using Base::Base;

  /// Returns whether `dims` is 0, 1, ..., n - 1 shifted by `start`.
  static bool isConsecutiveFrom(ArrayRef<int64_t> dims, int64_t start) {
    return llvm::equal(dims, llvm::seq<int64_t>(start, start + dims.size()));
  }

  /// Returns whether the indices are one batch axis of index vectors that
  /// address, in order, the leading operand dimensions, which the update
  /// inserts:
  ///
  /// * The original has rank at least one; the local type converter scalarizes
  ///   rank-zero originals.
  /// * The indices have rank two, with index_vector_dim last.
  /// * There are no batching dimensions.
  /// * scatter_dims_to_operand_dims and inserted_window_dims are both
  ///   (0, ..., d - 1) for index depth d.
  static bool hasCanonicalIndexing(mlir::stablehlo::ScatterOp op) {
    auto dimNumbers = op.getScatterDimensionNumbers();
    auto indicesType = cast<ShapedType>(op.getScatterIndices().getType());
    if (cast<ShapedType>(op.getInputs().front().getType()).getRank() == 0 ||
        indicesType.getRank() != 2 ||
        dimNumbers.getIndexVectorDim() != indicesType.getRank() - 1 ||
        !dimNumbers.getInputBatchingDims().empty() ||
        !dimNumbers.getScatterIndicesBatchingDims().empty()) {
      return false;
    }
    int64_t indexDepth = indicesType.getDimSize(1);
    ArrayRef<int64_t> scatterDims = dimNumbers.getScatterDimsToOperandDims();
    ArrayRef<int64_t> insertedDims = dimNumbers.getInsertedWindowDims();
    return static_cast<int64_t>(scatterDims.size()) == indexDepth &&
           static_cast<int64_t>(insertedDims.size()) == indexDepth &&
           isConsecutiveFrom(scatterDims, 0) &&
           isConsecutiveFrom(insertedDims, 0);
  }

  /// Returns whether each update is one batch axis followed by whole windows
  /// over the unindexed operand dimensions:
  ///
  /// * update_window_dims is (1, ..., w) and the update has rank w + 1.
  /// * The original has rank d + w.
  /// * No static window extent differs from its static operand extent;
  ///   LinalgExt scatter writes whole windows, and narrower ones take the
  ///   general lowering.
  static bool hasWholeWindowUpdates(mlir::stablehlo::ScatterOp op) {
    auto dimNumbers = op.getScatterDimensionNumbers();
    int64_t indexDepth = dimNumbers.getScatterDimsToOperandDims().size();
    auto updateType = cast<ShapedType>(op.getUpdates().front().getType());
    auto originalType = cast<ShapedType>(op.getInputs().front().getType());
    ArrayRef<int64_t> windowDims = dimNumbers.getUpdateWindowDims();
    int64_t windowRank = windowDims.size();
    if (updateType.getRank() != windowRank + 1 ||
        originalType.getRank() != indexDepth + windowRank ||
        !isConsecutiveFrom(windowDims, 1)) {
      return false;
    }
    return llvm::all_of(llvm::seq<int64_t>(windowRank), [&](int64_t dim) {
      int64_t updateSize = updateType.getDimSize(dim + 1);
      int64_t originalSize = originalType.getDimSize(indexDepth + dim);
      return ShapedType::isDynamic(updateSize) ||
             ShapedType::isDynamic(originalSize) || updateSize == originalSize;
    });
  }

  /// Returns true if the scatter has the canonical form that
  /// iree_linalg_ext.scatter represents directly: canonical indexing (see
  /// hasCanonicalIndexing) and whole-window updates (see
  /// hasWholeWindowUpdates).
  static bool hasCanonicalDimensionNumbers(mlir::stablehlo::ScatterOp op) {
    return hasCanonicalIndexing(op) && hasWholeWindowUpdates(op);
  }

  /// Returns the window axes, as (update dim, operand dim), whose extents may
  /// differ at runtime.
  static SmallVector<std::pair<int64_t, int64_t>>
  getUnprovenWindowDims(mlir::stablehlo::ScatterOp op, Value original,
                        Value updates) {
    auto indicesType = cast<ShapedType>(op.getScatterIndices().getType());
    int64_t indexDepth = indicesType.getShape().back();
    auto originalType = cast<ShapedType>(original.getType());
    auto updateType = cast<ShapedType>(updates.getType());
    SmallVector<std::pair<int64_t, int64_t>> dims;
    for (int64_t updateDim = 1; updateDim < updateType.getRank(); ++updateDim) {
      int64_t originalDim = indexDepth + updateDim - 1;
      if (updateType.isStaticDim(updateDim) &&
          originalType.isStaticDim(originalDim)) {
        continue;
      }
      FailureOr<bool> equal = ValueBoundsConstraintSet::areEqual(
          {updates, updateDim}, {original, originalDim});
      if (failed(equal) || !*equal) {
        dims.push_back({updateDim, originalDim});
      }
    }
    return dims;
  }

  Value createWindowScatter(mlir::stablehlo::ScatterOp op, Value original,
                            Value indices, Value updates, bool cloneReducer,
                            ConversionPatternRewriter &rewriter) const {
    SmallVector<int64_t> scatterDimMap(
        op.getScatterDimensionNumbers().getScatterDimsToOperandDims());
    auto scatterOp = IREE::LinalgExt::ScatterOp::create(
        rewriter, op.getLoc(), original.getType(), updates, indices,
        /*mask=*/Value(), original, scatterDimMap, op.getUniqueIndices());

    Region &region = scatterOp.getRegion();
    if (cloneReducer) {
      rewriter.cloneRegionBefore(op.getUpdateComputation(), region,
                                 region.begin());
    } else {
      rewriter.inlineRegionBefore(op.getUpdateComputation(), region,
                                  region.begin());
    }
    TypeConverter::SignatureConversion signatureConverter(2);
    Type argType = getElementTypeOrSelf(original.getType());
    // stablehlo.scatter op takes:
    //   output[O] = update_computation(output[O], updates[U])
    // where output[O] maps to block args #1 in linalg_ext.scatter ops.
    signatureConverter.addInputs(1, argType);
    signatureConverter.addInputs(0, argType);
    rewriter.applySignatureConversion(&region.front(), signatureConverter,
                                      getTypeConverter());
    return scatterOp->getResult(0);
  }

  /// Returns true if `op` lowers to the whole-window LinalgExt scatter.
  static bool takesWholeWindowPath(mlir::stablehlo::ScatterOp op) {
    return isMemoryEffectFree(op) && hasCanonicalDimensionNumbers(op) &&
           llvm::size(op.getInputs()) == 1 && llvm::size(op.getUpdates()) == 1;
  }

  /// Returns why the general lowering cannot take `op`, or nullptr.
  static const char *getGeneralScatterBlocker(mlir::stablehlo::ScatterOp op) {
    auto indexElementType =
        getElementTypeOrSelf(op.getScatterIndices().getType());
    auto integerType = dyn_cast<IntegerType>(indexElementType);
    if (!integerType || integerType.getWidth() > 64) {
      return "general scatter lowering supports indices up to 64 bits";
    }
    if (integerType.isUnsigned()) {
      return "general scatter lowering requires unsigned index normalization";
    }
    for (auto [input, update, result] :
         llvm::zip(op.getInputs(), op.getUpdates(), op.getResultTypes())) {
      Type inputElementType = getElementTypeOrSelf(input.getType());
      if (inputElementType != getElementTypeOrSelf(update.getType()) ||
          inputElementType != getElementTypeOrSelf(result)) {
        return "general scatter lowering requires element promotion "
               "before conversion";
      }
    }
    return nullptr;
  }

  SmallVector<Value>
  createGeneralScatter(mlir::stablehlo::ScatterOp op, OpAdaptor adaptor,
                       ConversionPatternRewriter &rewriter) const {
    auto asRankedTensor = [&](Value value) -> Value {
      if (isa<RankedTensorType>(value.getType())) {
        return value;
      }
      auto tensorType = RankedTensorType::get({}, value.getType());
      return tensor::FromElementsOp::create(rewriter, op.getLoc(), tensorType,
                                            ValueRange{value});
    };
    Value indices = asRankedTensor(adaptor.getScatterIndices());
    SmallVector<Value> originals =
        llvm::map_to_vector(adaptor.getInputs(), asRankedTensor);
    SmallVector<Value> updates =
        llvm::map_to_vector(adaptor.getUpdates(), asRankedTensor);
    SmallVector<Type> resultTypes(ValueRange(originals).getTypes());
    auto generalScatter = IREE::LinalgExt::GeneralScatterOp::create(
        rewriter, op.getLoc(), resultTypes, updates, indices, originals,
        op.getScatterDimensionNumbers().getUpdateWindowDims(),
        op.getScatterDimensionNumbers().getInsertedWindowDims(),
        op.getScatterDimensionNumbers().getInputBatchingDims(),
        op.getScatterDimensionNumbers().getScatterIndicesBatchingDims(),
        op.getScatterDimensionNumbers().getScatterDimsToOperandDims(),
        op.getScatterDimensionNumbers().getIndexVectorDim());
    rewriter.inlineRegionBefore(op.getUpdateComputation(),
                                generalScatter.getRegion(),
                                generalScatter.getRegion().begin());
    Region &region = generalScatter.getRegion();
    TypeConverter::SignatureConversion signatureConverter(
        2 * adaptor.getInputs().size());
    for (auto [i, argument] : llvm::enumerate(region.front().getArguments())) {
      signatureConverter.addInputs(
          i, getTypeConverter()->convertType(argument.getType()));
    }
    rewriter.applySignatureConversion(&region.front(), signatureConverter,
                                      getTypeConverter());
    SmallVector<Value> results;
    for (auto [result, sourceType] :
         llvm::zip(generalScatter.getResults(), op.getResultTypes())) {
      if (cast<RankedTensorType>(sourceType).getRank() == 0) {
        results.push_back(
            tensor::ExtractOp::create(rewriter, op.getLoc(), result));
      } else {
        results.push_back(result);
      }
    }
    return results;
  }

  LogicalResult
  matchAndRewrite(mlir::stablehlo::ScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const char *generalBlocker = getGeneralScatterBlocker(op);

    if (takesWholeWindowPath(op)) {
      Value original = adaptor.getInputs().front();
      Value indices = adaptor.getScatterIndices();
      Value updates = adaptor.getUpdates().front();
      SmallVector<std::pair<int64_t, int64_t>> unproven =
          getUnprovenWindowDims(op, original, updates);
      // The whole-window path accepts index types unsupported by the general
      // fallback.
      if (unproven.empty() || generalBlocker) {
        rewriter.replaceOp(
            op, createWindowScatter(op, original, indices, updates,
                                    /*cloneReducer=*/false, rewriter));
        return success();
      }

      Location loc = op.getLoc();
      Value whole;
      for (auto [updateDim, originalDim] : unproven) {
        Value updateSize =
            tensor::DimOp::create(rewriter, loc, updates, updateDim);
        Value originalSize =
            tensor::DimOp::create(rewriter, loc, original, originalDim);
        Value equal = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::eq, updateSize, originalSize);
        whole =
            whole ? arith::AndIOp::create(rewriter, loc, whole, equal) : equal;
      }
      auto ifOp = scf::IfOp::create(rewriter, loc, original.getType(), whole,
                                    /*addThenBlock=*/true,
                                    /*addElseBlock=*/true);
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(ifOp.thenBlock());
      scf::YieldOp::create(rewriter, loc,
                           createWindowScatter(op, original, indices, updates,
                                               /*cloneReducer=*/true,
                                               rewriter));
      rewriter.setInsertionPointToStart(ifOp.elseBlock());
      scf::YieldOp::create(rewriter, loc,
                           createGeneralScatter(op, adaptor, rewriter));
      rewriter.replaceOp(op, ifOp.getResults());
      return success();
    }

    if (generalBlocker) {
      return op.emitError(generalBlocker);
    }
    rewriter.replaceOp(op, createGeneralScatter(op, adaptor, rewriter));
    return success();
  }
};

// Equal-width float formats can have different exponent and mantissa ranges.
// The scalar lowering expresses their conversion through f32.
static Value convertRegionTensor(OpBuilder &builder, Location loc, Value value,
                                 RankedTensorType targetType) {
  auto sourceType = cast<RankedTensorType>(value.getType());
  if (sourceType == targetType) {
    return value;
  }
  auto sourceFloat = dyn_cast<FloatType>(sourceType.getElementType());
  auto targetFloat = dyn_cast<FloatType>(targetType.getElementType());
  if (sourceFloat && targetFloat &&
      sourceFloat.getWidth() == targetFloat.getWidth() &&
      sourceFloat.getWidth() < 32) {
    value = mlir::stablehlo::ConvertOp::create(
        builder, loc, sourceType.clone(builder.getF32Type()), value);
  }
  return mlir::stablehlo::ConvertOp::create(builder, loc, targetType, value);
}

// Keep the region's written precision and signedness while exposing the scalar
// storage arguments required by LinalgExt. In particular, StableHLO permits a
// select region to compare f16 operand values using f32 arguments and
// arithmetic.
static void cloneSelectAndScatterRegion(PatternRewriter &rewriter,
                                        Region &original, Region &destination,
                                        Type storageType, Type logicalType,
                                        Type yieldType) {
  OpBuilder::InsertionGuard guard(rewriter);
  Block &originalBlock = original.front();
  Location loc = originalBlock.getArgument(0).getLoc();
  Block *block =
      rewriter.createBlock(&destination, {}, SmallVector<Type>(2, storageType),
                           SmallVector<Location>(2, loc));
  IRMapping mapping;
  for (auto [argument, scalar] :
       llvm::zip_equal(originalBlock.getArguments(), block->getArguments())) {
    auto wrappedType = RankedTensorType::get({}, storageType);
    Value wrapped = tensor::FromElementsOp::create(rewriter, loc, wrappedType,
                                                   ValueRange{scalar});
    auto logicalTensorType = RankedTensorType::get({}, logicalType);
    wrapped = convertRegionTensor(rewriter, loc, wrapped, logicalTensorType);
    wrapped = convertRegionTensor(rewriter, loc, wrapped,
                                  cast<RankedTensorType>(argument.getType()));
    mapping.map(argument, wrapped);
  }
  for (Operation &operation : originalBlock.without_terminator()) {
    rewriter.clone(operation, mapping);
  }
  Value result =
      mapping.lookupOrDefault(originalBlock.getTerminator()->getOperand(0));
  auto yieldTensorType = RankedTensorType::get({}, yieldType);
  result = convertRegionTensor(rewriter, loc, result, yieldTensorType);
  Value scalar = tensor::ExtractOp::create(rewriter, loc, result);
  IREE::LinalgExt::YieldOp::create(rewriter, loc, scalar);
}

struct SelectAndScatterOpConversion final
    : OpConversionPattern<mlir::stablehlo::SelectAndScatterOp> {
  SelectAndScatterOpConversion(TypeConverter &converter, MLIRContext *context)
      : OpConversionPattern(converter, context) {}

  LogicalResult
  matchAndRewrite(mlir::stablehlo::SelectAndScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (llvm::any_of(
            op.getWindowDimensions().value_or(ArrayRef<int64_t>{}),
            [](int64_t extent) { return ShapedType::isDynamic(extent); })) {
      return rewriter.notifyMatchFailure(op,
                                         "requires positive static windows");
    }
    Location loc = op.getLoc();
    auto originalOperandType =
        cast<RankedTensorType>(op.getOperand().getType());
    auto originalSourceType = cast<RankedTensorType>(op.getSource().getType());
    auto originalResultType = cast<RankedTensorType>(op.getType());
    Type resultElementType = getTypeConverter()->convertType(
        RankedTensorType::get({}, originalResultType.getElementType()));
    if (!resultElementType || isa<ShapedType>(resultElementType)) {
      return rewriter.notifyMatchFailure(op,
                                         "requires scalar element conversion");
    }
    Type operandElementType = originalOperandType.getElementType();
    if (!isa<IntegerType, FloatType, ComplexType>(operandElementType) ||
        !isa<IntegerType, FloatType, ComplexType>(resultElementType)) {
      return rewriter.notifyMatchFailure(
          op, "requires lowered arithmetic element types");
    }
    auto asTensor = [&rewriter, loc](Value value,
                                     RankedTensorType originalType) -> Value {
      if (isa<RankedTensorType>(value.getType())) {
        return value;
      }
      return tensor::FromElementsOp::create(rewriter, loc,
                                            originalType.clone(value.getType()),
                                            ValueRange{value});
    };
    Value operand = asTensor(adaptor.getOperand(), originalOperandType);
    Value source = asTensor(adaptor.getSource(), originalSourceType);
    auto sourceType = cast<RankedTensorType>(source.getType());
    if (sourceType.getElementType() != resultElementType) {
      SmallVector<Value> dynamicSizes;
      for (int64_t dim = 0; dim < sourceType.getRank(); ++dim) {
        if (sourceType.isDynamicDim(dim)) {
          dynamicSizes.push_back(
              tensor::DimOp::create(rewriter, loc, source, dim));
        }
      }
      auto promotedType = sourceType.clone(resultElementType);
      Value empty =
          tensor::EmptyOp::create(rewriter, loc, promotedType, dynamicSizes);
      AffineMap identity =
          rewriter.getMultiDimIdentityMap(sourceType.getRank());
      auto promotion = linalg::GenericOp::create(
          rewriter, loc, TypeRange{promotedType}, ValueRange{source},
          ValueRange{empty}, ArrayRef<AffineMap>{identity, identity},
          SmallVector<utils::IteratorType>(sourceType.getRank(),
                                           utils::IteratorType::parallel),
          [originalResultType, resultElementType, originalSourceType](
              OpBuilder &builder, Location bodyLoc, ValueRange values) {
            Value converted = mlir::stablehlo::impl::mapConvertOpToStdScalarOp(
                bodyLoc, {originalResultType.getElementType()},
                {resultElementType}, {originalSourceType.getElementType()},
                values.take_front(), &builder);
            linalg::YieldOp::create(builder, bodyLoc, converted);
          });
      source = promotion.getResult(0);
    }
    Value init = adaptor.getInitValue();
    if (isa<RankedTensorType>(init.getType())) {
      init = tensor::ExtractOp::create(rewriter, loc, init);
    }
    if (init.getType() != resultElementType) {
      init = mlir::stablehlo::impl::mapConvertOpToStdScalarOp(
          loc, {originalResultType.getElementType()}, {resultElementType},
          {getElementTypeOrSelf(op.getInitValue().getType())}, ValueRange{init},
          &rewriter);
    }
    auto resultType = originalResultType.clone(resultElementType);
    auto converted = createGeneralSelectAndScatter(rewriter, op, operand,
                                                   source, init, resultType);
    cloneSelectAndScatterRegion(rewriter, op.getSelect(), converted.getSelect(),
                                getElementTypeOrSelf(operand.getType()),
                                originalOperandType.getElementType(),
                                rewriter.getI1Type());
    cloneSelectAndScatterRegion(
        rewriter, op.getScatter(), converted.getScatter(), resultElementType,
        originalResultType.getElementType(), resultElementType);
    Value result = converted.getResult(0);
    if (originalResultType.getRank() == 0) {
      result = tensor::ExtractOp::create(rewriter, loc, result);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// FftOp
//===----------------------------------------------------------------------===//

// The transform length of each FFT axis: FFT and IFFT transform the operand
// extents, RFFT and IRFFT the requested lengths.
static SmallVector<int64_t> getFftAxisLengths(mlir::stablehlo::FftOp op) {
  mlir::stablehlo::FftType fftType = op.getFftType();
  ArrayRef<int64_t> requested = op.getFftLength();
  if (fftType == mlir::stablehlo::FftType::RFFT ||
      fftType == mlir::stablehlo::FftType::IRFFT) {
    return llvm::to_vector(requested);
  }
  auto operandType = cast<RankedTensorType>(op.getOperand().getType());
  return llvm::to_vector(operandType.getShape().take_back(requested.size()));
}

// A zero extent leaves the FFT result without elements.
static bool hasEmptyFftResult(mlir::stablehlo::FftOp op) {
  auto resultType = cast<RankedTensorType>(op.getType());
  return llvm::is_contained(resultType.getShape(), 0);
}

// Diagnose unsupported lengths before conversion would obscure the cause.
static LogicalResult verifySupportedFftLengths(Operation *root) {
  WalkResult result = root->walk([](mlir::stablehlo::FftOp op) {
    if (hasEmptyFftResult(op)) {
      return WalkResult::advance();
    }
    for (int64_t length : getFftAxisLengths(op)) {
      if (ShapedType::isStatic(length) && !llvm::isPowerOf2_64(length)) {
        op.emitError() << "FFT length " << length << " is not a power of two";
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

// Rewrites the inclusive axis range from innermost to outermost, packing the
// parts between transforms. The caller has checked all lengths and shapes
// and supplies a nonempty axis range.
static FailureOr<std::pair<Value, Value>>
rewriteComplexFftAxes(mlir::stablehlo::FftOp op, Value operand,
                      int64_t firstAxis, int64_t lastAxis,
                      IREE::LinalgExt::FFTDirection direction,
                      IREE::LinalgExt::FFTNormalization normalization,
                      ConversionPatternRewriter &rewriter) {
  std::pair<Value, Value> parts;
  for (int64_t axis = lastAxis; axis >= firstAxis; --axis) {
    auto step = IREE::LinalgExt::rewriteFftAlongDim(
        op, operand, axis, direction, normalization, rewriter);
    if (failed(step)) {
      return failure();
    }
    parts = *step;
    if (axis > firstAxis) {
      operand = IREE::LinalgExt::createComplexTensor(rewriter, op.getLoc(),
                                                     parts.first, parts.second);
    }
  }
  return parts;
}

struct FftOpConversion final : OpConversionPattern<mlir::stablehlo::FftOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::FftOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    using IREE::LinalgExt::FFTDirection;
    using IREE::LinalgExt::FFTNormalization;
    mlir::stablehlo::FftType fftType = op.getFftType();
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getType());
    if (hasEmptyFftResult(op) && resultType && resultType.hasStaticShape()) {
      rewriter.replaceOpWithNewOp<tensor::EmptyOp>(op, resultType.getShape(),
                                                   resultType.getElementType());
      return success();
    }
    auto operandType =
        dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
    SmallVector<int64_t> lengths = getFftAxisLengths(op);
    if (!operandType || !operandType.hasStaticShape() ||
        operandType.getRank() < static_cast<int64_t>(lengths.size())) {
      return rewriter.notifyMatchFailure(
          op, "expected a static FFT operand covering every transform axis");
    }
    if (!llvm::all_of(lengths, [](int64_t length) {
          return ShapedType::isStatic(length) && llvm::isPowerOf2_64(length);
        })) {
      return rewriter.notifyMatchFailure(
          op, "expected FFT lengths to be powers of two");
    }

    int64_t rank = operandType.getRank();
    int64_t firstAxis = rank - static_cast<int64_t>(lengths.size());
    int64_t lastAxis = rank - 1;
    std::pair<Value, Value> parts;

    switch (fftType) {
    case mlir::stablehlo::FftType::FFT:
    case mlir::stablehlo::FftType::IFFT: {
      bool inverse = fftType == mlir::stablehlo::FftType::IFFT;
      auto result = rewriteComplexFftAxes(
          op, adaptor.getOperand(), firstAxis, lastAxis,
          inverse ? FFTDirection::Backward : FFTDirection::Forward,
          inverse ? FFTNormalization::Normalize : FFTNormalization::NoNormalize,
          rewriter);
      if (failed(result)) {
        return failure();
      }
      parts = *result;
      break;
    }
    case mlir::stablehlo::FftType::RFFT: {
      FailureOr<std::pair<Value, Value>> real = IREE::LinalgExt::rewriteRfft(
          op, adaptor.getOperand(), lengths.back(), rewriter);
      if (failed(real)) {
        return failure();
      }
      parts = *real;
      if (firstAxis < lastAxis) {
        Value complexValue = IREE::LinalgExt::createComplexTensor(
            rewriter, op.getLoc(), parts.first, parts.second);
        auto result = rewriteComplexFftAxes(
            op, complexValue, firstAxis, lastAxis - 1, FFTDirection::Forward,
            FFTNormalization::NoNormalize, rewriter);
        if (failed(result)) {
          return failure();
        }
        parts = *result;
      }
      break;
    }
    case mlir::stablehlo::FftType::IRFFT: {
      Value complexValue = adaptor.getOperand();
      if (firstAxis < lastAxis) {
        auto result = rewriteComplexFftAxes(
            op, complexValue, firstAxis, lastAxis - 1, FFTDirection::Backward,
            FFTNormalization::Normalize, rewriter);
        if (failed(result)) {
          return failure();
        }
        parts = *result;
        complexValue = IREE::LinalgExt::createComplexTensor(
            rewriter, op.getLoc(), parts.first, parts.second);
      }
      FailureOr<std::pair<Value, Value>> real = IREE::LinalgExt::rewriteIrfft(
          op, complexValue, lengths.back(), rewriter);
      if (failed(real)) {
        return failure();
      }
      // The output is real-valued.
      rewriter.replaceOp(op, real->first);
      return success();
    }
    }

    // For other FFT types, return complex output
    rewriter.replaceOpWithNewOp<mlir::stablehlo::ComplexOp>(
        op, op.getType(), parts.first, parts.second);
    return success();
  }
};

// StableHLO may declare a result more static than the operand it follows.
static Value castToResultType(OpBuilder &builder, Location loc, Type resultType,
                              Value value) {
  if (value.getType() == resultType) {
    return value;
  }
  return tensor::CastOp::create(builder, loc, resultType, value);
}

static bool hasFloatFactorizationComponents(RankedTensorType type) {
  Type elementType = type.getElementType();
  if (auto complexType = dyn_cast<ComplexType>(elementType)) {
    elementType = complexType.getElementType();
  }
  return isa<FloatType>(elementType);
}

struct CholeskyOpConversion final
    : OpConversionPattern<mlir::stablehlo::CholeskyOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::CholeskyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getA().getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "expected a ranked input");
    }
    if (!hasFloatFactorizationComponents(inputType)) {
      return rewriter.notifyMatchFailure(op,
                                         "requires floating-point components");
    }
    Location loc = op.getLoc();
    Value init = tensor::EmptyOp::create(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, adaptor.getA()),
        inputType.getElementType(), inputType.getEncoding());
    auto cholesky = IREE::LinalgExt::CholeskyOp::create(
        rewriter, loc, TypeRange{inputType}, adaptor.getA(), init,
        op.getLower());
    rewriter.replaceOp(op, castToResultType(rewriter, loc, op.getType(),
                                            cholesky.getResult(0)));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// TriangularSolveOp
//===----------------------------------------------------------------------===//

struct TriangularSolveOpConversion final
    : OpConversionPattern<mlir::stablehlo::TriangularSolveOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::TriangularSolveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<IREE::LinalgExt::TransposeMode> mode;
    switch (op.getTransposeA()) {
    case mlir::stablehlo::Transpose::NO_TRANSPOSE:
      mode = IREE::LinalgExt::TransposeMode::NoTranspose;
      break;
    case mlir::stablehlo::Transpose::TRANSPOSE:
      mode = IREE::LinalgExt::TransposeMode::Transpose;
      break;
    case mlir::stablehlo::Transpose::ADJOINT:
      mode = IREE::LinalgExt::TransposeMode::Adjoint;
      break;
    default:
      return rewriter.notifyMatchFailure(op, "unknown transpose_a");
    }
    auto rhsType = dyn_cast<RankedTensorType>(adaptor.getB().getType());
    if (!rhsType) {
      return rewriter.notifyMatchFailure(op, "expected a ranked b");
    }
    if (!hasFloatFactorizationComponents(rhsType)) {
      return rewriter.notifyMatchFailure(op,
                                         "requires floating-point components");
    }
    Location loc = op.getLoc();
    Value init = tensor::EmptyOp::create(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, adaptor.getB()),
        rhsType.getElementType(), rhsType.getEncoding());
    auto solve = IREE::LinalgExt::TriangularSolveOp::create(
        rewriter, loc, TypeRange{rhsType}, adaptor.getA(), adaptor.getB(), init,
        op.getLeftSide(), op.getLower(), op.getUnitDiagonal(), *mode);
    rewriter.replaceOp(
        op, castToResultType(rewriter, loc, op.getType(), solve.getResult(0)));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ReverseOp
//===----------------------------------------------------------------------===//

struct ReverseOpConversion final
    : OpConversionPattern<mlir::stablehlo::ReverseOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::ReverseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(adaptor.getOperands()[0].getType());
    if (!ty) {
      return failure();
    }

    Value input = op.getOperand();
    auto inputTy = cast<ShapedType>(input.getType());
    auto resultTy = cast<ShapedType>(op.getType());
    ArrayRef<int64_t> dims = op.getDimensions();
    Location loc = op.getLoc();
    int64_t inputTyRank = inputTy.getRank();

    // First fill the output buffer with the init value.
    SmallVector<OpFoldResult> inputMixedSizes =
        tensor::getMixedSizes(rewriter, loc, input);
    auto emptyTensor = tensor::EmptyOp::create(rewriter, loc, inputMixedSizes,
                                               inputTy.getElementType());
    SmallVector<AffineMap> affineMaps = {
        rewriter.getMultiDimIdentityMap(resultTy.getRank())};

    rewriter.replaceOpWithNewOp<linalg::GenericOp>(
        op, resultTy, ArrayRef<Value>({}), ValueRange{emptyTensor}, affineMaps,
        getNParallelLoopsAttrs(resultTy.getRank()),
        [&](OpBuilder &nestedBuilder, Location nestedLoc, ValueRange args) {
          llvm::SmallVector<Value> indices;
          for (unsigned int i = 0; i < inputTyRank; i++) {
            Value index =
                linalg::IndexOp::create(rewriter, nestedLoc, i).getResult();
            if (std::find(dims.begin(), dims.end(), i) != dims.end()) {
              auto one = arith::ConstantIndexOp::create(rewriter, nestedLoc, 1);
              Value axisDimSize =
                  tensor::DimOp::create(rewriter, loc, input, i);
              auto sizeMinusOne =
                  arith::SubIOp::create(rewriter, nestedLoc, axisDimSize, one);
              index = arith::SubIOp::create(rewriter, nestedLoc, sizeMinusOne,
                                            index);
            }
            indices.push_back(index);
          }

          auto extract = tensor::ExtractOp::create(nestedBuilder, nestedLoc,
                                                   input, indices);
          linalg::YieldOp::create(nestedBuilder, op.getLoc(),
                                  extract.getResult());
        });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ScanOp
//===----------------------------------------------------------------------===//

static bool checkUnary(const ArrayRef<int64_t> &values) {
  for (auto value : values) {
    if (value != 1) {
      return false;
    }
  }
  return true;
}

enum class ScanInitHandling { Unsupported, Identity, SeedFirstElement };

// Returns the single binary operation of `body` that combines two distinct
// block arguments and is returned, or null.
static Operation *getSingleArgumentCombiner(Block &body) {
  Operation *reduceOp = body.getTerminator()->getOperand(0).getDefiningOp();
  if (!reduceOp || !llvm::hasSingleElement(body.without_terminator()) ||
      reduceOp->getBlock() != &body || &body.front() != reduceOp ||
      reduceOp->getNumOperands() != 2) {
    return nullptr;
  }
  Value lhs = reduceOp->getOperand(0);
  Value rhs = reduceOp->getOperand(1);
  bool combinesArguments = llvm::is_contained(body.getArguments(), lhs) &&
                           llvm::is_contained(body.getArguments(), rhs) &&
                           lhs != rhs;
  return combinesArguments ? reduceOp : nullptr;
}

// Classifies a floating-point initial value of `reduceOp`.
static ScanInitHandling classifyFloatInit(Operation *reduceOp,
                                          const APFloat &x) {
  if (isa<mlir::stablehlo::AddOp>(reduceOp) && x.isPosZero()) {
    return ScanInitHandling::SeedFirstElement;
  }
  bool isIdentity =
      TypeSwitch<Operation *, bool>(reduceOp)
          .Case([&](mlir::stablehlo::AddOp) { return x.isZero(); })
          .Case([&](mlir::stablehlo::MulOp) { return x.isExactlyValue(1.0); })
          .Case([&](mlir::stablehlo::MaxOp) {
            return x.isInfinity() && x.isNegative();
          })
          .Case([&](mlir::stablehlo::MinOp) {
            return x.isInfinity() && !x.isNegative();
          })
          .Default(false);
  return isIdentity ? ScanInitHandling::Identity
                    : ScanInitHandling::Unsupported;
}

// Classifies an integer initial value of `reduceOp`.
static ScanInitHandling classifyIntegerInit(Operation *reduceOp, const APInt &x,
                                            bool isUnsigned) {
  bool isIdentity =
      TypeSwitch<Operation *, bool>(reduceOp)
          .Case<mlir::stablehlo::AddOp, mlir::stablehlo::OrOp,
                mlir::stablehlo::XorOp>([&](auto) { return x.isZero(); })
          .Case([&](mlir::stablehlo::MulOp) { return x.isOne(); })
          .Case([&](mlir::stablehlo::AndOp) { return x.isAllOnes(); })
          .Case([&](mlir::stablehlo::MaxOp) {
            return isUnsigned ? x.isZero() : x.isMinSignedValue();
          })
          .Case([&](mlir::stablehlo::MinOp) {
            return isUnsigned ? x.isAllOnes() : x.isMaxSignedValue();
          })
          .Default(false);
  return isIdentity ? ScanInitHandling::Identity
                    : ScanInitHandling::Unsupported;
}

// Classifies the initial value of a supported scalar reducer. Inclusive scans
// skip their initial value, so +0 must be combined with the first element:
// unlike -0, it is not an identity for addition of a negative zero.
static ScanInitHandling getScanInitHandling(Block &body, Value init) {
  auto initType = cast<RankedTensorType>(init.getType());
  if (initType.getRank() != 0 || body.getArgument(0).getType() != initType ||
      body.getArgument(1).getType() != initType) {
    return ScanInitHandling::Unsupported;
  }
  Operation *reduceOp = getSingleArgumentCombiner(body);
  DenseElementsAttr value;
  if (!reduceOp || !matchPattern(init, m_Constant(&value)) ||
      !value.isSplat()) {
    return ScanInitHandling::Unsupported;
  }
  Type elementType = value.getElementType();
  if (isa<FloatType>(elementType)) {
    return classifyFloatInit(reduceOp, value.getSplatValue<APFloat>());
  }
  if (!elementType.isIntOrIndex()) {
    return ScanInitHandling::Unsupported;
  }
  return classifyIntegerInit(reduceOp, value.getSplatValue<APInt>(),
                             elementType.isUnsignedInteger());
}

// Combines a +0 initializer with the first slice along the scan axis. Limiting
// the slice extent to at most one also preserves empty axes. Tensor insertion
// leaves the original input immutable and avoids interpreting a conditional
// for every element on VMVX. Seeding after reversal also handles suffix scans.
static Value createSeededScanInput(ConversionPatternRewriter &rewriter,
                                   Location loc, Value input, Value init,
                                   int64_t axis) {
  auto inputType = cast<RankedTensorType>(input.getType());
  int64_t rank = inputType.getRank();
  SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, input);
  if (std::optional<int64_t> size = getConstantIntValue(sizes[axis])) {
    sizes[axis] = rewriter.getIndexAttr(std::min(*size, int64_t{1}));
  } else {
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    sizes[axis] = rewriter.createOrFold<arith::MinUIOp>(
        loc, cast<Value>(sizes[axis]), one);
  }
  Value first = tensor::ExtractSliceOp::create(rewriter, loc, input, offsets,
                                               sizes, strides);
  auto firstType = cast<RankedTensorType>(first.getType());
  Value empty =
      tensor::EmptyOp::create(rewriter, loc, sizes, inputType.getElementType());
  SmallVector<AffineMap> maps{
      rewriter.getMultiDimIdentityMap(rank),
      AffineMap::get(rank, 0, {}, rewriter.getContext()),
      rewriter.getMultiDimIdentityMap(rank)};
  SmallVector<utils::IteratorType> iterators(rank,
                                             utils::IteratorType::parallel);
  Value seeded =
      linalg::GenericOp::create(
          rewriter, loc, firstType, ValueRange{first, init}, ValueRange{empty},
          maps, iterators,
          [](OpBuilder &builder, Location loc, ValueRange args) {
            Value sum = arith::AddFOp::create(builder, loc, args[1], args[0]);
            linalg::YieldOp::create(builder, loc, sum);
          })
          .getResult(0);
  return tensor::InsertSliceOp::create(rewriter, loc, seeded, input, offsets,
                                       sizes, strides);
}

// Builds an inclusive scan of `input` along `reduceAxis` seeded with `init`;
// a suffix scan reverses around it. `fillReducer` moves or clones the reducer
// into the scan region: a block of two 0-d tensors ending in stablehlo.return.
static Value
createReduceWindowScan(ConversionPatternRewriter &rewriter, Location loc,
                       Value input, Value init, int64_t reduceAxis,
                       bool isPostfix, ScanInitHandling initHandling,
                       llvm::function_ref<void(Region &)> fillReducer) {
  auto inputTy = cast<ShapedType>(input.getType());
  auto initTy = cast<ShapedType>(init.getType());
  llvm::SmallVector<Value> outputs;
  llvm::SmallVector<Value> outputDynDims;
  for (int i = 0; i < inputTy.getRank(); ++i) {
    if (inputTy.isDynamicDim(i)) {
      outputDynDims.push_back(
          rewriter.createOrFold<tensor::DimOp>(loc, input, i));
    }
  }

  llvm::SmallVector<int64_t> initDims;
  llvm::SmallVector<Value> initDynDims;
  for (int i = 0; i < inputTy.getRank(); ++i) {
    if (i == reduceAxis) {
      continue;
    }
    initDims.push_back(inputTy.getDimSize(i));
    if (ShapedType::isDynamic(initDims.back())) {
      initDynDims.push_back(
          rewriter.createOrFold<tensor::DimOp>(loc, input, i));
    }
  }

  outputs.push_back(tensor::EmptyOp::create(rewriter, loc, inputTy.getShape(),
                                            inputTy.getElementType(),
                                            outputDynDims));

  Value newInit = tensor::EmptyOp::create(rewriter, loc, initDims,
                                          initTy.getElementType(), initDynDims);

  SmallVector<AffineMap> indexingMaps{
      AffineMap::get(initDims.size(), /*symbolCount=*/0, {},
                     rewriter.getContext()),
      rewriter.getMultiDimIdentityMap(initDims.size())};
  SmallVector<utils::IteratorType> iterators(initDims.size(),
                                             utils::IteratorType::parallel);

  newInit = linalg::GenericOp::create(
                rewriter, loc, initTy.clone(initDims), ValueRange{init},
                ValueRange{newInit}, indexingMaps, iterators,
                [&](OpBuilder &b, Location loc, ValueRange args) {
                  linalg::YieldOp::create(b, loc, args[0]);
                })
                .getResult(0);
  outputs.push_back(newInit);

  llvm::SmallVector<Type> outputTys;
  for (auto output : outputs) {
    outputTys.push_back(output.getType());
  }

  // IREE::LinalgExt::ScanOp only supports purely inclusive (prefix) scans.
  // To support suffix (postfix) scans, we can reverse the input, perform a
  // prefix scan, and then reverse the output.
  auto createReverse = [&](Value val, int64_t axis) -> Value {
    auto valTy = llvm::cast<mlir::RankedTensorType>(val.getType());
    SmallVector<int64_t> dimensions;
    dimensions.push_back(axis);
    return mlir::stablehlo::ReverseOp::create(
        rewriter, loc, valTy, val, rewriter.getDenseI64ArrayAttr(dimensions));
  };
  Value scanInput = isPostfix ? createReverse(input, reduceAxis) : input;
  if (initHandling == ScanInitHandling::SeedFirstElement) {
    scanInput =
        createSeededScanInput(rewriter, loc, scanInput, init, reduceAxis);
  }

  auto scanOp = IREE::LinalgExt::ScanOp::create(
      rewriter, loc, outputTys, scanInput, outputs[0], outputs[1],
      rewriter.getI64IntegerAttr(reduceAxis), rewriter.getBoolAttr(true));

  fillReducer(scanOp.getRegion());

  // Handle the tensor<*> to * conversion:
  TypeConverter::SignatureConversion signatureConverter(2);
  signatureConverter.addInputs(0, inputTy.getElementType());
  signatureConverter.addInputs(1, initTy.getElementType());
  rewriter.applySignatureConversion(&scanOp.getRegion().front(),
                                    signatureConverter);

  Value result = scanOp.getResult(0);
  if (isPostfix) {
    result = createReverse(result, reduceAxis);
  }
  return result;
}

struct ScanOpConversion final
    : OpConversionPattern<mlir::stablehlo::ReduceWindowOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::ReduceWindowOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getWindowStrides() && !checkUnary(*op.getWindowStrides())) {
      return rewriter.notifyMatchFailure(op, "non-unary stride");
    }

    if (op.getWindowDilations() && !checkUnary(*op.getWindowDilations())) {
      return rewriter.notifyMatchFailure(op, "non-unary window dilations");
    }

    if (op.getBaseDilations() && !checkUnary(*op.getBaseDilations())) {
      return rewriter.notifyMatchFailure(op, "non-unary base dilations");
    }

    auto inputs = op.getInputs();
    if (inputs.size() != 1) {
      return rewriter.notifyMatchFailure(op, "more than one input");
    }

    auto input0 = inputs.front();
    auto input0Ty = cast<ShapedType>(input0.getType());
    auto init0 = op.getInitValues().front();
    Type elementType = input0Ty.getElementType();
    if (getElementTypeOrSelf(init0.getType()) != elementType ||
        getElementTypeOrSelf(op.getResult(0).getType()) != elementType) {
      return rewriter.notifyMatchFailure(
          op, "scan requires matching element types");
    }
    ScanInitHandling initHandling =
        getScanInitHandling(op.getBody().front(), init0);
    if (initHandling == ScanInitHandling::Unsupported) {
      return rewriter.notifyMatchFailure(op,
                                         "unsupported scan reducer or init");
    }

    auto window = llvm::to_vector(op.getWindowDimensions());
    llvm::SmallVector<int64_t, 4> reduceAxes;
    for (int i = 0, s = window.size(); i < s; ++i) {
      if (window[i] == 1) {
        continue;
      }
      if (window[i] == input0Ty.getDimSize(i)) {
        reduceAxes.push_back(i);
        continue;
      }

      // Arguably it's still beneficial across a partial window, but this
      // depends on performance characteristics.
      return rewriter.notifyMatchFailure(op, "not length-1 or full width");
    }

    if (reduceAxes.size() != 1) {
      return rewriter.notifyMatchFailure(op, "non singular reduction axis");
    }

    const int64_t reduceAxis = reduceAxes.front();

    if (!op.getPadding()) {
      return rewriter.notifyMatchFailure(op, "no padding values found");
    }

    auto padding = extract1DVector(*op.getPadding());
    if (padding.size() < reduceAxis * 2) {
      return rewriter.notifyMatchFailure(op, "no padding along reduction");
    }

    for (int i = 0, s = padding.size(); i < s; i += 2) {
      if (i == reduceAxis * 2) {
        continue;
      }
      if (padding[i] != 0 || padding[i + 1] != 0) {
        return rewriter.notifyMatchFailure(op,
                                           "padding along non-reduction axis");
      }
    }

    bool isPrefix =
        padding[reduceAxis * 2] == (input0Ty.getDimSize(reduceAxis) - 1) &&
        padding[reduceAxis * 2 + 1] == 0;
    bool isPostfix =
        padding[reduceAxis * 2] == 0 &&
        padding[reduceAxis * 2 + 1] == (input0Ty.getDimSize(reduceAxis) - 1);

    if (isPrefix == isPostfix) {
      return rewriter.notifyMatchFailure(op, "is not purely prefix or postfix");
    }

    Value result = createReduceWindowScan(
        rewriter, op.getLoc(), input0, init0, reduceAxis, isPostfix,
        initHandling, [&](Region &region) {
          rewriter.inlineRegionBefore(op.getRegion(), region, region.begin());
        });
    // The result can have less or more static shape information than the
    // input, even though a pure scan preserves its runtime extents.
    result = rewriter.createOrFold<tensor::CastOp>(
        op.getLoc(), op.getResult(0).getType(), result);
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// stablehlo.dynamic_reduce_window
//===----------------------------------------------------------------------===//

// An element of a shape operand: a constant, or the scalar holding it.
struct ShapeElement {
  std::optional<int64_t> constant;
  Value value;
};

// Returns element `linear` of `tensor` if a constant or from_elements builds
// it, or nullopt for any other producer.
static std::optional<ShapeElement> readLeafShapeElement(Value tensor,
                                                        int64_t linear) {
  DenseIntElementsAttr constant;
  if (matchPattern(tensor, m_Constant(&constant))) {
    return ShapeElement{constant.getValues<APInt>()[linear].getSExtValue(), {}};
  }
  auto fromElements = tensor.getDefiningOp<tensor::FromElementsOp>();
  if (!fromElements) {
    return std::nullopt;
  }
  Value scalar = fromElements.getElements()[linear];
  APInt value;
  if (matchPattern(scalar, m_ConstantInt(&value))) {
    return ShapeElement{value.getSExtValue(), {}};
  }
  return ShapeElement{std::nullopt, scalar};
}

// Moves `tensor` and `index` to the same element in the operand of a
// concatenate or reshape producer. Returns false for any other producer or a
// dynamic operand shape.
static bool stepToShapeSource(Value &tensor, SmallVectorImpl<int64_t> &index,
                              int64_t linear) {
  if (auto concat = tensor.getDefiningOp<mlir::stablehlo::ConcatenateOp>()) {
    int64_t dim = concat.getDimension();
    for (Value input : concat.getInputs()) {
      int64_t size = cast<ShapedType>(input.getType()).getDimSize(dim);
      if (ShapedType::isDynamic(size)) {
        return false;
      }
      if (index[dim] < size) {
        tensor = input;
        return true;
      }
      index[dim] -= size;
    }
    return false;
  }
  auto reshape = tensor.getDefiningOp<mlir::stablehlo::ReshapeOp>();
  if (!reshape) {
    return false;
  }
  tensor = reshape.getOperand();
  auto operandType = cast<RankedTensorType>(tensor.getType());
  if (!operandType.hasStaticShape()) {
    return false;
  }
  index.assign(delinearize(linear, computeStrides(operandType.getShape())));
  return true;
}

// Returns element `index` of the integer tensor `tensor` when only constants
// and data movement build it. Follow the producer chain iteratively because
// its length is independent of the IR's region nesting depth.
static std::optional<ShapeElement> getShapeElement(Value tensor,
                                                   ArrayRef<int64_t> indices) {
  SmallVector<int64_t> index(indices);
  while (true) {
    auto type = dyn_cast<RankedTensorType>(tensor.getType());
    if (!type || !type.hasStaticShape()) {
      return std::nullopt;
    }
    int64_t linear = linearize(index, computeStrides(type.getShape()));
    if (std::optional<ShapeElement> element =
            readLeafShapeElement(tensor, linear)) {
      return element;
    }
    if (!stepToShapeSource(tensor, index, linear)) {
      return std::nullopt;
    }
  }
}

// Strips casts and assumptions under which an i32 dimension size is exact.
static Value stripExactSizeCasts(Value value) {
  auto isWide = [](Type type) {
    return type.isIndex() || type.getIntOrFloatBitWidth() >= 32;
  };
  while (Operation *op = value.getDefiningOp()) {
    if (isa<arith::ExtSIOp, arith::ExtUIOp>(op) ||
        (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp>(op) &&
         isWide(op->getResult(0).getType()))) {
      value = op->getOperand(0);
    } else if (auto assume = dyn_cast<IREE::Util::AssumeIntOp>(op)) {
      value = assume.getOperand(cast<OpResult>(value).getResultNumber());
    } else {
      break;
    }
  }
  return value;
}

// Returns true when `element` is the extent of dimension `dim` of `tensor`.
static bool isDimSize(const ShapeElement &element, Value tensor, int64_t dim) {
  auto type = cast<RankedTensorType>(tensor.getType());
  if (element.constant) {
    return type.getDimSize(dim) == *element.constant;
  }
  auto stripTieShape = [](Value value) {
    while (auto tie = value.getDefiningOp<IREE::Flow::TensorTieShapeOp>()) {
      value = tie.getOperand();
    }
    return value;
  };
  Value size = stripExactSizeCasts(element.value);
  if (auto dimOp = size.getDefiningOp<tensor::DimOp>()) {
    return dimOp.getConstantIndex() == dim &&
           stripTieShape(dimOp.getSource()) == stripTieShape(tensor);
  }
  auto tie = tensor.getDefiningOp<IREE::Flow::TensorTieShapeOp>();
  return tie && type.isDynamicDim(dim) &&
         stripExactSizeCasts(
             tie.getDynamicDims()[type.getDynamicDimIndex(dim)]) == size;
}

// Returns true when `element` is one less than the extent of dimension `dim`.
static bool isDimSizeMinusOne(const ShapeElement &element, Value tensor,
                              int64_t dim) {
  if (element.constant) {
    int64_t size = cast<RankedTensorType>(tensor.getType()).getDimSize(dim);
    return ShapedType::isStatic(size) && size - 1 == *element.constant;
  }
  auto isConstant = [](Value value, int64_t expected) {
    APInt constant;
    return matchPattern(value, m_ConstantInt(&constant)) &&
           constant.trySExtValue() == expected;
  };
  Value value = stripExactSizeCasts(element.value);
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    for (auto [size, offset] : {std::pair(add.getLhs(), add.getRhs()),
                                std::pair(add.getRhs(), add.getLhs())}) {
      if (isConstant(offset, -1) &&
          isDimSize({std::nullopt, size}, tensor, dim)) {
        return true;
      }
    }
  }
  auto sub = value.getDefiningOp<arith::SubIOp>();
  return sub && isConstant(sub.getRhs(), 1) &&
         isDimSize({std::nullopt, sub.getLhs()}, tensor, dim);
}

// The scan JAX emits as stablehlo.dynamic_reduce_window for a cumulative
// reduction over a symbolic axis.
struct DynamicReduceWindowScan {
  int64_t axis;
  bool isPostfix;
  func::FuncOp reducer;
  ScanInitHandling initHandling;
};

// Returns whether `element` is the constant `value`.
static bool isConstantShapeElement(std::optional<ShapeElement> element,
                                   int64_t value) {
  return element && element->constant == value;
}

// Returns the scalar reducer `op` calls when it combines two values of
// `initType` in one block.
static func::FuncOp getScalarReducer(mlir::stablehlo::CustomCallOp op,
                                     RankedTensorType initType) {
  auto reducer = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      op, cast<FlatSymbolRefAttr>(op.getCalledComputations()[0]));
  if (!reducer || reducer.isExternal() || !reducer.getBody().hasOneBlock() ||
      reducer.getFunctionType() != FunctionType::get(op.getContext(),
                                                     {initType, initType},
                                                     {initType})) {
    return {};
  }
  return reducer;
}

// Returns whether the window dimension, stride and dilation operands are
// signless integer vectors of `rank` elements and the padding a `rank`x2
// matrix of them.
static bool hasWindowOperandShapes(mlir::stablehlo::CustomCallOp op,
                                   int64_t rank) {
  auto hasShape = [](Value value, ArrayRef<int64_t> shape) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    return type && type.getShape() == shape &&
           type.getElementType().isSignlessInteger();
  };
  return llvm::all_of(op->getOperands().slice(2, 4),
                      [&](Value value) { return hasShape(value, {rank}); }) &&
         hasShape(op.getOperand(6), {rank, 2});
}

// Returns whether every element of the `rank`-element vector `shape` is 1.
static bool isAllOnesShape(Value shape, int64_t rank) {
  return llvm::all_of(llvm::seq<int64_t>(rank), [&](int64_t i) {
    return isConstantShapeElement(getShapeElement(shape, {i}), 1);
  });
}

// Returns the only axis whose window is not 1, if that window spans the whole
// extent of `input` along it.
static std::optional<int64_t> getFullWindowAxis(Value window, Value input) {
  std::optional<int64_t> axis;
  for (int64_t i = 0, rank = cast<RankedTensorType>(input.getType()).getRank();
       i < rank; ++i) {
    std::optional<ShapeElement> size = getShapeElement(window, {i});
    if (isConstantShapeElement(size, 1)) {
      continue;
    }
    if (axis || !size || !isDimSize(*size, input, i)) {
      return std::nullopt;
    }
    axis = i;
  }
  return axis;
}

// Returns whether `padding` is zero on both sides of every axis except
// `axis`.
static bool isUnpaddedOutside(Value padding, int64_t axis, int64_t rank) {
  return llvm::all_of(llvm::seq<int64_t>(rank), [&](int64_t i) {
    return i == axis ||
           (isConstantShapeElement(getShapeElement(padding, {i, 0}), 0) &&
            isConstantShapeElement(getShapeElement(padding, {i, 1}), 0));
  });
}

// Returns whether the scan along `axis` runs from the end, given `size - 1`
// padding on exactly one side: low padding makes a prefix scan, high padding
// a postfix scan.
static std::optional<bool> matchScanDirection(Value padding, Value input,
                                              int64_t axis) {
  std::optional<ShapeElement> low = getShapeElement(padding, {axis, 0});
  std::optional<ShapeElement> high = getShapeElement(padding, {axis, 1});
  if (!low || !high) {
    return std::nullopt;
  }
  if (isDimSizeMinusOne(*low, input, axis) && isConstantShapeElement(high, 0)) {
    return false;
  }
  if (isConstantShapeElement(low, 0) && isDimSizeMinusOne(*high, input, axis)) {
    return true;
  }
  return std::nullopt;
}

// Matches one input with unit strides and dilations, a window spanning one
// axis and of size one elsewhere, and `size - 1` padding on one side of that
// axis only.
static std::optional<DynamicReduceWindowScan>
matchDynamicReduceWindowScan(mlir::stablehlo::CustomCallOp op) {
  if (op.getCallTargetName() != "stablehlo.dynamic_reduce_window" ||
      op.getNumOperands() != 7 || op.getNumResults() != 1 ||
      op.getCalledComputations().size() != 1) {
    return std::nullopt;
  }
  Value input = op.getOperand(0);
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto initType = dyn_cast<RankedTensorType>(op.getOperand(1).getType());
  if (!inputType || !initType || initType.getRank() != 0 ||
      initType.getElementType() != inputType.getElementType() ||
      op.getResult(0).getType() != inputType) {
    return std::nullopt;
  }
  func::FuncOp reducer = getScalarReducer(op, initType);
  if (!reducer) {
    return std::nullopt;
  }
  int64_t rank = inputType.getRank();
  ScanInitHandling initHandling =
      getScanInitHandling(reducer.getBody().front(), op.getOperand(1));
  if (initHandling == ScanInitHandling::Unsupported ||
      !hasWindowOperandShapes(op, rank) ||
      !llvm::all_of(op->getOperands().slice(3, 3),
                    [&](Value shape) { return isAllOnesShape(shape, rank); })) {
    return std::nullopt;
  }
  std::optional<int64_t> axis = getFullWindowAxis(op.getOperand(2), input);
  if (!axis || !isUnpaddedOutside(op.getOperand(6), *axis, rank)) {
    return std::nullopt;
  }
  std::optional<bool> isPostfix =
      matchScanDirection(op.getOperand(6), input, *axis);
  if (!isPostfix) {
    return std::nullopt;
  }
  return DynamicReduceWindowScan{*axis, *isPostfix, reducer, initHandling};
}

struct DynamicReduceWindowScanConversion final
    : OpConversionPattern<mlir::stablehlo::CustomCallOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::CustomCallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<DynamicReduceWindowScan> scan =
        matchDynamicReduceWindowScan(op);
    if (!scan) {
      return rewriter.notifyMatchFailure(op, "not a scan window");
    }
    Value result = createReduceWindowScan(
        rewriter, op.getLoc(), op.getOperand(0), op.getOperand(1), scan->axis,
        scan->isPostfix, scan->initHandling, [&](Region &region) {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.cloneRegionBefore(scan->reducer.getBody(), region,
                                     region.end());
          Operation *terminator = region.front().getTerminator();
          rewriter.setInsertionPoint(terminator);
          rewriter.replaceOpWithNewOp<mlir::stablehlo::ReturnOp>(
              terminator, terminator->getOperands());
        });
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// TopkOp
//===----------------------------------------------------------------------===//

struct TopkOpConversion final : OpConversionPattern<chlo::TopKOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(chlo::TopKOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value operand = adaptor.getOperand();

    auto inputValuesType = dyn_cast<ShapedType>(operand.getType());
    auto outputValuesType = dyn_cast<ShapedType>(op.getValues().getType());
    auto outputIndicesType = dyn_cast<ShapedType>(op.getIndices().getType());
    if (!inputValuesType || !outputValuesType || !outputIndicesType) {
      return rewriter.notifyMatchFailure(
          op, "Input and output must be of ShapedType");
    }

    Type valueElementType = inputValuesType.getElementType();
    Type indicesElementType = outputIndicesType.getElementType();
    // Only handle integer types for indices. Index type is not supported.
    if (!isa<IntegerType>(indicesElementType)) {
      return rewriter.notifyMatchFailure(
          op, "Output indices must be of integer type.");
    }

    // Create and initialize output tensors for LinalgExt TopK results
    // Define the output types based on the results of CHLO TopK
    SmallVector<OpFoldResult> mixedSizes =
        tensor::getMixedSizes(rewriter, loc, adaptor.getOperand());
    mixedSizes.back() = rewriter.getIndexAttr(adaptor.getK());
    Value emptyTensorOutputValues = mlir::tensor::EmptyOp::create(
        rewriter, loc, mixedSizes, valueElementType);
    Value emptyTensorOutputIndices = mlir::tensor::EmptyOp::create(
        rewriter, loc, mixedSizes, indicesElementType);
    // Initialize indices to 0 and values to negative infinity
    TypedAttr negInfAttr;
    if (auto intType = dyn_cast<IntegerType>(valueElementType)) {
      negInfAttr = rewriter.getIntegerAttr(
          intType, APInt::getSignedMinValue(intType.getWidth()));
    } else {
      auto negApFloat =
          APFloat::getInf(cast<FloatType>(valueElementType).getFloatSemantics(),
                          /*Negative=*/true);
      negInfAttr = rewriter.getFloatAttr(valueElementType, negApFloat);
    }
    Value negInf = arith::ConstantOp::create(rewriter, loc, negInfAttr);
    TypedAttr posInfAttr = rewriter.getIntegerAttr(
        indicesElementType, APInt::getSignedMaxValue(32));
    Value posInf = arith::ConstantOp::create(rewriter, loc, posInfAttr);
    Value negInfTensor =
        linalg::FillOp::create(rewriter, loc, negInf, emptyTensorOutputValues)
            .result();
    Value posInfTensor =
        linalg::FillOp::create(rewriter, loc, posInf, emptyTensorOutputIndices)
            .result();

    // Replace the CHLO TopK with LinalgExt TopK
    uint64_t kDim = inputValuesType.getRank() - 1;
    SmallVector<Type> newResultTypes;
    newResultTypes.push_back(outputValuesType.cloneWith(
        outputValuesType.getShape(), valueElementType));
    for (int i = 1; i < op->getResultTypes().size(); i++) {
      newResultTypes.push_back(op->getResultTypes()[i]);
    }
    auto topkOp = rewriter.replaceOpWithNewOp<IREE::LinalgExt::TopkOp>(
        op, newResultTypes, /*values=*/operand, /*indices=*/Value(),
        /*output_values=*/negInfTensor, /*output_indices=*/posInfTensor, kDim);

    // Define the region of TopK with a GT comparison
    llvm::Repeated<Type> types(2, valueElementType);
    SmallVector<Location> locations(2, loc);
    Block *block =
        rewriter.createBlock(&topkOp.getRegion(), {}, types, locations);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(block);
      Value lhs = block->getArgument(0);
      Value rhs = block->getArgument(1);
      Value condition;
      if (isa<IntegerType>(valueElementType)) {
        condition = arith::CmpIOp::create(rewriter, loc,
                                          arith::CmpIPredicate::sge, lhs, rhs);
      } else {
        condition = arith::CmpFOp::create(rewriter, loc,
                                          arith::CmpFPredicate::OGT, lhs, rhs);
      }
      IREE::LinalgExt::YieldOp::create(rewriter, loc, condition);
    }

    return success();
  }
};

// Converts StableHLO ops on 0-d tensors inside LinalgExt op regions.
static void populateLinalgExtRegionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns,
    llvm::DenseSet<OperationName> *scalarRegionRoots = nullptr) {
  size_t numEarlierPatterns = patterns->getNativePatterns().size();
  // FIXME: It shouldn't be necessary to list every matching StableHlo op
  // here, especially since they're already listed in
  // populateStableHloToLinalgConversionPattern and in
  // StableHloOpToStdScalarOp. These lists are all the same. Can we leverage
  // SFINAE here?
  patterns->add<
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::AbsOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::AddOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::AndOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::Atan2Op>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::BitcastConvertOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::CeilOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ClampOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::CompareOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ComplexOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ConvertOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::CosineOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::DivOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ExpOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::Expm1Op>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::FloorOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ImagOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::IsFiniteOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::LogOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::LogisticOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::Log1pOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::MaxOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::MinOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::MulOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::NegOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::NotOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::OrOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::PowOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::RealOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::RemOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::RsqrtOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::SelectOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ShiftLeftOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ShiftRightArithmeticOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::ShiftRightLogicalOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::SignOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::SineOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::SqrtOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::SubtractOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::TanhOp>,
      LinalgExtRegionHLOOpConversion<mlir::stablehlo::XorOp>,
      LinalgExtRegionReturnOpConversion>(typeConverter, context);
  if (scalarRegionRoots) {
    for (const auto &pattern :
         llvm::drop_begin(patterns->getNativePatterns(), numEarlierPatterns)) {
      if (auto root = pattern->getRootKind()) {
        scalarRegionRoots->insert(*root);
      }
    }
  }
}

static void populateStableHloToLinalgExtConversionPatternsImpl(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns,
    llvm::DenseSet<OperationName> *scalarRegionRoots = nullptr) {
  patterns
      ->add<ScanOpConversion, SortOpConversion, ScatterOpConversion,
            SelectAndScatterOpConversion, FftOpConversion, CholeskyOpConversion,
            TriangularSolveOpConversion, ReverseOpConversion, TopkOpConversion>(
          typeConverter, context);
  populateLinalgExtRegionPatterns(context, typeConverter, patterns,
                                  scalarRegionRoots);
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//
struct ConvertStableHloToLinalgExt final
    : impl::ConvertStableHloToLinalgExtBase<ConvertStableHloToLinalgExt> {
  using ConvertStableHloToLinalgExtBase::ConvertStableHloToLinalgExtBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::LinalgExt::IREELinalgExtDialect,
                    linalg::LinalgDialect, IREE::Flow::FlowDialect,
                    mlir::cf::ControlFlowDialect, mlir::math::MathDialect,
                    mlir::arith::ArithDialect, complex::ComplexDialect,
                    scf::SCFDialect, tensor::TensorDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    if (failed(verifySupportedFftLengths(getOperation()))) {
      return signalPassFailure();
    }
    // A scatter is not illegal, so a declined general lowering must fail here
    // rather than leave the scatter behind after its diagnostic.
    WalkResult unsupportedScatter =
        getOperation().walk([](mlir::stablehlo::ScatterOp op) {
          if (ScatterOpConversion::takesWholeWindowPath(op)) {
            return WalkResult::advance();
          }
          if (const char *blocker =
                  ScatterOpConversion::getGeneralScatterBlocker(op)) {
            op.emitError(blocker);
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
    if (unsupportedScatter.wasInterrupted()) {
      return signalPassFailure();
    }

    // Quantized Cholesky must be decomposed by preprocessing first.
    WalkResult quantizedFactorization =
        getOperation().walk([](mlir::stablehlo::CholeskyOp op) {
          if (isa<quant::QuantizedType>(
                  getElementTypeOrSelf(op.getA().getType()))) {
            op.emitError("cholesky with quantized types requires quantized "
                         "preprocessing");
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
    if (quantizedFactorization.wasInterrupted()) {
      return signalPassFailure();
    }

    RewritePatternSet patterns(context);

    StableHloToStdTypeConverter typeConverter;
    llvm::DenseSet<OperationName> scalarRegionRoots;
    populateStableHloToLinalgExtConversionPatternsImpl(
        context, typeConverter, &patterns, &scalarRegionRoots);

    ConversionTarget target(getContext());
    target.addLegalDialect<
        IREE::LinalgExt::IREELinalgExtDialect, linalg::LinalgDialect,
        IREE::Flow::FlowDialect, mlir::cf::ControlFlowDialect,
        mlir::math::MathDialect, mlir::arith::ArithDialect, scf::SCFDialect,
        tensor::TensorDialect, complex::ComplexDialect>();
    // Reducer control flow must carry scalars too. Leaving tensor-valued guards
    // here would introduce rank-zero buffers with incompatible branch layouts.
    // Keep structural operations outside LinalgExt regions at tensor level.
    scf::populateSCFStructuralTypeConversions(typeConverter, patterns);
    target.addDynamicallyLegalOp<scf::ForOp, scf::IfOp, scf::WhileOp,
                                 scf::ConditionOp, scf::IndexSwitchOp,
                                 scf::ExecuteRegionOp>(
        [&typeConverter](Operation *op) {
          return !isNestedInLinalgExtOp(op) || typeConverter.isLegal(op);
        });
    target.addDynamicallyLegalOp<scf::YieldOp>(
        [&typeConverter](scf::YieldOp op) {
          if (!isNestedInLinalgExtOp(op) ||
              !isa<scf::ForOp, scf::IfOp, scf::WhileOp, scf::IndexSwitchOp,
                   scf::ExecuteRegionOp>(op->getParentOp())) {
            return true;
          }
          return typeConverter.isLegal(op.getOperands());
        });
    // Scatter is not marked illegal: ScatterOpConversion converts every
    // scatter, and the walk above fails the pass for those it must reject.
    // Other supported operations must use their dedicated lowering.
    target.addIllegalOp<mlir::stablehlo::SelectAndScatterOp,
                        mlir::stablehlo::SortOp, mlir::stablehlo::FftOp,
                        mlir::stablehlo::ReverseOp, mlir::stablehlo::CholeskyOp,
                        mlir::stablehlo::TriangularSolveOp>();
    // FFT conversion creates complex ops which will be converted by the normal
    // StableHlo lowering, but these should still be converted if present inside
    // other linalg_ext op regions.
    target.addDynamicallyLegalOp<mlir::stablehlo::ComplexOp>(
        [](mlir::stablehlo::ComplexOp complexOp) {
          return !isNestedInLinalgExtOp(complexOp);
        });
    // Keep registered conversions eligible for matching. Other region
    // operations retain their normal lowering.
    target.markUnknownOpDynamicallyLegal(
        [scalarRegionRoots = std::move(scalarRegionRoots)](
            Operation *op) -> std::optional<bool> {
          bool isRegionScalarPattern =
              scalarRegionRoots.contains(op->getName());
          if (!isRegionScalarPattern) {
            return isInBodyOfLinalgExtOps(op) ? std::optional<bool>(true)
                                              : std::nullopt;
          }
          if (!isNestedInLinalgExtOp(op)) {
            return true;
          }
          if (llvm::any_of(op->getResultTypes(), [](Type type) {
                auto tensorType = dyn_cast<RankedTensorType>(type);
                return tensorType && tensorType.getRank() != 0;
              })) {
            return true;
          }
          return std::nullopt;
        });
    // We deliberately allow unrealized casts to persist. These should fall away
    // when the rest of StableHlo is converted.
    target.addLegalOp<UnrealizedConversionCastOp>();

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
// A module pass: the custom call names its reducer by symbol, so lowering it
// reads a sibling function.
struct LegalizeDynamicReduceWindow final
    : impl::LegalizeDynamicReduceWindowBase<LegalizeDynamicReduceWindow> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<IREE::LinalgExt::IREELinalgExtDialect, linalg::LinalgDialect,
                mlir::math::MathDialect, mlir::arith::ArithDialect,
                complex::ComplexDialect, tensor::TensorDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    StableHloToStdTypeConverter typeConverter;
    RewritePatternSet patterns(context);
    patterns.add<DynamicReduceWindowScanConversion>(typeConverter, context);
    populateLinalgExtRegionPatterns(context, typeConverter, &patterns);

    // Bodies of LinalgExt ops created earlier are left to the general
    // lowering, which handles ops the scan's body patterns do not.
    llvm::DenseSet<Operation *> earlierOps;
    getOperation().walk([&](Operation *op) {
      if (isa<IREE::LinalgExt::IREELinalgExtDialect>(op->getDialect())) {
        earlierOps.insert(op);
      }
    });
    ConversionTarget target(*context);
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addDynamicallyLegalDialect<mlir::stablehlo::StablehloDialect>(
        [&](Operation *op) {
          return !isInBodyOfLinalgExtOps(op) ||
                 earlierOps.contains(op->getParentRegion()->getParentOp());
        });
    target.addDynamicallyLegalOp<mlir::stablehlo::CustomCallOp>(
        [](mlir::stablehlo::CustomCallOp op) {
          return !matchDynamicReduceWindowScan(op);
        });
    target.addLegalOp<UnrealizedConversionCastOp>();
    // Track reducer candidates before conversion removes their call sites.
    llvm::SetVector<func::FuncOp> reducers;
    getOperation().walk([&](mlir::stablehlo::CustomCallOp op) {
      if (std::optional<DynamicReduceWindowScan> scan =
              matchDynamicReduceWindowScan(op)) {
        reducers.insert(scan->reducer);
      }
    });
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      return signalPassFailure();
    }
    for (func::FuncOp reducer : reducers) {
      if (reducer.isPrivate() &&
          SymbolTable::symbolKnownUseEmpty(reducer, getOperation())) {
        reducer.erase();
      }
    }
  }
};
} // namespace

void populateStableHloToLinalgExtConversionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns) {
  populateStableHloToLinalgExtConversionPatternsImpl(context, typeConverter,
                                                     patterns);
}

} // namespace mlir::iree_compiler::stablehlo
