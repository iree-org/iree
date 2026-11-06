// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Implements IREE-specific logic for lowering StableHLO collective ops to Flow
// dialect ops.

#include <limits>
#include <type_traits>
#include <variant>

#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Flow/IR/FlowTypes.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Utils/IntegerSet.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/ReplicaGroupUtils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

// StableHLO collective operations are lowered to Flow collectives. Replica
// groups are represented by channel splits, and all-reduce uses native Flow
// reductions when possible or an ordered all-gather fold for supported generic
// reducers.

static std::optional<IREE::Flow::CollectiveReductionOp>
convertToFlowCollectiveReductionOp(const Operation &op) {
  if (isa<mlir::stablehlo::AddOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionSum;
  }
  if (isa<mlir::stablehlo::MulOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionProduct;
  }
  if (isa<mlir::stablehlo::MinOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionMinimum;
  }
  if (isa<mlir::stablehlo::MaxOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionMaximum;
  }
  // TODO: we may be able to detect an average operation and convert it
  // into IREE::Flow::CollectiveReductionOp::ReductionAverage.
  return std::nullopt;
}

static std::optional<IREE::Flow::CollectiveReductionOp>
convertToFlowBitwiseAllReduceOp(const Operation &op) {
  if (isa<mlir::stablehlo::AndOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionMinimum;
  }
  if (isa<mlir::stablehlo::OrOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionMaximum;
  }
  if (isa<mlir::stablehlo::XorOp>(op)) {
    return IREE::Flow::CollectiveReductionOp::ReductionSum;
  }
  return std::nullopt;
}

static Value createAllReduceBitPlanes(Location loc, Value input,
                                      int64_t bitWidth, Type transportType,
                                      OpBuilder &builder) {
  auto inputType = cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> planeShape(inputType.getShape());
  planeShape.push_back(bitWidth);
  auto planeType = RankedTensorType::get(planeShape, transportType);

  SmallVector<Value> dynamicExtents =
      tensor::createDynamicDimValues(builder, loc, input);
  auto sourceElementType = cast<IntegerType>(inputType.getElementType());
  int64_t rank = inputType.getRank();
  SmallVector<AffineExpr> inputExprs;
  SmallVector<AffineExpr> outputExprs;
  for (int64_t dim = 0; dim < rank; ++dim) {
    inputExprs.push_back(builder.getAffineDimExpr(dim));
    outputExprs.push_back(builder.getAffineDimExpr(dim));
  }
  outputExprs.push_back(builder.getAffineDimExpr(rank));
  auto inputMap = AffineMap::get(rank + 1, 0, inputExprs, builder.getContext());
  auto outputMap =
      AffineMap::get(rank + 1, 0, outputExprs, builder.getContext());
  SmallVector<utils::IteratorType> iterators(rank + 1,
                                             utils::IteratorType::parallel);
  Value empty =
      tensor::EmptyOp::create(builder, loc, planeType, dynamicExtents);
  return linalg::GenericOp::create(
             builder, loc, TypeRange{planeType}, ValueRange{input}, empty,
             SmallVector<AffineMap>{inputMap, outputMap}, iterators,
             [&](OpBuilder &bodyBuilder, Location bodyLoc, ValueRange args) {
               Value bitIndex =
                   linalg::IndexOp::create(bodyBuilder, bodyLoc, rank);
               bitIndex = arith::IndexCastOp::create(
                   bodyBuilder, bodyLoc, sourceElementType, bitIndex);
               Value shifted = arith::ShRUIOp::create(bodyBuilder, bodyLoc,
                                                      args[0], bitIndex);
               Value one = arith::ConstantOp::create(
                   bodyBuilder, bodyLoc, sourceElementType,
                   bodyBuilder.getIntegerAttr(sourceElementType, 1));
               Value bit =
                   arith::AndIOp::create(bodyBuilder, bodyLoc, shifted, one);
               bit = convertScalarToDtype(bodyBuilder, bodyLoc, bit,
                                          transportType,
                                          /*isUnsignedCast=*/true);
               linalg::YieldOp::create(bodyBuilder, bodyLoc, bit);
             })
      .getResult(0);
}

static Value reconstructAllReduceInteger(Location loc, Value bitPlanes,
                                         RankedTensorType resultType,
                                         bool isXor, OpBuilder &builder) {
  int64_t rank = resultType.getRank();
  Type elementType = resultType.getElementType();
  auto integerType = cast<IntegerType>(elementType);

  SmallVector<Value> dynamicExtents =
      tensor::createDynamicDimValues(builder, loc, bitPlanes);
  Value empty =
      tensor::EmptyOp::create(builder, loc, resultType, dynamicExtents);
  Value zero = arith::ConstantOp::create(
      builder, loc, elementType, builder.getIntegerAttr(elementType, 0));
  Value init = linalg::FillOp::create(builder, loc, zero, empty).getResult(0);

  SmallVector<AffineExpr> planeExprs;
  SmallVector<AffineExpr> resultExprs;
  for (int64_t dim = 0; dim < rank; ++dim) {
    planeExprs.push_back(builder.getAffineDimExpr(dim));
    resultExprs.push_back(builder.getAffineDimExpr(dim));
  }
  planeExprs.push_back(builder.getAffineDimExpr(rank));
  auto planeMap = AffineMap::get(rank + 1, 0, planeExprs, builder.getContext());
  auto resultMap =
      AffineMap::get(rank + 1, 0, resultExprs, builder.getContext());
  SmallVector<utils::IteratorType> iterators(rank,
                                             utils::IteratorType::parallel);
  iterators.push_back(utils::IteratorType::reduction);

  return linalg::GenericOp::create(
             builder, loc, TypeRange{resultType}, ValueRange{bitPlanes}, init,
             SmallVector<AffineMap>{planeMap, resultMap}, iterators,
             [&](OpBuilder &bodyBuilder, Location bodyLoc, ValueRange args) {
               Value bit = args[0];
               auto transportType = cast<IntegerType>(bit.getType());
               if (isXor) {
                 Value one = arith::ConstantOp::create(
                     bodyBuilder, bodyLoc, transportType,
                     bodyBuilder.getIntegerAttr(transportType, 1));
                 bit = arith::AndIOp::create(bodyBuilder, bodyLoc, bit, one);
               }
               bit =
                   convertScalarToDtype(bodyBuilder, bodyLoc, bit, integerType,
                                        /*isUnsignedCast=*/true);
               Value bitIndex =
                   linalg::IndexOp::create(bodyBuilder, bodyLoc, rank);
               bitIndex = arith::IndexCastOp::create(bodyBuilder, bodyLoc,
                                                     integerType, bitIndex);
               Value contribution =
                   arith::ShLIOp::create(bodyBuilder, bodyLoc, bit, bitIndex);
               Value result = arith::OrIOp::create(bodyBuilder, bodyLoc,
                                                   args[1], contribution);
               linalg::YieldOp::create(bodyBuilder, bodyLoc, result);
             })
      .getResult(0);
}

// StableHLO uses signless integers for signed values and uiN for unsigned
// values. Flow's collective type attribute requires explicit signedness.
static IREE::Flow::CollectiveElementTypeAttr
getStableHloCollectiveElementTypeAttr(RankedTensorType type) {
  Type elementType = type.getElementType();
  if (auto integerType = dyn_cast<IntegerType>(elementType);
      integerType && integerType.isSignless()) {
    elementType = IntegerType::get(type.getContext(), integerType.getWidth(),
                                   IntegerType::Signed);
  }
  auto collectiveElementType =
      IREE::Flow::convertToFlowCollectiveElementType(elementType);
  if (!collectiveElementType) {
    return {};
  }
  return IREE::Flow::CollectiveElementTypeAttr::get(type.getContext(),
                                                    *collectiveElementType);
}

// A value re-encoded for flow collectives: one tensor, or the real and
// imaginary parts of a complex tensor, each of a flow collective element type.
struct CollectiveTransport {
  SmallVector<Value> parts;
  IREE::Flow::CollectiveElementTypeAttr elementType;
};

// How encodeCollectiveTransport moves a value.
enum class TransportKind {
  // As it is, in a flow collective element type.
  Native,
  // As its real and imaginary parts, each native.
  ComplexParts,
  // A bool or sub-byte integer widened to a byte.
  Byte,
  // A float of at most 8 bits as its bits in a byte.
  FloatBits,
};

// Returns how a value of StableHLO type |type| moves, or nullopt when it
// cannot.
static std::optional<TransportKind> getTransportKind(RankedTensorType type) {
  if (getStableHloCollectiveElementTypeAttr(type)) {
    return TransportKind::Native;
  }
  Type elementType = type.getElementType();
  if (auto complexType = dyn_cast<ComplexType>(elementType)) {
    if (getStableHloCollectiveElementTypeAttr(
            type.clone(complexType.getElementType()))) {
      return TransportKind::ComplexParts;
    }
    return std::nullopt;
  }
  if (auto integerType = dyn_cast<IntegerType>(elementType);
      integerType && integerType.getWidth() < 8) {
    return TransportKind::Byte;
  }
  if (auto floatType = dyn_cast<FloatType>(elementType);
      floatType && floatType.getWidth() <= 8) {
    return TransportKind::FloatBits;
  }
  return std::nullopt;
}

// Storage conversion may erase integer signedness, but it must retain the
// logical element's width and floating encoding for collective transport.
static bool hasCompatibleCollectiveStorage(Type storage, Type logical) {
  if (storage == logical) {
    return true;
  }
  auto storageInteger = dyn_cast<IntegerType>(storage);
  auto logicalInteger = dyn_cast<IntegerType>(logical);
  return storageInteger && logicalInteger &&
         storageInteger.getWidth() == logicalInteger.getWidth();
}

// A read-only transport decision. Types describe existing or future tensors;
// no IR is created until emitCollectiveTransport consumes this plan.
struct CollectiveTransportPlan {
  TransportKind kind;
  IREE::Flow::CollectiveElementTypeAttr elementType;
  RankedTensorType storageType;
  RankedTensorType bitType;
};

static FailureOr<CollectiveTransportPlan>
analyzeCollectiveTransport(RankedTensorType valueType,
                           RankedTensorType logicalType) {
  auto kind = getTransportKind(logicalType);
  if (!kind) {
    return failure();
  }
  Type elementType = valueType.getElementType();
  Type logicalElementType = logicalType.getElementType();
  if (!hasCompatibleCollectiveStorage(elementType, logicalElementType)) {
    return failure();
  }
  auto byteType = valueType.clone(IntegerType::get(valueType.getContext(), 8));
  auto byteAttr = IREE::Flow::CollectiveElementTypeAttr::get(
      valueType.getContext(), IREE::Flow::CollectiveElementType::Uint8);
  switch (*kind) {
  case TransportKind::Native:
    return CollectiveTransportPlan{
        *kind,
        getStableHloCollectiveElementTypeAttr(logicalType),
        valueType,
        {}};
  case TransportKind::ComplexParts: {
    auto complexType = dyn_cast<ComplexType>(elementType);
    if (!complexType) {
      return failure();
    }
    auto partType = valueType.clone(complexType.getElementType());
    return CollectiveTransportPlan{
        *kind,
        getStableHloCollectiveElementTypeAttr(
            logicalType.clone(complexType.getElementType())),
        partType,
        {}};
  }
  case TransportKind::Byte:
    return CollectiveTransportPlan{*kind, byteAttr, byteType, {}};
  case TransportKind::FloatBits: {
    auto floatType = dyn_cast<FloatType>(elementType);
    if (!floatType) {
      return failure();
    }
    auto bitType = valueType.clone(
        IntegerType::get(valueType.getContext(), floatType.getWidth()));
    return CollectiveTransportPlan{*kind, byteAttr, byteType, bitType};
  }
  }
  llvm_unreachable("unhandled transport kind");
}

// Encodes a previously validated value for data movement. Complex values split
// into components; sub-byte integers widen; narrow floats move as bits.
static CollectiveTransport
emitCollectiveTransport(Location loc, Value value,
                        const CollectiveTransportPlan &plan,
                        OpBuilder &builder) {
  switch (plan.kind) {
  case TransportKind::Native:
    return {{value}, plan.elementType};
  case TransportKind::ComplexParts: {
    Value real =
        mlir::stablehlo::RealOp::create(builder, loc, plan.storageType, value);
    Value imag =
        mlir::stablehlo::ImagOp::create(builder, loc, plan.storageType, value);
    return {{real, imag}, plan.elementType};
  }
  case TransportKind::Byte:
    return {{arith::ExtUIOp::create(builder, loc, plan.storageType, value)},
            plan.elementType};
  case TransportKind::FloatBits: {
    Value bits = arith::BitcastOp::create(builder, loc, plan.bitType, value);
    if (plan.bitType.getElementTypeBitWidth() < 8) {
      bits = arith::ExtUIOp::create(builder, loc, plan.storageType, bits);
    }
    return {{bits}, plan.elementType};
  }
  }
  llvm_unreachable("unhandled transport kind");
}

// Compatibility entry point for collective patterns that do not retain plans.
static FailureOr<CollectiveTransport>
encodeCollectiveTransport(Location loc, Value value,
                          RankedTensorType logicalType, OpBuilder &builder) {
  auto plan = analyzeCollectiveTransport(
      cast<RankedTensorType>(value.getType()), logicalType);
  if (failed(plan)) {
    return failure();
  }
  return emitCollectiveTransport(loc, value, *plan, builder);
}

// Rebuilds a value with |elementType| elements from the moved |parts| of a
// value encoded by encodeCollectiveTransport.
static Value decodeCollectiveTransport(Location loc, ValueRange parts,
                                       Type elementType, OpBuilder &builder) {
  Value part = parts.front();
  auto resultType = cast<RankedTensorType>(part.getType()).clone(elementType);
  if (getElementTypeOrSelf(part.getType()) == elementType) {
    return part;
  }
  if (isa<ComplexType>(elementType)) {
    return mlir::stablehlo::ComplexOp::create(builder, loc, resultType,
                                              parts[0], parts[1]);
  }
  if (isa<IntegerType>(elementType)) {
    return arith::TruncIOp::create(builder, loc, resultType, part);
  }
  auto floatType = cast<FloatType>(elementType);
  if (floatType.getWidth() < 8) {
    part = arith::TruncIOp::create(
        builder, loc,
        resultType.clone(builder.getIntegerType(floatType.getWidth())), part);
  }
  return arith::BitcastOp::create(builder, loc, resultType, part);
}

enum class AllReducePromotionKind {
  Identity,
  SignedInteger,
  UnsignedInteger,
  Float,
  FloatViaF32,
  Complex,
};

struct AllReducePromotionPlan {
  AllReducePromotionKind kind;
  RankedTensorType resultType;
  RankedTensorType intermediateType;
};

// StableHLO widening uses the original input's signedness, even after storage
// conversion has erased it. Identity follows the converted storage type.
static FailureOr<AllReducePromotionPlan>
analyzeAllReducePromotion(RankedTensorType inputType, Type sourceElementType,
                          Type targetElementType) {
  if (inputType.getElementType() == targetElementType) {
    return AllReducePromotionPlan{
        AllReducePromotionKind::Identity, inputType, {}};
  }
  auto targetType = inputType.clone(targetElementType);
  if (auto sourceFloat = dyn_cast<FloatType>(sourceElementType)) {
    auto targetFloat = dyn_cast<FloatType>(targetElementType);
    if (!targetFloat || sourceFloat.getWidth() > targetFloat.getWidth()) {
      return failure();
    }
    if (sourceFloat.getWidth() == targetFloat.getWidth()) {
      if (sourceFloat.getWidth() != 16) {
        return failure();
      }
      return AllReducePromotionPlan{
          AllReducePromotionKind::FloatViaF32, targetType,
          inputType.clone(Float32Type::get(inputType.getContext()))};
    }
    return AllReducePromotionPlan{
        AllReducePromotionKind::Float, targetType, {}};
  }
  if (auto sourceComplex = dyn_cast<ComplexType>(sourceElementType)) {
    auto targetComplex = dyn_cast<ComplexType>(targetElementType);
    if (!targetComplex ||
        sourceComplex.getElementType().getIntOrFloatBitWidth() >
            targetComplex.getElementType().getIntOrFloatBitWidth()) {
      return failure();
    }
    return AllReducePromotionPlan{
        AllReducePromotionKind::Complex, targetType, {}};
  }
  auto sourceInteger = dyn_cast<IntegerType>(sourceElementType);
  auto targetInteger = dyn_cast<IntegerType>(targetElementType);
  if (!sourceInteger || !targetInteger ||
      sourceInteger.getWidth() >= targetInteger.getWidth()) {
    return failure();
  }
  return AllReducePromotionPlan{sourceInteger.isUnsigned()
                                    ? AllReducePromotionKind::UnsignedInteger
                                    : AllReducePromotionKind::SignedInteger,
                                targetType,
                                {}};
}

static Value emitAllReducePromotion(Location loc, Value input,
                                    const AllReducePromotionPlan &plan,
                                    OpBuilder &builder) {
  TypeRange resultType(plan.resultType);
  switch (plan.kind) {
  case AllReducePromotionKind::Identity:
    return input;
  case AllReducePromotionKind::SignedInteger:
    return arith::ExtSIOp::create(builder, loc, resultType, input,
                                  ArrayRef<NamedAttribute>{})
        .getResult();
  case AllReducePromotionKind::UnsignedInteger:
    return arith::ExtUIOp::create(builder, loc, resultType, input,
                                  arith::ExtUIOp::Properties{})
        .getResult();
  case AllReducePromotionKind::Float:
    return arith::ExtFOp::create(builder, loc, resultType, input,
                                 arith::ExtFOp::Properties{})
        .getResult();
  case AllReducePromotionKind::FloatViaF32: {
    Value extended =
        arith::ExtFOp::create(builder, loc, TypeRange(plan.intermediateType),
                              input, arith::ExtFOp::Properties{});
    return arith::TruncFOp::create(builder, loc, resultType,
                                   ValueRange{extended},
                                   arith::TruncFOp::Properties{})
        .getResult();
  }
  case AllReducePromotionKind::Complex:
    return mlir::stablehlo::ConvertOp::create(builder, loc, plan.resultType,
                                              input)
        .getResult();
  }
  llvm_unreachable("unhandled all-reduce promotion");
}

// Reduce-scatter also uses promotion without retaining an all-reduce plan.
static FailureOr<Value> promoteAllReduceInput(Location loc, Value input,
                                              Type sourceElementType,
                                              Type targetElementType,
                                              OpBuilder &builder) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType) {
    return failure();
  }
  auto plan = analyzeAllReducePromotion(inputType, sourceElementType,
                                        targetElementType);
  if (failed(plan)) {
    return failure();
  }
  return emitAllReducePromotion(loc, input, *plan, builder);
}

template <typename T>
static LogicalResult checkCollectiveAttrs(T op, PatternRewriter &rewriter) {
  // Note that the channel handle attribute consists of two 64-bit values,
  // handle and type.
  int64_t handle =
      op.getChannelHandle() ? op.getChannelHandleAttr().getHandle() : 0;
  if (handle <= 0) {
    // When the channel handle attribute is not present, it means the
    // handle (a.k.a. channel_id in stablehlo) is 0. When this case is combined
    // with `use_global_device_ids=false`, the communication type is
    // `cross-replica`, but since there is only one replica group, it is
    // effectively the same as `flatten_ids`, which is supported.
    if (op.getUseGlobalDeviceIds()) {
      return rewriter.notifyMatchFailure(
          op, "must not set use_global_device_ids when channel_id <= 0");
    }
  }

  return success();
}

/// Returns `color` and `key` parameter values indexed by the rank of the
/// participant in |baseChannel|.
///
/// Examples:
///   (0),(1)     => colors=[0,1], keys=[0,0]
///   (0,1),(2,3) => colors=[0,0,1,1], keys=[0,1,0,1]
static std::pair<Value, Value> makeSplitColorAndKey(Location loc,
                                                    Value baseChannel,
                                                    DenseIntElementsAttr groups,
                                                    OpBuilder &builder) {
  IndexSet indexSet(loc, builder);
  Value noColor = indexSet.get(-1);
  if (!groups) {
    return std::make_pair(noColor, noColor);
  }

  auto groupsType = cast<RankedTensorType>(groups.getType());
  assert(groupsType.getRank() == 2);
  int64_t rows = groupsType.getShape()[0];
  int64_t cols = groupsType.getShape()[1];
  auto values = groups.getValues<int64_t>();

  // Find the max rank so we can size our tables. Today the tables are always
  // dense starting from rank 0 but we could offset the rank lookup if for
  // example all ranks started at some offset.
  int64_t maxRank = 0;
  for (int64_t rank : values) {
    maxRank = std::max(maxRank, rank);
  }

  // Table of <color, key> pairs indexed by rank. -1 is used to indicate that
  // a particular rank does not participate in any group.
  SmallVector<Value> colorTable(maxRank + 1, noColor);
  SmallVector<Value> keyTable(maxRank + 1, noColor);

  // Sparsely populate table with each rank getting a color/key pair.
  // Rows equate to colors (groups) and columns equate to keys (local ranks).
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < cols; ++j) {
      const int64_t index = i * cols + j;
      int64_t rank = values[index];
      // -1 represents a null value in a group, where the group does not
      // fully occupy the space in the row, e.g., [[0,1,2,3], [4,5,-1,-1]].
      if (rank != -1) {
        colorTable[rank] = indexSet.get(i);
        keyTable[rank] = indexSet.get(j);
      }
    }
  }

  // Lookup the color/key split parameters by indexing into the tables we
  // generated from the static op information.
  Value rank = IREE::Flow::ChannelRankOp::create(builder, loc, baseChannel);
  Value color =
      IREE::Util::SwitchOp::create(builder, loc, rank, noColor, colorTable);
  Value key =
      IREE::Util::SwitchOp::create(builder, loc, rank, noColor, keyTable);
  return std::make_pair(color, key);
}

static DenseIntElementsAttr
convertToRankGroupsByCrossReplica(DenseIntElementsAttr replicaGroups,
                                  int32_t numPartitions, OpBuilder &builder) {
  if (numPartitions <= 1) {
    // Treat as a single partition.
    return replicaGroups;
  }

  auto groupsType = cast<RankedTensorType>(replicaGroups.getType());
  assert(groupsType.getRank() == 2);
  int rows = groupsType.getShape()[0];
  int cols = groupsType.getShape()[1];
  auto values = replicaGroups.getValues<int64_t>();
  SmallVector<Attribute> newValues;

  // The number of groups is (rows * numPartitions).
  for (int i = 0; i < rows; ++i) {
    for (int p = 0; p < numPartitions; ++p) {
      // Each group starts here. The group size is the same as the column size.
      for (int j = 0; j < cols; ++j) {
        const int index = i * cols + j;
        const int64_t replicaId = values[index];
        const int64_t value =
            (replicaId == -1) ? -1 : replicaId * numPartitions + p;
        newValues.push_back(builder.getI64IntegerAttr(value));
      }
    }
  }

  auto type =
      RankedTensorType::get({rows * numPartitions, cols}, builder.getI64Type());
  return DenseIntElementsAttr::get(type, newValues);
}

static DenseIntElementsAttr
convertToRankGroupsByCrossPartition(DenseIntElementsAttr partitionGroups,
                                    int32_t numReplicas, int32_t numPartitions,
                                    OpBuilder &builder) {
  if (numReplicas <= 1) {
    // Treat as a single replica.
    return partitionGroups;
  }

  auto groupsType = cast<RankedTensorType>(partitionGroups.getType());
  assert(groupsType.getRank() == 2);
  int rows = groupsType.getShape()[0];
  int cols = groupsType.getShape()[1];
  auto values = partitionGroups.getValues<int64_t>();
  SmallVector<Attribute> newValues;
  // Without mhlo.num_partitions the groups are taken to cover every partition.
  int64_t partitionCount =
      numPartitions > 0 ? numPartitions : static_cast<int64_t>(values.size());

  // The number of groups is (rows * numReplicas).
  for (int i = 0; i < rows; ++i) {
    for (int r = 0; r < numReplicas; ++r) {
      // Each group starts here. The group size is the same as the column size.
      for (int j = 0; j < cols; ++j) {
        const int index = i * cols + j;
        const int64_t partitionId = values[index];
        const int64_t value =
            (partitionId == -1) ? -1 : r * partitionCount + partitionId;

        newValues.push_back(builder.getI64IntegerAttr(value));
      }
    }
  }

  auto type =
      RankedTensorType::get({rows * numReplicas, cols}, builder.getI64Type());
  return DenseIntElementsAttr::get(type, newValues);
}

static DenseIntElementsAttr convertToRankGroupsByCrossReplicaAndPartition(
    DenseIntElementsAttr replicaGroups, int32_t numPartitions,
    OpBuilder &builder) {
  if (numPartitions <= 1) {
    // Treat as a single partition.
    return replicaGroups;
  }

  auto groupsType = cast<RankedTensorType>(replicaGroups.getType());
  assert(groupsType.getRank() == 2);
  int rows = groupsType.getShape()[0];
  int cols = groupsType.getShape()[1];
  auto values = replicaGroups.getValues<int64_t>();
  SmallVector<Attribute> newValues;

  // The number of groups is the same as the number of rows.
  for (int i = 0; i < rows; ++i) {
    // Each group starts here. The group size is (numPartitions * cols).
    for (int p = 0; p < numPartitions; ++p) {
      for (int j = 0; j < cols; ++j) {
        const int index = i * cols + j;
        const int64_t replicaId = values[index];
        const int64_t value =
            (replicaId == -1) ? -1 : replicaId * numPartitions + p;
        newValues.push_back(builder.getI64IntegerAttr(value));
      }
    }
  }
  auto type =
      RankedTensorType::get({rows, numPartitions * cols}, builder.getI64Type());
  return DenseIntElementsAttr::get(type, newValues);
}

// The collective group mode determines how the StableHLO process grid is split
// into independent process groups.
enum class CollectiveOpGroupMode {
  // Only cross-replica communications happen within each process group.
  CrossReplica,
  // Only cross-partition communications happen within each process group.
  CrossPartition,
  // Both cross-replica and cross-partition communications may happen within
  // each process group.
  CrossReplicaAndPartition,
  // A list of flattened process ids is used to specify the process groups.
  FlattenedIds,
};

// clang-format off
// +--------------------+-----------+--------------------+--------------------------+
// | Collective         | channelId | useGlobalDeviceIds | Collective Group Mode    |
// +--------------------+-----------+--------------------+--------------------------+
// | all_gather         |   <= 0    | false              | CrossReplica             |
// |                    |    > 0    | false              | CrossReplicaAndPartition |
// |                    |    > 0    | true               | FlattenedIds             |
// +--------------------+-----------+--------------------+--------------------------+
// | all_reduce         |   <= 0    | false              | CrossReplica             |
// |                    |    > 0    | false              | CrossReplicaAndPartition |
// |                    |    > 0    | true               | FlattenedIds             |
// +--------------------+-----------+--------------------+--------------------------+
// | all_to_all         |   <= 0    |                    | CrossReplica             |
// |                    |    > 0    |                    | CrossPartition           |
// +--------------------+-----------+--------------------+--------------------------+
// | collective_permute |   <= 0    |                    | CrossReplica             |
// |                    |    > 0    |                    | CrossPartition           |
// +--------------------+-----------+--------------------+--------------------------+
// | reduce_scatter     |   <= 0    | false              | CrossReplica             |
// |                    |    > 0    | false              | CrossReplicaAndPartition |
// |                    |    > 0    | true               | FlattenedIds             |
// +--------------------+-----------+--------------------+--------------------------+
// clang-format on
static CollectiveOpGroupMode
getCollectiveOpGroupMode(int64_t channelId,
                         std::optional<bool> useGlobalDeviceIds) {
  if (channelId <= 0) {
    assert(!useGlobalDeviceIds.has_value() || !*useGlobalDeviceIds);
    return CollectiveOpGroupMode::CrossReplica;
  } else {
    if (!useGlobalDeviceIds.has_value()) {
      return CollectiveOpGroupMode::CrossPartition;
    } else if (!*useGlobalDeviceIds) {
      return CollectiveOpGroupMode::CrossReplicaAndPartition;
    } else {
      return CollectiveOpGroupMode::FlattenedIds;
    }
  }
}

/// Returns |replicaGroups| as groups of base channel ranks, or null when the
/// base channel already is the single group of every participant.
static DenseIntElementsAttr
getRankGroups(mlir::stablehlo::ChannelHandleAttr channelHandleAttr,
              int32_t numReplicas, int32_t numPartitions,
              DenseIntElementsAttr replicaGroups,
              std::optional<bool> useGlobalDeviceIds, OpBuilder &builder) {
  // Set numPartitions to 1 if not set by the user.
  if (numPartitions == -1) {
    numPartitions = 1;
  }

  // A single group in identity order covering every replica is the base
  // channel itself and needs no split.
  ShapedType replicaGroupType = replicaGroups.getType();
  assert(replicaGroupType.getRank() == 2);
  bool isIdentityGroup = replicaGroupType.getDimSize(0) == 1;
  if (isIdentityGroup) {
    int64_t expectedRank = 0;
    for (int64_t rank : replicaGroups.getValues<int64_t>()) {
      isIdentityGroup &= rank == expectedRank++;
    }
  }
  bool coversAllReplicas =
      numReplicas < 0 || replicaGroupType.getDimSize(1) == numReplicas;
  if (numPartitions == 1 && isIdentityGroup && coversAllReplicas) {
    return nullptr;
  }

  // Convert replica_groups into flattened IDs depending on group mode.
  DenseIntElementsAttr rankGroups;
  int64_t channelId = channelHandleAttr ? channelHandleAttr.getHandle() : 0;
  CollectiveOpGroupMode mode =
      getCollectiveOpGroupMode(channelId, useGlobalDeviceIds);
  if (mode == CollectiveOpGroupMode::CrossReplica) {
    rankGroups = convertToRankGroupsByCrossReplica(replicaGroups, numPartitions,
                                                   builder);
  } else if (mode == CollectiveOpGroupMode::CrossPartition) {
    rankGroups = convertToRankGroupsByCrossPartition(replicaGroups, numReplicas,
                                                     numPartitions, builder);
  } else if (mode == CollectiveOpGroupMode::CrossReplicaAndPartition) {
    rankGroups = convertToRankGroupsByCrossReplicaAndPartition(
        replicaGroups, numPartitions, builder);
  } else if (mode == CollectiveOpGroupMode::FlattenedIds) {
    // already flattened.
    rankGroups = replicaGroups;
  }
  return rankGroups;
}

/// Returns the largest number of participants in one group, if known.
static std::optional<int64_t>
getMaxGroupSize(mlir::stablehlo::ChannelHandleAttr channelHandleAttr,
                int32_t numReplicas, int32_t numPartitions,
                DenseIntElementsAttr replicaGroups,
                std::optional<bool> useGlobalDeviceIds, OpBuilder &builder) {
  // A null result means the single replica group is the whole base channel.
  DenseIntElementsAttr rankGroups =
      getRankGroups(channelHandleAttr, numReplicas, numPartitions,
                    replicaGroups, useGlobalDeviceIds, builder);
  int64_t groupSize =
      cast<ShapedType>((rankGroups ? rankGroups : replicaGroups).getType())
          .getDimSize(1);
  if (groupSize <= 0) {
    return std::nullopt;
  }
  return groupSize;
}

/// Returns this process's position within its group of |rankGroups|, or -1
/// outside every group; null |rankGroups| is the base channel itself.
static Value buildGroupPosition(Location loc, Value baseChannel,
                                DenseIntElementsAttr rankGroups,
                                OpBuilder &builder) {
  if (!rankGroups) {
    return IREE::Flow::ChannelRankOp::create(builder, loc, baseChannel);
  }
  return makeSplitColorAndKey(loc, baseChannel, rankGroups, builder).second;
}

/// Creates a channel matching the given |channelHandleAttr| scoped to the
/// requested group. When |groupPosition| is set it receives this process's
/// position within its group, or -1 outside every group. With
/// |channelOutsideGroups| the processes outside every group share one more
/// channel instead of getting none.
static Value createChannelWithGroupInfo(
    Location loc, mlir::stablehlo::ChannelHandleAttr channelHandleAttr,
    int32_t numReplicas, int32_t numPartitions,
    DenseIntElementsAttr replicaGroups, std::optional<bool> useGlobalDeviceIds,
    OpBuilder &builder, Value *groupPosition = nullptr,
    bool channelOutsideGroups = false) {
  // Base channel that may be split by the group info.
  Value baseChannel = IREE::Flow::ChannelDefaultOp::create(
      builder, loc, /*group=*/StringAttr{});
  DenseIntElementsAttr rankGroups =
      getRankGroups(channelHandleAttr, numReplicas, numPartitions,
                    replicaGroups, useGlobalDeviceIds, builder);
  if (!rankGroups) {
    if (groupPosition) {
      *groupPosition =
          buildGroupPosition(loc, baseChannel, rankGroups, builder);
    }
    return baseChannel;
  }

  // Construct lookups for color and key split parameters.
  // Note that `replica_groups` can be interpreted in multiple ways based on the
  // other attributes.
  auto [color, key] =
      makeSplitColorAndKey(loc, baseChannel, rankGroups, builder);
  if (groupPosition) {
    *groupPosition = key;
  }
  if (channelOutsideGroups) {
    // A split with no color yields a null channel, which no collective accepts.
    Value noColor = arith::ConstantIndexOp::create(builder, loc, -1);
    Value outside = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::eq, color, noColor);
    color = arith::SelectOp::create(
        builder, loc, outside,
        arith::ConstantIndexOp::create(builder, loc,
                                       rankGroups.getType().getDimSize(0)),
        color);
    key = arith::SelectOp::create(
        builder, loc, outside,
        IREE::Flow::ChannelRankOp::create(builder, loc, baseChannel), key);
  }

  // Split the channel. Note that this is an expensive operation.
  return IREE::Flow::ChannelSplitOp::create(builder, loc, baseChannel, color,
                                            key);
}

static int32_t getNumReplicas(ModuleOp moduleOp) {
  if (!moduleOp) {
    return -1;
  }
  if (auto numReplicasAttr =
          moduleOp->getAttrOfType<IntegerAttr>("mhlo.num_replicas")) {
    return numReplicasAttr.getInt();
  } else {
    return -1;
  }
}

static int32_t getNumPartitions(ModuleOp moduleOp) {
  if (!moduleOp) {
    return -1;
  }
  if (auto numPartitionsAttr =
          moduleOp->getAttrOfType<IntegerAttr>("mhlo.num_partitions")) {
    return numPartitionsAttr.getInt();
  } else {
    return -1;
  }
}

static Value emitTranspose(ConversionPatternRewriter &rewriter, Location loc,
                           Value input, int64_t srcDim, int64_t dstDim) {
  // Creates a transpose op that swaps dimensions srcDim and dstDim in the
  // input.
  auto inputType = cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> inputShape(inputType.getShape());
  SmallVector<int64_t> permutation =
      llvm::to_vector(llvm::seq<int64_t>(0, inputShape.size()));
  std::swap(permutation[srcDim], permutation[dstDim]);
  std::swap(inputShape[srcDim], inputShape[dstDim]);
  auto permutationAttr = rewriter.getDenseI64ArrayAttr(permutation);
  return mlir::stablehlo::TransposeOp::create(
      rewriter, loc,
      RankedTensorType::get(inputShape, inputType.getElementType()), input,
      permutationAttr);
}

/// Converts stablehlo.partition_id to (flow.channel.rank % numPartitions)
struct PartitionIdOpConversion final
    : OpConversionPattern<mlir::stablehlo::PartitionIdOp> {
  using OpConversionPattern<
      mlir::stablehlo::PartitionIdOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::PartitionIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    // PartitionId = rank % numPartitions
    auto moduleOp = op->getParentOfType<ModuleOp>();
    int32_t numPartitions = getNumPartitions(moduleOp);
    Value value;
    if (numPartitions <= 1) {
      value = arith::ConstantIndexOp::create(rewriter, loc, 0);
    } else {
      auto channel = IREE::Flow::ChannelDefaultOp::create(
          rewriter, loc, /*group=*/StringAttr{});
      Value rank = IREE::Flow::ChannelRankOp::create(rewriter, loc, channel);
      auto cst = arith::ConstantIndexOp::create(rewriter, loc,
                                                /*value=*/numPartitions);
      value = arith::RemUIOp::create(rewriter, loc, rank, cst);
    }
    auto resultType = cast<RankedTensorType>(op.getType()); // tensor<ui32>
    auto elemType = resultType.getElementType();
    // index -> ui32
    auto rankElem =
        arith::IndexCastUIOp::create(rewriter, loc, elemType, value);
    // tensor<ui32>
    auto rankTensor = tensor::FromElementsOp::create(rewriter, loc, resultType,
                                                     rankElem.getResult());
    rewriter.replaceOp(op, rankTensor.getResult());
    return success();
  }
};

/// Converts stablehlo.replica_id to floor_div(flow.channel.rank, numPartitions)
struct ReplicaIdOpConversion final
    : OpConversionPattern<mlir::stablehlo::ReplicaIdOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::ReplicaIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto channel = IREE::Flow::ChannelDefaultOp::create(rewriter, loc,
                                                        /*group=*/StringAttr{});
    Value rank = IREE::Flow::ChannelRankOp::create(rewriter, loc, channel);

    // ReplicaId = floor_div(rank, numPartitions)
    auto moduleOp = op->getParentOfType<ModuleOp>();
    int32_t numPartitions = getNumPartitions(moduleOp);
    auto cst = arith::ConstantIndexOp::create(rewriter, loc,
                                              /*value=*/numPartitions);
    if (numPartitions > 1) {
      rank = arith::DivUIOp::create(rewriter, loc, rank, cst);
    }

    auto resultType = cast<RankedTensorType>(op.getType()); // tensor<ui32>
    auto elemType = resultType.getElementType();
    // index -> ui32
    auto rankElem = arith::IndexCastUIOp::create(rewriter, loc, elemType, rank);
    // tensor<ui32>
    auto rankTensor = tensor::FromElementsOp::create(rewriter, loc, resultType,
                                                     rankElem.getResult());
    rewriter.replaceOp(op, rankTensor.getResult());
    return success();
  }
};

struct AllGatherOpConversion final
    : OpConversionPattern<mlir::stablehlo::AllGatherOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::AllGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (checkCollectiveAttrs(op, rewriter).failed()) {
      return failure();
    }

    Location loc = op.getLoc();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    int32_t numReplicas = getNumReplicas(moduleOp);
    int32_t numPartitions = getNumPartitions(moduleOp);

    DenseIntElementsAttr replicateGroups =
        dyn_cast<DenseIntElementsAttr>(op.getReplicaGroups());
    if (!replicateGroups) {
      return rewriter.notifyMatchFailure(op,
                                         "replica_groups must be a constant");
    }

    SmallVector<CollectiveTransportPlan> transports;
    for (auto [input, operand] :
         llvm::zip_equal(adaptor.getOperands(), op.getOperands())) {
      auto plan =
          analyzeCollectiveTransport(cast<RankedTensorType>(input.getType()),
                                     cast<RankedTensorType>(operand.getType()));
      if (failed(plan)) {
        return rewriter.notifyMatchFailure(
            op, "unsupported element type for collective op");
      }
      transports.push_back(*plan);
    }

    // Create a channel.
    Value channel = createChannelWithGroupInfo(
        loc, op.getChannelHandleAttr(), numReplicas, numPartitions,
        replicateGroups, op.getUseGlobalDeviceIds(), rewriter);

    int64_t allGatherDim = op.getAllGatherDim();
    SmallVector<Value> results;
    results.reserve(adaptor.getOperands().size());
    for (auto [input, result, plan] :
         llvm::zip_equal(adaptor.getOperands(), op.getResults(), transports)) {
      auto resultType = cast<RankedTensorType>(result.getType());
      CollectiveTransport transport =
          emitCollectiveTransport(loc, input, plan, rewriter);
      // When all_gather_dim != 0, we need to transpose between 0 and
      // all_gather_dim before and after the flow all_gather op.
      bool requiresTranspose = allGatherDim != 0;
      SmallVector<Value> gatheredParts;
      for (Value gatherInput : transport.parts) {
        auto partType = cast<RankedTensorType>(gatherInput.getType());
        SmallVector<int64_t> gatherResultShape(resultType.getShape());
        if (requiresTranspose) {
          std::swap(gatherResultShape[0], gatherResultShape[allGatherDim]);
          gatherInput =
              emitTranspose(rewriter, loc, gatherInput, 0, allGatherDim);
        }
        // The gathered extent grows by this channel's participant count;
        // all other dynamic extents follow the (possibly transposed) input.
        SmallVector<Value> targetDynamicDims;
        for (auto [dim, size] : llvm::enumerate(gatherResultShape)) {
          if (!ShapedType::isDynamic(size)) {
            continue;
          }
          Value extent = tensor::DimOp::create(rewriter, loc, gatherInput, dim);
          if (dim == 0) {
            Value participants =
                IREE::Flow::ChannelCountOp::create(rewriter, loc, channel);
            extent = arith::MulIOp::create(rewriter, loc, extent, participants);
          }
          targetDynamicDims.push_back(extent);
        }
        Value target = tensor::EmptyOp::create(rewriter, loc, gatherResultShape,
                                               partType.getElementType(),
                                               targetDynamicDims);
        Value gatherResult = IREE::Flow::CollectiveAllGatherOp::create(
            rewriter, loc, transport.elementType, target, gatherInput, channel);
        if (requiresTranspose) {
          gatherResult =
              emitTranspose(rewriter, loc, gatherResult, allGatherDim, 0);
        }
        gatheredParts.push_back(gatherResult);
      }
      results.push_back(decodeCollectiveTransport(
          loc, gatheredParts, getElementTypeOrSelf(input.getType()), rewriter));
    }

    rewriter.replaceOp(op, results);
    return success();
  }
};

// Extracts one participant's tensor from the leading dimension added for
// all-gather. The participant order is the local rank order of |channel|.
static Value extractAllGatherParticipant(Location loc, Value gathered,
                                         RankedTensorType elementTensorType,
                                         Value participant,
                                         OpBuilder &builder) {
  int64_t rank = elementTensorType.getRank();
  SmallVector<OpFoldResult> offsets(rank + 1, builder.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes, strides(rank + 1, builder.getIndexAttr(1));
  sizes.push_back(builder.getIndexAttr(1));
  SmallVector<int64_t> sliceShape{1};
  for (int64_t dim = 0; dim < rank; ++dim) {
    int64_t size = elementTensorType.getDimSize(dim);
    if (ShapedType::isDynamic(size)) {
      Value extent = tensor::DimOp::create(builder, loc, gathered, dim + 1);
      sizes.push_back(extent);
    } else {
      sizes.push_back(builder.getIndexAttr(size));
    }
    sliceShape.push_back(size);
  }
  offsets[0] = participant;
  auto sliceType =
      RankedTensorType::get(sliceShape, elementTensorType.getElementType());
  Value slice = tensor::ExtractSliceOp::create(
      builder, loc, sliceType, gathered, offsets, sizes, strides);
  if (rank == 0) {
    Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
    Value scalar =
        tensor::ExtractOp::create(builder, loc, slice, ValueRange{zero});
    return tensor::FromElementsOp::create(builder, loc, elementTensorType,
                                          ValueRange{scalar})
        .getResult();
  }
  SmallVector<ReassociationIndices> reassociation{{0, 1}};
  for (int64_t dim = 1; dim < rank; ++dim) {
    reassociation.push_back({dim + 1});
  }
  return tensor::CollapseShapeOp::create(builder, loc, elementTensorType, slice,
                                         reassociation);
}

static Value gatherAllReduceParticipants(
    Location loc, Value input,
    IREE::Flow::CollectiveElementTypeAttr transportTypeAttr, Value channel,
    OpBuilder &builder) {
  auto inputType = cast<RankedTensorType>(input.getType());
  Type elementType = inputType.getElementType();
  SmallVector<int64_t> gatheredShape{ShapedType::kDynamic};
  gatheredShape.append(inputType.getShape().begin(),
                       inputType.getShape().end());
  auto gatheredType = RankedTensorType::get(gatheredShape, elementType);
  SmallVector<Value> gatheredDynamicDims;
  gatheredDynamicDims.push_back(
      IREE::Flow::ChannelCountOp::create(builder, loc, channel));
  llvm::append_range(gatheredDynamicDims,
                     tensor::createDynamicDimValues(builder, loc, input));
  Value gatheredEmpty =
      tensor::EmptyOp::create(builder, loc, gatheredType, gatheredDynamicDims);

  SmallVector<int64_t> expandedShape{1};
  expandedShape.append(inputType.getShape().begin(),
                       inputType.getShape().end());
  auto expandedType = RankedTensorType::get(expandedShape, elementType);
  // The leading unit dim joins the first input dim; a scalar has none.
  SmallVector<ReassociationIndices> reassociation;
  for (int64_t dim = 0; dim < inputType.getRank(); ++dim) {
    reassociation.push_back(dim == 0 ? ReassociationIndices{0, 1}
                                     : ReassociationIndices{dim + 1});
  }
  SmallVector<OpFoldResult> expandedSizes{builder.getIndexAttr(1)};
  llvm::append_range(expandedSizes, tensor::getMixedSizes(builder, loc, input));
  Value expanded = tensor::ExpandShapeOp::create(
      builder, loc, expandedType, input, reassociation, expandedSizes);
  Value gathered = IREE::Flow::CollectiveAllGatherOp::create(
      builder, loc, transportTypeAttr, gatheredEmpty, expanded, channel);

  return gathered;
}

// Folds participant |args[0]| into accumulator |args[1]| with the StableHLO
// |reduction| in process-group order, computation(accumulator, participant),
// and yields the result in |elementType|.
static void buildOrderedFoldBody(OpBuilder &builder, Location loc,
                                 Block &reduction,
                                 mlir::stablehlo::ReturnOp returnOp,
                                 Type elementType, ValueRange args) {
  auto wrapArgument = [&](unsigned index, Value scalar) -> Value {
    auto originalType =
        cast<RankedTensorType>(reduction.getArgument(index).getType());
    Value tensor = tensor::FromElementsOp::create(
        builder, loc, originalType.clone(scalar.getType()), ValueRange{scalar});
    // Preserve unsigned semantics in the cloned StableHLO body.
    if (tensor.getType() != originalType) {
      tensor = mlir::stablehlo::BitcastConvertOp::create(builder, loc,
                                                         originalType, tensor);
    }
    return tensor;
  };
  IRMapping mapping;
  mapping.map(reduction.getArgument(0), wrapArgument(0, args[1]));
  mapping.map(reduction.getArgument(1), wrapArgument(1, args[0]));
  for (Operation &nested : reduction.without_terminator()) {
    builder.clone(nested, mapping);
  }
  Value resultTensor = mapping.lookupOrDefault(returnOp.getOperand(0));
  if (getElementTypeOrSelf(resultTensor.getType()) != elementType) {
    auto storageType =
        cast<RankedTensorType>(resultTensor.getType()).clone(elementType);
    resultTensor = mlir::stablehlo::BitcastConvertOp::create(
        builder, loc, storageType, resultTensor);
  }
  Value scalar =
      tensor::ExtractOp::create(builder, loc, resultTensor, ValueRange{});
  linalg::YieldOp::create(builder, loc, scalar);
}

struct OrderedAllReducePlan {
  Block *reduction;
  mlir::stablehlo::ReturnOp returnOp;
  CollectiveTransportPlan transport;
};

static FailureOr<OrderedAllReducePlan>
analyzeOrderedAllReduce(mlir::stablehlo::AllReduceOp op,
                        RankedTensorType inputType, RankedTensorType resultType,
                        RankedTensorType originalResultType) {
  Type elementType = resultType.getElementType();
  if (inputType.getEncoding() || resultType.getEncoding()) {
    return failure();
  }
  Block &reduction = op.getComputation().front();
  if (reduction.getNumArguments() != 2) {
    return failure();
  }
  Type reducerElementType =
      getElementTypeOrSelf(reduction.getArgument(0).getType());
  auto reducerInteger = dyn_cast<IntegerType>(reducerElementType);
  auto storageInteger = dyn_cast<IntegerType>(elementType);
  if (reducerElementType != elementType &&
      (!reducerInteger || !storageInteger || !storageInteger.isSignless() ||
       reducerInteger.getWidth() != storageInteger.getWidth())) {
    return failure();
  }
  if (getElementTypeOrSelf(reduction.getArgument(1).getType()) !=
          reducerElementType ||
      reduction.empty() || !isa<mlir::stablehlo::ReturnOp>(reduction.back())) {
    return failure();
  }
  auto returnOp = cast<mlir::stablehlo::ReturnOp>(reduction.back());
  if (returnOp.getNumOperands() != 1 ||
      getElementTypeOrSelf(returnOp.getOperand(0).getType()) !=
          reducerElementType) {
    return failure();
  }
  for (Value value :
       {Value(reduction.getArgument(0)), Value(reduction.getArgument(1)),
        returnOp.getOperand(0)}) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getRank() != 0) {
      return failure();
    }
  }
  auto logicalFloatType = dyn_cast<FloatType>(reducerElementType);
  bool isNarrowFloat = logicalFloatType && logicalFloatType.getWidth() <= 8;
  if (isNarrowFloat &&
      (elementType != reducerElementType ||
       originalResultType.getElementType() != reducerElementType ||
       inputType.getElementType() != reducerElementType)) {
    // Narrow floats can use byte transport only when no conversion is needed.
    return failure();
  }
  auto transport = analyzeCollectiveTransport(inputType, originalResultType);
  if (failed(transport)) {
    return failure();
  }
  return OrderedAllReducePlan{&reduction, returnOp, *transport};
}

static Value emitOrderedAllReduce(Location loc, Value input,
                                  RankedTensorType resultType, Value channel,
                                  const OrderedAllReducePlan &plan,
                                  OpBuilder &builder) {
  Type elementType = resultType.getElementType();
  Block &reduction = *plan.reduction;
  auto returnOp = plan.returnOp;
  CollectiveTransport transport =
      emitCollectiveTransport(loc, input, plan.transport, builder);
  SmallVector<Value> gatheredParts;
  for (Value part : transport.parts) {
    gatheredParts.push_back(gatherAllReduceParticipants(
        loc, part, transport.elementType, channel, builder));
  }
  Value gathered =
      decodeCollectiveTransport(loc, gatheredParts, elementType, builder);

  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value initial =
      extractAllGatherParticipant(loc, gathered, resultType, zero, builder);
  Value lowerBound = arith::ConstantIndexOp::create(builder, loc, 1);
  Value step = arith::ConstantIndexOp::create(builder, loc, 1);
  Value upperBound = IREE::Flow::ChannelCountOp::create(builder, loc, channel);
  auto loop = scf::ForOp::create(
      builder, loc, lowerBound, upperBound, step, ValueRange{initial},
      [&](OpBuilder &loopBuilder, Location loopLoc, Value iv,
          ValueRange iterArgs) {
        Value participant = extractAllGatherParticipant(
            loopLoc, gathered, resultType, iv, loopBuilder);
        SmallVector<AffineExpr> identityExprs;
        for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
          identityExprs.push_back(loopBuilder.getAffineDimExpr(dim));
        }
        auto identity = AffineMap::get(resultType.getRank(), 0, identityExprs,
                                       loopBuilder.getContext());
        SmallVector<utils::IteratorType> parallelIterators(
            resultType.getRank(), utils::IteratorType::parallel);
        Value reduced =
            linalg::GenericOp::create(
                loopBuilder, loopLoc, TypeRange{resultType},
                ValueRange{participant}, iterArgs[0],
                SmallVector<AffineMap>{identity, identity}, parallelIterators,
                [&](OpBuilder &bodyBuilder, Location bodyLoc, ValueRange args) {
                  buildOrderedFoldBody(bodyBuilder, bodyLoc, reduction,
                                       returnOp, elementType, args);
                })
                .getResult(0);
        scf::YieldOp::create(loopBuilder, loopLoc, reduced);
      });
  return loop.getResult(0);
}

enum class AllReduceStrategy {
  Native,
  Boolean,
  BitPlanes,
  ComplexSum,
  OrderedFold
};

struct AllReduceReducerPlan {
  AllReduceStrategy strategy;
  Type elementType;
  std::optional<IREE::Flow::CollectiveReductionOp> reduction;
  bool isXor;
};

// Recognize only a binary operation whose result is returned by the reducer.
// Complex addition can reduce components independently; other complex reducers
// retain their coupled ordered fold.
static AllReduceReducerPlan
analyzeAllReduceReducer(mlir::stablehlo::AllReduceOp op) {
  Block &block = op.getComputation().front();
  Type reducerElementType =
      getElementTypeOrSelf(block.getArgument(0).getType());
  bool isBooleanReducer = reducerElementType.isInteger(1);
  auto reducerIntegerType = dyn_cast<IntegerType>(reducerElementType);
  Operation *op1 = nullptr;
  auto returnOp = dyn_cast<mlir::stablehlo::ReturnOp>(block.back());
  if (block.getOperations().size() == 2 && block.front().getNumResults() == 1 &&
      block.front().hasTrait<::mlir::OpTrait::Elementwise>() && returnOp &&
      returnOp.getNumOperands() == 1 &&
      returnOp.getOperand(0) == block.front().getResult(0) &&
      block.front().getNumOperands() == 2 &&
      ((block.front().getOperand(0) == block.getArgument(0) &&
        block.front().getOperand(1) == block.getArgument(1)) ||
       (block.front().getOperand(0) == block.getArgument(1) &&
        block.front().getOperand(1) == block.getArgument(0)))) {
    op1 = &block.front();
  }
  bool isIntegerBitwiseReducer =
      reducerIntegerType && reducerIntegerType.getWidth() > 1 && op1 &&
      isa<mlir::stablehlo::AndOp, mlir::stablehlo::OrOp,
          mlir::stablehlo::XorOp>(op1);
  bool isSubByteIntegerReducer = reducerIntegerType &&
                                 reducerIntegerType.getWidth() > 1 &&
                                 reducerIntegerType.getWidth() < 8;
  auto reducerFloatType = dyn_cast<FloatType>(reducerElementType);
  bool isNarrowFloatReducer =
      reducerFloatType && reducerFloatType.getWidth() <= 8;

  // Convert supported StableHLO reductions into Flow reductions. Bitwise
  // operations use unsigned integer collectives on bit planes.
  std::optional<IREE::Flow::CollectiveReductionOp> redOp;
  if (op1) {
    redOp = (isBooleanReducer || isIntegerBitwiseReducer)
                ? convertToFlowBitwiseAllReduceOp(*op1)
                : convertToFlowCollectiveReductionOp(*op1);
  }

  // A complex reducer may couple components even for a built-in operation;
  // addition does not, so a complex sum reduces its parts natively.
  bool isComplexSum = isa<ComplexType>(reducerElementType) && op1 &&
                      isa<mlir::stablehlo::AddOp>(op1) && redOp;
  if (isSubByteIntegerReducer || isNarrowFloatReducer ||
      (isa<ComplexType>(reducerElementType) && !isComplexSum)) {
    redOp.reset();
  }

  AllReduceStrategy strategy = !redOp         ? AllReduceStrategy::OrderedFold
                               : isComplexSum ? AllReduceStrategy::ComplexSum
                               : isBooleanReducer ? AllReduceStrategy::Boolean
                               : isIntegerBitwiseReducer
                                   ? AllReduceStrategy::BitPlanes
                                   : AllReduceStrategy::Native;
  return {strategy, reducerElementType, redOp,
          op1 && isa<mlir::stablehlo::XorOp>(op1)};
}

static LogicalResult
verifyAllReduceOperandTypes(mlir::stablehlo::AllReduceOp op,
                            const AllReduceReducerPlan &reducer,
                            PatternRewriter &rewriter) {
  for (auto [input, result] : llvm::zip(op.getOperands(), op.getResults())) {
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType = dyn_cast<RankedTensorType>(result.getType());
    Type inputElementType = inputType ? inputType.getElementType() : Type();
    bool isFloatPromotion =
        isa<FloatType>(inputElementType) && isa<FloatType>(reducer.elementType);
    bool isIntegerPromotion = isa<IntegerType>(inputElementType) &&
                              isa<IntegerType>(reducer.elementType);
    auto sourceComplex = dyn_cast<ComplexType>(inputElementType);
    auto targetComplex = dyn_cast<ComplexType>(reducer.elementType);
    bool isComplexPromotion = sourceComplex && targetComplex;
    Type sourceComponent =
        isComplexPromotion ? sourceComplex.getElementType() : inputElementType;
    Type targetComponent = isComplexPromotion ? targetComplex.getElementType()
                                              : reducer.elementType;
    if (!inputType || !resultType ||
        inputType.getShape() != resultType.getShape() ||
        (!isFloatPromotion && !isIntegerPromotion && !isComplexPromotion) ||
        sourceComponent.getIntOrFloatBitWidth() >
            targetComponent.getIntOrFloatBitWidth()) {
      return rewriter.notifyMatchFailure(
          op, "operand type must be promotable to reducer type");
    }
  }
  return success();
}

struct AllReduceGroupPlan {
  mlir::stablehlo::ChannelHandleAttr handle;
  int32_t numReplicas;
  int32_t numPartitions;
  DenseIntElementsAttr replicaGroups;
  std::optional<bool> useGlobalDeviceIds;
  bool needsWideXorSum;
};

struct NativeAllReducePlan {
  IREE::Flow::CollectiveReductionOpAttr reduction;
  IREE::Flow::CollectiveElementTypeAttr elementType;
  RankedTensorType targetType;
};
struct BooleanAllReducePlan {
  NativeAllReducePlan native;
};
struct BitPlaneAllReducePlan {
  NativeAllReducePlan native;
  bool isXor;
};
struct ComplexSumAllReducePlan {
  IREE::Flow::CollectiveReductionOpAttr reduction;
  CollectiveTransportPlan transport;
};
using AllReduceEmissionPlan =
    std::variant<NativeAllReducePlan, BooleanAllReducePlan,
                 BitPlaneAllReducePlan, ComplexSumAllReducePlan,
                 OrderedAllReducePlan>;

struct AllReduceOperandPlan {
  Value input;
  RankedTensorType resultType;
  AllReducePromotionPlan promotion;
  AllReduceEmissionPlan emission;
};

// Owns plan containers, borrowing SSA values and the reducer until replacement.
// Every operand has been validated before emission creates a channel or tensor.
struct AllReducePlan {
  AllReduceGroupPlan group;
  SmallVector<AllReduceOperandPlan> operands;
};

static FailureOr<AllReduceEmissionPlan> analyzeAllReduceEmission(
    mlir::stablehlo::AllReduceOp op, const AllReduceReducerPlan &reducer,
    const AllReduceGroupPlan &group, RankedTensorType promotedType,
    RankedTensorType resultType, RankedTensorType logicalResultType,
    PatternRewriter &rewriter) {
  if (promotedType.getShape() != resultType.getShape() ||
      !hasCompatibleCollectiveStorage(resultType.getElementType(),
                                      logicalResultType.getElementType())) {
    return rewriter.notifyMatchFailure(
        op, "unsupported converted collective storage");
  }
  if (reducer.strategy == AllReduceStrategy::OrderedFold) {
    auto ordered = analyzeOrderedAllReduce(op, promotedType, resultType,
                                           logicalResultType);
    if (failed(ordered)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported reducer for ordered all-gather fallback");
    }
    return AllReduceEmissionPlan(*ordered);
  }
  auto reduction = IREE::Flow::CollectiveReductionOpAttr::get(
      op.getContext(), *reducer.reduction);
  if (reducer.strategy == AllReduceStrategy::ComplexSum) {
    auto transport =
        analyzeCollectiveTransport(promotedType, logicalResultType);
    if (failed(transport)) {
      return rewriter.notifyMatchFailure(op, "unsupported complex parts");
    }
    return AllReduceEmissionPlan(
        ComplexSumAllReducePlan{reduction, *transport});
  }
  if (reducer.strategy == AllReduceStrategy::Native) {
    auto elementType = getStableHloCollectiveElementTypeAttr(logicalResultType);
    if (!elementType) {
      return rewriter.notifyMatchFailure(op, "unsupported input type");
    }
    return AllReduceEmissionPlan(
        NativeAllReducePlan{reduction, elementType, resultType});
  }
  // Boolean and integer bit-plane reductions move unsigned 0/1 values. XOR
  // sums need ui32 when the group size is unknown or greater than 255.
  unsigned width = reducer.isXor && group.needsWideXorSum ? 32 : 8;
  Type flowElementType = IntegerType::get(op.getContext(), width);
  auto elementType = IREE::Flow::CollectiveElementTypeAttr::get(
      op.getContext(), width == 32 ? IREE::Flow::CollectiveElementType::Uint32
                                   : IREE::Flow::CollectiveElementType::Uint8);
  SmallVector<int64_t> shape(resultType.getShape());
  if (reducer.strategy == AllReduceStrategy::BitPlanes) {
    shape.push_back(resultType.getElementTypeBitWidth());
    auto targetType = RankedTensorType::get(shape, flowElementType);
    return AllReduceEmissionPlan(BitPlaneAllReducePlan{
        {reduction, elementType, targetType}, reducer.isXor});
  }
  auto targetType =
      RankedTensorType::get(shape, flowElementType, resultType.getEncoding());
  return AllReduceEmissionPlan(
      BooleanAllReducePlan{{reduction, elementType, targetType}});
}

static FailureOr<AllReducePlan>
analyzeAllReduce(mlir::stablehlo::AllReduceOp op, ValueRange convertedInputs,
                 const TypeConverter &converter, PatternRewriter &rewriter) {
  if (failed(checkCollectiveAttrs(op, rewriter))) {
    return failure();
  }
  if (op.getComputation().front().getNumArguments() != 2) {
    return rewriter.notifyMatchFailure(op, "reducer must have two arguments");
  }
  auto reducer = analyzeAllReduceReducer(op);
  if (failed(verifyAllReduceOperandTypes(op, reducer, rewriter))) {
    return failure();
  }
  auto replicaGroups = dyn_cast<DenseIntElementsAttr>(op.getReplicaGroups());
  if (!replicaGroups) {
    return rewriter.notifyMatchFailure(op, "replica_groups must be a constant");
  }
  auto module = op->getParentOfType<ModuleOp>();
  AllReduceGroupPlan group{op.getChannelHandleAttr(),  getNumReplicas(module),
                           getNumPartitions(module),   replicaGroups,
                           op.getUseGlobalDeviceIds(), false};
  // This query builds only attributes; no operations or insertion point
  // changes.
  auto maxGroupSize =
      getMaxGroupSize(group.handle, group.numReplicas, group.numPartitions,
                      group.replicaGroups, group.useGlobalDeviceIds, rewriter);
  group.needsWideXorSum = !maxGroupSize || *maxGroupSize > 255;
  AllReducePlan plan{group, {}};
  for (auto [input, originalInput, result] :
       llvm::zip_equal(convertedInputs, op.getOperands(), op.getResults())) {
    auto resultType = dyn_cast_if_present<RankedTensorType>(
        converter.convertType(result.getType()));
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!resultType || !inputType) {
      return rewriter.notifyMatchFailure(
          op, "expected ranked converted operand and result types");
    }
    auto promotion = analyzeAllReducePromotion(
        inputType, getElementTypeOrSelf(originalInput.getType()),
        resultType.getElementType());
    if (failed(promotion)) {
      return rewriter.notifyMatchFailure(op, "unsupported operand promotion");
    }
    auto emission = analyzeAllReduceEmission(
        op, reducer, group, promotion->resultType, resultType,
        cast<RankedTensorType>(result.getType()), rewriter);
    if (failed(emission)) {
      return failure();
    }
    plan.operands.push_back({input, resultType, *promotion, *emission});
  }
  return plan;
}

static Value emitNativeAllReduce(Location loc, Value input, Value channel,
                                 const NativeAllReducePlan &plan,
                                 OpBuilder &builder) {
  SmallVector<Value> dynamicDims =
      tensor::createDynamicDimValues(builder, loc, input);
  Value target =
      tensor::EmptyOp::create(builder, loc, plan.targetType, dynamicDims);
  return IREE::Flow::CollectiveAllReduceOp::create(
      builder, loc, plan.reduction, plan.elementType, target, input, channel);
}

static Value emitBooleanAllReduce(Location loc, Value input, Value channel,
                                  RankedTensorType resultType,
                                  const BooleanAllReducePlan &plan,
                                  OpBuilder &builder) {
  Value extended =
      arith::ExtUIOp::create(builder, loc, TypeRange(plan.native.targetType),
                             input, arith::ExtUIOp::Properties{});
  Value reduced =
      emitNativeAllReduce(loc, extended, channel, plan.native, builder);
  return arith::TruncIOp::create(builder, loc, TypeRange(resultType), reduced,
                                 arith::TruncIOp::Properties{})
      .getResult();
}

static Value emitBitPlaneAllReduce(Location loc, Value input, Value channel,
                                   RankedTensorType resultType,
                                   const BitPlaneAllReducePlan &plan,
                                   OpBuilder &builder) {
  Value planes = createAllReduceBitPlanes(
      loc, input, resultType.getElementTypeBitWidth(),
      plan.native.targetType.getElementType(), builder);
  Value reduced =
      emitNativeAllReduce(loc, planes, channel, plan.native, builder);
  return reconstructAllReduceInteger(loc, reduced, resultType, plan.isXor,
                                     builder);
}

static Value emitComplexSumAllReduce(Location loc, Value input, Value channel,
                                     RankedTensorType resultType,
                                     const ComplexSumAllReducePlan &plan,
                                     OpBuilder &builder) {
  auto transport = emitCollectiveTransport(loc, input, plan.transport, builder);
  SmallVector<Value> reducedParts;
  for (Value part : transport.parts) {
    reducedParts.push_back(
        emitNativeAllReduce(loc, part, channel,
                            {plan.reduction, transport.elementType,
                             cast<RankedTensorType>(part.getType())},
                            builder));
  }
  return decodeCollectiveTransport(loc, reducedParts,
                                   resultType.getElementType(), builder);
}

static Value emitAllReduceOperand(Location loc, Value channel,
                                  const AllReduceOperandPlan &plan,
                                  OpBuilder &builder) {
  Value input =
      emitAllReducePromotion(loc, plan.input, plan.promotion, builder);
  return std::visit(
      [&](const auto &emission) -> Value {
        using Plan = std::decay_t<decltype(emission)>;
        if constexpr (std::is_same_v<Plan, NativeAllReducePlan>) {
          return emitNativeAllReduce(loc, input, channel, emission, builder);
        } else if constexpr (std::is_same_v<Plan, BooleanAllReducePlan>) {
          return emitBooleanAllReduce(loc, input, channel, plan.resultType,
                                      emission, builder);
        } else if constexpr (std::is_same_v<Plan, BitPlaneAllReducePlan>) {
          return emitBitPlaneAllReduce(loc, input, channel, plan.resultType,
                                       emission, builder);
        } else if constexpr (std::is_same_v<Plan, ComplexSumAllReducePlan>) {
          return emitComplexSumAllReduce(loc, input, channel, plan.resultType,
                                         emission, builder);
        } else {
          return emitOrderedAllReduce(loc, input, plan.resultType, channel,
                                      emission, builder);
        }
      },
      plan.emission);
}

struct AllReduceOpConversion final
    : OpConversionPattern<mlir::stablehlo::AllReduceOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::AllReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto plan = analyzeAllReduce(op, adaptor.getOperands(), *getTypeConverter(),
                                 rewriter);
    if (failed(plan)) {
      return failure();
    }
    const auto &group = plan->group;
    Value channel = createChannelWithGroupInfo(
        op.getLoc(), group.handle, group.numReplicas, group.numPartitions,
        group.replicaGroups, group.useGlobalDeviceIds, rewriter);
    SmallVector<Value> results;
    for (const AllReduceOperandPlan &operand : plan->operands) {
      results.push_back(
          emitAllReduceOperand(op.getLoc(), channel, operand, rewriter));
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

static Value splitAndConcatForAllToAll(ConversionPatternRewriter &rewriter,
                                       Location loc, Value input,
                                       int64_t splitDim, int64_t concatDim,
                                       int64_t splitCount) {
  // Helper function to rearrange data after all-to-all.
  auto inputType = cast<RankedTensorType>(input.getType());
  ArrayRef<int64_t> inputShape = inputType.getShape();

  // Reshape
  const int64_t rank = inputShape.size();
  llvm::SmallVector<int64_t> newShape;
  for (int64_t i = 0; i < rank; ++i) {
    if (i != splitDim) {
      newShape.push_back(inputShape[i]);
      continue;
    }
    newShape.push_back(splitCount);
    newShape.push_back(ShapedType::isDynamic(inputShape[i])
                           ? ShapedType::kDynamic
                           : inputShape[i] / splitCount);
  }
  auto reshape = [&rewriter, loc, inputType](Value value,
                                             ArrayRef<int64_t> shape,
                                             ValueRange extents) -> Value {
    auto type = RankedTensorType::get(shape, inputType.getElementType());
    if (type.hasStaticShape()) {
      return mlir::stablehlo::ReshapeOp::create(rewriter, loc, type, value);
    }
    auto shapeType = RankedTensorType::get(
        {static_cast<int64_t>(extents.size())}, rewriter.getIndexType());
    Value dimensions =
        tensor::FromElementsOp::create(rewriter, loc, shapeType, extents);
    return mlir::stablehlo::DynamicReshapeOp::create(rewriter, loc, type, value,
                                                     dimensions);
  };
  SmallVector<Value> inputExtents;
  SmallVector<Value> splitExtents;
  Value count = arith::ConstantIndexOp::create(rewriter, loc, splitCount);
  for (int64_t dim = 0; dim < rank; ++dim) {
    Value extent = tensor::DimOp::create(rewriter, loc, input, dim);
    inputExtents.push_back(extent);
    if (dim == splitDim) {
      splitExtents.push_back(count);
      extent = arith::DivUIOp::create(rewriter, loc, extent, count);
    }
    splitExtents.push_back(extent);
  }
  Value result = reshape(input, newShape, splitExtents);

  // Transpose
  SmallVector<int64_t> permutation;
  permutation.reserve(rank + 1);
  for (int64_t i = 0; i < rank; ++i) {
    int64_t dimAfterReshape = i >= splitDim ? i + 1 : i;
    if (i == concatDim) {
      permutation.push_back(splitDim);
    }
    permutation.push_back(dimAfterReshape);
  }
  SmallVector<int64_t> transposeResultShape;
  transposeResultShape.reserve(rank + 1);
  for (int64_t i = 0; i < rank + 1; ++i) {
    transposeResultShape.push_back(newShape[permutation[i]]);
  }

  result = mlir::stablehlo::TransposeOp::create(
      rewriter, loc,
      RankedTensorType::get(transposeResultShape, inputType.getElementType()),
      result, rewriter.getDenseI64ArrayAttr(permutation));

  // Reshape
  llvm::SmallVector<int64_t> finalShape(inputShape);
  if (!ShapedType::isDynamic(finalShape[concatDim])) {
    finalShape[concatDim] *= splitCount;
  }
  if (!ShapedType::isDynamic(finalShape[splitDim])) {
    finalShape[splitDim] /= splitCount;
  }
  inputExtents[concatDim] =
      arith::MulIOp::create(rewriter, loc, inputExtents[concatDim], count);
  inputExtents[splitDim] =
      arith::DivUIOp::create(rewriter, loc, inputExtents[splitDim], count);
  return reshape(result, finalShape, inputExtents);
}

struct AllToAllOpConversion final
    : OpConversionPattern<mlir::stablehlo::AllToAllOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::AllToAllOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    int32_t numReplicas = getNumReplicas(moduleOp);
    int32_t numPartitions = getNumPartitions(moduleOp);

    DenseIntElementsAttr replicateGroups =
        dyn_cast<DenseIntElementsAttr>(op.getReplicaGroups());
    if (!replicateGroups) {
      return rewriter.notifyMatchFailure(op,
                                         "replica_groups must be a constant");
    }

    SmallVector<CollectiveTransportPlan> transports;
    for (auto [input, operand] :
         llvm::zip_equal(adaptor.getOperands(), op.getOperands())) {
      auto plan =
          analyzeCollectiveTransport(cast<RankedTensorType>(input.getType()),
                                     cast<RankedTensorType>(operand.getType()));
      if (failed(plan)) {
        return rewriter.notifyMatchFailure(
            op, "unsupported element type for collective op");
      }
      transports.push_back(*plan);
    }

    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(),
                                                resultTypes))) {
      return rewriter.notifyMatchFailure(op, "unsupported result types");
    }

    // Create a channel.
    Value channel = createChannelWithGroupInfo(
        loc, op.getChannelHandleAttr(), numReplicas, numPartitions,
        replicateGroups, /*useGlobalDeviceIds=*/std::nullopt, rewriter);

    int64_t splitDim = op.getSplitDimension();
    int64_t concatDim = op.getConcatDimension();
    int64_t splitCount = op.getSplitCount();
    SmallVector<Value> results;
    results.reserve(adaptor.getOperands().size());
    for (auto [input, resultType, plan] :
         llvm::zip_equal(adaptor.getOperands(), resultTypes, transports)) {
      CollectiveTransport transport =
          emitCollectiveTransport(loc, input, plan, rewriter);
      // When splitDim != 0, we need to transpose splitDim to 0 before and after
      // the all-to-all.
      bool requiresTranspose = splitDim != 0;
      // When the concatDim != splitDim, we need to rearrange the data after the
      // all-to-all.
      bool requiresSplitAndConcat = concatDim != splitDim;
      SmallVector<Value> movedParts;
      for (Value allToAllInput : transport.parts) {
        if (requiresTranspose) {
          allToAllInput =
              emitTranspose(rewriter, loc, allToAllInput, 0, splitDim);
        }
        auto allToAllType = cast<RankedTensorType>(allToAllInput.getType());
        SmallVector<Value> targetDynamicDims =
            tensor::createDynamicDimValues(rewriter, loc, allToAllInput);
        // Create an empty tensor for the result.
        Value target = tensor::EmptyOp::create(rewriter, loc, allToAllType,
                                               targetDynamicDims);
        // Create all-to-all.
        Value allToAllResult = IREE::Flow::CollectiveAllToAllOp::create(
            rewriter, loc, transport.elementType, target, allToAllInput,
            channel);
        if (requiresTranspose) {
          allToAllResult =
              emitTranspose(rewriter, loc, allToAllResult, splitDim, 0);
        }
        if (requiresSplitAndConcat) {
          allToAllResult = splitAndConcatForAllToAll(
              rewriter, loc, allToAllResult, splitDim, concatDim, splitCount);
        }
        movedParts.push_back(allToAllResult);
      }
      Value result = decodeCollectiveTransport(
          loc, movedParts, getElementTypeOrSelf(input.getType()), rewriter);
      // Rearranging the chunks can refine dynamic extents. Retain the declared
      // converted result type at the function/control-flow boundary.
      if (result.getType() != resultType) {
        result = tensor::CastOp::create(rewriter, loc, resultType, result);
      }
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct ReduceScatterOpConversion final
    : OpConversionPattern<mlir::stablehlo::ReduceScatterOp> {
  using Base::Base;

  // Returns the flow reduction of a reducer that is one elementwise op with a
  // HAL reduction over both arguments at |operandElementType|, or nullopt.
  static std::optional<IREE::Flow::CollectiveReductionOp>
  matchNativeReduction(Block &block, Type operandElementType) {
    if (block.getNumArguments() != 2 || block.empty() ||
        llvm::hasSingleElement(block) ||
        std::next(block.begin(), 2) != block.end() ||
        getElementTypeOrSelf(block.getArgument(0).getType()) !=
            operandElementType) {
      return std::nullopt;
    }
    Operation &reduction = block.front();
    if (reduction.getNumResults() != 1 || reduction.getNumOperands() != 2 ||
        !reduction.hasTrait<OpTrait::Elementwise>() ||
        !block.back().mightHaveTrait<OpTrait::IsTerminator>()) {
      return std::nullopt;
    }
    Value lhs = reduction.getOperand(0);
    Value rhs = reduction.getOperand(1);
    if (!((lhs == block.getArgument(0) && rhs == block.getArgument(1)) ||
          (lhs == block.getArgument(1) && rhs == block.getArgument(0)))) {
      return std::nullopt;
    }
    return convertToFlowCollectiveReductionOp(reduction);
  }

  // Lowers |op| as an all-reduce over the same groups, which handles any
  // reducer and type the all-reduce fallback does, and keeps the block at
  // this rank's position.
  static LogicalResult
  lowerThroughAllReduce(mlir::stablehlo::ReduceScatterOp op,
                        DenseIntElementsAttr replicaGroups, int32_t numReplicas,
                        int32_t numPartitions,
                        ConversionPatternRewriter &rewriter) {
    Location loc = op.getLoc();
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    // The reducer's type may be wider than the operand's.
    auto allReduceType = cast<RankedTensorType>(op.getOperand().getType())
                             .clone(resultType.getElementType());
    auto allReduce = mlir::stablehlo::AllReduceOp::create(
        rewriter, loc, TypeRange{allReduceType}, ValueRange{op.getOperand()},
        op.getReplicaGroupsAttr(), op.getChannelHandleAttr(),
        op.getUseGlobalDeviceIds());
    rewriter.inlineRegionBefore(op.getComputation(), allReduce.getComputation(),
                                allReduce.getComputation().end());
    Value reduced = allReduce.getResult(0);

    // The all-reduce splits its own channel; position and group size come
    // from the groups, so a second split is not needed.
    Value baseChannel = IREE::Flow::ChannelDefaultOp::create(
        rewriter, loc, /*group=*/StringAttr{});
    DenseIntElementsAttr rankGroups =
        getRankGroups(op.getChannelHandleAttr(), numReplicas, numPartitions,
                      replicaGroups, op.getUseGlobalDeviceIds(), rewriter);
    Value rank = buildGroupPosition(loc, baseChannel, rankGroups, rewriter);
    Value groupSize =
        rankGroups
            ? arith::ConstantIndexOp::create(rewriter, loc,
                                             rankGroups.getType().getDimSize(1))
                  .getResult()
            : IREE::Flow::ChannelCountOp::create(rewriter, loc, baseChannel)
                  .getResult();
    int64_t scatterDim = op.getScatterDimension();
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    SmallVector<Value> starts(resultType.getRank(), zero);
    SmallVector<Value> limits;
    SmallVector<Value> strides(resultType.getRank(), one);
    for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
      int64_t size = resultType.getDimSize(dim);
      Value extent;
      if (!ShapedType::isDynamic(size)) {
        extent = arith::ConstantIndexOp::create(rewriter, loc, size);
      } else {
        extent = tensor::DimOp::create(rewriter, loc, reduced, dim);
        if (dim == scatterDim) {
          extent = arith::DivUIOp::create(rewriter, loc, extent, groupSize);
        }
      }
      limits.push_back(extent);
    }
    starts[scatterDim] =
        arith::MulIOp::create(rewriter, loc, rank, limits[scatterDim]);
    limits[scatterDim] = arith::AddIOp::create(
        rewriter, loc, starts[scatterDim], limits[scatterDim]);
    auto indicesType =
        RankedTensorType::get({resultType.getRank()}, rewriter.getIndexType());
    auto indices = [&](ValueRange values) -> Value {
      return tensor::FromElementsOp::create(rewriter, loc, indicesType, values);
    };
    // A StableHLO slice leaves unsigned types to the type converter.
    rewriter.replaceOpWithNewOp<mlir::stablehlo::RealDynamicSliceOp>(
        op, resultType, reduced, indices(starts), indices(limits),
        indices(strides));
    return success();
  }

  LogicalResult
  matchAndRewrite(mlir::stablehlo::ReduceScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (checkCollectiveAttrs(op, rewriter).failed()) {
      return failure();
    }

    Location loc = op.getLoc();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    int32_t numReplicas = getNumReplicas(moduleOp);
    int32_t numPartitions = getNumPartitions(moduleOp);

    DenseIntElementsAttr replicateGroups =
        dyn_cast<DenseIntElementsAttr>(op.getReplicaGroups());
    if (!replicateGroups) {
      return rewriter.notifyMatchFailure(op,
                                         "replica_groups must be a constant");
    }

    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    // A reducer wider than the operand reduces the promoted operand.
    std::optional<IREE::Flow::CollectiveReductionOp> redOp =
        matchNativeReduction(op.getComputation().front(),
                             resultType.getElementType());
    // Get the collective element type attribute.
    IREE::Flow::CollectiveElementTypeAttr elementTypeAttr =
        getStableHloCollectiveElementTypeAttr(resultType);
    if (!redOp || !elementTypeAttr) {
      return lowerThroughAllReduce(op, replicateGroups, numReplicas,
                                   numPartitions, rewriter);
    }
    auto convertedResultType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    FailureOr<Value> promotedInput =
        promoteAllReduceInput(loc, adaptor.getOperand(),
                              getElementTypeOrSelf(op.getOperand().getType()),
                              convertedResultType.getElementType(), rewriter);
    if (failed(promotedInput)) {
      return lowerThroughAllReduce(op, replicateGroups, numReplicas,
                                   numPartitions, rewriter);
    }
    // Convert stablehlo reduction op into flow reduction op.
    auto reductionOpAttr =
        IREE::Flow::CollectiveReductionOpAttr::get(op.getContext(), *redOp);

    // Create a channel.
    Value channel = createChannelWithGroupInfo(
        loc, op.getChannelHandleAttr(), numReplicas, numPartitions,
        replicateGroups, op.getUseGlobalDeviceIds(), rewriter);

    // When scatter_dimension != 0, we need to transpose between 0 and
    // scatter_dimension before and after the flow reduce_scatter op.
    uint64_t scatterDim = op.getScatterDimension();
    auto inputType = cast<RankedTensorType>(op.getOperand().getType());
    SmallVector<int64_t> reduceInputShape(inputType.getShape());
    Value reduceInput = *promotedInput;
    DenseI64ArrayAttr permutationAttr;

    SmallVector<int64_t> scatterResultShape(resultType.getShape());
    auto elemType = getElementTypeOrSelf(reduceInput.getType());

    if (scatterDim != 0) {
      auto permutation =
          llvm::to_vector(llvm::seq<int64_t>(0, scatterResultShape.size()));
      std::swap(permutation[0], permutation[scatterDim]);
      permutationAttr = rewriter.getDenseI64ArrayAttr(permutation);
      std::swap(reduceInputShape[0], reduceInputShape[scatterDim]);
      std::swap(scatterResultShape[0], scatterResultShape[scatterDim]);
      // Transpose the input.
      reduceInput = mlir::stablehlo::TransposeOp::create(
          rewriter, loc, RankedTensorType::get(reduceInputShape, elemType),
          reduceInput, permutationAttr);
    }

    // Create an empty tensor for the result.
    // The scatter dimension is divided across the channel's participants.
    SmallVector<Value> targetDynamicDims;
    for (auto [dim, size] : llvm::enumerate(scatterResultShape)) {
      if (!ShapedType::isDynamic(size)) {
        continue;
      }
      Value dynamicSize =
          tensor::DimOp::create(rewriter, loc, reduceInput, dim);
      if (dim == 0) {
        Value participants =
            IREE::Flow::ChannelCountOp::create(rewriter, loc, channel);
        dynamicSize =
            arith::DivUIOp::create(rewriter, loc, dynamicSize, participants);
      }
      targetDynamicDims.push_back(dynamicSize);
    }
    auto scatterTargetType =
        RankedTensorType::get(scatterResultShape, elemType);
    Value target = tensor::EmptyOp::create(rewriter, loc, scatterTargetType,
                                           targetDynamicDims);
    Value scatterResult = IREE::Flow::CollectiveReduceScatterOp::create(
        rewriter, op.getLoc(), reductionOpAttr, elementTypeAttr, target,
        reduceInput, channel);

    if (scatterDim != 0) {
      scatterResult = mlir::stablehlo::TransposeOp::create(
          rewriter, loc, resultType, scatterResult, permutationAttr);
    }

    rewriter.replaceOp(op, scatterResult);
    return success();
  }
};

struct CollectivePermuteOpConversion final
    : OpConversionPattern<mlir::stablehlo::CollectivePermuteOp> {
  using OpConversionPattern<
      mlir::stablehlo::CollectivePermuteOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::CollectivePermuteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    int32_t numReplicas = getNumReplicas(moduleOp);
    int32_t numPartitions = getNumPartitions(moduleOp);

    // Replica group consists of all partitions or all replicas depending on the
    // mode. If numPartitions is not set, a single group will result in the base
    // channel being used.
    int64_t channelId =
        op.getChannelHandleAttr() ? op.getChannelHandleAttr().getHandle() : 0;
    auto mode = getCollectiveOpGroupMode(channelId,
                                         /*useGlobalDeviceIds=*/std::nullopt);
    int64_t numParticipants = mode == CollectiveOpGroupMode::CrossReplica
                                  ? numReplicas
                                  : numPartitions;
    if (numParticipants == -1) {
      numParticipants = 1;
    }
    SmallVector<Attribute> replicaGroups;
    for (int64_t i = 0; i < numParticipants; ++i) {
      replicaGroups.push_back(rewriter.getI64IntegerAttr(i));
    }
    auto type =
        RankedTensorType::get({1, numParticipants}, rewriter.getI64Type());
    auto replicaGroupsAttr = DenseIntElementsAttr::get(type, replicaGroups);

    auto inputType = cast<RankedTensorType>(op.getOperand().getType());
    auto transportPlan = analyzeCollectiveTransport(
        cast<RankedTensorType>(adaptor.getOperand().getType()), inputType);
    if (failed(transportPlan)) {
      return rewriter.notifyMatchFailure(op, "unsupported input type");
    }
    DenseIntElementsAttr sourceTargetPairs = op.getSourceTargetPairs();
    auto values = sourceTargetPairs.getValues<int64_t>();
    int64_t maxRank = 0;
    for (int64_t rank : values) {
      if (rank > std::numeric_limits<int16_t>::max()) {
        return rewriter.notifyMatchFailure(
            op, "source or target id exceeds maximum value of 16-bit integer");
      }
      maxRank = std::max(maxRank, rank);
    }
    // Create a channel.
    Value channel = createChannelWithGroupInfo(
        loc, op.getChannelHandleAttr(), numReplicas, numPartitions,
        replicaGroupsAttr, /*useGlobalDeviceIds=*/std::nullopt, rewriter);

    auto transport = emitCollectiveTransport(op.getLoc(), adaptor.getOperand(),
                                             *transportPlan, rewriter);

    // Create tables. -1 is used to indicate no send or recv.
    IndexSet indexSet(loc, rewriter);
    Value noSendOrRecv = indexSet.get(-1);
    SmallVector<Value> sendTable(maxRank + 1, noSendOrRecv);
    SmallVector<Value> recvTable(maxRank + 1, noSendOrRecv);
    for (auto i = values.begin(); i != values.end(); ++i) {
      int64_t source = (*i);
      int64_t target = (*++i);
      sendTable[source] = indexSet.get(target);
      recvTable[target] = indexSet.get(source);
    }
    // Look up the local send/recv values using rank.
    Value rank =
        IREE::Flow::ChannelRankOp::create(rewriter, loc, channel).getResult();
    Value send = IREE::Util::SwitchOp::create(rewriter, loc, rank, noSendOrRecv,
                                              sendTable);
    Value recv = IREE::Util::SwitchOp::create(rewriter, loc, rank, noSendOrRecv,
                                              recvTable);

    SmallVector<Value> movedParts;
    for (Value input : transport.parts) {
      // Create an empty tensor for the result.
      SmallVector<Value> targetDynamicDims;
      for (auto [dim, size] : llvm::enumerate(inputType.getShape())) {
        if (ShapedType::isDynamic(size)) {
          targetDynamicDims.push_back(
              tensor::DimOp::create(rewriter, op.getLoc(), input, dim));
        }
      }
      auto targetType = cast<RankedTensorType>(input.getType());
      Value target = tensor::EmptyOp::create(rewriter, op.getLoc(), targetType,
                                             targetDynamicDims);
      movedParts.push_back(IREE::Flow::CollectiveSendRecvOp::create(
                               rewriter, op.getLoc(), transport.elementType,
                               target, input, channel, send, recv)
                               .getResult());
    }
    rewriter.replaceOp(op,
                       decodeCollectiveTransport(
                           op.getLoc(), movedParts,
                           getElementTypeOrSelf(adaptor.getOperand().getType()),
                           rewriter));
    return success();
  }
};

// The transport and integer sum types for one broadcast input. All inputs are
// validated before channel creation or any transport conversion.
struct BroadcastOperandPlan {
  Value input;
  CollectiveTransportPlan transport;
  RankedTensorType rawBitsType;
  RankedTensorType sumType;
  IREE::Flow::CollectiveElementTypeAttr sumElementType;
};

static FailureOr<BroadcastOperandPlan> analyzeBroadcastOperand(Value input) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType) {
    return failure();
  }
  auto transport = analyzeCollectiveTransport(inputType, inputType);
  if (failed(transport)) {
    return failure();
  }
  int64_t widthInBits = transport->storageType.getElementTypeBitWidth();
  // NCCL and RCCL have no 16-bit integer sum. Widen those bits to 32 bits.
  int64_t sumWidthInBits = widthInBits == 16 ? 32 : widthInBits;
  std::optional<IREE::Flow::CollectiveElementType> sumElementType;
  switch (sumWidthInBits) {
  case 8:
    sumElementType = IREE::Flow::CollectiveElementType::Uint8;
    break;
  case 32:
    sumElementType = IREE::Flow::CollectiveElementType::Uint32;
    break;
  case 64:
    sumElementType = IREE::Flow::CollectiveElementType::Uint64;
    break;
  }
  if (!sumElementType) {
    return failure();
  }
  MLIRContext *context = input.getContext();
  return BroadcastOperandPlan{
      input, *transport,
      transport->storageType.clone(IntegerType::get(context, widthInBits)),
      transport->storageType.clone(IntegerType::get(context, sumWidthInBits)),
      IREE::Flow::CollectiveElementTypeAttr::get(context, *sumElementType)};
}

// Sums the root's bits with zeros from every other member. This transports
// signed zeros and NaN payloads without floating-point arithmetic.
static Value emitBroadcastOperand(Location loc,
                                  const BroadcastOperandPlan &plan,
                                  Value isRoot, Value channel,
                                  OpBuilder &builder) {
  CollectiveTransport transport =
      emitCollectiveTransport(loc, plan.input, plan.transport, builder);
  SmallVector<Value> movedParts;
  for (Value part : transport.parts) {
    auto partType = cast<RankedTensorType>(part.getType());
    Value bits = part;
    if (plan.rawBitsType != partType) {
      bits = arith::BitcastOp::create(builder, loc, plan.rawBitsType, part);
    }
    if (plan.sumType != plan.rawBitsType) {
      bits = arith::ExtUIOp::create(builder, loc, plan.sumType, bits);
    }
    SmallVector<Value> dynamicDims =
        tensor::createDynamicDimValues(builder, loc, part);
    Value zero = arith::ConstantIntOp::create(builder, loc,
                                              plan.sumType.getElementType(), 0);
    Value zeros = builder.createOrFold<tensor::SplatOp>(loc, plan.sumType, zero,
                                                        dynamicDims);
    Value own = arith::SelectOp::create(builder, loc, isRoot, bits, zeros);
    Value target =
        tensor::EmptyOp::create(builder, loc, plan.sumType, dynamicDims);
    Value moved = IREE::Flow::CollectiveAllReduceOp::create(
                      builder, loc,
                      IREE::Flow::CollectiveReductionOpAttr::get(
                          builder.getContext(),
                          IREE::Flow::CollectiveReductionOp::ReductionSum),
                      plan.sumElementType, target, own, channel)
                      .getResult();
    if (plan.sumType != plan.rawBitsType) {
      moved = arith::TruncIOp::create(builder, loc, plan.rawBitsType, moved);
    }
    if (plan.rawBitsType != partType) {
      moved = arith::BitcastOp::create(builder, loc, partType, moved);
    }
    movedParts.push_back(moved);
  }
  return decodeCollectiveTransport(
      loc, movedParts,
      cast<RankedTensorType>(plan.input.getType()).getElementType(), builder);
}

// Broadcasts from each group's root; ranks outside every group receive zeros.
struct CollectiveBroadcastOpConversion final
    : OpConversionPattern<mlir::stablehlo::CollectiveBroadcastOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::CollectiveBroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto replicaGroups = dyn_cast<DenseIntElementsAttr>(op.getReplicaGroups());
    if (!replicaGroups) {
      return rewriter.notifyMatchFailure(op,
                                         "replica_groups must be a constant");
    }
    ValueRange inputs = adaptor.getOperands();
    Value roots;
    if (op.getHasDynamicRoot()) {
      roots = inputs.back();
      inputs = inputs.drop_back();
    }
    SmallVector<BroadcastOperandPlan> plans;
    for (Value input : inputs) {
      auto plan = analyzeBroadcastOperand(input);
      if (failed(plan)) {
        return rewriter.notifyMatchFailure(op, "unsupported operand type");
      }
      plans.push_back(*plan);
    }

    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    Value position;
    Value channel = createChannelWithGroupInfo(
        loc, op.getChannelHandleAttr(), getNumReplicas(moduleOp),
        getNumPartitions(moduleOp), replicaGroups,
        /*useGlobalDeviceIds=*/std::nullopt, rewriter, &position,
        /*channelOutsideGroups=*/true);
    IndexSet indexSet(loc, rewriter);
    int64_t groupSize = replicaGroups.getType().getDimSize(1);
    SmallVector<Value> results;
    for (auto [index, plan] : llvm::enumerate(plans)) {
      Value root = indexSet.get(0);
      Value rootInGroup;
      if (roots) {
        Value dynamicRoot = tensor::ExtractOp::create(
            rewriter, loc, roots, ValueRange{indexSet.get(index)});
        root = arith::IndexCastOp::create(rewriter, loc,
                                          rewriter.getIndexType(), dynamicRoot);
        // A root outside the group names no member, so no rank waits on it.
        rootInGroup =
            arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ult,
                                  root, indexSet.get(groupSize));
      }
      Value isRoot = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::eq, position, root);
      if (roots) {
        isRoot = arith::AndIOp::create(rewriter, loc, isRoot, rootInGroup);
      }
      results.push_back(
          emitBroadcastOperand(loc, plan, isRoot, channel, rewriter));
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

// Reduces with an all_reduce whose result only each group's root keeps; every
// other process gets zeros.
struct CollectiveReduceOpConversion final
    : OpConversionPattern<mlir::stablehlo::CollectiveReduceOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::CollectiveReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto replicaGroups = dyn_cast<DenseIntElementsAttr>(op.getReplicaGroups());
    if (!replicaGroups) {
      return rewriter.notifyMatchFailure(op,
                                         "replica_groups must be a constant");
    }
    Location loc = op.getLoc();
    ValueRange operands = op.getOperands();
    Value roots;
    if (op.getHasDynamicRoot()) {
      roots = operands.back();
      operands = operands.drop_back();
    }
    // The all_reduce groups the processes as collective_reduce does.
    auto moduleOp = op->getParentOfType<ModuleOp>();
    bool globalIds = op.getUseGlobalDeviceIds();
    auto allReduce = mlir::stablehlo::AllReduceOp::create(
        rewriter, loc, op.getResultTypes(), operands, replicaGroups,
        op.getChannelHandleAttr(), globalIds);
    rewriter.inlineRegionBefore(op.getComputation(), allReduce.getComputation(),
                                allReduce.getComputation().end());

    Value baseChannel = IREE::Flow::ChannelDefaultOp::create(
        rewriter, loc, /*group=*/StringAttr{});
    DenseIntElementsAttr rankGroups = getRankGroups(
        op.getChannelHandleAttr(), getNumReplicas(moduleOp),
        getNumPartitions(moduleOp), replicaGroups, globalIds, rewriter);
    Value position = buildGroupPosition(loc, baseChannel, rankGroups, rewriter);

    IndexSet indexSet(loc, rewriter);
    int64_t groupSize =
        cast<ShapedType>((rankGroups ? rankGroups : replicaGroups).getType())
            .getDimSize(1);
    SmallVector<Value> results;
    for (auto [index, reduced] : llvm::enumerate(allReduce.getResults())) {
      Value root = indexSet.get(0);
      Value rootInGroup;
      if (roots) {
        Value rootIndex = indexSet.get(index);
        Value dynamicRoot = tensor::ExtractOp::create(rewriter, loc, roots,
                                                      ValueRange{rootIndex});
        root = arith::IndexCastOp::create(rewriter, loc,
                                          rewriter.getIndexType(), dynamicRoot);
        // A root outside the group names no member, as for the broadcast.
        rootInGroup =
            arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ult,
                                  root, indexSet.get(groupSize));
      }
      Value isRoot = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::eq, position, root);
      if (roots) {
        isRoot = arith::AndIOp::create(rewriter, loc, isRoot, rootInGroup);
      }
      Value predicate = tensor::FromElementsOp::create(
          rewriter, loc, RankedTensorType::get({}, rewriter.getI1Type()),
          ValueRange{isRoot});
      auto resultType = cast<RankedTensorType>(reduced.getType());
      auto scalarType = RankedTensorType::get({}, resultType.getElementType());
      Value zero = mlir::stablehlo::ConstantOp::create(
          rewriter, loc, cast<ElementsAttr>(rewriter.getZeroAttr(scalarType)));
      // A scalar result needs no broadcast, and an empty shape cannot be built.
      Value zeros = zero;
      if (resultType.getRank() > 0) {
        SmallVector<Value> extents;
        for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
          extents.push_back(tensor::DimOp::create(rewriter, loc, reduced, dim));
        }
        Value shape = tensor::FromElementsOp::create(rewriter, loc, extents);
        zeros = mlir::stablehlo::DynamicBroadcastInDimOp::create(
            rewriter, loc, resultType, zero, shape,
            rewriter.getDenseI64ArrayAttr({}));
      }
      results.push_back(mlir::stablehlo::SelectOp::create(
          rewriter, loc, resultType, predicate, reduced, zeros));
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

} // namespace

LogicalResult flattenMeshAxesReplicaGroups(Operation *root) {
  SymbolTableCollection symbols;
  // Every replacement is computed first, so a bad reference rewrites nothing.
  SmallVector<std::pair<Operation *, DenseIntElementsAttr>> replacements;
  WalkResult result = root->walk([&](Operation *op) {
    auto meshAxes =
        op->getAttrOfType<mlir::stablehlo::ReplicaGroupMeshAxesAttr>(
            "replica_groups");
    if (!meshAxes) {
      return WalkResult::advance();
    }
    Attribute mesh = meshAxes.getMesh();
    if (auto symbol = dyn_cast<FlatSymbolRefAttr>(mesh)) {
      // StableHLO's interpreter and compatibility expander read these names.
      Operation *declaration = symbols.lookupNearestSymbolFrom(op, symbol);
      mesh = nullptr;
      for (StringRef name : {"mesh", "stablehlo.mesh"}) {
        if (declaration && !mesh) {
          mesh = declaration->getAttrOfType<mlir::stablehlo::MeshAttr>(name);
        }
      }
      if (!mesh) {
        op->emitOpError() << "replica_groups mesh " << symbol
                          << " carries no mesh or stablehlo.mesh attribute";
        return WalkResult::interrupt();
      }
    }
    FailureOr<SmallVector<SmallVector<int64_t>>> groups =
        mlir::stablehlo::flattenReplicaGroupMeshAxes(mesh, meshAxes.getAxes(),
                                                     op->getLoc());
    if (failed(groups)) {
      return WalkResult::interrupt();
    }
    int64_t groupSize = groups->empty() ? 0 : groups->front().size();
    SmallVector<int64_t> flattened;
    for (ArrayRef<int64_t> group : *groups) {
      flattened.append(group.begin(), group.end());
    }
    auto type =
        RankedTensorType::get({static_cast<int64_t>(groups->size()), groupSize},
                              IntegerType::get(op->getContext(), 64));
    replacements.emplace_back(op, DenseIntElementsAttr::get(type, flattened));
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  for (auto [op, groups] : replacements) {
    op->setAttr("replica_groups", groups);
  }
  return success();
}

static bool isCrossReplica(mlir::stablehlo::ChannelHandleAttr handle) {
  return getCollectiveOpGroupMode(handle.getHandle(),
                                  /*useGlobalDeviceIds=*/std::nullopt) ==
         CollectiveOpGroupMode::CrossReplica;
}

// Returns the channel of |handle|, named apart from other handles and held by
// a module global: a group whose last handle closes drops waiting messages.
static Value loadHandleChannel(Operation *op,
                               mlir::stablehlo::ChannelHandleAttr handle,
                               ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  auto moduleOp = op->getParentOfType<ModuleOp>();
  int64_t id = handle.getHandle();
  std::string handleName = std::to_string(id);
  std::string baseName = id < 0 ? "__stablehlo_channel_m" + handleName.substr(1)
                                : "__stablehlo_channel_" + handleName;
  // Skips symbols that are not channel globals; every transfer on |handle|
  // probes the same names and so finds the same global.
  std::string name = baseName;
  IREE::Util::GlobalOp globalOp;
  for (int suffix = 0;; ++suffix) {
    Operation *symbol = moduleOp.lookupSymbol(name);
    globalOp = dyn_cast_if_present<IREE::Util::GlobalOp>(symbol);
    if (!symbol ||
        (globalOp && isa<IREE::Flow::ChannelType>(globalOp.getType()))) {
      break;
    }
    globalOp = nullptr;
    name = (baseName + "_" + Twine(suffix)).str();
  }
  if (!globalOp) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());
    globalOp = IREE::Util::GlobalOp::create(
        rewriter, loc, name, /*isMutable=*/false,
        rewriter.getType<IREE::Flow::ChannelType>());
    globalOp.setPrivate();
    auto initializerOp = IREE::Util::InitializerOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(initializerOp.addEntryBlock());
    Value channel = IREE::Flow::ChannelDefaultOp::create(
        rewriter, loc,
        rewriter.getStringAttr("stablehlo.channel." + Twine(id)));
    globalOp.createStoreOp(loc, channel, rewriter);
    IREE::Util::ReturnOp::create(rewriter, loc);
  }
  return globalOp.createLoadOp(loc, rewriter).getLoadedGlobalValue();
}

// Moves |payloads|, of StableHLO types |logicalTypes|, with one timed send_recv
// per part, in order after |fence|, on a channel named for |handle|. A send
// passes its inputs; a recv passes empty tensors and gets the moved values in
// |received|. Returns the completion fence.
static Value lowerPeerTransfer(Operation *op,
                               mlir::stablehlo::ChannelHandleAttr handle,
                               DenseIntElementsAttr pairs, bool isSend,
                               ValueRange payloads,
                               ArrayRef<RankedTensorType> logicalTypes,
                               Value fence, SmallVectorImpl<Value> &received,
                               ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  int64_t numPartitions =
      std::max(getNumPartitions(op->getParentOfType<ModuleOp>()), 1);
  bool crossReplica = isCrossReplica(handle);

  Value channel = loadHandleChannel(op, handle, rewriter);
  Value rank = IREE::Flow::ChannelRankOp::create(rewriter, loc, channel);
  IndexSet indexSet(loc, rewriter);
  Value none = indexSet.get(-1);
  Value id = rank;
  Value partition;
  if (numPartitions > 1) {
    Value partitions = indexSet.get(numPartitions);
    partition = arith::RemUIOp::create(rewriter, loc, rank, partitions);
    id = crossReplica ? arith::DivUIOp::create(rewriter, loc, rank, partitions)
                            .getResult()
                      : partition;
  }
  SmallVector<int64_t> ids = llvm::to_vector(pairs.getValues<int64_t>());
  SmallVector<Value> table(*llvm::max_element(ids) + 1, none);
  for (size_t i = 0; i < ids.size(); i += 2) {
    if (isSend) {
      table[ids[i]] = indexSet.get(ids[i + 1]);
    } else {
      table[ids[i + 1]] = indexSet.get(ids[i]);
    }
  }
  Value peer = IREE::Util::SwitchOp::create(rewriter, loc, id, none, table);
  if (numPartitions > 1) {
    // Group ids become ranks of the channel, which spans every process.
    Value partitions = indexSet.get(numPartitions);
    Value world;
    if (crossReplica) {
      world = arith::AddIOp::create(
          rewriter, loc, arith::MulIOp::create(rewriter, loc, peer, partitions),
          partition);
    } else {
      world = arith::AddIOp::create(
          rewriter, loc, arith::SubIOp::create(rewriter, loc, rank, partition),
          peer);
    }
    Value isNone = arith::CmpIOp::create(rewriter, loc,
                                         arith::CmpIPredicate::eq, peer, none);
    peer = arith::SelectOp::create(rewriter, loc, isNone, none, world);
  }
  Value sendPeer = isSend ? peer : none;
  Value recvPeer = isSend ? none : peer;

  Value timepoint = IREE::Flow::TimepointImportOp::create(
      rewriter, loc, rewriter.getType<IREE::Flow::TimepointType>(),
      ValueRange{fence});
  auto transfer = [&](Value source,
                      IREE::Flow::CollectiveElementTypeAttr elementType) {
    auto sourceType = cast<RankedTensorType>(source.getType());
    Value target = tensor::EmptyOp::create(rewriter, loc, sourceType.getShape(),
                                           sourceType.getElementType());
    auto sendRecv = IREE::Flow::CollectiveSendRecvOp::create(
        rewriter, loc, elementType, target, source, channel, sendPeer, recvPeer,
        timepoint);
    timepoint = sendRecv.getResultTimepoint();
    return sendRecv.getResult();
  };
  if (payloads.empty()) {
    // The empty message carries the rendezvous of a payload-free transfer.
    transfer(
        IREE::Flow::TensorAllocaOp::create(
            rewriter, loc, RankedTensorType::get({0}, rewriter.getI8Type()),
            ValueRange{}),
        IREE::Flow::CollectiveElementTypeAttr::get(
            rewriter.getContext(), IREE::Flow::CollectiveElementType::Uint8));
  }
  for (auto [payload, logicalType] : llvm::zip_equal(payloads, logicalTypes)) {
    FailureOr<CollectiveTransport> transport =
        encodeCollectiveTransport(loc, payload, logicalType, rewriter);
    assert(succeeded(transport) && "verified by verifyPeerTransfer");
    SmallVector<Value> moved;
    for (Value part : transport->parts) {
      moved.push_back(transfer(part, transport->elementType));
    }
    if (!isSend) {
      received.push_back(decodeCollectiveTransport(
          loc, moved, getElementTypeOrSelf(payload.getType()), rewriter));
    }
  }
  return IREE::Flow::TimepointExportOp::create(
             rewriter, loc, TypeRange{rewriter.getType<IREE::HAL::FenceType>()},
             timepoint)
      .getResult(0);
}

static SmallVector<RankedTensorType> getPayloadTypes(TypeRange types) {
  return llvm::map_to_vector(
      types, [](Type type) { return cast<RankedTensorType>(type); });
}

namespace {

struct SendOpConversion final : OpConversionPattern<mlir::stablehlo::SendOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::SendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getIsHostTransfer()) {
      return rewriter.notifyMatchFailure(op, "host transfer");
    }
    SmallVector<Value> received;
    Value fence = lowerPeerTransfer(
        op, op.getChannelHandle(), *op.getSourceTargetPairs(), /*isSend=*/true,
        adaptor.getInputs(), getPayloadTypes(op.getInputs().getTypes()),
        adaptor.getToken(), received, rewriter);
    rewriter.replaceOp(op, fence);
    return success();
  }
};

struct RecvOpConversion final : OpConversionPattern<mlir::stablehlo::RecvOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::RecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getIsHostTransfer()) {
      return rewriter.notifyMatchFailure(op, "host transfer");
    }
    SmallVector<RankedTensorType> logicalTypes =
        getPayloadTypes(TypeRange(op->getResultTypes()).drop_back());
    // The sources go unread; allocas keep CSE from merging them with targets.
    SmallVector<Value> payloads;
    for (RankedTensorType logicalType : logicalTypes) {
      payloads.push_back(IREE::Flow::TensorAllocaOp::create(
          rewriter, op.getLoc(), getTypeConverter()->convertType(logicalType),
          ValueRange{}));
    }
    SmallVector<Value> results;
    Value fence =
        lowerPeerTransfer(op, op.getChannelHandle(), *op.getSourceTargetPairs(),
                          /*isSend=*/false, payloads, logicalTypes,
                          adaptor.getToken(), results, rewriter);
    results.push_back(fence);
    rewriter.replaceOp(op, results);
    return success();
  }
};

} // namespace

LogicalResult verifyPeerTransfer(Operation *op) {
  auto send = dyn_cast<mlir::stablehlo::SendOp>(op);
  auto recv = dyn_cast<mlir::stablehlo::RecvOp>(op);
  mlir::stablehlo::ChannelHandleAttr handle =
      send ? send.getChannelHandle() : recv.getChannelHandle();
  std::optional<DenseIntElementsAttr> pairs =
      send ? send.getSourceTargetPairs() : recv.getSourceTargetPairs();
  TypeRange payloadTypes = send ? TypeRange(send.getInputs().getTypes())
                                : TypeRange(op->getResultTypes()).drop_back();
  constexpr int64_t kDeviceToDeviceChannelType = 1;
  if (handle.getType() != kDeviceToDeviceChannelType) {
    return op->emitOpError()
           << "peer transfers need a device-to-device channel";
  }
  if (!pairs || pairs->empty()) {
    return op->emitOpError() << "peer transfers need source_target_pairs";
  }
  ShapedType pairsType = pairs->getType();
  if (pairsType.getRank() != 2 || pairsType.getDimSize(1) != 2) {
    return op->emitOpError() << "source_target_pairs must have shape Nx2";
  }
  auto moduleOp = op->getParentOfType<ModuleOp>();
  int64_t numReplicas = std::max(getNumReplicas(moduleOp), 1);
  int64_t numPartitions = std::max(getNumPartitions(moduleOp), 1);
  int64_t groupSize = isCrossReplica(handle) ? numReplicas : numPartitions;
  // Peers are packed as signed 16-bit ranks of a channel over every process.
  int64_t maxProcesses = int64_t{std::numeric_limits<int16_t>::max()} + 1;
  if (numReplicas * numPartitions > maxProcesses) {
    return op->emitOpError()
           << "peer transfers address at most " << maxProcesses << " processes";
  }
  llvm::SmallDenseSet<int64_t> sources;
  llvm::SmallDenseSet<int64_t> targets;
  SmallVector<int64_t> ids = llvm::to_vector(pairs->getValues<int64_t>());
  for (size_t i = 0; i < ids.size(); i += 2) {
    for (int64_t id : {ids[i], ids[i + 1]}) {
      if (id < 0 || id >= groupSize) {
        return op->emitOpError() << "source_target_pairs id " << id
                                 << " is outside the group of " << groupSize;
      }
    }
    if (!sources.insert(ids[i]).second) {
      return op->emitOpError()
             << "source_target_pairs repeats source " << ids[i];
    }
    if (!targets.insert(ids[i + 1]).second) {
      return op->emitOpError()
             << "source_target_pairs repeats target " << ids[i + 1];
    }
  }
  for (Type type : payloadTypes) {
    auto tensorType = dyn_cast<RankedTensorType>(type);
    if (!tensorType || !tensorType.hasStaticShape()) {
      return op->emitOpError() << "peer transfer payloads need static shapes";
    }
    if (!getTransportKind(tensorType)) {
      return op->emitOpError()
             << "unsupported peer transfer payload type " << type;
    }
  }
  return success();
}

void populateStableHloCollectivesConversionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns) {
  patterns->add<AllGatherOpConversion, AllReduceOpConversion,
                AllToAllOpConversion, CollectiveBroadcastOpConversion,
                CollectivePermuteOpConversion, CollectiveReduceOpConversion,
                PartitionIdOpConversion, ReduceScatterOpConversion,
                RecvOpConversion, ReplicaIdOpConversion, SendOpConversion>(
      typeConverter, context);
}

} // namespace mlir::iree_compiler::stablehlo
