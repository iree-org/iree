// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOTorchQuantization.h"

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOTorchDynamicQuantization.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include "compiler/plugins/input/StableHLO/Conversion/PassDetail.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_VERIFYTORCHQUANTIZATIONPRECISIONPASS
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h.inc"
namespace {

constexpr StringLiteral kProfile = "fbgemm_scalar_f32_v1";
constexpr StringLiteral kPT2EProfile = "pt2e_decomposed_v1";

enum class StorageKind { QInt8, QUInt8, QInt32 };

struct CompositeSpec {
  RankedTensorType dataType;
  RankedTensorType scaleType;
  RankedTensorType zeroPointType;
  RankedTensorType resultType;
  StorageKind storage;
  std::optional<int64_t> axis;
};

static std::optional<StorageKind> parseStorageKind(StringRef kind) {
  if (kind == "qint8") {
    return StorageKind::QInt8;
  }
  if (kind == "quint8") {
    return StorageKind::QUInt8;
  }
  if (kind == "qint32") {
    return StorageKind::QInt32;
  }
  return std::nullopt;
}

static int64_t storageMin(StorageKind storage) {
  return storage == StorageKind::QUInt8
             ? 0
             : (storage == StorageKind::QInt8
                    ? -128
                    : std::numeric_limits<int32_t>::min());
}

static int64_t storageMax(StorageKind storage) {
  return storage == StorageKind::QUInt8
             ? 255
             : (storage == StorageKind::QInt8
                    ? 127
                    : std::numeric_limits<int32_t>::max());
}

// Unknown constants have no range fact. Splat tensors need only one value
// checked, and arbitrary-width APInts are tested before conversion to int64_t.
static std::optional<bool> getConstantRangeMembership(Value value,
                                                      int64_t minimum,
                                                      int64_t maximum,
                                                      bool isUnsigned = false) {
  DenseIntElementsAttr constant;
  if (!value || !matchPattern(value, m_Constant(&constant))) {
    return std::nullopt;
  }
  auto isInRange = [minimum, maximum, isUnsigned](const APInt &element) {
    if (isUnsigned ? !element.isIntN(63) : !element.isSignedIntN(64)) {
      return false;
    }
    int64_t number = isUnsigned ? static_cast<int64_t>(element.getZExtValue())
                                : element.getSExtValue();
    return minimum <= number && number <= maximum;
  };
  if (constant.isSplat()) {
    return isInRange(constant.getSplatValue<APInt>());
  }
  return llvm::all_of(constant.getValues<APInt>(), isInRange);
}

// The affine operation requires a zero point on the storage grid. A
// statically off-grid composite retains its reference decomposition.
static bool hasConstantZeroPointOutside(Value zeroPoints, int64_t storageMin,
                                        int64_t storageMax) {
  auto membership =
      getConstantRangeMembership(zeroPoints, storageMin, storageMax);
  return membership && !*membership;
}

static FailureOr<CompositeSpec>
matchTorchQuantization(mlir::stablehlo::CompositeOp op, bool quantize,
                       bool channelCapable) {
  if (!op->getDiscardableAttrs().empty()) {
    return failure();
  }
  auto attrs = getCompositeSpecializationAttributes(op);
  if (!attrs) {
    return failure();
  }

  llvm::SmallDenseSet<StringRef, 4> allowedAttrs{"storage_kind",
                                                 "numerical_profile"};
  if (channelCapable) {
    allowedAttrs.insert("axis");
  }
  for (NamedAttribute attr : attrs) {
    if (!allowedAttrs.contains(attr.getName().strref())) {
      return failure();
    }
  }
  auto storageAttr = attrs.getAs<StringAttr>("storage_kind");
  auto profileAttr = attrs.getAs<StringAttr>("numerical_profile");
  if (!storageAttr || !profileAttr || profileAttr.getValue() != kProfile) {
    return failure();
  }
  auto storage = parseStorageKind(storageAttr.getValue());
  if (!storage) {
    return failure();
  }

  std::optional<int64_t> axis;
  if (auto axisAttr = attrs.getAs<IntegerAttr>("axis")) {
    APInt axisValue = axisAttr.getValue();
    if (!channelCapable || !axisValue.isSignedIntN(64)) {
      return failure();
    }
    axis = axisValue.getSExtValue();
  } else if (attrs.contains("axis")) {
    return failure();
  }

  if (op.getInputs().size() != 3 || op->getNumResults() != 1) {
    return failure();
  }
  auto dataType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
  auto scaleType = dyn_cast<RankedTensorType>(op.getInputs()[1].getType());
  auto zeroPointType = dyn_cast<RankedTensorType>(op.getInputs()[2].getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!dataType || !scaleType || !zeroPointType || !resultType) {
    return failure();
  }
  if (dataType.getShape() != resultType.getShape() ||
      dataType.getEncoding() != resultType.getEncoding() ||
      scaleType.getRank() != (axis ? 1 : 0) ||
      zeroPointType.getRank() != (axis ? 1 : 0) ||
      scaleType.getShape() != zeroPointType.getShape()) {
    return failure();
  }
  if (!scaleType.getElementType().isF64() ||
      !zeroPointType.getElementType().isSignlessInteger(64)) {
    return failure();
  }
  if (axis) {
    if (dataType.getRank() == 0) {
      return failure();
    }
    int64_t rank = dataType.getRank();
    int64_t normalizedAxis = *axis < 0 ? *axis + rank : *axis;
    if (normalizedAxis < 0 || normalizedAxis >= rank) {
      return failure();
    }
    axis = normalizedAxis;
    int64_t inputLength = dataType.getDimSize(*axis);
    int64_t parameterLength = scaleType.getDimSize(0);
    if (!ShapedType::isDynamic(inputLength) &&
        !ShapedType::isDynamic(parameterLength) &&
        inputLength != parameterLength) {
      return failure();
    }
  }

  Type storageType = IntegerType::get(op.getContext(),
                                      *storage == StorageKind::QInt32 ? 32 : 8);
  if (quantize) {
    if (!dataType.getElementType().isF32() ||
        !resultType.getElementType().isSignlessInteger() ||
        resultType.getElementType() != storageType) {
      return failure();
    }
  } else if (!dataType.getElementType().isSignlessInteger() ||
             dataType.getElementType() != storageType ||
             !resultType.getElementType().isF32()) {
    return failure();
  }

  if (!quantize &&
      hasConstantZeroPointOutside(op.getInputs()[2], storageMin(*storage),
                                  storageMax(*storage))) {
    return failure();
  }

  return CompositeSpec{dataType,   scaleType, zeroPointType,
                       resultType, *storage,  axis};
}

static Value createTensorDim(OpBuilder &builder, Location loc, Value tensor,
                             int64_t dim) {
  return tensor::DimOp::create(builder, loc, tensor, dim);
}

static SmallVector<Value> buildDynamicExtents(PatternRewriter &rewriter,
                                              Location loc,
                                              RankedTensorType type,
                                              Value source) {
  SmallVector<Value> dynamicExtents;
  for (int64_t i = 0; i < type.getRank(); ++i) {
    if (ShapedType::isDynamic(type.getDimSize(i))) {
      dynamicExtents.push_back(createTensorDim(rewriter, loc, source, i));
    }
  }
  return dynamicExtents;
}

static ArrayAttr getIndexingMaps(Builder &builder, int64_t rank,
                                 std::optional<int64_t> axis,
                                 bool hasZeroPoint = true) {
  AffineMap identity = builder.getMultiDimIdentityMap(rank);
  SmallVector<AffineExpr> parameterExprs;
  if (axis) {
    parameterExprs.push_back(builder.getAffineDimExpr(*axis));
  }
  AffineMap parameterMap =
      AffineMap::get(rank, 0, parameterExprs, builder.getContext());
  if (!hasZeroPoint) {
    return builder.getAffineMapArrayAttr({identity, parameterMap, identity});
  }
  return builder.getAffineMapArrayAttr(
      {identity, parameterMap, parameterMap, identity});
}

static Value convertScaleToF32(PatternRewriter &rewriter, Location loc,
                               Value scale, RankedTensorType scaleType) {
  auto convertedType = RankedTensorType::get(
      scaleType.getShape(), rewriter.getF32Type(), scaleType.getEncoding());
  return mlir::stablehlo::ConvertOp::create(rewriter, loc, convertedType,
                                            scale);
}

static LogicalResult rewriteQuantize(mlir::stablehlo::CompositeOp op,
                                     PatternRewriter &rewriter,
                                     bool perChannel) {
  FailureOr<CompositeSpec> spec =
      matchTorchQuantization(op, /*quantize=*/true,
                             /*channelCapable=*/perChannel);
  if (failed(spec)) {
    return failure();
  }
  if (spec->axis.has_value() != perChannel) {
    return failure();
  }

  Value input = op.getInputs()[0];
  Value scale64 = op.getInputs()[1];
  Value zeroPoints = op.getInputs()[2];
  Value scale32 =
      convertScaleToF32(rewriter, op.getLoc(), scale64, spec->scaleType);

  Value outputInit = tensor::EmptyOp::create(
      rewriter, op.getLoc(), spec->resultType,
      buildDynamicExtents(rewriter, op.getLoc(), spec->resultType, input));
  bool storageUnsigned = spec->storage == StorageKind::QUInt8;
  rewriter.replaceOpWithNewOp<IREE::LinalgExt::QuantizeAffineOp>(
      op, TypeRange{spec->resultType}, input, scale32, zeroPoints, outputInit,
      getIndexingMaps(rewriter, spec->dataType.getRank(), spec->axis),
      rewriter.getI64IntegerAttr(storageMin(spec->storage)),
      rewriter.getI64IntegerAttr(storageMax(spec->storage)),
      storageUnsigned ? rewriter.getUnitAttr() : UnitAttr(),
      /*zp_unsigned=*/UnitAttr(), /*reciprocal_scale=*/rewriter.getUnitAttr());
  return success();
}

static LogicalResult rewriteDequantize(mlir::stablehlo::CompositeOp op,
                                       PatternRewriter &rewriter) {
  FailureOr<CompositeSpec> spec =
      matchTorchQuantization(op, /*quantize=*/false, /*channelCapable=*/true);
  if (failed(spec)) {
    return failure();
  }

  Value input = op.getInputs()[0];
  Value scale64 = op.getInputs()[1];
  Value zeroPoints = op.getInputs()[2];
  // Torch's per-channel kernel multiplies by the f64 scale and then rounds to
  // f32; its per-tensor kernel multiplies in f32.
  Value scale = spec->axis ? scale64
                           : convertScaleToF32(rewriter, op.getLoc(), scale64,
                                               spec->scaleType);

  Value outputInit = tensor::EmptyOp::create(
      rewriter, op.getLoc(), spec->resultType,
      buildDynamicExtents(rewriter, op.getLoc(), spec->resultType, input));
  bool inputUnsigned = spec->storage == StorageKind::QUInt8;
  rewriter.replaceOpWithNewOp<IREE::LinalgExt::DequantizeAffineOp>(
      op, TypeRange{spec->resultType}, input, scale, zeroPoints, outputInit,
      getIndexingMaps(rewriter, spec->dataType.getRank(), spec->axis),
      /*quant_min=*/IntegerAttr(), /*quant_max=*/IntegerAttr(),
      inputUnsigned ? rewriter.getUnitAttr() : UnitAttr(),
      /*zp_unsigned=*/UnitAttr());
  return success();
}

struct PT2EStorage {
  unsigned width;
  bool isUnsigned;

  int64_t min() const { return isUnsigned ? 0 : llvm::minIntN(width); }
  int64_t max() const {
    return isUnsigned ? static_cast<int64_t>(llvm::maxUIntN(width))
                      : llvm::maxIntN(width);
  }
};

static std::optional<PT2EStorage> parsePT2EStorage(StringRef kind) {
  return llvm::StringSwitch<std::optional<PT2EStorage>>(kind)
      .Case("int8", PT2EStorage{8, false})
      .Case("uint8", PT2EStorage{8, true})
      .Case("int16", PT2EStorage{16, false})
      .Case("uint16", PT2EStorage{16, true})
      .Case("int32", PT2EStorage{32, false})
      .Default(std::nullopt);
}

struct PT2ESpec {
  RankedTensorType dataType;
  RankedTensorType resultType;
  PT2EStorage storage;
  int64_t quantMin;
  int64_t quantMax;
  std::optional<int64_t> axis;
};

// Torch storage is the plain integer tensor: ui8 for torch.uint8, say.
static bool isPT2EStorageType(Type type, PT2EStorage storage) {
  auto integerType = dyn_cast<IntegerType>(type);
  return integerType && integerType.getWidth() == storage.width &&
         (storage.isUnsigned ? integerType.isUnsigned()
                             : integerType.isSignless());
}

static std::optional<int64_t> getI64Attr(DictionaryAttr attrs, StringRef name) {
  auto attr = attrs.getAs<IntegerAttr>(name);
  if (!attr || !attr.getValue().isSignedIntN(64)) {
    return std::nullopt;
  }
  return attr.getValue().getSExtValue();
}

static FailureOr<PT2ESpec>
matchPT2EQuantization(mlir::stablehlo::CompositeOp op, bool quantize,
                      bool perChannel) {
  if (!op->getDiscardableAttrs().empty()) {
    return failure();
  }
  auto attrs = getCompositeSpecializationAttributes(op);
  if (!attrs || attrs.size() != (perChannel ? 5u : 4u)) {
    return failure();
  }
  auto storageAttr = attrs.getAs<StringAttr>("storage_kind");
  auto profileAttr = attrs.getAs<StringAttr>("numerical_profile");
  std::optional<int64_t> quantMin = getI64Attr(attrs, "quant_min");
  std::optional<int64_t> quantMax = getI64Attr(attrs, "quant_max");
  std::optional<int64_t> axis = getI64Attr(attrs, "axis");
  if (!storageAttr || !profileAttr || profileAttr.getValue() != kPT2EProfile ||
      !quantMin || !quantMax || perChannel != axis.has_value()) {
    return failure();
  }
  std::optional<PT2EStorage> storage = parsePT2EStorage(storageAttr.getValue());
  if (!storage || *quantMin > *quantMax || *quantMin < storage->min() ||
      *quantMax > storage->max()) {
    return failure();
  }

  // Only dequantize_per_channel takes an optional zero point.
  size_t numInputs = op.getInputs().size();
  size_t minInputs = !quantize && perChannel ? 2 : 3;
  if (op->getNumResults() != 1 || numInputs < minInputs || numInputs > 3) {
    return failure();
  }
  bool hasZeroPoint = numInputs == 3;
  auto dataType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
  auto scaleType = dyn_cast<RankedTensorType>(op.getInputs()[1].getType());
  auto zeroPointType =
      hasZeroPoint ? dyn_cast<RankedTensorType>(op.getInputs()[2].getType())
                   : RankedTensorType();
  auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!dataType || !scaleType || (hasZeroPoint && !zeroPointType) ||
      !resultType || dataType.getShape() != resultType.getShape() ||
      dataType.getEncoding() != resultType.getEncoding()) {
    return failure();
  }

  Type scaleElementType = scaleType.getElementType();
  if (perChannel) {
    int64_t rank = dataType.getRank();
    if (*axis < 0) {
      *axis += rank;
    }
    if (*axis < 0 || *axis >= rank || scaleType.getRank() != 1 ||
        !isa<Float32Type, Float64Type>(scaleElementType)) {
      return failure();
    }
    SmallVector<int64_t> parameterLengths = {scaleType.getDimSize(0)};
    if (hasZeroPoint) {
      auto zeroPointElementType =
          dyn_cast<IntegerType>(zeroPointType.getElementType());
      if (zeroPointType.getRank() != 1 || !zeroPointElementType ||
          !zeroPointElementType.isSignless() ||
          !llvm::is_contained(ArrayRef<unsigned>{8u, 16u, 32u, 64u},
                              zeroPointElementType.getWidth())) {
        return failure();
      }
      // The source subtracts with Torch's integer promotion. A same-width
      // signed subtraction may wrap before conversion to the scales' type.
      // Keep that reference path unless a wider difference is guaranteed.
      if (!quantize && zeroPointElementType.getWidth() <= storage->width) {
        return failure();
      }
      parameterLengths.push_back(zeroPointType.getDimSize(0));
    }
    parameterLengths.push_back(dataType.getDimSize(*axis));
    if (failed(verifyCompatibleDims(parameterLengths))) {
      return failure();
    }
  } else if (scaleType.getRank() != 0 || !scaleElementType.isF64() ||
             zeroPointType.getRank() != 0 ||
             !zeroPointType.getElementType().isSignlessInteger(64)) {
    return failure();
  }

  // Per-channel dequantization keeps the scales' type; the producer converts
  // to out_dtype after the composite.
  Type storageType =
      quantize ? resultType.getElementType() : dataType.getElementType();
  Type realType =
      quantize ? dataType.getElementType() : resultType.getElementType();
  Type expectedRealType = !quantize && perChannel
                              ? scaleElementType
                              : Float32Type::get(op.getContext());
  if (!isPT2EStorageType(storageType, *storage) ||
      realType != expectedRealType) {
    return failure();
  }
  if (!quantize && hasZeroPoint &&
      hasConstantZeroPointOutside(op.getInputs()[2], storage->min(),
                                  storage->max())) {
    return failure();
  }

  return PT2ESpec{dataType, resultType, *storage, *quantMin, *quantMax, axis};
}

// Reinterprets PT2E storage as the signless type the affine ops take.
static Value castStorage(PatternRewriter &rewriter, Location loc, Value value,
                         Type elementType) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getElementType() == elementType) {
    return value;
  }
  return mlir::stablehlo::BitcastConvertOp::create(
      rewriter, loc, type.clone(elementType), value);
}

static LogicalResult rewritePT2EQuantize(mlir::stablehlo::CompositeOp op,
                                         PatternRewriter &rewriter,
                                         bool perChannel) {
  FailureOr<PT2ESpec> spec =
      matchPT2EQuantization(op, /*quantize=*/true, perChannel);
  if (failed(spec)) {
    return failure();
  }

  Location loc = op.getLoc();
  Value input = op.getInputs()[0];
  Value scale = op.getInputs()[1];
  Value zeroPoint = op.getInputs()[2];
  if (!perChannel) {
    // The kernel multiplies by the Python float 1.0 / scale, rounded to f32.
    auto scaleType = cast<RankedTensorType>(scale.getType());
    Value one = mlir::stablehlo::ConstantOp::create(
        rewriter, loc, cast<ElementsAttr>(rewriter.getOneAttr(scaleType)));
    Value inverse = mlir::stablehlo::DivOp::create(rewriter, loc, one, scale);
    scale = convertScaleToF32(rewriter, loc, inverse, scaleType);
  }

  auto storageType =
      spec->resultType.clone(rewriter.getIntegerType(spec->storage.width));
  Value outputInit = tensor::EmptyOp::create(
      rewriter, loc, storageType,
      buildDynamicExtents(rewriter, loc, storageType, input));
  // Per-channel quantization computes input * (1.0 / scales) in the scales'
  // type.
  Value quantized =
      IREE::LinalgExt::QuantizeAffineOp::create(
          rewriter, loc, TypeRange{storageType}, input, scale, zeroPoint,
          outputInit,
          getIndexingMaps(rewriter, spec->dataType.getRank(), spec->axis),
          rewriter.getI64IntegerAttr(spec->quantMin),
          rewriter.getI64IntegerAttr(spec->quantMax),
          spec->storage.isUnsigned ? rewriter.getUnitAttr() : UnitAttr(),
          /*zp_unsigned=*/UnitAttr(),
          /*reciprocal_scale=*/perChannel ? rewriter.getUnitAttr() : UnitAttr(),
          /*inverse_scale=*/perChannel ? UnitAttr() : rewriter.getUnitAttr())
          ->getResult(0);
  rewriter.replaceOp(op, castStorage(rewriter, loc, quantized,
                                     spec->resultType.getElementType()));
  return success();
}

// Range arguments describe a quantization grid but do not constrain arbitrary
// PT2E input tensors. Preserve a narrower semantic range only when it is
// proven.
static bool hasKnownPayloadRange(Value input, bool storageUnsigned,
                                 int64_t quantMin, int64_t quantMax) {
  auto type = cast<RankedTensorType>(input.getType());
  unsigned width = type.getElementTypeBitWidth();
  int64_t typeMin = storageUnsigned ? 0 : llvm::minIntN(width);
  int64_t typeMax = storageUnsigned
                        ? static_cast<int64_t>(llvm::maxUIntN(width))
                        : llvm::maxIntN(width);
  if (quantMin <= typeMin && quantMax >= typeMax) {
    return true;
  }
  if (auto membership = getConstantRangeMembership(input, quantMin, quantMax,
                                                   storageUnsigned)) {
    return *membership;
  }
  if (auto bitcast = input.getDefiningOp<mlir::stablehlo::BitcastConvertOp>()) {
    auto sourceType =
        dyn_cast<RankedTensorType>(bitcast.getOperand().getType());
    if (!sourceType || sourceType.getElementTypeBitWidth() != width) {
      return false;
    }
    input = bitcast.getOperand();
  }
  auto quantize = input.getDefiningOp<IREE::LinalgExt::QuantizeAffineOp>();
  return quantize && quantize.getStorageUnsigned() == storageUnsigned &&
         quantize.getQuantMin() >= quantMin &&
         quantize.getQuantMax() <= quantMax;
}

static LogicalResult rewritePT2EDequantize(mlir::stablehlo::CompositeOp op,
                                           PatternRewriter &rewriter,
                                           bool perChannel) {
  FailureOr<PT2ESpec> spec =
      matchPT2EQuantization(op, /*quantize=*/false, perChannel);
  if (failed(spec)) {
    return failure();
  }

  Location loc = op.getLoc();
  Value input = op.getInputs()[0];
  Value scale = op.getInputs()[1];
  Value zeroPoint = op.getInputs().size() == 3 ? op.getInputs()[2] : Value();
  if (!perChannel) {
    scale = convertScaleToF32(rewriter, loc, scale,
                              cast<RankedTensorType>(scale.getType()));
  }

  Value storage = castStorage(rewriter, loc, input,
                              rewriter.getIntegerType(spec->storage.width));
  Value outputInit = tensor::EmptyOp::create(
      rewriter, loc, spec->resultType,
      buildDynamicExtents(rewriter, loc, spec->resultType, input));
  bool knownRange = hasKnownPayloadRange(input, spec->storage.isUnsigned,
                                         spec->quantMin, spec->quantMax);
  rewriter.replaceOpWithNewOp<IREE::LinalgExt::DequantizeAffineOp>(
      op, TypeRange{spec->resultType}, storage, scale, zeroPoint, outputInit,
      getIndexingMaps(rewriter, spec->dataType.getRank(), spec->axis,
                      /*hasZeroPoint=*/static_cast<bool>(zeroPoint)),
      knownRange ? rewriter.getI64IntegerAttr(spec->quantMin) : IntegerAttr(),
      knownRange ? rewriter.getI64IntegerAttr(spec->quantMax) : IntegerAttr(),
      spec->storage.isUnsigned ? rewriter.getUnitAttr() : UnitAttr(),
      /*zp_unsigned=*/UnitAttr());
  return success();
}

// The overloads a PT2E quantization exporter emits, at version 1.
// Each matches its source arithmetic only on the subset verified here; the
// rest keeps its decomposition.
enum class ExporterOverload {
  PerTensor,
  PerTensorTensor,
  PerTensorTensor2,
  PerChannel
};

static constexpr std::pair<StringLiteral, ExporterOverload>
    kExporterOverloads[] = {
        {"per_tensor.default", ExporterOverload::PerTensor},
        {"per_tensor.tensor", ExporterOverload::PerTensorTensor},
        {"per_tensor.tensor2", ExporterOverload::PerTensorTensor2},
        {"per_channel.default", ExporterOverload::PerChannel},
};

struct ExporterSpec {
  RankedTensorType dataType;
  RankedTensorType resultType;
  PT2EStorage storage;
  std::optional<int64_t> quantMin;
  std::optional<int64_t> quantMax;
  std::optional<int64_t> axis;
};

static bool isScalarTensorOf(Value value, Type elementType) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 0 && type.getElementType() == elementType;
}

static std::optional<int64_t> getConstantScalar(Value value) {
  APInt constant;
  if (!matchPattern(value, m_ConstantInt(&constant)) ||
      !constant.isSignedIntN(64)) {
    return std::nullopt;
  }
  return constant.getSExtValue();
}

// Dequantize_affine subtracts in a width derived from the storage, so the
// zero points must be constants on the storage grid.
static bool isConstantOnGrid(Value zeroPoints, PT2EStorage storage) {
  return getConstantRangeMembership(zeroPoints, storage.min(), storage.max())
      .value_or(false);
}

// Matches the overload's tensor signature and compile-time range operands.
// Attribute validation and zero-point value constraints remain with the schema.
static FailureOr<ExporterSpec>
matchExporterOperands(mlir::stablehlo::CompositeOp op, bool quantize,
                      ExporterOverload overload, ExporterSpec spec) {
  ValueRange inputs = op.getInputs();
  size_t expectedInputs = 3;
  if (overload == ExporterOverload::PerTensor) {
    expectedInputs = 1;
  } else if (overload == ExporterOverload::PerTensorTensor2) {
    expectedInputs = 5;
  }
  bool optionalZeroPoint =
      !quantize && overload == ExporterOverload::PerChannel;
  if (inputs.size() != expectedInputs &&
      !(optionalZeroPoint && inputs.size() == 2)) {
    return failure();
  }
  spec.dataType = dyn_cast<RankedTensorType>(inputs[0].getType());
  spec.resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!spec.dataType || !spec.resultType ||
      spec.dataType.getShape() != spec.resultType.getShape() ||
      spec.dataType.getEncoding() || spec.resultType.getEncoding()) {
    return failure();
  }
  Type storageType = quantize ? spec.resultType.getElementType()
                              : spec.dataType.getElementType();
  Type realType = quantize ? spec.dataType.getElementType()
                           : spec.resultType.getElementType();
  if (!isPT2EStorageType(storageType, spec.storage) || !realType.isF32()) {
    return failure();
  }

  Builder builder(op.getContext());
  Type f32 = builder.getF32Type();
  Type i64 = builder.getI64Type();
  switch (overload) {
  case ExporterOverload::PerTensor:
    break;
  case ExporterOverload::PerTensorTensor2:
    if (!isScalarTensorOf(inputs[3], i64) ||
        !isScalarTensorOf(inputs[4], i64)) {
      return failure();
    }
    if (quantize) {
      spec.quantMin = getConstantScalar(inputs[3]);
      spec.quantMax = getConstantScalar(inputs[4]);
      if (!spec.quantMin || !spec.quantMax) {
        return failure();
      }
    }
    [[fallthrough]];
  case ExporterOverload::PerTensorTensor:
    if (!isScalarTensorOf(inputs[1], f32) ||
        !isScalarTensorOf(inputs[2], i64)) {
      return failure();
    }
    break;
  case ExporterOverload::PerChannel: {
    DictionaryAttr attrs = getCompositeSpecializationAttributes(op);
    std::optional<int64_t> axis = getI64Attr(attrs, "axis");
    int64_t rank = spec.dataType.getRank();
    if (!axis || *axis < -rank || *axis >= rank) {
      return failure();
    }
    spec.axis = *axis < 0 ? *axis + rank : *axis;
    int64_t length = spec.dataType.getDimSize(*spec.axis);
    auto matchesAxis = [length](Value value, ArrayRef<Type> elementTypes) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      return type && type.getRank() == 1 &&
             llvm::is_contained(elementTypes, type.getElementType()) &&
             !ShapedType::isDynamic(length) && type.getDimSize(0) == length;
    };
    // The source computes in the scales' type, f32 or f64.
    if (!matchesAxis(inputs[1], {f32, builder.getF64Type()}) ||
        (inputs.size() == 3 && !matchesAxis(inputs[2], {i64}))) {
      return failure();
    }
    break;
  }
  }

  return spec;
}

static FailureOr<ExporterSpec>
matchExporterQuantization(mlir::stablehlo::CompositeOp op, bool quantize,
                          ExporterOverload overload) {
  if (!op->getDiscardableAttrs().empty() || op->getNumResults() != 1) {
    return failure();
  }
  DictionaryAttr attrs = getCompositeSpecializationAttributes(op);
  llvm::SmallDenseSet<StringRef, 8> allowed{"dtype"};
  if (overload == ExporterOverload::PerTensor) {
    allowed.insert("scale");
    allowed.insert("zero_point");
  }
  if (overload != ExporterOverload::PerTensorTensor2) {
    allowed.insert("quant_min");
    allowed.insert("quant_max");
  }
  if (overload == ExporterOverload::PerChannel) {
    allowed.insert("axis");
  }
  for (NamedAttribute attr : attrs) {
    if (!allowed.contains(attr.getName().strref()) &&
        (quantize || attr.getName() != "out_dtype")) {
      return failure();
    }
  }
  if (!quantize) {
    // Other output types round the subtraction in that type.
    if (Attribute outDtype = attrs.get("out_dtype")) {
      auto name = dyn_cast<StringAttr>(outDtype);
      if (!name || name.getValue() != "float32") {
        return failure();
      }
    }
  }

  auto dtype = attrs.getAs<StringAttr>("dtype");
  std::optional<PT2EStorage> storage =
      dtype ? parsePT2EStorage(dtype.getValue()) : std::nullopt;
  // The source clamps int32 codes in f32, and converts them to f32 before
  // subtracting the zero point.
  if (!storage || storage->width == 32) {
    return failure();
  }

  if (overload == ExporterOverload::PerTensor &&
      (!attrs.getAs<FloatAttr>("scale") ||
       !attrs.getAs<FloatAttr>("scale").getType().isF64() ||
       !getI64Attr(attrs, "zero_point"))) {
    return failure();
  }

  ExporterSpec spec;
  spec.storage = *storage;
  if (overload != ExporterOverload::PerTensorTensor2) {
    spec.quantMin = getI64Attr(attrs, "quant_min");
    spec.quantMax = getI64Attr(attrs, "quant_max");
    if (!spec.quantMin || !spec.quantMax) {
      return failure();
    }
  }

  auto operands = matchExporterOperands(op, quantize, overload, spec);
  if (failed(operands)) {
    return failure();
  }
  spec = *operands;
  ValueRange inputs = op.getInputs();

  if (spec.quantMin &&
      (*spec.quantMin > *spec.quantMax || *spec.quantMin < storage->min() ||
       *spec.quantMax > storage->max())) {
    return failure();
  }
  if (!quantize) {
    if (overload == ExporterOverload::PerTensor) {
      int64_t zeroPoint = *getI64Attr(attrs, "zero_point");
      if (zeroPoint < storage->min() || zeroPoint > storage->max()) {
        return failure();
      }
    } else if (inputs.size() > 2 && !isConstantOnGrid(inputs[2], *storage)) {
      return failure();
    }
  }
  return spec;
}

static Value createScalarConstant(PatternRewriter &rewriter, Location loc,
                                  TypedAttr value) {
  auto type = RankedTensorType::get({}, value.getType());
  return mlir::stablehlo::ConstantOp::create(
      rewriter, loc, DenseElementsAttr::get(type, value));
}

static LogicalResult rewriteExporterQuantize(mlir::stablehlo::CompositeOp op,
                                             PatternRewriter &rewriter,
                                             ExporterOverload overload) {
  FailureOr<ExporterSpec> spec =
      matchExporterQuantization(op, /*quantize=*/true, overload);
  if (failed(spec)) {
    return failure();
  }
  Location loc = op.getLoc();
  ValueRange inputs = op.getInputs();
  Value input = inputs[0];
  Value scale;
  Value zeroPoint;
  bool perChannel = overload == ExporterOverload::PerChannel;
  if (overload == ExporterOverload::PerTensor) {
    // Python takes 1.0 / scale in double; the multiplication rounds it to f32.
    DictionaryAttr attrs = getCompositeSpecializationAttributes(op);
    APFloat inverse(1.0 / attrs.getAs<FloatAttr>("scale").getValueAsDouble());
    bool losesInfo = false;
    inverse.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                    &losesInfo);
    scale = createScalarConstant(
        rewriter, loc, rewriter.getFloatAttr(rewriter.getF32Type(), inverse));
    zeroPoint = createScalarConstant(
        rewriter, loc,
        rewriter.getI64IntegerAttr(*getI64Attr(attrs, "zero_point")));
  } else if (!perChannel) {
    // 1.0 / scale.item() in double, rounded to f32.
    Value scale64 = mlir::stablehlo::ConvertOp::create(
        rewriter, loc, RankedTensorType::get({}, rewriter.getF64Type()),
        inputs[1]);
    Value one =
        createScalarConstant(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value inverse = mlir::stablehlo::DivOp::create(rewriter, loc, one, scale64);
    scale = convertScaleToF32(rewriter, loc, inverse,
                              cast<RankedTensorType>(inverse.getType()));
    zeroPoint = inputs[2];
  } else {
    scale = inputs[1];
    zeroPoint = inputs[2];
  }

  auto storageType =
      spec->resultType.clone(rewriter.getIntegerType(spec->storage.width));
  Value outputInit = tensor::EmptyOp::create(
      rewriter, loc, storageType,
      buildDynamicExtents(rewriter, loc, storageType, input));
  Value quantized =
      IREE::LinalgExt::QuantizeAffineOp::create(
          rewriter, loc, TypeRange{storageType}, input, scale, zeroPoint,
          outputInit,
          getIndexingMaps(rewriter, spec->dataType.getRank(), spec->axis),
          rewriter.getI64IntegerAttr(*spec->quantMin),
          rewriter.getI64IntegerAttr(*spec->quantMax),
          spec->storage.isUnsigned ? rewriter.getUnitAttr() : UnitAttr(),
          /*zp_unsigned=*/UnitAttr(),
          /*reciprocal_scale=*/perChannel ? rewriter.getUnitAttr() : UnitAttr(),
          /*inverse_scale=*/perChannel ? UnitAttr() : rewriter.getUnitAttr())
          ->getResult(0);
  rewriter.replaceOp(op, castStorage(rewriter, loc, quantized,
                                     spec->resultType.getElementType()));
  return success();
}

static LogicalResult rewriteExporterDequantize(mlir::stablehlo::CompositeOp op,
                                               PatternRewriter &rewriter,
                                               ExporterOverload overload) {
  FailureOr<ExporterSpec> spec =
      matchExporterQuantization(op, /*quantize=*/false, overload);
  if (failed(spec)) {
    return failure();
  }
  Location loc = op.getLoc();
  ValueRange inputs = op.getInputs();
  Value scale;
  Value zeroPoint;
  if (overload == ExporterOverload::PerTensor) {
    // A Python float scale multiplies in f32.
    DictionaryAttr attrs = getCompositeSpecializationAttributes(op);
    APFloat scaleValue(attrs.getAs<FloatAttr>("scale").getValueAsDouble());
    bool losesInfo = false;
    scaleValue.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                       &losesInfo);
    scale = createScalarConstant(
        rewriter, loc,
        rewriter.getFloatAttr(rewriter.getF32Type(), scaleValue));
    zeroPoint = createScalarConstant(
        rewriter, loc,
        rewriter.getI64IntegerAttr(*getI64Attr(attrs, "zero_point")));
  } else {
    scale = inputs[1];
    zeroPoint = inputs.size() > 2 ? inputs[2] : Value();
  }

  Value storage = castStorage(rewriter, loc, inputs[0],
                              rewriter.getIntegerType(spec->storage.width));
  // The source multiplies in the scales' type, then converts to float32.
  auto computeType = spec->resultType.clone(
      cast<RankedTensorType>(scale.getType()).getElementType());
  Value outputInit = tensor::EmptyOp::create(
      rewriter, loc, computeType,
      buildDynamicExtents(rewriter, loc, computeType, inputs[0]));
  bool knownRange = spec->quantMin &&
                    hasKnownPayloadRange(inputs[0], spec->storage.isUnsigned,
                                         *spec->quantMin, *spec->quantMax);
  auto bound = [&rewriter, knownRange](std::optional<int64_t> value) {
    return knownRange && value ? rewriter.getI64IntegerAttr(*value)
                               : IntegerAttr();
  };
  Value result =
      IREE::LinalgExt::DequantizeAffineOp::create(
          rewriter, loc, TypeRange{computeType}, storage, scale, zeroPoint,
          outputInit,
          getIndexingMaps(rewriter, spec->dataType.getRank(), spec->axis,
                          /*hasZeroPoint=*/static_cast<bool>(zeroPoint)),
          bound(spec->quantMin), bound(spec->quantMax),
          spec->storage.isUnsigned ? rewriter.getUnitAttr() : UnitAttr(),
          /*zp_unsigned=*/UnitAttr())
          ->getResult(0);
  if (computeType != spec->resultType) {
    result = mlir::stablehlo::ConvertOp::create(rewriter, loc, spec->resultType,
                                                result);
  }
  rewriter.replaceOp(op, result);
  return success();
}

struct QuantizationAssertionSpec {
  StringAttr message;
  bool requiresF64;
};

// The producer emits one side-effecting scalar predicate check, with no
// callbacks, layout changes, aliases or native backend configuration.
static FailureOr<QuantizationAssertionSpec>
matchQuantizationAssertion(mlir::stablehlo::CustomCallOp op) {
  if (op.getCallTargetName() != "iree.torch.assert" ||
      op.getApiVersion() !=
          mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI ||
      !op.getHasSideEffect() || op.getInputs().size() != 1 ||
      op.getNumResults() != 0 || !op->getDiscardableAttrs().empty() ||
      !op.getCalledComputations().empty() || op.getOperandLayouts() ||
      op.getResultLayouts() || op.getResultTilings()) {
    return failure();
  }
  auto type = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
  if (!type || type.getRank() != 0 || type.getEncoding() ||
      !type.getElementType().isSignlessInteger(1)) {
    return failure();
  }
  auto config =
      dyn_cast_if_present<DictionaryAttr>(op.getBackendConfigOrDefault());
  if (!config || config.size() != 2) {
    return failure();
  }
  auto message = config.getAs<StringAttr>("message");
  auto requiresF64 = config.getAs<BoolAttr>("requires_f64");
  if (!message || message.empty() || !requiresF64) {
    return failure();
  }
  return QuantizationAssertionSpec{message, requiresF64.getValue()};
}

// The assertion states a validity condition of the trusted input program.
// Compilation assumes it holds and erases the check; only its f64 requirement
// affects compilation, through the precision verification below.
static LogicalResult
rewriteQuantizationAssertion(mlir::stablehlo::CustomCallOp op,
                             PatternRewriter &rewriter) {
  if (failed(matchQuantizationAssertion(op))) {
    return rewriter.notifyMatchFailure(op,
                                       "unsupported Torch assertion schema");
  }
  rewriter.eraseOp(op);
  return success();
}

// The common primitive conversion preserves affine quantization operations and
// their parameter producers. Other f64 computations still need demotion off.
enum class QuantizationPrecision { F32, F64Parameters, F64 };

static std::optional<QuantizationPrecision>
getTorchQuantizationPrecisionRequirement(mlir::stablehlo::CompositeOp op) {
  StringRef name = op.getName();
  if (name == "torch.quantize_per_tensor" ||
      name == "torch.quantize_per_channel") {
    bool perChannel = name == "torch.quantize_per_channel";
    auto spec = matchTorchQuantization(op, /*quantize=*/true, perChannel);
    if (succeeded(spec) && spec->axis.has_value() == perChannel) {
      return QuantizationPrecision::F32;
    }
    return std::nullopt;
  }
  if (name == "torch.dequantize") {
    auto spec = matchTorchQuantization(op, /*quantize=*/false,
                                       /*channelCapable=*/true);
    if (succeeded(spec)) {
      return spec->axis ? QuantizationPrecision::F64Parameters
                        : QuantizationPrecision::F32;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

static std::optional<QuantizationPrecision>
getCompositeQuantizationPrecisionRequirement(mlir::stablehlo::CompositeOp op) {
  if (op.getVersion() != 1) {
    return std::nullopt;
  }
  if (matchesTorchDynamicQuantization(op)) {
    return QuantizationPrecision::F64;
  }
  StringRef name = op.getName();
  if (name.starts_with("torch.")) {
    return getTorchQuantizationPrecisionRequirement(op);
  }
  bool quantize;
  if (name.consume_front("quantized_decomposed.quantize_")) {
    quantize = true;
  } else if (name.consume_front("quantized_decomposed.dequantize_")) {
    quantize = false;
  } else {
    return std::nullopt;
  }
  if (name == "per_tensor" || name == "per_channel") {
    bool perChannel = name == "per_channel";
    if (failed(matchPT2EQuantization(op, quantize, perChannel))) {
      return std::nullopt;
    }
    bool usesF64 = (quantize && !perChannel) ||
                   (perChannel &&
                    getElementTypeOrSelf(op.getInputs()[1].getType()).isF64());
    return usesF64 ? QuantizationPrecision::F64Parameters
                   : QuantizationPrecision::F32;
  }
  for (auto [suffix, overload] : kExporterOverloads) {
    if (name != suffix ||
        failed(matchExporterQuantization(op, quantize, overload))) {
      continue;
    }
    bool usesF64 = quantize && (overload == ExporterOverload::PerTensorTensor ||
                                overload == ExporterOverload::PerTensorTensor2);
    if (overload == ExporterOverload::PerChannel) {
      usesF64 = getElementTypeOrSelf(op.getInputs()[1].getType()).isF64();
    }
    return usesF64 ? QuantizationPrecision::F64Parameters
                   : QuantizationPrecision::F32;
  }
  return std::nullopt;
}

static std::optional<QuantizationPrecision>
getQuantizationPrecisionRequirement(Operation *operation) {
  if (auto composite = dyn_cast<mlir::stablehlo::CompositeOp>(operation)) {
    return getCompositeQuantizationPrecisionRequirement(composite);
  }
  if (auto call = dyn_cast<mlir::stablehlo::CustomCallOp>(operation)) {
    auto spec = matchQuantizationAssertion(call);
    if (succeeded(spec) && spec->requiresF64) {
      return QuantizationPrecision::F64;
    }
  }
  return std::nullopt;
}

struct VerifyTorchQuantizationPrecisionPass final
    : impl::VerifyTorchQuantizationPrecisionPassBase<
          VerifyTorchQuantizationPrecisionPass> {
  using Base::Base;

  void runOnOperation() override {
    WalkResult result = getOperation().walk([this](Operation *op) {
      auto precision = getQuantizationPrecisionRequirement(op);
      if (!precision) {
        return WalkResult::advance();
      }
      if (demoteF64ToF32 && *precision == QuantizationPrecision::F64) {
        op->emitError(
            "quantization profile requires f64 arithmetic; compile with "
            "--iree-input-demote-f64-to-f32=false");
        return WalkResult::interrupt();
      }
      if (demoteF32ToF16) {
        op->emitError(
            "quantization profile conflicts with f32 to f16 input "
            "demotion; compile without --iree-input-demote-f32-to-f16");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
    }
  }
};

} // namespace

LogicalResult
populateTorchQuantizationTargetRegistry(TargetRegistry &registry) {
  auto dialects = [](DialectRegistry &registry) {
    registry
        .insert<mlir::stablehlo::StablehloDialect, arith::ArithDialect,
                scf::SCFDialect, tensor::TensorDialect, IREE::Util::UtilDialect,
                IREE::LinalgExt::IREELinalgExtDialect>();
  };
  if (failed(registry.addCustomCall("iree.torch.assert",
                                    rewriteQuantizationAssertion, dialects))) {
    return failure();
  }
  if (failed(registry.addComposite(
          "torch.quantize_per_tensor", 1,
          [](mlir::stablehlo::CompositeOp op, PatternRewriter &rewriter) {
            return rewriteQuantize(op, rewriter, /*perChannel=*/false);
          },
          dialects))) {
    return failure();
  }
  if (failed(registry.addComposite(
          "torch.quantize_per_channel", 1,
          [](mlir::stablehlo::CompositeOp op, PatternRewriter &rewriter) {
            return rewriteQuantize(op, rewriter, /*perChannel=*/true);
          },
          dialects))) {
    return failure();
  }
  if (failed(registry.addComposite(
          "torch.dequantize", 1,
          [](mlir::stablehlo::CompositeOp op, PatternRewriter &rewriter) {
            return rewriteDequantize(op, rewriter);
          },
          dialects))) {
    return failure();
  }
  for (bool perChannel : {false, true}) {
    StringRef suffix = perChannel ? "per_channel" : "per_tensor";
    if (failed(registry.addComposite(
            ("quantized_decomposed.quantize_" + suffix).str(), 1,
            [perChannel](mlir::stablehlo::CompositeOp op,
                         PatternRewriter &rewriter) {
              return rewritePT2EQuantize(op, rewriter, perChannel);
            },
            dialects)) ||
        failed(registry.addComposite(
            ("quantized_decomposed.dequantize_" + suffix).str(), 1,
            [perChannel](mlir::stablehlo::CompositeOp op,
                         PatternRewriter &rewriter) {
              return rewritePT2EDequantize(op, rewriter, perChannel);
            },
            dialects))) {
      return failure();
    }
  }
  for (auto entry : kExporterOverloads) {
    StringRef suffix = entry.first;
    ExporterOverload overload = entry.second;
    if (failed(registry.addComposite(
            (Twine("quantized_decomposed.quantize_") + suffix).str(), 1,
            [overload](mlir::stablehlo::CompositeOp op,
                       PatternRewriter &rewriter) {
              return rewriteExporterQuantize(op, rewriter, overload);
            },
            dialects)) ||
        failed(registry.addComposite(
            (Twine("quantized_decomposed.dequantize_") + suffix).str(), 1,
            [overload](mlir::stablehlo::CompositeOp op,
                       PatternRewriter &rewriter) {
              return rewriteExporterDequantize(op, rewriter, overload);
            },
            dialects))) {
      return failure();
    }
  }
  return populateTorchDynamicQuantizationTargetRegistry(registry);
}

} // namespace mlir::iree_compiler::stablehlo
