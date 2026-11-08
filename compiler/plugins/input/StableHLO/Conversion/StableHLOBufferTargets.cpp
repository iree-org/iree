// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOBufferTargets.h"

#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOBufferComplex.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOHALUtils.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"
#include "iree/compiler/Utils/ComplexScalarProjection.h"

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <optional>

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_CONVERTSTABLEHLOBUFFERSTOHALPASS
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h.inc"

static SmallVector<Value> createDimensions(Location loc, Value view,
                                           MemRefType type,
                                           OpBuilder &builder) {
  SmallVector<Value> dims;
  for (int64_t axis = 0; axis < type.getRank(); ++axis) {
    if (type.isDynamicDim(axis)) {
      dims.push_back(IREE::HAL::BufferViewDimOp::create(
          builder, loc, builder.getIndexType(), view,
          builder.getIndexAttr(axis)));
    } else {
      dims.push_back(
          arith::ConstantIndexOp::create(builder, loc, type.getDimSize(axis)));
    }
  }
  return dims;
}

static bool isSupportedBufferType(MemRefType type) {
  if (!type.getLayout().isIdentity() || type.getMemorySpace()) {
    return false;
  }
  Type element = type.getElementType();
  if (auto complexType = dyn_cast<ComplexType>(element)) {
    return complexType.getElementType().isF32() ||
           complexType.getElementType().isF64();
  }
  if (auto integer = dyn_cast<IntegerType>(element)) {
    return llvm::is_contained(ArrayRef<unsigned>{8, 16, 32, 64},
                              integer.getWidth());
  }
  return element.isF16() || element.isBF16() || element.isF32() ||
         element.isF64();
}

// Returns the allocation size in bytes of a buffer of |type| whose extents are
// |dims|, one value per dimension.
static Value createAllocationByteSize(Location loc, MemRefType type,
                                      ValueRange dims, OpBuilder &builder) {
  Value size = arith::ConstantIndexOp::create(
      builder, loc,
      IREE::Util::getRoundedElementByteWidth(type.getElementType()));
  for (auto [dim, staticExtent] : llvm::zip_equal(dims, type.getShape())) {
    Value extent = ShapedType::isDynamic(staticExtent)
                       ? dim
                       : arith::ConstantIndexOp::create(builder, loc,
                                                        staticExtent)
                             .getResult();
    size = arith::MulIOp::create(builder, loc, size, extent);
  }
  return size;
}

namespace {

struct AllocPattern final : OpConversionPattern<memref::AllocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = op.getType();
    SmallVector<Value> dims;
    unsigned dynamicIndex = 0;
    for (int64_t extent : type.getShape()) {
      dims.push_back(
          ShapedType::isDynamic(extent)
              ? adaptor.getDynamicSizes()[dynamicIndex++]
              : arith::ConstantIndexOp::create(rewriter, loc, extent));
    }
    Value byteSize = createAllocationByteSize(loc, type, dims, rewriter);
    auto device = resolveDevice(op, rewriter);
    auto memory = IREE::HAL::MemoryTypeOp::create(
        rewriter, loc,
        IREE::HAL::MemoryTypeBitfield::HostLocal |
            IREE::HAL::MemoryTypeBitfield::DeviceVisible);
    auto usage = IREE::HAL::BufferUsageOp::create(
        rewriter, loc,
        IREE::HAL::BufferUsageBitfield::Transfer |
            IREE::HAL::BufferUsageBitfield::Mapping |
            IREE::HAL::BufferUsageBitfield::DispatchStorage);
    auto buffer = IREE::HAL::AllocatorAllocateOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::BufferType>(),
        device.allocator, device.queueAffinity, memory, usage, byteSize);
    auto element =
        IREE::HAL::ElementTypeOp::create(rewriter, loc, type.getElementType());
    auto encoding =
        IREE::HAL::EncodingTypeOp::create(rewriter, loc, Attribute{});
    rewriter.replaceOpWithNewOp<IREE::HAL::BufferViewCreateOp>(
        op, buffer, arith::ConstantIndexOp::create(rewriter, loc, 0), byteSize,
        element, encoding, dims);
    return success();
  }
};

struct CopyPattern final : OpConversionPattern<memref::CopyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(memref::CopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto source = IREE::HAL::BufferViewBufferOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::BufferType>(),
        adaptor.getSource());
    auto target = IREE::HAL::BufferViewBufferOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::BufferType>(),
        adaptor.getTarget());
    auto sourceType = cast<MemRefType>(op.getSource().getType());
    auto sourceDims =
        createDimensions(loc, adaptor.getSource(), sourceType, rewriter);
    Value length = arith::ConstantIndexOp::create(
        rewriter, loc,
        IREE::Util::getRoundedElementByteWidth(sourceType.getElementType()));
    for (Value dim : sourceDims) {
      length = arith::MulIOp::create(rewriter, loc, length, dim);
    }
    auto device = resolveDevice(op, rewriter);
    auto fence = IREE::HAL::FenceCreateOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::FenceType>(), device.device,
        IREE::HAL::FenceFlagBitfield::None);
    auto nullFence = IREE::Util::NullOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::FenceType>());
    auto zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    IREE::HAL::DeviceQueueCopyOp::create(
        rewriter, loc, device.device, device.queueAffinity, nullFence, fence,
        source, zero, target, zero, length, IREE::HAL::CopyFlagBitfield::None);
    awaitFence(loc, fence, "failed to synchronize mutable buffer", rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ToBufferPattern final : OpConversionPattern<bufferization::ToBufferOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(bufferization::ToBufferOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value tensor = adaptor.getTensor();
    auto tensorType = cast<RankedTensorType>(op.getTensor().getType());
    if (auto integer = dyn_cast<IntegerType>(tensorType.getElementType());
        integer && !integer.isSignless()) {
      auto signlessType = RankedTensorType::get(
          tensorType.getShape(), rewriter.getIntegerType(integer.getWidth()),
          tensorType.getEncoding());
      tensor = mlir::stablehlo::BitcastConvertOp::create(rewriter, loc,
                                                         signlessType, tensor);
    }
    auto device = resolveDevice(op, rewriter);
    auto fence = IREE::HAL::FenceCreateOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::FenceType>(), device.device,
        IREE::HAL::FenceFlagBitfield::None);
    auto barrier = IREE::HAL::TensorBarrierOp::create(
        rewriter, loc, ValueRange{tensor}, fence);
    auto exportOp = IREE::HAL::TensorExportOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::BufferViewType>(),
        barrier.getResult(0), TypeAttr::get(op.getTensor().getType()),
        StringAttr{}, Attribute{});
    awaitFence(loc, fence, "failed to synchronize mutable buffer", rewriter);
    rewriter.replaceOp(op, exportOp.getResult());
    return success();
  }
};

struct ToTensorPattern final : OpConversionPattern<bufferization::ToTensorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(bufferization::ToTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tensorType = cast<RankedTensorType>(op.getType());
    Type importType = tensorType;
    if (auto integer = dyn_cast<IntegerType>(tensorType.getElementType());
        integer && !integer.isSignless()) {
      importType = RankedTensorType::get(
          tensorType.getShape(), rewriter.getIntegerType(integer.getWidth()),
          tensorType.getEncoding());
    }
    auto importOp = IREE::HAL::TensorImportOp::create(
        rewriter, op.getLoc(), importType, adaptor.getBuffer(),
        TypeAttr::get(op.getType()), /*consume=*/true, StringAttr{},
        Attribute{});
    Value result = importOp.getResult();
    if (importType != op.getType()) {
      result = mlir::stablehlo::BitcastConvertOp::create(rewriter, op.getLoc(),
                                                         op.getType(), result);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct DimPattern final : OpConversionPattern<memref::DimOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(memref::DimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<MemRefType>(op.getSource().getType());
    if (auto axis = op.getConstantIndex()) {
      rewriter.replaceOp(op, IREE::HAL::BufferViewDimOp::create(
                                 rewriter, loc, rewriter.getIndexType(),
                                 adaptor.getSource(),
                                 rewriter.getIndexAttr(*axis)));
      return success();
    }
    Value dim = arith::ConstantIndexOp::create(rewriter, loc, 0);
    for (int64_t axis = 0; axis < type.getRank(); ++axis) {
      auto equal = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::eq, adaptor.getIndex(),
          arith::ConstantIndexOp::create(rewriter, loc, axis));
      dim = arith::SelectOp::create(rewriter, loc, equal,
                                    IREE::HAL::BufferViewDimOp::create(
                                        rewriter, loc, rewriter.getIndexType(),
                                        adaptor.getSource(),
                                        rewriter.getIndexAttr(axis)),
                                    dim);
    }
    rewriter.replaceOp(op, dim);
    return success();
  }
};

struct DeallocPattern final : OpConversionPattern<memref::DeallocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(memref::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // HAL references release the allocation after its last owning use.
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

static Value buildByteOffset(Location loc, Value view, MemRefType type,
                                    ValueRange indices, OpBuilder &builder) {
  auto dims = createDimensions(loc, view, type, builder);
  Value offset = arith::ConstantIndexOp::create(builder, loc, 0);
  for (auto [index, extent] : llvm::zip_equal(indices, dims)) {
    auto scaled = arith::MulIOp::create(builder, loc, offset, extent);
    offset = arith::AddIOp::create(builder, loc, scaled, index);
  }
  return arith::MulIOp::create(
      builder, loc, offset,
      arith::ConstantIndexOp::create(
          builder, loc,
          IREE::Util::getRoundedElementByteWidth(type.getElementType())));
}

namespace {

struct LoadPattern final : OpConversionPattern<memref::LoadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(memref::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = op.getMemRefType();
    auto offset = buildByteOffset(loc, adaptor.getMemref(), type,
                                         adaptor.getIndices(), rewriter);
    auto buffer = IREE::HAL::BufferViewBufferOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::BufferType>(),
        adaptor.getMemref());
    Type element = type.getElementType();
    if (auto complexType = dyn_cast<ComplexType>(element)) {
      Type componentType = complexType.getElementType();
      auto componentBitsType =
          rewriter.getIntegerType(componentType.getIntOrFloatBitWidth());
      auto componentByteWidth =
          IREE::Util::getRoundedElementByteWidth(componentType);
      Value realBits = IREE::HAL::BufferLoadOp::create(
          rewriter, loc, componentBitsType, buffer, offset);
      Value imagOffset = arith::AddIOp::create(
          rewriter, loc, offset,
          arith::ConstantIndexOp::create(rewriter, loc, componentByteWidth));
      Value imagBits = IREE::HAL::BufferLoadOp::create(
          rewriter, loc, componentBitsType, buffer, imagOffset);
      Value real =
          arith::BitcastOp::create(rewriter, loc, componentType, realBits);
      Value imag =
          arith::BitcastOp::create(rewriter, loc, componentType, imagBits);
      Value value =
          complex::CreateOp::create(rewriter, loc, complexType, real, imag);
      rewriter.replaceOp(op, value);
      return success();
    }
    auto bitsType = rewriter.getIntegerType(element.getIntOrFloatBitWidth());
    Value value = IREE::HAL::BufferLoadOp::create(rewriter, loc, bitsType,
                                                  buffer, offset);
    if (auto integer = dyn_cast<IntegerType>(element);
        integer && !integer.isSignless()) {
      value = UnrealizedConversionCastOp::create(
                  rewriter, loc, TypeRange{element}, ValueRange{value})
                  .getResult(0);
    } else if (isa<FloatType>(element)) {
      value = arith::BitcastOp::create(rewriter, loc, element, value);
    }
    rewriter.replaceOp(op, value);
    return success();
  }
};

struct StorePattern final : OpConversionPattern<memref::StoreOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(memref::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = op.getMemRefType();
    auto offset = buildByteOffset(loc, adaptor.getMemref(), type,
                                         adaptor.getIndices(), rewriter);
    auto buffer = IREE::HAL::BufferViewBufferOp::create(
        rewriter, loc, rewriter.getType<IREE::HAL::BufferType>(),
        adaptor.getMemref());
    Value value = adaptor.getValue();
    if (auto complexType = dyn_cast<ComplexType>(type.getElementType())) {
      Type componentType = complexType.getElementType();
      auto componentBitsType =
          rewriter.getIntegerType(componentType.getIntOrFloatBitWidth());
      auto componentByteWidth =
          IREE::Util::getRoundedElementByteWidth(componentType);
      Value real = complex::ReOp::create(rewriter, loc, componentType, value);
      Value imag = complex::ImOp::create(rewriter, loc, componentType, value);
      Value realBits =
          arith::BitcastOp::create(rewriter, loc, componentBitsType, real);
      Value imagBits =
          arith::BitcastOp::create(rewriter, loc, componentBitsType, imag);
      IREE::HAL::BufferStoreOp::create(rewriter, loc, realBits, buffer, offset);
      Value imagOffset = arith::AddIOp::create(
          rewriter, loc, offset,
          arith::ConstantIndexOp::create(rewriter, loc, componentByteWidth));
      IREE::HAL::BufferStoreOp::create(rewriter, loc, imagBits, buffer,
                                       imagOffset);
      rewriter.eraseOp(op);
      return success();
    }
    if (auto integer = dyn_cast<IntegerType>(value.getType());
        integer && !integer.isSignless()) {
      auto signlessType = rewriter.getIntegerType(integer.getWidth());
      value = UnrealizedConversionCastOp::create(
                  rewriter, loc, TypeRange{signlessType}, ValueRange{value})
                  .getResult(0);
    } else if (isa<FloatType>(value.getType())) {
      value = arith::BitcastOp::create(
          rewriter, loc,
          rewriter.getIntegerType(value.getType().getIntOrFloatBitWidth()),
          value);
    }
    rewriter.replaceOpWithNewOp<IREE::HAL::BufferStoreOp>(op, value, buffer,
                                                          offset);
    return success();
  }
};

} // namespace

static bool hasBufferLeaf(Type type) {
  if (isa<BaseMemRefType>(type)) {
    return true;
  }
  auto tupleType = dyn_cast<TupleType>(type);
  return tupleType && llvm::any_of(tupleType.getTypes(), hasBufferLeaf);
}

static bool hasBufferType(Operation *op) {
  return llvm::any_of(op->getOperandTypes(), hasBufferLeaf) ||
         llvm::any_of(op->getResultTypes(), hasBufferLeaf);
}

static bool hasBufferBearingTuple(Type type) {
  return isa<TupleType>(type) && hasBufferLeaf(type);
}

static LogicalResult checkBufferTypes(Operation *op, Type type) {
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    for (Type elementType : tupleType.getTypes()) {
      if (failed(checkBufferTypes(op, elementType))) {
        return failure();
      }
    }
    return success();
  }
  if (!isa<BaseMemRefType>(type)) {
    return success();
  }
  auto memrefType = dyn_cast<MemRefType>(type);
  if (!memrefType || !isSupportedBufferType(memrefType)) {
    return op->emitError("unsupported StableHLO buffer layout or element type");
  }
  return success();
}

static FailureOr<ArrayAttr>
expandBufferTupleAttributes(ArrayAttr attributes, TypeRange types,
                            const TypeConverter &converter) {
  if (!attributes) {
    return ArrayAttr{};
  }
  SmallVector<Attribute> expanded;
  for (auto [type, attribute] : llvm::zip_equal(types, attributes)) {
    SmallVector<Type> convertedTypes;
    if (failed(converter.convertType(type, convertedTypes))) {
      return failure();
    }
    expanded.append(convertedTypes.size(), attribute);
  }
  return ArrayAttr::get(attributes.getContext(), expanded);
}

// Preserve call attributes while expanding buffer-bearing tuple slots. The
// read-only preflight rejects nonempty metadata on the expanded slots.
namespace {
struct CallOpConversion final : OpConversionPattern<func::CallOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(func::CallOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    SmallVector<Type> results;
    SmallVector<int64_t> counts;
    for (Type type : op.getResultTypes()) {
      int64_t previousCount = results.size();
      if (failed(converter.convertType(type, results))) {
        return rewriter.notifyMatchFailure(op, "cannot convert result types");
      }
      counts.push_back(results.size() - previousCount);
    }
    auto argAttrs = expandBufferTupleAttributes(
        op.getArgAttrsAttr(), op.getOperandTypes(), converter);
    auto resAttrs = expandBufferTupleAttributes(op.getResAttrsAttr(),
                                                op.getResultTypes(), converter);
    if (failed(argAttrs) || failed(resAttrs)) {
      return rewriter.notifyMatchFailure(op, "cannot convert slot metadata");
    }
    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    auto converted = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                          results, operands);
    converted->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    converted.setNoInlineAttr(op.getNoInlineAttr());
    converted.setArgAttrsAttr(*argAttrs);
    converted.setResAttrsAttr(*resAttrs);
    SmallVector<ValueRange> replacements;
    int64_t offset = 0;
    for (int64_t count : counts) {
      replacements.push_back(converted.getResults().slice(offset, count));
      offset += count;
    }
    rewriter.replaceOpWithMultiple(op, replacements);
    return success();
  }
};
} // namespace

namespace {

struct GetTupleElementOfTupleOp final
    : OpRewritePattern<mlir::stablehlo::GetTupleElementOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(mlir::stablehlo::GetTupleElementOp op,
                                PatternRewriter &rewriter) const override {
    auto tupleOp = op.getOperand().getDefiningOp<mlir::stablehlo::TupleOp>();
    if (!tupleOp) {
      return failure();
    }
    rewriter.replaceOp(op, tupleOp.getOperand(op.getIndex()));
    return success();
  }
};

} // namespace

static LogicalResult foldTupleElements(ModuleOp module) {
  RewritePatternSet patterns(module.getContext());
  patterns.add<GetTupleElementOfTupleOp>(module.getContext());
  return applyPatternsGreedily(module, std::move(patterns));
}

// Validation is read-only. Keep operation/signature types ahead of ABI metadata
// so the first diagnostic remains the same as in the orchestration walk.
static LogicalResult verifyBufferOperationTypes(Operation *op) {
  for (Type type : op->getOperandTypes()) {
    if (failed(checkBufferTypes(op, type))) {
      return failure();
    }
  }
  for (Type type : op->getResultTypes()) {
    if (failed(checkBufferTypes(op, type))) {
      return failure();
    }
  }
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Type type : block.getArgumentTypes()) {
        if (failed(checkBufferTypes(op, type))) {
          return failure();
        }
      }
    }
  }
  if (auto function = dyn_cast<func::FuncOp>(op)) {
    for (Type type : function.getArgumentTypes()) {
      if (failed(checkBufferTypes(op, type))) {
        return failure();
      }
    }
    for (Type type : function.getResultTypes()) {
      if (failed(checkBufferTypes(op, type))) {
        return failure();
      }
    }
  }
  return success();
}

static LogicalResult verifyBufferTupleAttributes(Operation *operation,
                                                 TypeRange types,
                                                 ArrayAttr attributes,
                                                 StringRef kind) {
  if (!attributes) {
    return success();
  }
  for (auto [index, type] : llvm::enumerate(types)) {
    if (hasBufferBearingTuple(type) &&
        !cast<DictionaryAttr>(attributes[index]).empty()) {
      return operation->emitError("non-empty ")
             << kind
             << " attributes on a tuple-wrapped StableHLO buffer are "
                "unsupported";
    }
  }
  return success();
}

// Indexed ABI metadata cannot be copied across tuple expansion without a
// leaf-level contract. This profile declines it; unrelated advisory metadata
// on unexpanded slots remains intact.
static LogicalResult verifyBufferTupleSignatureMetadata(Operation *operation,
                                                        TypeRange inputs,
                                                        TypeRange results) {
  if (!llvm::any_of(inputs, hasBufferBearingTuple) &&
      !llvm::any_of(results, hasBufferBearingTuple)) {
    return success();
  }
  auto verifyAttrs = [&](DictionaryAttr attributes) -> LogicalResult {
    for (NamedAttribute attr : attributes) {
      StringRef name = attr.getName().getValue();
      if (name.starts_with("iree.abi.") || name == "tf.aliasing_output") {
        return operation->emitError("ABI metadata on expanded buffer "
                                    "signatures is unsupported: ")
               << name;
      }
    }
    return success();
  };
  if (failed(verifyAttrs(operation->getAttrDictionary()))) {
    return failure();
  }
  for (StringRef name : {"arg_attrs", "res_attrs"}) {
    auto attributes = operation->getAttrOfType<ArrayAttr>(name);
    if (!attributes) {
      continue;
    }
    for (Attribute attr : attributes) {
      if (failed(verifyAttrs(cast<DictionaryAttr>(attr)))) {
        return failure();
      }
    }
  }
  return success();
}

static LogicalResult
verifyBufferFunctionABI(func::FuncOp function, ModuleOp module,
                        SymbolTableCollection &symbolTables,
                        std::optional<SymbolUserMap> &userMap) {
  if (failed(verifyBufferTupleAttributes(function, function.getArgumentTypes(),
                                         function.getAllArgAttrs(),
                                         "argument")) ||
      failed(verifyBufferTupleAttributes(function, function.getResultTypes(),
                                         function.getAllResultAttrs(),
                                         "result"))) {
    return failure();
  }
  if (failed(verifyBufferTupleSignatureMetadata(
          function, function.getArgumentTypes(), function.getResultTypes()))) {
    return failure();
  }
  bool buffers = llvm::any_of(function.getArgumentTypes(), hasBufferLeaf) ||
                 llvm::any_of(function.getResultTypes(), hasBufferLeaf);
  if (!buffers) {
    return success();
  }
  if (!function.isPrivate() || function.isDeclaration()) {
    return function.emitError(
        "public or external StableHLO buffer ABI is not supported");
  }
  // Cache users only after signature/metadata/visibility validation succeeds.
  if (!userMap) {
    userMap.emplace(symbolTables, module);
  }
  if (!llvm::all_of(userMap->getUsers(function), llvm::IsaPred<func::CallOp>)) {
    return function.emitError(
        "StableHLO buffer function requires direct calls");
  }
  return success();
}

// The allocation owns the snapshot marker. The sole preceding copy initializes
// it; dimension queries and this restrictive, read-only exposure may observe
// it.
static LogicalResult
verifyImmutableBufferSnapshot(bufferization::ToTensorOp bridge) {
  auto fresh = bridge.getBuffer().getDefiningOp<memref::AllocOp>();
  bool validSnapshot = fresh && fresh->hasAttr(kBufferTargetMarker) &&
                       bridge.getRestrict() && !bridge.getWritable();
  unsigned copies = 0;
  if (validSnapshot) {
    for (Operation *user : fresh.getResult().getUsers()) {
      if (user == bridge.getOperation() || isa<memref::DimOp>(user)) {
        continue;
      }
      auto copy = dyn_cast<memref::CopyOp>(user);
      if (!copy || copy.getTarget() != fresh.getResult() ||
          copy->getBlock() != bridge->getBlock() ||
          !copy->isBeforeInBlock(bridge)) {
        validSnapshot = false;
        break;
      }
      ++copies;
    }
  }
  if (!validSnapshot || copies != 1) {
    bridge.emitError("StableHLO buffer snapshot must be fresh and immutable");
    return failure();
  }
  return success();
}

static LogicalResult verifyBufferConversion(ModuleOp module) {
  // The user map borrows symbolTables and is destroyed first. Neither cache is
  // reused after physical conversion starts mutating the module.
  SymbolTableCollection symbolTables;
  std::optional<SymbolUserMap> userMap;
  WalkResult result = module.walk([&](Operation *op) -> WalkResult {
    if (failed(verifyBufferOperationTypes(op))) {
      return WalkResult::interrupt();
    }
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      return failed(verifyBufferFunctionABI(function, module, symbolTables,
                                            userMap))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    }
    if (!hasBufferType(op)) {
      return WalkResult::advance();
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
      if (failed(verifyBufferTupleAttributes(call, call.getOperandTypes(),
                                             call.getArgAttrsAttr(),
                                             "argument")) ||
          failed(verifyBufferTupleAttributes(
              call, call.getResultTypes(), call.getResAttrsAttr(), "result")) ||
          failed(verifyBufferTupleSignatureMetadata(
              call, call.getOperandTypes(), call.getResultTypes()))) {
        return WalkResult::interrupt();
      }
    }
    if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
      if (!alloc->hasAttr(kBufferTargetMarker) ||
          !alloc.getSymbolOperands().empty()) {
        alloc.emitError(
            "unrelated memref allocation in StableHLO buffer conversion");
        return WalkResult::interrupt();
      }
    } else if (auto bridge = dyn_cast<bufferization::ToBufferOp>(op)) {
      if (!bridge->hasAttr(kBufferTargetMarker) || !bridge.getReadOnly()) {
        bridge.emitError(
            "mutable tensor exposure in StableHLO buffer conversion");
        return WalkResult::interrupt();
      }
    } else if (auto bridge = dyn_cast<bufferization::ToTensorOp>(op)) {
      if (failed(verifyImmutableBufferSnapshot(bridge))) {
        return WalkResult::interrupt();
      }
    } else if (auto call = dyn_cast<mlir::stablehlo::CustomCallOp>(op);
               call && call.getCallTargetName() == "CreateBuffer" &&
               !cast<MemRefType>(call->getResult(0).getType())
                    .hasStaticShape()) {
      // The target takes no operands, so nothing supplies dynamic extents.
      call.emitError("CreateBuffer needs a static result shape; it takes no "
                     "extent operands");
      return WalkResult::interrupt();
    } else if (!isa<memref::CopyOp, memref::DeallocOp, memref::DimOp,
                    memref::LoadOp, memref::StoreOp, func::CallOp,
                    func::ReturnOp, scf::ForOp, scf::IfOp, scf::WhileOp,
                    scf::YieldOp, scf::ConditionOp, scf::IndexSwitchOp,
                    cf::BranchOp, cf::CondBranchOp, mlir::stablehlo::TupleOp,
                    mlir::stablehlo::GetTupleElementOp>(op)) {
      op->emitError("unsupported operation using a StableHLO buffer");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

// These targets allocate, read, or release mutable storage. A pure declaration
// would let earlier CSE merge independent allocations or snapshots.
static LogicalResult verifyBufferTargetEffects(ModuleOp module) {
  WalkResult result = module.walk([](mlir::stablehlo::CustomCallOp call) {
    if (llvm::is_contained(ArrayRef<StringRef>{"CreateBuffer", "Pin", "Unpin"},
                           call.getCallTargetName()) &&
        !call.getHasSideEffect()) {
      call.emitError("mutable buffer targets require has_side_effect = true");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

namespace {

struct ConvertStableHLOBuffersToHALPass final
    : impl::ConvertStableHLOBuffersToHALPassBase<
          ConvertStableHLOBuffersToHALPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(verifyBufferTargetEffects(module))) {
      return signalPassFailure();
    }
    bool anchored = false;
    module.walk(
        [&](Operation *op) { anchored |= op->hasAttr(kBufferTargetMarker); });
    if (!anchored) {
      return;
    }
    if (failed(foldTupleElements(module)) ||
        failed(verifyComplexScalarSignatures(module)) ||
        failed(verifyBufferConversion(module))) {
      return signalPassFailure();
    }

    TypeConverter converter;
    converter.addConversion([](Type type) { return type; });
    converter.addConversion([&](MemRefType type) -> Type {
      return IREE::HAL::BufferViewType::get(type.getContext());
    });
    converter.addConversion(
        [&](TupleType type, SmallVectorImpl<Type> &convertedTypes)
            -> std::optional<LogicalResult> {
          if (!hasBufferLeaf(type)) {
            return std::nullopt;
          }
          for (Type elementType : type.getTypes()) {
            if (failed(converter.convertType(elementType, convertedTypes))) {
              return failure();
            }
          }
          return success();
        });
    RewritePatternSet patterns(&getContext());
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal([&](Operation *op) {
      return converter.isLegal(op) &&
             llvm::all_of(op->getRegions(), [&](Region &region) {
               return converter.isLegal(&region);
             });
    });
    target.addIllegalDialect<memref::MemRefDialect,
                             bufferization::BufferizationDialect>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return converter.isSignatureLegal(op.getFunctionType()) &&
             converter.isLegal(&op.getBody());
    });
    patterns.add<AllocPattern, CopyPattern, ToBufferPattern, ToTensorPattern,
                 DimPattern, DeallocPattern, LoadPattern, StorePattern>(
        converter, &getContext());
    populateTupleFlatteningPatterns(
        converter, patterns, hasBufferLeaf,
        [](func::FuncOp op, const TypeConverter &converter) {
          return expandBufferTupleAttributes(
              op.getAllArgAttrs(), op.getFunctionType().getInputs(), converter);
        },
        [](func::FuncOp op, const TypeConverter &converter) {
          return expandBufferTupleAttributes(op.getAllResultAttrs(),
                                             op.getFunctionType().getResults(),
                                             converter);
        });
    patterns.add<CallOpConversion>(converter, &getContext());
    populateReturnOpTypeConversionPattern(patterns, converter);
    scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                         target);
    cf::populateCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      return signalPassFailure();
    }
    if (failed(decomposeStableHLOBufferComplexTypes(module))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::stablehlo
