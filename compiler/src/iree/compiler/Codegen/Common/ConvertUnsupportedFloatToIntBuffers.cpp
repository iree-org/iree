// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
// This file implements a pass to convert unsupported float buffer types to
// integer types of the same bit width for backends that don't support them.
//
//===----------------------------------------------------------------------===//

#include <utility>

#include "iree/compiler/Codegen/Common/UnsupportedFloatStorage.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#define DEBUG_TYPE "iree-codegen-convert-unsupported-float-to-int-buffers"

namespace mlir::iree_compiler {

#define GEN_PASS_DECL_CONVERTUNSUPPORTEDFLOATTOINTBUFFERSPASS
#define GEN_PASS_DEF_CONVERTUNSUPPORTEDFLOATTOINTBUFFERSPASS
#include "iree/compiler/Codegen/Common/Passes.h.inc"

namespace {

using Options = ConvertUnsupportedFloatToIntBuffersPassOptions;

class UnsupportedFloatEmulationConverter : public TypeConverter {
public:
  explicit UnsupportedFloatEmulationConverter(const Options &options)
      : options(options) {
    // Allow unknown types.
    addConversion([](Type ty) -> std::optional<Type> { return ty; });

    // Scalar float case.
    addConversion([this](FloatType ty) -> std::optional<Type> {
      if (auto intTy = getIntTypeForFloat(ty)) {
        return intTy;
      }
      return ty;
    });

    addConversion([this](ComplexType ty) -> std::optional<Type> {
      if (this->options.includeF64 && ty.getElementType().isF64()) {
        return VectorType::get({4}, IntegerType::get(ty.getContext(), 32));
      }
      return ty;
    });

    addConversion([this](ShapedType ty) -> std::optional<Type> {
      Type elementType = convertType(ty.getElementType());
      if (isa<VectorType>(elementType) && !isa<BaseMemRefType>(ty)) {
        return std::nullopt;
      }
      return ty.clone(elementType);
    });

    addConversion([this](FunctionType ty) -> std::optional<Type> {
      SmallVector<Type> inputs;
      if (failed(convertTypes(ty.getInputs(), inputs))) {
        return std::nullopt;
      }

      SmallVector<Type> results;
      if (failed(convertTypes(ty.getResults(), results))) {
        return std::nullopt;
      }

      return FunctionType::get(ty.getContext(), inputs, results);
    });
  }

  bool shouldConvertFloat(FloatType ty) const {
    return getIntTypeForFloat(ty) != nullptr;
  }

private:
  /// Returns the integer type to use for the given float type, or nullptr if
  /// the float type should not be converted.
  IntegerType getIntTypeForFloat(FloatType ty) const {
    if (options.includeF64 && ty.isF64()) {
      return IntegerType::get(ty.getContext(), 64);
    }
    if ((options.includeBf16 && ty.isBF16()) ||
        (options.includeF16 && ty.isF16())) {
      return IntegerType::get(ty.getContext(), 16);
    }
    IntegerType i8Type = IntegerType::get(ty.getContext(), 8);
    if (options.includeF8E5M2 && isa<Float8E5M2Type>(ty)) {
      return i8Type;
    }
    if (options.includeF8E4M3FN && isa<Float8E4M3FNType>(ty)) {
      return i8Type;
    }
    if (options.includeF8E5M2FNUZ && isa<Float8E5M2FNUZType>(ty)) {
      return i8Type;
    }
    if (options.includeF8E4M3FNUZ && isa<Float8E4M3FNUZType>(ty)) {
      return i8Type;
    }
    if (options.includeF8E8M0FNU && isa<Float8E8M0FNUType>(ty)) {
      return i8Type;
    }
    return nullptr;
  }
  ConvertUnsupportedFloatToIntBuffersPassOptions options;
};

static bool hasF64StorageType(Type type) {
  while (auto shaped = dyn_cast<ShapedType>(type)) {
    type = shaped.getElementType();
  }
  if (auto complex = dyn_cast<ComplexType>(type)) {
    type = complex.getElementType();
  }
  return type.isF64();
}

// Only memrefs can contain the vector used for a complex storage element.
// Tensors must be bufferised before this representation is introduced.
static bool hasUnsupportedComplexStorage(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  return shaped && !isa<BaseMemRefType>(type) &&
         isa<ComplexType>(shaped.getElementType()) && hasF64StorageType(type);
}

// Inspect both SSA types and function signatures, including declarations.
static bool hasMatchingStorageType(Operation *op,
                                   function_ref<bool(Type)> matches) {
  if (llvm::any_of(op->getOperandTypes(), matches) ||
      llvm::any_of(op->getResultTypes(), matches)) {
    return true;
  }
  auto function = dyn_cast<FunctionOpInterface>(op);
  return function && (llvm::any_of(function.getArgumentTypes(), matches) ||
                      llvm::any_of(function.getResultTypes(), matches));
}

static bool isF64Arithmetic(Operation *op) {
  return !op->hasTrait<OpTrait::ConstantLike>() &&
         isa<arith::ArithDialect, math::MathDialect, complex::ComplexDialect>(
             op->getDialect());
}

// Only operations whose meaning is independent of float arithmetic may be
// retyped to integer bits. In particular, memref.atomic_rmw is not a copy.
static bool supportsF64BitStorage(Operation *op) {
  return isa<arith::ConstantOp, arith::BitcastOp, arith::SelectOp,
             complex::ConstantOp, complex::CreateOp, complex::ReOp,
             complex::ImOp, func::ReturnOp, scf::ForOp, scf::IfOp, scf::WhileOp,
             scf::YieldOp, scf::ConditionOp, scf::ExecuteRegionOp,
             IREE::HAL::InterfaceBindingSubspanOp, memref::AllocOp,
             memref::AllocaOp, memref::DeallocOp, memref::LoadOp,
             memref::StoreOp, memref::CopyOp, memref::CastOp, memref::SubViewOp,
             memref::ViewOp, memref::ReinterpretCastOp, memref::CollapseShapeOp,
             memref::ExpandShapeOp, memref::AssumeAlignmentOp, memref::DimOp,
             memref::ExtractStridedMetadataOp, vector::BroadcastOp,
             vector::ShuffleOp, vector::ExtractOp, vector::InsertOp,
             vector::ScalableInsertOp, vector::ScalableExtractOp,
             vector::InsertStridedSliceOp, vector::ExtractStridedSliceOp,
             vector::TransferReadOp, vector::TransferWriteOp, vector::LoadOp,
             vector::StoreOp, vector::MaskedLoadOp, vector::MaskedStoreOp,
             vector::GatherOp, vector::ScatterOp, vector::ExpandLoadOp,
             vector::CompressStoreOp, vector::ShapeCastOp, vector::BitCastOp,
             vector::MaskOp, vector::TransposeOp, vector::YieldOp,
             vector::FromElementsOp, vector::ToElementsOp>(op);
}

//===----------------------------------------------------------------------===//
// Rewrite patterns
//===----------------------------------------------------------------------===//
struct ConvertHalInterfaceBindingSubspan final
    : OpConversionPattern<IREE::HAL::InterfaceBindingSubspanOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceBindingSubspanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultTy = getTypeConverter()->convertType(op.getType());
    if (!newResultTy) {
      return rewriter.notifyMatchFailure(
          op->getLoc(),
          llvm::formatv("failed to legalize memref type: {}", op.getType()));
    }

    auto newOp =
        rewriter.replaceOpWithNewOp<IREE::HAL::InterfaceBindingSubspanOp>(
            op, newResultTy, adaptor.getLayout(), adaptor.getBinding(),
            adaptor.getByteOffset(), adaptor.getDynamicDims(),
            adaptor.getAlignmentAttr(), adaptor.getDescriptorFlagsAttr());
    LLVM_DEBUG(llvm::dbgs()
               << "UnsupportedFloatEmulation: new op: " << newOp << "\n");
    (void)newOp;
    return success();
  }
};

struct ConvertMemRefAlloc final : OpConversionPattern<memref::AllocOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newTy = getTypeConverter()->convertType(op.getType());
    if (!newTy) {
      return rewriter.notifyMatchFailure(
          op->getLoc(),
          llvm::formatv("failed to convert memref type: {}", op.getType()));
    }

    rewriter.replaceOpWithNewOp<memref::AllocOp>(
        op, newTy, adaptor.getDynamicSizes(), adaptor.getSymbolOperands(),
        adaptor.getAlignmentAttr());
    return success();
  }
};

static Attribute convertFloatAttributeToInteger(
    Attribute oldAttr, const UnsupportedFloatEmulationConverter &converter,
    OpBuilder &builder) {
  Attribute newAttr = oldAttr;
  if (auto floatAttr = dyn_cast<FloatAttr>(oldAttr)) {
    auto floatTy = cast<FloatType>(floatAttr.getType());
    if (converter.shouldConvertFloat(floatTy)) {
      APInt apint = floatAttr.getValue().bitcastToAPInt();
      newAttr = builder.getIntegerAttr(
          builder.getIntegerType(apint.getBitWidth()), apint);
    }
  } else if (auto denseAttr = dyn_cast<DenseFPElementsAttr>(oldAttr)) {
    auto floatTy = cast<FloatType>(denseAttr.getType().getElementType());
    if (converter.shouldConvertFloat(floatTy)) {
      unsigned bitWidth = floatTy.getWidth();
      newAttr = denseAttr.mapValues(
          builder.getIntegerType(bitWidth),
          [](const APFloat &src) { return src.bitcastToAPInt(); });
    }
  }

  return newAttr;
}

// Tries to completely convert a generic Operation.
// This will process attributes, result types, and nested regions.
struct GenericTypeConversionPattern : ConversionPattern {
  GenericTypeConversionPattern(TypeConverter &typeConverter,
                               MLIRContext *context)
      : ConversionPattern(typeConverter, MatchAnyOpTypeTag(), 0, context) {}
  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    // Convert attributes only if this is a constant-like op.
    // This is because some ops use typed attributes for structural information
    // - like linalg ops using i64 for dimension indices - and if we converted
    // them all the ops would become invalid. This may still be too broad,
    // though, if some constant ops include attributes with both the type we
    // want to convert and structural information in the same type.
    auto *converter =
        static_cast<const UnsupportedFloatEmulationConverter *>(typeConverter);
    llvm::SmallVector<Type> newResults;
    (void)getTypeConverter()->convertTypes(op->getResultTypes(), newResults);

    Operation *newOp = op->clone(
        Operation::CloneOptions().withResultTypes(llvm::to_vector(newResults)));
    newOp->setOperands(operands);
    rewriter.insert(newOp);
    if (op->hasTrait<OpTrait::ConstantLike>() ||
        isa<IREE::Util::GlobalOpInterface>(op)) {
      newOp->getName().walkInherentAttrs(
          newOp, [&converter, &rewriter](StringRef, Attribute &attr) {
            attr = convertFloatAttributeToInteger(attr, *converter, rewriter);
          });
      SmallVector<NamedAttribute> attrs;
      for (NamedAttribute attr : op->getDiscardableAttrs()) {
        attrs.emplace_back(attr.getName(),
                           convertFloatAttributeToInteger(
                               attr.getValue(), *converter, rewriter));
      }
      newOp->setDiscardableAttrs(attrs);
    }

    for (auto [r, newRegion] :
         llvm::zip_equal(op->getRegions(), newOp->getRegions())) {
      rewriter.inlineRegionBefore(r, newRegion, newRegion.begin());
    }

    for (Region &newRegion : newOp->getRegions()) {
      TypeConverter::SignatureConversion result(newRegion.getNumArguments());

      if (failed(getTypeConverter()->convertSignatureArgs(
              newRegion.getArgumentTypes(), result))) {
        return rewriter.notifyMatchFailure(op,
                                           "argument type conversion failed");
      }

      rewriter.applySignatureConversion(&newRegion.front(), result,
                                        typeConverter);
    }

    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

struct ConvertMemRefLoad final : OpConversionPattern<memref::LoadOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResTy = getTypeConverter()->convertType(op.getType());
    if (!newResTy) {
      return rewriter.notifyMatchFailure(
          op->getLoc(), llvm::formatv("failed to convert memref type: {}",
                                      op.getMemRefType()));
    }

    rewriter.replaceOpWithNewOp<memref::LoadOp>(
        op, newResTy, adaptor.getMemref(), adaptor.getIndices(),
        op.getNontemporal());
    return success();
  }
};

struct ConvertMemRefStore final : OpConversionPattern<memref::StoreOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newTy = getTypeConverter()->convertType(op.getMemRefType());
    if (!newTy) {
      return rewriter.notifyMatchFailure(
          op->getLoc(), llvm::formatv("failed to convert memref type: {}",
                                      op.getMemRefType()));
    }

    rewriter.replaceOpWithNewOp<memref::StoreOp>(
        op, adaptor.getValue(), adaptor.getMemref(), adaptor.getIndices(),
        op.getNontemporal());
    return success();
  }
};

// Each complex component occupies two words in its own layout scope. The
// unspecified layout follows the low-word-first wide-integer representation.
static std::pair<int64_t, int64_t> getLowAndHighWordIndices(Operation *op) {
  auto endianness =
      dyn_cast_if_present<StringAttr>(DataLayout::closest(op).getEndianness());
  bool littleEndian = !endianness || endianness.getValue() == "little";
  return littleEndian ? std::pair<int64_t, int64_t>{0, 1}
                      : std::pair<int64_t, int64_t>{1, 0};
}

struct ConvertComplexCreate final : OpConversionPattern<complex::CreateOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(complex::CreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast_if_present<VectorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!type || !op.getType().getElementType().isF64()) {
      return rewriter.notifyMatchFailure(op,
                                         "not an integer-stored complex<f64>");
    }
    auto [lowWord, highWord] = getLowAndHighWordIndices(op);
    SmallVector<Value> words(4);
    for (auto [component, bits] : llvm::enumerate(
             ValueRange{adaptor.getReal(), adaptor.getImaginary()})) {
      Value low = arith::TruncIOp::create(rewriter, op.getLoc(),
                                          rewriter.getI32Type(), bits);
      Value shift = arith::ConstantIntOp::create(rewriter, op.getLoc(), 32, 64);
      Value high = arith::TruncIOp::create(
          rewriter, op.getLoc(), rewriter.getI32Type(),
          arith::ShRUIOp::create(rewriter, op.getLoc(), bits, shift));
      words[2 * component + lowWord] = low;
      words[2 * component + highWord] = high;
    }
    rewriter.replaceOpWithNewOp<vector::FromElementsOp>(op, type, words);
    return success();
  }
};

template <typename OpTy, int64_t component>
struct ConvertComplexComponent final : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<VectorType>(adaptor.getComplex().getType())) {
      return rewriter.notifyMatchFailure(op, "not integer-stored complex");
    }
    auto [lowWord, highWord] = getLowAndHighWordIndices(op);
    Value low = vector::ExtractOp::create(
        rewriter, op.getLoc(), adaptor.getComplex(), 2 * component + lowWord);
    Value high = vector::ExtractOp::create(
        rewriter, op.getLoc(), adaptor.getComplex(), 2 * component + highWord);
    low = arith::ExtUIOp::create(rewriter, op.getLoc(), rewriter.getI64Type(),
                                 low);
    high = arith::ExtUIOp::create(rewriter, op.getLoc(), rewriter.getI64Type(),
                                  high);
    Value shift = arith::ConstantIntOp::create(rewriter, op.getLoc(), 32, 64);
    high = arith::ShLIOp::create(rewriter, op.getLoc(), high, shift);
    rewriter.template replaceOpWithNewOp<arith::OrIOp>(op, low, high);
    return success();
  }
};

struct ConvertComplexConstant final : OpConversionPattern<complex::ConstantOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(complex::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast_if_present<VectorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!type || !op.getType().getElementType().isF64()) {
      return rewriter.notifyMatchFailure(op,
                                         "not an integer-stored complex<f64>");
    }
    auto [lowWord, highWord] = getLowAndHighWordIndices(op);
    SmallVector<APInt> words(4, APInt(32, 0));
    for (auto [component, value] : llvm::enumerate(op.getValue())) {
      APInt bits = cast<FloatAttr>(value).getValue().bitcastToAPInt();
      words[2 * component + lowWord] = bits.trunc(32);
      words[2 * component + highWord] = bits.lshr(32).trunc(32);
    }
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        op, DenseIntElementsAttr::get(type, words));
    return success();
  }
};

struct ConvertAmdgpuFatRawBufferCast final
    : OpConversionPattern<amdgpu::FatRawBufferCastOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(amdgpu::FatRawBufferCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newTy = getTypeConverter()->convertType(op.getType());
    if (!newTy) {
      return rewriter.notifyMatchFailure(
          op->getLoc(),
          llvm::formatv("failed to convert memref type: {}", op.getType()));
    }

    auto newOp = rewriter.replaceOpWithNewOp<amdgpu::FatRawBufferCastOp>(
        op, newTy, adaptor.getSource(), adaptor.getValidBytes(),
        adaptor.getCacheSwizzleStride(), adaptor.getBoundsCheck(),
        adaptor.getResetOffset());
    LLVM_DEBUG(llvm::dbgs()
               << "UnsupportedFloatEmulation: new op: " << newOp << "\n");
    (void)newOp;
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

Value materializeArithBitcast(OpBuilder &builder, Type resultTy,
                              mlir::ValueRange inputs, mlir::Location loc) {
  return arith::BitcastOp::create(builder, loc, resultTy, inputs);
}

static void
populateIreeUnsupportedFloatEmulationPatterns(RewritePatternSet &patterns,
                                              TypeConverter &typeConverter) {
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                 typeConverter);
  populateCallOpTypeConversionPattern(patterns, typeConverter);
  populateReturnOpTypeConversionPattern(patterns, typeConverter);
  patterns
      .add<GenericTypeConversionPattern, ConvertHalInterfaceBindingSubspan,
           ConvertMemRefAlloc, ConvertMemRefLoad, ConvertMemRefStore,
           ConvertAmdgpuFatRawBufferCast, ConvertComplexCreate,
           ConvertComplexComponent<complex::ReOp, 0>,
           ConvertComplexComponent<complex::ImOp, 1>, ConvertComplexConstant>(
          typeConverter, patterns.getContext());
}

//===----------------------------------------------------------------------===//
// Main pass
//===----------------------------------------------------------------------===//

struct ConvertUnsupportedFloatToIntBuffersPass final
    : impl::ConvertUnsupportedFloatToIntBuffersPassBase<
          ConvertUnsupportedFloatToIntBuffersPass> {
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, complex::ComplexDialect, DLTIDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    auto op = getOperation();
    MLIRContext *ctx = &getContext();

    ConvertUnsupportedFloatToIntBuffersPassOptions opts;
    opts.includeBf16 = includeBf16;
    opts.includeF16 = includeF16;
    opts.includeF64 = includeF64;
    if (includeF64) {
      if (Operation *unsupported = getF64StorageInfo(op).unsupportedOp) {
        unsupported->emitOpError(
            "f64 storage conversion requires arithmetic and unsupported "
            "storage operations to be lowered first");
        return signalPassFailure();
      }
    }
    opts.includeF8E5M2 = includeF8E5M2;
    opts.includeF8E4M3FN = includeF8E4M3FN;
    opts.includeF8E5M2FNUZ = includeF8E5M2FNUZ;
    opts.includeF8E4M3FNUZ = includeF8E4M3FNUZ;
    opts.includeF8E8M0FNU = includeF8E8M0FNU;
    UnsupportedFloatEmulationConverter typeConverter(opts);
    typeConverter.addTargetMaterialization(materializeArithBitcast);
    typeConverter.addSourceMaterialization(materializeArithBitcast);

    // Run the main emulation pass.
    {
      ConversionTarget target(*ctx);
      target.addDynamicallyLegalOp<func::FuncOp>([&typeConverter](
                                                     Operation *op) {
        return typeConverter.isLegal(cast<func::FuncOp>(op).getFunctionType());
      });
      target.addLegalOp<arith::TruncFOp, arith::ExtFOp, ModuleOp>();
      target.addDynamicallyLegalDialect<
          arith::ArithDialect, func::FuncDialect, IREE::HAL::HALDialect,
          memref::MemRefDialect, scf::SCFDialect, complex::ComplexDialect,
          IREE::Codegen::IREECodegenDialect>([&typeConverter](Operation *op) {
        bool legal = typeConverter.isLegal(op);
        LLVM_DEBUG(if (!legal) llvm::dbgs()
                   << "UnsupportedFloatEmulation: illegal op: " << *op << "\n");
        return legal;
      });

      // Support the list of all vector operations that do not perform numerical
      // changes. Also handle amdgpu buffer casts:
      target.addDynamicallyLegalOp<
          amdgpu::FatRawBufferCastOp, vector::BroadcastOp, vector::ShuffleOp,
          vector::ExtractOp, vector::InsertOp, vector::ScalableInsertOp,
          vector::ScalableExtractOp, vector::InsertStridedSliceOp,
          vector::ExtractStridedSliceOp, vector::TransferReadOp,
          vector::TransferWriteOp, vector::LoadOp, vector::StoreOp,
          vector::MaskedLoadOp, vector::MaskedStoreOp, vector::GatherOp,
          vector::ScatterOp, vector::ExpandLoadOp, vector::CompressStoreOp,
          vector::ShapeCastOp, vector::BitCastOp, vector::ConstantMaskOp,
          vector::CreateMaskOp, vector::MaskOp, vector::TransposeOp,
          vector::YieldOp, vector::FromElementsOp, vector::ToElementsOp>(
          [&typeConverter](Operation *op) {
            bool legal = typeConverter.isLegal(op);
            LLVM_DEBUG(if (!legal) llvm::dbgs()
                       << "UnsupportedFloatEmulation: illegal op: " << *op
                       << "\n");
            return legal;
          });

      RewritePatternSet patterns(ctx);
      populateIreeUnsupportedFloatEmulationPatterns(patterns, typeConverter);

      if (failed(applyPartialConversion(op, target, std::move(patterns)))) {
        signalPassFailure();
      }
    }
  }
};

} // namespace

F64StorageInfo getF64StorageInfo(Operation *root) {
  F64StorageInfo info;
  Operation *arithmetic = nullptr;
  Operation *other = nullptr;
  root->walk([&info, &arithmetic, &other](Operation *op) {
    if (!hasMatchingStorageType(op, hasF64StorageType)) {
      return WalkResult::advance();
    }
    info.containsF64 = true;
    auto function = dyn_cast<FunctionOpInterface>(op);
    bool unsupportedShape =
        hasMatchingStorageType(op, hasUnsupportedComplexStorage);
    if (!unsupportedShape &&
        ((function && !function.isExternal()) || supportsF64BitStorage(op))) {
      return WalkResult::advance();
    }
    if (isF64Arithmetic(op)) {
      arithmetic = op;
      return WalkResult::interrupt();
    }
    if (!other) {
      other = op;
    }
    return WalkResult::advance();
  });
  info.unsupportedOp = arithmetic ? arithmetic : other;
  return info;
}

} // namespace mlir::iree_compiler
