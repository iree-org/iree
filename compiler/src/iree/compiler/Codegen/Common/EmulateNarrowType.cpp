// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/EmulateNarrowType.h"
#include "iree/compiler/Codegen/Common/Transforms.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/NarrowTypeEmulationConverter.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_EMULATENARROWTYPEPASS
#include "iree/compiler/Codegen/Common/Passes.h.inc"

static LogicalResult emulateNarrowTypeForStorage(
    Operation *root, bool disableAtomicRMW, unsigned loadStoreBitwidth,
    std::optional<NarrowTypeConversionPopulationFn> populateCallback);

namespace {

//===----------------------------------------------------------------------===//
// Conversion patterns
//===----------------------------------------------------------------------===//

// Match the converted static shape's rounding for dynamic owned storage too.
// For example, memref<?xi1> with two elements needs one i8, not zero i8s.
template <typename OpTy>
struct ConvertDynamicNarrowAllocation final : OpConversionPattern<OpTy> {
  ConvertDynamicNarrowAllocation(TypeConverter &converter, MLIRContext *context)
      : OpConversionPattern<OpTy>(converter, context, PatternBenefit(2)) {}

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto currentType = op.getType();
    if (currentType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(op, "allocation has a static shape");
    }
    auto convertedType =
        this->getTypeConverter()->template convertType<MemRefType>(currentType);
    if (!convertedType) {
      return rewriter.notifyMatchFailure(op, "cannot convert allocation type");
    }
    if (convertedType == currentType) {
      return rewriter.notifyMatchFailure(op, "allocation type is unchanged");
    }
    int srcBits = currentType.getElementTypeBitWidth();
    int dstBits = convertedType.getElementTypeBitWidth();
    if (srcBits >= dstBits) {
      return rewriter.notifyMatchFailure(op,
                                         "allocation does not need widening");
    }

    auto info = memref::getLinearizedMemRefOffsetAndSize(
        rewriter, op.getLoc(), srcBits, dstBits, rewriter.getIndexAttr(0),
        op.getMixedSizes(), memref::LinearizedDivKind::Ceil);
    Value size = getValueOrCreateConstantIndexOp(rewriter, op.getLoc(),
                                                 info.linearizedSize);
    rewriter.replaceOpWithNewOp<OpTy>(op, convertedType, ValueRange{size},
                                      adaptor.getSymbolOperands(),
                                      adaptor.getAlignmentAttr());
    return success();
  }
};

struct ConvertHalInterfaceBindingSubspan final
    : OpConversionPattern<IREE::HAL::InterfaceBindingSubspanOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceBindingSubspanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto currentType = dyn_cast<MemRefType>(op.getType());
    if (!currentType) {
      return rewriter.notifyMatchFailure(op->getLoc(),
                                         "unhandled non-memref types");
    }
    auto newResultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(currentType));
    if (!newResultType) {
      return rewriter.notifyMatchFailure(
          op->getLoc(),
          llvm::formatv("failed to legalize memref type: {}", op.getType()));
    }
    Location loc = op.getLoc();
    OpFoldResult zero = rewriter.getIndexAttr(0);
    SmallVector<OpFoldResult> indices(currentType.getRank(), zero);

    // Get linearized type.
    int srcBits = currentType.getElementType().getIntOrFloatBitWidth();
    int dstBits = newResultType.getElementType().getIntOrFloatBitWidth();
    OpFoldResult elementOffset;
    Value byteOffset = adaptor.getByteOffset();
    if (byteOffset && !matchPattern(byteOffset, m_Zero())) {
      elementOffset = convertByteOffsetToElementOffset(
          rewriter, loc, byteOffset, currentType.getElementType());
    } else {
      elementOffset = rewriter.getIndexAttr(0);
    }
    SmallVector<OpFoldResult> sizes = getMixedValues(
        currentType.getShape(), adaptor.getDynamicDims(), rewriter);
    memref::LinearizedMemRefInfo linearizedMemRefInfo =
        memref::getLinearizedMemRefOffsetAndSize(
            rewriter, loc, srcBits, dstBits, elementOffset, sizes,
            memref::LinearizedDivKind::Ceil);

    SmallVector<Value> dynamicLinearizedSize;
    if (newResultType.getRank() > 0 && !newResultType.hasStaticShape()) {
      dynamicLinearizedSize.push_back(getValueOrCreateConstantIndexOp(
          rewriter, loc, linearizedMemRefInfo.linearizedSize));
    }

    rewriter.replaceOpWithNewOp<IREE::HAL::InterfaceBindingSubspanOp>(
        op, newResultType, adaptor.getLayout(), adaptor.getBinding(),
        byteOffset, dynamicLinearizedSize, adaptor.getAlignmentAttr(),
        adaptor.getDescriptorFlagsAttr());
    return success();
  }
};

// Preserve the selected byte and the returned old value when an existing
// bitwise atomic is packed into a word. For example, an i8 AND at index 3
// applies (mask << 24) | 0x00ffffff to word 0, leaving its other bytes intact.
//   %old = memref.atomic_rmw andi %mask, %bytes[%c3] : (...) -> i8
// becomes
//   %oldWord = memref.atomic_rmw andi %wordMask, %words[%c0] : (...) -> i32
//   %shifted = arith.shrui %oldWord, %c24 : i32
//   %old = arith.trunci %shifted : i32 to i8
struct ConvertNarrowBitwiseAtomic final
    : OpConversionPattern<memref::AtomicRMWOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType sourceType = op.getMemRefType();
    auto convertedType =
        getTypeConverter()->convertType<MemRefType>(sourceType);
    if (!convertedType || !convertedType.getElementType().isInteger(32) ||
        !sourceType.getElementType().isSignlessInteger()) {
      return rewriter.notifyMatchFailure(
          op, "expected narrow integer word storage");
    }
    int sourceWidthInBits = sourceType.getElementTypeBitWidth();
    if (sourceWidthInBits >= 32 || 32 % sourceWidthInBits != 0 ||
        (op.getKind() != arith::AtomicRMWKind::andi &&
         op.getKind() != arith::AtomicRMWKind::ori)) {
      return rewriter.notifyMatchFailure(op,
                                         "expected a narrow bitwise atomic");
    }
    SmallVector<int64_t> strides;
    int64_t offset;
    if (sourceType.getRank() != 1 ||
        failed(sourceType.getStridesAndOffset(strides, offset)) ||
        strides.front() != 1 || offset != 0) {
      return rewriter.notifyMatchFailure(
          op, "requires folded atomic buffer aliases");
    }

    Location loc = op.getLoc();
    Type wordType = rewriter.getI32Type();
    Value elementsPerWord =
        arith::ConstantIndexOp::create(rewriter, loc, 32 / sourceWidthInBits);
    Value index = adaptor.getIndices().front();
    Value wordIndex =
        arith::DivUIOp::create(rewriter, loc, index, elementsPerWord);
    Value elementOffset =
        arith::RemUIOp::create(rewriter, loc, index, elementsPerWord);
    Value bitOffset =
        arith::IndexCastUIOp::create(rewriter, loc, wordType, elementOffset);
    Value width =
        arith::ConstantIntOp::create(rewriter, loc, sourceWidthInBits, 32);
    bitOffset = arith::MulIOp::create(rewriter, loc, bitOffset, width);
    Value operand =
        arith::ExtUIOp::create(rewriter, loc, wordType, adaptor.getValue());
    operand = arith::ShLIOp::create(rewriter, loc, operand, bitOffset);
    if (op.getKind() == arith::AtomicRMWKind::andi) {
      Value elementMask = arith::ConstantIntOp::create(
          rewriter, loc, (int64_t{1} << sourceWidthInBits) - 1, 32);
      Value shiftedMask =
          arith::ShLIOp::create(rewriter, loc, elementMask, bitOffset);
      Value allOnes = arith::ConstantIntOp::create(rewriter, loc, -1, 32);
      Value outsideMask =
          arith::XOrIOp::create(rewriter, loc, shiftedMask, allOnes);
      operand = arith::OrIOp::create(rewriter, loc, operand, outsideMask);
    }
    Value oldWord =
        memref::AtomicRMWOp::create(rewriter, loc, op.getKind(), operand,
                                    adaptor.getMemref(), ValueRange{wordIndex});
    Value oldElement =
        arith::ShRUIOp::create(rewriter, loc, oldWord, bitOffset);
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, op.getType(), oldElement);
    return success();
  }
};

static void populateIreeNarrowTypeEmulationPatterns(
    arith::NarrowTypeEmulationConverter &converter,
    RewritePatternSet &patterns) {
  patterns.add<ConvertHalInterfaceBindingSubspan, ConvertNarrowBitwiseAtomic>(
      converter, patterns.getContext());
  patterns.add<ConvertDynamicNarrowAllocation<memref::AllocOp>,
               ConvertDynamicNarrowAllocation<memref::AllocaOp>>(
      converter, patterns.getContext());
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

// A reinterpret_cast states its sizes, which emulation rewrites into bytes.
struct DimOfReinterpretCast final : OpRewritePattern<memref::DimOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(memref::DimOp op,
                                PatternRewriter &rewriter) const override {
    auto cast = op.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    std::optional<int64_t> index = op.getConstantIndex();
    if (!cast || !index) {
      return rewriter.notifyMatchFailure(
          op, "dimension is not a valid constant reinterpret-cast dimension");
    }
    SmallVector<OpFoldResult> sizes = cast.getMixedSizes();
    if (*index < 0 || *index >= static_cast<int64_t>(sizes.size())) {
      return rewriter.notifyMatchFailure(
          op, "dimension is not a valid constant reinterpret-cast dimension");
    }
    rewriter.replaceOp(op, getValueOrCreateConstantIndexOp(
                               rewriter, op.getLoc(), sizes[*index]));
    return success();
  }
};

static bool isRankZeroPackedMemRef(Type type) {
  auto memrefType = dyn_cast<MemRefType>(type);
  return memrefType && memrefType.getRank() == 0 &&
         getPackedElementsPerByte(memrefType).has_value();
}

// Collect the rank-preserving view closure before any type or index changes.
static FailureOr<SmallVector<Value>> collectRankZeroPackedViews(Value source) {
  SmallVector<Value> views = {source};
  for (size_t i = 0; i < views.size(); ++i) {
    for (Operation *user : views[i].getUsers()) {
      if (isa<memref::LoadOp, memref::DeallocOp>(user) ||
          (isa<memref::StoreOp>(user) &&
           cast<memref::StoreOp>(user).getMemRef() == views[i])) {
        continue;
      }
      auto view = dyn_cast<ViewLikeOpInterface>(user);
      if (!view || view.getViewSource() != views[i] ||
          user->getNumResults() != 1 ||
          !isRankZeroPackedMemRef(user->getResult(0).getType())) {
        user->emitOpError("unsupported use of a rank-zero packed buffer");
        return failure();
      }
      if (isa<OffsetSizeAndStrideOpInterface, memref::ReshapeOp,
              memref::TransposeOp, memref::CollapseShapeOp,
              memref::ExpandShapeOp>(user)) {
        user->emitOpError(
            "requires flattening rank-defining packed views before "
            "rank-zero storage emulation");
        return failure();
      }
      views.push_back(user->getResult(0));
    }
  }
  return views;
}

// Retype a checked view and add the rank-one zero index to scalar accesses.
static void convertRankZeroPackedView(IRRewriter &rewriter, Value view,
                                      MemRefType rankOneType) {
  rewriter.modifyOpInPlace(view.getDefiningOp(), [view, rankOneType]() mutable {
    view.setType(rankOneType);
  });
  // Growing operand storage can invalidate use-list iterators.
  SmallVector<Operation *> users = llvm::to_vector(view.getUsers());
  for (Operation *user : users) {
    if (!isa<memref::LoadOp, memref::StoreOp>(user)) {
      continue;
    }
    rewriter.setInsertionPoint(user);
    Value zero = arith::ConstantIndexOp::create(rewriter, user->getLoc(), 0);
    rewriter.modifyOpInPlace(user, [user, zero] {
      if (auto load = dyn_cast<memref::LoadOp>(user)) {
        load.getIndicesMutable().assign(zero);
      } else {
        cast<memref::StoreOp>(user).getIndicesMutable().assign(zero);
      }
    });
  }
}

// Present scalar packed storage as one-element buffers. Retain the original
// layout offsets and memory spaces; rank-defining views need prior flattening.
static LogicalResult convertRankZeroPackedMemRefsToRankOne(Operation *root) {
  SmallVector<Value> sources;
  root->walk([&sources](Operation *op) {
    if (isa<IREE::HAL::InterfaceBindingSubspanOp, memref::AllocOp,
            memref::AllocaOp>(op) &&
        op->getNumResults() == 1 &&
        isRankZeroPackedMemRef(op->getResult(0).getType())) {
      sources.push_back(op->getResult(0));
    }
  });
  IRRewriter rewriter(root->getContext());
  for (Value source : sources) {
    FailureOr<SmallVector<Value>> views = collectRankZeroPackedViews(source);
    if (failed(views)) {
      return failure();
    }
    SmallVector<std::pair<Value, MemRefType>> rankOneViews;
    for (Value view : *views) {
      auto type = cast<MemRefType>(view.getType());
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(type.getStridesAndOffset(strides, offset))) {
        return view.getDefiningOp()->emitOpError(
            "requires a strided layout for rank-zero packed storage");
      }
      MemRefLayoutAttrInterface layout;
      if (!type.getLayout().isIdentity()) {
        layout = StridedLayoutAttr::get(root->getContext(), offset,
                                        /*strides=*/{1});
      }
      rankOneViews.emplace_back(view,
                                MemRefType::get({1}, type.getElementType(),
                                                layout, type.getMemorySpace()));
    }
    for (auto [view, rankOneType] : rankOneViews) {
      convertRankZeroPackedView(rewriter, view, rankOneType);
    }
  }
  return success();
}

struct EmulateNarrowTypePass final
    : impl::EmulateNarrowTypePassBase<EmulateNarrowTypePass> {
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                vector::VectorDialect, affine::AffineDialect,
                IREE::Codegen::IREECodegenDialect, IREE::HAL::HALDialect>();
  }

  void runOnOperation() override {
    if (loadStoreBitwidth != 8 && loadStoreBitwidth != 32) {
      getOperation()->emitOpError("requires an 8-bit or 32-bit storage unit");
      return signalPassFailure();
    }
    if (loadStoreBitwidth == 32) {
      WalkResult aligned =
          getOperation()->walk([](IREE::HAL::InterfaceBindingSubspanOp op) {
            auto type = dyn_cast<MemRefType>(op.getType());
            if (!type || !type.getElementType().isIntOrFloat() ||
                type.getElementTypeBitWidth() >= 32 || !op.getByteOffset()) {
              return WalkResult::advance();
            }
            auto offsetAlignment =
                IREE::HAL::lookupOffsetOrAlignment(op.getByteOffset());
            if (offsetAlignment && *offsetAlignment % 4 == 0) {
              return WalkResult::advance();
            }
            op.emitOpError("requires word-aligned binding offsets for 32-bit "
                           "storage emulation");
            return WalkResult::interrupt();
          });
      if (aligned.wasInterrupted()) {
        return signalPassFailure();
      }
    }
    if (failed(emulateNarrowTypeForStorage(
            getOperation(), disableAtomicRMW,
            static_cast<unsigned>(loadStoreBitwidth), std::nullopt))) {
      return signalPassFailure();
    }
  }
};
} // namespace

static LogicalResult emulateNarrowTypeForStorage(
    Operation *root, bool disableAtomicRMW, unsigned loadStoreBitwidth,
    std::optional<NarrowTypeConversionPopulationFn> populateCallback) {
  assert((loadStoreBitwidth == 8 || loadStoreBitwidth == 32) &&
         "storage width must be checked before emulation");

  MLIRContext *ctx = root->getContext();

  // Resolve memref.dim ops before emulation. This is needed because the
  // emulation linearizes memrefs, changing their rank and shape semantics.
  // Any memref.dim on a narrow-type memref must be traced back to its source
  // dynamic dimensions before we can safely emulate.
  {
    RewritePatternSet dimPatterns(ctx);
    memref::populateResolveRankedShapedTypeResultDimsPatterns(dimPatterns);
    dimPatterns.add<DimOfReinterpretCast>(ctx);
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(root, std::move(dimPatterns), config))) {
      return root->emitOpError("failed to resolve shaped type result dims");
    }
  }

  if (failed(convertRankZeroPackedMemRefsToRankOne(root))) {
    return failure();
  }

  arith::NarrowTypeEmulationConverter typeConverter(loadStoreBitwidth);
  memref::populateMemRefNarrowTypeEmulationConversions(typeConverter);

  ConversionTarget target(*ctx);
  target.addDynamicallyLegalOp<func::FuncOp>([&typeConverter](Operation *op) {
    return typeConverter.isLegal(cast<func::FuncOp>(op).getFunctionType());
  });
  auto opLegalCallback = [&typeConverter](Operation *op) {
    return typeConverter.isLegal(op);
  };
  target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(opLegalCallback);
  target.addDynamicallyLegalDialect<
      arith::ArithDialect, vector::VectorDialect, memref::MemRefDialect,
      affine::AffineDialect, IREE::HAL::HALDialect>(opLegalCallback);

  RewritePatternSet patterns(ctx);

  // Try to flatten memrefs as a prerequisite for narrow type emulation,
  // so we can have simplified checks in the emulation patterns.
  memref::populateFlattenMemrefsPatterns(patterns);

  arith::populateArithNarrowTypeEmulationPatterns(typeConverter, patterns);
  memref::populateMemRefNarrowTypeEmulationPatterns(typeConverter, patterns,
                                                    disableAtomicRMW);
  populateIREEResolveExtractStridedMetadataPatterns(patterns);
  vector::populateVectorNarrowTypeEmulationPatterns(
      typeConverter, patterns, disableAtomicRMW,
      /*assumeAligned=*/loadStoreBitwidth == 8);
  populateIreeNarrowTypeEmulationPatterns(typeConverter, patterns);
  if (populateCallback) {
    populateCallback.value()(typeConverter, patterns, target);
  }

  if (failed(applyPartialConversion(root, target, std::move(patterns)))) {
    return root->emitOpError("failed to emulate bit width");
  }

  GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);

  RewritePatternSet sinkBroadcast(ctx);
  vector::populateSinkVectorOpsPatterns(sinkBroadcast);
  if (failed(applyPatternsGreedily(root, std::move(sinkBroadcast), config))) {
    return root->emitOpError("failed in sinking of broadcasts");
  }

  // Also do the `bitcast -> extui/extsi` rewrite.
  RewritePatternSet foldExtPatterns(ctx);
  vector::populateVectorNarrowTypeRewritePatterns(foldExtPatterns);
  if (failed(applyPatternsGreedily(root, std::move(foldExtPatterns), config))) {
    return failure();
  }
  return success();
}

// Preserve the established byte-storage API for target-specific callbacks.
LogicalResult emulateNarrowType(
    Operation *root, bool disableAtomicRMW,
    std::optional<NarrowTypeConversionPopulationFn> populateCallback) {
  return emulateNarrowTypeForStorage(root, disableAtomicRMW,
                                     /*loadStoreBitwidth=*/8, populateCallback);
}

} // namespace mlir::iree_compiler
