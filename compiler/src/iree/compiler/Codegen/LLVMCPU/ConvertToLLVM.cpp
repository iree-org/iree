// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/PassUtils.h"
#include "iree/compiler/Codegen/Common/Transforms.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/LLVMCPU/DispatchABI.h"
#include "iree/compiler/Codegen/LLVMCPU/Passes.h"
#include "iree/compiler/Codegen/LLVMCPU/Utils.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/schemas/instruments/dispatch.h"
#include "llvm/Support/Mutex.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ArmNeon2dToIntr/ArmNeon2dToIntr.h"
#include "mlir/Conversion/ArmSMEToLLVM/ArmSMEToLLVM.h"
#include "mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/TosaToArith/TosaToArith.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ArmNeon/ArmNeonDialect.h"
#include "mlir/Dialect/ArmSVE/IR/ArmSVEDialect.h"
#include "mlir/Dialect/ArmSVE/Transforms/Transforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_CONVERTTOLLVMPASS
#include "iree/compiler/Codegen/LLVMCPU/Passes.h.inc"

namespace {

template <typename OpT>
struct ConvertOpToLLVMWithABIPattern : ConvertOpToLLVMPattern<OpT> {
  ConvertOpToLLVMWithABIPattern(HALDispatchABI &abi,
                                LLVMTypeConverter &typeConverter,
                                PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<OpT>(typeConverter, benefit), abi(abi) {}
  HALDispatchABI &abi;
};

/// Converts Standard MLIR FuncOps to LLVMFuncOps matching the IREE HAL ABI.
/// This is an IREE-specific conversion that assumes the input function is
/// `() -> ()` and that hal.interface.* ops are used to access all state.
///
/// Source function:
///
/// ```
/// func.func @foo() {
///   %0 = hal.interface.binding.subspan ...
/// }
/// ```
///
/// into:
///
/// ```
/// llvm.func foo(%state: !llvm.ptr<!...>,
///               %workgroup_id : !llvm.ptr<!llvm.array<i32, 3>>) {
///   %0 = <GEP/loads to access binding in %state>
/// }
/// ```
///
/// See `iree/hal/local/executable_library.h` for more information.
///
/// NOTE: we bump the benefit of the pattern to 100 to pick this pattern instead
/// of a competing pattern inserted by `populateFuncToLLVMConversionPatterns`.
struct ConvertHALEntryPointFuncOp
    : ConvertOpToLLVMWithABIPattern<func::FuncOp> {
  ConvertHALEntryPointFuncOp(HALDispatchABI &abi,
                             LLVMTypeConverter &typeConverter)
      : ConvertOpToLLVMWithABIPattern(abi, typeConverter,
                                      /*benefit=*/100) {}
  LogicalResult
  matchAndRewrite(func::FuncOp stdFuncOp, func::FuncOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (!stdFuncOp.isPublic()) {
      return failure();
    }
    FunctionType fnType = stdFuncOp.getFunctionType();
    if (fnType.getNumInputs() != 0 || fnType.getNumResults() != 0) {
      stdFuncOp->emitWarning()
          << "public functions on executables must be () -> ()";
      return failure();
    }

    // Convert the function signature to take the HAL ABI LLVM pointers.
    TypeConverter::SignatureConversion signatureConverter(/*numOrigInputs=*/0);
    MLIRContext *context = rewriter.getContext();
    auto abiInputTypes =
        HALDispatchABI::getInputTypes(context, getTypeConverter());
    signatureConverter.addInputs(abiInputTypes);

    // Copy all attributes onto the LLVM function except the ones handled by
    // MLIR implicitly. Discardable attributes prefixed with "llvm." are
    // stripped to their unprefixed name if they correspond to inherent
    // LLVMFuncOp attributes, mirroring the standard FuncToLLVM conversion.
    llvm::SmallDenseSet<StringRef> odsAttrNames(
        LLVM::LLVMFuncOp::getAttributeNames().begin(),
        LLVM::LLVMFuncOp::getAttributeNames().end());
    SmallVector<NamedAttribute> funcAttrs;
    SmallVector<NamedAttribute> llvmAttrs;
    for (auto attr : stdFuncOp->getDiscardableAttrs()) {
      StringRef name = attr.getName().strref();
      StringRef stripped = name;
      if (stripped.consume_front("llvm.") && odsAttrNames.contains(stripped)) {
        llvmAttrs.emplace_back(rewriter.getStringAttr(stripped),
                               attr.getValue());
      } else {
        funcAttrs.push_back(attr);
      }
    }

    // Clone the function as an LLVMFuncOp and convert all interior types.
    auto int32Type = IntegerType::get(rewriter.getContext(), 32);
    auto llvmFuncType = LLVM::LLVMFunctionType::get(int32Type, abiInputTypes);
    auto llvmFuncOp = LLVM::LLVMFuncOp::create(
        rewriter, stdFuncOp.getLoc(), stdFuncOp.getName(), llvmFuncType,
        LLVM::Linkage::External, /*dsoLocal=*/false, /*cconv=*/LLVM::CConv::C,
        /*comdat=*/nullptr, funcAttrs);
    // Metadata names are dynamic; the inherent-attribute visitor skips unset
    // optional fields, so it cannot install these values.
    for (NamedAttribute attr : llvmAttrs) {
      llvmFuncOp->setInherentAttr(attr.getName(), attr.getValue());
    }
    if (auto visibility = stdFuncOp.getSymVisibilityAttr()) {
      llvmFuncOp.setSymVisibilityAttr(visibility);
    }
    if (auto argAttrs = stdFuncOp.getArgAttrsAttr()) {
      llvmFuncOp.setArgAttrsAttr(argAttrs);
    }
    if (auto resAttrs = stdFuncOp.getResAttrsAttr()) {
      llvmFuncOp.setResAttrsAttr(resAttrs);
    }
    if (auto noInline = stdFuncOp.getNoInlineAttr()) {
      llvmFuncOp.setNoInlineAttr(noInline);
    }
    rewriter.inlineRegionBefore(stdFuncOp.getFunctionBody(),
                                llvmFuncOp.getFunctionBody(), llvmFuncOp.end());
    if (failed(rewriter.convertRegionTypes(&llvmFuncOp.getFunctionBody(),
                                           *typeConverter,
                                           &signatureConverter))) {
      return failure();
    }

    // Tag all arguments so LLVM can reason about our exports it otherwise
    // cannot analyze. We do this early on so that MLIR-based LLVM transforms
    // can use the attributes.
    // (%arg0: environment, %arg1: dispatch_state, %arg2: workgroup_state)
    for (unsigned i = 0; i <= 2; ++i) {
      Attribute unit = rewriter.getUnitAttr();
      llvmFuncOp.setArgAttr(i, LLVM::LLVMDialect::getNoAliasAttrName(), unit);
      llvmFuncOp.setArgAttr(i, LLVM::LLVMDialect::getNonNullAttrName(), unit);
      llvmFuncOp.setArgAttr(i, LLVM::LLVMDialect::getNoUndefAttrName(), unit);
      llvmFuncOp.setArgAttr(i, LLVM::LLVMDialect::getAlignAttrName(),
                            rewriter.getI64IntegerAttr(16));
    }

    // Add default zero return value.
    // TODO(ataei): do something meaningful with the return value; non-zero will
    // have the runtime bail out with an error.
    for (auto returnOp : llvm::make_early_inc_range(
             llvmFuncOp.getOps<mlir::func::ReturnOp>())) {
      rewriter.setInsertionPoint(returnOp);
      auto returnValue = rewriter.createOrFold<mlir::arith::ConstantIntOp>(
          returnOp.getLoc(), 0, 32);
      rewriter.replaceOpWithNewOp<mlir::func::ReturnOp>(returnOp, returnValue);
    }

    // Populate debug info for the subprogram signature. This is required in
    // order to get any debug information (including just line tables) from MLIR
    // into LLVM IR.
    auto scopeAttr = HALDispatchABI::buildScopeAttr(
        llvmFuncOp->getParentOfType<mlir::ModuleOp>(), llvmFuncOp,
        getTypeConverter());
    llvmFuncOp->setLoc(FusedLoc::get(llvmFuncOp.getContext(),
                                     {llvmFuncOp->getLoc()}, scopeAttr));

    rewriter.eraseOp(stdFuncOp);
    return success();
  }
};

/// Rewrites hal.interface.constant.load to ops loading from the ABI structs.
/// Because ordinals are not yet available we emit a placeholder global that
/// later gets updated with the value after linking.
///
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
struct ConvertHALExecutableConstantLoadOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::ExecutableConstantLoadOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::ExecutableConstantLoadOp loadOp,
                  IREE::HAL::ExecutableConstantLoadOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        typeConverter->convertType(loadOp->getResult(0).getType());
    rewriter.replaceOp(loadOp,
                       abi.loadExecutableConstant(loadOp, loadOp.getKey(),
                                                  resultType, rewriter));
    return success();
  }
};

/// Rewrites hal.interface.workgroup.id to ops loading from the ABI structs.
///
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
struct ConvertHALInterfaceWorkgroupIDOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InterfaceWorkgroupIDOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceWorkgroupIDOp idOp,
                  IREE::HAL::InterfaceWorkgroupIDOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    int32_t dim = (int32_t)idOp.getDimension().getZExtValue();
    auto resultType = typeConverter->convertType(idOp->getResult(0).getType());
    rewriter.replaceOp(idOp,
                       abi.loadWorkgroupID(idOp, dim, resultType, rewriter));
    return success();
  }
};

/// Rewrites hal.interface.workgroup.size to ops loading from the ABI structs.
///
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
struct ConvertHALInterfaceWorkgroupSizeOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InterfaceWorkgroupSizeOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceWorkgroupSizeOp sizeOp,
                  IREE::HAL::InterfaceWorkgroupSizeOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    int32_t dim = (int32_t)sizeOp.getDimension().getZExtValue();
    auto resultType =
        typeConverter->convertType(sizeOp->getResult(0).getType());
    rewriter.replaceOp(
        sizeOp, abi.loadWorkgroupSize(sizeOp, dim, resultType, rewriter));
    return success();
  }
};

/// Rewrites hal.interface.workgroup.count to ops loading from the ABI structs.
///
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
struct ConvertHALInterfaceWorkgroupCountOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InterfaceWorkgroupCountOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceWorkgroupCountOp countOp,
                  IREE::HAL::InterfaceWorkgroupCountOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    int32_t dim = (int32_t)countOp.getDimension().getZExtValue();
    auto resultType =
        typeConverter->convertType(countOp->getResult(0).getType());
    rewriter.replaceOp(
        countOp, abi.loadWorkgroupCount(countOp, dim, resultType, rewriter));
    return success();
  }
};

/// Rewrites hal.interface.constant.load to ops loading from the ABI structs.
///
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
struct ConvertHALInterfaceConstantLoadOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InterfaceConstantLoadOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceConstantLoadOp loadOp,
                  IREE::HAL::InterfaceConstantLoadOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    int64_t index = loadOp.getOrdinal().getZExtValue();
    auto resultType =
        typeConverter->convertType(loadOp->getResult(0).getType());
    rewriter.replaceOp(
        loadOp, abi.loadPushConstant(loadOp, index, resultType, rewriter));
    return success();
  }
};

/// Rewrites hal.interface.binding.subspan to ops loading from the ABI structs.
///
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
struct ConvertHALInterfaceBindingSubspanOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InterfaceBindingSubspanOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InterfaceBindingSubspanOp subspanOp,
                  IREE::HAL::InterfaceBindingSubspanOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType memRefType =
        dyn_cast<MemRefType>(subspanOp->getResult(0).getType());
    if (!memRefType) {
      return rewriter.notifyMatchFailure(
          subspanOp,
          "failed to convert interface.binding.subspan result to memref type");
    }
    auto memRefDesc =
        abi.loadBinding(subspanOp, subspanOp.getBinding().getSExtValue(),
                        operands.getByteOffset(), memRefType,
                        operands.getDynamicDims(), rewriter);
    rewriter.replaceOp(subspanOp, {memRefDesc});
    return success();
  }
};

/// Rewrites memref.alloc with #iree_codegen.workgroup_local memory space to a
/// memref descriptor backed by HAL dispatch workgroup local memory.
struct ConvertWorkgroupLocalAllocOp
    : ConvertOpToLLVMWithABIPattern<memref::AllocOp> {
  ConvertWorkgroupLocalAllocOp(HALDispatchABI &abi,
                               LLVMTypeConverter &typeConverter)
      : ConvertOpToLLVMWithABIPattern(abi, typeConverter, /*benefit=*/2) {}

  LogicalResult
  matchAndRewrite(memref::AllocOp allocOp, memref::AllocOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType memRefType = allocOp.getType();
    if (!isa_and_nonnull<IREE::Codegen::WorkgroupLocalMemoryAttr>(
            memRefType.getMemorySpace())) {
      return failure();
    }
    if (!memRefType.getElementType().isInteger(8)) {
      return allocOp.emitOpError(
          "workgroup local memory allocations must be packed into an i8 "
          "allocation before LLVM conversion");
    }
    if (!memRefType.hasStaticShape()) {
      return allocOp.emitOpError(
          "workgroup local memory allocations must have static shape");
    }
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    if (failed(memRefType.getStridesAndOffset(strides, offset)) ||
        ShapedType::isDynamic(offset) ||
        llvm::any_of(strides, ShapedType::isDynamic)) {
      return allocOp.emitOpError(
          "workgroup local memory allocations must have static layout");
    }

    Location loc = allocOp.getLoc();
    Value basePtr = abi.loadWorkgroupLocalMemoryPtr(allocOp, rewriter);

    MemRefType strippedType =
        MemRefType::get(memRefType.getShape(), memRefType.getElementType(),
                        memRefType.getLayout());
    auto desc = MemRefDescriptor::fromStaticShape(
        rewriter, loc, *getTypeConverter(), strippedType, basePtr);
    rewriter.replaceOp(allocOp, {desc});
    return success();
  }
};

/// Erases deallocations for #iree_codegen.workgroup_local memory. The storage
/// is owned by the HAL dispatch frame and released when the dispatch returns.
struct ConvertWorkgroupLocalDeallocOp
    : ConvertOpToLLVMWithABIPattern<memref::DeallocOp> {
  ConvertWorkgroupLocalDeallocOp(HALDispatchABI &abi,
                                 LLVMTypeConverter &typeConverter)
      : ConvertOpToLLVMWithABIPattern(abi, typeConverter, /*benefit=*/2) {}

  LogicalResult
  matchAndRewrite(memref::DeallocOp deallocOp, memref::DeallocOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto memRefType = dyn_cast<MemRefType>(deallocOp.getMemref().getType());
    if (!memRefType ||
        !isa_and_nonnull<IREE::Codegen::WorkgroupLocalMemoryAttr>(
            memRefType.getMemorySpace())) {
      return failure();
    }
    rewriter.eraseOp(deallocOp);
    return success();
  }
};

struct InstrumentationEntry {
  // !llvm.ptr<i8> pointing at the base of the ringbuffer.
  Value basePtr;
  // !llvm.ptr<i8> pointing at the start of the entry (basePtr + offset).
  Value entryPtr;
  // i64 offset within the ringbuffer of the entry.
  Value offset;
};

// entrySize must be 16-byte aligned
static InstrumentationEntry
acquireInstrumentationEntry(Location loc, Value buffer, Value bufferPtr,
                            Value entrySize, OpBuilder &builder) {
  auto i64Type = builder.getI64Type();
  auto bufferType = cast<MemRefType>(buffer.getType());
  int64_t totalBufferSize =
      (bufferType.getNumElements() * bufferType.getElementTypeBitWidth()) / 8;
  int64_t headOffset = totalBufferSize - 8;
  int64_t ringSize = totalBufferSize - IREE_INSTRUMENT_DISPATCH_PADDING;
  assert(llvm::isPowerOf2_64(ringSize) &&
         "ringbuffer storage size must be a power-of-two");

  Value basePtr = MemRefDescriptor(bufferPtr).alignedPtr(builder, loc);

  Value offsetIndex =
      LLVM::ConstantOp::create(builder, loc, i64Type, headOffset);
  auto i8Type = builder.getI8Type();
  Value offsetPtr = LLVM::GEPOp::create(
      builder, loc, basePtr.getType(), i8Type, basePtr, offsetIndex,
      /*noWrapFlags =*/LLVM::GEPNoWrapFlags::inbounds);
  Value rawOffset =
      LLVM::AtomicRMWOp::create(builder, loc, LLVM::AtomicBinOp::add, offsetPtr,
                                entrySize, LLVM::AtomicOrdering::monotonic);
  Value offsetMask =
      LLVM::ConstantOp::create(builder, loc, i64Type, ringSize - 1);
  Value wrappedOffset =
      LLVM::AndOp::create(builder, loc, rawOffset, offsetMask);

  Value entryPtr = LLVM::GEPOp::create(builder, loc, basePtr.getType(), i8Type,
                                       basePtr, wrappedOffset);

  return {basePtr, entryPtr, wrappedOffset};
}

static InstrumentationEntry appendInstrumentationEntry(
    Location loc, Value buffer, Value bufferPtr, LLVM::LLVMStructType entryType,
    ArrayRef<Value> entryValues, DataLayout &dataLayout, OpBuilder &builder) {
  auto i64Type = builder.getI64Type();

  Value entrySize = LLVM::ConstantOp::create(builder, loc, i64Type,
                                             dataLayout.getTypeSize(entryType));
  auto entry =
      acquireInstrumentationEntry(loc, buffer, bufferPtr, entrySize, builder);

  Value entryStruct = LLVM::UndefOp::create(builder, loc, entryType);
  for (auto entryValue : llvm::enumerate(entryValues)) {
    entryStruct = LLVM::InsertValueOp::create(
        builder, loc, entryStruct, entryValue.value(), entryValue.index());
  }

  LLVM::StoreOp::create(
      builder, loc, entryStruct,
      LLVM::BitcastOp::create(builder, loc,
                              LLVM::LLVMPointerType::get(builder.getContext()),
                              entry.entryPtr),
      /*alignment=*/16);

  return entry;
}

static int64_t getMemoryAccessByteSize(Type type) {
  if (auto vectorType = dyn_cast<VectorType>(type)) {
    return (vectorType.getNumElements() * vectorType.getElementTypeBitWidth()) /
           8;
  } else {
    return type.getIntOrFloatBitWidth() / 8;
  }
}

struct ConvertHALInstrumentWorkgroupOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InstrumentWorkgroupOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InstrumentWorkgroupOp instrumentOp,
                  IREE::HAL::InstrumentWorkgroupOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = instrumentOp.getLoc();
    auto dataLayout =
        getTypeConverter()->getDataLayoutAnalysis()->getAbove(instrumentOp);
    auto i32Type = rewriter.getI32Type();
    auto i64Type = rewriter.getI64Type();

    auto entryType = LLVM::LLVMStructType::getLiteral(
        getContext(), {
                          i32Type, // header
                          i32Type, // workgroup_id_x
                          i32Type, // workgroup_id_y
                          i32Type, // workgroup_id_z
                          i32Type, // workgroup_count_x
                          i32Type, // workgroup_count_y
                          i32Type, // workgroup_count_z
                          i32Type, // processor_id
                      });

    // 8 bit tag = 00 | 24 bit dispatch id
    // NOTE: we could pre-shift this to avoid needing to do it in each group.
    // We just need to do the shift - the bottom two bits will be the 00 tag.
    Value rawDispatchId = instrumentOp.getDispatchId();
    Value header = LLVM::ShlOp::create(
        rewriter, loc, i32Type, rawDispatchId,
        LLVM::ConstantOp::create(rewriter, loc, i32Type, 8)); // | 8bit tag

    auto entry = appendInstrumentationEntry(
        loc, instrumentOp.getBuffer(), operands.getBuffer(), entryType,
        {
            header,
            abi.loadWorkgroupID(instrumentOp, 0, i32Type, rewriter),
            abi.loadWorkgroupID(instrumentOp, 1, i32Type, rewriter),
            abi.loadWorkgroupID(instrumentOp, 2, i32Type, rewriter),
            abi.loadWorkgroupCount(instrumentOp, 0, i32Type, rewriter),
            abi.loadWorkgroupCount(instrumentOp, 1, i32Type, rewriter),
            abi.loadWorkgroupCount(instrumentOp, 2, i32Type, rewriter),
            abi.loadProcessorID(instrumentOp, rewriter),
        },
        dataLayout, rewriter);

    // Prepare the 40-bit key used by all accesses - we do this once so that we
    // can ensure it's hoisted.
    // Consumers expect 40 bits of offset << 24 bits.
    Value workgroupKey = LLVM::ShlOp::create(
        rewriter, loc,
        LLVM::AndOp::create(
            rewriter, loc, entry.offset,
            LLVM::ConstantOp::create(rewriter, loc, i64Type, 0xFFFFFFFFFFll)),
        LLVM::ConstantOp::create(rewriter, loc, i64Type, 24));

    rewriter.replaceOp(instrumentOp, workgroupKey);
    return success();
  }
};

static std::optional<uint64_t> mapValueType(Type type) {
  return TypeSwitch<Type, std::optional<uint64_t>>(type)
      .Case<IntegerType>([&](Type type) -> std::optional<uint64_t> {
        if (type.isUnsignedInteger()) {
          switch (type.getIntOrFloatBitWidth()) {
          case 8:
            return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_UINT_8;
          case 16:
            return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_UINT_16;
          case 32:
            return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_UINT_32;
          case 64:
            return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_UINT_64;
          default:
            return std::nullopt;
          }
        }
        switch (type.getIntOrFloatBitWidth()) {
        case 8:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_SINT_8;
        case 16:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_SINT_16;
        case 32:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_SINT_32;
        case 64:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_SINT_64;
        default:
          return std::nullopt;
        }
      })
      .Case<FloatType>([&](Type type) -> std::optional<uint64_t> {
        if (type.isBF16()) {
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_BFLOAT_16;
        }
        switch (type.getIntOrFloatBitWidth()) {
        case 16:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_FLOAT_16;
        case 32:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_FLOAT_32;
        case 64:
          return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_FLOAT_64;
        default:
          return std::nullopt;
        }
      })
      .Case<IndexType>([&](Type type) -> std::optional<uint64_t> {
        return IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_SINT_64;
      })
      .Default([&](Type) -> std::optional<uint64_t> { return std::nullopt; });
}

struct ConvertHALInstrumentValueOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InstrumentValueOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InstrumentValueOp instrumentOp,
                  IREE::HAL::InstrumentValueOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = instrumentOp.getLoc();

    // Only convert ops we can handle, otherwise warn and discard.
    std::optional<uint64_t> valueType;
    if (isa<LLVM::LLVMPointerType>(operands.getOperand().getType())) {
      valueType = IREE_INSTRUMENT_DISPATCH_VALUE_TYPE_POINTER;
    } else {
      valueType = mapValueType(instrumentOp.getType());
    }
    if (!valueType) {
      mlir::emitWarning(loc,
                        "skipping hal.instrument.value on unsupported type: ")
          << instrumentOp.getType();
      rewriter.replaceOp(instrumentOp, {operands.getOperand()});
      return success();
    }

    auto dataLayout =
        getTypeConverter()->getDataLayoutAnalysis()->getAbove(instrumentOp);
    auto i64Type = rewriter.getI64Type();

    auto entryType =
        LLVM::LLVMStructType::getLiteral(getContext(), {
                                                           i64Type, // header
                                                           i64Type, // value
                                                       });

    // 8 bit tag
    // 8 bit type
    // 8 bit ordinal
    // 40 bit workgroup offset
    Value header = LLVM::OrOp::create(
        rewriter, loc, operands.getWorkgroupKey(),
        LLVM::ConstantOp::create(
            rewriter, loc, i64Type,
            (instrumentOp.getOrdinal().getZExtValue() << 16) |
                (valueType.value() << 8) |
                IREE_INSTRUMENT_DISPATCH_TYPE_VALUE));

    // Bitcast to an integer and widen to 64 bits.
    Value bits = LLVM::ZExtOp::create(
        rewriter, loc, i64Type,
        LLVM::BitcastOp::create(
            rewriter, loc,
            rewriter.getIntegerType(
                instrumentOp.getType().getIntOrFloatBitWidth()),
            operands.getOperand()));

    appendInstrumentationEntry(loc, instrumentOp.getBuffer(),
                               operands.getBuffer(), entryType,
                               {
                                   header,
                                   bits,
                               },
                               dataLayout, rewriter);

    rewriter.replaceOp(instrumentOp, operands.getOperand());
    return success();
  }
};

struct ConvertHALInstrumentMemoryLoadOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InstrumentMemoryLoadOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InstrumentMemoryLoadOp instrumentOp,
                  IREE::HAL::InstrumentMemoryLoadOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = instrumentOp.getLoc();
    auto dataLayout =
        getTypeConverter()->getDataLayoutAnalysis()->getAbove(instrumentOp);
    auto i64Type = rewriter.getI64Type();

    auto entryType =
        LLVM::LLVMStructType::getLiteral(getContext(), {
                                                           i64Type, // header
                                                           i64Type, // address
                                                       });

    // 8 bit tag = 100 (read), 101 (write)
    // 16 bit length
    // 40 bit workgroup offset
    int64_t loadSize = getMemoryAccessByteSize(instrumentOp.getType());
    assert(loadSize <= UINT16_MAX && "16-bit length maximum");
    Value header = LLVM::OrOp::create(
        rewriter, loc, operands.getWorkgroupKey(),
        LLVM::ConstantOp::create(
            rewriter, loc, i64Type,
            (loadSize << 8) | IREE_INSTRUMENT_DISPATCH_TYPE_MEMORY_LOAD));

    Value loadPtr = getStridedElementPtr(
        rewriter, loc, cast<MemRefType>(instrumentOp.getBase().getType()),
        operands.getBase(), operands.getIndices());
    Value addressI64 =
        LLVM::PtrToIntOp::create(rewriter, loc, i64Type, loadPtr);

    appendInstrumentationEntry(loc, instrumentOp.getBuffer(),
                               operands.getBuffer(), entryType,
                               {
                                   header,
                                   addressI64,
                               },
                               dataLayout, rewriter);

    rewriter.replaceOp(instrumentOp, operands.getLoadValue());
    return success();
  }
};

struct ConvertHALInstrumentMemoryStoreOp
    : ConvertOpToLLVMWithABIPattern<IREE::HAL::InstrumentMemoryStoreOp> {
  using ConvertOpToLLVMWithABIPattern::ConvertOpToLLVMWithABIPattern;
  LogicalResult
  matchAndRewrite(IREE::HAL::InstrumentMemoryStoreOp instrumentOp,
                  IREE::HAL::InstrumentMemoryStoreOpAdaptor operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = instrumentOp.getLoc();
    auto dataLayout =
        getTypeConverter()->getDataLayoutAnalysis()->getAbove(instrumentOp);
    auto i64Type = rewriter.getI64Type();

    auto entryType =
        LLVM::LLVMStructType::getLiteral(getContext(), {
                                                           i64Type, // header
                                                           i64Type, // address
                                                       });

    // 8 bit tag = 10 (read), 11 (write)
    // 16 bit length
    // 40 bit workgroup offset
    int64_t storeSize = getMemoryAccessByteSize(instrumentOp.getType());
    assert(storeSize <= UINT16_MAX && "16-bit length maximum");
    Value header = LLVM::OrOp::create(
        rewriter, loc, operands.getWorkgroupKey(),
        LLVM::ConstantOp::create(
            rewriter, loc, i64Type,
            (storeSize << 8) | IREE_INSTRUMENT_DISPATCH_TYPE_MEMORY_STORE));

    Value storePtr = getStridedElementPtr(
        rewriter, loc, cast<MemRefType>(instrumentOp.getBase().getType()),
        operands.getBase(), operands.getIndices());
    Value addressI64 =
        LLVM::PtrToIntOp::create(rewriter, loc, i64Type, storePtr);

    appendInstrumentationEntry(loc, instrumentOp.getBuffer(),
                               operands.getBuffer(), entryType,
                               {
                                   header,
                                   addressI64,
                               },
                               dataLayout, rewriter);

    rewriter.replaceOp(instrumentOp, operands.getStoreValue());
    return success();
  }
};

/// Helper method to get information about extra operands that need to be
/// appended to a function defn/call operation.
static SmallVector<StringRef> getExtraFields(Operation *forOp) {
  SmallVector<StringRef> extraFields;
  if (auto extraFieldsAttr =
          forOp->getDiscardableAttrOfType<ArrayAttr>("hal.import.fields")) {
    extraFields =
        llvm::map_to_vector(extraFieldsAttr.getValue(), [](Attribute attr) {
          return cast<StringAttr>(attr).getValue();
        });
  }
  return extraFields;
}

/// Return calling convention to use for the operation.
static IREE::HAL::CallingConvention getCallingConvention(Operation *forOp) {
  auto cConv = IREE::HAL::CallingConvention::Default;
  if (auto cConvAttr =
          forOp->getDiscardableAttrOfType<IREE::HAL::CallingConventionAttr>(
              "hal.import.cconv")) {
    cConv = cConvAttr.getValue();
  }
  return cConv;
}

/// Lower func ops with specified ABI. Currently this pattern is triggered
/// only for operations with the `hal.import.bitcode` attribute set.
///
/// Note: this is an LLVM::CallOp -> LLVM::CallOp rewrite that is introduced
/// after all conversions are done. Importantly, this is not a conversion
/// pattern.
struct RewriteFuncOpABI : OpRewritePattern<LLVM::LLVMFuncOp> {
  RewriteFuncOpABI(HALDispatchABI &abi, LLVMTypeConverter &typeConverter)
      : OpRewritePattern(&typeConverter.getContext()), abi(abi) {}

  LogicalResult matchAndRewrite(LLVM::LLVMFuncOp funcOp,
                                PatternRewriter &rewriter) const override {
    if (!funcOp.isExternal()) {
      return rewriter.notifyMatchFailure(funcOp, "skipping non-external calls");
    }
    if (!funcOp->hasDiscardableAttr("hal.import.bitcode")) {
      return rewriter.notifyMatchFailure(
          funcOp, "callee is not imported using bitcode linkage; skipping");
    }
    IREE::HAL::CallingConvention cConv = getCallingConvention(funcOp);

    SmallVector<StringRef> extraFields = getExtraFields(funcOp);
    auto funcType = funcOp.getFunctionType();
    FailureOr<LLVM::LLVMFunctionType> expectedType =
        abi.getABIFunctionType(funcOp, cConv, funcType.getReturnTypes(),
                               funcType.getParams(), extraFields);
    if (failed(expectedType)) {
      return rewriter.notifyMatchFailure(
          funcOp,
          "unable to get function type to match the calling convention");
    }
    if (abi.hasCompatibleFunctionSignature(
            rewriter.getContext(), expectedType.value(),
            funcType.getReturnTypes(), funcType.getParams())) {
      return failure();
    }
    rewriter.modifyOpInPlace(funcOp, [&] {
      funcOp.setFunctionType(*expectedType);
      if (auto oldArgAttrs = funcOp.getArgAttrsAttr()) {
        SmallVector<Attribute> argAttrs(oldArgAttrs.getValue());
        argAttrs.resize(expectedType->getNumParams(),
                        rewriter.getDictionaryAttr({}));
        funcOp.setArgAttrsAttr(rewriter.getArrayAttr(argAttrs));
      }
    });
    return success();
  }

private:
  HALDispatchABI &abi;
};

/// Lower call ops with specified ABI. The ABI to use is looked up from the
/// callee. Currently this pattern is triggered only for operations where the
/// callee has the `hal.import.bitcode` attribute set.
///
/// Note: this is an LLVM::CallOp -> LLVM::CallOp rewrite that is introduced
/// after all conversions are done. Importantly, this is not a conversion
/// pattern.
struct RewriteCallOpABI : OpRewritePattern<LLVM::CallOp> {
  RewriteCallOpABI(HALDispatchABI &abi, LLVMTypeConverter &typeConverter)
      : OpRewritePattern(&typeConverter.getContext()), abi(abi) {}

  LogicalResult matchAndRewrite(LLVM::CallOp callOp,
                                PatternRewriter &rewriter) const override {
    auto symbol = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee());
    auto flatSymbol = dyn_cast_if_present<FlatSymbolRefAttr>(symbol);
    if (!flatSymbol) {
      return failure();
    }

    // Ensure the target function is extern.
    // To support conversion inserting calls in local patterns that can't add
    // global function symbols we assume any missing callee is extern.
    auto calleeOp =
        SymbolTable::lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(callOp, symbol);
    if (!calleeOp || !calleeOp->hasDiscardableAttr("hal.import.bitcode") ||
        !calleeOp.isExternal()) {
      return rewriter.notifyMatchFailure(
          callOp, "callee is not imported using bitcode linakge; skipping");
    }

    IREE::HAL::CallingConvention cConv = getCallingConvention(calleeOp);
    SmallVector<StringRef> extraFields = getExtraFields(calleeOp);

    FailureOr<SmallVector<Value>> results = abi.materializeABI(
        callOp, calleeOp.getSymName(), cConv, callOp->getResultTypes(),
        callOp->getOperands(), extraFields, rewriter);
    if (failed(results)) {
      return failure();
    }
    rewriter.replaceOp(callOp, *results);
    return success();
  }

private:
  HALDispatchABI &abi;
};

/// Rewrites calls to extern functions to dynamic library import calls.
/// The parent LLVMFuncOp must be compatible with HALDispatchABI.
///
/// Note: this is an LLVM::CallOp -> LLVM::CallOp rewrite that is introduced
/// after all conversions are done. Importantly, this is not a conversion
/// pattern.
struct RewriteExternCallOpToDynamicImportCallOp
    : OpRewritePattern<LLVM::CallOp> {
  RewriteExternCallOpToDynamicImportCallOp(HALDispatchABI &abi,
                                           LLVMTypeConverter &typeConverter)
      : OpRewritePattern(&typeConverter.getContext()), abi(abi),
        typeConverter(typeConverter) {}
  LogicalResult matchAndRewrite(LLVM::CallOp callOp,
                                PatternRewriter &rewriter) const override {
    // Ignore indirect calls (they're probably already converted imports).
    auto symbol = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee());
    auto flatSymbol = dyn_cast_if_present<FlatSymbolRefAttr>(symbol);
    if (!flatSymbol) {
      return failure();
    }

    // Ensure the target function is extern.
    // To support conversion inserting calls in local patterns that can't add
    // global function symbols we assume any missing callee is extern.
    auto calleeOp =
        SymbolTable::lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(callOp, symbol);
    if (calleeOp && !calleeOp.isExternal()) {
      return rewriter.notifyMatchFailure(
          callOp,
          "callee is not external; treating as a normal call and skipping "
          "import logic");
    }

    // If the function is marked as statically linked we don't touch it. That'll
    // let it fall through to the linker stage where it can be picked up either
    // from the runtime build (in the case of us producing static libraries) or
    // the user-specified object files (when producing dynamic libraries).
    if (calleeOp->hasDiscardableAttr("hal.import.static") ||
        calleeOp->hasDiscardableAttr("hal.import.bitcode")) {
      return rewriter.notifyMatchFailure(callOp,
                                         "external function is marked static "
                                         "and does not need an import wrapper");
    }

    // The call may need some additional internal fields appended.
    SmallVector<StringRef> extraFields;
    if (auto extraFieldsAttr = calleeOp->getDiscardableAttrOfType<ArrayAttr>(
            "hal.import.fields")) {
      for (auto extraFieldAttr : extraFieldsAttr) {
        extraFields.push_back(cast<StringAttr>(extraFieldAttr).getValue());
      }
    }

    // Allow multiple imports to alias by having their name explicitly
    // specified.
    StringRef importName = flatSymbol.getValue();
    if (auto importNameAttr =
            calleeOp->getDiscardableAttrOfType<StringAttr>("hal.import.name")) {
      importName = importNameAttr.getValue();
    }

    // TODO(benvanik): way to determine if weak (maybe via linkage?).
    bool weak = false;

    // Rewrite the call to a dynamic import call.
    SmallVector<Value> results = abi.wrapAndCallImport(
        callOp, importName, weak, callOp->getResultTypes(),
        callOp->getOperands(), extraFields, rewriter);

    rewriter.replaceOp(callOp, results);
    return success();
  }
  HALDispatchABI &abi;
  LLVMTypeConverter &typeConverter;
};

/// The 32-bit RISC-V backend is very sensitive to how extended multiplication
/// is lowered. This pattern lowers `arith.mulsi_extended` before going to the
/// LLVM dialect, in a way compatible with that backend, so that we break down
/// any 64-bit constants that would otherwise prevent the code from being
/// vectorized.
class ExpandMulSIExtended : public OpRewritePattern<arith::MulSIExtendedOp> {
public:
  using Base::Base;

  LogicalResult matchAndRewrite(arith::MulSIExtendedOp op,
                                PatternRewriter &rewriter) const override {
    Type resultType = op.getLhs().getType();
    if (getElementTypeOrSelf(resultType).getIntOrFloatBitWidth() != 32) {
      return failure();
    }

    Location loc = op.getLoc();

    Type wideType = rewriter.getIntegerType(64);
    // Shift amount necessary to extract the high bits from widened result.
    TypedAttr shiftValAttr = rewriter.getI64IntegerAttr(32);
    if (auto vecTy = dyn_cast<VectorType>(resultType)) {
      wideType = VectorType::get(vecTy.getShape(), wideType);
      shiftValAttr =
          SplatElementsAttr::get(cast<ShapedType>(wideType), shiftValAttr);
    }
    Value shiftVal = arith::ConstantOp::create(rewriter, loc, shiftValAttr);

    Value lhsExt = arith::ExtSIOp::create(rewriter, loc, wideType, op.getLhs());
    Value rhsExt = arith::ExtSIOp::create(rewriter, loc, wideType, op.getRhs());
    Value mulExt =
        arith::MulIOp::create(rewriter, loc, wideType, lhsExt, rhsExt);
    Value low = arith::MulIOp::create(rewriter, loc, resultType, op.getLhs(),
                                      op.getRhs());

    // Produce two 32-bit results.
    Value highExt = arith::ShRUIOp::create(rewriter, loc, mulExt, shiftVal);
    Value high = arith::TruncIOp::create(rewriter, loc, resultType, highExt);

    rewriter.replaceOp(op, {low, high});
    return success();
  }
};

/// Lowers `tosa.apply_scale` on <4 x i32> with a NEON rounding shift of the
/// 64-bit products:
///
///   result = trunc(srshl(value * multiplier + d, -shift))
///
/// * value * multiplier is the full 64-bit product (smull, smull2).
/// * srshl by a negative amount is a rounding shift right: it adds the
///   2^(shift-1) of TOSA's rounding and shifts in one instruction per two
///   lanes. It rounds at full precision, so the sum cannot overflow.
/// * d is TOSA's double rounding term: +2^30 for value >= 0 and -2^30 for
///   value < 0 in lanes with shift > 31, and 0 otherwise.
///
/// This gives the same result as the generic lowering for every value and
/// multiplier and every shift up to 62, but needs fewer instructions: the
/// generic lowering computes the rounding term and the shift as separate
/// 64-bit operations.
static Value buildNeonApplyScaleChunk(OpBuilder &builder, Location loc,
                                      Value value, Value multiplier,
                                      Value shift, bool doubleRound) {
  auto type = cast<VectorType>(value.getType());
  auto halfType = VectorType::get({2}, builder.getI32Type());
  auto wideType = VectorType::get({2}, builder.getI64Type());
  auto splat = [&](int64_t constant) -> Value {
    return arith::ConstantOp::create(
        builder, loc,
        SplatElementsAttr::get(type, builder.getI32IntegerAttr(constant)));
  };
  // srshl takes the shift amount from the low byte of each lane.
  Value negShift =
      arith::SubIOp::create(builder, loc, splat(0),
                            arith::ExtUIOp::create(builder, loc, type, shift));
  Value doubleRoundTerm;
  if (doubleRound) {
    // (value & 0x80000000) | 0x40000000 is +2^30 or -2^30 with the sign of the
    // value; the mask clears it in lanes with shift <= 31.
    Value isLongShift = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::slt, negShift, splat(-31));
    Value term = arith::OrIOp::create(
        builder, loc,
        arith::AndIOp::create(builder, loc, value,
                              splat(std::numeric_limits<int32_t>::min())),
        splat(1 << 30));
    doubleRoundTerm = arith::AndIOp::create(
        builder, loc, term,
        arith::ExtSIOp::create(builder, loc, type, isLongShift));
  }
  Value halves[2];
  for (int64_t half = 0; half < 2; ++half) {
    auto extractHalf = [&](Value vector) -> Value {
      return arith::ExtSIOp::create(
          builder, loc, wideType,
          vector::ExtractStridedSliceOp::create(builder, loc, vector,
                                                /*offsets=*/{2 * half},
                                                /*sizes=*/{2},
                                                /*strides=*/{1}));
    };
    Value product = arith::MulIOp::create(builder, loc, extractHalf(value),
                                          extractHalf(multiplier));
    if (doubleRoundTerm) {
      product = arith::AddIOp::create(builder, loc, product,
                                      extractHalf(doubleRoundTerm));
    }
    Value shifted = LLVM::CallIntrinsicOp::create(
                        builder, loc, wideType,
                        builder.getStringAttr("llvm.aarch64.neon.srshl"),
                        ValueRange{product, extractHalf(negShift)})
                        .getResult(0);
    halves[half] = arith::TruncIOp::create(builder, loc, halfType, shifted);
  }
  return vector::ShuffleOp::create(builder, loc, halves[0], halves[1],
                                   ArrayRef<int64_t>{0, 1, 2, 3});
}

/// Lowers `tosa.apply_scale` on <4 x i32> in 32-bit lanes. This is only exact
/// if every shift is in [31, 62] and no multiplier is INT32_MIN, which the
/// caller checks on constant operands:
///
///   q      = sqrdmulh(value, multiplier)   // round(value * multiplier / 2^31)
///   result = srshl(q, 31 - shift)          // rounding shift right
///
/// In lanes with shift > 31, srshl rounds `q` a second time, so the rounding
/// of the multiply has to match TOSA's:
///   * SINGLE_ROUND only rounds at the final shift: q = sqdmulh(value,
///     multiplier) truncates instead.
///   * DOUBLE_ROUND adds 2^30 to the product, negated for negative values:
///     sqrdmulh adds 2^30, and q += value >> 31 corrects the negative lanes.
///
/// The doubling multiplies only saturate for INT32_MIN * INT32_MIN. A shift
/// below 31 would need a left shift of the value, which can overflow.
static Value buildNeonApplyScaleChunk32(OpBuilder &builder, Location loc,
                                        Value value, Value multiplier,
                                        Value shift, bool doubleRound) {
  auto type = cast<VectorType>(value.getType());
  auto splat = [&](int64_t constant) -> Value {
    return arith::ConstantOp::create(
        builder, loc,
        SplatElementsAttr::get(type, builder.getI32IntegerAttr(constant)));
  };
  auto callIntrinsic = [&](StringRef name, Value lhs, Value rhs) -> Value {
    return LLVM::CallIntrinsicOp::create(builder, loc, type,
                                         builder.getStringAttr(name),
                                         ValueRange{lhs, rhs})
        .getResult(0);
  };
  Value d =
      arith::SubIOp::create(builder, loc, splat(31),
                            arith::ExtUIOp::create(builder, loc, type, shift));
  Value isLongShift = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::slt, d, splat(0));
  Value q = callIntrinsic("llvm.aarch64.neon.sqrdmulh", value, multiplier);
  if (doubleRound) {
    Value sign = arith::ShRSIOp::create(builder, loc, value, splat(31));
    Value mask = arith::ExtSIOp::create(builder, loc, type, isLongShift);
    q = arith::AddIOp::create(builder, loc, q,
                              arith::AndIOp::create(builder, loc, sign, mask));
  } else {
    Value truncated =
        callIntrinsic("llvm.aarch64.neon.sqdmulh", value, multiplier);
    q = arith::SelectOp::create(builder, loc, isLongShift, truncated, q);
  }
  return callIntrinsic("llvm.aarch64.neon.srshl", q, d);
}

/// Applies buildNeonApplyScaleChunk, or buildNeonApplyScaleChunk32 if
/// `longConstantShift` is set, to every 4-lane chunk of fixed vectors whose
/// innermost dimension is a multiple of 4.
static Value buildNeonApplyScale(OpBuilder &builder, Location loc, Value value,
                                 Value multiplier, Value shift,
                                 bool doubleRound, bool longConstantShift) {
  auto type = cast<VectorType>(value.getType());
  if (type.getRank() == 1 && type.getDimSize(0) == 4) {
    return longConstantShift
               ? buildNeonApplyScaleChunk32(builder, loc, value, multiplier,
                                            shift, doubleRound)
               : buildNeonApplyScaleChunk(builder, loc, value, multiplier,
                                          shift, doubleRound);
  }
  Value result =
      arith::ConstantOp::create(builder, loc, builder.getZeroAttr(type));
  if (type.getRank() > 1) {
    for (int64_t i = 0, e = type.getDimSize(0); i < e; ++i) {
      Value row = buildNeonApplyScale(
          builder, loc, vector::ExtractOp::create(builder, loc, value, i),
          vector::ExtractOp::create(builder, loc, multiplier, i),
          vector::ExtractOp::create(builder, loc, shift, i), doubleRound,
          longConstantShift);
      result = vector::InsertOp::create(builder, loc, row, result, i);
    }
    return result;
  }
  for (int64_t offset = 0, e = type.getDimSize(0); offset < e; offset += 4) {
    auto extractChunk = [&](Value vector) -> Value {
      return vector::ExtractStridedSliceOp::create(
          builder, loc, vector, /*offsets=*/{offset}, /*sizes=*/{4},
          /*strides=*/{1});
    };
    Value chunk = buildNeonApplyScale(
        builder, loc, extractChunk(value), extractChunk(multiplier),
        extractChunk(shift), doubleRound, longConstantShift);
    result = vector::InsertStridedSliceOp::create(
        builder, loc, chunk, result, /*offsets=*/{offset}, /*strides=*/{1});
  }
  return result;
}

/// Lowers `tosa.apply_scale` on fixed i32 vectors with NEON rounding shifts
/// (see buildNeonApplyScaleChunk and buildNeonApplyScaleChunk32).
struct LowerApplyScaleToNeon final : OpRewritePattern<tosa::ApplyScaleOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(tosa::ApplyScaleOp op,
                                PatternRewriter &rewriter) const override {
    tosa::RoundingMode roundingMode = op.getRoundingMode();
    if (roundingMode != tosa::RoundingMode::DOUBLE_ROUND &&
        roundingMode != tosa::RoundingMode::SINGLE_ROUND) {
      return rewriter.notifyMatchFailure(op, "unsupported rounding mode");
    }
    auto type = dyn_cast<VectorType>(op.getType());
    if (!type || type.isScalable() || type.getRank() == 0 ||
        type.getShape().back() % 4 != 0 ||
        !type.getElementType().isInteger(32)) {
      return rewriter.notifyMatchFailure(
          op, "expected a fixed i32 vector with a multiple of 4 lanes");
    }
    if (op.getValue().getType() != type ||
        op.getMultiplier().getType() != type ||
        op.getShift().getType() != type.clone(rewriter.getI8Type())) {
      return rewriter.notifyMatchFailure(op, "unsupported operand types");
    }
    // The 32-bit form needs every shift in [31, 62] and no INT32_MIN
    // multiplier, which is only known for constant operands.
    DenseIntElementsAttr multiplierAttr, shiftAttr;
    bool longConstantShift =
        matchPattern(op.getMultiplier(), m_Constant(&multiplierAttr)) &&
        matchPattern(op.getShift(), m_Constant(&shiftAttr)) &&
        llvm::all_of(shiftAttr.getValues<APInt>(),
                     [](const APInt &s) {
                       return s.getZExtValue() >= 31 && s.getZExtValue() <= 62;
                     }) &&
        llvm::none_of(multiplierAttr.getValues<APInt>(),
                      [](const APInt &m) { return m.isMinSignedValue(); });
    rewriter.replaceOp(op, buildNeonApplyScale(
                               rewriter, op.getLoc(), op.getValue(),
                               op.getMultiplier(), op.getShift(),
                               roundingMode == tosa::RoundingMode::DOUBLE_ROUND,
                               longConstantShift));
    return success();
  }
};

class ConvertToLLVMPass
    : public impl::ConvertToLLVMPassBase<ConvertToLLVMPass> {
public:
  using Base::Base;
  explicit ConvertToLLVMPass(bool reassociateFpReductions) {
    this->reassociateFpReductions = reassociateFpReductions;
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect, func::FuncDialect,
                    memref::MemRefDialect, linalg::LinalgDialect,
                    tosa::TosaDialect, scf::SCFDialect, vector::VectorDialect,
                    arm_neon::ArmNeonDialect, arm_sve::ArmSVEDialect,
                    LLVM::LLVMDialect>();
  }
  void runOnOperation() override;
};

} // namespace

static std::string getDataLayoutString(ModuleOp module) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(module);
  if (!targetAttr) {
    return "";
  }
  std::optional<StringRef> stringAttr =
      getConfigDataLayout(targetAttr.getConfiguration());
  return stringAttr ? stringAttr.value().str() : std::string("");
}

static std::string getTargetTripleString(ModuleOp module) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(module);
  if (!targetAttr) {
    return "";
  }
  std::optional<StringRef> stringAttr =
      getConfigTargetTriple(targetAttr.getConfiguration());
  return stringAttr ? stringAttr.value().str() : std::string("");
}

static void populateTanhPatterns(RewritePatternSet &p) {
  StringRef fname = math::TanhOp::getOperationName();
  StringRef opName =
      fname.drop_front(math::MathDialect::getDialectNamespace().size() + 1);
  math::populateExpansionPatterns(p, /*OpMnemonics=*/{opName});
};

void ConvertToLLVMPass::runOnOperation() {
  mlir::ModuleOp moduleOp = getOperation();
  std::string dataLayoutStr = targetDataLayout;
  if (targetDataLayout.empty()) {
    dataLayoutStr = getDataLayoutString(moduleOp);
  }
  std::string targetTripleStr = targetTriple;
  if (targetTripleStr.empty()) {
    targetTripleStr = getTargetTripleString(moduleOp);
  }
  // Add required attributes to the module so that the lowering knows how to
  // handle structs and data layouts.
  moduleOp->setDiscardableAttr(
      LLVM::LLVMDialect::getTargetTripleAttrName(),
      StringAttr::get(moduleOp->getContext(), targetTripleStr));
  moduleOp->setDiscardableAttr(
      LLVM::LLVMDialect::getDataLayoutAttrName(),
      StringAttr::get(moduleOp->getContext(), dataLayoutStr));

  DictionaryAttr targetConfig;
  if (auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(moduleOp)) {
    targetConfig = targetAttr.getConfiguration();
  }

  // Run Vector -> Vector transformations ahead of conversion to LLVM.
  {
    RewritePatternSet patterns(&getContext());
    vector::populateVectorToVectorCanonicalizationPatterns(patterns);
    vector::populateBubbleVectorBitCastOpPatterns(patterns);
    vector::populateVectorBroadcastLoweringPatterns(patterns);
    // RVV should be able to lower most of the gather / scatter with indexed
    // load / store.
    if (!targetConfig || !isRISCV(targetConfig) ||
        !hasAnyVFeature(targetConfig)) {
      vector::populateVectorGatherToConditionalLoadPatterns(patterns);
    }
    vector::populateVectorInterleaveLoweringPatterns(patterns);
    // TODO: doubtful that the "default" does what one want here, it is likely
    // better to use outerproduct.
    vector::VectorTransformsOptions defaultOptions;
    vector::populateVectorContractLoweringPatterns(
        patterns, defaultOptions.vectorContractLowering);
    vector::populateVectorMaskMaterializationPatterns(
        patterns, /*force32BitVectorIndices=*/false);
    vector::populateVectorCreateMaskAndConstantMaskOpLoweringPatterns(patterns);
    vector::populateVectorShapeCastLoweringPatterns(patterns);
    vector::populateVectorFromElementsUnrollPatterns(patterns);
    vector::populateVectorToElementsUnrollPatterns(patterns);
    // TODO: doubtful that the "default" does what one want here, it is likely
    // better to use shuffle.
    vector::populateVectorTransposeLoweringPatterns(
        patterns, defaultOptions.vectorTransposeLowering);
    populateConvertArmNeon2dToIntrPatterns(patterns);
    // On AArch64, lower `tosa.apply_scale` on fixed i32 vectors with NEON
    // rounding shifts. Scalars, scalable vectors and other lane counts keep the
    // generic lowering below.
    if (targetConfig && isAArch64(targetConfig)) {
      patterns.add<LowerApplyScaleToNeon>(patterns.getContext());
    }
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
  {
    RewritePatternSet vectorToLoopsPatterns(&getContext());
    populateVectorToSCFConversionPatterns(
        vectorToLoopsPatterns, VectorTransferToSCFOptions().enableFullUnroll());
    if (failed(applyPatternsGreedily(getOperation(),
                                     std::move(vectorToLoopsPatterns)))) {
      return signalPassFailure();
    }
  }

  const auto &dataLayoutAnalysis = getAnalysis<DataLayoutAnalysis>();
  LowerToLLVMOptions options(&getContext(),
                             dataLayoutAnalysis.getAtOrAbove(moduleOp));
  options.dataLayout = llvm::DataLayout(dataLayoutStr);
  options.overrideIndexBitwidth(options.dataLayout.getPointerSizeInBits());
  LLVMTypeConverter typeConverter(&getContext(), options, &dataLayoutAnalysis);
  typeConverter.addTypeAttributeConversion(
      [](BaseMemRefType, IREE::Codegen::WorkgroupLocalMemoryAttr attr)
          -> TypeConverter::AttributeConversionResult {
        return IntegerAttr::get(IntegerType::get(attr.getContext(), 64), 0);
      });

  RewritePatternSet patterns(&getContext());

  // Use the default 64-bit lowering for TOSA's ApplyScale operator:
  //   This lowering widens integer types to 64-bit an performs the non-fused
  //   operations, specifically multiply, add, and shift. Bit-widening
  //   is used to guarantee higher-order bits are not truncated during the
  //   multiply or add.
  //
  // TODO(bjacob): Use a lowering that uses specific X86 intrinsics.
  bool use32BitImpl = false;
  if (targetConfig && isRISCV(targetConfig)) {
    // Use the 32-bit lowering for RISC-V if 'zve32*' is specified and there is
    // no 64-bit integer vector support.
    // TODO(#9440) Simplify logic when 'cpu_features' is simplified.
    use32BitImpl =
        (hasZve32xFeature(targetConfig) || hasZve32fFeature(targetConfig)) &&
        !hasVFeature(targetConfig) && !hasZve64xFeature(targetConfig);
  }
  tosa::populateTosaRescaleToArithConversionPatterns(&patterns, use32BitImpl);

  // Make sure we expand any `arith.mulsi_extended` before going to the LLVM
  // dialect.
  if (use32BitImpl) {
    patterns.add<ExpandMulSIExtended>(patterns.getContext(), /*benefit=*/1024);
  }
  LLVMConversionTarget target(getContext());
  populateAffineToStdConversionPatterns(patterns);
  populateSCFToControlFlowConversionPatterns(patterns);
  cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
  populateTanhPatterns(patterns);

  populateComplexToLLVMConversionPatterns(typeConverter, patterns);
  populateMathToLLVMConversionPatterns(typeConverter, patterns);
  // Note: workaround needed due to `memref.subview` returned from an `if`.
  memref::populateExpandStridedMetadataPatterns(patterns);
  iree_compiler::populateIREEResolveExtractStridedMetadataPatterns(patterns);
  populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);
  populateFuncToLLVMConversionPatterns(typeConverter, patterns);
  arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  index::populateIndexToLLVMConversionPatterns(typeConverter, patterns);
  populateVectorToSCFConversionPatterns(patterns);
  // Some n-D vectors are generated by EmulateNarrowType pass, so we need to
  // unroll them to 1-D before converting to the LLVM dialect.
  vector::populateVectorBitCastLoweringPatterns(patterns);
  vector::populateVectorRankReducingFMAPattern(patterns);
  vector::populateVectorInsertExtractStridedSliceTransforms(patterns);
  vector::populateVectorStepLoweringPatterns(patterns);
  populateVectorToLLVMConversionPatterns(typeConverter, patterns,
                                         reassociateFpReductions);
  vector::populateVectorFromElementsUnrollPatterns(patterns);
  vector::populateVectorToElementsUnrollPatterns(patterns);
  ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
  vector::populateVectorTransferLoweringPatterns(patterns,
                                                 /*maxTransferRank=*/1);
  if (targetConfig && isAArch64(targetConfig) &&
      (hasAnySVEFeature(targetConfig) || hasSMEFeature(targetConfig))) {
    populateArmSVELegalizeForLLVMExportPatterns(typeConverter, patterns);
    configureArmSVELegalizeForExportTarget(target);
  }

  HALDispatchABI abi(&typeConverter);
  // clang-format off
  patterns.insert<
    ConvertHALEntryPointFuncOp,
    ConvertHALExecutableConstantLoadOp,
    ConvertHALInterfaceWorkgroupIDOp,
    ConvertHALInterfaceWorkgroupSizeOp,
    ConvertHALInterfaceWorkgroupCountOp,
    ConvertHALInterfaceConstantLoadOp,
    ConvertHALInterfaceBindingSubspanOp,
    ConvertWorkgroupLocalAllocOp,
    ConvertWorkgroupLocalDeallocOp,
    ConvertHALInstrumentWorkgroupOp,
    ConvertHALInstrumentValueOp,
    ConvertHALInstrumentMemoryLoadOp,
    ConvertHALInstrumentMemoryStoreOp
  >(abi, typeConverter);
  // clang-format on

  target.addLegalOp<ModuleOp, IREE::Codegen::DispatchConfigOp,
                    IREE::Codegen::YieldOp>();
  target.markOpRecursivelyLegal<IREE::Codegen::DispatchConfigOp>();
  target.addIllegalDialect<func::FuncDialect, mlir::arith::ArithDialect,
                           IREE::Util::UtilDialect, IREE::HAL::HALDialect,
                           math::MathDialect, tosa::TosaDialect>();

  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    signalPassFailure();
    return;
  }

  OpPassManager passManager(moduleOp.getOperationName());
  FunctionLikeNest(passManager).addPass(createReconcileUnrealizedCastsPass);
  if (failed(runPipeline(passManager, moduleOp))) {
    return signalPassFailure();
  }

  // Rewrite any extern calls emitted to dynamic library imports.
  {
    RewritePatternSet patterns(&getContext());
    patterns.insert<RewriteExternCallOpToDynamicImportCallOp, RewriteCallOpABI,
                    RewriteFuncOpABI>(abi, typeConverter);
    if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
      return signalPassFailure();
    }
  }

  // Post conversion patterns.
  {
    RewritePatternSet postPatterns(&getContext());
    // TODO(ravishankarm): Move this to a separate pass.
    llvm::Triple triple(targetTripleStr);
    if (triple.isWasm()) {
      populateUnfusedFMAOpsPassPatterns(&getContext(), postPatterns);
    }
    if (failed(applyPatternsGreedily(moduleOp, std::move(postPatterns)))) {
      return signalPassFailure();
    }
  }
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertToLLVMPass(bool reassociateFpReductions) {
  return std::make_unique<ConvertToLLVMPass>(reassociateFpReductions);
}

} // namespace mlir::iree_compiler
