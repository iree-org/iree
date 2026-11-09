// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <utility>

#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.h"
#include "iree/compiler/Codegen/SPIRV/Passes.h"
#include "iree/compiler/Codegen/SPIRV/Utils.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_SPIRVEMULATEF16STORAGEPASS
#include "iree/compiler/Codegen/SPIRV/Passes.h.inc"

namespace {

// Bitcast a scalar f16 to i16, or vice versa. Pack a native half with a zero
// half before reinterpreting its bits as a word.
// This avoids requiring an i16 register and retains every NaN payload bit.
// The inverse selects the low half of the word without a floating conversion.
static Value buildNativeHalfBitcast(OpBuilder &builder, Location loc,
                                    Value value) {
  Type halfType = builder.getF16Type();
  Type integerType = builder.getI16Type();
  auto pairType = VectorType::get({2}, halfType);
  auto wordType = VectorType::get({1}, builder.getI32Type());
  if (value.getType().isF16()) {
    Value zero = arith::ConstantOp::create(builder, loc,
                                           builder.getFloatAttr(halfType, 0.0));
    Value pair = vector::FromElementsOp::create(builder, loc, pairType,
                                                ValueRange{value, zero});
    Value words = vector::BitCastOp::create(builder, loc, wordType, pair);
    Value word = vector::ExtractOp::create(builder, loc, words, 0);
    return arith::TruncIOp::create(builder, loc, integerType, word);
  }
  Value word =
      arith::ExtUIOp::create(builder, loc, builder.getI32Type(), value);
  Value words =
      vector::FromElementsOp::create(builder, loc, wordType, ValueRange{word});
  Value pair = vector::BitCastOp::create(builder, loc, pairType, words);
  return vector::ExtractOp::create(builder, loc, pair, 0);
}

// For example, f16 -> i16 becomes f16 -> vector<2xf16> -> i32 -> i16.
// The final narrow integer is subsequently emulated using a masked i32.
template <typename OpTy>
struct NativeHalfBitcastPattern final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getOperand();
    Type inputType = getElementTypeOrSelf(input.getType());
    Type resultType = getElementTypeOrSelf(op.getType());
    if (!((inputType.isF16() && resultType.isInteger(16)) ||
          (inputType.isInteger(16) && resultType.isF16()))) {
      return rewriter.notifyMatchFailure(op, "not a half/i16 bitcast");
    }
    auto inputVector = dyn_cast<VectorType>(input.getType());
    if (!inputVector) {
      if (!isa<FloatType, IntegerType>(input.getType())) {
        return rewriter.notifyMatchFailure(op, "requires a scalar or vector");
      }
      rewriter.replaceOp(op,
                         buildNativeHalfBitcast(rewriter, op.getLoc(), input));
      return success();
    }
    auto resultVector = cast<VectorType>(op.getType());
    if (inputVector.isScalable() || resultVector.isScalable()) {
      return rewriter.notifyMatchFailure(op, "requires a fixed vector");
    }
    auto flatType = VectorType::get({inputVector.getNumElements()}, inputType);
    if (input.getType() != flatType) {
      input =
          vector::ShapeCastOp::create(rewriter, op.getLoc(), flatType, input);
    }
    SmallVector<Value> elements;
    for (int64_t index = 0; index < inputVector.getNumElements(); ++index) {
      Value element =
          vector::ExtractOp::create(rewriter, op.getLoc(), input, index);
      elements.push_back(
          buildNativeHalfBitcast(rewriter, op.getLoc(), element));
    }
    Value result = vector::FromElementsOp::create(
        rewriter, op.getLoc(), flatType.clone(resultType), elements);
    if (result.getType() != op.getType()) {
      result = vector::ShapeCastOp::create(rewriter, op.getLoc(), op.getType(),
                                           result);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

static bool hasHalfElementType(Type type) {
  while (auto shaped = dyn_cast<ShapedType>(type)) {
    type = shaped.getElementType();
  }
  return type.isF16();
}

static bool hasHalfValues(Operation *function) {
  return function
      ->walk([](Operation *op) {
        if (llvm::any_of(op->getOperandTypes(), hasHalfElementType) ||
            llvm::any_of(op->getResultTypes(), hasHalfElementType)) {
          return WalkResult::interrupt();
        }
        for (Region &region : op->getRegions()) {
          for (Block &block : region) {
            if (llvm::any_of(block.getArgumentTypes(), hasHalfElementType)) {
              return WalkResult::interrupt();
            }
          }
        }
        return WalkResult::advance();
      })
      .wasInterrupted();
}

static bool hasNarrowStorage(Operation *function) {
  auto isNarrowMemref = [](Type type) {
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref) {
      return false;
    }
    Type element = getElementTypeOrSelf(memref.getElementType());
    return element.isSignlessInteger() && element.getIntOrFloatBitWidth() < 32;
  };
  return function
      ->walk([isNarrowMemref](Operation *op) {
        if (llvm::any_of(op->getOperandTypes(), isNarrowMemref) ||
            llvm::any_of(op->getResultTypes(), isNarrowMemref)) {
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      })
      .wasInterrupted();
}

// Byte-sized atomics produced by sub-byte emulation need word storage even
// when byte loads, stores and arithmetic are native.
static bool hasNarrowAtomicUpdates(Operation *function) {
  return function
      ->walk([](memref::AtomicRMWOp op) {
        auto integer = dyn_cast<IntegerType>(op.getType());
        return integer && integer.getWidth() < 32 ? WalkResult::interrupt()
                                                  : WalkResult::advance();
      })
      .wasInterrupted();
}

// Vector elements retain their total storage size when two half bit patterns
// become one word. Their memref shape, strides and dynamic dimensions therefore
// stay unchanged, unlike scalar half storage, which needs linearisation.
static LogicalResult
packHalfVectorBinding(IRRewriter &rewriter,
                      IREE::HAL::InterfaceBindingSubspanOp binding) {
  auto type = cast<MemRefType>(binding.getType());
  auto elementType = cast<VectorType>(type.getElementType());
  if (elementType.getRank() != 1 || elementType.isScalable() ||
      elementType.getNumElements() % 2 != 0) {
    return binding.emitOpError(
        "requires a fixed one-dimensional vector of an even number of half "
        "elements for 32-bit storage emulation");
  }
  if (Value offset = binding.getByteOffset()) {
    auto alignment = IREE::HAL::lookupOffsetOrAlignment(offset);
    if (!alignment || *alignment % 4 != 0) {
      return binding.emitOpError(
          "requires word-aligned binding offsets for 32-bit storage emulation");
    }
  }
  // Check every user before changing the binding or any access. Views and other
  // accesses need prior lowering; the word representation must not leak to
  // them.
  for (Operation *user : binding.getResult().getUsers()) {
    if (!isa<memref::LoadOp, memref::StoreOp>(user)) {
      return user->emitOpError(
          "accesses a half-vector buffer that cannot be emulated in 32-bit "
          "words");
    }
  }

  auto words = VectorType::get({elementType.getNumElements() / 2},
                               rewriter.getI32Type());
  rewriter.modifyOpInPlace(
      binding, [&] { binding.getResult().setType(type.clone(words)); });
  for (Operation *user :
       llvm::make_early_inc_range(binding.getResult().getUsers())) {
    rewriter.setInsertionPoint(user);
    if (auto load = dyn_cast<memref::LoadOp>(user)) {
      // Cloning preserves the access properties and any advisory attributes.
      auto wordLoad = cast<memref::LoadOp>(rewriter.clone(*load));
      rewriter.modifyOpInPlace(wordLoad,
                               [&] { wordLoad.getResult().setType(words); });
      rewriter.replaceOpWithNewOp<vector::BitCastOp>(load, elementType,
                                                     wordLoad.getResult());
      continue;
    }
    auto store = cast<memref::StoreOp>(user);
    Value packed = vector::BitCastOp::create(rewriter, store.getLoc(), words,
                                             store.getValueToStore());
    rewriter.modifyOpInPlace(store,
                             [&] { store.getValueMutable().assign(packed); });
  }
  return success();
}

// The shared narrow-integer conversion handles scalar memref elements. Pack
// vector bindings afterwards, using raw bits so that NaN payloads and each
// software arithmetic rounding boundary remain intact.
static LogicalResult packHalfVectorBindings(Operation *function) {
  SmallVector<IREE::HAL::InterfaceBindingSubspanOp> bindings;
  function->walk([&bindings](IREE::HAL::InterfaceBindingSubspanOp binding) {
    auto type = dyn_cast<MemRefType>(binding.getType());
    auto vector = type ? dyn_cast<VectorType>(type.getElementType()) : nullptr;
    if (vector && vector.getElementType().isInteger(16)) {
      bindings.push_back(binding);
    }
  });
  IRRewriter rewriter(function->getContext());
  for (IREE::HAL::InterfaceBindingSubspanOp binding : bindings) {
    if (failed(packHalfVectorBinding(rewriter, binding))) {
      return failure();
    }
  }
  return success();
}

// The common arithmetic pass preserves each f16 rounding boundary with exact
// software conversions. Retyping those values as integer storage afterwards
// also preserves bitcasts, including NaN payloads, without half-pack
// intrinsics. The narrow-integer pass packs the two-byte values into words.
static OpPassManager buildHalfEmulationPipeline(StringRef anchor,
                                                bool emulateHalf) {
  OpPassManager pipeline(anchor);
  if (emulateHalf) {
    ConvertUnsupportedFloatArithPassOptions arithmetic;
    arithmetic.includeF16 = true;
    arithmetic.includeMath = true;
    pipeline.addPass(createConvertUnsupportedFloatArithPass(arithmetic));
    ConvertUnsupportedFloatToIntBuffersPassOptions storage;
    storage.includeBf16 = false;
    storage.includeF8E5M2 = false;
    storage.includeF8E4M3FN = false;
    storage.includeF8E5M2FNUZ = false;
    storage.includeF8E4M3FNUZ = false;
    storage.includeF8E8M0FNU = false;
    storage.includeF16 = true;
    pipeline.addPass(createConvertUnsupportedFloatToIntBuffersPass(storage));
  }
  // Use word storage even when 16-bit memory is available without 16-bit
  // arithmetic. This keeps loads and bit operations in supported register
  // types.
  EmulateNarrowTypePassOptions words;
  words.loadStoreBitwidth = 32;
  pipeline.addPass(createEmulateNarrowTypePass(words));
  pipeline.addPass(createVectorTransferLoweringPass());
  return pipeline;
}

struct SPIRVEmulateF16StoragePass final
    : impl::SPIRVEmulateF16StoragePassBase<SPIRVEmulateF16StoragePass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    buildHalfEmulationPipeline("func.func", /*emulateHalf=*/true)
        .getDependentDialects(registry);
  }

  // Returns whether `function`, which holds no f16 values, still needs its
  // narrow integer storage emulated in 32-bit words: it uses storage narrower
  // than 32 bits and the target lacks native 16-bit storage or 16-bit integer
  // arithmetic.
  static bool needsWordStorageEmulation(IREE::GPU::TargetAttr target,
                                        FunctionOpInterface function) {
    bool nativeStorage =
        IREE::GPU::bitEnumContainsAll(target.getWgp().getStorage().getValue(),
                                      IREE::GPU::StorageBitwidths::B16);
    bool nativeInteger =
        IREE::GPU::bitEnumContainsAll(target.getWgp().getCompute().getValue(),
                                      IREE::GPU::ComputeBitwidths::Int16);
    return !(nativeInteger && nativeStorage) && hasNarrowStorage(function);
  }

  void runOnOperation() override {
    FunctionOpInterface function = getOperation();
    IREE::GPU::TargetAttr target = getGPUTargetAttr(function);
    if (!target) {
      return;
    }
    bool nativeHalf = supportsNativeSPIRVF16(target);
    auto compute = target.getWgp().getCompute().getValue();
    bool nativeInteger = IREE::GPU::bitEnumContainsAll(
        compute, IREE::GPU::ComputeBitwidths::Int16);
    if (nativeHalf && !nativeInteger) {
      RewritePatternSet patterns(&getContext());
      patterns.add<NativeHalfBitcastPattern<arith::BitcastOp>,
                   NativeHalfBitcastPattern<vector::BitCastOp>>(&getContext());
      if (failed(applyPatternsGreedily(function, std::move(patterns)))) {
        return signalPassFailure();
      }
    }
    bool needsWordAtomics = hasNarrowAtomicUpdates(function);
    if (nativeHalf && !needsWordAtomics) {
      return;
    }
    bool emulateHalf = !nativeHalf && hasHalfValues(function);
    // Narrow atomic updates need word storage even when byte loads, stores and
    // arithmetic are native.
    if (!emulateHalf && !needsWordAtomics &&
        !needsWordStorageEmulation(target, function)) {
      return;
    }
    OpPassManager pipeline = buildHalfEmulationPipeline(
        function->getName().getStringRef(), emulateHalf);
    if (failed(runPipeline(pipeline, function)) ||
        failed(packHalfVectorBindings(function))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler
