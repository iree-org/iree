// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Encoding/IR/EncodingOps.h"
// TODO(benvanik): have a stream/upstream equivalent of the flow.dispatch.* ops.
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Encoding/Utils/ElementPackingUtils.h"
#include "iree/compiler/Dialect/Encoding/Utils/Utils.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::IREE::Stream {

#define GEN_PASS_DEF_ENCODEHOSTTENSORSPASS
#define GEN_PASS_DEF_ENCODEDEVICETENSORSPASS
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Encoding utilities
//===----------------------------------------------------------------------===//

// Asserts that the given encoding is supported by this code right now.
// Non-trivial dense tensor encodings need special handling.
static LogicalResult checkEncoding(Operation *op, RankedTensorType encodingType,
                                   ValueRange encodingDims,
                                   PatternRewriter &rewriter) {
  auto serializableEncoding = IREE::Encoding::getSerializableAttr(encodingType);
  if (serializableEncoding && !serializableEncoding.isSerialized()) {
    return rewriter.notifyMatchFailure(op, [=](Diagnostic &d) {
      d << "unsupported (unserialized) tensor encoding: " << encodingType;
    });
  }
  return success();
}

// Aligns the element type of a tensor<> to a byte-aligned power of 2 bit width.
static RankedTensorType alignTensorType(RankedTensorType originalType) {
  Type elementType = originalType.getElementType();
  Type alignedType = legalizeStorageElementType(originalType);
  if (alignedType == elementType) {
    return originalType;
  }
  return RankedTensorType::get(originalType.getShape(), alignedType,
                               originalType.getEncoding());
}

// Returns a ConstantIndexOp with the value of the given dimension.
static Value makeTensorDim(Location loc, RankedTensorType tensorType,
                           ValueRange dynamicDims, unsigned i,
                           PatternRewriter &rewriter) {
  // Static dimension early-out:
  if (!tensorType.isDynamicDim(i)) {
    return arith::ConstantIndexOp::create(rewriter, loc,
                                          tensorType.getDimSize(i));
  }

  // Map from absolute dimension index to the compact dynamic index.
  unsigned di = 0;
  for (unsigned j = 0; j < i; ++j) {
    if (tensorType.isDynamicDim(j)) {
      ++di;
    }
  }
  return dynamicDims[di];
}

// Returns an element offset within a dense tensor based on indices.
// TODO(benvanik): when partially static try to avoid emitting so much IR.
static Value calculateElementOffset(Location loc, RankedTensorType tensorType,
                                    ValueRange dynamicDims, ValueRange indices,
                                    PatternRewriter &rewriter) {
  assert(indices.size() == tensorType.getRank());
  auto offset = rewriter.createOrFold<arith::ConstantIndexOp>(loc, 0);
  for (size_t i = 0; i < indices.size(); ++i) {
    auto axisOffset = indices[i];
    for (size_t j = i + 1; j < tensorType.getRank(); ++j) {
      auto axisDim = makeTensorDim(loc, tensorType, dynamicDims, j, rewriter);
      axisOffset =
          rewriter.createOrFold<arith::MulIOp>(loc, axisOffset, axisDim);
    }
    offset = rewriter.createOrFold<arith::AddIOp>(loc, offset, axisOffset);
  }
  return offset;
}

// Byte-range operations require dense storage. Element offsets alone do not
// establish that a logical slice is contiguous.
static bool supportsDenseByteRanges(RankedTensorType type) {
  if (!type.getEncoding()) {
    return true;
  }
  auto encoding = IREE::Encoding::getSerializableAttr(type);
  return encoding &&
         (encoding.isIdentityLayout() ||
          encoding.canDropWithoutTensorMaterialization()) &&
         getStorageElementOffsetMap(type);
}

// Returns the bytes spanned by `elementCount` densely stored elements of
// `type`. Dense displacements and lengths both use this conversion.
static Value calculateDenseBytesForElements(Location loc, RankedTensorType type,
                                            Value elementCount,
                                            PatternRewriter &rewriter) {
  int64_t bits = IREE::Util::getTypeBitWidth(legalizeStorageElementType(type));
  if (bits < 8) {
    Value elementsPerByte =
        arith::ConstantIndexOp::create(rewriter, loc, 8 / bits);
    return rewriter.createOrFold<arith::DivUIOp>(loc, elementCount,
                                                 elementsPerByte);
  }
  Value bytes = arith::ConstantIndexOp::create(rewriter, loc, bits / 8);
  return rewriter.createOrFold<arith::MulIOp>(loc, elementCount, bytes);
}

// Range boundaries may lie one past the end, outside the element-offset map
// contract. Compute dense displacements directly.
static Value calculateDenseByteDisplacement(Location loc, RankedTensorType type,
                                            ValueRange dynamicDims,
                                            ValueRange coordinates,
                                            PatternRewriter &rewriter) {
  Value count =
      calculateElementOffset(loc, type, dynamicDims, coordinates, rewriter);
  return calculateDenseBytesForElements(loc, type, count, rewriter);
}

// Returns the byte length of a dense region of `type` with logical `sizes`.
// Sizes are extents, not coordinates: the region covers their product.
static Value calculateDenseByteLength(Location loc, RankedTensorType type,
                                      ValueRange sizes,
                                      PatternRewriter &rewriter) {
  Value count = rewriter.createOrFold<arith::ConstantIndexOp>(loc, 1);
  for (Value size : sizes) {
    count = rewriter.createOrFold<arith::MulIOp>(loc, count, size);
  }
  return calculateDenseBytesForElements(loc, type, count, rewriter);
}

// Canonicalizes a fill pattern into a power of 2 byte-aligned integer type.
// The stream dialect splat/fill ops require one of I8, I16, or I32 - any other
// type must be converted to one of those here. This prevents encoding policy
// such as what to do with i1 or float types from leaking into lower levels of
// the stack: fill ops are just setting bytes.
//
// The other reason to handle things here is that the fill pattern must be
// <= 32-bits - if it's over that we need to insert a dispatch to perform the
// fill and the only time we can do that in the pipeline is here.
// This is a somewhat annoying abstraction leak from the HAL which also has a
// 32-bit fill limit, but that is an abstraction leak from the underlying APIs
// and hardware (Metal/Vulkan/CUDA/etc) that also don't have 64-bit fills.
// Instead of forcing all runtime implementations to include emulation for
// 64-bit fills we take care of that here on an as-needed basis.
//
// Returns the pattern converted to one of [i8, i16, i32, i64] (with i64 needing
// to be handled via emulation) or nullptr if the type is unsupported.
static Value canonicalizeFillPattern(Value pattern, RankedTensorType resultType,
                                     OpBuilder &builder) {
  auto loc = pattern.getLoc();

  // Decompose complex numbers into the real/imag components and pack into an
  // int. Note that this only works for 32-bit complex types today.
  if (auto complexType = dyn_cast<ComplexType>(pattern.getType())) {
    unsigned elementBitWidth =
        complexType.getElementType().getIntOrFloatBitWidth();
    assert(elementBitWidth <= 32 && "unsupported complex<f64>");
    Type bwType = builder.getIntegerType(elementBitWidth * 2);
    return complex::BitcastOp::create(builder, loc, bwType, pattern);
  }

  // Get floats into integer form first; may need additional processing below.
  if (auto floatType = dyn_cast<FloatType>(pattern.getType())) {
    pattern = builder.createOrFold<arith::BitcastOp>(
        loc, builder.getIntegerType(floatType.getIntOrFloatBitWidth()),
        pattern);
  }

  unsigned elementBitWidth = IREE::Util::getTypeBitWidth(pattern.getType());
  // For packed sub-byte patterns, duplicate the sub-byte parts into a full
  // byte. We first extend the sub-byte parts into full bytes, and then keep
  // shifting left and bitwise or the sub-byte parts. For example, to create an
  // i8 pattern from i2 parts, we generate the following sequence:
  //   %i8_val = arith.extui %i2_val
  //   %i8_val = (%i8_val << 2) | %i2_val
  //   %i8_val = (%i8_val << 2) | %i2_val
  //   %i8_val = (%i8_val << 2) | %i2_val
  if (needToPackSubByteElements(resultType)) {
    Type i8Type = builder.getI8Type();
    Value bitwidth = builder.createOrFold<arith::ConstantOp>(
        loc, i8Type, builder.getIntegerAttr(i8Type, elementBitWidth));
    Value subByteVal =
        builder.createOrFold<arith::ExtUIOp>(loc, i8Type, pattern);
    Value i8Val = subByteVal;
    for (unsigned i = 1, e = 8 / elementBitWidth; i < e; ++i) {
      Value shifted = builder.createOrFold<arith::ShLIOp>(loc, i8Val, bitwidth);
      i8Val = builder.createOrFold<arith::OrIOp>(loc, shifted, subByteVal);
    }
    return i8Val;
  }

  // Zero-extend unpacked logical elements to their storage width. A pattern
  // narrower than the logical element was narrowed by fill canonicalization
  // and is byte-replicated, so it must pass through unchanged.
  Type storageType = legalizeStorageElementType(resultType);
  if (isa<IntegerType>(pattern.getType()) && isa<IntegerType>(storageType) &&
      elementBitWidth ==
          IREE::Util::getTypeBitWidth(resultType.getElementType()) &&
      storageType.getIntOrFloatBitWidth() > elementBitWidth) {
    return builder.createOrFold<arith::ExtUIOp>(loc, storageType, pattern);
  }

  if ((elementBitWidth % 8) != 0) {
    // We'd need some policy to determine how to handle non-byte-aligned widths.
    return {};
  }

  // 8/16/32/64-bit value pass through (possibly after a bitcast).
  return pattern;
}

//===----------------------------------------------------------------------===//
// stream.tensor.import
//===----------------------------------------------------------------------===//

struct EncodeTensorImportOp : OpRewritePattern<IREE::Stream::TensorImportOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorImportOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    // TODO(benvanik): decompose this into a conditional or call to a transfer
    // utility function. Want to compare the source type (somehow) and then
    // clone or directly use the input somehow. For now we punt to HAL.

    return rewriter.notifyMatchFailure(op, "tensor import not handled");
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.export
//===----------------------------------------------------------------------===//

struct EncodeTensorExportOp : OpRewritePattern<IREE::Stream::TensorExportOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorExportOp op,
                                PatternRewriter &rewriter) const override {
    auto sourceType = cast<RankedTensorType>(op.getSourceEncoding());
    auto sourceDims = op.getSourceEncodingDims();
    if (failed(checkEncoding(op, sourceType, sourceDims, rewriter))) {
      return failure();
    }

    // TODO(benvanik): decompose this into a conditional or call to a transfer
    // utility function. Want to compare the source type (somehow) and then
    // clone or directly use the input somehow. For now we punt to HAL.

    return rewriter.notifyMatchFailure(op, "tensor export not handled");
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.sizeof
//===----------------------------------------------------------------------===//

struct EncodeTensorSizeOfOp : OpRewritePattern<IREE::Stream::TensorSizeOfOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorSizeOfOp op,
                                PatternRewriter &rewriter) const override {
    auto encodingType = cast<RankedTensorType>(op.getEncoding());
    auto encodingDims = op.getEncodingDims();
    if (failed(checkEncoding(op, encodingType, encodingDims, rewriter))) {
      return failure();
    }

    // Dense: element count * element size.
    Value totalSize = calculateStorageElementCountInBytes(
        op.getLoc(), encodingType, encodingDims, rewriter);
    if (!totalSize) {
      return op.emitOpError("failed to calculate total byte count: ")
             << encodingType << " does not have integral number of total bytes";
    }
    rewriter.replaceOp(op, totalSize);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.empty
//===----------------------------------------------------------------------===//

struct EncodeTensorEmptyOp : OpRewritePattern<IREE::Stream::TensorEmptyOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorEmptyOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    // Dense:
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncAllocaOp>(
        op, op.getResult().getType(), op.getResultSize(), op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.constant
//===----------------------------------------------------------------------===//

// Returns true if `attr` declares a payload that already stores one element of
// `storageType` per element. Payloads that cannot be rewritten here, such as
// resource blobs and parameters, are usable only when they already match.
static bool hasMatchingStoragePayload(Attribute attr,
                                      RankedTensorType storageType) {
  auto sizedAttr = dyn_cast<IREE::Util::SizedStorageAttr>(attr);
  if (!sizedAttr || storageType.getEncoding() ||
      !storageType.hasStaticShape()) {
    return false;
  }
  int64_t storageSizeInBytes =
      storageType.getNumElements() *
      IREE::Util::getRoundedElementByteWidth(storageType.getElementType());
  return sizedAttr.getStorageSize() == storageSizeInBytes;
}

struct EncodeTensorConstantOp final
    : OpRewritePattern<IREE::Stream::TensorConstantOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorConstantOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    // TODO(benvanik): compute the size based on the contents of the elements
    // and perform arbitrary unpacking logic here, such as doing partial splats/
    // scatters/etc ala run-length-encoding. Lots of models have constants that
    // are very low entropy and instead of a compression algorithm a simple RLE
    // may be enough - even if just for the suffix.

    // TODO(benvanik): bit pack and emit a __builtin_zext_i1_i8 builtin.
    // Really we should be doing bitpacking at the flow/linalg level - doing it
    // here only saves us file size as we'd have to allocate the extended memory
    // and keep it around. If we see models with large unaligned constants we
    // can make the tradeoff for minimizing file size vs minimizing startup
    // cost.

    // Sub-byte aligned constants, if not explicitly allowed, need to be
    // expanded to a power of 2 byte-aligned width. This is unfortunate: it's
    // wasted bits in the final binary that we could otherwise use productively.
    RankedTensorType alignedType = alignTensorType(resultType);
    Attribute encodedAttr = op.getValue();
    if (alignedType != resultType) {
      if (auto sourceAttr = dyn_cast<DenseElementsAttr>(encodedAttr);
          sourceAttr &&
          isa<IntegerType, FloatType>(sourceAttr.getElementType())) {
        if (isa<FloatType>(sourceAttr.getElementType())) {
          sourceAttr = sourceAttr.bitcast(rewriter.getIntegerType(
              sourceAttr.getType().getElementTypeBitWidth()));
        }
        auto alignedBitWidth = alignedType.getElementTypeBitWidth();
        encodedAttr = sourceAttr.mapValues(
            alignedType.getElementType(), [=](APInt sourceValue) {
              // NOTE: this is super slow! We should be doing a conversion in
              // a loop ourselves - don't want to be mapping for millions of
              // elements.
              return sourceValue.zext(alignedBitWidth);
            });
      } else if (!hasMatchingStoragePayload(encodedAttr, alignedType)) {
        return rewriter.notifyMatchFailure(
            op, "storage widening requires dense integer or float elements");
      }
    }

    // Dense:
    Value resultSize = calculateStorageElementCountInBytes(
        op.getLoc(), alignedType, resultDims, rewriter);
    if (!resultSize) {
      return op.emitOpError("failed to calculate total byte count: ")
             << alignedType << " does not have integral number of total bytes";
    }
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncConstantOp>(
        op, op.getResult().getType(), /*awaitTimepoint=*/Value(), encodedAttr,
        resultSize, op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.splat
//===----------------------------------------------------------------------===//

struct EncodeTensorSplatOp : OpRewritePattern<IREE::Stream::TensorSplatOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorSplatOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    // Canonicalize the fill pattern into an integer type [i8, i16, i32, i64].
    auto pattern = canonicalizeFillPattern(op.getValue(), resultType, rewriter);
    if (!pattern) {
      return op.emitOpError()
             << "has unsupported pattern type " << op.getValue().getType()
             << " with too large/non-byte-aligned bit width; a new builtin is "
                "required";
    }

    // Dense:
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncSplatOp>(
        op, op.getResult().getType(), pattern, op.getResultSize(),
        op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.clone
//===----------------------------------------------------------------------===//

struct EncodeTensorCloneOp : OpRewritePattern<IREE::Stream::TensorCloneOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorCloneOp op,
                                PatternRewriter &rewriter) const override {
    auto sourceType = cast<RankedTensorType>(op.getSourceEncoding());
    auto sourceDims = op.getSourceEncodingDims();
    if (failed(checkEncoding(op, sourceType, sourceDims, rewriter))) {
      return failure();
    }
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    // Dense:
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncCloneOp>(
        op, op.getResult().getType(), op.getSource(), op.getSourceSize(),
        op.getResultSize(), op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.slice
//===----------------------------------------------------------------------===//

struct EncodeTensorSliceOp final
    : OpRewritePattern<IREE::Stream::TensorSliceOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorSliceOp op,
                                PatternRewriter &rewriter) const override {
    auto sourceType = cast<RankedTensorType>(op.getSourceEncoding());
    auto sourceDims = op.getSourceEncodingDims();
    if (failed(checkEncoding(op, sourceType, sourceDims, rewriter))) {
      return failure();
    }
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    if (!supportsDenseByteRanges(sourceType) ||
        !supportsDenseByteRanges(resultType) ||
        legalizeStorageElementType(sourceType) !=
            legalizeStorageElementType(resultType)) {
      return rewriter.notifyMatchFailure(op, "unsupported encoded byte range");
    }

    // Dense:
    auto sourceOffset = calculateDenseByteDisplacement(
        op.getLoc(), sourceType, sourceDims, op.getStartIndices(), rewriter);
    auto sourceEnd = rewriter.createOrFold<arith::AddIOp>(
        op.getLoc(), sourceOffset, op.getResultSize());
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncSliceOp>(
        op, op.getResult().getType(), op.getSource(), op.getSourceSize(),
        sourceOffset, sourceEnd, op.getResultSize(), op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.fill
//===----------------------------------------------------------------------===//

struct EncodeTensorFillOp final : OpRewritePattern<IREE::Stream::TensorFillOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorFillOp op,
                                PatternRewriter &rewriter) const override {
    auto targetType = cast<RankedTensorType>(op.getTargetEncoding());
    auto targetDims = op.getTargetEncodingDims();
    if (failed(checkEncoding(op, targetType, targetDims, rewriter))) {
      return failure();
    }

    if (!supportsDenseByteRanges(targetType)) {
      return rewriter.notifyMatchFailure(op, "unsupported encoded byte range");
    }

    // Fills write whole bytes, so a fill of packed sub-byte elements that does
    // not cover whole bytes would also overwrite neighboring elements.
    if (needToPackSubByteElements(targetType)) {
      int64_t elementCount = 1;
      bool isStaticCount = true;
      for (Value length : op.getLengths()) {
        APInt staticLength;
        if (!matchPattern(length, m_ConstantInt(&staticLength))) {
          isStaticCount = false;
          break;
        }
        elementCount *= staticLength.getSExtValue();
      }
      unsigned elementBits =
          IREE::Util::getTypeBitWidth(legalizeStorageElementType(targetType));
      if (isStaticCount && (elementCount * elementBits) % 8 != 0) {
        return op.emitOpError("fill of ")
               << elementCount << " x " << targetType.getElementType() << " ("
               << elementCount * elementBits
               << " bits) is not a whole number of bytes";
      }
    }

    // Canonicalize the fill pattern into an integer type [i8, i16, i32, i64].
    auto pattern = canonicalizeFillPattern(op.getValue(), targetType, rewriter);
    if (!pattern) {
      return op.emitOpError()
             << "has unsupported pattern type " << op.getValue().getType()
             << " with too large/non-byte-aligned bit width; a new builtin is "
                "required";
    }

    // Dense:
    auto targetOffset = calculateDenseByteDisplacement(
        op.getLoc(), targetType, targetDims, op.getStartIndices(), rewriter);
    auto targetLength = calculateDenseByteLength(op.getLoc(), targetType,
                                                 op.getLengths(), rewriter);
    auto targetEnd = rewriter.createOrFold<arith::AddIOp>(
        op.getLoc(), targetOffset, targetLength);
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncFillOp>(
        op, op.getResult().getType(), op.getTarget(), op.getTargetSize(),
        targetOffset, targetEnd, targetLength, pattern, op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.update
//===----------------------------------------------------------------------===//

struct EncodeTensorUpdateOp final
    : OpRewritePattern<IREE::Stream::TensorUpdateOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorUpdateOp op,
                                PatternRewriter &rewriter) const override {
    auto updateType = cast<RankedTensorType>(op.getUpdateEncoding());
    auto updateDims = op.getUpdateEncodingDims();
    if (failed(checkEncoding(op, updateType, updateDims, rewriter))) {
      return failure();
    }
    auto targetType = cast<RankedTensorType>(op.getTargetEncoding());
    auto targetDims = op.getTargetEncodingDims();
    if (failed(checkEncoding(op, targetType, targetDims, rewriter))) {
      return failure();
    }

    if (!supportsDenseByteRanges(targetType) ||
        !supportsDenseByteRanges(updateType) ||
        legalizeStorageElementType(targetType) !=
            legalizeStorageElementType(updateType)) {
      return rewriter.notifyMatchFailure(op, "unsupported encoded byte range");
    }

    // Dense:
    auto targetOffset = calculateDenseByteDisplacement(
        op.getLoc(), targetType, targetDims, op.getStartIndices(), rewriter);
    auto targetEnd = rewriter.createOrFold<arith::AddIOp>(
        op.getLoc(), targetOffset, op.getUpdateSize());
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncUpdateOp>(
        op, op.getResult().getType(), op.getTarget(), op.getTargetSize(),
        targetOffset, targetEnd, op.getUpdate(), op.getUpdateSize(),
        op.getAffinityAttr());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.load
//===----------------------------------------------------------------------===//

struct EncodeTensorLoadOp final : OpRewritePattern<IREE::Stream::TensorLoadOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto sourceType = cast<RankedTensorType>(op.getSourceEncoding());
    auto sourceDims = op.getSourceEncodingDims();
    auto loadType = op.getResult().getType();
    if (auto complexTy = dyn_cast<ComplexType>(loadType)) {
      loadType = IntegerType::get(
          loadType.getContext(),
          complexTy.getElementType().getIntOrFloatBitWidth() * 2);
    }
    if (failed(checkEncoding(op, sourceType, sourceDims, rewriter))) {
      return failure();
    }

    if (needToPackSubByteElements(sourceType)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported load with sub-byte elements");
    }

    if (!getStorageElementOffsetMap(sourceType)) {
      return rewriter.notifyMatchFailure(op,
                                         "unsupported storage element offset");
    }
    if (isa<IntegerType, FloatType>(op.getType())) {
      loadType = legalizeStorageElementType(sourceType);
      if (!canConvertStorageElementType(loadType, op.getType())) {
        return rewriter.notifyMatchFailure(
            op, "unsupported storage element conversion");
      }
    }

    // Dense:
    auto sourceOffset = calculateStorageElementOffsetInBytes(
        op.getLoc(), sourceType, sourceDims, op.getIndices(), rewriter);
    Value load = IREE::Stream::AsyncLoadOp::create(
        rewriter, op.getLoc(), loadType, op.getSource(), op.getSourceSize(),
        sourceOffset);

    if (loadType != op.getType()) {
      if (isa<IntegerType, FloatType>(op.getType())) {
        load = convertStorageElementType(op.getLoc(), load, op.getType(),
                                         rewriter);
      } else {
        load = complex::BitcastOp::create(rewriter, op.getLoc(), op.getType(),
                                          load);
      }
    }

    rewriter.replaceOp(op, load);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.store
//===----------------------------------------------------------------------===//

struct EncodeTensorStoreOp final
    : OpRewritePattern<IREE::Stream::TensorStoreOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto targetType = cast<RankedTensorType>(op.getTargetEncoding());
    auto targetDims = op.getTargetEncodingDims();
    if (failed(checkEncoding(op, targetType, targetDims, rewriter))) {
      return failure();
    }

    if (needToPackSubByteElements(targetType)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported store with sub-byte elements");
    }

    if (!getStorageElementOffsetMap(targetType)) {
      return rewriter.notifyMatchFailure(op,
                                         "unsupported storage element offset");
    }
    Value value = op.getValue();
    Type storageType = value.getType();
    if (isa<IntegerType, FloatType>(storageType)) {
      storageType = legalizeStorageElementType(targetType);
      if (!canConvertStorageElementType(value.getType(), storageType)) {
        return rewriter.notifyMatchFailure(
            op, "unsupported storage element conversion");
      }
    }

    // Dense:
    auto targetOffset = calculateStorageElementOffsetInBytes(
        op.getLoc(), targetType, targetDims, op.getIndices(), rewriter);
    value =
        convertStorageElementType(op.getLoc(), value, storageType, rewriter);
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncStoreOp>(
        op, op.getTarget(), op.getTargetSize(), targetOffset, value);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.dispatch
//===----------------------------------------------------------------------===//

struct EncodeTensorDispatchOp
    : OpRewritePattern<IREE::Stream::TensorDispatchOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorDispatchOp op,
                                PatternRewriter &rewriter) const override {
    // Strip off the tensor encoding information - it's not used at all here. If
    // we changed the tensor dispatch op to accept indices and lengths for
    // offsetting we would need to account for that here but today we require
    // that to happen on slices/updates instead.
    Value zeroOffset = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
    SmallVector<Value> operandOffsets;
    SmallVector<Value> operandEnds;
    SmallVector<Value> operandLengths;
    auto operandSizes = op.getOperandSizes();
    for (auto operand : op.getMixedOperands()) {
      if (isa<IREE::Stream::ResourceType>(operand.getType())) {
        operandOffsets.push_back(zeroOffset);
        operandEnds.push_back(operandSizes.front());
        operandLengths.push_back(operandSizes.front());
        operandSizes = operandSizes.drop_front(1);
      }
    }
    rewriter.replaceOpWithNewOp<IREE::Stream::AsyncDispatchOp>(
        op, op.getResultTypes(), op.getWorkload(), op.getEntryPointsAttr(),
        op.getMixedOperands(), op.getOperandSizes(), operandOffsets,
        operandEnds, operandLengths, op.getResultSizes(),
        op.getTiedOperandsAttr(), op.getAffinityAttr());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.parameter.load
//===----------------------------------------------------------------------===//

struct EncodeTensorParameterLoadOp
    : OpRewritePattern<IREE::Stream::TensorParameterLoadOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorParameterLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getResultEncoding());
    auto resultDims = op.getResultEncodingDims();
    if (failed(checkEncoding(op, resultType, resultDims, rewriter))) {
      return failure();
    }

    // Calculate the actual storage size, accounting for sub-byte alignment.
    RankedTensorType alignedType = alignTensorType(resultType);
    Value resultSize = calculateStorageElementCountInBytes(
        op.getLoc(), alignedType, resultDims, rewriter);
    if (!resultSize) {
      return op.emitOpError("failed to calculate total byte count: ")
             << alignedType << " does not have integral number of total bytes";
    }

    // Create the async parameter load (returns resource + timepoint).
    auto timepointType = rewriter.getType<IREE::Stream::TimepointType>();
    auto loadOp = IREE::Stream::AsyncParameterLoadOp::create(
        rewriter, op.getLoc(), op.getResult().getType(), timepointType,
        /*await_timepoint=*/Value(), op.getSourceScope(), op.getSourceKey(),
        op.getSourceOffset(), resultSize, op.getAffinityAttr());

    // Await the timepoint to synchronize.
    auto awaitOp = IREE::Stream::TimepointAwaitOp::create(
        rewriter, op.getLoc(), ValueRange{loadOp.getResult()},
        ValueRange{resultSize}, loadOp.getResultTimepoint());
    rewriter.replaceOp(op, awaitOp.getResult(0));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// stream.tensor.parameter.write
//===----------------------------------------------------------------------===//

struct EncodeTensorParameterWriteOp
    : OpRewritePattern<IREE::Stream::TensorParameterWriteOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::TensorParameterWriteOp op,
                                PatternRewriter &rewriter) const override {
    auto sourceType = cast<RankedTensorType>(op.getSourceEncoding());
    auto sourceDims = op.getSourceEncodingDims();
    if (failed(checkEncoding(op, sourceType, sourceDims, rewriter))) {
      return failure();
    }

    // Write the full resource: offset=0, end=size, length=size.
    Value zeroOffset = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
    Value sourceSize = op.getSourceSize();

    // Create the async parameter write (returns resource + timepoint).
    auto timepointType = rewriter.getType<IREE::Stream::TimepointType>();
    auto writeOp = IREE::Stream::AsyncParameterWriteOp::create(
        rewriter, op.getLoc(), op.getSource().getType(), timepointType,
        op.getSource(), sourceSize, zeroOffset,
        /*source_end=*/sourceSize,
        /*source_length=*/sourceSize, op.getTargetScope(), op.getTargetKey(),
        op.getTargetOffset(),
        /*await_timepoint=*/Value(), op.getAffinityAttr());

    // Await the timepoint to synchronize.
    auto awaitOp = IREE::Stream::TimepointAwaitOp::create(
        rewriter, op.getLoc(), ValueRange{writeOp.getResult()},
        ValueRange{sourceSize}, writeOp.getResultTimepoint());
    rewriter.replaceOp(op, awaitOp.getResult(0));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// --iree-stream-encode-host-tensors
//===----------------------------------------------------------------------===//

struct EncodeHostTensorsPass
    : IREE::Stream::impl::EncodeHostTensorsPassBase<EncodeHostTensorsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.insert<
        EncodeTensorImportOp, EncodeTensorExportOp, EncodeTensorSizeOfOp,
        EncodeTensorEmptyOp, EncodeTensorConstantOp, EncodeTensorSplatOp,
        EncodeTensorCloneOp, EncodeTensorSliceOp, EncodeTensorFillOp,
        EncodeTensorUpdateOp, EncodeTensorLoadOp, EncodeTensorStoreOp,
        EncodeTensorDispatchOp, EncodeTensorParameterLoadOp,
        EncodeTensorParameterWriteOp>(&getContext());
    FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    if (failed(applyPatternsGreedily(getOperation(), frozenPatterns))) {
      return signalPassFailure();
    }
  }
};

//===----------------------------------------------------------------------===//
// stream.binding.subspan
//===----------------------------------------------------------------------===//

// Aligns the element type of a !iree_tensor_ext.dispatch.tensor<> to a
// byte-aligned power of 2 bit width.
static IREE::TensorExt::DispatchTensorType
alignDispatchTensorType(IREE::TensorExt::DispatchTensorType originalType) {
  Type elementType = originalType.getBoundElementType();
  Type alignedType =
      legalizeStorageElementType(originalType.asRankedTensorType());
  if (alignedType == elementType) {
    return originalType;
  }
  return IREE::TensorExt::DispatchTensorType::get(
      originalType.getAccess(), originalType.getShape(), alignedType);
}

// Aligns binding element types to power-of-two byte boundaries.
// The loads and stores to the binding will need to be updated to perform the
// truncation and extension as required.
//
// We could do more handling here; today we are just doing sub-byte alignment
// conversion to ensure both host and device agree upon the number of bytes in
// a resource.
struct EncodeBindingSubspanOp
    : OpRewritePattern<IREE::Stream::BindingSubspanOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::Stream::BindingSubspanOp op,
                                PatternRewriter &rewriter) const override {
    auto originalType =
        dyn_cast<IREE::TensorExt::DispatchTensorType>(op.getResult().getType());
    if (!originalType) {
      return rewriter.notifyMatchFailure(op, "binding type not supported");
    }

    // Align the element type, if needed.
    IREE::TensorExt::DispatchTensorType alignedType =
        alignDispatchTensorType(originalType);
    if (originalType == alignedType) {
      return failure(); // already aligned.
    }
    // Loads and stores through the binding must be able to convert values.
    if (!canConvertStorageElementType(originalType.getBoundElementType(),
                                      alignedType.getBoundElementType())) {
      return rewriter.notifyMatchFailure(
          op, "unsupported storage element conversion");
    }

    // Directly swap the type with the one, changing all uses in the IR.
    // This works because
    rewriter.modifyOpInPlace(op,
                             [&]() { op.getResult().setType(alignedType); });

    return success();
  }
};

//===----------------------------------------------------------------------===//
// iree_tensor_ext.dispatch.tensor.load
//===----------------------------------------------------------------------===//

struct EncodeDispatchTensorLoadOp
    : OpRewritePattern<IREE::TensorExt::DispatchTensorLoadOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::TensorExt::DispatchTensorLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto targetType = cast<RankedTensorType>(op.getResult().getType());

    // Align the element type, if needed.
    RankedTensorType alignedType = alignTensorType(targetType);
    if (targetType == alignedType) {
      return failure(); // already aligned.
    }

    // Loads always truncate from an byte aligned type to a sub-byte one.
    assert(targetType.getElementTypeBitWidth() <
               alignedType.getElementTypeBitWidth() &&
           "loads must truncate");
    if (!canConvertStorageElementType(alignedType, targetType)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported storage element conversion");
    }

    // Load containers, then restore the logical element bit patterns.
    auto loadOp =
        cast<IREE::TensorExt::DispatchTensorLoadOp>(rewriter.clone(*op));
    rewriter.modifyOpInPlace(
        loadOp, [&]() { loadOp.getResult().setType(alignedType); });
    Value value = convertStorageElementType(op.getLoc(), loadOp.getResult(),
                                            targetType, rewriter);
    rewriter.replaceOp(op, value);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// iree_tensor_ext.dispatch.tensor.store
//===----------------------------------------------------------------------===//

struct EncodeDispatchTensorStoreOp
    : OpRewritePattern<IREE::TensorExt::DispatchTensorStoreOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(IREE::TensorExt::DispatchTensorStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto sourceType = cast<RankedTensorType>(op.getValue().getType());

    // Align the element type, if needed.
    RankedTensorType alignedType = alignTensorType(sourceType);
    if (sourceType == alignedType) {
      return failure(); // already aligned.
    }

    // Stores always extend from a sub-byte aligned type to a byte aligned one.
    assert(sourceType.getElementTypeBitWidth() <
               alignedType.getElementTypeBitWidth() &&
           "stores must extend");
    if (!canConvertStorageElementType(sourceType, alignedType)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported storage element conversion");
    }

    // Zero-extend the logical element bit patterns into containers.
    Value value = convertStorageElementType(op.getLoc(), op.getValue(),
                                            alignedType, rewriter);
    rewriter.modifyOpInPlace(op, [&]() { op.getValueMutable().assign(value); });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// --iree-stream-encode-device-tensors
//===----------------------------------------------------------------------===//

struct EncodeDeviceTensorsPass
    : IREE::Stream::impl::EncodeDeviceTensorsPassBase<EncodeDeviceTensorsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.insert<EncodeBindingSubspanOp, EncodeDispatchTensorLoadOp,
                    EncodeDispatchTensorStoreOp>(&getContext());
    FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    if (failed(applyPatternsGreedily(getOperation(), frozenPatterns))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::Stream
