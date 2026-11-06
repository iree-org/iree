// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOBufferTargets.h"

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOCustomCallMetadata.h"
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

static bool isEmptyArrayAttribute(Attribute attr) {
  if (!attr) {
    return true;
  }
  auto array = dyn_cast<ArrayAttr>(attr);
  return array && array.empty();
}

static bool hasSupportedCustomCallAttributes(mlir::stablehlo::CustomCallOp op) {
  // These targets only interpret the standard custom-call metadata.
  // Discardable attributes may carry semantics unknown to this rewrite.
  return op.getHasSideEffect() && hasEmptyCustomCallMetadata(op) &&
         isEmptyArrayAttribute(op->getAttr("output_operand_aliases"));
}

static MemRefType getSupportedBufferType(Type type) {
  auto memrefType = dyn_cast<MemRefType>(type);
  if (!memrefType || !memrefType.getLayout().isIdentity() ||
      memrefType.getMemorySpace()) {
    return {};
  }
  return memrefType;
}

static bool hasCompatibleTensorType(RankedTensorType tensorType,
                                    MemRefType memrefType) {
  if (!tensorType || tensorType.getEncoding() ||
      tensorType.getRank() != memrefType.getRank() ||
      tensorType.getElementType() != memrefType.getElementType()) {
    return false;
  }
  for (int64_t dim = 0; dim < tensorType.getRank(); ++dim) {
    int64_t tensorSize = tensorType.getDimSize(dim);
    int64_t memrefSize = memrefType.getDimSize(dim);
    if (ShapedType::isStatic(tensorSize) && ShapedType::isStatic(memrefSize) &&
        tensorSize != memrefSize) {
      return false;
    }
  }
  return true;
}

static Value createSourceDim(Location loc, Value source, int64_t dim,
                             bool sourceIsTensor, OpBuilder &builder) {
  if (sourceIsTensor) {
    return tensor::DimOp::create(builder, loc, source, dim).getResult();
  }
  return memref::DimOp::create(builder, loc, source, dim).getResult();
}

static SmallVector<Value> createDynamicAllocationDims(Location loc,
                                                      Value source,
                                                      ShapedType allocationType,
                                                      bool sourceIsTensor,
                                                      OpBuilder &builder) {
  SmallVector<Value> dynamicDims;
  for (int64_t dim = 0; dim < allocationType.getRank(); ++dim) {
    if (!ShapedType::isDynamic(allocationType.getDimSize(dim))) {
      continue;
    }
    dynamicDims.push_back(
        createSourceDim(loc, source, dim, sourceIsTensor, builder));
  }
  return dynamicDims;
}

static LogicalResult rewriteCreateBuffer(mlir::stablehlo::CustomCallOp op,
                                         PatternRewriter &rewriter) {
  if (!hasSupportedCustomCallAttributes(op) || op.getNumOperands() != 0 ||
      op.getNumResults() != 1) {
    return failure();
  }
  auto bufferType = getSupportedBufferType(op.getResult(0).getType());
  if (!bufferType || !bufferType.hasStaticShape()) {
    return failure();
  }

  auto alloc = memref::AllocOp::create(rewriter, op.getLoc(), bufferType);
  alloc->setAttr(kBufferTargetMarker, rewriter.getUnitAttr());
  rewriter.replaceOp(op, alloc.getResult());
  return success();
}

static LogicalResult rewritePin(mlir::stablehlo::CustomCallOp op,
                                PatternRewriter &rewriter) {
  if (!hasSupportedCustomCallAttributes(op) || op.getNumOperands() != 1 ||
      op.getNumResults() != 1) {
    return failure();
  }
  auto tensorType = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
  auto bufferType = getSupportedBufferType(op.getResult(0).getType());
  if (!tensorType || !bufferType ||
      !hasCompatibleTensorType(tensorType, bufferType)) {
    return failure();
  }

  Value initializer = bufferization::ToBufferOp::create(
      rewriter, op.getLoc(),
      MemRefType::get(tensorType.getShape(), tensorType.getElementType()),
      op.getOperand(0), /*read_only=*/true);
  initializer.getDefiningOp()->setAttr(kBufferTargetMarker,
                                       rewriter.getUnitAttr());
  SmallVector<Value> dynamicDims =
      createDynamicAllocationDims(op.getLoc(), op.getOperand(0), bufferType,
                                  /*sourceIsTensor=*/true, rewriter);
  Value buffer =
      memref::AllocOp::create(rewriter, op.getLoc(), bufferType, dynamicDims);
  buffer.getDefiningOp()->setAttr(kBufferTargetMarker, rewriter.getUnitAttr());
  memref::CopyOp::create(rewriter, op.getLoc(), initializer, buffer);
  rewriter.replaceOp(op, buffer);
  return success();
}

static LogicalResult rewriteUnpin(mlir::stablehlo::CustomCallOp op,
                                  PatternRewriter &rewriter) {
  if (!hasSupportedCustomCallAttributes(op) || op.getNumOperands() != 1 ||
      op.getNumResults() != 1) {
    return failure();
  }
  auto bufferType = getSupportedBufferType(op.getOperand(0).getType());
  auto tensorType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!bufferType || !tensorType ||
      !hasCompatibleTensorType(tensorType, bufferType)) {
    return failure();
  }

  MemRefType snapshotType =
      MemRefType::get(tensorType.getShape(), tensorType.getElementType());
  SmallVector<Value> dynamicDims =
      createDynamicAllocationDims(op.getLoc(), op.getOperand(0), snapshotType,
                                  /*sourceIsTensor=*/false, rewriter);
  Value snapshot =
      memref::AllocOp::create(rewriter, op.getLoc(), snapshotType, dynamicDims);
  snapshot.getDefiningOp()->setAttr(kBufferTargetMarker,
                                    rewriter.getUnitAttr());
  memref::CopyOp::create(rewriter, op.getLoc(), op.getOperand(0), snapshot);
  Value tensor = bufferization::ToTensorOp::create(
      rewriter, op.getLoc(), tensorType, snapshot, /*restrict=*/true,
      /*writable=*/false);
  memref::DeallocOp::create(rewriter, op.getLoc(), op.getOperand(0));
  rewriter.replaceOp(op, tensor);
  return success();
}

static void registerBufferDialects(DialectRegistry &registry) {
  registry.insert<arith::ArithDialect, IREE::Util::UtilDialect,
                  bufferization::BufferizationDialect, memref::MemRefDialect,
                  tensor::TensorDialect>();
}

LogicalResult populateBufferTargetRegistry(TargetRegistry &registry) {
  if (failed(registry.addCustomCall(
          "CreateBuffer",
          withBuiltinCustomCallProfile("CreateBuffer", rewriteCreateBuffer),
          registerBufferDialects))) {
    return failure();
  }
  if (failed(registry.addCustomCall(
          "Pin", withBuiltinCustomCallProfile("Pin", rewritePin),
          registerBufferDialects))) {
    return failure();
  }
  if (failed(registry.addCustomCall(
          "Unpin", withBuiltinCustomCallProfile("Unpin", rewriteUnpin),
          registerBufferDialects))) {
    return failure();
  }
  return success();
}

} // namespace mlir::iree_compiler::stablehlo
