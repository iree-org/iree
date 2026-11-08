// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/VMVX/KernelDispatch.h"

#include "iree/compiler/Codegen/Common/TensorDynamicDimAnalysis.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Interfaces/PartitionableLoopsInterface.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "mlir/IR/Attributes.h"

#define DEBUG_TYPE "vmvx-kernel-dispatch"

namespace mlir::iree_compiler {

constexpr int kDefaultDistTileSize = 64;

static IREE::Codegen::TranslationInfoAttr
getVMVXDefaultTranslationInfo(MLIRContext *context) {
  return IREE::Codegen::TranslationInfoAttr::get(
      context, IREE::Codegen::VMVXPipelineAttr::get(context), SymbolRefAttr(),
      /*workgroupSize=*/{}, /*subgroupSize=*/0, DictionaryAttr());
}

/// Returns true if the operation is nested inside a tiled and distributed loop.
static bool isInsideDistributedLoop(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      if (isTiledAndDistributedLoop(forOp)) {
        return true;
      }
    }
  }
  return false;
}

static SmallVector<int64_t>
getDefaultDistributionTileSizes(TilingInterface op) {
  // If the op is already inside a distributed loop, skip distribution.
  unsigned numLoops = op.getLoopIteratorTypes().size();
  if (isInsideDistributedLoop(op)) {
    return SmallVector<int64_t>(numLoops, 0);
  }

  auto partitionedLoops = cast<PartitionableLoopsInterface>(op.getOperation())
                              .getPartitionableLoops(kNumMaxParallelDims);
  SmallVector<int64_t> distTileSizes(numLoops, kDefaultDistTileSize);
  llvm::DenseSet<unsigned> partitionedLoopsSet(partitionedLoops.begin(),
                                               partitionedLoops.end());
  for (auto dim : llvm::seq<int64_t>(0, distTileSizes.size())) {
    if (!partitionedLoopsSet.contains(dim)) {
      distTileSizes[dim] = 0;
    }
  }

  return distTileSizes;
}

static IREE::CPU::LoweringConfigAttr
getLoweringConfigWithDistributionTiles(MLIRContext *ctx,
                                       ArrayRef<int64_t> tileSizes) {
  SmallVector<NamedAttribute> items;
  items.emplace_back(
      IREE::CPU::getTilingLevelName(IREE::CPU::TilingLevel::DistributionTiles),
      IREE::CPU::LoweringConfigAttr::getTilingLevelAttr(ctx, tileSizes));
  return IREE::CPU::LoweringConfigAttr::get(ctx, items);
}

/// Sets the lowering configuration for dispatch region for linalg_ext.fft
/// root op.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::LinalgExt::FftOp fftOp) {
  assert(!getLoweringConfig(fftOp) && "expected lowering_config is not set");
  SmallVector<int64_t> distTileSizes = getDefaultDistributionTileSizes(fftOp);
  auto rank = fftOp.getOperandRank();
  if (distTileSizes.size() >= rank && distTileSizes[rank - 1] != 0) {
    APInt value;
    if (matchPattern(fftOp.getStage(), m_ConstantInt(&value))) {
      distTileSizes[rank - 1] = 1ll << value.getSExtValue();
      distTileSizes[rank - 1] = std::max(
          distTileSizes[rank - 1], static_cast<int64_t>(kDefaultDistTileSize));
    } else {
      return fftOp.emitOpError("non-constant stage might not work for fft op");
    }
  }
  IREE::CPU::LoweringConfigAttr loweringConfig =
      getLoweringConfigWithDistributionTiles(fftOp.getContext(), distTileSizes);
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, fftOp, loweringConfig,
      getVMVXDefaultTranslationInfo(fftOp.getContext()));
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   TilingInterface tilingInterfaceOp) {
  assert(!getLoweringConfig(tilingInterfaceOp) &&
         "expected lowering_config is not set");

  SmallVector<int64_t> distTileSizes =
      getDefaultDistributionTileSizes(tilingInterfaceOp);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      getLoweringConfigWithDistributionTiles(tilingInterfaceOp.getContext(),
                                             distTileSizes);
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, tilingInterfaceOp, loweringConfig,
      getVMVXDefaultTranslationInfo(tilingInterfaceOp.getContext()));
}

/// Decomposition zeroes the values at masked keys only when all query rows of
/// a tile share one mask row; otherwise a NaN or Inf value at a masked key
/// still reaches the output. A mask that varies by query row therefore gets
/// one query row per workgroup.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::LinalgExt::OnlineAttentionOp attnOp) {
  assert(!getLoweringConfig(attnOp) && "expected lowering_config is not set");
  SmallVector<int64_t> distTileSizes = getDefaultDistributionTileSizes(attnOp);
  std::optional<AffineMap> maskMap = attnOp.getMaskMap();
  FailureOr<IREE::LinalgExt::AttentionOpDetail> opInfo =
      IREE::LinalgExt::AttentionOpDetail::get(
          attnOp.getQueryMap(), attnOp.getKeyMap(), attnOp.getValueMap(),
          attnOp.getOutputMap());
  if (maskMap && succeeded(opInfo)) {
    for (int64_t dim : opInfo->getMDims()) {
      if (distTileSizes[dim] != 0 && maskMap->isFunctionOfDim(dim)) {
        distTileSizes[dim] = 1;
      }
    }
  }
  IREE::CPU::LoweringConfigAttr loweringConfig =
      getLoweringConfigWithDistributionTiles(attnOp.getContext(),
                                             distTileSizes);
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, attnOp, loweringConfig,
      getVMVXDefaultTranslationInfo(attnOp.getContext()));
}

static LogicalResult
setVMVXRootConfigImpl(mlir::FunctionOpInterface entryPointFn, Operation *op) {
  auto setRootConfigFn = [&](Operation *op) -> LogicalResult {
    return TypeSwitch<Operation *, LogicalResult>(op)
        .Case<IREE::LinalgExt::FftOp, IREE::LinalgExt::OnlineAttentionOp>(
            [&](auto op) { return setRootConfig(entryPointFn, op); })
        .Case(
            [&](TilingInterface op) { return setRootConfig(entryPointFn, op); })
        .Default(success());
  };
  return setRootConfigFn(op);
}

static LogicalResult
lowerUsingVMVXDefaultPipeline(mlir::FunctionOpInterface op) {
  return setTranslationInfo(op, getVMVXDefaultTranslationInfo(op.getContext()));
}

/// Sets the translation information to use for a dispatch region.
static LogicalResult
setConfigForKernel(mlir::FunctionOpInterface entryPointFn) {
  SmallVector<Operation *> computeOps = getComputeOps(entryPointFn);
  if (computeOps.empty()) {
    return lowerUsingVMVXDefaultPipeline(entryPointFn);
  }

  // Narrow-type emulation on VMVX writes partial bytes without atomics, so a
  // byte shared by two workgroups would race; one workgroup does all writes.
  if (!hasProvablyByteAlignedSubByteAccesses(entryPointFn)) {
    return lowerUsingVMVXDefaultPipeline(entryPointFn);
  }

  FailureOr<Operation *> rootOp = getRootOperation(computeOps);
  if (failed(rootOp)) {
    return failure();
  }

  // Handle the case with no known root operation.
  Operation *rootOperation = rootOp.value();
  if (!rootOperation) {
    return lowerUsingVMVXDefaultPipeline(entryPointFn);
  }

  if (failed(setVMVXRootConfigImpl(entryPointFn, rootOperation))) {
    return failure();
  }

  return success();
}

LogicalResult initVMVXLaunchConfig(FunctionOpInterface funcOp) {
  if (getTranslationInfo(funcOp)) {
    return success();
  }

  if (failed(setConfigForKernel(funcOp))) {
    return failure();
  }

  return success();
}

} // namespace mlir::iree_compiler
