// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/CPU/Passes.h"
#include "iree/compiler/Codegen/Common/PassUtils.h"
#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/LLVMCPU/Passes.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/CodegenOptions.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/Transforms/Passes.h"
#include "iree/compiler/Transforms/Passes.h"
#include "iree/compiler/Utils/PassUtils.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToArmSME/ArithToArmSME.h"
#include "mlir/Conversion/ArmSMEToLLVM/ArmSMEToLLVM.h"
#include "mlir/Conversion/ArmSMEToSCF/ArmSMEToSCF.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/VectorToArmSME/VectorToArmSME.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ArmSME/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#define DEBUG_TYPE "iree-llvmcpu-pass-pipelines"

namespace mlir::iree_compiler {

/// Command line options used purely for development purposes. Not to be relied
/// on in any way.
static llvm::cl::opt<bool> clFailOnLargeVector(
    "iree-llvmcpu-fail-on-large-vector",
    llvm::cl::desc("fail if there are operations with large vectors"),
    llvm::cl::init(true), llvm::cl::Hidden);

static llvm::cl::opt<bool> clCheckLinalgVectorization(
    "iree-llvmcpu-check-linalg-vectorization",
    llvm::cl::desc(
        "Runs the pass to check if all the Linalg ops are vectorized"),
    llvm::cl::init(false), llvm::cl::Hidden);

static llvm::cl::opt<bool> clEnableVectorContractCustomKernels(
    "iree-llvmcpu-enable-vector-contract-custom-kernels",
    llvm::cl::desc("Enables vector contract custom kernels for "
                   "LLVMCPUMmt4dVectorLowering pass."),
    llvm::cl::init(false), llvm::cl::Hidden);

static llvm::cl::opt<bool> clEnableMapStoreVectorization(
    "iree-llvmcpu-enable-map-store-vectorization",
    llvm::cl::desc(
        "Vectorize iree_linalg_ext.map_store ops whose tensor or memref "
        "inputs fit in fixed-size vectors, or in a scalable innermost vector "
        "size given the target's vscale range (with a masked read for partial "
        "tiles), and decompose them into vector stores or scatters after "
        "bufferization."),
    llvm::cl::init(false), llvm::cl::Hidden);

static llvm::cl::opt<bool> clPatchFuncOps(
    "iree-llvmcpu-debug-patch-func-ops",
    llvm::cl::desc(
        "Perform the patches on func ops for debugging purpose. It should be "
        "used with `--iree-codegen-debug-patched-func-ops-file-name`."),
    llvm::cl::init(false), llvm::cl::Hidden);

/// Decomposes the vectorized map_store ops after bufferization, when map_store
/// vectorization is enabled.
static void addCPUMapStoreDecompositionPasses(OpPassManager &funcPassManager) {
  if (!clEnableMapStoreVectorization) {
    return;
  }
  funcPassManager.addPass(IREE::LinalgExt::createDecomposeMapStorePass());
  // The decomposition reinterprets the base buffer of the output's
  // extract_strided_metadata. Resolve that on HAL bindings to a zero-offset
  // base subspan before any canonicalizer runs: canonicalization would fold
  // the base buffer back to the binding, whose pointer already includes the
  // byte offset, and the offset would be applied twice.
  // The pass runs with its default `allowUnresolved=false` on purpose: any
  // strided metadata it cannot resolve here must fail the compilation loudly,
  // since a later canonicalizer would otherwise silently reintroduce the
  // double-counted offset.
  funcPassManager.addPass(createIREEExpandStridedMetadataPass());
}

static void
addTileAndDistributePasses(OpPassManager &funcPassManager,
                           const LLVMCPUPipelineOptions &pipelineOpt) {
  if (pipelineOpt.cpuOpts.disableDistribution) {
    return;
  }
  funcPassManager.addPass(
      createTileAndDistributeToWorkgroupsUsingForallOpPass());
  funcPassManager.addPass(createLLVMCPUDecomposeGroupMmt4DPass());
  funcPassManager.addPass(createBufferizeDispatchTensorLoadStorePass());
  funcPassManager.addPass(createCombineResultLayoutTransformationPass());
  funcPassManager.addPass(createConfigTrackingCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());
  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
}

//===---------------------------------------------------------------------===//
// Codegen pipelines.
//===---------------------------------------------------------------------===//

void buildLLVMCPUVectorLoweringPipeline(
    OpPassManager &funcPassManager,
    const LLVMCPUVectorLoweringPassOptions &options) {
  funcPassManager.addPass(createDropVectorUnitDimsPass());
  // Wrap reshape ops around `inner_tiled` in `HoistableConversionOp` pairs
  // so they can hoist/cancel out of K-reduction loops; otherwise they
  // remain bridges between the loop's iter args and the inner_tiled's
  // accumulator, and the per-intrinsic conversion pairs that
  // `LLVMCPUVirtualVectorLoweringPass` emits below fail to hoist (no
  // direct iter_arg match) and fall back to inlining-in-place.
  funcPassManager.addPass(createHoistInnerTiledAccReshapesPass());
  funcPassManager.addPass(createLLVMCPUVirtualVectorLoweringPass(
      LLVMCPUVirtualVectorLoweringPassOptions{
          options.splitVectorTransfersTo, options.enableArmI8mm,
          options.skipIntermediateRoundings}));

  // Make sure we remove redundant vector ops (e.g., vector transposes) before
  // we lower them and can't be optimized away anymore.
  funcPassManager.addPass(createCanonicalizerPass());

  VectorTransferLoweringPassOptions transferLoweringOptions{};
  if (!options.enableArmSME) {
    // The ArmSME dialect has its own (more specific) lowerings for scalable
    // vectors that occur later in the pipeline, so only enable the general
    // lowerings if SME is not available.
    transferLoweringOptions.enableScalableLowerings = true;
  }
  funcPassManager.addPass(
      createVectorTransferLoweringPass(transferLoweringOptions));
  funcPassManager.addPass(createLLVMCPUVectorTransposeLoweringPass(
      LLVMCPUVectorTransposeLoweringPassOptions{
          options.lowerVectorTransposeToAVX2}));

  // Potentially removes shape_cast and broadcast on unit dims before shape_cast
  // lowering.
  funcPassManager.addPass(createCanonicalizerPass());

  // 'vector.shape_cast' are very expensive operations that are even generated
  // by some of the lowerings above (e.g., transpose lowering). There are
  // chances to cancel them out if they are not lowered too early so we lower
  // them at the very end of the pass.
  funcPassManager.addPass(createLLVMCPUVectorShapeCastLoweringPass());
}

void addCPUBufferOpsTileAndVectorizePipeline(
    OpPassManager &funcPassManager, const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);

  // Skip tiling reduction loops because this is expected to apply on copy ops
  // only.
  funcPassManager.addPass(createLLVMCPUTilePass(
      IREE::CPU::TilingLevel::VectorCommonParallelTiles, /*skipRootOp=*/false));
  funcPassManager.addPass(createLLVMCPUPeelPass());
  {
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    options.vectorizeMapStore = clEnableMapStoreVectorization;
    options.vectorizeDynamicMapStore = clEnableMapStoreVectorization;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    if (clFailOnLargeVector) {
      funcPassManager.addPass(createLLVMCPUVerifyVectorSizeLegalityPass());
    }
  }
  // The ops are already bufferized here.
  addCPUMapStoreDecompositionPasses(funcPassManager);

  // Run IREE specific passes before vector lowering expert.
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  {
    LLVMCPUVectorLoweringPassOptions options;
    options.lowerVectorTransposeToAVX2 = pipelineOpt.lowerToAVX2;
    options.splitVectorTransfersTo = "linalg-copy";
    options.enableArmI8mm = pipelineOpt.enableAArch64I8mm;
    options.enableArmSME = pipelineOpt.enableAArch64SME;
    options.skipIntermediateRoundings =
        pipelineOpt.cpuOpts.skipIntermediateRoundings;
    buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
  }
}

void addMultiTilingExpertPassPipeline(
    OpPassManager &funcPassManager,
    IREE::Codegen::LoweringConfigAttrInterface loweringConfig,
    const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);
  for (int i : IREE::CPU::getTilingLevelsAsInts()) {
    if (!loweringConfig.hasTilingLevel(i)) {
      continue;
    }
    auto level = static_cast<IREE::CPU::TilingLevel>(i);
    switch (level) {
    case IREE::CPU::TilingLevel::CacheParallelTiles:
    case IREE::CPU::TilingLevel::VectorCommonParallelTiles:
      funcPassManager.addPass(
          createLLVMCPUTileAndFuseProducerConsumerPass(level));
      break;
    case IREE::CPU::TilingLevel::CacheReductionTiles:
      funcPassManager.addPass(
          createLLVMCPUTileRootAndFuseInputOperandsPass(level));
      break;
    case IREE::CPU::TilingLevel::VectorReductionTiles:
      // Run SplitReductionPass before the final reduction Fuse pass, because
      // SplitReductionPass takes care of banked-tiling.
      funcPassManager.addPass(createLLVMCPUSplitReductionPass(
          pipelineOpt.cpuOpts.reassociateFpReductions));
      funcPassManager.addPass(
          createLLVMCPUTileRootAndFuseInputOperandsPass(level));
      // Tile all the reduction ops for target vector sizes, which ensures
      // that all the dimensions are tiled in all the reduction ops. The root
      // op is already tiled, so it is skipped in the pass.
      funcPassManager.addPass(createLLVMCPUTilePass(
          static_cast<IREE::CPU::TilingLevel>(i), /*skipRootOp=*/true));
      break;
    case IREE::CPU::TilingLevel::VectorInnerParallelTiles:
    case IREE::CPU::TilingLevel::DistributionTiles:
    case IREE::CPU::TilingLevel::MaxNumTileLevels:
    case IREE::CPU::TilingLevel::InvalidLevel:
      continue;
    };
    funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
    funcPassManager.addPass(createConcretizePadResultShapePass());
  }

  // `VectorInnerParallelTiles` level models the tiling and fusion for the
  // dimensions that are not captured in root op. I.e., root op may not have the
  // config for the level. Thus, we use the last operation that has the tiling
  // level as anchor.
  funcPassManager.addPass(createLLVMCPUTileLastOpAndFuseProducerConsumerPass(
      IREE::CPU::TilingLevel::VectorInnerParallelTiles));
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());

  funcPassManager.addPass(createForallToForPass());
  if (pipelineOpt.enablePeeling) {
    funcPassManager.addPass(createLLVMCPUPeelPass());
  }

  if (pipelineOpt.enableAArch64SME) {
    funcPassManager.addPass(createLLVMCPU2DScalableTo1DScalablePass());
  }

  {
    funcPassManager.addPass(createTensorToVectorVectorizePadPass());
    if (pipelineOpt.decomposePackUnPackOps) {
      funcPassManager.addPass(createDecomposePackUnPackOpsPass());
      funcPassManager.addPass(createConfigTrackingCanonicalizerPass());
      funcPassManager.addPass(createCSEPass());
    }
    funcPassManager.addPass(createLLVMCPUTileToVectorSizePass());

    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    options.vectorizeToTransferGather =
        pipelineOpt.cpuOpts.enableTransferGather;
    options.vectorizeMapStore = clEnableMapStoreVectorization;
    options.vectorizeDynamicMapStore = clEnableMapStoreVectorization;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    if (clFailOnLargeVector) {
      funcPassManager.addPass(createLLVMCPUVerifyVectorSizeLegalityPass());
    }
  }

  addCPUBufferizePasses(funcPassManager);
  addCPUMapStoreDecompositionPasses(funcPassManager);

  // Run IREE specific passes before vector lowering expert.
  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  {
    LLVMCPUVectorLoweringPassOptions options;
    options.lowerVectorTransposeToAVX2 = pipelineOpt.lowerToAVX2;
    options.splitVectorTransfersTo = "linalg-copy";
    options.enableArmI8mm = pipelineOpt.enableAArch64I8mm;
    options.enableArmSME = pipelineOpt.enableAArch64SME;
    options.skipIntermediateRoundings =
        pipelineOpt.cpuOpts.skipIntermediateRoundings;
    buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
  }
}

void addConvTileAndDecomposeExpertPassPipeline(
    OpPassManager &funcPassManager, const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);

  funcPassManager.addPass(createLLVMCPUTileAndFuseProducerConsumerPass(
      IREE::CPU::TilingLevel::VectorCommonParallelTiles));
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());

  funcPassManager.addPass(createLLVMCPUTileRootAndFuseInputOperandsPass(
      IREE::CPU::TilingLevel::VectorReductionTiles));
  funcPassManager.addPass(createDecomposeConvolutionToLowerDimOpsPass());
  funcPassManager.addPass(createFuseTensorPadWithConsumerPass());
  funcPassManager.addPass(createConcretizePadResultShapePass());

  // Convert forall to for before vectorization preparation.
  funcPassManager.addPass(iree_compiler::createForallToForPass());

  if (pipelineOpt.enablePeeling) {
    funcPassManager.addPass(createLLVMCPUPeelPass());
  }

  {
    funcPassManager.addPass(createTensorToVectorVectorizePadPass());
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    options.vectorizeToTransferGather =
        pipelineOpt.cpuOpts.enableTransferGather;
    options.vectorizeMapStore = clEnableMapStoreVectorization;
    options.vectorizeDynamicMapStore = clEnableMapStoreVectorization;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    if (clFailOnLargeVector) {
      funcPassManager.addPass(createLLVMCPUVerifyVectorSizeLegalityPass());
    }
  }

  // Eliminate redundant transfer_read/write to avoid stack allocations.
  funcPassManager.addPass(createOptimizeVectorTransferPass(
      OptimizeVectorTransferPassOptions{/*flatten=*/true}));

  addCPUBufferizePasses(funcPassManager);
  addCPUMapStoreDecompositionPasses(funcPassManager);

  // Run IREE specific passes before vector lowering expert.
  funcPassManager.addPass(createPropagateDispatchSizeBoundsPass());
  funcPassManager.addPass(createRemoveSingleIterationLoopPass());

  {
    LLVMCPUVectorLoweringPassOptions options;
    options.lowerVectorTransposeToAVX2 = pipelineOpt.lowerToAVX2;
    options.splitVectorTransfersTo = "shuffle";
    options.enableArmI8mm = pipelineOpt.enableAArch64I8mm;
    options.enableArmSME = pipelineOpt.enableAArch64SME;
    options.skipIntermediateRoundings =
        pipelineOpt.cpuOpts.skipIntermediateRoundings;
    buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
  }
}

void addMmt4dTilingExpertPassPipeline(
    OpPassManager &funcPassManager, const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);

  funcPassManager.addPass(createLLVMCPUTileAndFuseProducerConsumerPass(
      IREE::CPU::TilingLevel::VectorCommonParallelTiles));
  // Peel the vector tiles before the ukernel lowering, so that the full tiles
  // have static sizes.
  if (pipelineOpt.enablePeeling) {
    funcPassManager.addPass(iree_compiler::createForallToForPass());
    funcPassManager.addPass(createLLVMCPUPeelPass());
  }
  // The below two passes are nop if the "mmt4d" is explicitly excluded in the
  // ukernels attribute.
  funcPassManager.addPass(createCPUPrepareUkernelsPass());
  funcPassManager.addPass(createCPULowerToUKernelsPass(
      pipelineOpt.cpuOpts.skipIntermediateRoundings));
  // Rewrite `inner_tiled` ops carrying an `iree_codegen.ukernel` descriptor
  // to `iree_codegen.ukernel.generic` calls (set earlier by `selectUKernel`
  // in `KernelDispatch`, gated by `--iree-llvmcpu-enable-llvm-ukernels`).
  // Must run after the parallel-tile pass above so the inner_tiled has its
  // M/N outer extents tiled to single tiles, and before bufferization since
  // the rewrite happens on tensors (the eventual `ukernel.generic` -> func
  // call lowering happens after bufferize). A nop when no op carries the
  // descriptor, so safe to leave in the default pipeline.
  funcPassManager.addPass(createLowerBitcodeUKernelsPass());
  funcPassManager.addPass(createLLVMCPUTileRootAndFuseInputOperandsPass(
      IREE::CPU::TilingLevel::VectorReductionTiles));
  // `VectorInnerParallelTiles` level models the tiling and fusion for the
  // dimensions that are not captured in root op. I.e., root op may not have the
  // config for the level. Thus, we use the last operation that has the tiling
  // level as anchor.
  funcPassManager.addPass(createLLVMCPUTileLastOpAndFuseProducerConsumerPass(
      IREE::CPU::TilingLevel::VectorInnerParallelTiles));
  funcPassManager.addPass(iree_compiler::createForallToForPass());
  funcPassManager.addPass(createLLVMCPUTileToVectorSizePass());

  {
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    options.vectorizeToTransferGather =
        pipelineOpt.cpuOpts.enableTransferGather;
    options.vectorizeMapStore = clEnableMapStoreVectorization;
    options.vectorizeDynamicMapStore = clEnableMapStoreVectorization;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    if (clFailOnLargeVector) {
      funcPassManager.addPass(createLLVMCPUVerifyVectorSizeLegalityPass());
    }
  }

  funcPassManager.addPass(createCanonicalizerPass());
  funcPassManager.addPass(createCSEPass());

  addCPUBufferizePasses(funcPassManager);
  addCPUMapStoreDecompositionPasses(funcPassManager);

  // Vector lowering of Mmt4d.
  funcPassManager.addPass(createLLVMCPUMmt4dVectorLoweringPass(
      LLVMCPUMmt4dVectorLoweringPassOptions{
          clEnableVectorContractCustomKernels}));

  // Generic vector lowering.
  LLVMCPUVectorLoweringPassOptions options;
  options.lowerVectorTransposeToAVX2 = pipelineOpt.lowerToAVX2;
  options.splitVectorTransfersTo = "linalg-copy";
  options.enableArmI8mm = pipelineOpt.enableAArch64I8mm;
  options.enableArmSME = pipelineOpt.enableAArch64SME;
  options.skipIntermediateRoundings =
      pipelineOpt.cpuOpts.skipIntermediateRoundings;
  buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
}

void addCPUDataTilingPipeline(OpPassManager &funcPassManager,
                              const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);

  // The below two passes are nop if pack/unpack is not specified in ukernels
  // attribute. By default, they are disabled.
  funcPassManager.addPass(createCPUPrepareUkernelsPass());
  funcPassManager.addPass(createCPULowerToUKernelsPass(
      pipelineOpt.cpuOpts.skipIntermediateRoundings));

  funcPassManager.addPass(createLLVMCPUTilePass(
      IREE::CPU::TilingLevel::VectorCommonParallelTiles, /*skipRootOp=*/false));
  if (pipelineOpt.decomposePackUnPackOps) {
    funcPassManager.addPass(createDecomposePackUnPackOpsPass());
  }

  {
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    options.vectorizeToTransferGather =
        pipelineOpt.cpuOpts.enableTransferGather;
    options.vectorizeMapStore = clEnableMapStoreVectorization;
    options.vectorizeDynamicMapStore = clEnableMapStoreVectorization;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    if (clFailOnLargeVector) {
      funcPassManager.addPass(createLLVMCPUVerifyVectorSizeLegalityPass());
    }
  }

  addCPUBufferizePasses(funcPassManager);
  addCPUMapStoreDecompositionPasses(funcPassManager);

  {
    LLVMCPUVectorLoweringPassOptions options;
    options.lowerVectorTransposeToAVX2 = pipelineOpt.lowerToAVX2;
    options.splitVectorTransfersTo = "linalg-copy";
    options.enableArmI8mm = pipelineOpt.enableAArch64I8mm;
    options.enableArmSME = pipelineOpt.enableAArch64SME;
    options.skipIntermediateRoundings =
        pipelineOpt.cpuOpts.skipIntermediateRoundings;
    buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
  }
}

void addCPULinalgExtTileAndVectorizePipeline(
    OpPassManager &funcPassManager, const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);
  funcPassManager.addPass(createLLVMCPUTileAndFuseProducerConsumerPass(
      IREE::CPU::TilingLevel::VectorCommonParallelTiles));
  funcPassManager.addPass(createLLVMCPUTileRootAndFuseInputOperandsPass(
      IREE::CPU::TilingLevel::VectorReductionTiles));
  funcPassManager.addPass(
      IREE::LinalgExt::createDecomposeWinogradTransformPass());
  funcPassManager.addPass(IREE::LinalgExt::createDecomposeAttentionPass());
  funcPassManager.addPass(iree_compiler::createForallToForPass());

  {
    GenericVectorizationPassOptions options;
    options.useConfiguredVectorSizes = pipelineOpt.useConfiguredVectorSizes;
    options.enableVectorMasking = pipelineOpt.enableVectorMasking;
    options.vectorizeToTransferGather =
        pipelineOpt.cpuOpts.enableTransferGather;
    options.vectorizeMapStore = clEnableMapStoreVectorization;
    options.vectorizeDynamicMapStore = clEnableMapStoreVectorization;
    funcPassManager.addPass(createGenericVectorizationPass(options));
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    funcPassManager.addPass(createOptimizeTensorInsertExtractSlicesPass());
    funcPassManager.addPass(createCanonicalizerPass());
    funcPassManager.addPass(createCSEPass());
    if (clFailOnLargeVector) {
      funcPassManager.addPass(createLLVMCPUVerifyVectorSizeLegalityPass());
    }
  }

  addCPUBufferizePasses(funcPassManager);
  addCPUMapStoreDecompositionPasses(funcPassManager);

  {
    LLVMCPUVectorLoweringPassOptions options;
    options.lowerVectorTransposeToAVX2 = pipelineOpt.lowerToAVX2;
    options.splitVectorTransfersTo = "linalg-copy";
    options.enableArmI8mm = pipelineOpt.enableAArch64I8mm;
    options.enableArmSME = pipelineOpt.enableAArch64SME;
    options.skipIntermediateRoundings =
        pipelineOpt.cpuOpts.skipIntermediateRoundings;
    buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
  }
}

void addCPUDefaultPassPipeline(OpPassManager &funcPassManager,
                               const LLVMCPUPipelineOptions &pipelineOpt) {
  addTileAndDistributePasses(funcPassManager, pipelineOpt);
  funcPassManager.addPass(createLLVMCPUTileLastOpAndFuseProducerConsumerPass(
      IREE::CPU::TilingLevel::VectorCommonParallelTiles));
  addCPUBufferizePasses(funcPassManager);
  addCPUMapStoreDecompositionPasses(funcPassManager);
}

static void addLowerToLLVMPasses(OpPassManager &modulePassManager,
                                 const LLVMCPUPipelineOptions &pipelineOpts) {
  const CPUCodegenOptions &cpuOpts = pipelineOpts.cpuOpts;
  // TODO: Remove the following pass and plumb support for #hal.descriptor_type
  // memory space through the stack.
  FunctionLikeNest(modulePassManager)
      .addPass(createEraseHALDescriptorTypeFromMemRefPass);

  // Lower `ukernel.*` ops to function calls
  modulePassManager.addPass(createLowerUKernelOpsToCallsPass());

  FunctionLikeNest(modulePassManager)
      // LinalgExt -> SCF
      .addPass(IREE::LinalgExt::createLinalgExtToLoopsPass)
      // Linalg -> SCF
      .addPass(createMemrefCopyToLinalgPass)
      .addPredicatedPass(clCheckLinalgVectorization,
                         createLLVMCPUEmitVectorizationRemarksPass)
      .addPass(createConvertLinalgToLoopsPass)
      .addPass(createConvertBf16ArithToF32Pass)
      .addPass([&]() {
        // Convert bf16 buffers to i16, unless the target has native bf16
        // converts. LLVM IR supports fp8 types natively, so we don't need
        // to convert them here.
        return createConvertUnsupportedFloatToIntBuffersPass(
            ConvertUnsupportedFloatToIntBuffersPassOptions{
                /*includeBf16=*/!pipelineOpts.enableNativeBf16Converts,
                /*includeF8E5M2=*/false,
                /*includeF8E4M3FN=*/false,
                /*includeF8E5M2FNUZ=*/false,
                /*includeF8E4M3FNUZ=*/false,
                /*includeF8E8M0FNU=*/false,
            });
      })
      .addPass(createCanonicalizerPass)
      .addPass(createCSEPass);

  // Handled tensor-type constants.
  modulePassManager.addPass(createIREEBufferizeConstantsPass());

  FunctionLikeNest(modulePassManager)
      .addPass(createFoldTensorExtractOpPass)
      // Handle complex operation conversion.
      .addPass(createConvertComplexToStandardPass)
      // Math dialect ops rewrites, approximations, casts.
      .addPass(createMathTransformPass)
      .addPass(createHoistStaticallyBoundAllocationsPass)
      // Use `arith.minf/maxf` instead of `arith.minimumf/maximumf`.
      .addPredicatedPass(cpuOpts.useFastMinMaxOps,
                         createReplaceSlowMinMaxOpsPass);

  if (pipelineOpts.enableAArch64SME) {
    modulePassManager.addPass(mlir::arm_sme::createVectorLegalizationPass());
    FunctionLikeNest(modulePassManager)
        .addPredicatedPass(
            isArmStreamingForced(),
            [] {
              // 1. Enable Armv9-A streaming mode without ZA (i.e., SSVE) for
              // dispatch regions that contain scalable vectors when forced via
              // the --iree-llvmcpu-force-arm-streaming flag.
              return mlir::arm_sme::createEnableArmStreamingPass(
                  mlir::arm_sme::ArmStreamingMode::StreamingLocally,
                  mlir::arm_sme::ArmZaMode::Disabled,
                  /*ifRequiredByOps=*/false,
                  /*ifContainsScalableVectors=*/true);
            })
        .addPass(createCanonicalizerPass)
        .addPass(createCSEPass)
        .addPass(mlir::createArithToArmSMEConversionPass)
        .addPass(mlir::createConvertVectorToArmSMEPass)
        .addPass([] {
          // 2. Enable ZA for dispatch regions that contain ArmSME ops (which
          // all make use of the ZA state).
          return mlir::arm_sme::createEnableArmStreamingPass(
              mlir::arm_sme::ArmStreamingMode::StreamingLocally,
              mlir::arm_sme::ArmZaMode::NewZA,
              /*ifRequiredByOps=*/true);
        })
        .addPass(mlir::createConvertArmSMEToSCFPass);
  }

  VectorTransferLoweringPassOptions transferLoweringOptions;
  if (!pipelineOpts.enableAArch64SME) {
    // The ArmSME dialect has its own (more specific) lowerings for scalable
    // vectors that occur later in the pipeline, so only enable the general
    // lowerings if SME is not available.
    transferLoweringOptions.enableScalableLowerings = true;
  }

  FunctionLikeNest(modulePassManager)
      // All structural buffer manipulations must conclude before this point.

      // The subview folding doesn't like potentially-out-of-bounds
      // vector.transfer_read and vector.transfer_write, lower them to loads and
      // stores here.
      .addPass([&]() {
        return createVectorTransferLoweringPass(transferLoweringOptions);
      })
      .addPass(memref::createFoldMemRefAliasOpsPass)
      .addPass(createIREEExpandStridedMetadataPass)
      .addPass(createCleanupBufferAllocViewPass)
      .addPass(createLLVMCPUAssignWorkgroupLocalMemoryPass)
      // Checking stack allocation before converting to CF dialect is easier.
      .addPass([&]() {
        return createLLVMCPUCheckIRBeforeLLVMConversionPass(
            LLVMCPUCheckIRBeforeLLVMConversionPassOptions{
                cpuOpts.failOnOutOfBoundsStackAllocation});
      })
      // SCF -> CF
      .addPass(createSCFToControlFlowPass)
      .addPass(createCanonicalizerPass)
      .addPass(createCSEPass)
      // (HAL, IREE, Linalg, CF) -> LLVM
      .addPass(memref::createFoldMemRefAliasOpsPass)
      .addPass(createIREEAffineExpandIndexOpsPass)
      .addPass([&]() {
        arith::ArithExpandOpsPassOptions options;
        // Keep bf16 extf/truncf intact when the target lowers them to native
        // conversion instructions.
        options.includeBf16 = !pipelineOpts.enableNativeBf16Converts;
        options.includeF8E8M0 = true;
        return arith::createArithExpandOpsPass(options);
      })
      .addPass(createConvertUnsupportedFloatArithPass)
      .addPass(createEmulateNarrowTypePass)
      .addPass(createCanonicalizerPass)
      .addPass(createCSEPass)
      .addPredicatedPass(cpuOpts.instrumentMemoryAccesses,
                         createInstrumentMemoryAccessesPass);

  if (pipelineOpts.enableAArch64SME) {
    FunctionLikeNest(modulePassManager).addPass([&] {
      return createConvertArmSMEToLLVMPass();
    });
  }
  modulePassManager.addPass(
      createConvertToLLVMPass(cpuOpts.reassociateFpReductions));
  modulePassManager.addPass(createReconcileUnrealizedCastsPass());

  // We rely on MLIR symbol visibility being correct after this point and need
  // to mirror the LLVM linkage that was assigned during conversion.
  modulePassManager.addPass(createLLVMCPUSynchronizeSymbolVisibilityPass());

  modulePassManager.addPass(createCanonicalizerPass());
  modulePassManager.addPass(createCSEPass());
  modulePassManager.addNestedPass<LLVM::LLVMFuncOp>(
      createAddFastMathFlagsPass());
}

void buildLLVMCPUCodegenConfigurationPassPipelineImpl(
    OpPassManager &modulePassManager, const CPUCodegenOptions &cpuOpts) {
  {
    FunctionLikeNest funcPassManager(modulePassManager);
    addCommonTargetExecutablePreprocessingPasses(funcPassManager,
                                                 cpuOpts.useSoftmaxInterFusion);
  }
  modulePassManager.addPass(createMaterializeTuningSpecsPass(
      MaterializeTuningSpecsPassOptions{cpuOpts.tuningSpecPath}));
  modulePassManager.addPass(createMaterializeUserConfigsPass());
  FunctionLikeNest(modulePassManager)
      .addPass(createMaterializeDeviceEncodingPass)
      .addPass(createCPUPropagateDataLayoutPass)
      .addPass(createRematerializeParallelOpsPass)
      .addPass(createInsertBatchDimForBatchlessConvPass)
      // TODO(#13888): This(createExpandF16OpToF32Pass()) pass is being added
      // way to late and should instead be be done during lowering to LLVM.
      .addPass(createExpandF16OpToF32Pass)
      .addPass(createConvertAccGEMMToGEMMPass)
      // TODO: Remove the following pass the plumb support for
      // #hal.descriptor_type memory space through the stack.
      .addPass(createEraseHALDescriptorTypeFromMemRefPass)
      // Fold reshape-containing relayout chains (`pack` -> `expand_shape` ->
      // `transpose`) emitted by encoding materialization for non-row-major
      // swizzles into a single `iree_linalg_ext.map_store`, before the
      // dispatch is tiled. This mirrors the GPU configuration pipeline.
      // Without it, the intervening `tensor.expand_shape` (not a
      // `TilingInterface` op) blocks producer fusion and leaves an untiled,
      // whole-tensor `pack` intermediate whose dynamic `tensor.empty`
      // bufferizes to a bogus unbounded allocation (iree-org/iree#24483);
      // `map_store` is a scatter with no intermediate buffer. The
      // `DispatchReshape` scope restricts this to reshape-containing chains so
      // plain `pack` encodings (which tile fine) are left untouched.
      .addPass(createBufferizeDispatchTensorLoadStorePass)
      .addPass([] {
        CombineResultLayoutTransformationPassOptions options;
        options.scope =
            IREE::Codegen::RelayoutCombinationScope::DispatchReshape;
        return createCombineResultLayoutTransformationPass(options);
      });
  modulePassManager.addPass(createLLVMCPUSelectLoweringStrategyPass());
  LLVM_DEBUG({
    llvm::dbgs() << "LLVMCPU codegen configuration pass pipeline:\n";
    modulePassManager.printAsTextualPipeline(llvm::dbgs());
    llvm::dbgs() << "\n";
  });
}

void buildLLVMCPUCodegenConfigurationPassPipeline(
    OpPassManager &modulePassManager, const CPUCodegenOptions &cpuOpts) {
  buildLLVMCPUCodegenConfigurationPassPipelineImpl(modulePassManager, cpuOpts);
}

void buildLLVMCPUCodegenPassPipeline(OpPassManager &modulePassManager,
                                     const LLVMCPUPipelineOptions &pipelineOpts,
                                     bool includeLLVMLowering) {
  modulePassManager.addPass(createLowerExecutableUsingTransformDialectPass());
  FunctionLikeNest(modulePassManager)
      .addPass([&]() {
        return createLLVMCPULowerExecutableTargetPass(
            LLVMCPULowerExecutableTargetPassOptions{pipelineOpts.cpuOpts});
      })
      .addPass(createVerifyWorkgroupDistributionPass);
  if (clPatchFuncOps) {
    modulePassManager.addPass(createPatchFuncOpsPass());
  }
  modulePassManager.addPass(createReconcileTranslationInfoPass());
  modulePassManager.addPass(createResolveWorkgroupCountHintsPass());

  modulePassManager.addPass(createIREELowerAffinePass());
  modulePassManager.addPass(IREE::Util::createDropCompilerHintsPass());

  if (includeLLVMLowering) {
    addLowerToLLVMPasses(modulePassManager, pipelineOpts);
  }
  LLVM_DEBUG({
    llvm::dbgs() << "LLVMCPU codegen pass pipeline:\n";
    modulePassManager.printAsTextualPipeline(llvm::dbgs());
    llvm::dbgs() << "\n";
  });
}

// NOTE: this runs on the top-level program module containing all
// hal.executable ops.
void buildLLVMCPULinkingPassPipeline(OpPassManager &modulePassManager,
                                     std::optional<std::string> target) {
  // Link together executables. This may produce some IR duplication.
  LLVMCPULinkExecutablesPassOptions linkOptions;
  linkOptions.target = target.value_or("");
  modulePassManager.addPass(createLLVMCPULinkExecutablesPass(linkOptions));

  // Cleanup IR duplication.
  modulePassManager.addNestedPass<IREE::HAL::ExecutableOp>(
      mlir::createCanonicalizerPass());

  // Assign final executable constant and import ordinals.
  auto &variantPassManager = modulePassManager.nest<IREE::HAL::ExecutableOp>()
                                 .nest<IREE::HAL::ExecutableVariantOp>();
  variantPassManager.addPass(createLLVMCPUAssignConstantOrdinalsPass());
  variantPassManager.addPass(createLLVMCPUAssignImportOrdinalsPass());
}

//===---------------------------------------------------------------------===//
// Register LLVMCPU Passes
//===---------------------------------------------------------------------===//

template <typename PipelineOptionsT>
static CPUCodegenOptions
getCPUCodegenOptionsForTextualPipeline(const PipelineOptionsT &options) {
  CPUCodegenOptions cpuOpts = CPUCodegenOptions::FromFlags::get();
  if (options.optLevel.hasValue()) {
    cpuOpts.setWithOptLevel(options.optLevel);
  }
  return cpuOpts;
}

/// CPU pipeline builder callback. Dispatches CPU::PipelineAttr to the
/// appropriate pass pipeline construction function.
static LogicalResult buildCPUPipeline(Attribute attr, OpPassManager &pm,
                                      const CodegenPipelineOptions *options) {
  auto pipelineAttr = cast<IREE::CPU::PipelineAttr>(attr);
  const auto *cpuOpts = dyn_cast_if_present<CPUCodegenPipelineOptions>(options);
  LLVMCPUPipelineOptions pipelineOpts;
  IREE::Codegen::LoweringConfigAttrInterface loweringConfig;
  if (cpuOpts) {
    pipelineOpts = cpuOpts->options;
    loweringConfig = cpuOpts->loweringConfig;
  }
  switch (pipelineAttr.getValue()) {
  case IREE::CPU::LoweringPipeline::Default:
    addCPUDefaultPassPipeline(pm, pipelineOpts);
    return success();
  case IREE::CPU::LoweringPipeline::BufferOpsTileAndVectorize:
    addCPUBufferOpsTileAndVectorizePipeline(pm, pipelineOpts);
    return success();
  case IREE::CPU::LoweringPipeline::DoubleTilingExpert:
    if (!loweringConfig) {
      return failure();
    }
    addMultiTilingExpertPassPipeline(pm, loweringConfig, pipelineOpts);
    return success();
  case IREE::CPU::LoweringPipeline::ConvTileAndDecomposeExpert:
    addConvTileAndDecomposeExpertPassPipeline(pm, pipelineOpts);
    return success();
  case IREE::CPU::LoweringPipeline::Mmt4dTilingExpert:
    addMmt4dTilingExpertPassPipeline(pm, pipelineOpts);
    return success();
  case IREE::CPU::LoweringPipeline::DataTiling:
    addCPUDataTilingPipeline(pm, pipelineOpts);
    return success();
  case IREE::CPU::LoweringPipeline::LinalgExtTileAndVectorize:
    addCPULinalgExtTileAndVectorizePipeline(pm, pipelineOpts);
    return success();
  }
  return failure();
}

namespace {
#define GEN_PASS_REGISTRATION
#include "iree/compiler/Codegen/LLVMCPU/Passes.h.inc"
} // namespace

void registerCodegenLLVMCPUPasses() {
  // Register CPU pipeline callbacks for the PipelineAttrInterface external
  // model.
  IREE::CPU::registerCPUPipelineBuilder(buildCPUPipeline);

  // Generated.
  registerPasses();

  struct LLVMCPUConfigurationPipelineOptions final
      : PassPipelineOptions<LLVMCPUConfigurationPipelineOptions> {
    Option<llvm::OptimizationLevel> optLevel{
        *this, "opt-level",
        llvm::cl::desc(
            "Optimization level used to derive CPU codegen defaults."),
        llvm::cl::init(llvm::OptimizationLevel::O0)};
  };

  static PassPipelineRegistration<LLVMCPUConfigurationPipelineOptions>
      LLVMCPUConfigPipeline(
          "iree-codegen-llvmcpu-configuration-pipeline",
          "Runs the translation strategy configuration pipeline on Linalg for "
          "CPU",
          [](OpPassManager &modulePassManager,
             const LLVMCPUConfigurationPipelineOptions &options) {
            CPUCodegenOptions cpuOpts =
                getCPUCodegenOptionsForTextualPipeline(options);
            buildLLVMCPUCodegenConfigurationPassPipelineImpl(modulePassManager,
                                                             cpuOpts);
          });

  static PassPipelineRegistration<> LLVMCPUBufferizationPipeline(
      "iree-codegen-llvmcpu-bufferization-pipeline",
      "Runs the bufferization pipeline for CPU",
      [](OpPassManager &funcPassManager) {
        addCPUBufferizePasses(funcPassManager);
        addCPUMapStoreDecompositionPasses(funcPassManager);
      });

  static PassPipelineRegistration<> LLVMCPUVectorLoweringPipeline(
      "iree-codegen-llvmcpu-vector-lowering-pipeline",
      "Runs the translation strategy configuration pipeline on Linalg for CPU",
      [](OpPassManager &funcPassManager) {
        LLVMCPUVectorLoweringPassOptions options;
        options.splitVectorTransfersTo = "linalg-copy";
        buildLLVMCPUVectorLoweringPipeline(funcPassManager, options);
      });

  struct LLVMCPULoweringPipelineOptions
      : PassPipelineOptions<LLVMCPULoweringPipelineOptions> {
    Option<llvm::OptimizationLevel> optLevel{
        *this, "opt-level",
        llvm::cl::desc(
            "Optimization level used to derive CPU codegen defaults."),
        llvm::cl::init(llvm::OptimizationLevel::O0)};
    Option<bool> enableArmSME{
        *this, "enable-arm-sme",
        llvm::cl::desc("Enable the ArmSME lowering pipeline.")};
    Option<bool> enableNativeBf16Converts{
        *this, "enable-native-bf16-converts",
        llvm::cl::desc("Assume the target has hardware bf16 <-> f32 converts "
                       "and keep bf16 in the IR instead of emulating it."),
        llvm::cl::init(false)};
    Option<bool> includeLLVMLowering{
        *this, "include-llvm-lowering",
        llvm::cl::desc("Include the lowering to LLVM dialect."),
        llvm::cl::init(true)};
  };

  static PassPipelineRegistration<LLVMCPULoweringPipelineOptions>
      LLVMCPULoweringPipeline(
          "iree-codegen-llvmcpu-lowering-pipeline",
          "Runs the LLVMCPU lowering pipeline",
          [](OpPassManager &modulePassManager,
             LLVMCPULoweringPipelineOptions const &options) {
            LLVMCPUPipelineOptions pipelineOpts;
            pipelineOpts.cpuOpts =
                getCPUCodegenOptionsForTextualPipeline(options);
            pipelineOpts.enableAArch64SME = options.enableArmSME;
            pipelineOpts.enableNativeBf16Converts =
                options.enableNativeBf16Converts;
            buildLLVMCPUCodegenPassPipeline(modulePassManager, pipelineOpts,
                                            options.includeLLVMLowering);
          });

  static PassPipelineRegistration<> LLVMCPULinkingPipeline(
      "iree-codegen-llvmcpu-linking-pipeline",
      "Runs the LLVMCPU HAL executable linking pipeline",
      [](OpPassManager &modulePassManager) {
        buildLLVMCPULinkingPassPipeline(modulePassManager);
      });
}

} // namespace mlir::iree_compiler
