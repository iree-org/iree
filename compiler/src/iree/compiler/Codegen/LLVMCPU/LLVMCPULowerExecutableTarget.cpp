// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/LLVMCPU/Passes.h"
#include "iree/compiler/Codegen/LLVMCPU/Utils.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/CodegenOptions.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#define DEBUG_TYPE "kernel-dispatch"

using mlir::iree_compiler::IREE::Codegen::LoweringConfigAttrInterface;

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_LLVMCPULOWEREXECUTABLETARGETPASS
#include "iree/compiler/Codegen/LLVMCPU/Passes.h.inc"

namespace {
/// Lowers an hal.executable.variant operation to scalar/native-vector
/// code. Invokes different compilation pipeline to
/// - first lower to scalar/native-vector code
/// - then convert to LLVM dialect.
/// In due course this could be used to generate code for all backends.
class LLVMCPULowerExecutableTargetPass
    : public impl::LLVMCPULowerExecutableTargetPassBase<
          LLVMCPULowerExecutableTargetPass> {
public:
  using Base::Base;
  void getDependentDialects(DialectRegistry &registry) const override {
    // clang-format off
    registry.insert<IREE::HAL::HALDialect,
                    IREE::LinalgExt::IREELinalgExtDialect,
                    bufferization::BufferizationDialect,
                    linalg::LinalgDialect,
                    LLVM::LLVMDialect,
                    pdl::PDLDialect,
                    pdl_interp::PDLInterpDialect,
                    scf::SCFDialect,
                    tensor::TensorDialect,
                    transform::TransformDialect,
                    vector::VectorDialect>();
    // clang-format on
  }

  void runOnOperation() override;
};
} // namespace

/// Returns a new lowering config with distribution tile sizes set to zeros.
static IREE::CPU::LoweringConfigAttr
getConfigWithZeroDistributionTiles(IREE::CPU::LoweringConfigAttr config) {
  using TilingLevel = IREE::CPU::TilingLevel;
  MLIRContext *ctx = config.getContext();
  SmallVector<NamedAttribute> items;
  for (int i : IREE::CPU::getTilingLevelsAsInts()) {
    if (!config.hasTilingLevel(i)) {
      continue;
    }
    auto level = static_cast<TilingLevel>(i);
    if (level != TilingLevel::DistributionTiles) {

      items.emplace_back(IREE::CPU::getTilingLevelName(level),
                         config.getTilingLevelAttr(i));
      continue;
    }
    // Reset distribution tiles to zeros.
    SmallVector<int64_t> origSizes = config.getWorkgroupTileSizes();
    SmallVector<int64_t> zeroSizes(origSizes.size(), 0);
    auto newLevel = IREE::Codegen::LoweringConfigTilingLevelAttr::get(
        ctx, zeroSizes, /*interchange=*/{}, /*scalableFlags=*/{});
    items.emplace_back(IREE::CPU::getTilingLevelName(level), newLevel);
  }
  return IREE::CPU::LoweringConfigAttr::get(ctx, items);
}

static LoweringConfigAttrInterface
getRootLoweringConfig(FunctionOpInterface funcOp) {
  SmallVector<Operation *> computeOps = getComputeOps(funcOp);
  for (Operation *op : computeOps) {
    LoweringConfigAttrInterface loweringConfig = getLoweringConfig(op);
    if (loweringConfig && loweringConfig.hasWorkgroupTilingLevel()) {
      return loweringConfig;
    }
  }
  return nullptr;
}

/// Returns true if any op in `funcOp` has a CPU lowering config with a scalable
/// size at a vector tiling level. Each level is inspected on its own, because
/// the levels of a config may have different lengths.
static bool hasScalableVectorLoweringConfig(FunctionOpInterface funcOp) {
  using IREE::CPU::TilingLevel;
  WalkResult result = funcOp.walk([](Operation *op) {
    auto config = getLoweringConfig<IREE::CPU::LoweringConfigAttr>(op);
    if (!config) {
      return WalkResult::advance();
    }
    for (TilingLevel level : {TilingLevel::VectorCommonParallelTiles,
                              TilingLevel::VectorReductionTiles,
                              TilingLevel::VectorInnerParallelTiles}) {
      auto levelAttr =
          dyn_cast_if_present<IREE::Codegen::LoweringConfigTilingLevelAttr>(
              config.getTilingLevelAttr(llvm::to_underlying(level)));
      if (levelAttr && llvm::is_contained(levelAttr.getScalableFlags(), true)) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}

void LLVMCPULowerExecutableTargetPass::runOnOperation() {
  mlir::FunctionOpInterface funcOp = getOperation();
  auto target = IREE::HAL::ExecutableTargetAttr::lookup(funcOp);
  if (!target) {
    // Do nothing without target
    return;
  }
  DictionaryAttr targetConfig = target.getConfiguration();

  IREE::Codegen::TranslationInfoAttr translationInfo =
      getTranslationInfo(funcOp);
  if (!translationInfo) {
    return;
  }

  LLVMCPUPipelineOptions pipelineOpts;
  pipelineOpts.cpuOpts = cpuOptions.getValue();

  // If distribution is disabled, reset distribution tile sizes to zeros in the
  // lowering config so the IR reflects the actual behavior.
  if (pipelineOpts.cpuOpts.disableDistribution) {
    LDBG() << "Distribution is disabled, resetting distribution tile sizes to "
              "zeros in lowering configs.";
    funcOp.walk([&](Operation *op) {
      auto config = getLoweringConfig<IREE::CPU::LoweringConfigAttr>(op);
      if (config && config.hasWorkgroupTilingLevel()) {
        setLoweringConfig(op, getConfigWithZeroDistributionTiles(config));
      }
    });
  }

  // RISC-V infers vector sizes from the IR, which gives exact sizes for peeled
  // remainders. Inference cannot size an unpack whose inner tiles are not
  // constant (e.g., a fused unpack with a scalable `8 * vscale` inner tile), so
  // functions with scalable vector-level lowering configs use the configured
  // sizes instead.
  if (isX86(targetConfig) ||
      (isRISCV(targetConfig) && !(isScalableVectorizationEnabled() &&
                                  hasScalableVectorLoweringConfig(funcOp)))) {
    pipelineOpts.useConfiguredVectorSizes = false;
  }
  pipelineOpts.decomposePackUnPackOps =
      isOptEnabled(funcOp, getEnableDecompositionStr());
  pipelineOpts.lowerToAVX2 = hasAVX2Feature(targetConfig);
  pipelineOpts.enableVectorMasking =
      isX86(targetConfig) || isRISCV(targetConfig) ||
      (isAArch64(targetConfig) &&
       (hasAnySVEFeature(targetConfig) || hasSMEFeature(targetConfig)));
  // TODO(#16956): The decomposition of attention op leads to complex control
  // flow, which leads to non-trivial stack allocation. Enforcing masking for
  // targets that do not support native vector masking enables the
  // functionality, though the performance may be suboptimal.
  auto hasAttentionOp = [](FunctionOpInterface funcOp) {
    bool hasAttention = false;
    funcOp.walk([&](IREE::LinalgExt::OnlineAttentionOp) {
      hasAttention = true;
      return WalkResult::interrupt();
    });
    return hasAttention;
  };
  if (isAArch64(targetConfig) && hasAttentionOp(funcOp)) {
    pipelineOpts.enableVectorMasking = true;
  }

  // SME does not require classic (non-streaming) SVE: some targets
  // (e.g., Apple Silicon) implement SME without it.
  pipelineOpts.enableAArch64SME =
      isAArch64(targetConfig) && hasSMEFeature(targetConfig);
  pipelineOpts.enableAArch64I8mm =
      isAArch64(targetConfig) && hasI8mmFeature(targetConfig);
  pipelineOpts.enableNativeBf16Converts = isRISCV(targetConfig) &&
                                          hasZfbfminFeature(targetConfig) &&
                                          hasZvfbfminFeature(targetConfig);
  pipelineOpts.enablePeeling = isOptEnabled(funcOp, getEnableLoopPeelingStr());

  LoweringConfigAttrInterface loweringConfig = getRootLoweringConfig(funcOp);
  OpPassManager passManager(func::FuncOp::getOperationName());

  Attribute pipelineAttr = translationInfo.getPassPipeline();
  // No pipeline specified, nothing to do.
  if (isa<IREE::Codegen::NoPipelineAttr>(pipelineAttr)) {
    return;
  }

  auto pipelineIface =
      dyn_cast<IREE::Codegen::PipelineAttrInterface>(pipelineAttr);
  if (!pipelineIface) {
    // Not an interface implementor -- reject any remaining legacy pipeline.
    funcOp.emitOpError("Unsupported pipeline on CPU target.");
    return signalPassFailure();
  }

  CPUCodegenPipelineOptions cpuOpts(pipelineOpts, loweringConfig);
  if (failed(pipelineIface.buildPipeline(passManager, &cpuOpts))) {
    funcOp.emitOpError("failed to build pass pipeline");
    return signalPassFailure();
  }

  if (failed(runPipeline(passManager, funcOp))) {
    return signalPassFailure();
  }
}
} // namespace mlir::iree_compiler
