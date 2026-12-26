// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/LLVMCPU/KernelDispatch.h"

#include "iree/compiler/Codegen/Common/TileAndFuseUtils.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenEnums.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/Utils/Utils.h"
#include "iree/compiler/Codegen/Interfaces/PartitionableLoopsInterface.h"
#include "iree/compiler/Codegen/LLVMCPU/LLVMCPUSelectUKernels.h"
#include "iree/compiler/Codegen/LLVMCPU/TargetMLTransformInfo.h"
#include "iree/compiler/Codegen/LLVMCPU/Utils.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/LinalgOpInfo.h"
#include "iree/compiler/Codegen/Utils/SliceUtils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLForwardCompat.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/InterleavedRange.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/IndexingMapOpInterface.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <cstdint>
#include <numeric>
#include <optional>
#include <type_traits>

#define DEBUG_TYPE "kernel-dispatch"

namespace mlir::iree_compiler {

using CPUPipeline = IREE::CPU::LoweringPipeline;

/// Helper to build a TranslationInfoAttr with a CPU pipeline.
static IREE::Codegen::TranslationInfoAttr
getCPUTranslationInfo(MLIRContext *ctx, CPUPipeline pipeline,
                      DictionaryAttr pipelineConfig = {}) {
  return IREE::Codegen::TranslationInfoAttr::get(
      ctx, IREE::CPU::PipelineAttr::get(ctx, pipeline), SymbolRefAttr(),
      /*workgroupSize=*/{}, /*subgroupSize=*/0, pipelineConfig);
}

/// NOTE: None of these flags are supported in any form long term. This are
/// temporary hooks added for development purposes. They could be
/// changed/modified at any time.
/// TODO: Find a way to plumb this through to not rely on these flags.

static llvm::cl::opt<int> clNumberOfRuntimeThreads(
    "iree-llvmcpu-number-of-threads",
    llvm::cl::desc("number of threads that are used at runtime if codegen "
                   "thread distribution is enabled"),
    llvm::cl::init(8));

static llvm::cl::opt<int>
    clDefaultDistTileSize("iree-llvmcpu-distribution-size",
                          llvm::cl::desc("default distribution tile size"),
                          llvm::cl::init(64));

static llvm::cl::opt<int> clMatmulTileBytes(
    "iree-llvmcpu-matmul-tile-bytes",
    llvm::cl::desc(
        "default target distribution tile size for matrix operands of general "
        "matmuls, in bytes, when tuning is not used. Currently only used in "
        "data-tiled matmuls. Users are encouraged to look into "
        "tuning instead: iree.dev/reference/tuning. Otherwise, this value can "
        "be used for coarse tuning. Lower values can help use more threads, "
        "can improve codegen in fusions and can help fit into smaller caches. "
        "Larger values can help utilize larger caches. There is no universal "
        "rule linking the optimal value to the size of a particular cache. "
        "Even on one particular system, the ideal value will be sometimes "
        "smaller than L2 cache size, sometimes larger than L2 cache size, "
        "depending on the whole workload, with isolated large matmuls more "
        "likely to benefit from a larger value, which is why ultimately only "
        "tuning can find optimal values."),
    llvm::cl::init(256 * 1024));

static llvm::cl::opt<float> clMatmulTileUndercountWholeMatrix(
    "iree-llvmcpu-matmul-tile-undercount-whole-matrix",
    llvm::cl::desc(
        "It is worth going a little over the iree-llvmcpu-matmul-tile-bytes "
        "limit when that allows fitting a whole matrix in one tile, since this "
        "allows repeated traversals. This factor controls by how much we are "
        "willing to underaccount tile bytes for that purpose. For example, "
        "a value of 0.5 means that we would go as high as 2x the limit if that "
        "allowed fitting all matrix operands in one tile each."),
    llvm::cl::init(0.5f));

// When a matmul's M1/N1/K1 (or `inner_tiled` iteration) bound is dynamic, the
// distribution cost model prices it as this many elements. Mirrors the shape
// the bufferization/vectorization code generally assumes for unknown dims, so
// the picked workgroup tile stays reasonable when the real extent is unknown.
static constexpr int64_t kTypicalDynamicSize = 1024;

static llvm::cl::opt<bool> clDisableVectorPeeling(
    "iree-llvmcpu-disable-vector-peeling",
    llvm::cl::desc("Disable peeling as a pre-processing step for "
                   "vectorization (only relevant when using compiler "
                   "heuristics to select the strategy)."),
    llvm::cl::init(false));

static llvm::cl::opt<bool> clDisableArmSMETiling(
    "iree-llvmcpu-disable-arm-sme-tiling",
    llvm::cl::desc("Disables tiling for SME even if it is supported by the "
                   "target (i.e., when the +sme feature flag is present)"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> clEnableRiscvAggressiveDist(
    "iree-llvmcpu-riscv-aggressive-distribution",
    llvm::cl::desc(
        "Enable aggressive method for distribution tile size. "
        "It is only applied for linalg contraction ops now. "
        "If distConfig.minTileSizes[i] >= distConfig.maxTileSizes[i], "
        "set distConfig.maxTileSizes[i] to 2 * distConfig.minTileSizes[i]."),
    llvm::cl::init(false));

// Encodes the pre-processing strategy to be applied on a Linalg operation
// before vectorization.
enum class VectorPreProcStrategy {
  // Peel iterations from the vector dimensions so that they become multiple of
  // the vector length.
  Peeling,
  // Compute vector dimensions assuming vector masking support. Vector sizes may
  // be rounded up to the nearest power of two and out-of-bounds elements would
  // be masked-out.
  Masking,
  // Do not apply any vectorization pre-processing transformation.
  None
};

// Use this flag to override IREE's heuristics for selecting the pre-processing
// strategy.
static llvm::cl::opt<VectorPreProcStrategy> clPProcStrategy(
    "iree-llvmcpu-vector-pproc-strategy",
    llvm::cl::desc("Set the strategy for pre-processing Linalg operation "
                   "before vectorization:"),
    llvm::cl::values(
        clEnumValN(VectorPreProcStrategy::Peeling, "peel",
                   "Peel iterations from the vector dimensions so that they "
                   "become multiple of the vector length"),
        clEnumValN(
            VectorPreProcStrategy::Masking, "mask",
            " Compute vector dimensions assuming vector masking support. "
            "Vector sizes may be rounded up to the nearest power of two "
            "and out-of-bounds elements would be masked-out."),
        clEnumValN(
            VectorPreProcStrategy::None, "none",
            "Do not apply any vectorization pre-processing transformation.")));

// TODO(dcaballe): Move operator<< to DebugUtils.h.
static llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     const VectorPreProcStrategy &strategy) {
  switch (strategy) {
  case VectorPreProcStrategy::Peeling:
    os << "Peeling";
    break;
  case VectorPreProcStrategy::Masking:
    os << "Masking";
    break;
  case VectorPreProcStrategy::None:
    os << "None";
    break;
  }
  return os;
}

template <typename T>
static llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                     const llvm::SmallVectorImpl<T> &vector) {
  for (T element : vector) {
    os << element << " ";
  }

  return os;
}

static llvm::raw_ostream &
operator<<(llvm::raw_ostream &os,
           const mlir::iree_compiler::TileSizesListType &tileSizeList) {
  os << "[";
  for (auto &tuple : tileSizeList) {
    os << llvm::interleaved_array(tuple);
  }
  os << "]";

  return os;
}

/// Splits the iteration ranges from `op` and returns the `lbs` and the `ubs` as
/// separate lists.
static void getRangeBounds(TilingInterface op, SmallVectorImpl<int64_t> &lb,
                           SmallVectorImpl<int64_t> &ub) {
  OpBuilder builder(op.getContext());
  builder.setInsertionPoint(op);
  SmallVector<Range> loopRange = op.getIterationDomain(builder);
  auto getStaticValue = [](OpFoldResult ofr) -> int64_t {
    std::optional<int64_t> intVal = getConstantIntValue(ofr);
    if (!intVal) {
      return ShapedType::kDynamic;
    }
    return intVal.value();
  };
  lb = llvm::map_to_vector(loopRange,
                           [&](Range r) { return getStaticValue(r.offset); });
  ub = llvm::map_to_vector(loopRange,
                           [&](Range r) { return getStaticValue(r.size); });
}

/// Returns the vectorization pre-processing strategy (peeling, masking) for the
/// given LinalgOp. It is based on either (in the priority order):
///   * user-specified value, or
///   * IREE's heuristics (e.g. the op traits and the target architecture).
static VectorPreProcStrategy
getVectorPreProcStrategy(linalg::LinalgOp linalgOp) {
  // If set, use the strategy selected by a user.
  if (clPProcStrategy.getNumOccurrences()) {
    return clPProcStrategy;
  }

  // Select a strategy based on heuristics.
  if (linalgOp.hasPureBufferSemantics()) {
    return VectorPreProcStrategy::None;
  }

  // Walk the linalgOp code, if there is any instruction that could result in
  // undefined behavior in mask strategy, fall back to using peel strategy.
  bool usePeelingStrategy = false;
  linalgOp.walk([&](Operation *op) -> WalkResult {
    if (mlir::iree_compiler::mayHaveUndefinedBehaviorInMasking(op)) {
      usePeelingStrategy = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (usePeelingStrategy) {
    return VectorPreProcStrategy::Peeling;
  }

  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(linalgOp);
  bool isContraction = linalg::isaContractionOpInterface(linalgOp);

  // Default X86 specific strategy.
  if (targetAttr && isX86(targetAttr.getConfiguration())) {
    if (!isContraction) {
      return VectorPreProcStrategy::Masking;
    }

    // AVX-512 has native opmask registers for efficient masking.
    if (hasAVX512fFeature(targetAttr.getConfiguration())) {
      return VectorPreProcStrategy::Masking;
    }

    if (!clDisableVectorPeeling) {
      return VectorPreProcStrategy::Peeling;
    }
  }

  // Default RISC-V specific strategies.
  if (targetAttr && isRISCV(targetAttr.getConfiguration())) {
    if (!isContraction) {
      return VectorPreProcStrategy::Masking;
    }

    if (!clDisableVectorPeeling) {
      return VectorPreProcStrategy::Peeling;
    }
  }

  // Default AArch64 specific strategies.
  if (targetAttr && isAArch64(targetAttr.getConfiguration())) {
    if (isScalableVectorizationEnabled() &&
        hasAnySVEFeature(targetAttr.getConfiguration())) {
      return VectorPreProcStrategy::Masking;
    }

    if (!clDisableVectorPeeling) {
      return VectorPreProcStrategy::Peeling;
    }
  }

  return VectorPreProcStrategy::None;
}

static DictionaryAttr getPipelineConfWithPeelingAttr(MLIRContext *context) {
  auto enableLoopPeelingAttrName = getEnableLoopPeelingAttrName(context);
  auto unitAttr = UnitAttr::get(context);

  return DictionaryAttr::get(
      context, ArrayRef<NamedAttribute>({enableLoopPeelingAttrName, unitAttr}));
}

static DictionaryAttr
getPipelineConfWithDecompositionAttr(MLIRContext *context) {
  auto attrName = getEnableDecompositionAttrName(context);
  auto unitAttr = UnitAttr::get(context);
  return DictionaryAttr::get(context,
                             ArrayRef<NamedAttribute>({attrName, unitAttr}));
}

/// Looks for the `native_vector_size` attribute in the hal.executable.target
/// looked up from this op.
static int64_t
getNativeVectorSizeInBytes(mlir::FunctionOpInterface entryPointFn) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  std::optional<int64_t> nativeVectorSize =
      getConfigNativeVectorSize(targetAttr.getConfiguration());
  if (nativeVectorSize) {
    int64_t nativeVectorSizeVal = nativeVectorSize.value();
    if (nativeVectorSizeVal) {
      return nativeVectorSizeVal;
    }
  }

  assert(0 && "Missing 'native_vector_size' attribute");
  return 0;
}

/// For a given `shapedType` or (`byteWidth` of element type) return the number
/// of elements that correspond to the native vector size. Returns 1 as the
/// fallback.
static int64_t getVectorSize(mlir::FunctionOpInterface entryPointFn,
                             unsigned byteWidth) {
  return getNativeVectorSizeInBytes(entryPointFn) / byteWidth;
}
static int64_t getVectorSize(mlir::FunctionOpInterface entryPointFn,
                             ShapedType shapedType) {
  Type elementType = shapedType.getElementType();
  if (!elementType.isIntOrFloat()) {
    return 1;
  }
  unsigned byteWidth = IREE::Util::getRoundedElementByteWidth(elementType);
  return getVectorSize(entryPointFn, byteWidth);
}

/// Returns true if the operation is a GenericOp implementing a supported
/// transposition:
///   1. The op has a single input and a single output.
///   2. One of the indexing_map is identity and the other is a permutation.
static bool x86TransposeLoweringPrecondition(linalg::GenericOp genericOp) {
  // Check that the op has at least 2 dimensions.
  if (genericOp.getNumLoops() < 2) {
    return false;
  }

  // Check that the op has only one input and one output.
  // TODO(diegocaballero): Generalize to multiple inputs.
  if ((genericOp.getNumDpsInputs() != 1) || (genericOp.getNumDpsInits() != 1)) {
    return false;
  }

  // Check that all the iterators are parallel.
  if (genericOp.getNumParallelLoops() != genericOp.getNumLoops()) {
    return false;
  }

  // Check that the two indexing maps are a permutation of each other.
  auto indexingMaps = genericOp.getIndexingMapsArray();
  return !indexingMaps[0].isEmpty() && !indexingMaps[1].isEmpty() &&
         ((indexingMaps[0].isIdentity() && !indexingMaps[1].isIdentity() &&
           indexingMaps[1].isPermutation()) ||
          (!indexingMaps[0].isIdentity() && indexingMaps[0].isPermutation() &&
           indexingMaps[1].isIdentity()));
}

/// Returns minimum tiling sizes for each dimension. One dimension is possible
/// to access at different element types. It determines the tiling sizes by
/// looking into all the operands.
// TODO(diegocaballero): Refactor this logic to a method that computes the final
// tile sizes for vectorization/unrolling in one shot.
static SmallVector<int64_t>
getMinTilingSizesForEachDim(mlir::FunctionOpInterface entryPointFn,
                            linalg::LinalgOp op,
                            const LinalgOpInfo &linalgOpInfo,
                            const TargetMLTransformInfo &targetMLTransInfo) {
  unsigned numLoops = op.getNumLoops();
  SmallVector<int64_t> minTileSizes(numLoops, 1);
  auto inputOutputOpOperands = op->getOpOperands();

  for (auto [index, map] : llvm::enumerate(op.getIndexingMapsArray())) {
    // Check the fastest varying dimension of the operand. Set the vector size
    // of the corresponding loop to the vector size.
    if (map.getNumResults() == 0) {
      continue;
    }
    auto fastestVaryingDimExpr =
        dyn_cast<AffineDimExpr>(map.getResults().back());
    if (!fastestVaryingDimExpr) {
      continue;
    }
    unsigned fastestVaryingDim = fastestVaryingDimExpr.getPosition();

    // If the indexing map has result it has to be a shaped type.
    auto operandType =
        cast<ShapedType>(inputOutputOpOperands[index].get().getType());
    int64_t tileSize = getVectorSize(entryPointFn, operandType);

    minTileSizes[fastestVaryingDim] =
        std::max<int64_t>(minTileSizes[fastestVaryingDim], tileSize);
  }

  // Limit unroll factor. For now, we assume the rightmost non-one tiled
  // dimension is for vectorization and any other non-one dimension is for
  // unrolling. The util limits the second rightmost non-one tiled dimension
  // to be not larger than `maxUnrollFactor` and others tiled dimension to 1.
  auto limitUnrollFactor = [&](int64_t maxUnrollFactor) {
    int vecDim;
    for (vecDim = minTileSizes.size() - 1; vecDim >= 0; --vecDim) {
      if (minTileSizes[vecDim] > 1) {
        break;
      }
    }
    bool seen = false;
    for (int unrollDim = vecDim - 1; unrollDim >= 0; --unrollDim) {
      if (minTileSizes[unrollDim] <= 1) {
        continue;
      }
      int64_t factor = seen ? 1 : maxUnrollFactor;
      seen = true;
      LDBG() << "Adjusted min tile sizes: " << minTileSizes[unrollDim]
             << " with factor=" << factor << "\n";
      minTileSizes[unrollDim] = std::min(minTileSizes[unrollDim], factor);
    }
  };

  auto genericOp = dyn_cast<linalg::GenericOp>(op.getOperation());
  if (linalgOpInfo.isTranspose() && genericOp &&
      x86TransposeLoweringPrecondition(genericOp)) {
    // TODO(dcaballe): Consider input and output transposes.
    limitUnrollFactor(targetMLTransInfo.defaultMaxTransposeUnrollFactor);
  } else if (linalgOpInfo.isReduction()) {
    limitUnrollFactor(targetMLTransInfo.defaultMaxReductionUnrollFactor);
  } else {
    limitUnrollFactor(targetMLTransInfo.defaultMaxElementwiseUnrollFactor);
  }

  return minTileSizes;
}

// Reduces the number of workgroups in cases where we are dividing the work too
// much. Over-provision the number of workgroups to twice the number of
// threads.
static void reduceDistributionWorkgroups(
    ArrayRef<int64_t> workload, SmallVectorImpl<int64_t> &distributedTileSizes,
    std::optional<ArrayRef<int64_t>> maxTileSizes = std::nullopt,
    std::optional<ArrayRef<int64_t>> vectorSizeHints = std::nullopt) {
  assert(workload.size() == distributedTileSizes.size());
  SmallVector<int64_t> numWorkgroupsPerDim(workload.size(), 1);
  for (auto [idx, value] : llvm::enumerate(workload)) {
    if (distributedTileSizes[idx] == 0 || ShapedType::isDynamic(value)) {
      continue;
    }
    numWorkgroupsPerDim[idx] =
        llvm::divideCeil(value, distributedTileSizes[idx]);
  }

  int64_t numWorkgroupsLimit = 2 * clNumberOfRuntimeThreads;
  int64_t numWorkgroups = llvm::product_of(numWorkgroupsPerDim);
  unsigned currDim = workload.size();
  while (numWorkgroups > numWorkgroupsLimit && currDim > 0) {
    unsigned index = currDim - 1;
    int64_t currSize = distributedTileSizes[index];
    if (ShapedType::isDynamic(workload[index]) || currSize == 0 ||
        (maxTileSizes && currSize >= maxTileSizes.value()[index]) ||
        currSize >= workload[index]) {
      currDim--;
      continue;
    }

    int64_t newSize = std::min(currSize * 2, workload[index]);
    int64_t vectorSize = vectorSizeHints ? vectorSizeHints.value()[index] : 0;

    // Check if it's the ideal size with vector size hint. And skip if the new
    // size will break the ideal size.
    if (vectorSize > 1 &&
        (currSize % vectorSize == 0 && workload[index] % currSize == 0) &&
        (newSize % vectorSize != 0 || workload[index] % newSize != 0)) {
      currDim--;
      continue;
    }

    distributedTileSizes[index] = newSize;
    int64_t nwg =
        llvm::divideCeil(workload[index], distributedTileSizes[index]);
    if (nwg < numWorkgroupsPerDim[index]) {
      numWorkgroups /= numWorkgroupsPerDim[index];
      numWorkgroupsPerDim[index] = nwg;
      numWorkgroups *= nwg;
    } else {
      currDim--;
    }
  }

  // Final fixup for dividing workload evenly.
  for (auto i : llvm::seq<unsigned>(0, distributedTileSizes.size())) {
    if (distributedTileSizes[i] == 0 || ShapedType::isDynamic(workload[i])) {
      continue;
    }

    int64_t nwg = llvm::divideCeil(workload[i], distributedTileSizes[i]);
    int64_t newSize = llvm::divideCeil(workload[i], nwg);

    // Check if it's the ideal size with vector size hint. And skip if the new
    // size will break the ideal size.
    int64_t vectorSize = vectorSizeHints ? vectorSizeHints.value()[i] : 0;
    if (vectorSize > 1 &&
        (newSize % vectorSize != 0 || workload[i] % newSize != 0)) {
      continue;
    }

    distributedTileSizes[i] = newSize;
  }
}

/// Returns the default tile sizes to use for the loops that are distributed.
static SmallVector<int64_t>
getDefaultDistributionTileSizes(ArrayRef<int64_t> lbs, ArrayRef<int64_t> ubs,
                                ArrayRef<int64_t> minTileSizes,
                                ArrayRef<int64_t> maxTileSizes,
                                ArrayRef<int64_t> vectorSizeHints) {
  assert(lbs.size() == ubs.size() && lbs.size() == minTileSizes.size() &&
         lbs.size() == maxTileSizes.size() &&
         "expected all vectors to be of equal size");

  size_t numDims = lbs.size();
  SmallVector<int64_t> distributedTileSizes(numDims, 1);
  SmallVector<int64_t> workload(numDims, 1);
  int64_t targetThreads = clNumberOfRuntimeThreads;
  for (auto i : llvm::seq<size_t>(0, numDims)) {
    if (maxTileSizes[i] == 0 || ShapedType::isDynamic(lbs[i]) ||
        ShapedType::isDynamic(ubs[i])) {
      distributedTileSizes[i] = maxTileSizes[i];
      workload[i] = ShapedType::kDynamic;
      continue;
    }

    assert(lbs[i] <= ubs[i]);
    workload[i] = ubs[i] - lbs[i];
    int64_t candidateTileSize = 1;
    int64_t targetSize = std::min(workload[i] / targetThreads, maxTileSizes[i]);
    int64_t vectorSize = vectorSizeHints[i];
    if (vectorSize > 1) {
      // Pick the factor of dim which is closest to the target tile size and
      // is a multiplier of vector size.
      for (int64_t k = vectorSize; k <= targetSize; k += vectorSize) {
        if (workload[i] % k == 0 && k >= minTileSizes[i]) {
          candidateTileSize = k;
        }
      }
    }
    // Fallback to power of 2 if there's no hint or can't find the ideal size.
    if (vectorSize <= 1 || candidateTileSize == 1) {
      candidateTileSize =
          std::max(static_cast<int64_t>(llvm::bit_floor<uint64_t>(targetSize)),
                   minTileSizes[i]);
    }

    // Limit the workload per workgroup to the default being the max to keep the
    // work per invocation reasonable.
    distributedTileSizes[i] = std::min(candidateTileSize, maxTileSizes[i]);

    int64_t numTilesAlongDim = workload[i] / distributedTileSizes[i];
    if (numTilesAlongDim > 0) {
      targetThreads = std::max<int64_t>(1, targetThreads / numTilesAlongDim);
    }
  }

  reduceDistributionWorkgroups(workload, distributedTileSizes, maxTileSizes,
                               vectorSizeHints);

  return distributedTileSizes;
}

/// Returns the nearest power of two of `size` if `predicate` is true.
/// Otherwise, returns `size`.
static int64_t roundUpToPow2(int64_t size, bool predicate) {
  if (!predicate) {
    return size;
  }
  assert(size > 0 && "Negative size");
  return llvm::PowerOf2Ceil(size);
}

/// Returns the maximum vscale recorded on the target, or 0 if no `vscale_range`
/// is set.
static int64_t getVscaleMax(IREE::HAL::ExecutableTargetAttr targetAttr) {
  if (auto range = getVscaleRange(targetAttr)) {
    return static_cast<int64_t>(range->vscaleMax);
  }
  return 0;
}

/// Computes the maximum tile size that can be used to distribute a dimension
/// based on its number of iterations and the native vector size used of the
/// target. The resulting tile size will be a multiple of the provided vector
/// size, except when `allowIncompleteTile` is set to true.
static int64_t getMaxDistributionTileSize(int64_t lb, int64_t ub,
                                          int64_t maxSize, int64_t vectorSize,
                                          bool allowIncompleteTile = false) {
  if (ShapedType::isDynamic(ub) || ShapedType::isDynamic(lb)) {
    return maxSize;
  }
  int64_t numIters = ub - lb;
  if (numIters <= maxSize && numIters < vectorSize) {
    return numIters;
  }

  int64_t scaledUB = std::min(maxSize, numIters) / vectorSize * vectorSize;
  for (int64_t i = scaledUB; i > 0; i -= vectorSize) {
    if (numIters % i == 0) {
      return i;
    }
  }
  if (allowIncompleteTile) {
    // Set bound to half to avoid too many workgroup.
    int64_t start = std::min(maxSize, numIters);
    int64_t end = start / 2;
    for (int64_t i = start; i >= end; --i) {
      if (numIters % i == 0) {
        return i;
      }
    }
    return maxSize;
  }
  // If it can't be a multiple of `vectorSize`, let's choose a factor of
  // `numIters` sizes heuristically.
  int64_t start = std::min(maxSize, numIters);
  for (int64_t i = start; i > 0; --i) {
    if (numIters % i == 0) {
      return i;
    }
  }
  return 1;
}

/// Computes the maximum tile size that can be used to vectorize (or unroll) a
/// dimension based on its number of elements and the native vector size of
/// the target. If `enforcePowerOfTwo` is set to true, the resulting tile size
/// will be a power of two.
static int64_t getMaxVectorTileSize(int64_t numElem, int64_t tileSize,
                                    int64_t vectorSize,
                                    bool enforcePowerOfTwo = false) {
  if (ShapedType::isDynamic(numElem)) {
    return roundUpToPow2(tileSize, enforcePowerOfTwo);
  }
  if (numElem <= tileSize && numElem < vectorSize) {
    return roundUpToPow2(numElem, enforcePowerOfTwo);
  }

  // Return the largest suitable power of two if power of two is enforced.
  if (enforcePowerOfTwo) {
    return roundUpToPow2(std::min(tileSize, numElem), enforcePowerOfTwo);
  }

  // Try to find a tile size that is multiple of the vector size.
  int64_t scaledUB = std::min(tileSize, numElem) / vectorSize * vectorSize;
  for (int64_t i = scaledUB; i > 0; i -= vectorSize) {
    if (numElem % i == 0) {
      return i;
    }
  }

  // If it can't be a multiple of `vectorSize`, let's choose a factor of
  // `numElem` sizes heuristically.
  int64_t start = std::min(tileSize, numElem);
  for (int64_t i = start; i > 0; --i) {
    if (numElem % i == 0) {
      return i;
    }
  }

  return 1;
}

// Returns true if `map` is a function of `dim` and is not a function of any
// more inner dimensions past `dim`.
static bool isInnerMostDimThatMapIsFunctionOf(AffineMap map, int dim) {
  if (!map.isFunctionOfDim(dim)) {
    return false;
  }
  for (int d = dim + 1; d < map.getNumDims(); ++d) {
    if (map.isFunctionOfDim(d)) {
      return false;
    }
  }
  return true;
}

static void limitVectorTileSizes(SmallVectorImpl<int64_t> &vecTileSizes,
                                 int64_t eachOperandMaxTileBits,
                                 int64_t allOperandsMaxTileBits,
                                 TypeRange operandTypes,
                                 ArrayRef<AffineMap> indexingMaps,
                                 ArrayRef<int64_t> bounds = {}) {
  int64_t numLoops = vecTileSizes.size();
  int numOperands = operandTypes.size();

  SmallVector<int64_t> operandElemBits =
      llvm::map_to_vector(operandTypes, [](Type t) -> int64_t {
        return IREE::Util::getTypeBitWidth(getElementTypeOrSelf(t));
      });

  // For each operand, we track how big the tile is going to be based on the
  // dimensions that we have already accounted for. Here we initialize this to
  // just elemBitWidth, having not yet accounted for any array dimension.
  SmallVector<int64_t> tileBits;
  for (auto bits : operandElemBits) {
    if (bits > eachOperandMaxTileBits) {
      // eachOperandMaxTileBits is too small for this requirement to be
      // satisfied. Early-returning. This might conceivably happen due to the
      // tail-recursion in this function, where eachOperandMaxTileBits is
      // halved.
      return;
    }
    tileBits.push_back(bits);
  }

  // For each loop, we must make sure that if it's the inner-most dimension that
  // concerns an operand with a not-multiple-of-8-bit element type, we preserve
  // the requirement that the inner-most tile dimension is a multiple of 8 bits.
  // For example, if the element type is `i2`, the minimum inner tile size is
  // 8/2 = 4. If the element type if i6, since gcd(8, 6) = 2, we are in the same
  // situation and the minimum inner tile size is again 8/2 = 4.
  // TODO(#17178): check this actually works when we have such element types.
  SmallVector<int64_t> minVecTileSizes(numLoops, 1);
  for (int loopNum : llvm::seq<int>(0, numLoops)) {
    for (int i : llvm::seq<int>(0, numOperands)) {
      if (isInnerMostDimThatMapIsFunctionOf(indexingMaps[i], loopNum)) {
        if (operandElemBits[i] % 8) {
          minVecTileSizes[loopNum] = std::max(
              minVecTileSizes[loopNum], 8 / std::gcd(8, operandElemBits[i]));
        }
      }
    }
  }

  // For each loop starting from the inner-most, clamp vecTileSizes to honor
  // `eachOperandMaxTileBits`, to the extent permitted by `minVecTileSizes`
  // (which is a harder requirement).
  for (int loopNum : llvm::reverse(llvm::seq<int>(0, numLoops))) {
    for (int i : llvm::seq<int>(0, numOperands)) {
      // Check if this operand is concerned with this loop.
      if (!indexingMaps[i].isFunctionOfDim(loopNum)) {
        continue;
      }
      int64_t oldVal = vecTileSizes[loopNum];
      int64_t maxVal = std::max(minVecTileSizes[loopNum],
                                eachOperandMaxTileBits / tileBits[i]);
      int64_t adjustedVal = std::min(oldVal, maxVal);
      // If we are adjusting a tile size, make sure that the adjusted tile size
      // is a power-of-two, as introducing non-power-of-two tile sizes can be a
      // major performance regression, e.g. a 30% e2e regression in MobileNetV2
      // just from a single occurrence in a DepthwiseConv (example discussed
      // below in this comment).
      //
      // We round the adjustedVal to the nearest power of two /below/ not
      // /above/ because doing that could make the entire adjustment a
      // no-operation (e.g. from 8 to 5 back to 8) and then would trigger the
      // tail recursion with halved eachOperandMaxTileBits, which would result
      // in more aggressive tile size limitation. E.g. in MobileNetV2 on AVX-512
      // we have a DepthwiseConv with
      //   vecTileSizes = [1 1 8 16 1 3],
      // without this adjustment, this becomes
      //   vecTileSizes = [1 1 5 16 1 3].
      // If we round this 5 back to 8, letting this function tail-recurse, we
      // end up with this much narrower final result:
      //   vecTileSizes = [1 1 2 16 1 3].
      // It is best to round this 5 to 4, obtaining
      //   vecTileSizes = [1 1 4 16 1 3].
      //
      // The above example also shows that some non-power-of-two tile sizes
      // are not getting adjusted, and should not be rounded to nearest
      // power-of-two: the inner-most dimension size 3 above.
      if (adjustedVal != oldVal) {
        // Round to nearest power of 2, rounding down.
        adjustedVal = 1ll << llvm::Log2_64(adjustedVal);
      }

      if (oldVal == 0) {
        // Skip updating tile sizes of 0, we want to preserve these values. If
        // we do not have enough information about the upper bound of this tile
        // size, don't use it.
        if (!bounds.empty() && !ShapedType::isDynamic(bounds[loopNum])) {
          tileBits[i] *= bounds[loopNum];
        }
      } else {
        vecTileSizes[loopNum] = adjustedVal;
        tileBits[i] *= adjustedVal;
      }
    }
  }

  // At this point we have satisfied our entry-wise requirements on
  // `vecTileSizes`, but there is still the possibility that the sum of all
  // operand tiles' bit sizes exceeds `allOperandsMaxTileBits`. Tail-recurse
  // with halved `eachOperandMaxTileBits` until that requirement is satisfied.
  // Note that if `eachOperandMaxTileBits` falls below some element type bit
  // width, it will trigger an early-return above, so we don't need to worry
  // about that here.
  if (llvm::sum_of(tileBits) > allOperandsMaxTileBits) {
    limitVectorTileSizes(vecTileSizes, eachOperandMaxTileBits / 2,
                         allOperandsMaxTileBits, operandTypes, indexingMaps,
                         bounds);
  }
}

// Clamps in-place `vecTileSizes`, ensuring that the resulting vector tile sizes
// for each operand of `op` satisfy two requirements:
// 1. No resulting operand tile size exceeds `eachOperandMaxTileBits`.
// 2. The sum of all resulting operand tile size does not exceed
// `allOperandsMaxTileBits`.
static void limitVectorTileSizes(Operation *inputOp,
                                 SmallVectorImpl<int64_t> &vecTileSizes,
                                 int64_t eachOperandMaxTileBits,
                                 int64_t allOperandsMaxTileBits) {
  auto op = dyn_cast<IREE::LinalgExt::LinalgFusionOpInterface>(inputOp);
  if (!op) {
    return;
  }

  limitVectorTileSizes(vecTileSizes, eachOperandMaxTileBits,
                       allOperandsMaxTileBits, op->getOperandTypes(),
                       op.getIndexingMapsArray());
}

// Returns the size in bits of SIMD register space, or 0 if it can't be
// determined (e.g. Arm SVE).
static int getRegisterSpaceBitsIfKnown(IREE::HAL::ExecutableTargetAttr target) {
  if (!target) {
    return 0;
  }
  DictionaryAttr targetConfig = target.getConfiguration();
  if (isX86(targetConfig)) {
    if (hasFeature(targetConfig, "+avx512f")) {
      return 32 * 512;
    } else if (hasFeature(targetConfig, "+avx") ||
               hasFeature(targetConfig, "+avx2")) {
      return 16 * 256;
    } else {
      return 16 * 128;
    }
  } else if (isAArch64(targetConfig)) {
    // 32 NEON/SVE registers (at least 128-bit each, returns the base size for
    // SVE).
    return 32 * 128;
  } else {
    // Don't know register space size as a compile-time constant on other
    // architectures.
    return 0;
  }
}

// Clamps in-place vecTileSizes to ensure that the tile sizes of all operands of
// `op` can simultaneously be allocated in SIMD registers. Does nothing when
// SIMD register space can't be determined as a compile-time constant (e.g. Arm
// SVE).
static void limitVectorTileSizes(Operation *op,
                                 SmallVectorImpl<int64_t> &vecTileSizes) {
  if (int registerSpaceBits = getRegisterSpaceBitsIfKnown(
          IREE::HAL::ExecutableTargetAttr::lookup(op))) {
    limitVectorTileSizes(op, vecTileSizes, registerSpaceBits,
                         registerSpaceBits);
  }
}

/// Struct that holds factors for heuristic distribution tile sizes selection.
/// The `minTileSizes`, `maxTileSizes` and `vectorSizeHints` can be empty or
/// as many as the number of loops.
struct DistributionHeuristicConfig {
  // TODO(hanchung): Remove `allowIncompleteTile` option after codegen can
  // vectorize all the shapes. Allowing incomplete tile is critical for odd
  // shapes (e.g., some dim sizes could be prime number).
  bool allowIncompleteTile = false;

  SmallVector<int64_t> minTileSizes;
  SmallVector<int64_t> maxTileSizes;

  // On the dimensions where the hints != 1, it will try to find the tile sizes
  // which are multipliers of the hints.
  SmallVector<int64_t> vectorSizeHints;
};

/// Returns the tile size to use for distribution. The `op` needs to be a
/// TilingInterface op.
static SmallVector<int64_t>
getDefaultDistributedLevelTileSizes(Operation *op,
                                    const DistributionHeuristicConfig &config) {
  SmallVector<int64_t> lbs, ubs;
  getRangeBounds(cast<TilingInterface>(op), lbs, ubs);
  int64_t numLoops = lbs.size();

  assert(
      (config.minTileSizes.empty() || config.minTileSizes.size() == numLoops) &&
      "min tile sizes should be empty or equal to the number of loops");
  assert(
      (config.maxTileSizes.empty() || config.maxTileSizes.size() == numLoops) &&
      "max tile sizes should be empty or equal to the number of loops");
  assert((config.vectorSizeHints.empty() ||
          config.vectorSizeHints.size() == numLoops) &&
         "vector size hints should be empty or equal to the number of loops");

  // Only set values when the loop is partitionable.
  SmallVector<int64_t> adjustedMinTileSizes(numLoops, 0);
  SmallVector<int64_t> adjustedMaxTileSizes(numLoops, 0);
  SmallVector<int64_t> adjustedVectorSizeHints(numLoops, 1);
  SmallVector<unsigned> partitionableLoops =
      cast<PartitionableLoopsInterface>(op).getPartitionableLoops(std::nullopt);
  for (auto i : partitionableLoops) {
    adjustedMinTileSizes[i] =
        config.minTileSizes.empty() ? 1 : config.minTileSizes[i];
    adjustedMaxTileSizes[i] = config.maxTileSizes.empty()
                                  ? clDefaultDistTileSize
                                  : config.maxTileSizes[i];
    adjustedVectorSizeHints[i] =
        config.vectorSizeHints.empty() ? 1 : config.vectorSizeHints[i];
  }

  LDBG() << "Adjusted min tile sizes: " << adjustedMinTileSizes;
  LDBG() << "Adjusted max tile sizes: " << adjustedMaxTileSizes;
  LDBG() << "Adjusted vector size hints: " << adjustedVectorSizeHints;

  SmallVector<int64_t> distributedTileSizes = getDefaultDistributionTileSizes(
      lbs, ubs, adjustedMinTileSizes, adjustedMaxTileSizes,
      adjustedVectorSizeHints);

  LDBG() << "Distributed tile sizes before fixups: " << distributedTileSizes;

  // Final fix up of the tile sizes to make sure that they divide the problem
  // size to make it vectorizable.
  for (auto i : llvm::seq<unsigned>(0, distributedTileSizes.size())) {
    if (!distributedTileSizes[i]) {
      continue;
    }
    distributedTileSizes[i] = getMaxDistributionTileSize(
        lbs[i], ubs[i], distributedTileSizes[i], adjustedMinTileSizes[i],
        config.allowIncompleteTile);
  }
  LDBG() << "Distributed tile sizes after fixups: " << distributedTileSizes;
  return distributedTileSizes;
}

/// Splits the tile sizes in `parallelSizes` into `reductionSizes` for the
/// reduction loops.
static void splitParallelAndReductionTiles(
    Operation *op, SmallVectorImpl<int64_t> &parallelSizes,
    SmallVectorImpl<int64_t> &reductionSizes,
    SmallVectorImpl<bool> *parallelScalableFlags = nullptr,
    SmallVectorImpl<bool> *reductionScalableFlags = nullptr) {
  reductionSizes.assign(parallelSizes);
  if (reductionScalableFlags) {
    assert(parallelScalableFlags && "expected parallel scalable flags!");
    reductionScalableFlags->assign(*parallelScalableFlags);
  }
  TilingInterface tilingOp = cast<TilingInterface>(op);
  for (auto [index, iteratorType] :
       llvm::enumerate(tilingOp.getLoopIteratorTypes())) {
    if (iteratorType == utils::IteratorType::parallel) {
      reductionSizes[index] = 0;
      if (reductionScalableFlags) {
        (*reductionScalableFlags)[index] = false;
      }
    } else {
      parallelSizes[index] = 0;
      if (parallelScalableFlags) {
        (*parallelScalableFlags)[index] = false;
      }
    }
  }
}

static void setAlwaysVectorizeSizes(linalg::LinalgOp op,
                                    SmallVectorImpl<int64_t> &vecTileSizes) {
  SmallVector<int64_t> staticLoopRanges = op.getStaticLoopRanges();
  for (auto [index, size, iterType] :
       llvm::enumerate(staticLoopRanges, op.getIteratorTypesArray())) {
    if (ShapedType::isStatic(size)) {
      continue;
    }
    vecTileSizes[index] = 1;
  }
  LDBG() << "Set always-vectorize sizes: " << vecTileSizes;
}

/// A helper class to record different level tiling sizes and generate
/// corresponding IREE::CPU::LoweringConfigAttr for the rootOp. It implies that
/// the distribution tiling level is always set, even if tile sizes are all
/// zeros. Because a rootOp must have distribution tiling level.
/// Only vector level supports scalable tile sizes for now.
class LoweringConfigGenerator {
public:
  explicit LoweringConfigGenerator(Operation *op)
      : ctx(op->getContext()), rootOp(op) {}

  void setDistributionTileSizes(ArrayRef<int64_t> tileSizes) {
    assert(distTileSizes.empty() && "expected to set only once");
    distTileSizes.assign(tileSizes);
  }

  void setCacheTileSizes(ArrayRef<int64_t> tileSizes) {
    assert(cacheTileSizes.empty() && "expected to set only once");
    cacheTileSizes.assign(tileSizes);
  }

  void setVectorTileSizes(ArrayRef<int64_t> tileSizes,
                          ArrayRef<bool> scalableFlags = {}) {
    assert(vectorTileSizes.empty() && "expected to set only once");
    vectorTileSizes.assign(tileSizes);
    vectorScalableFlags.assign(scalableFlags);
  }

  /// Returns a `IREE::CPU::LoweringConfigAttr` that is constructed by the
  /// existing values. By default, it will always contain distribution tile
  /// sizes, unless the rootOp does not implement TilingInterface.
  IREE::CPU::LoweringConfigAttr generateCPULoweringConfig() {
    SmallVector<NamedAttribute> items;
    if (!distTileSizes.empty()) {
      appendLoweringConfigLevelAttr(
          items, IREE::CPU::TilingLevel::DistributionTiles, distTileSizes);
    } else if (auto op = dyn_cast<TilingInterface>(rootOp)) {
      size_t numTilingDims = op.getLoopIteratorTypes().size();
      appendLoweringConfigLevelAttr(items,
                                    IREE::CPU::TilingLevel::DistributionTiles,
                                    SmallVector<int64_t>(numTilingDims, 0));
    }
    if (!cacheTileSizes.empty()) {
      SmallVector<int64_t> parallelTileSizes = cacheTileSizes;
      SmallVector<int64_t> reductionTileSizes;
      splitParallelAndReductionTiles(rootOp, parallelTileSizes,
                                     reductionTileSizes);
      appendLoweringConfigLevelAttr(
          items, IREE::CPU::TilingLevel::CacheParallelTiles, parallelTileSizes);
      appendLoweringConfigLevelAttr(items,
                                    IREE::CPU::TilingLevel::CacheReductionTiles,
                                    reductionTileSizes);
    }
    if (!vectorTileSizes.empty()) {
      SmallVector<int64_t> parallelTileSizes = vectorTileSizes;
      SmallVector<int64_t> reductionTileSizes;
      SmallVector<bool> parallelScalableFlags = vectorScalableFlags;
      SmallVector<bool> reductionScalableFlags;
      parallelScalableFlags.resize(parallelTileSizes.size(), false);
      splitParallelAndReductionTiles(rootOp, parallelTileSizes,
                                     reductionTileSizes, &parallelScalableFlags,
                                     &reductionScalableFlags);
      appendLoweringConfigLevelAttr(
          items, IREE::CPU::TilingLevel::VectorCommonParallelTiles,
          parallelTileSizes, parallelScalableFlags);
      appendLoweringConfigLevelAttr(
          items, IREE::CPU::TilingLevel::VectorReductionTiles,
          reductionTileSizes, reductionScalableFlags);
    }
    return IREE::CPU::LoweringConfigAttr::get(ctx, items);
  }

private:
  /// Appends the `level` with (`tileSizes`, `scalableFlags`) tiling config to
  /// `items`, if it is not a NOP config. E.g., if all the tile sizes are zeros,
  /// it means no tiling at all. Only the distribution tiling level is
  /// unconditionally added because a root op expects the level to be present.
  void appendLoweringConfigLevelAttr(SmallVectorImpl<NamedAttribute> &items,
                                     IREE::CPU::TilingLevel level,
                                     ArrayRef<int64_t> tileSizes,
                                     ArrayRef<bool> scalableFlags = {}) {
    if (level != IREE::CPU::TilingLevel::DistributionTiles &&
        llvm::all_of(tileSizes, [](int64_t v) { return v == 0; })) {
      return;
    }
    items.emplace_back(IREE::CPU::getTilingLevelName(level),
                       IREE::CPU::LoweringConfigAttr::getTilingLevelAttr(
                           ctx, tileSizes, scalableFlags));
  }

  MLIRContext *ctx;
  Operation *rootOp;

  // The tile sizes for distribution from the `rootOp`'s perspective.
  SmallVector<int64_t> distTileSizes;

  // The tile sizes for cache level tiling from the `rootOp`'s perspective.
  SmallVector<int64_t> cacheTileSizes;

  // The tile sizes and scalable flags for vector level tiling from the
  // `rootOp`'s perspective.
  SmallVector<int64_t> vectorTileSizes;
  SmallVector<bool> vectorScalableFlags;
};

/// Returns the same lowering_config attribute with the updated tile sizes and
/// scalable tile flags. The distribution tiling sizes is not set if it is
/// false.
static IREE::Codegen::LoweringConfigAttrInterface
getNewLoweringConfig(MLIRContext *ctx,
                     ArrayRef<IREE::CPU::LoweringConfigLevelInfo> tilingInfo,
                     bool setDistributionConfig) {
  SmallVector<NamedAttribute> newItems;
  for (auto [level, tileSizes, scalableFlags] : tilingInfo) {
    if (!setDistributionConfig &&
        level == IREE::CPU::TilingLevel::DistributionTiles) {
      continue;
    }
    // Distribution tile sizes is a must for rootOp, because it is the
    // definition of root op. An operation that has distribution tile sizes is
    // the root op. Other level can be dropped if all the tile sizes are zeros.
    if (level != IREE::CPU::TilingLevel::DistributionTiles &&
        llvm::all_of(tileSizes, [](int64_t val) { return val == 0; })) {
      continue;
    }
    newItems.emplace_back(IREE::CPU::getTilingLevelName(level),
                          IREE::CPU::LoweringConfigAttr::getTilingLevelAttr(
                              ctx, tileSizes, scalableFlags));
  }
  return IREE::CPU::LoweringConfigAttr::get(ctx,
                                            DictionaryAttr::get(ctx, newItems));
}

/// Returns the default cache-level tile sizes for a matmul op and a specific
/// target. There shouldn't be proper heuristics here, just fixed values.
static SmallVector<int64_t> getDefaultMatmulCacheSizes(linalg::LinalgOp op,
                                                       bool isQuantized) {
  unsigned numLoops = op.getNumLoops();
  SmallVector<int64_t> noCacheLevelTiling(numLoops, 0);

  // Cache-level tiling is only supported for 2-D matmuls.
  if (numLoops < 3) {
    return noCacheLevelTiling;
  }

  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  if (targetAttr && isX86(targetAttr.getConfiguration())) {
    if (isQuantized) {
      return noCacheLevelTiling;
    }

    SmallVector<int64_t> defaultCacheTileSizes(numLoops - 3, 0);
    defaultCacheTileSizes.append({8, 128, 16});
    return defaultCacheTileSizes;
  }

  return noCacheLevelTiling;
}

static LogicalResult
setMatmulPeelingRootConfig(mlir::FunctionOpInterface entryPointFn,
                           linalg::LinalgOp op, ArrayRef<int64_t> distTileSizes,
                           ArrayRef<int64_t> cacheTileSizes,
                           ArrayRef<bool> inputVecScalableTileFlags,
                           ArrayRef<int64_t> vecTileSizes, int vectorSize) {

  // 0. Preprocess for scalable vectors
  SmallVector<int64_t> roundedVecTileSizes(vecTileSizes);

  // The LLVM backend struggles to legalize non-power-of-two scalable vectors,
  // hence the extra rounding up.
  for (auto [index, size] : llvm::enumerate(roundedVecTileSizes)) {
    if (!size) {
      continue;
    }
    roundedVecTileSizes[index] =
        roundUpToPow2(size,
                      /*predicate=*/inputVecScalableTileFlags[index]);
  }

  auto vectorTileSizes = llvm::to_vector_of<int64_t>(roundedVecTileSizes);
  SmallVector<bool> vectorScalableFlags(inputVecScalableTileFlags.begin(),
                                        inputVecScalableTileFlags.end());
  vectorScalableFlags.back() = false;

  LoweringConfigGenerator generator(op);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setCacheTileSizes(cacheTileSizes);
  generator.setVectorTileSizes(vecTileSizes, vectorScalableFlags);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Final tile sizes and scalable flags for contraction: "
         << loweringConfig;

  DictionaryAttr pipelineConfig =
      getPipelineConfWithPeelingAttr(op.getContext());
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, op, loweringConfig,
      getCPUTranslationInfo(op.getContext(), CPUPipeline::DoubleTilingExpert,
                            pipelineConfig));
}

static LogicalResult
setMatmulRootConfig(mlir::FunctionOpInterface entryPointFn,
                    linalg::LinalgOp linalgOp, ArrayRef<int64_t> distTileSizes,
                    ArrayRef<bool> inputVecScalableDims,
                    ArrayRef<int64_t> inputVecTileSizes, int vectorSize,
                    VectorPreProcStrategy vecPreProcStrategy) {
  assert(vecPreProcStrategy != VectorPreProcStrategy::Peeling &&
         "peeling should go to the setMatmulPeelingRootConfig method");
  SmallVector<int64_t> shape = linalgOp.getStaticLoopRanges();

  SmallVector<int64_t> vecTileSizes;
  SmallVector<bool> vecScalableFlags;
  int numScalableDims = llvm::count(inputVecScalableDims, true);
  for (auto [index, tileSize] : llvm::enumerate(inputVecTileSizes)) {
    int64_t sz = tileSize;
    bool isScalable = inputVecScalableDims[index];
    // The backend struggles to legalize non-power-of-two scalable vectors.
    bool enforcePowerOfTwo = isScalable;

    // Ad-hoc: Don't attempt to resize scalable tiles when numScalableDims >= 2.
    // For ArmSME (the only current user of 2D scalable vectors), tile sizes
    // must match SME tiles (and cannot be arbitrarily resized).
    if (sz != 0 && (numScalableDims < 2 || !isScalable)) {
      sz = getMaxVectorTileSize(
          /*numElem=*/shape[index],
          /*tileSize=*/sz, vectorSize, enforcePowerOfTwo);
    }
    vecTileSizes.push_back(sz);
    // 1x scalable vectors e.g. vector<[1]xty> are also poorly supported, so
    // fallback to fixed vectorization if they occur:
    vecScalableFlags.push_back(sz > 1 ? isScalable : false);
  }
  limitVectorTileSizes(linalgOp, vecTileSizes);

  LoweringConfigGenerator generator(linalgOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes, vecScalableFlags);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Final tile sizes and scalable flags for contraction: "
         << loweringConfig;

  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, linalgOp, loweringConfig,
      getCPUTranslationInfo(linalgOp.getContext(),
                            CPUPipeline::DoubleTilingExpert));
}

/// Returns default hard-coded vector sizes for a give target. No smartness
/// should be introduced in this utility.
static void
getDefaultMatmulVectorSizes(linalg::LinalgOp op, int64_t vectorSize,
                            SmallVectorImpl<int64_t> &sizes,
                            SmallVectorImpl<bool> &scalableSizeFlags) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  if (targetAttr && isX86(targetAttr.getConfiguration())) {
    if (hasAVX512fFeature(targetAttr.getConfiguration())) {
      sizes.append({8, 32, 16});
    } else {
      // For non-AVX512 x86, register-block the matmul by vectorizing
      // both parallel dims (M unroll, N vector) in addition to the reduction
      // dim.
      sizes.append({8, vectorSize, vectorSize});
    }
    return;
  }

  if (targetAttr && isAArch64(targetAttr.getConfiguration())) {
    sizes.append({8, 16, 1});

    // Specialisation for scalable vectorization.
    if (isScalableVectorizationEnabled() &&
        hasAnySVEFeature(targetAttr.getConfiguration())) {
      // Mark middle dimensions as scalable, so sizes are (8, [16], 1).
      scalableSizeFlags.append({false, true, false});
    }
    return;
  }

  if (targetAttr && isRISCV(targetAttr.getConfiguration())) {
    // RISC-V natively supports scalar x vector operations so we don't have to
    // vectorize dimension k. Vectorizing dimension k results in a vector load
    // and a sequence of vrgather ops to implement the broadcast explicitly.
    // We should tile and/or unroll that dimension without vectorization, which
    // is not possible right now.
    sizes.append({8, 32, 1});
    return;
  }

  // Fallback to use vectorSize for unknown arch.
  sizes.append(3, vectorSize);
  return;
}

/// Checks if the input and output types of a linalg op are the same, and if so
/// returns the type. Otherwise, returns failure.
static FailureOr<Type> nonWideningLinalgElementType(linalg::LinalgOp op) {
  SmallVector<Type, 3> inputAndOutputElementTypes;
  for (Value v :
       llvm::concat<Value>(op.getRegionInputArgs(), op.getRegionOutputArgs())) {
    inputAndOutputElementTypes.push_back(v.getType());
  }
  assert(!inputAndOutputElementTypes.empty() &&
         "expected linalg op to have input and output types");
  if (!llvm::all_equal(inputAndOutputElementTypes)) {
    return failure();
  }
  return inputAndOutputElementTypes[0];
}

/// Compute vector tile sizes using a heuristic that aims to keep the entire
/// ACC/OUT tile in registers, leave a few registers for LHS/RHS columns
/// or rows, and all that while not exceeding the number of available registers.
/// The rationale is that a matrix multiplication typically lowers to a loop
/// nest in which the ACC/OUT tile remains live across all iterations of the
/// innermost loop, whereas the LHS and RHS operands live for a single iteration
/// and do not require the entire tiles to be simultaneously resident in
/// registers.
/// The base element type used is the element type of the output
/// vector under the assumption the operand types with smaller bitwidths
/// will be promoted to the output type and thus require more registers for the
/// same number of elements.
/// TODO: It might be worth extending the heuristic to consider target
/// architecture features and operand types as well, e.g. for AArch64 FEAT_I8MM
/// we might want to consider tile sizes that are multiples of 2x8.
static void getMatmulVectorSizesUsingFillRegisterFileHeuristic(
    mlir::FunctionOpInterface entryPointFn, linalg::LinalgOp op,
    int64_t vectorSize, SmallVectorImpl<int64_t> &sizes,
    SmallVectorImpl<bool> &scalableSizeFlags) {
  assert(sizes.empty() && "Pre-condition enforced by caller");

  // Check we have a (batch) matrix multiplication.
  FailureOr<linalg::ContractionDimensions> cDims =
      linalg::inferContractionDims(op);
  if (failed(cDims) || cDims->m.size() != 1 || cDims->n.size() != 1 ||
      cDims->k.size() != 1) {
    return;
  }
  if ((cDims->batch.size() == 0 &&
       (cDims->m[0] != 0 || cDims->n[0] != 1 || cDims->k[0] != 2)) ||
      (cDims->batch.size() == 1 &&
       (cDims->m[0] != 1 || cDims->n[0] != 2 || cDims->k[0] != 3))) {
    return;
  }

  // Find the output element type of the matmul.
  Type outputEltType = getElementTypeOrSelf(op->getResultTypes()[0]);
  if (!outputEltType.isSignlessIntOrFloat()) {
    return;
  }

  constexpr int64_t byteSizeInBits = 8;
  int64_t outBitWidth = outputEltType.getIntOrFloatBitWidth();
  int64_t outNumElements =
      (getNativeVectorSizeInBytes(entryPointFn) * byteSizeInBits) / outBitWidth;

  // Numbers picked experimentally for a range of element types.
  constexpr int64_t m = 8, n = 2, k = 1;

  // Multiply "horizontal" extents by the number of elements that fit in a
  // vector register.
  sizes.append({m, n * outNumElements, k * outNumElements});

  // Mark N dimension as scalable, if doing scalable vectorization.
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  scalableSizeFlags.resize(3, false);
  if (isScalableVectorizationEnabled() &&
      (hasAnySVEFeature(targetAttr.getConfiguration()) ||
       (hasSMEFeature(targetAttr.getConfiguration()) &&
        isArmStreamingForced()))) {
    scalableSizeFlags[1] = true;
  }
}

/// Utility to compute the tile sizes for RISC-V Vector.
/// For now, it only supports nonWideningLinalgElementType float.
/// TileSize is set to m = 7, n = maxNumberElementsForLMUL4, and k = 1.
///
/// Example: for an pure f32-matmul and a 512-bit vector register.
/// nativeVectorSize is equal to VLEN * LMUL2 / 8, so it's 128.
/// maxNumberElementsForLMUL4 = 128 * 2 * 8 / 32 = 64.
///
/// TODO: Currently it only supports for nonWideningLinalgElementType.
static void
getMatmulRISCVVectorSizes(mlir::FunctionOpInterface entryPointFn,
                          linalg::LinalgOp op, int64_t vectorSize,
                          SmallVectorImpl<int64_t> &sizes,
                          SmallVectorImpl<bool> &scalableSizeFlags) {
  if (sizes.empty()) {
    getDefaultMatmulVectorSizes(op, vectorSize, sizes, scalableSizeFlags);
  }
  // TODO: support widening matmul.
  // Determines n dimension tile size with VLEN for
  // nonWideningLinalgElementType.
  FailureOr<Type> elementType = nonWideningLinalgElementType(op);
  if (failed(elementType)) {
    return;
  }

  // nativeVectorSize is calculated with VLEN and LMUL=2.
  int64_t nativeVectorSize = getNativeVectorSizeInBytes(entryPointFn);
  int64_t elementSize;
  if (elementType->isF16()) {
    elementSize = 16;
  } else if (elementType->isF32()) {
    elementSize = 32;
  } else if (elementType->isF64()) {
    elementSize = 64;
  } else {
    // TODO: support int data type
    return;
  }
  FailureOr<linalg::ContractionDimensions> cDims =
      linalg::inferContractionDims(op);
  if (failed(cDims) || cDims->m.size() != 1) {
    return;
  }
  // Use 7 x lmul4 to fully utilize vector registers.
  sizes[0] = 7;
  // Calculate tile size for the main vector dimension (N).
  constexpr int64_t kByteSizeInBits = 8;
  int64_t maxNumberElementsForLMUL4 =
      (nativeVectorSize * 2 * kByteSizeInBits) / elementSize;
  sizes[1] = maxNumberElementsForLMUL4;
  sizes[2] = 1;
  ArrayRef<int64_t> lhsShape = op.getShape(op.getDpsInputOperand(0));
  // If m = 1, set tile size to 1 x lmul8
  if (lhsShape[cDims->m[0]] == 1) {
    sizes[0] = 1;
    sizes[1] *= 2;
  }
}

/// Utility to compute the tile sizes for AArch64 SME. Unlike other targets, the
/// tile sizes picked here must exactly match multiples of the SME hardware
/// virtual tiles, as there is currently no support for lowering non-standard
/// shapes.
static void
getMatmulAArch64SMEVectorSizes(linalg::LinalgOp op,
                               SmallVectorImpl<int64_t> &sizes,
                               SmallVectorImpl<bool> &scalableSizeFlags) {
  // Double-check the operation is one that is supported for lowering to ArmSME.
  Operation *rawOp = op.getOperation();
  if (!(IREE::LinalgExt::isPureMatmul(rawOp) ||
        isa<linalg::MatmulTransposeAOp>(rawOp))) {
    return;
  }

  auto elementType = nonWideningLinalgElementType(op);
  if (failed(elementType)) {
    return;
  }

  // TODO(macdue): Come up with some heuristics to pick the appropriate tiling
  // for SME, i.e. optimal layout based on static sizes.

  if (elementType->isF32()) {
    // Tile for [8]x[8], this results in equal loads from both the A and B
    // matrices and will use all four [4]x[4] 32-bit SME accumulators.
    sizes.append({8, 8, 1});
    scalableSizeFlags.append({true, true, false});
  }

  if (elementType->isF64()) {
    // Tile for [4]x[8], this results in loading twice as much from matrix B
    // than and will use all eight [2]x[2] 64-bit SME accumulators.
    // The B dimension is larger as it is known to be contiguous.
    sizes.append({4, 8, 1});
    scalableSizeFlags.append({true, true, false});
  }

  // TODO(macdue): Other element types (there is little support for anything
  // other than f32 and f64 yet).
}

/// Main utility to compute the vectorization/unrolling tile sizes.
static SizesAndScalableFlags
getMatmulVectorSizes(mlir::FunctionOpInterface entryPointFn,
                     linalg::LinalgOp op, int64_t vectorSize,
                     bool isQuantized) {
  SmallVector<int64_t> matmulTileSizes;
  SmallVector<bool> matmulScalableFlags;
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);

  // TODO: Compute vector tile sizes using heuristics.

  if (targetAttr && isAArch64(targetAttr.getConfiguration())) {
    if (isScalableVectorizationEnabled() && !clDisableArmSMETiling &&
        hasSMEFeature(targetAttr.getConfiguration())) {
      // Note: This may not pick any sizes (which will fallback to the scalable
      // vectorization heuristics below).
      getMatmulAArch64SMEVectorSizes(op, matmulTileSizes, matmulScalableFlags);
    }

    // Try to maximize the vector register utilization for all the matmul
    // element types.
    if (matmulTileSizes.empty()) {
      getMatmulVectorSizesUsingFillRegisterFileHeuristic(
          entryPointFn, op, vectorSize, matmulTileSizes, matmulScalableFlags);
    }
  }

  if (targetAttr && isRISCV(targetAttr.getConfiguration()) &&
      hasAnyVFeature(targetAttr.getConfiguration())) {
    // Use default tile size for matmul_transpose_b &
    // batch_matmul_transpose_b to avoid performance drop.
    if (!isa<linalg::MatmulTransposeBOp, linalg::BatchMatmulTransposeBOp>(
            op.getOperation())) {
      // Try to maximize the vector register utilization rate for matmul.
      getMatmulRISCVVectorSizes(entryPointFn, op, vectorSize, matmulTileSizes,
                                matmulScalableFlags);
    }
  }

  // If tile sizes were not computed by previous heuristics, use default
  // hard-coded tile sizes.
  if (matmulTileSizes.empty()) {
    getDefaultMatmulVectorSizes(op, vectorSize, matmulTileSizes,
                                matmulScalableFlags);
  }
  // Pad the scalable flags with false to match the tile sizes.
  matmulScalableFlags.resize(matmulTileSizes.size());

  SmallVector<int64_t> tileSizes;
  SmallVector<bool> scalableTileFlags;
  unsigned numLoops = op.getNumLoops();
  if (numLoops > 3) {
    tileSizes.append(numLoops - 3, 1);
    tileSizes.append(matmulTileSizes.begin(), matmulTileSizes.end());
    scalableTileFlags.append(numLoops - 3, false);
    scalableTileFlags.append(matmulScalableFlags.begin(),
                             matmulScalableFlags.end());
  } else {
    tileSizes.append(matmulTileSizes.begin() + (3 - numLoops),
                     matmulTileSizes.end());
    scalableTileFlags.append(matmulScalableFlags.begin() + (3 - numLoops),
                             matmulScalableFlags.end());
  }

  // For proper 2-D or higher order matmuls, make sure we don't use a tile size
  // greater than the static dim size for dims that are only unrolled, i.e., N
  // and batch dims.

  int numScalableDims = llvm::count(scalableTileFlags, true);
  SmallVector<int64_t> staticShape = op.getStaticLoopRanges();
  if (numLoops >= 3) {
    for (int i = 0; i < (numLoops - 2); ++i) {
      int64_t dimSize = staticShape[i];
      int64_t tileSize = tileSizes[i];
      if (tileSize == 0 || ShapedType::isDynamic(dimSize)) {
        continue;
      }
      // Ad-hoc: Don't attempt to resize scalable tiles when numScalableDims
      // >= 2. For ArmSME (the only current user of 2D scalable vectors), tile
      // sizes must match SME tiles (and cannot be arbitrarily resized).
      if (numScalableDims >= 2 && scalableTileFlags[i]) {
        continue;
      }
      tileSizes[i] = std::min(tileSize, dimSize);
    }
  }

  LDBG() << "Matmul vector sizes: " << tileSizes;
  LDBG() << "Matmul vector scalable flags: " << scalableTileFlags;
  return std::make_pair(tileSizes, scalableTileFlags);
}

/// Adjust cache-level tile sizes based on the op shape.
static SmallVector<int64_t>
getMatmulCacheTileSizesForShape(ArrayRef<int64_t> inputTileSizes,
                                ArrayRef<int64_t> inputShape) {
  // Make sure the tile sizes are not larger than the dim sizes.
  int numDims = inputShape.size();
  SmallVector<int64_t> outputTileSizes(numDims);
  for (int i = 0, end = numDims; i < end; ++i) {
    outputTileSizes[i] =
        (ShapedType::isDynamic(inputShape[i]) || inputShape[i] == 0)
            ? inputTileSizes[i]
            : std::min(inputTileSizes[i], inputShape[i]);
  }

  // TODO: Enable caching for reduction dims.
  outputTileSizes.back() = 0;

  return outputTileSizes;
}

/// Returns true if it matches setContractionRootConfig's expectations. It could
/// break compilation as IREE is transiting to generalize matmul in
/// linalg.generic form, so some operations are not expected.
static bool meetLegacyContractionOpInterface(linalg::LinalgOp linalgOp) {
  SmallVector<unsigned> dims;
  linalgOp.getReductionDims(dims);
  return dims.size() == 1 && dims[0] == linalgOp.getNumLoops() - 1;
}

/// Sets the lowering configuration for dispatch region with root op that
/// implements the contraction operation interface.
static LogicalResult
setContractionRootConfig(mlir::FunctionOpInterface entryPointFn,
                         linalg::LinalgOp linalgOp) {
  assert(!getLoweringConfig(linalgOp) && "expected lowering_config is not set");
  assert(meetLegacyContractionOpInterface(linalgOp) &&
         "expected to have exactly one reduction dim, and it is the innermost "
         "dim");
  // Consider all element types and use the smallest vector size. The tiling
  // sizes are chosen based on the vector size.
  auto lhsShapedType =
      cast<ShapedType>(linalgOp.getDpsInputOperand(0)->get().getType());
  auto rhsShapedType =
      cast<ShapedType>(linalgOp.getDpsInputOperand(1)->get().getType());
  auto resShapedType =
      cast<ShapedType>(linalgOp.getDpsInitOperand(0)->get().getType());
  int64_t vectorSize = getVectorSize(entryPointFn, lhsShapedType);
  vectorSize = std::min(vectorSize, getVectorSize(entryPointFn, rhsShapedType));
  vectorSize = std::min(vectorSize, getVectorSize(entryPointFn, resShapedType));
  bool isQuantized =
      lhsShapedType.getElementType() != resShapedType.getElementType();

  auto [vecTileSizes, vecScalableFlags] =
      getMatmulVectorSizes(entryPointFn, linalgOp, vectorSize, isQuantized);

  auto vecPreProcStrategy = getVectorPreProcStrategy(linalgOp);
  bool usePeelingPipeline =
      vecPreProcStrategy == VectorPreProcStrategy::Peeling;

  LDBG() << "Vector pre-processing strategy: " << vecPreProcStrategy;

  DistributionHeuristicConfig distConfig;
  unsigned numLoops = linalgOp.getNumLoops();
  distConfig.maxTileSizes.resize(numLoops, clDefaultDistTileSize);
  distConfig.allowIncompleteTile =
      vecPreProcStrategy != VectorPreProcStrategy::None;
  distConfig.vectorSizeHints.resize(numLoops, vectorSize);
  bool isBM = isa<linalg::BatchMatmulOp>(linalgOp.getOperation());
  if (isBM) {
    distConfig.maxTileSizes[0] = 1;
    distConfig.vectorSizeHints[0] = 1;
  }

  // Compute cache-level tile sizes. Cache a dimension only if there are
  // enough iterations.
  SmallVector<int64_t> cacheTileSizes;
  cacheTileSizes = getDefaultMatmulCacheSizes(linalgOp, isQuantized);
  cacheTileSizes = getMatmulCacheTileSizesForShape(
      cacheTileSizes, linalgOp.getStaticLoopRanges());

  // Choose the next non-zero tile size immediately after the distribution
  // level to help compute the distribution tile sizes.
  for (auto [cacheTileSize, vecTileSize] :
       llvm::zip_equal(cacheTileSizes, vecTileSizes)) {
    int64_t minTileSize = cacheTileSize != 0 ? cacheTileSize : vecTileSize;
    distConfig.minTileSizes.push_back(minTileSize);
  }
  // FIXME: Apply maxTileSize modification for all targets.
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  if (targetAttr && isRISCV(targetAttr.getConfiguration()) &&
      hasAnyVFeature(targetAttr.getConfiguration())) {
    LDBG() << "RISC-V Aggressive Distribution: " << clEnableRiscvAggressiveDist;
    for (auto loopNum :
         llvm::seq<unsigned>(static_cast<unsigned>(isBM), numLoops)) {
      if (clEnableRiscvAggressiveDist) {
        if (distConfig.maxTileSizes[loopNum] <=
            distConfig.minTileSizes[loopNum]) {
          distConfig.maxTileSizes[loopNum] =
              2 * distConfig.minTileSizes[loopNum];
        }
      } else {
        distConfig.maxTileSizes[loopNum] = std::max(
            distConfig.maxTileSizes[loopNum], distConfig.minTileSizes[loopNum]);
      }
    }
  }
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(linalgOp, distConfig);

  // TODO: We set cache tile sizes to the distribution sizes for now (no-op) to
  // make sure there are no performance changes. This will let us change the
  // distribution sizes while still preserving the cache behavior of the
  // original sizes. When we set proper sizes, we should call again
  // `getMatmulCacheTileSizesForShape(cacheTileSizes, distTileSizes);` here as
  // the `getDefaultDistributedLevelTileSizes` above may return sizes that are
  // smaller than `minTileSizes`, so we have to adjust the cache sizes again.
  cacheTileSizes = distTileSizes;

  LDBG() << "Distribution tile sizes: " << distTileSizes;
  LDBG() << "Cache tile sizes: " << cacheTileSizes;
  LDBG() << "Vector tile sizes: " << vecTileSizes;
  LDBG() << "Vector scalable tile flags: " << vecScalableFlags;
  LDBG() << "Vector size: " << vectorSize;

  if (usePeelingPipeline) {
    return setMatmulPeelingRootConfig(entryPointFn, linalgOp, distTileSizes,
                                      cacheTileSizes, vecScalableFlags,
                                      vecTileSizes, vectorSize);
  }

  return setMatmulRootConfig(entryPointFn, linalgOp, distTileSizes,
                             vecScalableFlags, vecTileSizes, vectorSize,
                             vecPreProcStrategy);
}

// Utility function to return the result inner tile sizes associated with the
// mmt4d op. I.e. returns the M0 and N0 dimensions of the result shape
// BxM1xN1xM0xN0. It also explicitly checks for scalable dimensions of the form
// %cst * vscale, returns the constant and sets the scalable flag of the
// corresponding dimension to true. For example, if we have the inner tile sizes
// [8, 8*vscale], this method returns [8, 8] as tile sizes and [false, true] as
// scalable flags.
// TODO: By using the IterationDimTracker, extend the logic to
// infer all inner tile sizes - including the inner K dimension, if possible.
static std::optional<SizesAndScalableFlags>
getMmt4dInnerTileSizes(linalg::LinalgOp op) {
  Value destValue = op.getDpsInitOperand(0)->get();
  ArrayRef<int64_t> destShape =
      cast<ShapedType>(destValue.getType()).getShape();
  // In case of static tiles, we just return the last two dim sizes.
  if (ShapedType::isStaticShape(destShape)) {
    return SizesAndScalableFlags{destShape.take_back(2),
                                 IREE::Codegen::ScalableTileFlags(2, false)};
  }
  Operation *destOp = destValue.getDefiningOp();
  SmallVector<OpFoldResult> innerDims;
  // Currently, the only init tensor of the mmt4d seems to be linalg.fill ops
  // or the bindings. Otherwise, bail out.
  // TODO: implement ShapeAwareOpInterface for tensor.empty and track the IR
  // until it reaches an operation that implements that interface instead of
  // hard-coding these ops.
  if (!isa_and_present<linalg::FillOp, IREE::TensorExt::DispatchTensorLoadOp>(
          destOp)) {
    LDBG() << "Mmt4d with non-fill or tensor load init buffer, cannot infer "
              "inner tile sizes!";
    return std::nullopt;
  }
  if (auto fillOp = dyn_cast<linalg::FillOp>(destOp)) {
    auto emptyOp = dyn_cast<tensor::EmptyOp>(
        fillOp.getDpsInitOperand(0)->get().getDefiningOp());
    if (!emptyOp) {
      LDBG() << "Could not infer inner tile sizes of a scalable mmt4d op!";
      return std::nullopt;
    }
    innerDims = emptyOp.getMixedSizes();
  }
  if (auto loadOp = dyn_cast<IREE::TensorExt::DispatchTensorLoadOp>(destOp)) {
    innerDims = loadOp.getMixedSizes();
  }
  // We only need the innermost M0 and N0 dims.
  innerDims.erase(innerDims.begin(), innerDims.end() - 2);
  return getScalableTileSizesAndFlags(innerDims);
}

// Adjusts the tile sizes and scalable flags for SVE in-place.
// Returns false if it does not need to adjust tile sizes.
static bool adjustVectorSizesForScalableVectorization(
    linalg::LinalgOp op, DictionaryAttr targetConfig, int64_t m0, int64_t n0,
    SmallVectorImpl<int64_t> &vecTileSizes,
    IREE::Codegen::ScalableTileFlags &vecScalableTileFlags) {
  int64_t mmt4dDimBase = isa<linalg::BatchMmt4DOp>(op) ? 1 : 0;
  std::optional<SizesAndScalableFlags> scalableInnerTilesAndFlags =
      getMmt4dInnerTileSizes(op);
  if (!scalableInnerTilesAndFlags) {
    LDBG() << "Scalable tile sizes cannot be inferred!";
    return false;
  }
  // TODO: Enable materialization and add corresponding mechanisms for SME.
  if (hasSMEFeature(targetConfig) && !clDisableArmSMETiling) {
    LDBG() << "SME is not supported yet!";
    return false;
  }
  if ((hasAnySVEFeature(targetConfig) || hasAnyVFeature(targetConfig)) &&
      ShapedType::isDynamic(n0)) {
    // Set the corresponding scalable tile size and flag for the inner N
    // dimension, i.e. n1 from the iteration domain ([b, ], m0, n0, k0, m1, n1,
    // k1). The inner M dimension is not considered here, because SVE/RVV
    // currently only make the N dimension scalable.
    vecTileSizes[mmt4dDimBase + 4] =
        scalableInnerTilesAndFlags.value().first[1];
    vecScalableTileFlags[mmt4dDimBase + 4] =
        scalableInnerTilesAndFlags.value().second[1];
    return true;
  }
  return false;
}

// Given a positive integer `n`, returns the positive divisors of `n`, sorted
// by increasing value.
//
// The current single user (selectMatmulWorkgroupTile) does not strongly rely
// on the sorting. The sorting only affects tie-breaks in its selection of a
// tile candidate, as the first tile considered takes precedence in case of a
// tie. The purpose of sorting is thus only to prevent implementation changes
// in this function from resulting in observable differences. It's also cheap
// anyway.
static SmallVector<int64_t> getDivisors(int64_t n) {
  SmallVector<int64_t> divisors;
  for (int64_t i = 1; i * i <= n; ++i) {
    if (n % i != 0) {
      continue;
    }
    divisors.push_back(i);
    if (i != n / i) {
      divisors.push_back(n / i);
    }
  }
  llvm::sort(divisors);
  return divisors;
}

/// A matmul in the form the workgroup tile cost model below consumes: a grid
/// of `numTilesM x numTilesN` inner tiles of `m0 x n0` elements, reduced over
/// a K extent that no workgroup tile splits.
///
/// Both users of the model already speak these units.
/// `getMmt4dLoweringConfig` has them directly: its inner tiles are the
/// M0/N0/K0 vector tiles and its iteration bounds are M1 and N1.
/// `selectInnerTiledDistribution` reads its inner-tile extents off the op's
/// `data_tiled_mma_layout` kind and gets its bounds from the iter domain.
struct MatmulTileModel {
  /// Iteration bounds, in inner tiles.
  int64_t numTilesM;
  int64_t numTilesN;
  /// Inner-tile extents, in elements.
  int64_t m0;
  int64_t n0;
  /// Reduction extent, in elements (mmt4d's `k1 * k0`). K is never
  /// distributed, so every workgroup tile spans it in both operands. That is
  /// what bounds the tile for large-K matmuls, not the accumulator footprint.
  int64_t kElements;
  /// Element sizes, in bits.
  int lhsTypeBits;
  int rhsTypeBits;
  int accTypeBits;
  /// Batches covered by one workgroup tile. The footprint counts the LHS, RHS
  /// and accumulator tiles of each of them.
  int64_t batchTileSize = 1;
};

/// Cost of a workgroup covering `tilesM x tilesN` inner tiles of `model`: the
/// bytes of LHS and RHS it traverses, weighted by how badly the resulting
/// workgroup count underfills the requested thread count. Each matrix is
/// traversed once per workgroup tile of the opposite matrix.
static int64_t evalMatmulTileCost(const MatmulTileModel &model, int64_t tilesM,
                                  int64_t tilesN) {
  int64_t numWorkgroupsM = llvm::divideCeil(model.numTilesM, tilesM);
  int64_t numWorkgroupsN = llvm::divideCeil(model.numTilesN, tilesN);
  int64_t M = model.m0 * model.numTilesM;
  int64_t N = model.n0 * model.numTilesN;
  int64_t traversalCost = numWorkgroupsN * M * model.lhsTypeBits +
                          numWorkgroupsM * N * model.rhsTypeBits;
  // Penalize failing to use the requested number of threads due to few tiles.
  int64_t underutilizationCost = std::max<int64_t>(
      1, clNumberOfRuntimeThreads / (numWorkgroupsM * numWorkgroupsN));
  return traversalCost * underutilizationCost;
}

/// Whether a workgroup covering `tilesM x tilesN` inner tiles in each of its
/// `model.batchTileSize` batches keeps its LHS, RHS and accumulator footprint
/// within the
/// `--iree-llvmcpu-matmul-tile-bytes` budget. Fitting a whole matrix in a
/// single workgroup tile is worth going a little over budget, since it removes
/// re-traversals entirely.
static bool matmulTileFitsBudget(const MatmulTileModel &model, int64_t tilesM,
                                 int64_t tilesN) {
  int64_t numWorkgroupsM = llvm::divideCeil(model.numTilesM, tilesM);
  int64_t numWorkgroupsN = llvm::divideCeil(model.numTilesN, tilesN);
  int64_t lhsBytes =
      tilesM * model.m0 * model.kElements * model.lhsTypeBits / 8;
  int64_t rhsBytes =
      tilesN * model.n0 * model.kElements * model.rhsTypeBits / 8;
  int64_t accBytes =
      tilesM * model.m0 * tilesN * model.n0 * model.accTypeBits / 8;
  if (numWorkgroupsM == 1) {
    lhsBytes *= clMatmulTileUndercountWholeMatrix;
  }
  if (numWorkgroupsN == 1) {
    rhsBytes *= clMatmulTileUndercountWholeMatrix;
  }
  if (numWorkgroupsM == 1 && numWorkgroupsN == 1) {
    accBytes *= clMatmulTileUndercountWholeMatrix;
  }
  return model.batchTileSize * (lhsBytes + rhsBytes + accBytes) <=
         clMatmulTileBytes;
}

/// Picks how many inner tiles one workgroup should cover along M and N.
///
/// Candidates are the divisors of the two iteration bounds: a tile that does
/// not divide its extent needs peeling or masking, and a remainder tile of
/// fewer than a full row of inner tiles is not the single-tile shape the
/// vector lowering expects. Choosing in tile *counts*, never in element
/// counts, also makes inner-tile alignment free: a workgroup tile can never
/// split an inner tile.
///
/// Among the candidates that fit `matmulTileFitsBudget`, the one minimizing
/// `evalMatmulTileCost` wins. The baseline is one inner tile per workgroup, so
/// a search that finds nothing better leaves exactly that behavior.
///
/// A non-positive M or N iteration bound has no work to distribute, and would
/// divide the thread count by a zero workgroup count in the underutilization
/// term, so it takes the baseline without searching.
static std::pair<int64_t, int64_t>
selectMatmulWorkgroupTile(const MatmulTileModel &model) {
  int64_t selectedTilesM = 1;
  int64_t selectedTilesN = 1;
  if (model.numTilesM <= 0 || model.numTilesN <= 0) {
    return {selectedTilesM, selectedTilesN};
  }
  int64_t selectedCost =
      evalMatmulTileCost(model, selectedTilesM, selectedTilesN);
  const SmallVector<int64_t> divisorsOfM = getDivisors(model.numTilesM);
  const SmallVector<int64_t> divisorsOfN = getDivisors(model.numTilesN);
  for (int64_t tilesM : divisorsOfM) {
    for (int64_t tilesN : divisorsOfN) {
      if (!matmulTileFitsBudget(model, tilesM, tilesN)) {
        continue;
      }
      int64_t candidateCost = evalMatmulTileCost(model, tilesM, tilesN);
      if (candidateCost < selectedCost) {
        selectedCost = candidateCost;
        selectedTilesM = tilesM;
        selectedTilesN = tilesN;
      }
    }
  }
  return {selectedTilesM, selectedTilesN};
}

/// Whether a `linalg.unpack` user of `op` moves the batch dim, source dim 0, to
/// the innermost dim of its destination.
static bool isBatchUnpackedInnermost(Operation *op) {
  return llvm::any_of(op->getUsers(), [op](Operation *user) {
    auto unpackOp = dyn_cast<linalg::UnPackOp>(user);
    if (!unpackOp || unpackOp.getSource().getDefiningOp() != op) {
      return false;
    }
    ArrayRef<int64_t> outerDimsPerm = unpackOp.getOuterDimsPerm();
    return !outerDimsPerm.empty() &&
           outerDimsPerm.front() == unpackOp.getDestRank() - 1;
  });
}

static IREE::Codegen::LoweringConfigAttrInterface
getMmt4dLoweringConfig(Operation *op, Value lhs, Value rhs, Value acc,
                       int mmt4dDimBase, DictionaryAttr targetConfig,
                       int64_t m0, int64_t n0, int64_t k0, int64_t m1,
                       int64_t n1, int64_t k1) {
  const ShapedType lhsType = cast<ShapedType>(lhs.getType());
  const ShapedType rhsType = cast<ShapedType>(rhs.getType());
  const ShapedType accType = cast<ShapedType>(acc.getType());
  const int lhsTypeBits = lhsType.getElementTypeBitWidth();
  const int rhsTypeBits = rhsType.getElementTypeBitWidth();
  const int accTypeBits = accType.getElementTypeBitWidth();

  auto tilingOp = cast<TilingInterface>(op);
  SmallVector<int64_t> distTileSizes(tilingOp.getLoopIteratorTypes().size(), 0);
  // If the batch dim is unpacked innermost, do not split it across workgroups.
  // We don't want multiple workgroups writing a strided part of cache lines.
  int64_t batchTileSize = 1;
  if (mmt4dDimBase == 1) {
    int64_t batchSize = lhsType.getDimSize(0);
    if (ShapedType::isStatic(batchSize) && isBatchUnpackedInnermost(op)) {
      batchTileSize = batchSize;
    }
    distTileSizes[0] = batchTileSize;
  }
  //
  // Part 1: set the vectorization tile sizes, vecTileSizes.
  // Normally these are just the M0, N0, K0 dimension sizes, as long as these
  // are static. The difficulty is the possibility of dynamic tile sizes, which
  // currently occurs with Arm SVE. In that case, these dimensions need to be
  // resolved to static upper bounds. This needs to happen before we get to
  // distribution tiles (Part 2) because the latter depends on the vectorization
  // tile sizes.
  //

  unsigned numLoops = tilingOp.getLoopIteratorTypes().size();
  SmallVector<int64_t> vecTileSizes(numLoops, 1);
  assert(vecTileSizes.size() == mmt4dDimBase + 6);
  vecTileSizes[mmt4dDimBase + 3] = m0;
  vecTileSizes[mmt4dDimBase + 4] = n0;
  vecTileSizes[mmt4dDimBase + 5] = k0;
  IREE::Codegen::ScalableTileFlags vecScalableTileFlags(mmt4dDimBase + 6,
                                                        false);
  bool scalableTilesFound = false;
  // If scalable vectorization is enabled, adjust the vector tile sizes and the
  // corresponding scalable flags.
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
      linalgOp && targetConfig && isScalableVectorizationEnabled()) {
    scalableTilesFound = adjustVectorSizesForScalableVectorization(
        linalgOp, targetConfig, m0, n0, vecTileSizes, vecScalableTileFlags);
  }
  // In the existence of scalable tiles, we do not yet support limiting vector
  // sizes as this assumes static tile sizes.
  // TODO: extend this mechanism to handle _scalable_ tile sizes as well.
  if (!scalableTilesFound) {
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      limitVectorTileSizes(linalgOp, vecTileSizes);
    }
  }
  // Query back the final M0, N0, K0 values.
  m0 = vecTileSizes[mmt4dDimBase + 3];
  n0 = vecTileSizes[mmt4dDimBase + 4];
  k0 = vecTileSizes[mmt4dDimBase + 5];
  // By now, if any of these is still dynamic, that's an internal bug.
  assert(!ShapedType::isDynamic(m0) && !ShapedType::isDynamic(n0) &&
         !ShapedType::isDynamic(k0));

  //
  // Part 2: set the distribution tile sizes, distTileSizes.
  // These are tilings along the M1, N1, K1 dimensions. We do not currently tile
  // the K (reduction) dimension on CPU, so this is effectively only the tilings
  // of the M1 and N1 dimensions, picked by the shared cost model in
  // `selectMatmulWorkgroupTile`.
  //

  if (ShapedType::isDynamic(m1)) {
    m1 = kTypicalDynamicSize / m0;
  }
  if (ShapedType::isDynamic(n1)) {
    n1 = kTypicalDynamicSize / n0;
  }
  if (ShapedType::isDynamic(k1)) {
    k1 = kTypicalDynamicSize / k0;
  }
  // By now, all 6 size parameters {M,N,K}{0,1} are static.
  assert(!ShapedType::isDynamic(m1) && !ShapedType::isDynamic(n1) &&
         !ShapedType::isDynamic(k1));

  MatmulTileModel model;
  model.numTilesM = m1;
  model.numTilesN = n1;
  model.m0 = m0;
  model.n0 = n0;
  model.kElements = k1 * k0;
  model.lhsTypeBits = lhsTypeBits;
  model.rhsTypeBits = rhsTypeBits;
  model.accTypeBits = accTypeBits;
  model.batchTileSize = batchTileSize;
  auto [selectedTileM, selectedTileN] = selectMatmulWorkgroupTile(model);

  // Finally store the preferred tile shape.
  distTileSizes[mmt4dDimBase + 0] = selectedTileM;
  distTileSizes[mmt4dDimBase + 1] = selectedTileN;

  LoweringConfigGenerator generator(op);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes, vecScalableTileFlags);
  return generator.generateCPULoweringConfig();
}

static IREE::Codegen::LoweringConfigAttrInterface
getMmt4dLoweringConfig(linalg::LinalgOp op, DictionaryAttr targetConfig) {
  Value lhs = op.getDpsInputs()[0];
  Value rhs = op.getDpsInputs()[1];
  Value acc = op.getDpsInits()[0];
  const auto lhsShape = cast<ShapedType>(lhs.getType()).getShape();
  const auto rhsShape = cast<ShapedType>(rhs.getType()).getShape();
  const int mmt4dDimBase = isa<linalg::BatchMmt4DOp>(op) ? 1 : 0;
  return getMmt4dLoweringConfig(
      op, lhs, rhs, acc, mmt4dDimBase, targetConfig, lhsShape[mmt4dDimBase + 2],
      rhsShape[mmt4dDimBase + 2], lhsShape[mmt4dDimBase + 3],
      lhsShape[mmt4dDimBase + 0], rhsShape[mmt4dDimBase + 0],
      lhsShape[mmt4dDimBase + 1]);
}

/// Sets the lowering configuration for dispatch region for linalg.mmt4d
/// root op
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::Mmt4DOp mmt4dOp) {
  assert(!getLoweringConfig(mmt4dOp) && "expected lowering_config is not set");
  IREE::HAL::ExecutableTargetAttr targetAttr =
      IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  DictionaryAttr targetConfig =
      targetAttr ? targetAttr.getConfiguration() : nullptr;
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, mmt4dOp, getMmt4dLoweringConfig(mmt4dOp, targetConfig),
      getCPUTranslationInfo(mmt4dOp.getContext(),
                            CPUPipeline::Mmt4dTilingExpert));
}

/// Sets the lowering configuration for dispatch region for linalg.batch_mmt4d
/// root op
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::BatchMmt4DOp batchMmt4dOp) {
  assert(!getLoweringConfig(batchMmt4dOp) &&
         "expected lowering_config is not set");
  IREE::HAL::ExecutableTargetAttr targetAttr =
      IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  DictionaryAttr targetConfig =
      targetAttr ? targetAttr.getConfiguration() : nullptr;
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, batchMmt4dOp,
      getMmt4dLoweringConfig(batchMmt4dOp, targetConfig),
      getCPUTranslationInfo(batchMmt4dOp.getContext(),
                            CPUPipeline::Mmt4dTilingExpert));
}

static bool isPackMatmulLHS(linalg::PackOp op) {
  // linalg.batch_matmul LHS shape
  if (op.getSourceRank() == 3 && op.getInnerDimsPos().size() == 2 &&
      op.getInnerDimsPos()[0] == 1 && op.getInnerDimsPos()[1] == 2) {
    return true;
  }
  // linalg.matmul LHS shape
  return op.getSourceRank() == 2 && op.getInnerDimsPos().size() == 2 &&
         op.getInnerDimsPos()[0] == 0 && op.getInnerDimsPos()[1] == 1;
}

/// Returns vectorization tile sizes for a pack op. It is driven by pack op
/// configurations and target CPU features.
static SmallVector<int64_t>
getPackVectorTileSizes(mlir::FunctionOpInterface entryPointFn,
                       linalg::PackOp op) {
  SmallVector<int64_t> tileSizes(op.getSourceRank(), 1);
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  int64_t vectorSize = getVectorSize(entryPointFn, op.getSourceType());
  if (!targetAttr || !hasAVX512fFeature(targetAttr.getConfiguration()) ||
      !isPackMatmulLHS(op)) {
    return tileSizes;
  }
  if (op.getSourceType().getElementType().isF32()) {
    tileSizes.back() = vectorSize;
  }
  // TODO(#16314): Generate efficient tile sizes for non-f32 cases.
  if (op.getSourceType().getElementType().isF16()) {
    // We adjust the vector size to half to use the same lowering strategy as
    // f32.
    tileSizes.back() = vectorSize / 2;
  }
  return tileSizes;
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::PackOp op) {
  assert(!getLoweringConfig(op) && "expected lowering_config is not set");

  int srcRank = op.getSourceRank();
  SmallVector<int64_t> innerTiles = op.getStaticTiles();
  IREE::Codegen::ScalableTileFlags scalableFlags(innerTiles.size(), false);
  // Try to infer scalable tile sizes. This is a no-op in case of static inner
  // tiles or if dynamic tile sizes are found, but scalable tile sizes cannot be
  // inferred.
  if (auto sizesAndScalableFlags =
          getScalableTileSizesAndFlags(op.getMixedTiles())) {
    innerTiles = sizesAndScalableFlags->first;
    scalableFlags = sizesAndScalableFlags->second;
  }
  ArrayRef<int64_t> dimPos = op.getInnerDimsPos();
  int64_t vectorSize = getVectorSize(entryPointFn, op.getSourceType());

  DistributionHeuristicConfig distConfig;
  distConfig.maxTileSizes.resize(srcRank, clDefaultDistTileSize);
  distConfig.allowIncompleteTile = true;
  distConfig.vectorSizeHints.resize(srcRank, 1);
  for (auto pos : dimPos) {
    distConfig.vectorSizeHints[pos] = vectorSize;
  }
  // Note that, unlike the matmul ops itself (e.g. mmt4d), we do not take the
  // inner tile sizes into account here. As PackOp is an element-wise op, the
  // only reason to need multiple tiles is to distribute work to multiple
  // threads. Memory locality should not be a concern; if it were a concern,
  // that would be a codegen bug (suboptimal traversal within the tile).
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(op, distConfig);

  // Dynamic inner tiles lead to unbounded stack allocation (which is introduced
  // by tensor.pad op), so we do not decompose the cases. The x86 and risc-v
  // backends prefer to not decompose the ops.
  DictionaryAttr pipelineConfig;
  auto target = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  DictionaryAttr targetConfig = target ? target.getConfiguration() : nullptr;
  bool hasDynamicInnerTile =
      llvm::any_of(op.getMixedTiles(), llvm::IsaPred<Value>);
  if (!hasDynamicInnerTile && targetConfig && !isX86(targetConfig) &&
      !isRISCV(targetConfig)) {
    pipelineConfig = getPipelineConfWithDecompositionAttr(op.getContext());
  }

  // For scalable inner tiles, the distribution tile on the packed dim must be a
  // multiple of the largest possible inner tile (base * vscaleMax).
  int64_t vscaleMax = getVscaleMax(target);
  for (auto [pos, size, scalable] :
       llvm::zip_equal(dimPos, innerTiles, scalableFlags)) {
    if (!scalable || distTileSizes[pos] == 0 || ShapedType::isDynamic(size)) {
      continue;
    }
    distTileSizes[pos] = llvm::alignTo(distTileSizes[pos], size * vscaleMax);
  }

  SmallVector<int64_t> vecTileSizes = getPackVectorTileSizes(entryPointFn, op);
  LoweringConfigGenerator generator(op);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, op, loweringConfig,
      getCPUTranslationInfo(op.getContext(), CPUPipeline::DataTiling,
                            pipelineConfig));
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   linalg::UnPackOp op) {
  DistributionHeuristicConfig distConfig;
  distConfig.maxTileSizes.resize(op.getDestRank(), clDefaultDistTileSize);
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(op, distConfig);

  SmallVector<int64_t> innerTiles = op.getStaticTiles();
  IREE::Codegen::ScalableTileFlags scalableFlags(innerTiles.size(), false);
  // Try to infer scalable tile sizes and flags. This is a no-op in case of
  // static inner tiles or if dynamic tile sizes are found, but scalable tile
  // sizes and flags cannot be inferred.
  std::optional<SizesAndScalableFlags> sizesAndScalableFlags =
      getScalableTileSizesAndFlags(op.getMixedTiles());
  if (sizesAndScalableFlags) {
    innerTiles = sizesAndScalableFlags->first;
    scalableFlags = sizesAndScalableFlags->second;
  }
  // Align distribution tile sizes to inner tile sizes. For
  // scalable inner tiles, align to the largest possible inner tile
  // (base * vscaleMax) so the distribution tile stays a whole multiple of the
  // runtime inner tile for any vscale.
  ArrayRef<int64_t> dimPos = op.getInnerDimsPos();
  int64_t vscaleMax =
      getVscaleMax(IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn));
  for (auto [pos, size, scalable] :
       llvm::zip_equal(dimPos, innerTiles, scalableFlags)) {
    if (distTileSizes[pos] == 0 || ShapedType::isDynamic(size)) {
      continue;
    }
    int64_t multiplier = scalable ? vscaleMax : 1;
    distTileSizes[pos] = llvm::alignTo(distTileSizes[pos], size * multiplier);
  }

  SmallVector<int64_t> vecTileSizes(op.getDestRank(), 1);
  IREE::Codegen::ScalableTileFlags vecScalableFlags(op.getDestRank(), false);
  for (auto [pos, size, scalable] :
       llvm::zip_equal(dimPos, innerTiles, scalableFlags)) {
    if (ShapedType::isDynamic(size)) {
      continue;
    }
    vecTileSizes[pos] = size;
    vecScalableFlags[pos] = scalable;
  }

  // Dynamic inner tiles lead to unbounded stack allocation (which is introduced
  // by tensor.pad op), so we do not decompose the cases. The x86 and risc-v
  // backends, as well as the aarch64 backend in case of scalable inner tiles,
  // prefer to not decompose the ops.
  // TODO: Enable scalable vectorization of unpack ops and adjust the below
  // condition to account for dynamic and scalable inner tiles separately.
  DictionaryAttr pipelineConfig;
  auto target = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  bool hasDynamicOrScalableInnerTile =
      llvm::any_of(op.getMixedTiles(), llvm::IsaPred<Value>);
  if (!hasDynamicOrScalableInnerTile && target &&
      !isX86(target.getConfiguration()) &&
      !isRISCV(target.getConfiguration())) {
    pipelineConfig = getPipelineConfWithDecompositionAttr(op.getContext());
  }
  LoweringConfigGenerator generator(op);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes, vecScalableFlags);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, op, loweringConfig,
      getCPUTranslationInfo(op.getContext(), CPUPipeline::DataTiling,
                            pipelineConfig));
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::LinalgExt::OnlineAttentionOp attnOp) {
  FailureOr<IREE::LinalgExt::AttentionOpDetail> maybeOpInfo =
      IREE::LinalgExt::AttentionOpDetail::get(
          attnOp.getQueryMap(), attnOp.getKeyMap(), attnOp.getValueMap(),
          attnOp.getOutputMap());
  assert(succeeded(maybeOpInfo) && "failed to infer attention dims");
  auto opInfo = maybeOpInfo.value();

  SmallVector<int64_t> lbs, ubs;
  getRangeBounds(attnOp, lbs, ubs);

  LDBG() << "Online Attention Detail:";
  LDBG() << "Batch: " << llvm::interleaved_array(opInfo.getBatchDims());
  LDBG() << "M: " << llvm::interleaved_array(opInfo.getMDims());
  LDBG() << "K1: " << llvm::interleaved_array(opInfo.getK1Dims());
  LDBG() << "K2: " << llvm::interleaved_array(opInfo.getK2Dims());
  LDBG() << "N: " << llvm::interleaved_array(opInfo.getNDims());

  // Batch, M and N (parallel dimensions) are distributed on workgroups.
  DistributionHeuristicConfig config;
  int64_t vectorSize =
      getVectorSize(entryPointFn, attnOp.getOutput().getType());
  config.maxTileSizes.resize(opInfo.getDomainRank(), clDefaultDistTileSize);
  config.vectorSizeHints.resize(opInfo.getDomainRank(), vectorSize);
  // Distribute batch dimensions completely on workgroups (tile_size = 1).
  for (int batch : opInfo.getBatchDims()) {
    config.maxTileSizes[batch] = 1;
    config.vectorSizeHints[batch] = 1;
  }
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(attnOp, config);

  // Batch, M and N (parallel dimensions) are distributed on workgroups.
  SmallVector<int64_t> vecTileSizeBounds(attnOp.getIterationDomainRank());
  for (auto i : llvm::seq<int64_t>(0, vecTileSizeBounds.size())) {
    vecTileSizeBounds[i] = distTileSizes[i] ? distTileSizes[i] : ubs[i];
  }

  // K1 dimensions (head_dim) are typically small. Per AttentionOpDetail docs
  // (IndexingUtils.h), K1 is generally 64 or 128. When K1 is static and within
  // this typical range, we leave it untiled. However, for dynamic K1 or
  // unusually large K1, we must tile to avoid unbounded allocations.
  constexpr int64_t kTypicalK1Threshold = 128;
  SmallVector<int64_t> vecTileSizes(vecTileSizeBounds.size(), 1);
  for (int i : opInfo.getK1Dims()) {
    int64_t k1Size = ubs[i];
    if (ShapedType::isStatic(k1Size) && k1Size <= kTypicalK1Threshold) {
      vecTileSizes[i] = 0;
    }
  }
  for (auto i : llvm::seq<int64_t>(0, vecTileSizeBounds.size())) {
    if (vecTileSizes[i] == 0) {
      continue;
    }
    // TODO: Use native tile size here once bufferization is fixed for scf.
    vecTileSizes[i] = getMaxVectorTileSize(
        /*numElem=*/vecTileSizeBounds[i], vectorSize, vectorSize);
  }

  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(attnOp);

  // Limit large vector sizes.
  {
    // TODO: These aren't the best heuristics and we can do much much better if
    // we reuse the matmul heuristics here. limitVectorTileSizes doesn't try to
    // convert the matmul into a square matmul, which is bad.

    // Limit vector sizes based on register space.
    if (int64_t registerSpaceBits = getRegisterSpaceBitsIfKnown(targetAttr)) {
      SmallVector<Type> pvOperandTypes({Float32Type::get(attnOp.getContext()),
                                        attnOp.getValue().getType(),
                                        Float32Type::get(attnOp.getContext())});
      SmallVector<AffineMap> pvMaps(
          {opInfo.getSMap(), attnOp.getValueMap(), attnOp.getOutputMap()});

      // Limit vector sizes based on register space available.
      limitVectorTileSizes(vecTileSizes, registerSpaceBits * 2,
                           registerSpaceBits * 2, pvOperandTypes, pvMaps,
                           vecTileSizeBounds);

      SmallVector<Type> qkOperandTypes({attnOp.getQuery().getType(),
                                        attnOp.getKey().getType(),
                                        Float32Type::get(attnOp.getContext())});
      SmallVector<AffineMap> qkMaps(
          {attnOp.getQueryMap(), attnOp.getKeyMap(), opInfo.getSMap()});

      // Limit vector sizes based on register space available.
      limitVectorTileSizes(vecTileSizes, registerSpaceBits * 2,
                           registerSpaceBits * 2, qkOperandTypes, qkMaps,
                           vecTileSizeBounds);
    }

    // Limit vector sizes based on large vector sizes check.
    if (targetAttr) {
      int64_t maxVectorSizeBits =
          getMaxVectorSizeForLargeVectorCheck(targetAttr) * 8;
      SmallVector<Type> operandTypes;
      SmallVector<AffineMap> maps;
      // The large vector size check also has a restriction that the entire
      // iteration space of a contraction cannot exceed the maxVectorSizeBits,
      // so add that restriction here.
      //
      // Add restriction on QK matmul.
      auto identity = AffineMap::getMultiDimIdentityMap(opInfo.getDomainRank(),
                                                        attnOp.getContext());
      operandTypes.push_back(Float32Type::get(attnOp.getContext()));
      maps.push_back(identity.dropResults(opInfo.getNDims()));
      // Add restriction on PV matmul.
      operandTypes.push_back(Float32Type::get(attnOp.getContext()));
      maps.push_back(identity.dropResults(opInfo.getK1Dims()));
      // Limit vector sizes based on constraints.
      limitVectorTileSizes(vecTileSizes, maxVectorSizeBits, maxVectorSizeBits,
                           operandTypes, maps, vecTileSizeBounds);
    }
  }

  LoweringConfigGenerator generator(attnOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config for online attnOp: " << loweringConfig;
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, attnOp, loweringConfig,
      getCPUTranslationInfo(attnOp.getContext(),
                            CPUPipeline::LinalgExtTileAndVectorize));
}

/// Sets the lowering configuration for dispatch region for linalg_ext.fft
/// root op.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::LinalgExt::FftOp fftOp) {
  assert(!getLoweringConfig(fftOp) && "expected lowering_config is not set");
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(fftOp, DistributionHeuristicConfig{});
  auto rank = fftOp.getOperandRank();
  std::optional<int64_t> stageValue = getConstantIntValue(fftOp.getStage());
  if (!stageValue) {
    return fftOp.emitOpError("non-constant stage might not work for fft op");
  }
  if (distTileSizes.size() >= rank && distTileSizes[rank - 1] != 0) {
    distTileSizes[rank - 1] = 1ll << *stageValue;
    distTileSizes[rank - 1] = std::max(
        distTileSizes[rank - 1], static_cast<int64_t>(clDefaultDistTileSize));
  }
  // Set vector tile sizes. The FFT dimension is set to the full butterfly
  // stride (= 2^stage = 2*halfSize). Each butterfly group reads lhs at
  // [0..halfSize-1] and rhs at [halfSize..2*halfSize-1], so the tile must
  // span the complete group. The innermost batch dimension is scaled inversely
  // so the total vector width stays close to the native vector size, keeping
  // SIMD utilization high across all stages.
  int64_t halfSize = 1ll << (*stageValue - 1);
  int64_t fftTileSize = 2 * halfSize;
  int64_t nativeVectorSize =
      getNativeVectorSizeInBytes(entryPointFn) /
      (fftOp.getOperandType().getElementTypeBitWidth() / 8);
  // Scale the innermost batch dim to fill the native vector width.
  int64_t batchTile = std::max<int64_t>(1, nativeVectorSize / halfSize);
  LoweringConfigGenerator generator(fftOp);
  generator.setDistributionTileSizes(distTileSizes);
  SmallVector<int64_t> vecTiles(rank, 1);
  if (rank >= 2) {
    vecTiles[rank - 2] = batchTile;
  }
  vecTiles.back() = fftTileSize;
  generator.setVectorTileSizes(vecTiles);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, fftOp, loweringConfig,
      getCPUTranslationInfo(fftOp.getContext(),
                            CPUPipeline::LinalgExtTileAndVectorize));
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::LinalgExt::GatherOp gatherOp) {
  assert(!getLoweringConfig(gatherOp) && "expected lowering_config is not set");
  SmallVector<int64_t> distTileSizes = getDefaultDistributedLevelTileSizes(
      gatherOp, DistributionHeuristicConfig{});
  int64_t batchRank = gatherOp.getBatchRank();
  int64_t sliceRank = gatherOp.getOutputSliceRank();
  int64_t iterationRank = batchRank + sliceRank;

  // Vectorize innermost slice dim.
  SmallVector<int64_t> vecTileSizes(iterationRank, 1);
  if (sliceRank > 0) {
    vecTileSizes.back() = getVectorSize(entryPointFn, gatherOp.getOutputType());
  }

  LoweringConfigGenerator generator(gatherOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, gatherOp, loweringConfig,
      getCPUTranslationInfo(gatherOp.getContext(),
                            CPUPipeline::LinalgExtTileAndVectorize));
}

/// Sets the lowering configuration for dispatch region for winograd ops:
///   linalg_ext.winograd.filter_transform
///   linalg_ext.winograd.input_transform
///   linalg_ext.winograd.output_transform
/// The vector tile sizes should be 1 for each dim here, because
/// the winograd decomposition relies on these unit dimensions.
template <typename WinogradOp>
static LogicalResult
setWinogradRootConfig(mlir::FunctionOpInterface entryPointFn,
                      WinogradOp winogradOp) {
  static_assert(
      std::is_same<WinogradOp, IREE::LinalgExt::WinogradInputTransformOp>() ||
          std::is_same<WinogradOp,
                       IREE::LinalgExt::WinogradOutputTransformOp>() ||
          std::is_same<WinogradOp,
                       IREE::LinalgExt::WinogradFilterTransformOp>(),
      "op expected to be a winograd op");
  assert(!getLoweringConfig(winogradOp) &&
         "expected lowering_config is not set");
  auto iterationRank = winogradOp.getIterationDomainRank();
  SmallVector<int64_t> vecSizeHints(iterationRank, 1);
  DistributionHeuristicConfig distConfig;
  distConfig.vectorSizeHints = vecSizeHints;
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(winogradOp, distConfig);
  SmallVector<int64_t> vecTileSizes(iterationRank, 1);
  LoweringConfigGenerator generator(winogradOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, winogradOp, loweringConfig,
      getCPUTranslationInfo(winogradOp.getContext(),
                            CPUPipeline::LinalgExtTileAndVectorize));
}

static void setVectorTileSizes(linalg::LinalgOp op,
                               ArrayRef<int64_t> distTileSizes,
                               ArrayRef<int64_t> minTileSizes,
                               ArrayRef<int64_t> maxTileSizes,
                               VectorPreProcStrategy vecPreProcStrategy,
                               SmallVectorImpl<int64_t> &vecTileSizes) {
  int numLoops = op.getNumLoops();
  vecTileSizes.append(numLoops, 0);
  SmallVector<int64_t> staticLoopRanges = op.getStaticLoopRanges();
  for (auto loopNum : llvm::seq<int>(0, numLoops)) {
    if (distTileSizes[loopNum]) {
      vecTileSizes[loopNum] = getMaxVectorTileSize(
          distTileSizes[loopNum], minTileSizes[loopNum], minTileSizes[loopNum],
          /*enforcePowerOfTwo=*/vecPreProcStrategy ==
              VectorPreProcStrategy::Masking);
    } else {
      // If the distribution tile size is zero, and static loop range is 0 as
      // well, set the tile sizes here to zero as well.
      vecTileSizes[loopNum] =
          staticLoopRanges[loopNum] == 1 ? 0 : minTileSizes[loopNum];
    }
  }
}

/// Sets the default lowering configuration for a generic op to use
/// CPUDoubleTilingExpert pipeline.
static LogicalResult
setDefaultGenericOpRootConfig(mlir::FunctionOpInterface entryPointFn,
                              linalg::GenericOp genericOp,
                              const LinalgOpInfo &linalgOpInfo,
                              const TargetMLTransformInfo &targetMLTransInfo) {
  assert(!getLoweringConfig(genericOp) &&
         "expected lowering_config is not set");
  LDBG() << "Setting default generic op root configuration";

  // If there are no loops, there is nothing to do.
  unsigned numLoops = genericOp.getNumLoops();
  if (numLoops == 0) {
    LoweringConfigGenerator generator(genericOp);
    return setOpConfigAndEntryPointFnTranslation(
        entryPointFn, genericOp, generator.generateCPULoweringConfig(),
        getCPUTranslationInfo(genericOp.getContext(), CPUPipeline::Default));
  }

  DistributionHeuristicConfig distConfig;
  // For generic ops we'll use the default divided by 2 to control the stack
  // allocation limit See #9469 for example.
  distConfig.maxTileSizes.append(numLoops, clDefaultDistTileSize / 2);

  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(genericOp, distConfig);
  LDBG() << "Final tile sizes for distribution: " << distTileSizes;

  auto vecPreProcStrategy = getVectorPreProcStrategy(genericOp);
  LDBG() << "Vectorization pre-processing strategy " << vecPreProcStrategy;

  // Set the next level tile sizes.
  SmallVector<int64_t> vecTileSizes;
  setVectorTileSizes(genericOp, distTileSizes,
                     getMinTilingSizesForEachDim(entryPointFn, genericOp,
                                                 linalgOpInfo,
                                                 targetMLTransInfo),
                     distConfig.maxTileSizes, vecPreProcStrategy, vecTileSizes);
  limitVectorTileSizes(genericOp, vecTileSizes);

  LoweringConfigGenerator generator(genericOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config: " << loweringConfig;

  // For non-tensor based ops use the Buffer ops pipeline.
  CPUPipeline passPipeline;
  DictionaryAttr pipelineConfig;
  if (genericOp.hasPureTensorSemantics()) {
    passPipeline = CPUPipeline::DoubleTilingExpert;
    if (vecPreProcStrategy == VectorPreProcStrategy::Peeling) {
      pipelineConfig = getPipelineConfWithPeelingAttr(genericOp.getContext());
    }
  } else {
    passPipeline = CPUPipeline::BufferOpsTileAndVectorize;
  }

  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, genericOp, loweringConfig,
      getCPUTranslationInfo(genericOp.getContext(), passPipeline,
                            pipelineConfig));
}

/// Utility to return the transpose vector `sizes` for X86. Empty `sizes` on
/// return indicates failure.
static void getTransposeX86VectorSizes(
    linalg::GenericOp genericOp, IREE::HAL::ExecutableTargetAttr targetAttr,
    ArrayRef<int64_t> minTileSizes, SmallVectorImpl<int64_t> &sizes) {
  if (!targetAttr || !hasAVX2Feature(targetAttr.getConfiguration()) ||
      !x86TransposeLoweringPrecondition(genericOp)) {
    return;
  }

  if (llvm::count_if(minTileSizes,
                     [](int64_t tileSize) { return tileSize > 1; }) != 2) {
    // Transpose patterns are not applicable if vectorizing more or less than
    // two dims.
    return;
  }

  // Make sure that the original tile sizes are greater than or equal to the
  // tile sizes to be used for the transpose op (e.g., 8x8, 16x16, etc).
  int64_t targetVectorSize = 8;
  if (llvm::any_of(minTileSizes, [&](int64_t tileSize) {
        return tileSize > 1 && tileSize < targetVectorSize;
      })) {
    return;
  }

  // Target 16x16 tile sizes if there are AVX512 features and all the tile sizes
  // are greater than or equal to 16.
  if (hasAVX512fFeature(targetAttr.getConfiguration()) &&
      llvm::all_of(minTileSizes, [](int64_t tileSize) {
        return tileSize == 1 || tileSize >= 16;
      })) {
    targetVectorSize = 16;
  }

  // Replace dims to be vectorized with the new tile sizes.
  sizes.assign(minTileSizes);
  std::replace_if(
      sizes.begin(), sizes.end(), [](int64_t tileSize) { return tileSize > 1; },
      targetVectorSize);
}

/// Utility to return the transpose vector `sizes` for AArch64. Empty `sizes` on
/// return indicates failure.
/// NOTE: only SME is currently supported.
static void getTransposeAArch64VectorSizes(
    linalg::GenericOp genericOp, IREE::HAL::ExecutableTargetAttr targetAttr,
    SmallVectorImpl<int64_t> &sizes, SmallVectorImpl<bool> &scalableFlags) {
  if (!targetAttr || !isLinalgGeneric2DTranspose(genericOp)) {
    return;
  }

  auto elementType = nonWideningLinalgElementType(genericOp);
  if (failed(elementType)) {
    return;
  }

  if (hasSMEFeature(targetAttr.getConfiguration()) &&
      isScalableVectorizationEnabled() && !clDisableArmSMETiling) {
    if (elementType->isF32()) {
      sizes.append({4, 4});
    } else if (elementType->isF64()) {
      sizes.append({2, 2});
    } else {
      return;
    }
    scalableFlags.append({true, true});
  }
}

/// Main utility to compute the transpose vector sizes.
static std::optional<SizesAndScalableFlags>
getTransposeVectorSizes(mlir::FunctionOpInterface entryPointFn,
                        linalg::GenericOp genericOp,
                        const LinalgOpInfo &linalgOpInfo,
                        const TargetMLTransformInfo &targetMLTransInfo) {
  SmallVector<int64_t> tileSizes;
  SmallVector<bool> scalableFlags;
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  if (targetAttr && isX86(targetAttr.getConfiguration())) {
    SmallVector<int64_t> minTileSizes = getMinTilingSizesForEachDim(
        entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo);
    getTransposeX86VectorSizes(genericOp, targetAttr, minTileSizes, tileSizes);
  } else if (targetAttr && isAArch64(targetAttr.getConfiguration())) {
    getTransposeAArch64VectorSizes(genericOp, targetAttr, tileSizes,
                                   scalableFlags);
  }

  if (tileSizes.empty()) {
    return std::nullopt;
  }

  // If scalable flags are empty, assume target doesn't care about scalability.
  if (scalableFlags.empty()) {
    scalableFlags = SmallVector<bool>(tileSizes.size(), false);
  }

  LDBG() << "Transpose vector sizes: " << tileSizes;
  LDBG() << "Transpose vector scalable flags: " << scalableFlags;
  return std::make_pair(tileSizes, scalableFlags);
}

/// Sets the lowering configuration for a generic op implementing a
/// transposition to use CPUDoubleTilingExpert pipeline.
static LogicalResult
setTransposeLikeOpRootConfig(mlir::FunctionOpInterface entryPointFn,
                             linalg::GenericOp genericOp,
                             const LinalgOpInfo &linalgOpInfo,
                             const TargetMLTransformInfo &targetMLTransInfo) {
  assert(!getLoweringConfig(genericOp) &&
         "expected lowering_config is not set");

  if (!linalgOpInfo.isTranspose()) {
    return failure();
  }

  LDBG() << "Setting transpose-like op root configuration";

  std::optional<SizesAndScalableFlags> vecDims = getTransposeVectorSizes(
      entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo);
  if (!vecDims) {
    return failure();
  }

  auto [vecSizes, vecScalableDims] = *vecDims;

  DistributionHeuristicConfig distConfig;
  distConfig.minTileSizes = vecSizes;
  auto vecPreProcStrategy = getVectorPreProcStrategy(genericOp);
  LDBG() << "Vectorization pre-processing strategy " << vecPreProcStrategy;
  if (vecPreProcStrategy != VectorPreProcStrategy::None) {
    distConfig.allowIncompleteTile = true;
  }
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(genericOp, distConfig);

  LoweringConfigGenerator generator(genericOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecSizes, vecScalableDims);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config: " << loweringConfig;

  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, genericOp, loweringConfig,
      getCPUTranslationInfo(genericOp.getContext(),
                            CPUPipeline::DoubleTilingExpert));
}

/// Sets elementwise dispatches to use peeling approach. It scales the number of
/// workload per workgroup to a larger number, which prevents runtime overheads
/// from tiny dispatches.
static LogicalResult setElementwiseGenericOpRootConfig(
    mlir::FunctionOpInterface entryPointFn, linalg::GenericOp genericOp,
    const LinalgOpInfo &linalgOpInfo,
    const TargetMLTransformInfo &targetMLTransInfo) {
  assert(!getLoweringConfig(genericOp) &&
         "expected lowering_config is not set");
  LDBG() << "Setting elementwise generic op root configuration";

  unsigned numLoops = genericOp.getNumLoops();
  if (numLoops == 0) {
    return failure();
  }
  if (!linalg::isElementwise(genericOp)) {
    return failure();
  }

  DistributionHeuristicConfig distConfig;
  distConfig.allowIncompleteTile = true;
  distConfig.minTileSizes = getMinTilingSizesForEachDim(
      entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo);
  distConfig.maxTileSizes.append(numLoops, clDefaultDistTileSize);
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(genericOp, distConfig);

  // TODO(dcaballe): The logic below is disconnected from the main tile size
  // selection logic in getMaxTileSize. We should either port it there or remove
  // it.
  // Adjust the number of workload per workgroup to at least 4096. This prevents
  // the runtime overheads from dominating the execution time. The number is
  // derived from experiments; see iree-org/iree#24012 for the latest analysis
  // on AMD Zen4. We should be able to make it related to the target.
  // Static dims are capped at the dim size; dynamic dims are treated as
  // unbounded and grown freely until the workload threshold is met. The
  // partial-dynamic rank-N case (e.g., tensor<4x?xf32>) should normally be
  // collapsed into a single dim by DispatchCreation/CollapseDimensions before
  // codegen sees it, but we still grow the dynamic dim here as a safety net
  // for cases where the collapse did not run.
  constexpr int64_t kMinimumWorkload = 4096;
  SmallVector<int64_t> shape = genericOp.getStaticLoopRanges();
  int64_t numWorkload = 1;
  for (auto [index, size] : llvm::enumerate(shape)) {
    int64_t tile = distTileSizes[index];
    if (tile != 0) {
      numWorkload *= tile;
    } else if (ShapedType::isStatic(size)) {
      numWorkload *= size;
    }
  }
  for (unsigned currDim = 0;
       numWorkload < kMinimumWorkload && currDim < numLoops;) {
    int64_t currSize = distTileSizes[currDim];
    int64_t dimSize = shape[currDim];
    bool isDynamicDim = ShapedType::isDynamic(dimSize);
    if (currSize == 0 || (!isDynamicDim && currSize == dimSize)) {
      currDim++;
      continue;
    }
    int64_t newSize =
        isDynamicDim ? currSize * 2 : std::min(currSize * 2, dimSize);
    numWorkload = numWorkload / currSize * newSize;
    distTileSizes[currDim] = newSize;
  }

  auto vecPreProcStrategy = getVectorPreProcStrategy(genericOp);
  LDBG() << "Vector pre-processing strategy: " << vecPreProcStrategy;

  // Adjust tiling sizes of vector levels to avoid large unroll factors. Most of
  // the cases are f32 and i32, so we divide it by 4.
  int64_t vecSize = getNativeVectorSizeInBytes(entryPointFn) / 4;
  SmallVector<int64_t> vecTileSizes = distConfig.minTileSizes;
  for (auto &i : vecTileSizes) {
    i = roundUpToPow2(std::min(i, vecSize),
                      vecPreProcStrategy == VectorPreProcStrategy::Masking);
  }

  LoweringConfigGenerator generator(genericOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config for element-wise op: " << loweringConfig;

  CPUPipeline passPipeline;
  DictionaryAttr pipelineConfig;
  if (genericOp.hasPureBufferSemantics()) {
    passPipeline = CPUPipeline::BufferOpsTileAndVectorize;
  } else {
    passPipeline = CPUPipeline::DoubleTilingExpert;
  }

  if (vecPreProcStrategy == VectorPreProcStrategy::Peeling) {
    pipelineConfig = getPipelineConfWithPeelingAttr(genericOp.getContext());
  }

  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, genericOp, loweringConfig,
      getCPUTranslationInfo(genericOp.getContext(), passPipeline,
                            pipelineConfig));
}

/// Sets the lowering configuration for a generic op to use
/// CPUDoubleTilingExpert pipeline.
static LogicalResult
setGenericRootConfig(mlir::FunctionOpInterface entryPointFn,
                     linalg::GenericOp genericOp,
                     const LinalgOpInfo &linalgOpInfo,
                     const TargetMLTransformInfo &targetMLTransInfo) {
  assert(!getLoweringConfig(genericOp) &&
         "expected lowering_config is not set");

  if (succeeded(setTransposeLikeOpRootConfig(
          entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo))) {
    return success();
  }
  if (succeeded(setElementwiseGenericOpRootConfig(
          entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo))) {
    return success();
  }
  if (succeeded(setDefaultGenericOpRootConfig(
          entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo))) {
    return success();
  }
  return failure();
}

static bool is2DConvOp(linalg::LinalgOp op) {
  return linalg::isaConvolutionOpOfType<linalg::Conv2DNhwcHwcfOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::Conv2DNchwFchwOp>(op);
}

static bool is2DDepthConvOp(linalg::LinalgOp op) {
  return linalg::isaConvolutionOpOfType<linalg::DepthwiseConv2DNhwcHwcOp>(op);
}

static bool is2DPoolingOp(linalg::LinalgOp op) {
  return linalg::isaConvolutionOpOfType<linalg::PoolingNhwcSumOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMaxOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMaxUnsignedOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMinOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMinUnsignedOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::PoolingNchwSumOp>(op) ||
         linalg::isaConvolutionOpOfType<linalg::PoolingNchwMaxOp>(op);
}

/// Helper enum to represent conv2d input traversal order.
enum class Conv2DDimOrder {
  // Corresponds to operation that traverses the input in (n, c, h, w) order.
  Nchw,
  // Corresponds to operation that traverses the input in (n, h, w, c) order.
  Nhwc
};

static Conv2DDimOrder getConv2DDimOrder(linalg::LinalgOp op) {
  if (linalg::isaConvolutionOpOfType<linalg::Conv2DNchwFchwOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNchwSumOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNchwMaxOp>(op)) {
    return Conv2DDimOrder::Nchw;
  }
  if (linalg::isaConvolutionOpOfType<linalg::Conv2DNhwcHwcfOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNhwcSumOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMaxOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMaxUnsignedOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMinOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::PoolingNhwcMinUnsignedOp>(op) ||
      linalg::isaConvolutionOpOfType<linalg::DepthwiseConv2DNhwcHwcOp>(op)) {
    return Conv2DDimOrder::Nhwc;
  }
  llvm::llvm_unreachable_internal("unsupported conv op");
}

/// Sets lowering configuration for conv ops. See below for supported conv ops.
static LogicalResult
setConvRootConfig(mlir::FunctionOpInterface entryPointFn,
                  linalg::LinalgOp convOp, ArrayRef<int64_t> targetTileSizes,
                  int64_t vectorSize,
                  VectorPreProcStrategy vecPreProcStrategy) {
  if (!is2DConvOp(convOp) && !is2DDepthConvOp(convOp) &&
      !is2DPoolingOp(convOp)) {
    return failure();
  }
  assert(!getLoweringConfig(convOp) && "expected lowering_config is not set");

  unsigned numLoops = convOp.getNumLoops();
  DistributionHeuristicConfig distConfig;

  // Give the vector size hint on OC.
  distConfig.vectorSizeHints.append(numLoops, 1);
  distConfig.vectorSizeHints[3] = vectorSize;

  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(convOp, distConfig);

  // Shapes of N, OH, OW, OC, KH, KW, (IC)
  SmallVector<int64_t> shapes = convOp.getStaticLoopRanges();
  SmallVector<int64_t> vecTileSizes(targetTileSizes.begin(),
                                    targetTileSizes.end());
  for (auto i : llvm::seq<unsigned>(0, vecTileSizes.size())) {
    auto tileSize = distTileSizes[i] ? distTileSizes[i] : shapes[i];
    // If the tile size is intended to be 1, do not adjust it to `vectorSize`.
    // The ops will be decomposed to lower-rank named ops.
    if (vecTileSizes[i] != 1) {
      vecTileSizes[i] =
          getMaxVectorTileSize(tileSize, vecTileSizes[i], vectorSize);
    }
  }
  limitVectorTileSizes(convOp, vecTileSizes);
  setAlwaysVectorizeSizes(convOp, vecTileSizes);

  // Set "scalable" flags.
  int64_t numTilingDims = vecTileSizes.size();
  SmallVector<bool> vecScalableFlags(numTilingDims, false);
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  if (targetAttr && isAArch64(targetAttr.getConfiguration()) &&
      hasAnySVEFeature(targetAttr.getConfiguration()) &&
      isScalableVectorizationEnabled() &&
      isa<linalg::DepthwiseConv2DNhwcHwcOp>(convOp)) {
    auto dims = linalg::inferConvolutionDims(convOp);
    // Make the channel dim scalable
    vecScalableFlags[dims->depth[0]] = true;
  }

  DictionaryAttr pipelineConfig;
  if (vecPreProcStrategy == VectorPreProcStrategy::Peeling) {
    pipelineConfig = getPipelineConfWithPeelingAttr(convOp.getContext());
  }

  LoweringConfigGenerator generator(convOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes, vecScalableFlags);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, convOp, loweringConfig,
      getCPUTranslationInfo(convOp.getContext(),
                            CPUPipeline::ConvTileAndDecomposeExpert,
                            pipelineConfig));
}

/// Main utility to compute the vectorization/unrolling tile sizes.
/// Note that this only works for NHWC input and HWCF kernel/filter
/// convolutions, where the shape is [N, OH, OW, OC, KH, KW, (IC)].
static SmallVector<int64_t>
getNhwcConvVectorSizes(mlir::FunctionOpInterface entryPointFn,
                       linalg::LinalgOp op, int64_t vectorSize) {
  bool isSupported = is2DConvOp(op) || is2DDepthConvOp(op) || is2DPoolingOp(op);
  (void)isSupported;
  assert(isSupported && "conv op is not supported");

  SmallVector<int64_t> tileSizes;
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);

  if (targetAttr) {
    DictionaryAttr targetConfig = targetAttr.getConfiguration();
    if (isX86(targetConfig)) {
      if (is2DConvOp(op)) {
        return {1, 1, 8, vectorSize, 1, 1, 8};
      }
      if (is2DDepthConvOp(op)) {
        return {1, 1, 8, vectorSize, 1, 3};
      }
      if (is2DPoolingOp(op)) {
        return {1, 1, 8, vectorSize, 1, 8};
      }
      llvm_unreachable("unsupported conv");
    }
    if (isRISCV(targetConfig)) {
      if (is2DConvOp(op)) {
        return {1, 1, 8, vectorSize * 2, 1, 1, 8};
      }
      if (is2DDepthConvOp(op)) {
        return {1, 1, 8, vectorSize, 1, 3};
      }
      if (is2DPoolingOp(op)) {
        return {1, 1, 8, vectorSize * 2, 1, 8};
      }
      llvm_unreachable("unsupported conv");
    }
    if (isAArch64(targetConfig)) {
      if (is2DConvOp(op)) {
        return {1, 1, 32, 64, 1, 1, 16};
      }
      if (is2DDepthConvOp(op)) {
        return {1, 1, 4, 4, 1, 4};
      }
      if (is2DPoolingOp(op)) {
        return {1, 1, 32, 64, 1, 16};
      }
      llvm_unreachable("unsupported conv");
    }
  }

  // Get default hard-coded tile sizes if we couldn't compute anything
  // better.
  if (is2DConvOp(op)) {
    return {1, 1, vectorSize, vectorSize, 1, 1, vectorSize};
  }
  if (is2DDepthConvOp(op)) {
    return {1, 1, vectorSize, vectorSize, 1, vectorSize};
  }
  if (is2DPoolingOp(op)) {
    return {1, 1, vectorSize, vectorSize, 1, vectorSize};
  }
  llvm_unreachable("unsupported conv");
}

static LogicalResult
setConvInterfaceRootConfig(mlir::FunctionOpInterface entryPointFn,
                           linalg::LinalgOp convOp) {
  int64_t vectorSize = getVectorSize(
      entryPointFn, cast<ShapedType>(convOp->getResultTypes()[0]));
  SmallVector<int64_t> targetTileSizes =
      getNhwcConvVectorSizes(entryPointFn, convOp, vectorSize);

  // The tiling sizes are for NHWC layout. We need to apply a permutation if
  // they are in other layout format.
  Conv2DDimOrder order = getConv2DDimOrder(convOp);
  switch (order) {
  case Conv2DDimOrder::Nhwc:
    break;
  case Conv2DDimOrder::Nchw:
    SmallVector<int64_t> perm;
    if (is2DConvOp(convOp)) {
      // D.n, D.oh, D.ow,  D.f, D.kh, D.kw, D.c ->
      // D.n,  D.f, D.oh, D.ow,  D.c, D.kh, D.kw
      perm = {0, 3, 1, 2, 6, 4, 5};
    } else if (is2DPoolingOp(convOp)) {
      // D.n, D.oh, D.ow, D.c, D.kh, D.kw ->
      // D.n, D.c, D.oh, D.ow, D.kh, D.kw
      perm = {0, 3, 1, 2, 4, 5};
    } else if (is2DDepthConvOp(convOp)) {
      llvm_unreachable("Not implemented yet");
    }
    applyPermutationToVector(targetTileSizes, perm);
    break;
  }

  auto vecPreProcStrategy =
      getVectorPreProcStrategy(cast<linalg::LinalgOp>(convOp.getOperation()));
  return setConvRootConfig(entryPointFn,
                           cast<linalg::LinalgOp>(convOp.getOperation()),
                           targetTileSizes, vectorSize, vecPreProcStrategy);
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   tensor::PadOp padOp) {
  SmallVector<int64_t> lbs, ubs;
  getRangeBounds(cast<TilingInterface>(padOp.getOperation()), lbs, ubs);

  int64_t numLoops = lbs.size();
  unsigned typeWidthInBytes = IREE::Util::getRoundedElementByteWidth(
      padOp.getResultType().getElementType());
  int64_t typeVectorSize = getVectorSize(entryPointFn, typeWidthInBytes);
  DistributionHeuristicConfig distConfig;
  distConfig.vectorSizeHints.append(numLoops, 1);
  if (ShapedType::isStatic(ubs.back())) {
    distConfig.vectorSizeHints.back() = std::min(typeVectorSize, ubs.back());
  }

  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(padOp, distConfig);
  LoweringConfigGenerator generator(padOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(distConfig.vectorSizeHints);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config for tensor.pad op: " << loweringConfig;

  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, padOp, loweringConfig,
      getCPUTranslationInfo(padOp.getContext(),
                            CPUPipeline::DoubleTilingExpert));
}

static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::LinalgExt::GroupMmt4DOp op) {
  assert(!getLoweringConfig(op) && "expected lowering_config is not set");

  auto inputType = cast<ShapedType>(op.getInput().getType());
  auto outputType = cast<ShapedType>(op.getOutput().getType());

  ArrayRef<int64_t> outputPermutation = op.getOutputPermutation();

  int64_t M0 = inputType.getDimSize(2);
  int64_t N0 = outputType.getDimSize(outputPermutation[3]);
  int64_t K0 = inputType.getDimSize(3);
  if (!ShapedType::isStatic(M0) || !ShapedType::isStatic(N0) ||
      !ShapedType::isStatic(K0)) {
    return op.emitOpError(
        "CPU lowering does not support dynamic or scalable inner tiles");
  }

  auto loweringConfig = getMmt4dLoweringConfig(
      op, op.getInput(), op.getExpertWeights(), op.getOutput(), 0,
      /*targetConfig=*/nullptr, M0, N0, K0, inputType.getDimSize(0),
      outputType.getDimSize(outputPermutation[1]), inputType.getDimSize(1));
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, op, loweringConfig,
      getCPUTranslationInfo(op.getContext(), CPUPipeline::Mmt4dTilingExpert));
}

/// Set the default configuration for operations that implement the
/// `TiledOpInterface`.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   TilingInterface op) {
  assert(!getLoweringConfig(op) && "expected lowering_config is not set");
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(op, DistributionHeuristicConfig{});

  // Add an extra level of tiling.
  // TODO: Limit vector tile sizes for other TilingInterface ops.
  SmallVector<int64_t> vecTileSizes = distTileSizes;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(*op)) {
    limitVectorTileSizes(linalgOp, vecTileSizes);
  }

  LoweringConfigGenerator generator(op);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config for tensor.pad op: " << loweringConfig;
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, op, loweringConfig,
      getCPUTranslationInfo(op.getContext(), CPUPipeline::Default));
}

/// Inner-tile extents in elements — the `inner_tiled` equivalent of mmt4d's
/// fixed {M0, N0, K0}. For mmt4d these are baked into the microkernel and read
/// back off the packed operand shapes; for `inner_tiled` they are a property of
/// the `kind` attribute: the intrinsic's base shape, scaled by how many copies
/// of it the tile packs (`intrinsics_{m,n,k}`, chosen at encoding
/// materialization by `chooseUnrolling` in `CPUEncodingExternalModels.cpp`).
///
/// Returns nullopt when the shape does not resolve to positive static element
/// counts. Scalable vectorization is one such case: `getVlenBitsForConfig`
/// returns vlen = 0 there, which resolves an RVV intrinsic to a zero-sized
/// tile. Note that this only catches the RVV spelling of scalable: an SVE
/// intrinsic resolves to its *base-VL* shape at any vlen (see
/// `getIntrinsicMNKShape`), which is positive and therefore not rejected
/// here — `selectInnerTiledDistribution` screens those kinds out by checking
/// the operand layout, because bytes computed from base-VL extents would
/// understate the real tile.
static std::optional<std::tuple<int64_t, int64_t, int64_t>>
getInnerTiledTileSizes(IREE::Codegen::InnerTiledOp op) {
  auto mma = dyn_cast_or_null<IREE::CPU::DataTiledMMAAttr>(op.getKind());
  if (!mma) {
    return std::nullopt;
  }
  auto mnk = IREE::CPU::getIntrinsicMNKShape(mma.getIntrinsic(), mma.getVlen());
  if (!mnk) {
    return std::nullopt;
  }
  auto [baseM, baseN, baseK] = *mnk;
  int64_t m0 = baseM * mma.getIntrinsicsM();
  int64_t n0 = baseN * mma.getIntrinsicsN();
  int64_t k0 = baseK * mma.getIntrinsicsK();
  if (m0 <= 0 || n0 <= 0 || k0 <= 0) {
    return std::nullopt;
  }
  return std::make_tuple(m0, n0, k0);
}

/// The M and N iteration dims of an `inner_tiled` matmul and the number of
/// inner tiles one workgroup should cover along each.
struct InnerTiledDistribution {
  unsigned mDim;
  unsigned nDim;
  int64_t tilesM;
  int64_t tilesN;
};

/// Picks how many inner tiles each workgroup covers along the M and N
/// iteration dims of a data-tiled `inner_tiled` matmul.
///
/// This describes the op as a `MatmulTileModel` and hands it to
/// `selectMatmulWorkgroupTile`, the cost model shared with
/// `getMmt4dLoweringConfig`. The two loop nests differ in shape but not in
/// meaning: mmt4d's is (M1, N1, K1, M0, N0, K0) and it tiles M1/N1, while an
/// `inner_tiled` iter domain consists of the outer iteration dims only, one
/// iteration per inner tile.
///
/// Returns nullopt to mean "keep exactly one inner tile per workgroup", which
/// is the behavior this heuristic replaces. That fallback is taken whenever
/// something the model needs is not statically known: no data-tiled MMA
/// `kind`, a multi-input/output op, or a scalable inner tile. An empty M or N
/// extent needs no special case here; the shared model answers with its
/// one-tile baseline. Dynamic M/N/K *outer* bounds are not a fallback: they are
/// priced as `kTypicalDynamicSize` elements, the same substitution mmt4d makes
/// for dynamic M1/N1/K1.
static std::optional<InnerTiledDistribution>
selectInnerTiledDistribution(IREE::Codegen::InnerTiledOp op,
                             ArrayRef<utils::IteratorType> iteratorTypes,
                             ArrayRef<int64_t> bounds) {
  unsigned numInputs = op.getNumInputs();
  if (numInputs != 2 || op.getNumOutputs() != 1) {
    return std::nullopt;
  }
  auto tileSizes = getInnerTiledTileSizes(op);
  if (!tileSizes) {
    return std::nullopt;
  }
  auto [m0, n0, k0] = *tileSizes;

  // Recover the contraction structure from the indexing maps. An
  // `inner_tiled` matmul has LHS (M, K), RHS (N, K) and ACC (M, N) outer dims,
  // so M, N and K are the pairwise intersections of the three maps' dims and
  // anything appearing in all three is a batch dim. The maps are projected
  // permutations of dims by the op verifier, so reading dim positions is safe.
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  auto getOuterDims = [](AffineMap map) {
    SmallVector<unsigned> dims;
    for (AffineExpr expr : map.getResults()) {
      auto dim = dyn_cast<AffineDimExpr>(expr);
      if (!dim) {
        return SmallVector<unsigned>();
      }
      dims.push_back(dim.getPosition());
    }
    return dims;
  };
  auto intersect = [](ArrayRef<unsigned> lhs, ArrayRef<unsigned> rhs) {
    SmallVector<unsigned> result;
    for (unsigned dim : lhs) {
      if (llvm::is_contained(rhs, dim)) {
        result.push_back(dim);
      }
    }
    return result;
  };
  SmallVector<unsigned> lhsDims = getOuterDims(maps[0]);
  SmallVector<unsigned> rhsDims = getOuterDims(maps[1]);
  SmallVector<unsigned> accDims = getOuterDims(maps[numInputs]);
  if (lhsDims.empty() || rhsDims.empty() || accDims.empty()) {
    return std::nullopt;
  }
  SmallVector<unsigned> batchDims =
      intersect(intersect(lhsDims, rhsDims), accDims);
  auto withoutBatch = [&](SmallVector<unsigned> dims) {
    llvm::erase_if(
        dims, [&](unsigned dim) { return llvm::is_contained(batchDims, dim); });
    return dims;
  };
  SmallVector<unsigned> mDims = withoutBatch(intersect(accDims, lhsDims));
  SmallVector<unsigned> nDims = withoutBatch(intersect(accDims, rhsDims));
  SmallVector<unsigned> kDims = withoutBatch(intersect(lhsDims, rhsDims));
  if (mDims.size() != 1 || nDims.size() != 1 || kDims.size() != 1) {
    return std::nullopt;
  }
  unsigned mDim = mDims[0], nDim = nDims[0], kDim = kDims[0];
  if (iteratorTypes[mDim] != utils::IteratorType::parallel ||
      iteratorTypes[nDim] != utils::IteratorType::parallel ||
      iteratorTypes[kDim] != utils::IteratorType::reduction) {
    return std::nullopt;
  }

  // A scalable inner tile has no statically resolvable element extents: the
  // tensor form of a scalable MMA tile keeps its VL-dependent extents dynamic
  // (`vector<[4]x1xf32>` materializes as `1x?` — see the SVE cases in
  // `Codegen/Dialect/CPU/IR/test/iree_cpu_inner_tiled_ops.mlir`), while
  // `getInnerTiledTileSizes` can only report the intrinsic's base-VL shape for
  // it. Budgeting bytes from base-VL extents understates the footprint by up to
  // vscale and lets the model hand a whole matrix to one workgroup, so fall
  // back rather than guess at the scalable extent.
  auto hasDynamicInnerTile = [](Value operand, AffineMap map) {
    ArrayRef<int64_t> shape = cast<ShapedType>(operand.getType()).getShape();
    return llvm::any_of(shape.drop_front(map.getNumResults()),
                        ShapedType::isDynamic);
  };
  if (hasDynamicInnerTile(op.getInputs()[0], maps[0]) ||
      hasDynamicInnerTile(op.getInputs()[1], maps[1]) ||
      hasDynamicInnerTile(op.getOutputs()[0], maps[numInputs])) {
    return std::nullopt;
  }

  auto typeBits = [](Value operand) -> int {
    Type elementType = cast<ShapedType>(operand.getType()).getElementType();
    return elementType.getIntOrFloatBitWidth();
  };
  // Dynamic outer iteration bounds are priced like mmt4d prices dynamic
  // M1/N1/K1: substitute a typical 1024 elements. The model wants tile counts
  // along M and N, so divide that by the inner-tile extent; K is an element
  // count, so use the substituted bound directly.
  auto substituteBound = [&](int64_t bound, int64_t innerExtent) {
    return ShapedType::isDynamic(bound) ? kTypicalDynamicSize / innerExtent
                                        : bound;
  };
  MatmulTileModel model;
  model.numTilesM = substituteBound(bounds[mDim], m0);
  model.numTilesN = substituteBound(bounds[nDim], n0);
  model.m0 = m0;
  model.n0 = n0;
  // K is never distributed, so a workgroup sees the whole reduction extent of
  // both operands.
  model.kElements = substituteBound(bounds[kDim], k0) * k0;
  model.lhsTypeBits = typeBits(op.getInputs()[0]);
  model.rhsTypeBits = typeBits(op.getInputs()[1]);
  model.accTypeBits = typeBits(op.getOutputs()[0]);
  auto [tilesM, tilesN] = selectMatmulWorkgroupTile(model);
  return InnerTiledDistribution{mDim, nDim, tilesM, tilesN};
}

/// Sets the lowering configuration for a dispatch region rooted at an
/// `iree_codegen.inner_tiled` op. The op already has the inner-tile shape
/// baked into the operand layout (one inner tile per iteration of its
/// iter domain), so each iter dim should be tiled to a single iteration:
///   * `vector_common_parallel` tiles the M and N parallel iter dims to 1,
///     turning the outer parallel loops into a single forall body.
///   * `vector_reduction` tiles the K reduction iter dim to 1, leaving an
///     scf.for around the inner_tiled body.
/// With all iter bounds collapsed to 1, the unit-iter-dim drop and per-
/// intrinsic lower patterns in `LLVMCPUVirtualVectorLoweringPass` fire on
/// a single-tile op rather than getting fully unrolled over K. Distribution
/// is parallel-only (M, N), and works at the level above: it groups whole
/// inner tiles into a workgroup, so it never changes the bounds these patterns
/// see.
///
/// We route through `Mmt4dTilingExpert` rather than `DataTiling` because
/// the former has the modern lowerings (tile-and-fuse, vectorization via
/// the `VectorizableOpInterface` external model, generic vector lowering
/// after bufferize) that data-tiled MMA dispatches need; `DataTiling` was
/// designed for pack/unpack ops and not all of those passes kick in there.
static LogicalResult setRootConfig(mlir::FunctionOpInterface entryPointFn,
                                   IREE::Codegen::InnerTiledOp op) {
  assert(!getLoweringConfig(op) && "expected lowering_config is not set");
  // Annotate the op with a ukernel descriptor if `selectUKernel` matches one.
  // This is gated by `--iree-llvmcpu-enable-llvm-ukernels=inner_tiled` on the
  // target config; off by default. When a ukernel is selected, the bitcode
  // is resolved and attached as `hal.executable.objects` later by the
  // `#iree_cpu.ukernel_provider` during `LowerBitcodeUKernelsPass`.
  IREE::Codegen::UKernelDescriptorAttr ukernelDescriptor = selectCPUUKernel(op);
  if (ukernelDescriptor) {
    setUKernelDescriptor(op, ukernelDescriptor);
  }
  SmallVector<int64_t> bounds;
  op.getIterationBounds(bounds);
  unsigned numLoops = bounds.size();
  assert(numLoops >= 2 && "inner_tiled iter domain must have at least M, N");

  SmallVector<utils::IteratorType> iteratorTypes;
  for (Attribute it : op.getIteratorTypes()) {
    iteratorTypes.push_back(cast<linalg::IteratorTypeAttr>(it).getValue());
  }
  assert(iteratorTypes.size() == numLoops);

  // Distribution starts at one inner tile per workgroup along each parallel
  // iter dim (reduction dims are not distributed at all). That constant 1
  // works for static and dynamic outer extents alike — for dynamic it lets the
  // workgroup count scale with the runtime extent — and it stays for any
  // parallel dim that is neither M nor N, such as a batch dim. M and N then
  // take as many inner tiles per workgroup as the cost model will pay for, so
  // a large matmul does not become thousands of workgroups each covering one
  // 6x32 f32 tile over the whole of K. See `selectInnerTiledDistribution` for
  // the cases that fall back to 1, notably dynamic iteration bounds.
  SmallVector<int64_t> distTileSizes(numLoops, 0);
  for (auto [i, kind] : llvm::enumerate(iteratorTypes)) {
    if (kind == utils::IteratorType::parallel) {
      distTileSizes[i] = 1;
    }
  }
  if (std::optional<InnerTiledDistribution> distribution =
          selectInnerTiledDistribution(op, iteratorTypes, bounds)) {
    distTileSizes[distribution->mDim] = distribution->tilesM;
    distTileSizes[distribution->nDim] = distribution->tilesN;
    LDBG() << "inner_tiled workgroup tile: " << distribution->tilesM << " x "
           << distribution->tilesN << " inner tiles along (M, N)";
  }

  // Vector tiling: every parallel iter dim down to a single inner tile.
  // Reduction dims tile to 1 by default — codegen unrolls the K loop. But
  // when a ukernel is in play, leave reduction dims untiled (size 0): the
  // ukernel's C function takes the outer K count as a runtime argument
  // (`k_outer`) and runs the K loop itself; pre-unrolling it here would
  // both defeat that and bloat the IR. This mirrors the equivalent split
  // in `setDataTiledMmaInnerTiledLoweringConfig` on the GPU side.
  SmallVector<int64_t> vecTileSizes(numLoops, 1);
  if (ukernelDescriptor) {
    for (auto [i, kind] : llvm::enumerate(iteratorTypes)) {
      if (kind == utils::IteratorType::reduction) {
        vecTileSizes[i] = 0;
      }
    }
  }

  LoweringConfigGenerator generator(op);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();
  LDBG() << "Set lowering_config for inner_tiled op: " << loweringConfig;
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, op, loweringConfig,
      getCPUTranslationInfo(op.getContext(), CPUPipeline::Mmt4dTilingExpert));
}

/// Returns the OW vector tile size of a data-tiled convolution generic with
/// inner OC tile size `k0`: the number of output columns that the kernel
/// computes at a time.
/// TODO(phemashekar): Derive this directly from the target register budget
/// instead.
static int64_t getDataTiledConvOWVectorSize(linalg::GenericOp convOp,
                                            int64_t k0) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(convOp);
  if (targetAttr && isAArch64(targetAttr.getConfiguration())) {
    Type inputElem = getElementTypeOrSelf(convOp.getDpsInputOperand(0)->get());
    Type filterElem = getElementTypeOrSelf(convOp.getDpsInputOperand(1)->get());
    Type outputElem = getElementTypeOrSelf(convOp.getDpsInitOperand(0)->get());
    if (k0 == 16 && inputElem.isSignlessInteger(8) &&
        filterElem.isSignlessInteger(8) && outputElem.isSignlessInteger(32)) {
      // The s8s8s32 dotprod kernel computes [OW = 6, k0 = 16] tiles, with
      // four 4 x i32 accumulators per output column, 24 in total.
      return 6;
    }
  }
  // Otherwise use k0 output columns: 16 columns of one 16 x f32 accumulator
  // each on AVX-512, and 8 columns of two 4 x f32 accumulators each on NEON.
  return k0;
}

/// Assigns lowering config to the data-tiled convolution generic.
static LogicalResult
setConvDataTiledGenericRootConfig(mlir::FunctionOpInterface entryPointFn,
                                  linalg::GenericOp convOp) {
  IREE::HAL::ExecutableTargetAttr targetAttr =
      IREE::HAL::ExecutableTargetAttr::lookup(convOp);
  bool useUkernel =
      targetAttr && hasUkernel(targetAttr.getConfiguration(), "conv_nchwc");

  // Loop ranges:
  //  (d0, d1,    d2, d3, d4,    d5, d6, d7, d8)
  //  (n,  OC/k0, OH, OW, IC/c0, FH, FW, k0, c0)
  SmallVector<int64_t, 9> loopRanges =
      cast<linalg::LinalgOp>(convOp.getOperation()).getStaticLoopRanges();
  int64_t k0 = loopRanges[7];
  int64_t c0 = loopRanges[8];

  // Vectorization strategy:
  // - Vectorize across OW, the register-blocking dimension: the kernel keeps
  //   the accumulators of several output columns in registers to hide the
  //   multiply-accumulate latency.
  // - Vectorize across the data-tiling inner dims oc_inner (k0) and
  //   ic_inner (c0).
  SmallVector<int64_t> vecTileSizes(9, 1);
  vecTileSizes[3] = getDataTiledConvOWVectorSize(convOp, k0);
  vecTileSizes[7] = k0;
  vecTileSizes[8] = c0;
  setAlwaysVectorizeSizes(convOp, vecTileSizes);

  // Distribute over N, OC/k0, and OH. N is limited to unit tiles: batch
  // tile sizes are constrained by the generated temporary buffer sizes,
  // and larger batch tiles can lead to stack allocation errors.
  DistributionHeuristicConfig distConfig;
  distConfig.maxTileSizes.assign(9, 0);
  distConfig.maxTileSizes[0] = 1;
  distConfig.maxTileSizes[1] = clDefaultDistTileSize / 2;
  distConfig.maxTileSizes[2] = clDefaultDistTileSize / 2;
  SmallVector<int64_t> distTileSizes =
      getDefaultDistributedLevelTileSizes(convOp, distConfig);

  LDBG() << "Data tiled convolution:";
  LDBG() << "  Dist tile sizes: " << distTileSizes;
  LDBG() << "  Vector tile sizes: " << vecTileSizes;

  LoweringConfigGenerator generator(convOp);
  generator.setDistributionTileSizes(distTileSizes);
  generator.setVectorTileSizes(vecTileSizes);
  IREE::CPU::LoweringConfigAttr loweringConfig =
      generator.generateCPULoweringConfig();

  // When the conv ukernel is enabled we route through `Mmt4dTilingExpert`
  // rather than a dedicated conv pipeline, because it already runs the modern
  // lowerings a data-tiled conv dispatch needs: it invokes
  // `CPULowerToUKernelsPass`, which matches the data-tiled conv
  // `linalg.generic` and rewrites it to `iree_codegen.ukernel.generic` op,
  // alongside tile-and-fuse and the generic vectorization passes.
  // TODO: factor out a data-tiled pipeline that can be shared
  // between mmt4d/inner_tiled/conv.
  CPUPipeline pipeline = useUkernel ? CPUPipeline::Mmt4dTilingExpert
                                    : CPUPipeline::DoubleTilingExpert;
  // Peel the OW vector tiles, so that the full tiles get a static OW, and so
  // does the tail if OW is static. Skip peeling with an unpack producer,
  // because adjustTileSizesForRootUnPackOp would otherwise switch to
  // DoubleTilingExpert and lose the ukernel.
  bool hasUnPackProducer = llvm::any_of(convOp.getDpsInputs(), [](Value input) {
    return isa_and_present<linalg::UnPackOp>(input.getDefiningOp());
  });
  MLIRContext *ctx = convOp.getContext();
  DictionaryAttr pipelineConfig = hasUnPackProducer
                                      ? DictionaryAttr()
                                      : getPipelineConfWithPeelingAttr(ctx);
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, convOp, loweringConfig,
      getCPUTranslationInfo(ctx, pipeline, pipelineConfig));
}

/// Redirects to methods that set the configuration based on operation type.
static LogicalResult
setRootConfigImpl(mlir::FunctionOpInterface entryPointFn, Operation *op,
                  const TargetMLTransformInfo &targetMLTransInfo) {
  // These operations have their own logic of lowering config.
  auto result =
      TypeSwitch<Operation *, LogicalResult>(op)
          .Case([&](IREE::LinalgExt::CustomOp op) {
            return setDefaultCustomOpLoweringConfig(entryPointFn, op,
                                                    initCPULaunchConfig);
          })
          .Case<IREE::LinalgExt::OnlineAttentionOp, IREE::LinalgExt::FftOp,
                IREE::LinalgExt::GatherOp, IREE::LinalgExt::GroupMmt4DOp,
                linalg::PackOp, tensor::PadOp, linalg::UnPackOp,
                linalg::Mmt4DOp, linalg::BatchMmt4DOp,
                IREE::Codegen::InnerTiledOp>(
              [&](auto op) { return setRootConfig(entryPointFn, op); })
          .Case<IREE::LinalgExt::WinogradFilterTransformOp,
                IREE::LinalgExt::WinogradInputTransformOp,
                IREE::LinalgExt::WinogradOutputTransformOp>(
              [&](auto op) { return setWinogradRootConfig(entryPointFn, op); })
          .Default(failure());
  if (succeeded(result)) {
    return result;
  }

  // Check for linalg.generic ops that match convolution patterns using
  // isaConvolutionOpOfType. This allows generalized conv ops to use the
  // specialized CPUConvTileAndDecomposeExpert pipeline.
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    if (is2DConvOp(linalgOp) || is2DDepthConvOp(linalgOp) ||
        is2DPoolingOp(linalgOp)) {
      return setConvInterfaceRootConfig(entryPointFn, linalgOp);
    }
    if (IREE::Codegen::isDataTiledConvGeneric(op)) {
      return setConvDataTiledGenericRootConfig(entryPointFn,
                                               cast<linalg::GenericOp>(op));
    }
    if (linalg::isaContractionOpInterface(linalgOp) &&
        meetLegacyContractionOpInterface(linalgOp)) {
      return setContractionRootConfig(entryPointFn, linalgOp);
    }
    if (auto genericOp = dyn_cast<linalg::GenericOp>(op)) {
      return setGenericRootConfig(entryPointFn, genericOp,
                                  LinalgOpInfo(linalgOp), targetMLTransInfo);
    }
  }
  if (auto tilingInterface = dyn_cast<TilingInterface>(op)) {
    return setRootConfig(entryPointFn, tilingInterface);
  }
  return failure();
}

/// Returns the `InnerTileAlignment` implied by a loop tile size relative to a
/// pack/unpack inner tile size. When only one side is scalable, the alignment
/// has to hold for every vscale in range, so that side is taken at the extreme
/// that is hardest to satisfy: `vscaleMax` for an inner tile, `vscaleMin` for a
/// loop tile. Runtime vscale is a power of two, so divisibility at the extreme
/// implies divisibility at every vscale in range. The extremes are the powers
/// of two inside the recorded range, whose endpoints need not be powers of two
/// (e.g. a minimum that the backend raises for RVV `zvl` features).
static mlir::InnerTileAlignment
getInnerTileAlignment(int64_t loopTile, bool loopScalable, int64_t innerTile,
                      bool innerScalable,
                      std::optional<vector::VscaleRange> vscaleRange) {
  if (innerTile <= 0 || loopTile <= 0) {
    return mlir::InnerTileAlignment::Unknown;
  }
  if (loopScalable && innerScalable) {
    if (loopTile == innerTile) {
      return mlir::InnerTileAlignment::Equal;
    }
    return loopTile % innerTile == 0 ? mlir::InnerTileAlignment::Multiple
                                     : mlir::InnerTileAlignment::Unknown;
  }
  if ((!loopScalable && !innerScalable) || !vscaleRange) {
    return mlir::InnerTileAlignment::Unknown;
  }
  int64_t vscaleMin =
      llvm::PowerOf2Ceil(std::max<uint64_t>(vscaleRange->vscaleMin, 1));
  int64_t vscaleMax = llvm::bit_floor(vscaleRange->vscaleMax);
  if (vscaleMax == 0 || vscaleMin > vscaleMax) {
    return mlir::InnerTileAlignment::Unknown;
  }
  int64_t scaledLoopTile = loopScalable ? loopTile * vscaleMin : loopTile;
  int64_t scaledInnerTile = innerScalable ? innerTile * vscaleMax : innerTile;
  return scaledLoopTile % scaledInnerTile == 0
             ? mlir::InnerTileAlignment::Multiple
             : mlir::InnerTileAlignment::Unknown;
}

/// Transforms tiling sizes from the unpacked domain to the packed domain
/// for a `PackOp` by undoing the scaling for inner dimensions and applying
/// outer dimension permutations.
///
/// Steps:
/// 1. Divide the tile sizes of inner dimensions by the corresponding inner
///    tile factors. Handles static and scalable sizes but ignores dynamic
///    sizes.
/// 2. Apply the outer dimension permutation, if present.
static void
undoScaleAndPermutateTilingForPackOp(linalg::PackOp packOp,
                                     SmallVector<int64_t> &tileSizes,
                                     SmallVector<bool> &scalableFlags) {
  SmallVector<int64_t> innerTiles(packOp.getStaticInnerTiles());
  SmallVector<bool> innerTileScalableFlags(innerTiles.size(), false);
  // Infer scalable tile sizes and flags if present.
  if (auto sizesAndScalableFlags =
          getScalableTileSizesAndFlags(packOp.getMixedTiles())) {
    innerTiles = sizesAndScalableFlags->first;
    innerTileScalableFlags = sizesAndScalableFlags->second;
  }
  ArrayRef<int64_t> innerDimPos = packOp.getInnerDimsPos();
  ArrayRef<int64_t> outerDimsPerm = packOp.getOuterDimsPerm();
  // First scale tile sizes by dividing by the inner tile sizes.
  for (auto [pos, size, scalable] :
       llvm::zip_equal(innerDimPos, innerTiles, innerTileScalableFlags)) {
    // Ignore non-scalable dynamic sizes.
    if (ShapedType::isDynamic(size)) {
      continue;
    }
    tileSizes[pos] /= size;
    // Division by vscale by setting the scalable flag to false.
    if (scalable) {
      scalableFlags[pos] = false;
    }
  }
  // Then apply dimension permutation if present.
  if (!outerDimsPerm.empty()) {
    applyPermutationToVector(tileSizes, outerDimsPerm);
    applyPermutationToVector(scalableFlags, outerDimsPerm);
  }
}

/// Helper function to map `linalg.pack/unpack` operation tile sizes from the
/// packed dimension to the unpacked dimension.
/// 1. Undo the outer dimension permutation, if present, by applying the
///    inverted permutation.
/// 2. Multiply the inner dimension tile sizes by the corresponding inner
///    tile factors. Handles static and scalable tile sizes but ignores dynamic
///    sizes.
template <typename PackUnpackType>
static void undoPermutationAndScaleTileSizes(PackUnpackType op,
                                             SmallVector<int64_t> &tileSizes,
                                             SmallVector<bool> &scalableFlags) {
  SmallVector<int64_t> innerTiles(op.getStaticInnerTiles());
  SmallVector<bool> innerTileScalableFlags(innerTiles.size(), false);
  // Infer scalable tile sizes and flags if present.
  if (auto sizesAndScalableFlags =
          getScalableTileSizesAndFlags(op.getMixedTiles())) {
    innerTiles = sizesAndScalableFlags->first;
    innerTileScalableFlags = sizesAndScalableFlags->second;
  }
  ArrayRef<int64_t> innerDimPos = op.getInnerDimsPos();
  ArrayRef<int64_t> outerDimsPerm = op.getOuterDimsPerm();
  // First undo dimension permutation if present.
  if (!outerDimsPerm.empty()) {
    auto invertedPerm = invertPermutationVector(outerDimsPerm);
    applyPermutationToVector(tileSizes, invertedPerm);
    applyPermutationToVector(scalableFlags, invertedPerm);
  }
  assert(llvm::none_of(scalableFlags, [](bool scalable) { return scalable; }) &&
         "Tile sizes for outer dims should not be scalable!");
  // Then unscale tile sizes by multiplying the inner tile sizes and setting the
  // corresponding scalable flags to true.
  for (auto [pos, size, scalable] :
       llvm::zip_equal(innerDimPos, innerTiles, innerTileScalableFlags)) {
    // Ignore non-scalable dynamic inner tile sizes.
    if (ShapedType::isDynamic(size)) {
      continue;
    }
    tileSizes[pos] *= size;
    scalableFlags[pos] = scalableFlags[pos] || scalable;
  }
}

/// Transforms tiling sizes from the packed domain back to the unpacked
/// domain for a `PackOp` by scaling the inner dimensions and
/// reversing outer dimension permutations.
static void scaleAndPermutateTilingForPackOp(linalg::PackOp packOp,
                                             SmallVector<int64_t> &tileSizes,
                                             SmallVector<bool> &scalableFlags) {
  undoPermutationAndScaleTileSizes<linalg::PackOp>(packOp, tileSizes,
                                                   scalableFlags);
}

/// Transforms tiling sizes from the packed domain back to the unpacked
/// domain for a `UnPackOp` by scaling the inner dimensions and
/// reversing outer dimension permutations.
static void
undoScaleAndPermutateTilingForUnpackOp(linalg::UnPackOp unpackOp,
                                       SmallVector<int64_t> &tileSizes,
                                       SmallVector<bool> &scalableFlags) {
  undoPermutationAndScaleTileSizes<linalg::UnPackOp>(unpackOp, tileSizes,
                                                     scalableFlags);
}

/// A helper class that propagates and sets lowering configurations for multiple
/// compute operations.
///
/// Internally, it uses `IterationDimTracker` to associate tile sizes with the
/// corresponding global dimension indices. The process works as follows:
///   - Initialize with the root operation’s tiling sizes from
///     `setRootConfigImpl`.
///   - Adjust the root tile sizes if needed, using information from all compute
///     ops.
///   - Assign tile sizes to any remaining unspecified dimensions, following
///     a priority scheme determined by operation type.
///   - Produce the `VectorReduction` tiling level for all non-root operations.
///   - Separate `VectorCommonParallel` and `VectorInnerParallel` tiling.
///     Note: the concept of `VectorCommonParallel` is currently abused, it can
///     be used to refer to a parallel loop present either in all compute ops or
///     in the root op.
///   - Map global dimension indices back to local indices, and apply the
///     final tiling configuration to each compute operation.
class MultiLoweringConfigGenerator {
public:
  /// Factory method to creates and returns a MultiLoweringConfigGenerator. May
  /// return null on failure.
  static std::unique_ptr<MultiLoweringConfigGenerator>
  create(Operation *rootOperation, ArrayRef<Operation *> computeOps);

  MultiLoweringConfigGenerator() = delete;

  /// Load the root op lowering config, and store its tiling info using global
  /// dimension indices.
  void loadRootLoweringConfig();

  /// Get the vector tile sizes favoured by non-root operations.
  void getVecTileSizesForNonRootOps(mlir::FunctionOpInterface entryPointFn);

  /// Adjust the root op tiling sizes based on non-root ops and root result
  /// type.
  void adjustTileSizesForRootOp();

  /// Fills the vector parallel tile sizes that haven't been set yet with values
  /// from non-root ops. Pack ops are prioritized for good performance.
  void fillTileSizesWithNonRootOps();

  /// Fill `VectorReduction` on all reduction dimensions of non-root generic
  /// operations. At this stage, common/inner dimensions have not yet been
  /// split, so use values from `VectorCommonParallelTiles` to fill.
  void getGenericReductionTileSizes();

  /// Split parallel vector tile sizes into common parts and op-specific
  /// parts. Note: the concept of `VectorCommonParallel` is currently abused to
  /// refer to either:
  /// (1) a parallel (non-reduction) loop dimension that appears in all
  ///     compute operations,
  /// (2) a parallel (non-reduction) loop dimension that appears in the
  ///     root operation (not necessary in all operations).
  void splitCommonInnerVectorTiles();

  /// Sets new tiling configurations for all compute operations (including the
  /// root op).
  void setNewTilingConfigs();

private:
  /// Initialize the MultiLoweringConfigGenerator with given attributes.
  explicit MultiLoweringConfigGenerator(
      Operation *rootOperation,
      IREE::CPU::LoweringConfigAttr rootLoweringConfig,
      ArrayRef<Operation *> computeOps)
      : rootOperation(rootOperation), rootLoweringConfig(rootLoweringConfig),
        computeOps(computeOps), dimTracker(IterationDimTracker(computeOps)) {}

  /// The Pack op requires special vector tile sizes, which are determined using
  /// getPackVectorTileSize to achieve optimal performance (e.g., a 16x16 tile
  /// size on AVX512 to generate efficient transpose code for the Pack op).
  ///
  /// Example:
  /// For a Matmul RHS Pack op with `outer_dims_perm = [1, 0]` and `inner_tiles
  /// = [16, 1]`, `getPackVectorTileSize` initially returns `[1, 1]`. Since the
  /// `MultiLoweringConfigGenerator` propagates tiling of the outer (unpacked)
  /// dimensions, `scaleAndPermutateTilingForPackOp` translates the
  /// tile sizes from `[1, 1]` to `[1, 16]`.
  ///
  /// As a result, the Pack op expects its producer (potentially the root op) to
  /// use tile sizes `[1, 16]` for those two dimensions, enabling tile-and-fuse
  /// optimizations.
  SizesAndScalableFlags
  getVecTileSizesForNonRootPackOp(mlir::FunctionOpInterface entryPointFn,
                                  linalg::PackOp packOp);

  /// Simply returns the inner tile sizes for a non-root `UnPackOp`, used to
  /// help fusion. Dynamic sizes are replaced with 0 to indicate that tiling
  /// size is unknown. Note: the method is designed for fusion cases in
  /// data-tiling, like `matmul->generic->unpack`.
  SizesAndScalableFlags
  getVecTileSizesForNonRootUnPackOp(linalg::UnPackOp unpackOp);

  /// Returns tile sizes for a non-root `GenericOp`.
  /// The selection logic is the same as `setElementwiseGenericOpRootConfig`.
  ///
  /// TODO (zhewen): Merge this function to avoid duplication.
  SmallVector<int64_t>
  getVecTileSizesForNonRootGenericOp(mlir::FunctionOpInterface entryPointFn,
                                     linalg::GenericOp genericOp);

  /// Returns true if the distribution tiling leaves the packed inner dim
  /// `innerIdx` of `unpackOp`'s source untiled in the producer of that source.
  /// Returns false if this cannot be established.
  bool isPackedInnerDimUntiledByDistribution(linalg::UnPackOp unpackOp,
                                             int64_t innerIdx);

  /// Returns true if the source of `unpackOp` depends on the root operation,
  /// i.e. the unpack is fused as a consumer of the root.
  bool isRootConsumerUnpack(linalg::UnPackOp unpackOp);

  /// Captures the `distribution`-level inner tile alignment of a scalable
  /// `linalg.unpack` fused as a consumer of the root operation.
  void captureConsumerUnpackDistributionAlignment(
      linalg::UnPackOp unpackOp,
      const SizesAndScalableFlags &scalableTilesFlags,
      ArrayRef<int64_t> tileSizes, ArrayRef<bool> scalableFlags,
      SmallVectorImpl<std::pair<IREE::CPU::TilingLevel, SmallVector<int64_t>>>
          &perLevel);

  Operation *rootOperation;
  IREE::CPU::LoweringConfigAttr rootLoweringConfig;
  SmallVector<Operation *> computeOps;

  IterationDimTracker dimTracker;
  // For each tiling level, store per-dimension tiling information.
  // TilingLevel -> (global loop dimension index -> tile size / scalable flag)
  llvm::SmallDenseMap<IREE::CPU::TilingLevel, SmallVector<int64_t>>
      globalTileSizes;
  llvm::SmallDenseMap<IREE::CPU::TilingLevel, SmallVector<bool>>
      globalScalableTileFlags;

  // Store the vector parallel tile sizes preferred by non-root operations.
  // Operation -> (global loop dimension index -> tile size)
  llvm::SmallDenseMap<Operation *, SmallVector<int64_t>> nonRootOpVecTileSizes;

  // Store the vector parallel scalable flags preferred by non-root operations.
  // Operation -> (global loop dimension index -> scalable flag)
  llvm::SmallDenseMap<Operation *, SmallVector<bool>> nonRootOpScalableFlags;
};

std::unique_ptr<MultiLoweringConfigGenerator>
MultiLoweringConfigGenerator::create(Operation *rootOperation,
                                     ArrayRef<Operation *> computeOps) {
  if (!llvm::is_contained(computeOps, rootOperation)) {
    // Root operation may not be included in the compute ops, after
    // `shouldSetLoweringConfig`.
    return nullptr;
  }

  auto rootLoweringConfig =
      getLoweringConfig<IREE::CPU::LoweringConfigAttr>(rootOperation);
  if (!rootLoweringConfig) {
    // Propagation is only available for IREE::CPU::LoweringConfigAttr.
    return nullptr;
  }

  return std::unique_ptr<MultiLoweringConfigGenerator>(
      new MultiLoweringConfigGenerator(rootOperation, rootLoweringConfig,
                                       computeOps));
}

void MultiLoweringConfigGenerator::loadRootLoweringConfig() {
  const int64_t totalLoopNum = dimTracker.getTotalLoopNum();

  auto loadTilingLevel = [&](IREE::CPU::TilingLevel level) {
    SmallVector<int64_t> sizes;
    SmallVector<bool> flags;
    if (level == IREE::CPU::TilingLevel::DistributionTiles) {
      assert(rootLoweringConfig.hasWorkgroupTilingLevel() &&
             "Expected root lowering config to have workgroup tiling level.");
      sizes = rootLoweringConfig.getWorkgroupTileSizes();
      flags.resize(sizes.size(), false);
    } else if (level == IREE::CPU::TilingLevel::VectorCommonParallelTiles) {
      if (rootLoweringConfig.hasTilingLevel(llvm::to_underlying(level))) {
        auto attr = cast<IREE::Codegen::LoweringConfigTilingLevelAttr>(
            rootLoweringConfig.getTilingLevelAttr(llvm::to_underlying(level)));
        sizes.assign(attr.getSizes());
        // Only `VectorCommonParallel` has scalable flags.
        flags.assign(attr.getScalableFlags());
      }
    } else {
      if (rootLoweringConfig.hasTilingLevel(llvm::to_underlying(level))) {
        sizes = rootLoweringConfig.getStaticTilingLevelSizes(
            llvm::to_underlying(level), rootOperation);
        flags.resize(sizes.size(), false);
      }
    }

    // `MultiLoweringConfigGenerator` propagates tiling on the unpacked
    // dimensions, while `rootLoweringConfig` defines tiling on the packed
    // inner dimensions. Therefore, use
    // `scaleAndPermutateTilingForPackOp` to translate tiling information
    // from the packed back to the unpacked dimensions.
    if (auto packOp = dyn_cast<linalg::PackOp>(rootOperation);
        packOp && !sizes.empty()) {
      scaleAndPermutateTilingForPackOp(packOp, sizes, flags);
    }

    // Map the tiling information from the op-level local dimension indices
    // to dispatch-region global dimension indices.
    globalTileSizes[level].assign(totalLoopNum, 0);
    globalScalableTileFlags[level].assign(totalLoopNum, false);
    for (auto [pos, size, flag] : llvm::enumerate(sizes, flags)) {
      int64_t globalDimIdx = dimTracker.getGlobalDimIdx(rootOperation, pos);
      globalTileSizes[level][globalDimIdx] = size;
      globalScalableTileFlags[level][globalDimIdx] = flag;
    }
  };

  // Load all tiling levels.
  for (int i : IREE::CPU::getTilingLevelsAsInts()) {
    loadTilingLevel(static_cast<IREE::CPU::TilingLevel>(i));
  }
}

void MultiLoweringConfigGenerator::getVecTileSizesForNonRootOps(
    mlir::FunctionOpInterface entryPointFn) {
  for (auto op : computeOps) {
    // Tile sizes have been initialized from the root op, so skip it.
    if (op == rootOperation) {
      continue;
    }
    if (auto packOp = dyn_cast<linalg::PackOp>(op)) {
      std::tie(nonRootOpVecTileSizes[op], nonRootOpScalableFlags[op]) =
          getVecTileSizesForNonRootPackOp(entryPointFn, packOp);
    } else if (auto unpackOp = dyn_cast<linalg::UnPackOp>(op)) {
      std::tie(nonRootOpVecTileSizes[op], nonRootOpScalableFlags[op]) =
          getVecTileSizesForNonRootUnPackOp(unpackOp);
    } else if (auto genericOp = dyn_cast<linalg::GenericOp>(op)) {
      nonRootOpVecTileSizes[op] =
          getVecTileSizesForNonRootGenericOp(entryPointFn, genericOp);
    } else {
      LDBG() << "Ignoring unknown operation type for non-root op: " << *op;
    }
  }
}

void MultiLoweringConfigGenerator::adjustTileSizesForRootOp() {
  ArrayRef<int64_t> rootOpGlobalDims =
      dimTracker.getAllGlobalDimIdx(rootOperation);
  int64_t vscaleMax =
      getVscaleMax(IREE::HAL::ExecutableTargetAttr::lookup(rootOperation));
  auto adjust = [&](Operation *op, ArrayRef<int64_t> vecTileSize,
                    IREE::CPU::TilingLevel level,
                    llvm::function_ref<int64_t(int64_t, int64_t)> updater) {
    for (auto [pos, size] : llvm::enumerate(vecTileSize)) {
      int64_t globalDimIdx = dimTracker.getGlobalDimIdx(op, pos);
      if (size <= 0 || !llvm::is_contained(rootOpGlobalDims, globalDimIdx)) {
        continue;
      }
      globalTileSizes[level][globalDimIdx] =
          updater(globalTileSizes[level][globalDimIdx], size);
    }
  };
  auto adjustScalableFlags = [&](Operation *op, ArrayRef<bool> scalableFlags,
                                 IREE::CPU::TilingLevel level,
                                 llvm::function_ref<bool(bool, bool)> updater) {
    for (auto [pos, flag] : llvm::enumerate(scalableFlags)) {
      int64_t globalDimIdx = dimTracker.getGlobalDimIdx(op, pos);
      if (!flag || !llvm::is_contained(rootOpGlobalDims, globalDimIdx)) {
        continue;
      }
      globalScalableTileFlags[level][globalDimIdx] =
          updater(globalScalableTileFlags[level][globalDimIdx], flag);
    }
  };
  auto align = [](int64_t oldSize, int64_t newSize) {
    return llvm::alignTo(oldSize, newSize);
  };
  auto overwrite = [](auto oldVal, auto newVal) { return newVal; };
  // Adjust root op tiling sizes with non-root op.
  for (auto &[op, vecTileSize] : nonRootOpVecTileSizes) {
    if (isa<linalg::PackOp>(op)) {
      if (isa<IREE::LinalgExt::OnlineAttentionOp>(rootOperation)) {
        // Pack tile-size adjustment is mainly for producer/consumer fusion. For
        // online attention, the downstream pack represents the store-side
        // layout and should not drive the attention's tiling config.
        continue;
      }
      // For pack op, align the distribution tile size and overwrite the
      // vector parallel tile size and scalable flag. Distribution tiles for
      // scalable inner tiles are aligned to their largest runtime size (base *
      // vscaleMax).
      SmallVector<bool> packScalableFlags = nonRootOpScalableFlags.lookup(op);
      SmallVector<int64_t> distAlignTiles(vecTileSize.begin(),
                                          vecTileSize.end());
      for (auto [i, scalable] : llvm::enumerate(packScalableFlags)) {
        if (scalable && i < distAlignTiles.size() && distAlignTiles[i] > 0) {
          distAlignTiles[i] *= vscaleMax;
        }
      }
      adjust(op, distAlignTiles, IREE::CPU::TilingLevel::DistributionTiles,
             align);
      adjust(op, vecTileSize, IREE::CPU::TilingLevel::VectorCommonParallelTiles,
             overwrite);
      adjustScalableFlags(op, packScalableFlags,
                          IREE::CPU::TilingLevel::VectorCommonParallelTiles,
                          overwrite);
    } else if (auto unpackOp = dyn_cast<linalg::UnPackOp>(op)) {
      // For unpack op, just overwrite the vector parallel tile size and the
      // scalable flag. However, dimension tracking is expected be broken in the
      // case of `generic -> unpack`, since only the unpacked dimensions are
      // propagated. To correct this, use the generic op result indexing map to
      // update the tracking.
      //
      // Example: If the generic op result has an affine map
      //          (d0, d1, d2, d3) -> (d0, d1, d2, d3),
      //          we use `vecTileSize` to adjust (d2, d3) instead of (d0, d1).
      auto linalgOp = unpackOp.getSource().getDefiningOp<linalg::LinalgOp>();
      if (!linalgOp) {
        continue;
      }
      AffineMap indexingMap = linalgOp.getIndexingMapMatchingResult(
          cast<OpResult>(unpackOp.getSource()));
      SmallVector<int64_t> adjustedTileSize(linalgOp.getNumLoops(), 0);
      SmallVector<bool> adjustedScalableFlags(linalgOp.getNumLoops(), false);
      SmallVector<bool> scalableFlags = nonRootOpScalableFlags.lookup(op);
      for (auto [expr, tileSize, flag] : llvm::zip_equal(
               indexingMap.getResults().take_back(vecTileSize.size()),
               vecTileSize, scalableFlags)) {
        auto dimExpr = dyn_cast<AffineDimExpr>(expr);
        if (!dimExpr) {
          continue;
        }
        adjustedTileSize[dimExpr.getPosition()] = tileSize;
        adjustedScalableFlags[dimExpr.getPosition()] = flag;
      }
      adjust(linalgOp.getOperation(), adjustedTileSize,
             IREE::CPU::TilingLevel::VectorCommonParallelTiles, overwrite);
      adjustScalableFlags(linalgOp.getOperation(), adjustedScalableFlags,
                          IREE::CPU::TilingLevel::VectorCommonParallelTiles,
                          overwrite);
    }
  }

  // Adjust root op tiling sizes with root result element type.
  // Make sure the innermost tile size times element size is multiple
  // of byte bits. This is required for now because we do not fully
  // support sub-byte vector stores. Once vector stores are supported
  // then this can be eliminated. Note that emulating sub-byte sized vector
  // loads and stores will have a performance impact.
  auto resultTypes = rootOperation->getResultTypes();
  if (!resultTypes.empty()) {
    Type elementType = getElementTypeOrSelf(resultTypes[0]);
    unsigned int elementTypeSize;
    if (auto complexType = dyn_cast<ComplexType>(elementType)) {
      elementTypeSize =
          2 * complexType.getElementType().getIntOrFloatBitWidth();
    } else {
      elementTypeSize = elementType.getIntOrFloatBitWidth();
    }
    // For now just enable for i1.
    if (elementTypeSize == 1) {
      SmallVector<int64_t> vecTileSize(rootOpGlobalDims.size(), 0);
      vecTileSize.back() = 8;
      adjust(rootOperation, vecTileSize,
             IREE::CPU::TilingLevel::VectorCommonParallelTiles, align);
    }
  }
}

void MultiLoweringConfigGenerator::fillTileSizesWithNonRootOps() {
  SmallVector<std::pair<Operation *, SmallVector<int64_t>>> opToVecTileSize(
      nonRootOpVecTileSizes.begin(), nonRootOpVecTileSizes.end());
  // Prioritize PackOps for performance on the data-tiling path starting from
  // the global optimization phase. PackOps have transpose semantics, and
  // prioritizing them helps optimize memory access patterns. In the path that
  // starts from dispatch creation path, these ops are filtered out by
  // shouldSetLoweringConfig.
  llvm::sort(opToVecTileSize, [](auto &a, auto &b) {
    return isa<linalg::PackOp>(a.first) > isa<linalg::PackOp>(b.first);
  });
  for (auto &[op, vecTileSize] : opToVecTileSize) {
    for (auto [pos, size] : llvm::enumerate(vecTileSize)) {
      int64_t globalDimIdx = dimTracker.getGlobalDimIdx(op, pos);
      int64_t &tile =
          globalTileSizes[IREE::CPU::TilingLevel::VectorCommonParallelTiles]
                         [globalDimIdx];
      // Only set the tile size if it hasn't been assigned yet.
      if (tile == 0 && size > 0) {
        tile = size;
        auto it = nonRootOpScalableFlags.find(op);
        if (it != nonRootOpScalableFlags.end() && pos < it->second.size()) {
          globalScalableTileFlags
              [IREE::CPU::TilingLevel::VectorCommonParallelTiles]
              [globalDimIdx] = it->second[pos];
        }
      }
    }
  }
}

void MultiLoweringConfigGenerator::getGenericReductionTileSizes() {
  for (auto &[op, vecTileSize] : nonRootOpVecTileSizes) {
    if (!isa<linalg::GenericOp>(op)) {
      continue;
    }
    SmallVector<utils::IteratorType> iterTypes =
        cast<TilingInterface>(op).getLoopIteratorTypes();
    for (auto [pos, pair] :
         llvm::enumerate(llvm::zip_equal(vecTileSize, iterTypes))) {
      auto [size, iterType] = pair;
      if (iterType == utils::IteratorType::parallel) {
        continue;
      }
      int64_t globalDimIdx = dimTracker.getGlobalDimIdx(op, pos);
      globalTileSizes[IREE::CPU::TilingLevel::VectorReductionTiles]
                     [globalDimIdx] = size;
      globalScalableTileFlags
          [IREE::CPU::TilingLevel::VectorReductionTiles]
          [globalDimIdx] = globalScalableTileFlags
              [IREE::CPU::TilingLevel::VectorCommonParallelTiles][globalDimIdx];
    }
  }
}

void MultiLoweringConfigGenerator::splitCommonInnerVectorTiles() {
  ArrayRef<int64_t> rootOpGlobalDims =
      dimTracker.getAllGlobalDimIdx(rootOperation);
  const int64_t totalLoopNum = dimTracker.getTotalLoopNum();

  // Initialize inner parallel tiles.
  globalTileSizes[IREE::CPU::TilingLevel::VectorInnerParallelTiles].assign(
      totalLoopNum, 0);
  globalScalableTileFlags[IREE::CPU::TilingLevel::VectorInnerParallelTiles]
      .assign(totalLoopNum, false);

  auto isReductionDim = [&](int64_t globalDimIdx) {
    return globalTileSizes[IREE::CPU::TilingLevel::VectorReductionTiles]
                          [globalDimIdx] > 0;
  };

  SmallVector<int64_t> &commonSizes =
      globalTileSizes[IREE::CPU::TilingLevel::VectorCommonParallelTiles];
  SmallVector<bool> &commonFlags = globalScalableTileFlags
      [IREE::CPU::TilingLevel::VectorCommonParallelTiles];
  SmallVector<int64_t> &innerSizes =
      globalTileSizes[IREE::CPU::TilingLevel::VectorInnerParallelTiles];
  SmallVector<bool> &innerFlags =
      globalScalableTileFlags[IREE::CPU::TilingLevel::VectorInnerParallelTiles];
  for (auto [globalDimIdx, size, flag] :
       llvm::enumerate(commonSizes, commonFlags)) {
    // "Common" means a parallel loop present either in all compute ops or in
    // the root op.
    if ((dimTracker.presentInAllOps(globalDimIdx) ||
         llvm::is_contained(rootOpGlobalDims, globalDimIdx)) &&
        !isReductionDim(globalDimIdx)) {
      continue;
    }
    innerSizes[globalDimIdx] = size;
    innerFlags[globalDimIdx] = flag;
    commonSizes[globalDimIdx] = 0;
    commonFlags[globalDimIdx] = false;
  }
}

/// Captures the inner-tile alignment of a scalable `linalg.pack/unpack` at
/// tiling `level` from its (unpacked-domain) loop tile sizes.
template <typename PackUnpackType>
static void captureInnerTileAlignment(
    PackUnpackType op, const SizesAndScalableFlags &scalableTilesFlags,
    IREE::CPU::TilingLevel level, ArrayRef<int64_t> tileSizes,
    ArrayRef<bool> scalableFlags,
    std::optional<vector::VscaleRange> vscaleRange,
    SmallVectorImpl<std::pair<IREE::CPU::TilingLevel, SmallVector<int64_t>>>
        &perLevel) {
  static_assert(
      std::is_same_v<PackUnpackType, linalg::PackOp> ||
          std::is_same_v<PackUnpackType, linalg::UnPackOp>,
      "Inner tile alignment hints can only be captured for pack/unpack ops!");
  int64_t rank = std::is_same_v<PackUnpackType, linalg::PackOp>
                     ? op.getSourceRank()
                     : op.getDestRank();
  SmallVector<int64_t> alignments(
      rank, llvm::to_underlying(mlir::InnerTileAlignment::Unknown));
  bool any = false;
  for (auto [i, pos] : llvm::enumerate(op.getInnerDimsPos())) {
    if (pos >= tileSizes.size() || pos >= scalableFlags.size()) {
      continue;
    }
    bool innerScalable = scalableTilesFlags.second[i];
    bool loopScalable = scalableFlags[pos];
    // Two static sizes are related by static shape inference downstream, which
    // needs no hint.
    if (!innerScalable && !loopScalable) {
      continue;
    }
    mlir::InnerTileAlignment kind = getInnerTileAlignment(
        tileSizes[pos], loopScalable, scalableTilesFlags.first[i],
        innerScalable, vscaleRange);
    alignments[pos] = llvm::to_underlying(kind);
    if (kind != mlir::InnerTileAlignment::Unknown) {
      any = true;
    }
  }
  if (any) {
    perLevel.emplace_back(level, std::move(alignments));
  }
}

bool MultiLoweringConfigGenerator::isRootConsumerUnpack(
    linalg::UnPackOp unpackOp) {
  Operation *source = unpackOp.getSource().getDefiningOp();
  if (!source || source->getBlock() != rootOperation->getBlock()) {
    return false;
  }
  if (source == rootOperation) {
    return true;
  }
  BackwardSliceOptions options;
  options.inclusive = false;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *sliceOp) {
    return sliceOp->getBlock() == rootOperation->getBlock();
  };
  SetVector<Operation *> slice;
  if (failed(getBackwardSlice(source, &slice, options))) {
    return false;
  }
  return slice.contains(rootOperation);
}

bool MultiLoweringConfigGenerator::isPackedInnerDimUntiledByDistribution(
    linalg::UnPackOp unpackOp, int64_t innerIdx) {
  auto source = dyn_cast<OpResult>(unpackOp.getSource());
  if (!source) {
    return false;
  }
  auto producer = dyn_cast<linalg::LinalgOp>(source.getOwner());
  if (!producer || !llvm::is_contained(computeOps, producer.getOperation())) {
    return false;
  }
  // The packed source holds the outer dims first, one per destination dim,
  // followed by the inner tile dims.
  int64_t sourceDim = unpackOp.getDestRank() + innerIdx;
  AffineMap map = producer.getIndexingMapMatchingResult(source);
  if (sourceDim >= map.getNumResults()) {
    return false;
  }
  auto dimExpr = dyn_cast<AffineDimExpr>(map.getResult(sourceDim));
  if (!dimExpr) {
    return false;
  }
  int64_t globalDimIdx =
      dimTracker.getGlobalDimIdx(producer, dimExpr.getPosition());
  return globalTileSizes[IREE::CPU::TilingLevel::DistributionTiles]
                        [globalDimIdx] == 0;
}

/// The `distribution` hint of a `linalg.unpack` fused as a consumer describes
/// the tile in the domain of the path that receives it. Consumer fusion of an
/// unpack receives a tile of its packed source and reads `Equal` on a
/// destination dim as "the packed inner dim of that dim is not tiled": it then
/// skips comparing the operand's inner size with the inner tile, and never
/// collapses outer dims. So the hint is `Equal` iff the root's distribution
/// leaves the producer's packed inner dim untiled, whatever the number of outer
/// tiles per workgroup. Otherwise no hint is set, as consumer fusion reads no
/// other kind. Like every inner tile alignment hint, this is only set on a dim
/// whose inner tile or loop tile is scalable; a dim with two static sizes gets
/// `Unknown`, since static shape inference relates them without a hint.
void MultiLoweringConfigGenerator::captureConsumerUnpackDistributionAlignment(
    linalg::UnPackOp unpackOp, const SizesAndScalableFlags &scalableTilesFlags,
    ArrayRef<int64_t> tileSizes, ArrayRef<bool> scalableFlags,
    SmallVectorImpl<std::pair<IREE::CPU::TilingLevel, SmallVector<int64_t>>>
        &perLevel) {
  SmallVector<int64_t> alignments(
      unpackOp.getDestRank(),
      llvm::to_underlying(mlir::InnerTileAlignment::Unknown));
  bool any = false;
  for (auto [i, pos] : llvm::enumerate(unpackOp.getInnerDimsPos())) {
    if (pos >= tileSizes.size() || pos >= scalableFlags.size()) {
      continue;
    }
    // Two static sizes are related by static shape inference downstream, which
    // needs no hint.
    if (!scalableTilesFlags.second[i] && !scalableFlags[pos]) {
      continue;
    }
    if (!isPackedInnerDimUntiledByDistribution(unpackOp, i)) {
      continue;
    }
    alignments[pos] = llvm::to_underlying(mlir::InnerTileAlignment::Equal);
    any = true;
  }
  if (any) {
    perLevel.emplace_back(IREE::CPU::TilingLevel::DistributionTiles,
                          std::move(alignments));
  }
}

/// Infers the `distribution`-level inner tile alignments of a `linalg.pack`
/// that consumes a `linalg.unpack` fused as a consumer of the root operation.
/// `unpackTileSizes` and `unpackScalableFlags` are the unpack's distribution
/// tile in its unpacked (destination) domain, i.e. the root's outer tile count
/// times the unpack's inner tile, which is also the pack's source domain.
///
/// The hint describes the tile in the domain of the path that receives it. Pack
/// consumer fusion receives that unpacked-domain tile `L` and compares it with
/// the pack's inner tile `P`: `Equal` iff `L == P` (the same constant or the
/// same multiple of vscale), `Multiple` iff `L` is a multiple of `P`, else
/// `Unknown`. It must not inherit the unpack's `Equal`, which states that the
/// packed inner dim is untiled, not that `L` is one inner tile: under `Equal`
/// pack consumer fusion folds the outer size to 1. As for the other hints, a
/// dim whose `L` and `P` are both static gets `Unknown`.
///
/// Returns an empty vector if nothing could be inferred.
static SmallVector<int64_t> inferDistributionAlignmentForUnpackConsumerPack(
    linalg::PackOp packOp, ArrayRef<int64_t> unpackTileSizes,
    ArrayRef<bool> unpackScalableFlags,
    std::optional<vector::VscaleRange> vscaleRange) {
  std::optional<SizesAndScalableFlags> packScalableTilesFlags =
      getScalableTileSizesAndFlags(packOp.getMixedTiles());
  if (!packScalableTilesFlags) {
    return {};
  }
  SmallVector<std::pair<IREE::CPU::TilingLevel, SmallVector<int64_t>>> perLevel;
  captureInnerTileAlignment<linalg::PackOp>(
      packOp, *packScalableTilesFlags,
      IREE::CPU::TilingLevel::DistributionTiles, unpackTileSizes,
      unpackScalableFlags, vscaleRange, perLevel);
  if (perLevel.empty()) {
    return {};
  }
  return std::move(perLevel.front().second);
}

void MultiLoweringConfigGenerator::setNewTilingConfigs() {
  SmallVector<IREE::CPU::TilingLevel> tilingLevels;
  tilingLevels.reserve(globalTileSizes.size());
  for (const auto &entry : globalTileSizes) {
    tilingLevels.push_back(entry.first);
  }
  std::sort(tilingLevels.begin(), tilingLevels.end());

  std::optional<vector::VscaleRange> vscaleRange =
      getVscaleRange(IREE::HAL::ExecutableTargetAttr::lookup(rootOperation));
  for (auto op : computeOps) {
    SmallVector<utils::IteratorType> iterTypes =
        cast<TilingInterface>(op).getLoopIteratorTypes();
    int numLoops = iterTypes.size();
    SmallVector<IREE::CPU::LoweringConfigLevelInfo> newTilingInfo;
    SmallVector<std::pair<IREE::CPU::TilingLevel, SmallVector<int64_t>>>
        perLevelAlignments;
    // Collect new tiling info.
    for (IREE::CPU::TilingLevel level : tilingLevels) {
      SmallVector<int64_t> tileSizes(numLoops, 0);
      SmallVector<bool> scalableFlags(numLoops, false);
      for (auto [pos, iterType] : llvm::enumerate(iterTypes)) {
        int64_t globalDimIdx = dimTracker.getGlobalDimIdx(op, pos);
        // Skip dimensions where the reduction iterator type and tiling level
        // mismatch. The XOR(^) means:
        //   - If the loop dimension is a reduction but the current tiling
        //   level is not `VectorReductionTiles`, skip it.
        //   - If the loop dimension is not a reduction but the current tiling
        //   level is `VectorReductionTiles`, skip it.
        if ((iterType == utils::IteratorType::reduction) ^
            (level == IREE::CPU::TilingLevel::VectorReductionTiles)) {
          // Producer ops are fused during reduction tiling, so their
          // parallel dims that correspond to root reduction dims need the
          // reduction tile sizes in their config.
          if (!(isProducerOfRootOp(op, rootOperation) &&
                level == IREE::CPU::TilingLevel::VectorReductionTiles &&
                iterType == utils::IteratorType::parallel)) {
            continue;
          }
        }
        tileSizes[pos] = globalTileSizes[level][globalDimIdx];
        scalableFlags[pos] = globalScalableTileFlags[level][globalDimIdx];
      }

      if (auto packOp = dyn_cast<linalg::PackOp>(op)) {
        // Capture this level's inner tile alignment for the pack's scalable
        // inner tiles from the loop tile sizes while they are still in the
        // unpacked domain.
        if (auto packScalableTilesFlags =
                getScalableTileSizesAndFlags(packOp.getMixedTiles())) {
          captureInnerTileAlignment<linalg::PackOp>(
              packOp, *packScalableTilesFlags, level, tileSizes, scalableFlags,
              vscaleRange, perLevelAlignments);
        }
        // `MultiLoweringConfigGenerator` propagates tiling on the
        // unpacked dimensions, while for a pack operation, `LoweringConfig`
        // defines tiling on the packed inner dimensions. Therefore, use
        // `undoScaleAndPermutateTilingForPackOp` to translate the tiling
        // information from the unpacked to the packed dimensions.
        undoScaleAndPermutateTilingForPackOp(packOp, tileSizes, scalableFlags);
      } else if (auto unpackOp = dyn_cast<linalg::UnPackOp>(op)) {
        // An unpack after the root that reads a packed value produced by a
        // linalg op shares its destination loops with the root's packed outer
        // dims. A producer unpack of the root does not, even if its source
        // comes from a linalg op.
        bool isAfterRootWithLinalgSource =
            unpackOp.getSource().getDefiningOp<linalg::LinalgOp>() &&
            op->getBlock() == rootOperation->getBlock() &&
            rootOperation->isBeforeInBlock(op);
        // Only an unpack whose source depends on the root is fused as a
        // consumer of the root. An unpack of an independent packed value (e.g.
        // the side input of an epilogue that also reads the root's result) is
        // fused as a producer of that epilogue instead.
        bool isConsumerUnpack =
            isAfterRootWithLinalgSource && isRootConsumerUnpack(unpackOp);
        // The `IterationDimTracker` ties an unpack's destination loops only to
        // the *outer* dims of its packed source operand, so `tileSizes` holds
        // the source's outer tiling for unpacks after the root. Map these onto
        // the destination unpacked domain by scaling and permuting with the
        // inner tile sizes. For a producer unpack of the root, the tile sizes
        // already are in the unpacked domain of the root.
        if ((level == IREE::CPU::TilingLevel::VectorCommonParallelTiles ||
             level == IREE::CPU::TilingLevel::DistributionTiles) &&
            isAfterRootWithLinalgSource) {
          undoScaleAndPermutateTilingForUnpackOp(unpackOp, tileSizes,
                                                 scalableFlags);
        }
        // A consumer unpack's distribution hint describes its packed source
        // tile, see `captureConsumerUnpackDistributionAlignment`. Every other
        // hint describes the tile in the unpacked domain.
        bool isConsumerDistribution =
            level == IREE::CPU::TilingLevel::DistributionTiles &&
            isConsumerUnpack;
        // An unpack after the root that does not depend on it is fused in a
        // direction that is not established here, so it gets no
        // direction-specific `distribution` hint.
        bool skipDistributionHint =
            level == IREE::CPU::TilingLevel::DistributionTiles &&
            isAfterRootWithLinalgSource && !isConsumerUnpack;
        // Capture this level's alignment for the unpack's scalable inner tiles
        // after converting them to the unpacked domain.
        std::optional<SizesAndScalableFlags> unpackScalableTilesFlags =
            getScalableTileSizesAndFlags(unpackOp.getMixedTiles());
        if (unpackScalableTilesFlags && !skipDistributionHint) {
          if (isConsumerDistribution) {
            captureConsumerUnpackDistributionAlignment(
                unpackOp, *unpackScalableTilesFlags, tileSizes, scalableFlags,
                perLevelAlignments);
          } else {
            captureInnerTileAlignment<linalg::UnPackOp>(
                unpackOp, *unpackScalableTilesFlags, level, tileSizes,
                scalableFlags, vscaleRange, perLevelAlignments);
          }
        }
        // A pack that consumes this unpack gets no lowering config (see
        // `shouldSetLoweringConfig`), and distribution tile sizes are only set
        // on the root operation, so this is the only place that knows the
        // unpacked-domain distribution tile of the pack's source. Record the
        // pack's distribution hint here; `annotateScalablePackConsumerOfUnpack`
        // keeps it.
        if (isConsumerDistribution) {
          for (Operation *user : unpackOp->getUsers()) {
            auto packOp = dyn_cast<linalg::PackOp>(user);
            if (!packOp || packOp.getSource() != unpackOp.getResult() ||
                llvm::is_contained(computeOps, user)) {
              continue;
            }
            SmallVector<int64_t> packAlignments =
                inferDistributionAlignmentForUnpackConsumerPack(
                    packOp, tileSizes, scalableFlags, vscaleRange);
            if (!packAlignments.empty()) {
              IREE::CPU::InnerTileAlignmentsAttr::setOnOp(
                  packOp, {{IREE::CPU::TilingLevel::DistributionTiles,
                            std::move(packAlignments)}});
            }
          }
        }
      }
      // Append tiling info.
      newTilingInfo.push_back(
          {level, std::move(tileSizes), std::move(scalableFlags)});
    }
    IREE::Codegen::LoweringConfigAttrInterface config =
        getNewLoweringConfig(rootOperation->getContext(), newTilingInfo,
                             /*setDistributionConfig=*/op == rootOperation);
    setLoweringConfig(op, config);
    if (!perLevelAlignments.empty()) {
      IREE::CPU::InnerTileAlignmentsAttr::setOnOp(op, perLevelAlignments);
    }
  }
}

SizesAndScalableFlags
MultiLoweringConfigGenerator::getVecTileSizesForNonRootPackOp(
    mlir::FunctionOpInterface entryPointFn, linalg::PackOp packOp) {
  SmallVector<int64_t> vecTileSizes =
      getPackVectorTileSizes(entryPointFn, packOp);
  SmallVector<bool> scalableFlags(vecTileSizes.size(), false);
  // Invert the Pack op's `outer_dims_perm` on `vecTileSizes` and
  // `scalableFlags`, then multiply `vecTileSizes` by the Pack op's
  // `inner_tiles` and set the corresponding `scalableFlags`.
  scaleAndPermutateTilingForPackOp(packOp, vecTileSizes, scalableFlags);
  return {vecTileSizes, scalableFlags};
}

SizesAndScalableFlags
MultiLoweringConfigGenerator::getVecTileSizesForNonRootUnPackOp(
    linalg::UnPackOp unpackOp) {
  // If we have static or scalable inner tile sizes, return these.
  if (auto sizesAndScalableFlags =
          getScalableTileSizesAndFlags(unpackOp.getMixedTiles())) {
    return *sizesAndScalableFlags;
  }
  // In case we have dynamic inner tile sizes, zero these out.
  SmallVector<int64_t> vecTileSizes(unpackOp.getStaticInnerTiles());
  for (auto &size : vecTileSizes) {
    if (ShapedType::isDynamic(size)) {
      size = 0;
    }
  }
  return {vecTileSizes, SmallVector<bool>(vecTileSizes.size(), false)};
}

SmallVector<int64_t>
MultiLoweringConfigGenerator::getVecTileSizesForNonRootGenericOp(
    mlir::FunctionOpInterface entryPointFn, linalg::GenericOp genericOp) {
  auto linalgOpInfo = LinalgOpInfo(genericOp);
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  auto targetMLTransInfo =
      TargetMLTransformInfo::getTargetMLTransformInfo(targetAttr);
  SmallVector<int64_t> vecTileSizes = getMinTilingSizesForEachDim(
      entryPointFn, genericOp, linalgOpInfo, targetMLTransInfo);

  auto vecPreProcStrategy = getVectorPreProcStrategy(genericOp);
  int64_t vecSize = getNativeVectorSizeInBytes(entryPointFn) / 4;
  for (auto &vecTileSize : vecTileSizes) {
    vecTileSize =
        roundUpToPow2(std::min(vecTileSize, vecSize),
                      vecPreProcStrategy == VectorPreProcStrategy::Masking);
  }
  limitVectorTileSizes(genericOp, vecTileSizes);
  return vecTileSizes;
}

/// Adjusts the tile sizes (carried by `rootOp`) to be aligned with
/// linalg.unpack inner tile sizes, if there are linalg.unpack producers. If the
/// tile sizes are not aligned, a stack buffer is needed because of
/// linalg.unpack tiling implementations.
/// Note: the method is designed for the case that unpack op is not fused with
/// mmt4d ops.
static LogicalResult
adjustTileSizesForRootUnPackOp(mlir::FunctionOpInterface entryPointFn,
                               Operation *rootOp) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(rootOp);
  if (!linalgOp) {
    return success();
  }
  auto loweringConfig =
      getLoweringConfig<IREE::CPU::LoweringConfigAttr>(linalgOp);
  if (!loweringConfig) {
    // Tile size adjustment is only available when the rootOp uses
    // IREE::CPU::LoweringConfigAttr.
    return success();
  }

  bool foundUnPackOp = false;
  SmallVector<int64_t> alignedSizes(linalgOp.getNumLoops(), 1);
  IREE::Codegen::ScalableTileFlags vecParallelScalableTileFlags(
      linalgOp.getNumLoops(), false);
  for (OpOperand *opOperand : linalgOp.getDpsInputOperands()) {
    auto unpackOp = opOperand->get().getDefiningOp<linalg::UnPackOp>();
    if (!unpackOp) {
      continue;
    }

    foundUnPackOp = true;
    auto idxMap = linalgOp.getMatchingIndexingMap(opOperand);
    LDBG() << "Find unpack op candidate: " << unpackOp;
    LDBG() << "The corresponding indexing map is: " << idxMap;

    SmallVector<int64_t> innerTiles = unpackOp.getStaticTiles();
    IREE::Codegen::ScalableTileFlags scalableFlags(innerTiles.size(), false);
    std::optional<SizesAndScalableFlags> sizesAndScalableFlags =
        getScalableTileSizesAndFlags(unpackOp.getMixedTiles());
    if (sizesAndScalableFlags) {
      innerTiles = sizesAndScalableFlags->first;
      scalableFlags = sizesAndScalableFlags->second;
    }
    ArrayRef<int64_t> dimPos = unpackOp.getInnerDimsPos();
    for (auto [pos, size, scalable] :
         llvm::zip_equal(dimPos, innerTiles, scalableFlags)) {
      if (ShapedType::isDynamic(size)) {
        continue;
      }
      auto dimExpr = dyn_cast<AffineDimExpr>(idxMap.getResult(pos));
      if (!dimExpr) {
        return failure();
      }
      int mappedPos = dimExpr.getPosition();
      alignedSizes[mappedPos] = std::lcm(alignedSizes[mappedPos], size);
      vecParallelScalableTileFlags[mappedPos] = scalable;
    }
  }

  if (!foundUnPackOp) {
    return success();
  }

  LDBG() << "The tile sizes for each dimension should be aligned to "
         << alignedSizes;

  // Fixup for making tileSizes be multiple of inner_tile_sizes. Scalable
  // distribution tiles are aligned to the largest possible inner tile
  // (base * vscaleMax).
  int64_t vscaleMax =
      getVscaleMax(IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn));
  SmallVector<IREE::CPU::LoweringConfigLevelInfo> tilingInfo =
      loweringConfig.getAvailableTilingInfo();
  for (IREE::CPU::LoweringConfigLevelInfo &info : tilingInfo) {
    SmallVector<int64_t> &tileSizes = info.sizes;
    for (auto idx : llvm::seq<int64_t>(0, tileSizes.size())) {
      if (tileSizes[idx] == 0) {
        continue;
      }
      int multiplier = (vecParallelScalableTileFlags[idx] &&
                        info.level == IREE::CPU::TilingLevel::DistributionTiles)
                           ? vscaleMax
                           : 1;
      tileSizes[idx] =
          llvm::alignTo(tileSizes[idx], alignedSizes[idx] * multiplier);
    }
    // Fixup for the scalable tile flags.
    if (info.level == IREE::CPU::TilingLevel::VectorCommonParallelTiles) {
      for (auto [idx, scalable] : enumerate(vecParallelScalableTileFlags)) {
        info.scalableFlags[idx] |= scalable;
      }
    }
  }

  IREE::Codegen::TranslationInfoAttr translationInfo =
      getTranslationInfo(entryPointFn);
  if (isOptEnabled(entryPointFn, getEnableLoopPeelingStr())) {
    // See #16406
    LDBG() << "unpack fusion does not work with peeling, falling back to "
              "non-peeling path";

    // Remove the "enable_loop_peeling" attr from pipelineConfig
    DictionaryAttr pipelineConfig = translationInfo.getConfiguration();
    auto enableLoopPeelingAttrName =
        getEnableLoopPeelingAttrName(rootOp->getContext());
    auto newPipelineConfigEntries = llvm::filter_to_vector(
        pipelineConfig.getValue(), [&](NamedAttribute entry) {
          return entry.getName() != enableLoopPeelingAttrName;
        });

    auto newPipelineConfig =
        DictionaryAttr::get(rootOp->getContext(), newPipelineConfigEntries);
    translationInfo = getCPUTranslationInfo(rootOp->getContext(),
                                            CPUPipeline::DoubleTilingExpert,
                                            newPipelineConfig);
  }

  IREE::Codegen::LoweringConfigAttrInterface newLoweringConfig =
      getNewLoweringConfig(rootOp->getContext(), tilingInfo,
                           /*setDistributionConfig=*/true);
  return setOpConfigAndEntryPointFnTranslation(
      entryPointFn, rootOp, newLoweringConfig, translationInfo);
}

/// Set the lowering configs for all the compute ops. The lowering config is
/// already set on `rootOperation`. We will duplicate the tile sizes of
/// distribution and common parallel dims to other compute ops (so they have
/// consistent configurations); set the tile size for the rest of dims. E.g., it
/// sets the lowering_config for reduction + broadcast + pack op like:
///
///   %11 = linalg.fill ... -> tensor<384xf32>
///   %12 = linalg.generic {
///     indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
///                      affine_map<(d0, d1) -> (d0)>,
///                      affine_map<(d0, d1) -> (d0)>],
///     iterator_types = ["parallel", "reduction"]}
///     ins(%5, %6 : tensor<384x528xf32>, tensor<384xf32>)
///     outs(%11 : tensor<384xf32>) {
///   ^bb0(%in: f32, %in_2: f32, %out: f32):
///     ...
///   } -> tensor<384xf32>
///   %13 = linalg.generic {
///     indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
///                      affine_map<(d0, d1) -> (d0)>,
///                      affine_map<(d0, d1) -> (d0, d1)>],
///     iterator_types = ["parallel", "parallel"]}
///     ins(%4, %12 : tensor<384x1024xf32>, tensor<384xf32>)
///     outs(%9 : tensor<384x1024xf32>) {
///   ^bb0(%in: f32, %in_2: f32, %out: f32):
///     ...
///   } -> tensor<384x1024xf32>
///   %pack = linalg.pack %13
///     inner_dims_pos = [0, 1]
///     inner_tiles = [16, 1]
///     into %14 : tensor<384x1024xf32> -> tensor<24x1024x16x1xf32>
///
/// The lowering config is set on `rootOperation`, which is the reduction ops in
/// this case. The configuration is [[X, 0], [Y, 0], [0, Z], [0, 0]]. The `d0`
/// is the common parallel dims for all the ops. The lowering config from
/// `rootOperation` sets the tile sizes for `d0` and the rest of dims in
/// reduction. But it does not have tile sizes for the rest of dims in
/// elementwise op and pack ops. This method sets the vectorization tile sizes
/// for other compute ops. E.g., [[X, 0], [Y, 0], [0, 0], [0, 16]] for the
/// elementwise operations and [[X, 0], [Y, 0], [0, 0], [0, 1]] for the pack op.
static LogicalResult
setLoweringConfigForComputeOps(mlir::FunctionOpInterface entryPointFn,
                               ArrayRef<Operation *> computeOps,
                               Operation *rootOperation) {
  std::unique_ptr<MultiLoweringConfigGenerator> generator =
      MultiLoweringConfigGenerator::create(rootOperation, computeOps);
  if (!generator) {
    return success();
  }

  // Step 1: Load the root operation’s lowering config, and map its tile sizes
  // to global dimension indices using IterationDimTracker.
  generator->loadRootLoweringConfig();

  // Step 2: Collect tile sizes favored by non-root ops, and use them to adjust
  // the root operation’s tile sizes.
  generator->getVecTileSizesForNonRootOps(entryPointFn);
  generator->adjustTileSizesForRootOp();

  // Step 3: Assign tile sizes for any remaining unspecified dimensions.
  generator->fillTileSizesWithNonRootOps();

  // Step 4: Derive reduction-level tiling sizes for non-root operations.
  generator->getGenericReductionTileSizes();

  // Step 5: Split parallel vector tile sizes into common parts and op-specific
  // parts.
  generator->splitCommonInnerVectorTiles();

  // Step 6: Set the lowering configs with new tile sizes.
  generator->setNewTilingConfigs();

  return success();
}

/// Helper method to set the dispatch to be lowered through the default
/// pipeline.
static LogicalResult
lowerUsingDefaultPipeline(mlir::FunctionOpInterface entryPointFn) {
  // If there is a translation info set, do nothing.
  if (getTranslationInfo(entryPointFn)) {
    return success();
  }
  // Otherwise lower using default pipeline.
  IREE::Codegen::TranslationInfoAttr translationInfo =
      getCPUTranslationInfo(entryPointFn->getContext(), CPUPipeline::Default);
  return setTranslationInfo(entryPointFn, translationInfo);
}

/// For a `linalg.pack` whose producer is a `linalg.unpack`, no lowering config
/// is assigned (see `shouldSetLoweringConfig`), so we cannot derive alignment
/// hints from that. The pack shares its (unpacked) iteration domain with the
/// producer unpack, which does carry a config, so for each tiling level present
/// on the unpack we compare that level's tile sizes against the pack's scalable
/// inner tiles and infer the inner tile alignment hints. Like
/// `inferDistributionAlignmentForUnpackConsumerPack`, this compares the real
/// unpacked-domain tile with the pack's inner tile.
static void annotateScalablePackConsumerOfUnpack(linalg::PackOp packOp) {
  auto unpackOp = packOp.getSource().getDefiningOp<linalg::UnPackOp>();
  if (!unpackOp) {
    return;
  }
  auto unpackConfig =
      getLoweringConfig<IREE::CPU::LoweringConfigAttr>(unpackOp);
  if (!unpackConfig) {
    return;
  }
  std::optional<SizesAndScalableFlags> packScalableTilesFlags =
      getScalableTileSizesAndFlags(packOp.getMixedTiles());
  if (!packScalableTilesFlags) {
    return;
  }

  std::optional<vector::VscaleRange> vscaleRange =
      getVscaleRange(IREE::HAL::ExecutableTargetAttr::lookup(packOp));
  SmallVector<std::pair<IREE::CPU::TilingLevel, SmallVector<int64_t>>> perLevel;
  for (int levelIdx = 0;
       levelIdx < llvm::to_underlying(IREE::CPU::TilingLevel::MaxNumTileLevels);
       ++levelIdx) {
    auto level = static_cast<IREE::CPU::TilingLevel>(levelIdx);
    if (!unpackConfig.hasTilingLevel(llvm::to_underlying(level))) {
      continue;
    }
    auto levelAttr = dyn_cast<IREE::Codegen::LoweringConfigTilingLevelAttr>(
        unpackConfig.getTilingLevelAttr(llvm::to_underlying(level)));
    if (!levelAttr) {
      continue;
    }
    captureInnerTileAlignment<linalg::PackOp>(
        packOp, *packScalableTilesFlags, level, levelAttr.getSizes(),
        levelAttr.getScalableFlags(), vscaleRange, perLevel);
  }

  // Distribution tile sizes are only set on the root operation. If the unpack
  // is not the root, the pack's `distribution` hint was recorded by
  // `MultiLoweringConfigGenerator` (see
  // `inferDistributionAlignmentForUnpackConsumerPack`); keep it.
  bool hasDistribution = llvm::any_of(perLevel, [](const auto &entry) {
    return entry.first == IREE::CPU::TilingLevel::DistributionTiles;
  });
  if (auto existing = IREE::CPU::InnerTileAlignmentsAttr::getFromOp(packOp);
      existing && !hasDistribution) {
    if (auto distribution = existing.getAlignments().getAs<DenseI64ArrayAttr>(
            IREE::CPU::getTilingLevelName(
                IREE::CPU::TilingLevel::DistributionTiles))) {
      perLevel.emplace_back(IREE::CPU::TilingLevel::DistributionTiles,
                            llvm::to_vector(distribution.asArrayRef()));
    }
  }

  if (!perLevel.empty()) {
    IREE::CPU::InnerTileAlignmentsAttr::setOnOp(packOp, perLevel);
  }
}

/// Returns true if the given operation should have a lowering config set.
///
/// This predicate excludes:
///   - Ops inside a `CustomOp` that already have a lowering config.
///   - Ops with no loops (e.g., a `linalg.generic` with a scalar element type.
///   - `linalg.pack` ops whose producer is a `tensor.collapse_shape`,
///     as they will be lowered together into a `map_store` later in the
///     pipeline.
///   - `linalg.pack` ops whose producer is a `linalg.unpack`. It is hard to
///     propagate lowering configs because the tile size is scaled with
///     UnPackOp's inner tile sizes. With the current infra it's hard to handle
///     the case, so we ignore it for now. In practice, it is driven by mmt4d
///     inner dimensions, so it is usually fine to not have the lowering config.
///     An exception may be that the pack op is for matvec/vecmat which chooses
///     larger inner tiles, but it is not a common case atm. The tile size
///     adjustment logic should be revisited anyway, so it is a fair stopgap
///     today.
static bool shouldSetLoweringConfig(Operation *op) {
  if (isa_and_nonnull<IREE::LinalgExt::CustomOp>(op->getParentOp()) &&
      getLoweringConfig(op) != nullptr) {
    return false;
  }

  if (auto tilingOp = dyn_cast<TilingInterface>(op)) {
    if (tilingOp.getLoopIteratorTypes().empty()) {
      return false;
    }
  }

  if (auto packOp = dyn_cast<linalg::PackOp>(op)) {
    if (isa_and_nonnull<tensor::CollapseShapeOp, linalg::UnPackOp>(
            packOp.getSource().getDefiningOp())) {
      return false;
    }
  }

  return true;
}

/// Sets the translation information to use for a dispatch region.
static LogicalResult
setTranslationInfoAndRootConfig(mlir::FunctionOpInterface entryPointFn,
                                ArrayRef<Operation *> computeOps) {
  // Make sure that lowering_config is not preset on any compute ops.
  for (auto computeOp : computeOps) {
    if (getLoweringConfig(computeOp)) {
      return failure();
    }
  }

  FailureOr<Operation *> rootOp = getRootOperation(computeOps);
  if (failed(rootOp)) {
    return failure();
  }
  Operation *rootOperation = rootOp.value();

  // Handle the case with no known root operation.
  if (!rootOperation) {
    return lowerUsingDefaultPipeline(entryPointFn);
  }

  LDBG() << "Root op: " << *rootOperation;

  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(entryPointFn);
  auto targetMLTransInfo =
      TargetMLTransformInfo::getTargetMLTransformInfo(targetAttr);
  if (failed(
          setRootConfigImpl(entryPointFn, rootOperation, targetMLTransInfo))) {
    return failure();
  }

  // The transform dialect codegen has different logics and codegen flow.
  // Ignore the tile sizes adjustment.
  IREE::Codegen::TranslationInfoAttr translationInfo =
      getTranslationInfo(entryPointFn);
  if (!translationInfo ||
      !isa<IREE::Codegen::TransformDialectCodegenPipelineAttr>(
          translationInfo.getPassPipeline())) {
    if (failed(adjustTileSizesForRootUnPackOp(entryPointFn, rootOperation))) {
      return failure();
    }

    auto prunedComputeOps =
        llvm::filter_to_vector(computeOps, shouldSetLoweringConfig);
    if (failed(setLoweringConfigForComputeOps(entryPointFn, prunedComputeOps,
                                              rootOperation))) {
      return failure();
    }

    // Packs fed by an unpack are pruned above and never receive a lowering
    // config, yet they are still tiled as fused consumers downstream.
    // Precompute the alignment of their scalable inner tiles relative to the
    // producer unpack's per-level tile sizes.
    for (Operation *op : computeOps) {
      if (auto packOp = dyn_cast<linalg::PackOp>(op)) {
        annotateScalablePackConsumerOfUnpack(packOp);
      }
    }
  }

  return success();
}

LogicalResult initCPULaunchConfig(FunctionOpInterface funcOp) {
  if (getTranslationInfo(funcOp)) {
    return success();
  }

  // For now pick the default for functions with control flow, cause
  // the currently built pipelines dont work so well with control flow.
  if (funcOp.empty() || !llvm::hasSingleElement(funcOp.getFunctionBody())) {
    return lowerUsingDefaultPipeline(funcOp);
  }

  SmallVector<Operation *> computeOps = getComputeOps(funcOp);
  if (failed(setTranslationInfoAndRootConfig(funcOp, computeOps))) {
    return failure();
  }

  // The root configuration setting introduces `tensor.dim` operations.
  // Resolve those away.
  RewritePatternSet patterns(funcOp.getContext());
  memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
  return applyPatternsGreedily(funcOp, std::move(patterns));
}

} // namespace mlir::iree_compiler
