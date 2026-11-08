// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_CODEGEN_UTILS_UTILS_H_
#define IREE_COMPILER_CODEGEN_UTILS_UTILS_H_

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/UKernelOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Vector/IR/ScalableValueBoundsConstraintSet.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SubsetOpInterface.h"

namespace mlir {
class DataFlowSolver;
} // namespace mlir

namespace mlir::iree_compiler {

static constexpr unsigned kNumMaxParallelDims = 3;

//===----------------------------------------------------------------------===//
// Utility functions to get entry points
//===----------------------------------------------------------------------===//

/// Returns true if the given `func` is a kernel dispatch entry point.
bool isEntryPoint(mlir::FunctionOpInterface func);

/// Returns the entry point op for the `funcOp`. Returns `nullptr` on failure.
std::optional<IREE::HAL::ExecutableExportOp>
getEntryPoint(mlir::FunctionOpInterface funcOp);

/// Returns the static size in bits of `shapedType` -- the product of its
/// static extents and the element size -- accumulated with 64-bit overflow
/// checking. Dynamic dimensions are skipped; callers apply their own policy
/// for those. `getElementBitWidth` returns the bit width of a leaf
/// (non-shaped) element type, letting callers control e.g. the target's
/// index-type width. Returns failure on integer overflow: such an allocation
/// necessarily exceeds any real resource limit, so callers should treat
/// failure as "over the limit".
FailureOr<int64_t>
getStaticShapeSizeInBits(ShapedType shapedType,
                         llvm::function_ref<int64_t(Type)> getElementBitWidth);

/// Returns the dispatch_config op for the `funcOp` by looking up the parent
/// module for a matching function_ref. Returns nullptr if not found.
IREE::Codegen::DispatchConfigOp
getDispatchConfigOp(mlir::FunctionOpInterface funcOp);

/// Methods to retrieve information association with `configuration` field
/// of `hal.executable.target` attribute used commonly in codegen pipelines.
std::optional<StringRef> getConfigDataLayout(DictionaryAttr targetConfig);
IREE::Codegen::TargetInfoAttrInterface
getConfigTargetInfo(DictionaryAttr targetConfig);
std::optional<StringRef> getConfigTargetTriple(DictionaryAttr targetConfig);
std::optional<StringRef> getConfigCpuFeatures(DictionaryAttr targetConfig);

/// Returns all operations within the given operation that are marked with the
// tuner root op attribute (i.e., have the `root_op` UnitAttr).
SmallVector<Operation *> getTunerRootOps(Operation *scopeOp);

/// Methods to add attributes to the `config` list.
void addConfigCpuFeatures(MLIRContext *context, StringRef cpuFeatures,
                          SmallVectorImpl<NamedAttribute> &config);
void addConfigTargetInfo(MLIRContext *context,
                         IREE::Codegen::TargetInfoAttrInterface targetAttr,
                         SmallVectorImpl<NamedAttribute> &config);
void addConfigDataLayout(MLIRContext *context, StringRef dataLayoutStr,
                         SmallVectorImpl<NamedAttribute> &config);
void addConfigTargetTriple(MLIRContext *context, StringRef targetTripleStr,
                           SmallVectorImpl<NamedAttribute> &config);

/// Returns the LLVM Target triple associated with the `attr`, if set.
std::optional<llvm::Triple> getTargetTriple(DictionaryAttr targetConfig);

/// Returns the target architecture name, in IREE_ARCH convention, from the
/// given target triple.
const char *getIreeArchNameForTargetTriple(llvm::Triple triple);

/// Methods to get target information.
bool isLLVMCPUBackend(IREE::HAL::ExecutableTargetAttr targetAttr);
bool isVMVXBackend(IREE::HAL::ExecutableTargetAttr targetAttr);
bool isROCMBackend(IREE::HAL::ExecutableTargetAttr targetAttr);
bool isWebGPUBackend(IREE::HAL::ExecutableTargetAttr targetAttr);
/// Returns true for any GPU backend (rocm, cuda, vulkan, metal, webgpu).
bool isGPUBackend(IREE::HAL::ExecutableTargetAttr targetAttr);

// Returns true if the ukernel with given `ukernelName` is enabled.
// If `ukernelName` is empty (the default), returns true if any ukernel
// is enabled at all.
bool hasUkernel(DictionaryAttr attr, StringRef ukernelName = "");

// Like `hasUkernel`, but for the LLVM-bitcode ukernels under
// `compiler/plugins/target/LLVMCPU/builtins/ukernel/` (gated by the
// `iree-llvmcpu-enable-llvm-ukernels` CL flag / `llvm_ukernels` target
// config string). Distinct from `hasUkernel` because the two families have
// independent enable flags and overlapping category names.
bool hasLlvmUkernel(DictionaryAttr attr, StringRef ukernelCategory = "");

/// Returns true if `attr` has `feature` in its CPU features.
bool hasFeature(DictionaryAttr targetConfig, StringRef feature);

/// Returns true if the CPU target configuration enables inner-tiled data-tiling
/// layouts (`enable_inner_tiled`).
bool isInnerTiledEnabled(DictionaryAttr targetConfig);

/// Architecture identification.
bool isX86(DictionaryAttr targetConfig);
bool isX86_64(DictionaryAttr targetConfig);
bool isAArch64(DictionaryAttr targetConfig);
bool isRISCV(DictionaryAttr targetConfig);
bool isRISCV32(DictionaryAttr targetConfig);
bool isRISCV64(DictionaryAttr targetConfig);
bool isWasm(DictionaryAttr targetConfig);

/// Get maximum workgroup count in [x, y, z] for target attribute if it is
/// available. Returns ShapedType::kDynamic if it is unknown.
std::array<int64_t, 3> getMaxWorkgroupCount(DictionaryAttr targetConfig);
std::array<int64_t, 3> getMaxWorkgroupCount(Operation *op);

/// Checks if a tensor value is generated from a read-only object, like
/// and interface binding with read-only attribute or from an `arith.constant`
/// operation.
bool isReadOnly(Value v);

/// Multiple uses of `tensor.empty()` results in a copy since upstream
/// treats `tensor.empty()` as an allocation and sees uses as a data-hazard
/// creating copies/allocations. Since the `empty` op is a proxy for
/// undef, these could just be duplicated to have a single use. This removes
/// unnecessary data-hazards.
LogicalResult duplicateTensorEmptyOps(OpBuilder &b, tensor::EmptyOp emptyOp);

/// Return the static number of workgroup dispatched if it is known and
/// constant. If it is not known, it will return ShapedType::kDynamic.
SmallVector<int64_t> getStaticNumWorkgroups(mlir::FunctionOpInterface funcOp);

//===----------------------------------------------------------------------===//
// Utility functions to set configurations
//===----------------------------------------------------------------------===//

LogicalResult setDefaultCustomOpLoweringConfig(
    mlir::FunctionOpInterface FunctionOpInterface,
    IREE::LinalgExt::CustomOp customOp,
    std::function<LogicalResult(mlir::FunctionOpInterface)> configFn);

/// Information about a tiled and distributed loop.
///
/// Right now distribution is happening as the same time when we tile the linalg
/// op. 0) Given an original loop:
///
/// ```
/// scf.for %iv = %init_lb to %init_ub step %init_step { ... }
/// ```
//
/// 1) After tiling with tile size `%tile_size`, we have:
//
/// ```
/// %tiled_step = %init_step * %tile_size
/// scf.for %iv = %init_lb to %init_ub step %tiled_step { ... }
/// ```
///
/// 2) After distribution with processor `%id` and `%count`, we have:
//
/// ```
/// %dist_lb = %init_lb + %id * %tiled_step
/// %dist_step = %init_step * %tile_size * %count
/// scf.for %iv = %dist_lb to %init_ub step %dist_step { ... }
/// ```
///
/// Given a loop already after 2), this struct contains recovered information
/// about 0) and 1).
struct LoopTilingAndDistributionInfo {
  // The tiled and distributed loop.
  Operation *loop;
  // The lower bound for the original untiled loop.
  OpFoldResult untiledLowerBound;
  // The upper bound for the original untiled loop.
  OpFoldResult untiledUpperBound;
  // The step for the original untiled loop.
  OpFoldResult untiledStep;
  // The tile size used to tile (and not distribute) the original untiled loop.
  std::optional<int64_t> tileSize;
  // The processor dimension this loop is distributed to.
  unsigned processorDistributionDim;
};

/// Returns true if the `op` describes computation in CodeGen concept. E.g.,
/// TilingInterface op and UKernelOpInterface are compute ops.
bool isComputeOp(Operation *op);

/// Returns the list of TilingInterface ops in the operation obtained by a
/// post order walk of the operation. This implies that in case of
/// nested compute ops, the outermost compute ops are towards the end of the
/// list.
SmallVector<Operation *> getComputeOps(Operation *containingOp);

/// If the given `forOp` is a tiled and distributed loop, returns its tiling and
/// distribution information.
std::optional<LoopTilingAndDistributionInfo>
isTiledAndDistributedLoop(scf::ForOp forOp);

/// Collects information about loops matching tiled+distribute pattern.
SmallVector<LoopTilingAndDistributionInfo>
getTiledAndDistributedLoopInfo(mlir::FunctionOpInterface funcOp);

/// Sets the tile sizes of the SCFTilingOptions. If `tileScalableFlags` are
/// provided the corresponding tile size will be multiplied by a vector.vscale
/// op.
void setSCFTileSizes(scf::SCFTilingOptions &options, TilingInterface op,
                     ArrayRef<int64_t> tileSizes,
                     ArrayRef<bool> tileScalableFlags);

/// Returns the option that distributes the ops using the flow workgroup
/// ID/Count operations.
linalg::LinalgLoopDistributionOptions getIREELinalgLoopDistributionOptions(
    linalg::DistributionMethod distributionMethod,
    int32_t maxWorkgroupParallelDims = kNumMaxParallelDims);

// Helper to construct the strategy attribute dictionary for a pipeline that
// does software pipelining.
DictionaryAttr
getSoftwarePipeliningAttrDict(MLIRContext *context,
                              unsigned softwarePipelineDepth = 0,
                              unsigned softwarePipelineStoreStage = 1);

// Helpers to extract the pipelining configuration from the config dictionary.
FailureOr<int64_t> getSoftwarePipelineDepth(DictionaryAttr);
FailureOr<int64_t> getSoftwarePipelineStoreStage(DictionaryAttr);

// Returns a small tiling factor for the given reduction `dimSize`.
// Returns 0 to avoid tiling.
int getReductionTilingFactor(int64_t dimSize);

// Returns the minimal element bitwidth used in the operands and results of the
// given Linalg op.
int64_t getMinElementBitwidth(linalg::LinalgOp linalgOp);

//===---------------------------------------------------------------------===//
// Integer range analysis utility functions.
//===---------------------------------------------------------------------===//

/// Get the upper bound of a dynamic value. First tries IntegerRangeAnalysis
/// (cached, efficient), then falls back to ValueBoundsConstraintSet for complex
/// cases like affine.apply. The solver should have IntegerRangeAnalysis loaded
/// and initialized before calling this function.
FailureOr<int64_t> getDynamicUpperBound(Value value,
                                        const DataFlowSolver &solver);

//===---------------------------------------------------------------------===//
// Bufferization utility functions
//===---------------------------------------------------------------------===//

/// Walks the memref producers and returns the source subspan memref for the
/// given buffer, or std::nullopt if no subspan is found.
std::optional<IREE::HAL::InterfaceBindingSubspanOp>
getSourceSubspanMemref(TypedValue<MemRefType> buffer);

/// Find the memref version of the given InterfaceBindingSubspanOp. If no such
/// op exists in the same block (before the given op), create a new op.
Value findOrCreateSubspanBuffer(RewriterBase &rewriter,
                                IREE::HAL::InterfaceBindingSubspanOp subspanOp);

//===---------------------------------------------------------------------===//
// Misc. utility functions.
//===---------------------------------------------------------------------===//

/// Given a list of `Value`s, set the insertion point to the last (least
/// dominant) of these values.
Operation *setInsertionPointAfterLastValue(OpBuilder &builder,
                                           ArrayRef<Value> values);

/// Given a SubsetInsertionOpInterface, find all values that are needed to
/// build an equivalent subset extraction, and set the insertion point to the
/// last of these values.
Operation *
setInsertionPointAfterLastNeededValue(OpBuilder &builder,
                                      SubsetInsertionOpInterface subsetOp);

/// Moves the op to right after its last (most dominant) operand. If the operand
/// is a block argument, then the op is moved to the start of the block.
void moveOpAfterLastOperand(RewriterBase &rewriter, DominanceInfo &domInfo,
                            Operation *op);

/// Check if the two tensor types (with their respective dynamic dimension
/// values) have the same shape.
bool equalTensorShape(RankedTensorType tensorType, ValueRange tensorDynSizes,
                      IREE::TensorExt::DispatchTensorType dispatchTensorType,
                      ValueRange dispatchTensorDynSizes);

/// Convert byte offset into offsets in terms of number of elements based
/// on `elementType`
OpFoldResult convertByteOffsetToElementOffset(RewriterBase &rewriter,
                                              Location loc,
                                              OpFoldResult byteOffset,
                                              Type elementType);

/// Clone an operation and drop all encodings.
Operation *dropEncodingAndCloneOp(OpBuilder &builder, Operation *op,
                                  ValueRange convertedInputOperands,
                                  ValueRange convertedOutputOperands);

/// Check if the uses of memref value `origValue` can be replaced with a value
/// of `replacementType`. This validates that all transitive uses through
/// reshape operations (CastOp, SubViewOp, ExpandShapeOp, CollapseShapeOp) can
/// have their result types correctly computed. Returns failure if any reshape
/// operation would fail to compute valid result types (e.g., ExpandShapeOp or
/// CollapseShapeOp with incompatible layouts).
LogicalResult canReplaceMemrefUsesAndPropagateType(Value origValue,
                                                   Type replacementType);

/// Replace the uses of memref value `origValue` with the given
/// `replacementValue`. Some uses of the memref value might require changes to
/// the operation itself. Create new operations which can carry the change, and
/// transitively replace their uses.
void replaceMemrefUsesAndPropagateType(RewriterBase &rewriter, Location loc,
                                       Value origValue, Value replacementValue);

/// Sink given operations as close as possible to their uses.
void sinkOpsInCFG(const SmallVector<Operation *> &allocs,
                  DominanceInfo &dominators);

// Check if there is a fused linalg op present in the backward slice of any of
// the inputs.
bool hasFusedLeadingOp(linalg::LinalgOp rootOp);

/// Retrieves the DenormalFpMathAttr for F32 values from the given target
/// configuration. This attribute specifies how denormal floating-point values
/// are handled in F32 operations.
IREE::Codegen::DenormalFpMathAttr
getConfigDenormalFpMathF32Attr(DictionaryAttr targetConfig);
std::optional<IREE::Codegen::DenormalFpMath>
getConfigDenormalFpMathF32(DictionaryAttr targetConfig);

/// Adds a denormal floating-point math configuration for F32 values to the
/// configuration list. This configures how denormal floating-point values are
/// handled in F32 operations.
void addConfigDenormalFpMathF32(MLIRContext *context,
                                IREE::Codegen::DenormalFpMath mode,
                                SmallVectorImpl<NamedAttribute> &config);

// Utility to make sure we are storing the full incoming subspan. Otherwise we
// cannot simply adjust the subspan's resultant type later.
bool isFullSlice(OffsetSizeAndStrideOpInterface sliceLoadStoreOp,
                 IREE::TensorExt::DispatchTensorType tensorType,
                 ValueRange dynamicDims);

//===---------------------------------------------------------------------===//
// Scalable size utility functions
//===---------------------------------------------------------------------===//

using SizesAndScalableFlags =
    std::pair<SmallVector<int64_t>, SmallVector<bool>>;

// This function takes a vector of mixed sizes and returns the static tile sizes
// and scalable tile flags. For scalable inner tiles, it returns the static
// counterpart and the corresponding flag. E.g. for [8, [8]] it returns [8, 8]
// and [false, true].
std::optional<SizesAndScalableFlags>
getScalableTileSizesAndFlags(ArrayRef<OpFoldResult> mixedSizes);

using DimBound = vector::ConstantOrScalableBound;
using DimBoundSize = DimBound::BoundSize;

/// Should the scalable upper bound be rounded up to the nearest multiple of
/// vscale?
enum class RoundUpVscaleMultiple { No, Yes };

/// Computes the upper bound of `dimNum` dim of the ShapedType value
/// `shapedValue`. If the optional `vscaleRange` is provided then the computed
/// bound can be a scalable quantity.
FailureOr<DimBoundSize>
computeDimUpperBound(Value shapedValue, unsigned dimNum,
                     std::optional<vector::VscaleRange> vscaleRange,
                     RoundUpVscaleMultiple = RoundUpVscaleMultiple::No);

//===----------------------------------------------------------------------===//
// Utility functions for vector size inference for dynamic shapes
//===----------------------------------------------------------------------===//

struct VectorizationTileSizes {
  SmallVector<int64_t> destShape;
  SmallVector<int64_t> vectorSizes;
  SmallVector<bool> vectorScalableFlags;
};

/// Returns a VectorizationTileSizes which contains the inferred bounded result
/// shape and vector input sizes. This is useful to infer the sizes from a
/// chain.
std::optional<VectorizationTileSizes> inferSizesFromIR(Value val);

/// Returns the inferred input-vector-sizes for the `op`, given the provided
/// vector sizes for the read operation of the outer dimensions.
/// Returns std::nullopt, if it fails to compute the sizes.
/// For now, it only supports non-scalable vectors.
std::optional<SizesAndScalableFlags>
getVectorInputSizesFromUnpackedDomain(linalg::PackOp op,
                                      ArrayRef<int64_t> readVectorSizes,
                                      ArrayRef<bool> scalableFlags);

/// Returns the inferred input-vector-sizes for the `op` (for read + write
/// operations), given the provided vector sizes for the write operation.
/// Returns std::nullopt, if it fails to compute the sizes.
/// For now, it only supports non-scalable vectors.
std::optional<SizesAndScalableFlags>
getVectorInputSizesFromDestTiles(linalg::UnPackOp op,
                                 ArrayRef<int64_t> writeVectorSizes,
                                 ArrayRef<bool> scalableFlags);

/// Returns the result sizes and vector input sizes of the linalg.unpack op.
/// The inferred bounding size is returned if it is dynamic shape. Returns
/// std::nullopt if the shape inference failed.
std::optional<VectorizationTileSizes> inferSizesFromIR(linalg::UnPackOp op);

/// Returns the result sizes and vector input sizes of the linalg.pack op. The
/// inferred bounding size is returned if it is dynamic shape. Returns
/// std::nullopt if the shape inference failed.
std::optional<VectorizationTileSizes> inferSizesFromIR(linalg::PackOp op);

/// Tries to infer the vector sizes from an IR using ValueBounds analysis. If
/// `opResult` is provided, it stores the bounded result shapes to destShape.
/// Returns std::nullopt if vector sizes can't be inferred.
std::optional<VectorizationTileSizes>
inferSizesFromIR(linalg::LinalgOp linalgOp, std::optional<OpResult> opResult);

/// Tries to infer the vector sizes from an IR using ValueBounds analysis.
/// Returns std::nullopt if vector sizes can't be inferred.
std::optional<VectorizationTileSizes> inferSizesFromIR(scf::ForOp forOp,
                                                       OpResult opResult);

/// Returns the result sizes and vector input sizes of the ukernel.generic op.
/// The inferred bounding size is returned if it is dynamic shape. Returns
/// std::nullopt if the shape inference failed.
std::optional<VectorizationTileSizes>
inferSizesFromIR(IREE::Codegen::UKernelGenericOp ukernelOp, OpResult opResult);

/// Returns the underlying index if the given value is a constant index.
std::optional<int64_t> getConstantIndex(Value value);

/// Return true if we can prove that the we always run at least the first
/// iteration of the ForOp.
bool alwaysRunsFirstIteration(scf::ForOp op);

/// Return true if we can prove that the we never run more than one iteration of
/// the ForOp.
bool neverRunsSecondIteration(scf::ForOp op);

///  This function checks whether the `genericOp` has any external captures,
///  i.e., whether it uses any values that are defined outside of its body.
///  %10 = linalg.generic {indexing_maps = [#map, #map],
///          iterator_types = ["parallel", "parallel"]}
///         ins(%5 : tensor<4096x64xi64>) outs(%9 : tensor<4096x64xf16>) {
///          ^bb0(%in: i64, %out: f16):
///            %14 = linalg.index 0 : index
///            %15 = arith.index_cast %in : i64 to index
///            %extracted = tensor.extract %4[%14, %15] : tensor<4096x64xf16>
///            linalg.yield %extracted : f16
///           } -> tensor<4096x64xf16>
///  Here %4 is an external capture used via tensor.extract inside
///  linalg.generic hence the above `genericOp` has an external capture.
bool hasExternalCapture(linalg::GenericOp genericOp);

//===----------------------------------------------------------------------===//
// Utility functions for accumulating operations
//===----------------------------------------------------------------------===//

/// Check if the init value of the DPS operation is read/write from the same
/// buffer. This determines whether the operation is a valid in-place
/// accumulating op. For GEMMs:
/// - Returns true: The GEMM reads and writes to the same buffer
/// (matmul_accumulate)
///   The accumulator needs to be loaded from global memory.
/// - Returns false: The GEMM will be converted to a non-accumulating GEMM + add
///   by ConvertAccGEMMToGEMMPass, and the accumulator can be zero-initialized
///   in registers.
bool isValidInPlaceAccumulatingOp(DestinationStyleOpInterface dpsOp);

//===----------------------------------------------------------------------===//
// Utility functions for copy operations
//===----------------------------------------------------------------------===//

/// Create a linalg::GenericOp version of an n-D copy that can further tile,
/// lower to loops or vectorize, unlike the current implementation of
/// memref::CopyOp.
Operation *createLinalgCopyOp(OpBuilder &b, Location loc, Value from, Value to,
                              ArrayRef<NamedAttribute> attributes = {});

/// Returns the tile sizes for tiling a `memref.copy` operation.
SmallVector<OpFoldResult> getCopyTileSizes(OpBuilder &b, memref::CopyOp copy);

/// Returns the tile sizes for tiling a `linalg.copy` operation.
std::optional<SmallVector<int64_t>> getCopyTileSizes(linalg::CopyOp);

/// Returns the number of packed elements per byte of `type`, or std::nullopt
/// if its elements are not packed sub-byte elements.
std::optional<int64_t> getPackedElementsPerByte(ShapedType type);

/// Known divisors of dynamic values, for proving sub-byte accesses whole-byte.
/// A divisor of 1 means nothing is known.
struct SubByteDivisibilityFacts {
  /// Divisor of an integer or index value.
  llvm::function_ref<uint64_t(Value)> valueDivisor;
  /// Divisor of dimension `dim` of a tensor value.
  llvm::function_ref<uint64_t(Value, unsigned)> dimDivisor;
};

/// Returns true if every packed sub-byte buffer has whole-byte innermost rows
/// and every slice of one starts and ends on a byte boundary. Vectorized
/// narrow-type emulation assumes this; element-wise emulation does not.
/// Without `facts`, only static sizes and offsets count.
bool hasByteAlignedSubByteAccesses(
    FunctionOpInterface funcOp,
    std::optional<SubByteDivisibilityFacts> facts = std::nullopt);

/// Returns true if every packed sub-byte result of `computeOps` has tiles of
/// whole bytes along its innermost dimension at each of the tiling `levels`
/// that it is configured with, so each byte has one writer.
bool hasByteOwnedPackedTiles(ArrayRef<Operation *> computeOps,
                             ArrayRef<unsigned> levels);

} // namespace mlir::iree_compiler

#endif // IREE_COMPILER_CODEGEN_UTILS_UTILS_H_
