// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_GLOBALOPTIMIZATION_PASSES
#define IREE_COMPILER_GLOBALOPTIMIZATION_PASSES

include "mlir/Pass/PassBase.td"

def CleanupNumericNarrowingPass :
    Pass<"iree-global-opt-cleanup-numeric-narrowing", ""> {
  let summary = "Cleans up any numeric narrowing ops inserted by iree-global-opt-infer-numeric-narrowing.";
}

def ConvertConvToIm2ColPass :
    Pass<"iree-global-opt-convert-conv-to-im2col", ""> {
  let summary = "Rewrites convolutions as contractions over an im2col gather";
  let description = [{
    Rewrites every linalg op that implements a convolution, named or generic,
    as an all-parallel `linalg.generic` that gathers the convolved input
    windows, followed by a contraction over the gathered tensor with the
    original payload. The match is on the input access, a sum of scaled loops
    that is not a projected permutation, so it also covers what unit dimension
    folding leaves of a convolution whose filter window has extent one along a
    strided axis, which is no longer a convolution. Contraction loops are collapsed wherever the operand
    layouts allow, so standard layouts become plain or batched matmuls.
    Convolutions without an output channel dimension, i.e. depthwise
    convolutions with a unit multiplier and pooling ops, are left unchanged:
    nothing reuses the gathered input, so the rewrite never pays off. The
    exception is a convolution whose gather is identical to that of another
    rewritten convolution, such as the input window sum of a quantized
    convolution with a weight zero point; it reads the shared gather.

    The pass expects quantization to be lowered already: quantized
    convolutions such as `linalg.conv_2d_nhwc_hwcf_q` are not matched, and
    dequantize producers are not looked through.
  }];
  let dependentDialects = [
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def ConvertStridedContractionToContractionPass:
    Pass<"iree-global-opt-convert-strided-contraction-to-contraction", ""> {
  let summary = "Factors out an extract_slice from contraction-like ops with strided inputs.";
}

def DecomposeConcatPass :
    Pass<"iree-global-opt-decompose-concat", ""> {
  let summary = "Decomposes concatenations into a destination and a sequence of slice inserts.";
  let options = [
    Option<"enableConcatTransposition", "enable-concat-transposition", "bool",
           /*default=*/"false", "Allows transposing concatenations such that "
                                "they occur on the inner most dims.">,
  ];
}

def DemoteContractionInputsPass
    : Pass<"iree-global-opt-demote-contraction-inputs", ""> {
  let summary = "Demotes inputs (LHS, RHS) of linalg matmul-like ops from f32 "
                "to a narrower type.";
  let options =
      [Option<"demoteType", "type",
              "mlir::iree_compiler::GlobalOptimization::DemoteType",
              /*default=*/"", "Select the target type for demotion.",
              [{::llvm::cl::values(
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteType::F16,
                        "f16",
                        "Demote to f16."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteType::BF16,
                        "bf16",
                        "Demote to bf16.")
           )}]>,
       Option<"demoteOperation", "operation",
              "mlir::iree_compiler::GlobalOptimization::DemoteOperation",
              /*default=*/
              "mlir::iree_compiler::GlobalOptimization::DemoteOperation::All",
              "Select the type of contraction ops to demote.",
              [{::llvm::cl::values(
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::All,
                        "all",
                        "Demote all contraction ops."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::Conv,
                        "conv",
                        "Only demote convolution ops."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::Matmul,
                        "matmul",
                        "Only demote matmul ops."),
             clEnumValN(mlir::iree_compiler::GlobalOptimization::DemoteOperation::None,
                        "none",
                        "Demote no contraction ops.")
           )}]>,
       // A contraction with reduction extent 1 is an outer product for an M x N
       // result: each result is a single product, and the inputs (M + N
       // elements) are small relative to the output (M * N). Narrowing them
       // saves little memory and passes the rounding error directly to the
       // result, hence the default of 2.
       Option<"minReductionSize", "min-reduction-size", "int64_t",
              /*default=*/"2",
              "Only demote contractions whose static reduction extent is at "
              "least this large.">,
  ];
}

def DetachElementwiseFromNamedOpsPass :
    Pass<"iree-global-opt-detach-elementwise-from-named-ops", ""> {
  let summary = "Detaches elementwise ops from named Linalg ops.";
}

def EarlyDataTilingPass : Pass<"iree-global-opt-early-data-tiling", "mlir::ModuleOp"> {
  let summary = "Materializes data-tiling layouts before dispatch creation for a supported target.";
  let description = [{
    For a module with a single executable target that supports host encoding
    materialization, normalizes contraction dimensions, assigns data-tiling
    encodings, propagates them through elementwise producers and consumers,
    and materializes them into packed layouts such as linalg.pack,
    linalg.mmt4d and linalg.unpack. Records the target in the
    `iree.encoding.materialized_layout_target` module attribute, which keeps
    dispatch creation from assigning encodings again and from compiling the
    module for another target. Other modules are left unchanged, so they use
    dispatch-time data tiling. The options select the operation families and
    encoding strategy, as for iree-dispatch-creation-assign-data-tiling-encodings.
    Only the default encoding strategy materializes into packed layouts, so
    modules are left unchanged for other strategies.
  }];
  let options = [
    ListOption<
        "opTypes", "data-tiling-op-types",
        "mlir::iree_compiler::IREE::Encoding::EncodingOpType",
        "Op families eligible for data tiling. "
        "Defaults to {matmul, scaled_matmul}.",
        [{::llvm::cl::list_init(
            mlir::iree_compiler::DispatchCreation::getDefaultDataTilingOpTypes())}]>,
    Option<
        "encodingOption", "encoding-option",
        "mlir::iree_compiler::DispatchCreation::EncodingOptions",
        /*default=*/
        "mlir::iree_compiler::DispatchCreation::EncodingOptions::Generic",
        "Select the type of encoding options to add.",
        [{::llvm::cl::values(
            clEnumValN(
                mlir::iree_compiler::DispatchCreation::EncodingOptions::Padding,
                "padding", "Encode tensors that need to be padded."),
            clEnumValN(
                mlir::iree_compiler::DispatchCreation::EncodingOptions::Generic,
                "default", "Uses EncodingAttr which encodes as much information as possible."))}]>,
  ];
}

def EraseUnusedLinalgOperandsPass :
    Pass<"iree-global-opt-erase-unused-linalg-operands", "mlir::ModuleOp"> {
  let summary = "Erases unused linalg operand and remove dead code.";
}

def ExpandTensorShapesPass :
    Pass<"iree-global-opt-expand-tensor-shapes", "mlir::ModuleOp"> {
  let summary = "Expands tensor shape dimensions into SSA values across the program.";
}

def FoldBroadcastIntoBatchMatmulPass :
    InterfacePass<"iree-global-opt-fold-broadcast-into-batch-matmul", "mlir::FunctionOpInterface"> {
  let summary =
      "Folds broadcasts of contraction inputs into its indexing maps.";
  let description = [{
    Rewrites `batch_matmul(A, broadcast(B))`, where the weight is shared across
    the batch, into a `batch_matmul` over `A` and `B` whose RHS indexing map
    drops the batch dim. Broadcasts on either input, as `linalg.broadcast` or
    as a broadcasting generic, are folded by composing their map into the
    contraction's map. When the named op cannot express the folded map (its
    verifier accepts only a few broadcast forms, e.g. a batch-broadcast RHS
    must be [K, N]), the contraction is carried by a `linalg.generic` with the
    same body instead of moving data. The contraction then consumes its
    producers directly, so rewrites that match on them (such as the
    dequantization folding) still apply, and no broadcast is materialized.

    A broadcast under an `iree_linalg_ext.dequantize_affine` that only feeds
    the contraction folds too, when the scale and zero point do not vary along
    the broadcast dims: the dequantize is rebuilt at the rank of the
    broadcast's source and the broadcast is folded into the contraction map in
    the same step, so the weights are dequantized once rather than once per
    batch element.

    A contraction that is already a `linalg.generic`, such as a `batch_matmul`
    generalized earlier in the pipeline, is recognized through the contraction
    interface and folded the same way; it stays a generic.
  }];
  let dependentDialects = [
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def PropagateAffineQuantizationPass :
    InterfacePass<"iree-global-opt-propagate-affine-quantization", "mlir::FunctionOpInterface"> {
  let summary = "Propagates affine quantization through adjacent tensor operations.";
  let description = [{
    Moves `iree_linalg_ext.quantize_affine` before a producer-side
    `tensor.collapse_shape`, and moves a consumer-side `tensor.expand_shape`,
    or a zero `tensor.pad` whose padded dimensions do not index the scale and
    whose zero point is per-tensor, before `iree_linalg_ext.dequantize_affine`.
    These shape operations then run on quantized values. A consumer-side
    `linalg.transpose` is fused into the dequantize's output map instead. A
    `tensor.collapse_shape` of a dequantized value is absorbed by a consuming
    `linalg.transpose`, or by a contraction whose inputs are all dequantized,
    by expanding the consumer's iteration space; a blockwise matmul over
    collapsed `[M, G, L]` and `[N, G, L]` operands thus iterates over
    `(m, n, g, l)`. When a contraction consumes the result, the dequantize
    becomes its direct producer so the integer contraction rewrite can match
    it. A pad is not moved onto storage that is not byte-aligned, such as `i4`,
    where it could shift values off byte boundaries.
  }];
}

def RebaseQuantizedOperandsPass :
    Pass<"iree-global-opt-rebase-quantized-operands", "mlir::ModuleOp"> {
  let summary = "Moves quantized contraction operands to the signedness the target tiles.";
  let description = [{
    Rebases the quantized operands of a contraction that
    `ConvertQDQToIntegerMath` will rewrite when the targets it runs on give
    the integer contraction a data-tiled layout only after some operands move
    to the other signedness, such as a u8 activation on CPU targets that tile
    s8 x s8.

    Rebasing moves the stored values, the zero point and the
    `quant_min`/`quant_max` bounds by 2^(w-1) on the narrowest w-bit grid that
    holds the bounds and zero points of the value's quantize and readers. A
    value moves at its `iree_linalg_ext.quantize_affine`, or with an
    elementwise shift of constant data, together with every
    `iree_linalg_ext.dequantize_affine` that reads it.

    A value is rebased only if:
    - every reader is such a dequantize, and every op that
      `ConvertQDQToIntegerMath` rewrites from a reader wants that operand
      rebased,
    - its constant data is computed from inline constants, none of them 2-
      to 7-bit integers,
    - its quantize computes in a float type, and its zero points have types,
      that hold every integer of the grid.

    A contraction wants the first of {lhs}, {rhs} and {lhs, rhs} that gets
    the tiled layout from every resolver of every target and keeps its
    integer rewrite exact, also with only one of them moved, since another
    contraction can keep a value from moving. A symmetric operand gains a
    zero point, whose correction sums the other operand, so it moves only when
    that operand is a constant expression.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::linalg::LinalgDialect",
    "IREE::Encoding::IREEEncodingDialect",
  ];
}

def PackSubByteQuantizedConstantsPass :
    Pass<"iree-global-opt-pack-sub-byte-quantized-constants", "mlir::ModuleOp"> {
  let summary = "Packs constant quantized values with sub-byte ranges into i2 or i4 storage.";
  let description = [{
    Packs the constant `i8` input of an `iree_linalg_ext.dequantize_affine`
    into `i2` or `i4` storage, which the dequantize then reads through an
    `iree_tensor_ext.bitcast`. With `w`-bit storage, element `k * i + j` of the
    innermost dimension goes to bits `[j * w, (j + 1) * w)` of byte `i`, where
    `k = 8 / w`.

    A dequantize can use `w`-bit storage if its `quant_min`/`quant_max` range
    and its zero point fit `w` bits. The zero point must be a constant, and the
    input must have a static, non-empty shape whose innermost dimension is a
    multiple of `k`. Each dequantize needs the narrowest such type. An input
    value that several dequantizes read is packed once, into the widest type
    they need. Every load of a global is packed into the same type, and the
    identical packings are merged later.

    An input is packed only when constant evaluation folds the packing and no
    `i8` reader remains. The input must be computed from inline constants or
    immutable globals with an inline initial value that only loads use, at the
    top level of a function, where hoisting reaches. Every read of the input
    value must be the input of a packed dequantize, in the same shape. This
    includes reads through reshapes and through other loads of the same global,
    which must be private, since code outside the module can read a public one.
    Each packing must also store no more bytes than leaving its input
    unpacked. Unpacked, hoisting stores a computed input no larger than the
    constants and globals it reads in a global of its own, which packing
    shrinks. Reshapes and slices are read in place instead, so their packing,
    like that of any larger input, must take no more bytes than the constants
    and globals it frees, which only the computation of packed inputs reads.
    Either way, hoisting accepts the packing at any size threshold. Other
    inputs, such as runtime values and parameters, stay `i8`.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
    "IREE::TensorExt::IREETensorExtDialect",
  ];
}

def ConvertQDQToIntegerMathPass :
    InterfacePass<"iree-global-opt-convert-qdq-to-integer-math", "mlir::FunctionOpInterface"> {
  let summary = "Rewrites contractions over dequantized operands into integer contractions.";
  let description = [{
    Matches a contraction or convolution whose inputs are produced by
    `iree_linalg_ext.dequantize_affine` and rewrites it into an integer
    contraction plus a zero point correction epilogue:

      C = sA*sB*(D - zB*RA - zA*RB + N*zA*zB)

    Matches a plain floating-point multiply-add body with a zero init. Integer
    reduction dimensions must have positive static extents whose products fit
    in signed i32, as do the zero point corrections unless an i32 conversion is
    replaced as described below. Dimensions along which a quantization
    parameter varies remain floating-point reductions over partial integer
    contractions. Unsupported cases retain the original computation.

    Scaling and partial-result accumulation use at least f32, preserving wider
    scale and output types, before conversion to the output type.

    With unit scales and no floating-point reduction, an elementwise
    `linalg.generic` that only applies `arith.fptosi` to i32 and is the
    result's only use, possibly through reshapes, is replaced by the integer
    result. This skips the rounding to the contraction's floating-point type,
    so for an f16, bf16 or f32 contraction the i32 result can differ from the
    rounded floating-point one. The i32 intermediates may wrap, but the result
    is exact modulo 2^32 and thus exact whenever it fits in i32.

    Numerical stability is best effort. Reassociation changes floating-point
    rounding; no fixed error bound or preservation of signed zero, NaNs,
    infinities, or overflow/underflow behavior is guaranteed. Disable this
    transformation when reference floating-point semantics are required with
    `--iree-global-opt-enable-qdq-to-integer-math=false`.
  }];
}

def FuseDequantizationMatmulPass:
    InterfacePass<"iree-global-opt-fuse-dequantization-matmul", "mlir::FunctionOpInterface"> {
  let summary = "Fuses dequantization and matmul linalg.generic ops.";
}

def GeneralizeLinalgNamedOpsPass :
    InterfacePass<"iree-global-opt-generalize-linalg-named-ops", "mlir::FunctionOpInterface"> {
  let summary = "Convert some Linalg named ops into linalg.generics.";
  let options = [
    Option<"enableGeneralizeMatmul", "enable-generalize-matmul", "bool",
           /*default=*/"false", "Convert linalg named matmul ops to generic ops.">,
  ];
}

def InferNumericNarrowingPass :
    Pass<"iree-global-opt-infer-numeric-narrowing", ""> {
  let summary = "Infers and inserts util.numeric.optional_narrow ops at points that may be beneficial.";
}

def MaterializeHomogeneousEncodingsPass :
  Pass<"iree-global-opt-materialize-homogeneous-encodings", "mlir::ModuleOp"> {
  let summary = "Materializes logical encodings to physical encodings if there is a single device target.";
}

def OptimizeNumericsPass :
    Pass<"iree-global-opt-optimize-numerics", ""> {
  let summary = "Optimizes numerics given annotations added via iree-global-opt-infer-numeric-narrowing.";
}

def PropagateLinalgTransposePass :
    InterfacePass<"iree-global-opt-propagate-linalg-transpose", "mlir::FunctionOpInterface"> {
  let summary = "Propagates linalg.transpose through a restricted set of ops.";
  let options = [
    Option<"enableAggressivePropagation", "enable-aggressive-propagation", "bool",
           /*default=*/"false", "Enable aggressive propagation to named ops.">,
    Option<"testSinkingOnly", "test-sinking-only", "bool", /*default=*/"false",
           "Flag used for lit-testing sinking patterns only. Not for general usage">,
    Option<"testBubblingOnly", "test-bubbling-only", "bool", /*default=*/"false",
           "Flag used for lit-testing bubbling patterns only. Not for general usage">,
    Option<"enableAttentionVTranspose", "enable-attention-v-transpose", "bool",
            /*default=*/"true", "Enable transposition of attention v operand">,
    Option<"enableConvolutionPropagation", "enable-aggressive-propagation-through-conv", "bool",
            /*default=*/"false", "enable propagation through convolutions">,
    Option<"enableEdgeReshapePropagation", "enable-edge-reshape-propagation", "bool",
            /*default=*/"false", "Enable propagation of reshapes on the edges of the program">,
    Option<"enableSinkTransposeThroughPad", "enable-sink-transpose-through-pad", "bool",
            /*default=*/"false", "Enable sinking transpose through pad operations">,
  ];
}

def LinalgQuantizedConvToConvPass
    : InterfacePass<"iree-global-opt-quantized-conv-to-conv", "mlir::FunctionOpInterface"> {
  let summary = "lower quantized_conv to conv";
}

def LinalgQuantizedMatmulToMatmulPass
    : InterfacePass<"iree-global-opt-quantized-matmul-to-matmul", "mlir::FunctionOpInterface"> {
  let summary = "lower quantized_matmul to matmul";
}

def RaiseSpecialOpsPass :
    Pass<"iree-global-opt-raise-special-ops", ""> {
  let summary = "Raises special ops like softmax to the high level linalg.ext representation.";
}

def RemoveZeroExtentTensorsPass :
    InterfacePass<"iree-global-opt-remove-zero-extent-tensors", "mlir::FunctionOpInterface"> {
  let summary = "Removes tensors that have 0-extents.";
}

def SimplifyPackUnpackPass : Pass<"iree-global-opt-simplify-pack-unpack", ""> {
  let summary = "Simplifies tensor pack and unpack ops.";
}

def SplitLargeConstantsPass :
    Pass<"iree-global-opt-split-large-constants", "mlir::ModuleOp"> {
  let summary = "Splits constants larger than the max allocation size into shards.";
  let description = [{
    A constant global whose storage exceeds the max allocation size of its
    resource config (`--iree-stream-resource-max-allocation-size` unless the
    target sets one) cannot be packed into a resource within that limit. This
    pass splits such a private, immutable global with an inline dense value or
    a named parameter into shards along its outermost non-unit dimension, so
    each shard is a contiguous byte range of the original that fits into one
    allocation. A shard of a named parameter refers to its range of the same
    parameter through the `offset` and `length` config entries. The pass then
    rewrites the uses of the global's loads to use the shards:

      * an input of a structured op whose split dimension is indexed by a
        single loop: the op is split along that loop, one op per shard. The
        results of a parallel loop are inserted into the destination, the ops
        of a reduction loop accumulate into the result of the previous one.
        This covers e.g. matmuls with a large weight such as a tied LM head.
      * a value read with `tensor.extract` in the body of an elementwise
        `linalg.generic`, e.g. an embedding lookup: one op per shard reads its
        shard at the rebased, clamped index and keeps the previous op's
        element unless the index lies in its shard.

    A constant with any other use is left unchanged with a warning.

    To keep fusion from binding all shards in one dispatch, see
    `--iree-dispatch-creation-max-dispatch-binding-size`.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
    "IREE::Stream::StreamDialect",
    "IREE::Util::UtilDialect",
  ];
}

def SplitLargeComputedTensorsPass :
    InterfacePass<"iree-global-opt-split-large-computed-tensors", "mlir::FunctionOpInterface"> {
  let summary = "Splits computed tensors larger than the max allocation size into shards.";
  let description = [{
    The counterpart of `iree-global-opt-split-large-constants` for tensors
    computed at run time. Collects the ops connected through values whose
    storage exceeds the max allocation size, finds a dimension that is parallel
    in all of them, and tiles them along it, so that only single shards of the
    oversized values are allocated. Only the results of the ops that end the
    group, which fit into one allocation, are materialized as a whole.

    This bounds the size of each allocation, not the peak memory: the scheduler
    may still run the end of one shard concurrently with the start of the next.

    Up to `max-unrolled-shards` shards are written out one after the other.
    With more shards they remain a loop on the host, which keeps the program
    size independent of the number of shards.

    Groups without such a dimension, or with a dynamic shape on any of their
    ops, are left unchanged with a warning, as are oversized results of ops
    other than linalg ops and softmax. Values that are dynamic themselves are
    ignored, as their size is not known at compile time.
  }];
  let options = [
    Option<"maxUnrolledShards", "max-unrolled-shards", "int64_t",
           /*default=*/"16",
           "Keeps a loop over the shards if there are more than this many.">,
  ];
  let dependentDialects = [
    "mlir::affine::AffineDialect",
    "mlir::arith::ArithDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::scf::SCFDialect",
    "mlir::tensor::TensorDialect",
    "IREE::Stream::StreamDialect",
  ];
}

def GlobalLoopInvariantCodeMotionPass : InterfacePass<"iree-global-opt-loop-invariant-code-motion", "mlir::FunctionOpInterface"> {
  let summary = "Hoist loop invariants out of loops with zero-trip-check.";
}

def DataLayoutPropagationPass : InterfacePass<"iree-global-opt-data-layout-propagation", "mlir::FunctionOpInterface"> {
  let summary = "Propagate pack/unpack ops across other ops to improve fusion";
}

def WarnOnUninitializedValuesPass : InterfacePass<"iree-global-opt-warn-on-uninitialized-values", "mlir::FunctionOpInterface"> {
  let summary = "Catch some uses of uninitialized values";
}

#endif // IREE_COMPILER_GLOBALOPTIMIZATION_PASSES
