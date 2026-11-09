// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_CODEGEN_COMMON_PASSES
#define IREE_CODEGEN_COMMON_PASSES

include "mlir/Pass/PassBase.td"

//===---------------------------------------------------------------------===//
// Common passes for all backends (keep alphabetical)
//===---------------------------------------------------------------------===//

def AddFastMathFlagsPass
    : Pass<"iree-codegen-add-fast-math-flags", "LLVM::LLVMFuncOp"> {
  let summary = "Add fast math flags to all the operations supporting them, "
                "given a floating-point mode.";
}

def AbsorbSwizzleHintToAllocPass :
    InterfacePass<"iree-codegen-absorb-swizzle-hint-to-alloc", "mlir::FunctionOpInterface"> {
  let summary = "Absorbs swizzle_hint ops into attributes on the defining alloc";
}

def BlockDynamicDimensionsPass
    : Pass<"iree-codegen-block-dynamic-dimensions"> {
  let summary = "Expand dynamic dimensions that are known to be multiples of "
                "statically known values.";
  let dependentDialects = ["iree_compiler::IREE::Util::UtilDialect"];
}

def BubbleUpOrdinalOpsPass : Pass<"iree-codegen-bubble-up-ordinal-ops", ""> {
  let summary = "Bubbles op ordinal ops to allow for workgroup count computation";
  let description = [{
    Pass to bubble up ordinal operations to allow workgroup count computation
    based on slices to correlate back to workload computation.
  }];
}

def BufferizeCopyOnlyDispatchesPass :
  InterfacePass<"iree-codegen-bufferize-copy-only-dispatches", "mlir::FunctionOpInterface"> {
  let summary =
      "Bufferize dispatches that copy to/from interfaces to convert to a linalg.copy op";
  let description = [{
    Pass to bufferize dispatches that are copying from one interface to
    another. This will create a `linalg.generic` op which is a copy that can
    then be used by backends to handle appropriately.
  }];
}

def BufferizeDispatchTensorLoadStorePass :
  InterfacePass<"iree-codegen-bufferize-dispatch-tensor-load-store", "mlir::FunctionOpInterface"> {
  let summary =
      "Bufferize the iree_tensor_ext.dispatch.tensor.load/store ops at dispatch boundaries";
  let description = [{
    Pass to bufferize the edges of dispatch regions, converting
    iree_tensor_ext.dispatch.tensor.load ops to iree_codegen.load_from_buffer, and
    iree_tensor_ext.dispatch.tensor.store ops to iree_codegen.store_to_buffer.
  }];
  let dependentDialects = [
    "IREE::Codegen::IREECodegenDialect",
    "memref::MemRefDialect"
  ];
}

def ConfigTrackingCanonicalizerPass :
    Pass<"iree-codegen-config-tracking-canonicalize", ""> {
  let summary = "Codegen specific canonicalization pass that tracks lowering configs";
  let options = [
    Option<"testConvergence", "test-convergence", "bool",
           /*default=*/"false", "Fails if the patterns fail to converge">
  ];
}

def CleanupBufferAllocViewPass :
    InterfacePass<"iree-codegen-cleanup-buffer-alloc-view", "mlir::FunctionOpInterface"> {
  let summary =
      "Performs cleanups over HAL interface/buffer allocation/view operations";
}

def ConcretizePadResultShapePass :
    InterfacePass<"iree-codegen-concretize-pad-result-shape", "mlir::FunctionOpInterface"> {
  let summary =
      "Concretizes tensor.pad op's result shape if its source op"
      "implements OffsetSizeAndStrideOpInterface.";
}

def ConvertAccGEMMToGEMMPass :
    InterfacePass<"iree-convert-accgemm-to-gemm", "mlir::FunctionOpInterface"> {
  let summary = "Convert accumulating GEMMs to GEMMs post dispatch creation.";
}

def ConvertBf16ArithToF32Pass : Pass<"iree-convert-bf16-arith-to-f32", ""> {
  let summary = "Convert bf16 arithmetic operations to f32";
}

def ConvertConstraintsToSMTPass : Pass<"iree-codegen-convert-constraints-to-smt", "IREE::Codegen::ConstraintsOp"> {
  let summary = "Convert iree_codegen.smt.constraints op to smt.solver op";
  let dependentDialects = ["mlir::smt::SMTDialect"];
}

def ConvertUnsupportedFloatToIntBuffersPass :
    Pass<"iree-codegen-convert-unsupported-float-to-int-buffers", ""> {
  let summary = "Convert unsupported float buffer types to integer types of same bit width.";
  let description = [{
    Converts buffer operations with unsupported float element types to use
    integer types of the same bit width. This is used for backends that don't
    support certain float types natively (e.g., SPIR-V without fp8 extensions).

    The actual float arithmetic should already be emulated by
    ConvertUnsupportedFloatArithPass before this pass runs.

    The optional f64 mode accepts bit reinterpretation and data movement only;
    it rejects unsupported uses before changing types. Complex f64 storage uses
    four i32 words in target byte order (low-word-first when unspecified),
    retaining the real component before the imaginary component.
  }];
  let options = [
    Option<"includeBf16", "include-bf16", "bool", /*default=*/"true",
           "Convert BF16 buffers to i16">,
    Option<"includeF8E5M2", "include-f8e5m2", "bool", /*default=*/"true",
           "Convert F8E5M2 buffers to i8">,
    Option<"includeF8E4M3FN", "include-f8e4m3fn", "bool", /*default=*/"true",
           "Convert F8E4M3FN buffers to i8">,
    Option<"includeF8E5M2FNUZ", "include-f8e5m2fnuz", "bool", /*default=*/"true",
           "Convert F8E5M2FNUZ buffers to i8">,
    Option<"includeF8E4M3FNUZ", "include-f8e4m3fnuz", "bool", /*default=*/"true",
           "Convert F8E4M3FNUZ buffers to i8">,
    Option<"includeF8E8M0FNU", "include-f8e8m0fnu", "bool", /*default=*/"true",
           "Convert F8E8M0FNU (MX scale) buffers to i8">,
    Option<"includeF16", "include-f16", "bool", /*default=*/"false",
           "Convert F16 buffers to i16 after arithmetic emulation">,
    Option<"includeF64", "include-f64", "bool", /*default=*/"false",
           "Convert f64 and complex<f64> buffers to integer storage">,
  ];
}

def ConvertUnsupportedFloatArithPass
    : InterfacePass<"iree-convert-unsupported-float-arith",
                    "mlir::FunctionOpInterface"> {
  let summary = "Emulate arith operations on unsupported float types (e.g., fp8).";
  let description = [{
    Emulates floating-point operations on types not natively supported by the
    target backend. The pass:

    1. Wraps unsupported float operations with extf/truncf pairs to perform
       arithmetic in a supported type (e.g., f32).

    2. Emulates extf/truncf operations using integer bit manipulation, if the
       backend doesn't natively support fpext/fptrunc for fp4/fp8 types.

    The emulation follows IREE's runtime/src/iree/base/internal/math.h, including
    IEEE 754 round-to-nearest-even semantics and proper handling of denormals,
    NaN, Inf, and special encodings (FNUZ types).

    F16, BF16 and math operations are opt-in. Each emulated arithmetic result
    retains its original rounding boundary. Narrow math.fma is rejected because
    wider evaluation can double-round its result. Narrow math.copysign requires
    a static shape and preserves the sign and payload bits of signed-zero
    formats.

    Note: arith.scaling_extf/truncf operations (used for MX/microscaling) are
    preserved and handled by separate expansion patterns in later passes.
  }];
  let options = [
    Option<"enableExtTruncEmulation", "enable-ext-trunc-emulation",
           "bool", /*default=*/"true",
           "Enable software emulation for conversions of selected float types, "
           "including the bf16 expansion when include-bf16 is set. When "
           "disabled, conversion operations remain for later passes.">,
    Option<"includeF16", "include-f16", "bool", /*default=*/"false",
           "Emulate f16 arithmetic and conversions in f32">,
    Option<"includeBf16", "include-bf16", "bool", /*default=*/"false",
           "Emulate bf16 arithmetic and conversions in f32">,
    Option<"includeMath", "include-math", "bool", /*default=*/"false",
           "Emulate math operations on selected float types in f32">
  ];
}

def ConvertWorkgroupForallToPCFPass
    : Pass<"iree-codegen-convert-workgroup-forall-to-pcf"> {
  let summary = "Converts workgroup mapped scf.forall ops to pcf.loop";
  let description = [{
    Converts `scf.forall` ops with `#iree_codegen.workgroup_mapping` attributes
    to `pcf.loop` ops with workgroup scope.

    The input is IR containing `scf.forall` ops mapped to workgroups via
    `#iree_codegen.workgroup_mapping<x/y/z>` attributes. The pass linearizes
    all workgroup IDs down to a single dimension to handle cases where multiple
    foralls have incompatible delinearization bases.

    The output replaces each matching forall with a `pcf.loop` using
    `#iree_codegen.workgroup_scope<linearize>` scope. Additionally, an
    `iree_codegen.workgroup_count_hint` is inserted before each loop to
    communicate the required workgroup count to the export's count region.
  }];
  let dependentDialects = ["iree_compiler::IREE::PCF::PCFDialect"];
}

def CombineResultLayoutTransformationPass :
    InterfacePass<"iree-codegen-combine-result-layout-transformation", "mlir::FunctionOpInterface"> {
  let summary =
    "Combines layout transformation operations into a single map_store operation.";
  let description = [{
    Starting from the specified leaf ops, iteratively combine producer
    layout/indexing transformation ops (linalg.transpose, tensor.collapse_shape,
    etc.) into a single iree_linalg_ext.map_store operation. For tensor.pad
    ops, the writing of pad values is distributed to workgroups, and then the
    padding values are written directly to the output buffer of the
    store_to_buffer op.
  }];
  let options = [
    Option<"scope", "scope",
           "::mlir::iree_compiler::IREE::Codegen::RelayoutCombinationScope",
           /*default=*/"IREE::Codegen::RelayoutCombinationScope::Dispatch",
           "Specify the roots for layout transformation combination.",
           [{
           ::llvm::cl::values(
             clEnumValN(IREE::Codegen::RelayoutCombinationScope::Dispatch, "dispatch",
               "Combine relayout ops starting from iree_codegen.store_to_buffer"),
             clEnumValN(IREE::Codegen::RelayoutCombinationScope::DispatchReshape, "dispatch-reshape",
               "Like dispatch, but only for chains containing an expand/collapse_shape"),
             clEnumValN(IREE::Codegen::RelayoutCombinationScope::Workgroup, "workgroup",
               "Combine relayout ops starting from workgroup forall terminator ops"))
           }]>
  ];
  let dependentDialects = [
    "iree_compiler::IREE::LinalgExt::IREELinalgExtDialect",
    "iree_compiler::IREE::Util::UtilDialect",
    "scf::SCFDialect",
    "tensor::TensorDialect"
  ];
}

def CombineSourceLayoutTransformationPass :
    InterfacePass<"iree-codegen-combine-source-layout-transformation", "mlir::FunctionOpInterface"> {
  let summary =
    "Combines layout transformation operations into a single map_load operation.";
  let description = [{
    Starting from `iree_codegen.load_from_buffer` ops, iteratively combine
    consumer layout/indexing transformation ops (linalg.transpose,
    tensor.collapse_shape, tensor.expand_shape, tensor.extract_slice,
    tensor.pad, etc.) into a single iree_linalg_ext.map_load operation.
  }];
  let options = [
    Option<"testCombineNonComplexChains", "test-combine-non-complex-chains",
           "bool", /*default=*/"false",
           "For lit-testing: combine all relayout chains, not just complex ones. Not for general usage.">,
  ];
  let dependentDialects = [
    "affine::AffineDialect",
    "arith::ArithDialect",
    "iree_compiler::IREE::LinalgExt::IREELinalgExtDialect",
    "tensor::TensorDialect",
    "ub::UBDialect"
  ];
}

def ConvolutionToIGEMMPass :
    InterfacePass<"iree-codegen-convolution-to-igemm", "mlir::FunctionOpInterface"> {
  let summary =
      "Transforms convolution operations into an implicit GEMM format.";
  let dependentDialects = [
    "tensor::TensorDialect",
    "iree_compiler::IREE::LinalgExt::IREELinalgExtDialect"
  ];
}

def DecomposeAffineOpsPass: Pass<"iree-codegen-decompose-affine-ops"> {
  let summary = "Decompose `affine.apply` operations into sub `affine.apply`";
  let description = [{
    Decompose `affine.apply` operations into sub `affine.apply` where each
    sub expression references values that are defined in the same loop scope.
    The sub expression are then stitched back together following the loop
    nest order.
    The goal of this pass is to break down `affine.apply` expressions such
    that the resulting sub expressions can be hoisted out in their respective
    loop.
    E.g., Let's say we have
    ```mlir
    %res = affine.apply
             affine_map<()[s0, s1, s2] -> (s0 * 1024 + s1 * 32 + s2)>()
               [%loopVariant, %inv1, %inv2]
    ```
    Where `%inv1` and `%inv2` are loop invariant and `%loopVariant` is not.
    This will produce the following subexpressions:
    ```mlir
    // Loop invariant computations first.
    %inv1x32 =
      affine.apply affine_map<()[s0] -> (s0 * 32)>()[%inv1]
    %inv1x32_plus_inv2 =
      affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%inv1x32, %inv2]
    // Loop variant computation next.
    %loopVariantx1024 =
      affine.apply affine_map<()[s0] -> (s0 * 1024)>()[%loopVariant]
    // Compose things back together.
    %res =
      affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()
        [%loopVariant, %inv1x32_plus_inv2]
    ```
    Now the sequence of instructions leading to and including
    `%inv1x32_plus_inv2` can be hoisted out of the loop.
    This pass requires `scf.for` structures to still be around otherwise
    the break down will be meaningless.
    Note: The decomposition performed by this pass will be undone by
    canonicalization. Make sure to lower the resulting ops before that.
  }];
  let dependentDialects = [
      "mlir::affine::AffineDialect"
  ];
}

def DecomposeConvolutionToLowerDimOpsPass :
    Pass<"iree-codegen-decompose-convolution-to-lower-dim-ops", ""> {
  let summary = "Decomposes linalg convolution ops to lower dim ops";
}

def DecomposeMemrefsPass :
    Pass<"iree-codegen-decompose-memrefs", ""> {
  let summary = "Decomposes memrefs";
}

def DecomposeLinalgGenericPass :
    Pass<"iree-codegen-decompose-linalg-generic", ""> {
  let summary = "Decomposes linalg generic ops into individual ops";
  let description = [{
    It is sometimes advantageous to operate on generic ops which contain
    at most one non-yield body operation. This is most often the case when
    needing to materialize individual ops (which some backends require).
    Note that this is often an extreme pessimization unless if part of a
    lowering flow which was designed for it.

    Operates on tensor based linalg ops whose output block arguments are unused
    and have integer, index or floating-point types. Scalar body operations must
    have no regions or memory effects. Other generic operations are preserved.
  }];
}

def DecomposePackUnPackOpsPass :
    InterfacePass<"iree-codegen-decompose-pack-unpack-ops", "mlir::FunctionOpInterface"> {
  let summary = "Decompose pack/unpack ops into vectorizable ops";
  let options = [
    Option<"tileOuterToOne", "tile-outer-to-one", "bool", "false",
           "Always apply tiling to make outer dimension be ones">,
    Option<"useOnlyReshapes", "use-only-reshapes", "bool", "false",
           "Use decomposition into reshape ops, even when packing unit dimensions.">
  ];
  let dependentDialects = [
    "arith::ArithDialect",
    "linalg::LinalgDialect",
    "scf::SCFDialect",
    "tensor::TensorDialect"
  ];
}

def DecomposeBoundaryPackUnPackOpsPass :
    InterfacePass<"iree-codegen-decompose-boundary-pack-unpack-ops", "mlir::FunctionOpInterface"> {
  let summary = "Wrapper for DecomposePackUnPackOpsPass to decompose ops at function boundaries";
  let options = [
    Option<"tileOuterToOne", "tile-outer-to-one", "bool", "false",
           "Always apply tiling to make outer dimension be ones">
  ];
  let dependentDialects = [
    "arith::ArithDialect",
    "linalg::LinalgDialect",
    "scf::SCFDialect",
    "tensor::TensorDialect"
  ];
}

def DecomposeSoftmaxPass :
    InterfacePass<"iree-codegen-decompose-softmax", "mlir::FunctionOpInterface"> {
  let summary =
      "Decomposes softmax op into a sequence of linalg ops";
  let options = [
    Option<"useFusion", "use-fusion",
           "bool", /*default=*/"true",
           "Whether to use the internal pass fusion logic for the exp function. See #15862.">
  ];
}

def DropSchedulePass : Pass<"iree-transform-dialect-drop-schedule", ""> {
  let summary = "Drop the schedule from the operation";
}

def DropVectorUnitDimsPass :
    InterfacePass<"iree-codegen-drop-vector-unit-dims", "mlir::FunctionOpInterface"> {
  let summary = "Pass to drop vector unit dims.";
}

def ReconcileTranslationInfoPass
    : Pass<"iree-codegen-reconcile-translation-info", "ModuleOp"> {
  let summary =
      "Reconcile information (like workgroup_size, subgroup_size) across "
      "`TranslationInfo` set on each function in the dispatch and merge them";
  let dependentDialects = [
    "IREE::Codegen::IREECodegenDialect",
    "IREE::TensorExt::IREETensorExtDialect",
    "IREE::HAL::HALDialect",
    "affine::AffineDialect",
    "arith::ArithDialect",
    "scf::SCFDialect",
  ];
  let options = [
    Option<"distributeAlong", "distribute-along",
           "::mlir::iree_compiler::IREE::Codegen::WorkgroupId",
           /*default=*/"IREE::Codegen::WorkgroupId::IdX",
           "Constrain the workgroup distribution along grid dimensions.",
           [{
           ::llvm::cl::values(
            clEnumValN(IREE::Codegen::WorkgroupId::IdX, "x",
              "Constrain the workgroup distribution to use only workgroups along x."),
            clEnumValN(IREE::Codegen::WorkgroupId::IdY, "y",
              "Constrain the workgroup distribution to use only workgroups along x and y."),
            clEnumValN(IREE::Codegen::WorkgroupId::IdZ, "z",
              "Constrain the workgroup distribution to use only workgroups along x, y and z."))}]>
  ];
}

def ResolveWorkgroupCountHintsPass
    : Pass<"iree-codegen-resolve-workgroup-count-hints", "ModuleOp"> {
  let summary = "Materialize workgroup count hints in the workgroup count region per export.";
  let description = [{
    Resolves `iree_codegen.workgroup_count_hint` ops by materializing a globally
    agreeable workgroup count per export. This pass performs a depth-first walk
    of the target variant's call graph constructing the necessary information to
    materialize workgroup count hints for that function.

    #### Supported IR Structure

    The pass expects executable variants containing exports with associated
    entry point functions. Each entry point function (or functions it calls)
    may contain `iree_codegen.workgroup_count_hint` ops:

    ```mlir
    hal.executable.export @entry_point
        count(%device: !hal.device, %workload: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice %workload
      hal.return %x, %y, %z : index, index, index
    }
    module {
      func.func @entry_point(%device: !hal.device) {
        %workload = iree_tensor_ext.dispatch.workload.ordinal %val, 0 : index
        iree_codegen.workgroup_count_hint sizes(%workload)
      }
    }
    ```

    #### Supported Control Flow

    The pass handles the following control flow patterns:

    1. **Direct hints**: Workgroup count hints directly in entry point functions.

    2. **Transitive function calls**: Hints in functions called (directly or
       transitively) from the entry point. The backward slice of operands
       required to compute the hint is tracked across call boundaries.

    3. **Conditional hints (`scf.if`)**: When hints are wrapped in `scf.if`
       operations, the conditions are preserved in the workgroup count region
       if possible.
       ```mlir
       %o0 = iree_tensor_ext.dispatch.workload.ordinal ...
       %o1 = iree_tensor_ext.dispatch.workload.ordinal ...
       %cond = arith.cmpi ..., %o0, %o1
       scf.if %cond {
         iree_codegen.workgroup_count_hint sizes(%x, %y, %z)
       } else {
         iree_codegen.workgroup_count_hint sizes(%a, %b, %c)
       }
       ```
       This generates an `scf.if` in the workgroup count region rather than
       pessimistically taking the maximum.

    #### Resolution of Multiple Hints

    When multiple `workgroup_count_hint` ops contribute to the same export
    (either directly or through function calls), the final workgroup count
    is computed as the **elementwise maximum** across all hints:

    ```mlir
    // Given:
    iree_codegen.workgroup_count_hint sizes(%x, %y, %z)
    iree_codegen.workgroup_count_hint sizes(%a, %b, %c)

    // Resolves to:
    %wx = arith.maxsi %x, %a
    %wy = arith.maxsi %y, %b
    %wz = arith.maxsi %z, %c
    hal.return %wx, %wy, %wz
    ```

    #### Backward Slice Requirements

    The backward slice of hint operands must consist only of:
    - `iree_tensor_ext.dispatch.workload.ordinal` ops (leaf values)
    - Pure/side-effect-free operations
    - Function arguments (for transitive call support)

    Operations with memory effects or that depend on device-local values
    (e.g., `hal.interface.*` ops, workgroup/thread IDs) result in a compiler
    error for hint operands and omit conditionals for `scf.if` operands.
  }];
  let dependentDialects = [
    "iree_compiler::IREE::Codegen::IREECodegenDialect",
  ];
}

def CreateDispatchConfigPass
    : Pass<"iree-codegen-create-dispatch-config", "IREE::HAL::ExecutableVariantOp"> {
  let summary = "Create dispatch_config ops by cloning export count regions.";
  let description = [{
    For each `hal.executable.export`, creates an `iree_codegen.dispatch_config`
    op in the inner module by cloning the export's count region as-is. The
    `hal.return` terminator is replaced with `iree_codegen.yield`.

    The dispatch_config op is placed immediately after its corresponding
    function in the inner module so that functions and configs are interleaved.
  }];
  let dependentDialects = [
    "iree_compiler::IREE::Codegen::IREECodegenDialect",
  ];
}

def PropagateDispatchConfigPass
    : Pass<"iree-codegen-propagate-dispatch-config", "IREE::HAL::ExecutableVariantOp"> {
  let summary = "Propagate dispatch_config into hal.executable.export count regions.";
  let description = [{
    For each `iree_codegen.dispatch_config` in the inner module:
    1. Find the matching `hal.executable.export` by symbol name.
    2. Move the dispatch_config region body into the export count region,
       replacing `iree_codegen.yield` with `hal.return`.
    3. Set workgroup_size / subgroup_size on the export.
    4. Erase the dispatch_config op.
  }];
}
def ReplaceSlowMinMaxOpsPass
    : InterfacePass<"iree-codegen-replace-slow-min-max-ops", "mlir::FunctionOpInterface"> {
  let summary =
      "Replace slow min/max operations that propagate NaNs and distinguish "
      "between +/-0.0 with faster min/max operations that ignore them.";
}

def EliminateEmptyTensorsPass :
    InterfacePass<"iree-eliminate-empty-tensors", "mlir::FunctionOpInterface"> {
  let summary = "Eliminate tensor.empty ops to avoid buffer allocations";
  let options = [
    Option<"allowReturnAllocsFromLoops", "allow-return-allocs-from-loops", "bool",
           /*default=*/"false",
           "Allow newly allocated buffers to be returned from loops">,
  ];
}

def EmulateNarrowTypePass :
    Pass<"iree-codegen-emulate-narrow-type", ""> {
  let summary = "Emulate narrow integer operations using wide integer operations";
  let description = [{
    A pass to emulate memref load operations that use narrow integer types
    with equivalent operations on supported wide integer types.
  }];
  let options = [
    Option<"disableAtomicRMW", "disable-atomic-rmw",
           "bool", /*default=*/"false",
           "Indicates that atomic ops are not allowed in the emulation. It can "
           "be enabled if the target can guarantee no concurrent accesses to "
           "the same memory location.">,
    Option<"loadStoreBitwidth", "load-store-bitwidth", "int64_t", /*default=*/"8",
           "Storage unit width for narrow load/store emulation (8 or 32 bits)">
  ];
}

def EraseDeadAllocAndStoresPass :
    InterfacePass<"iree-codegen-erase-dead-alloc-and-stores", "mlir::FunctionOpInterface"> {
  let summary = "Erase alloc ops if all the uses are just stores";
}

def EraseHALDescriptorTypeFromMemRefPass
    : Pass<"iree-codegen-erase-hal-descriptor-type-from-memref"> {
  let summary = "Erase #hal.descriptor_type from MemRef memory space";
}

def ConvertHALDescriptorTypeToGPUAddressSpacePass
    : Pass<"iree-codegen-convert-hal-descriptor-type-to-gpu-address-space"> {
  let summary = "Convert #hal.descriptor_type to #gpu.address_space<global>";
  let dependentDialects = ["::mlir::gpu::GPUDialect"];
}



def FissionTransferOpsInControlFlowPass : InterfacePass<"iree-codegen-fission-transfer-ops-in-control-flow", "mlir::FunctionOpInterface"> {
  let summary =
      "Fission transfer read and write ops in control flow to allow prefetching.";
  let dependentDialects = [
      "memref::MemRefDialect",
      "affine::AffineDialect"
  ];
  let options = [
    Option<"FissionMultiTrip", "fission-multi-trip",
           "bool", /*default=*/"false",
           "Allow fission in presence of loops with greater than one trip count.">
  ];
}

def FlattenMemRefSubspanPass : Pass<"iree-codegen-flatten-memref-subspan", "ModuleOp"> {
  let summary =
      "Flatten n-D MemRef subspan ops to 1-D ones and fold byte offsets";
  let description = [{
    Flattens n-D MemRef subspan ops to 1-D MemRef and folds the byte offsets
    on subspan ops to the consumer load/store ops, in preparation for lowering
    to backends that require linearized access.
  }];
}

def FlattenSwizzleHintAllocsPass :
    InterfacePass<"iree-codegen-flatten-swizzle-hint-allocs", "mlir::FunctionOpInterface"> {
  let summary = "Flattens allocations associated with iree_codegen.swizzle_hint ops";
}

def FoldAffineMinInDistributedLoopsPass :
  InterfacePass<"iree-codegen-fold-affinemin-in-distributed-loops", "mlir::FunctionOpInterface"> {
  let summary = "Fold `affine.min` ops in distributed loops";
}

def FoldMemRefCopyIntoDPSOpsPass :
    InterfacePass<"iree-codegen-fold-memref-copy-into-dps-ops", "mlir::FunctionOpInterface"> {
  let summary = "Fold temporary output copies into destination-style memref ops";
  let description = [{
    Retargets destination-style operations from private temporaries to their
    final output buffers. For example:

      memref.copy %source, %temporary
      linalg.generic outs(%temporary)
      memref.copy %temporary, %target

    becomes:

      memref.copy %source, %target
      linalg.generic outs(%target)

    The rewrite requires a single copy-in, destination-style writer, and
    copy-out, and rejects potentially aliasing inputs or intervening accesses
    to the final target.
  }];
  let dependentDialects = [
    "memref::MemRefDialect"
  ];
}

def FoldReshapeIntoInterfaceTensorPass :
    Pass<"iree-codegen-fold-reshape-into-interface-tensor", ""> {
  let summary = "Folds reshape operations into the interface bindings.";
}

def FoldSplitReductionAndWorkgroupMappingLoopsPass :
    Pass<"iree-codegen-fold-split-reduction-and-workgroup-mapping-loops", ""> {
  let summary  = "Folds `scf.forall` loops created by split reduction and workgroup mapping.";
}

def FoldTensorExtractOpPass :
  Pass<"iree-codegen-fold-tensor-extract-op", ""> {
  let summary = "Fold `tensor.extract` operations prior to lowering to LLVM";
  let description = [{
    After running the upstream TensorConstantBufferize pass, remove
    tensor_loads introduced for use only in tensor_extract. These can be
    folded to use a load of the created memref object that holds the constant
    values.
  }];
}

def ForallToForPass :
  InterfacePass<"iree-codegen-forall-to-for", "mlir::FunctionOpInterface"> {
  let summary = "Convert scf.forall to nested scf.for loops";
  let description = [{
    Converts scf.forall operations (without workgroup mapping) to nested
    scf.for loops.
  }];
}

def ForOpCanonicalizationPass :
  InterfacePass<"iree-codegen-canonicalize-scf-for", "mlir::FunctionOpInterface"> {
  let summary =
      "Adhoc canonicalization of selected loop-carried values/dependencies for scf.for ops";
}

def FuseTensorPadWithConsumerPass :
    InterfacePass<"iree-codegen-fuse-tensor-pad-with-consumer", "mlir::FunctionOpInterface"> {
  let summary = "Fuse tensor.pad op into its consumer op's tiled loop nest";
}

def GenericVectorizationPass :
    InterfacePass<"iree-codegen-generic-vectorization", "mlir::FunctionOpInterface"> {
  let summary = "Pass to perform vectorization on tensor/linalg ops.";
  let options = [
    Option<"enableVectorMasking", "enable-vector-masking", "bool",/*default=*/"false",
      "Enable vector masking during vectorization.">,
    Option<"useConfiguredVectorSizes", "use-configured-vector-sizes", "bool",/*default=*/"true",
      "Control whether the op lowering config represents a set of masked vector sizes">,
    Option<"vectorizeCopies", "vectorize-copies", "bool", /*default=*/"true",
      "Enable vectorization of linalg.copy operations.">,
    Option<"vectorizeToTransferGather", "vectorize-to-transfer-gather", "bool", /*default=*/"false",
      "Enables vectorization of gather-like operations that may generate iree_vector_ext.transfer_gather">,
    Option<"enableCleanup", "enable-cleanup", "bool",/*default=*/"true",
      "Enable cleanups after vectorization. The patterns touch the structure"
      "generated from tiling so it affects later steps like bufferization and vector hoisting.">,
    Option<"generateContract", "generate-contract", "bool",/*default=*/"true",
      "Enable conversion for reduction ops to contraction ops.">,
    Option<"foldCastIntoContract", "fold-cast-into-contract", "bool",/*default=*/"false",
      "Enable folding casting ops into vector.contract.">,
    Option<"maxVectorSize", "max-vector-size", "int64_t",
            /*default=*/"2147483647",
           "Max vector size allowed to avoid creating large vectors.">,
    Option<"vectorizeMapStore", "vectorize-map-store", "bool", /*default=*/"false",
      "Enable vectorization of iree_linalg_ext.map_store operations via VectorizableOpInterface.">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect"
  ];
}

def OptimizeTensorInsertExtractSlicesPass
    : InterfacePass<"iree-codegen-optimize-tensor-insert-extract-slices",
                    "mlir::FunctionOpInterface"> {
  let summary = "Optimize tensor.insert_slice/tensor.extract_slice operations "
                "(e.g. hoist and fold)";
  let options = [
    Option<"foldIdentitySlices", "fold-identity-slices", "bool", "false",
           "Enable folding of identity tensor.*_slice ops.">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "iree_compiler::IREE::Util::UtilDialect",
    "::mlir::ub::UBDialect"
  ];
}

def HoistInnerTiledAccReshapesPass :
    InterfacePass<"iree-codegen-hoist-inner-tiled-acc-reshapes", "mlir::FunctionOpInterface"> {
  let summary = "Hoist vector reshapes surrounding inner_tiled ops out of loops";
  let description = [{
    This pass, mainly intended for use in vector distribution-based pipelines,
    searches for chains of vector reshapes (currently transpose, shape_cast, and
    broadcast, but it could be extended to other operations) that bracket an
    `iree_codegen.inner_tiled`'s accumulator(s) on the way from and to the
    argument of the reduction loop it's in, and adds in `util.hoistable_conversion`
    markers to move these operations out of the loop to enable further optimizations.
  }];
  let dependentDialects = [
    "::mlir::iree_compiler::IREE::Util::UtilDialect",
    "::mlir::ub::UBDialect",
  ];
}

def HoistUnrolledVectorExtractInsertSlicePass :
    InterfacePass<"iree-codegen-hoist-vector-extract-insert-slice", "mlir::FunctionOpInterface"> {
  let summary = "Hoist unrolled vector (extract, insert) pairs out of scf.for op";
}

def HoistStaticallyBoundAllocationsPass :
    InterfacePass<"iree-codegen-hoist-statically-bound-allocations", "mlir::FunctionOpInterface"> {
  let summary = "Hoist statically bound alloca ops to the entry block of functions";
  // Note: These options only exist to help with testing, real world uses should look at the target.
  // There also should be no observable change if the input IR is not scalable.
  let options = [
    Option<"vscaleMin", "vscale-min", "unsigned",
            /*default=*/"0",
           "Minimum possible value of vscale.">,
    Option<"vscaleMax", "vscale-max", "unsigned",
            /*default=*/"0",
           "Maximum possible value of vscale (a value of zero means unbounded).">
  ];
  let dependentDialects = [
      "affine::AffineDialect"
  ];
}

def IREEBufferizeConstantsPass :
    Pass<"iree-codegen-iree-bufferize-constants", ""> {
  let summary = "Convert from arith.constant on tensors to buffers";
}

def IREECodegenCanonicalizerPass :
    Pass<"iree-codegen-canonicalize", ""> {
  let summary = "Codegen canonicalization pass with IREE specific patterns";
  let options = [
    Option<"testConvergence", "test-convergence", "bool",
           /*default=*/"false", "Fails if the patterns fail to converge">
  ];
}

def IREECodegenFoldMemRefAliasOpsPass :
    Pass<"iree-codegen-fold-memref-alias-ops", ""> {
  let summary = "Fold memref alias ops with region simplification config";
}

def IREEComprehensiveBufferizePass :
    InterfacePass<"iree-codegen-iree-comprehensive-bufferize", "mlir::FunctionOpInterface"> {
  let summary = "Convert from to Linalg ops on tensors to buffers";
  let options = [
    Option<"allowReturnAllocsFromLoops", "allow-return-allocs-from-loops", "bool",
           /*default=*/"false",
           "Allow newly allocated buffers to be returned from loops">,
    Option<"testAnalysisOnly", "test-analysis-only", "bool",
            /*default=*/"false",
           "Only runs inplaceability analysis (for testing purposes only)">,
    Option<"printConflicts", "print-conflicts", "bool",
            /*default=*/"false",
           "Annotates IR with RaW conflicts. Requires test-analysis-only.">,
  ];
}

def IREEExpandStridedMetadataPass :
    Pass<"iree-codegen-expand-strided-metadata", ""> {
  let summary = "Resolve memref.extract_strided_metadata operations";
  let options = [
    Option<"allowSubviewExpansion", "allow-subview-expansion", "bool", /*default=*/"false",
           "Enables expansion of memref.subview ops">,
    Option<"allowUnresolved", "allow-unresolved", "bool", /*default=*/"false",
           "Allow unresolved strided metadata op (for testing)">,
  ];
}
def IREEInjectAssumeAlignmentPass :
    InterfacePass<"iree-codegen-inject-assume-alignment", "mlir::FunctionOpInterface"> {
  let summary = "Insert memref.assume_alignment ops right after hal.interface.binding.subspan ops, if alignment is present in bindings.";
  let dependentDialects = [
      "memref::MemRefDialect"
  ];
}

def InstrumentMemoryAccessesPass :
    InterfacePass<"iree-codegen-instrument-memory-accesses", "mlir::FunctionOpInterface"> {
  let summary = "Instruments memory reads and writes for address tracking when dispatch instrumentation is enabled.";
}

def InsertBatchDimForBatchlessConvPass :
    InterfacePass<"iree-codegen-insert-batch-dim-for-batchless-conv", "mlir::FunctionOpInterface"> {
  let summary = "Inserts batch dimension for batch-less convolutions.";
  let description = [{
    Detects convolution operations that have been generalized and had their
    batch dimension (N=1) stripped by upstream IREE transformations. It
    restores the batch dimension by inserting tensor.expand_shape and
    tensor.collapse_shape operations, enabling downstream convolution-specific
    patterns (like DownscaleConv and vectorization) to match and apply.

    The reshape operations are propagated to the boundary and folded into
    dispatch tensor load/store operations, resulting in zero runtime cost.
  }];
  let dependentDialects = [
    "linalg::LinalgDialect",
    "tensor::TensorDialect"
  ];
}

def LinkTuningSpecsPass : Pass<"iree-codegen-link-tuning-specs", "ModuleOp"> {
  let summary =
      "Link nested transform dialect tuning specs named sequences into a single entry point";
  let description = [{
    Given a module with multiple nested tuning specs, introduce a new named sequence
    that includes all the other tuning spec entry points. The order of inclusion is the same
    as the order in which these nested tuning specs appear in the IR.

    A tuning spec entry point is a `transform.named_sequence` op annotated with the
    `iree_codegen.tuning_spec` unit attribute. We require it to perform in-place op
    modification and not consume the handle.
  }];
  let dependentDialects = ["transform::TransformDialect"];
}

def LowerExecutableUsingTransformDialectPass :
    Pass<"iree-codegen-lower-executable-using-transform-dialect", "ModuleOp"> {
  let summary = "Lower executables using the transform dialect recipe provided in the module.";
}

def LoweringConfigInterpreterPass :
    Pass<"iree-codegen-lowering-config-interpreter"> {
  let summary = "Pass to apply lowering config annotated strategies.";
  let description = [{
    This pass runs the transform dialect interpreter and applies the named
    sequence transformation specified by lowering configs annotated on
    operations.
  }];
}

def LowerUKernelOpsToCallsPass :
    Pass<"iree-codegen-lower-ukernel-ops-to-calls", "ModuleOp"> {
  let summary = "Lower micro-kernel wrapper ops into function calls";
}

def LowerBitcodeUKernelsPass :
    Pass<"iree-codegen-lower-bitcode-ukernels", ""> {
  let summary = "Lowers ops with ukernel descriptors to ukernel_generic";
  let dependentDialects = [
    "iree_compiler::IREE::Codegen::IREECodegenDialect"
  ];
}

def LowerMemrefUKernelsPass :
    Pass<"iree-codegen-lower-memref-ukernels", ""> {
  let summary = "Lowers ops with ukernel descriptors and memref operands";
  let dependentDialects = [
    "memref::MemRefDialect"
  ];
}

def LowerTensorUKernelsPass :
    Pass<"iree-codegen-lower-tensor-ukernels", ""> {
  let summary = "Lowers ops with ukernel descriptors and tensor operands";
  let dependentDialects = [
    "tensor::TensorDialect"
  ];
}

def MaterializeHostEncodingPass :
    Pass<"iree-codegen-materialize-host-encoding", "mlir::ModuleOp"> {
  let summary = "Materialize the encoding for tensor as specified by the backend.";
}

def MaterializeDeviceEncodingPass :
    InterfacePass<"iree-codegen-materialize-device-encoding", "mlir::FunctionOpInterface"> {
  let summary = "Materialize the encoding for tensor as specified by the backend.";
  let options = [
    Option<"testGPUEncodingResolver", "test-gpu-encoding-resolver", "detail::TestingResolverKind",
           /*default=*/"detail::TestingResolverKind::kNone",
           "Flag used for lit-testing GPU target only. Not for general usage",
           [{llvm::cl::values(
             clEnumValN(detail::TestingResolverKind::kGPUDataTiling, "gpu_data_tiling",
                        "Use iree_gpu.gpu_encoding_resolver<>."),
             clEnumValN(detail::TestingResolverKind::kGPUPadding, "gpu_padding",
                        "Use iree_gpu.gpu_padding_resolver<>."),
             clEnumValN(detail::TestingResolverKind::kNone, "none",
                        "Ignore testing resolvers and fall back to identity resolver.")
      )}]>,

  ];
}

// TODO(hanchung): Remove the pass after we deprecate MaterializeHomogeneousEncodingsPass.
def MaterializeEncodingIntoNopPass :
    InterfacePass<"iree-codegen-materialize-encoding-into-nop", "mlir::FunctionOpInterface"> {
  let summary = "Drop the encodings from tensor types with encodings.";
}

def MaterializeVectorTileSizesPass :
    InterfacePass<"iree-codegen-materialize-vector-tile-sizes",
                  "mlir::FunctionOpInterface"> {
  let summary = "Propagate vector tile sizes and materialize as attribute";
  let description = [{
    Propagate vector tile sizes from to_layout anchors and materialize them as
    discardable attributes on compute ops.
  }];
}

def MaterializeTuningSpecsPass : Pass<"iree-codegen-materialize-tuning-specs", "ModuleOp"> {
  let summary =
      "Load tuning spec transform dialect libraries and encode them in the module";
  let description = [{
    Links all available tuning spec transform dialect modules into a single
    tuning spec. Next, serializes this tuning spec to bytecode and attaches it
    as a module attribute. We do this so that the full tuning spec is always
    encoded in the program IR and can be checked with `--mlir-print-ir-after-all`
    (or equivalent). The alternative would be to add the tuning spec as a
    submodule in the compiled program, but this may result in the tuning spec
    being inadvertently visited by other passes that attempt to `walk` the outer
    module. Serialization makes the tuning specs opaque and prevents it from
    happening.

    This attribute is expected to be short-lived and removed by
    `iree-codegen-materialize-user-configs`.
  }];
  let options = [
    Option<"tuningSpecPath", "tuning-spec-path", "std::string",
           /*default=*/"\"\"",
           "Path to a module containing a tuning spec (transform dialect library). "
           "Accepts both MLIR text (.mlir) and bytecode (.mlirbc) formats.">,
  ];
}

def MaterializeUserConfigsPass : Pass<"iree-codegen-materialize-user-configs", "ModuleOp"> {
  let summary = "Sets the lowering configs and translation info from user configs";
  let dependentDialects = [
      "transform::TransformDialect"
  ];
}

def MaterializeVectorMaskingPass :
    InterfacePass<"iree-codegen-materialize-vector-masking", "mlir::FunctionOpInterface"> {
  let summary = "Materialize vector masking by unwrapping and decomposing.";
  let description = [{
    Materialize vector masking through two main transformations:
    - Unwrap `vector.mask { vector.X }` patterns and pad the `vector.X` operands
      with the corresponding identity values instead.
    - Decompose `vector.create_mask` and `vector.constant_mask` operations into
      a combination of `vector.step` and comparison with the mask bounds.
    This materializes masking for downstream passes by eliminating the masking operation.
  }];
  let dependentDialects = [
    "arith::ArithDialect"
  ];
  let options = [
    Option<"decomposeMasks", "decompose-masks", "bool",
           /*default=*/"true",
           "Decompose vector.create_mask and vector.constant_mask operations.">,
  ];
}

def MemrefCopyToLinalgPass :
    InterfacePass<"iree-codegen-memrefcopy-to-linalg", "mlir::FunctionOpInterface"> {
  let summary = "Convert memref.copy to linalg op";
}

def NormalizeLoopBoundsPass :
    Pass<"iree-codegen-normalize-loop-bounds", ""> {
  let summary = "Normalize the loop bounds of `scf.for` and `scf.forall`";
  let description = [{
    Normalizes the iteration range of `scf.for` and `scf.forall` loops to
    [0, ub) += 1.
  }];
  let options = [
    Option<"normalizeFor", "normalize-for", "bool", "true",
           "Enable normalization for `scf.for` loops">,
    Option<"normalizeForall", "normalize-forall", "bool", "true",
           "Enable normalization for `scf.forall` loops">,
  ];
  let dependentDialects = [
      "affine::AffineDialect",
      "arith::ArithDialect"
  ];
}

def OptimizeVectorTransferPass :
    InterfacePass<"iree-codegen-optimize-vector-transfer", "mlir::FunctionOpInterface"> {
  let summary =
      "Run optimization transformations on vector transfer operations";
  let options = [
    Option<"flatten", "flatten", "bool", "false",
           "Flatten the vector type of vector transfers where possible (contiguous row-major data).">,
    Option<"redundantHoisting", "redundant-hoisting", "bool", "true",
           "Enables use of redundant vector transfer hoisting.">,
  ];
  let dependentDialects = [
      "memref::MemRefDialect"
  ];
}

def PadDynamicAllocPass :
    InterfacePass<"iree-codegen-pad-dynamic-alloc", "mlir::FunctionOpInterface"> {
  let summary = "Pass to pad dynamic alloc into static one.";
}

def PatchFuncOpsPass : Pass<"iree-codegen-debug-patch-func-ops", ""> {
  let summary = "A debugging pass for patching func ops with external func ops";
  let description = [{
    Pass to replace func ops if they matches the provided func op names. It is
    useful when you know what the intermediate IR is, since you can patch the
    func op without modifying any transformation code.

    If the pass is not run at ModuleOp scope, it will track the parent chain to
    find the first ModuleOp and apply patches.

    NOTE: This is for debugging purpose. You should not rely on the pass in
          default pipelines.
  }];
}

def MathTransformPass :
    Pass<"iree-codegen-math-transform", ""> {
  let summary = "Apply math ops transformations: approximations, rewrites to other math ops, operand casts.";
  let dependentDialects = [
    "mlir::scf::SCFDialect",
    "mlir::arith::ArithDialect",
    "mlir::vector::VectorDialect"
  ];
}

def PropagateConstantOffsetsPass :
    InterfacePass<"iree-codegen-propagate-constant-offsets", "mlir::FunctionOpInterface"> {
  let summary = "Pass to push constant offsets towards loads/stores";
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect"
  ];
}

def PropagateDispatchSizeBoundsPass :
    InterfacePass<"iree-codegen-propagate-dispatch-size-bounds", "mlir::FunctionOpInterface"> {
  let summary = "Pass to annotate workitem and workgroup IDs with known bounds";
  let dependentDialects = ["::mlir::arith::ArithDialect"];
}

def PropagateReshapesByExpansionPass :
    Pass<"iree-codegen-propagate-reshapes-by-expansion", ""> {
  let summary = "Propagates reshaping operations by expansion.";
  let description = [{
    Pass to propagate reshapes by expansion through all ops without explicit
    lowering configurations.
  }];
}

def ReinsertSwizzleHintsPass :
    InterfacePass<"iree-codegen-reinsert-swizzle-hints", "mlir::FunctionOpInterface"> {
  let summary = "Re-inserts swizzle_hint ops from alloc attributes at vector.load/store sites";
  let dependentDialects = [
    "IREE::Codegen::IREECodegenDialect",
    "memref::MemRefDialect",
  ];
}

def RematerializeParallelOpsPass :
    InterfacePass<"iree-codegen-rematerialize-parallel-ops", "mlir::FunctionOpInterface"> {
  let summary = "Pass to rematerialize and merge parallel ops into consumers.";
}

def RemoveIndexHintsPass :
    InterfacePass<"iree-codegen-remove-index-hints", "mlir::FunctionOpInterface"> {
  let summary = "Remove iree_codegen.index_hint operations";
  let description = [{
    This pass removes all iree_codegen.index_hint operations by replacing
    them with their input values (pass-through semantics).

    Index hints are used to convey optimization information to downstream
    passes and should be cleaned up once that information has been consumed.
  }];
  let dependentDialects = [
    "IREE::Codegen::IREECodegenDialect"
  ];
}

def RemoveSingleIterationLoopPass :
    InterfacePass<"iree-codegen-remove-single-iteration-loop", "mlir::FunctionOpInterface"> {
  let summary = "Remove distributed loop with single iteration.";
}

def ResolveSwizzleHintsPass :
    InterfacePass<"iree-codegen-resolve-swizzle-hints", "mlir::FunctionOpInterface"> {
  let summary = "Resolves iree_codegen.swizzle_hint ops";
  let dependentDialects = [
    "affine::AffineDialect",
    "arith::ArithDialect",
  ];
}

def SpecializeExportsPass :
    Pass<"iree-codegen-specialize-exports", "IREE::HAL::ExecutableVariantOp">{
   let summary = "Specializes exported functions based on annotated ranges";
}

def StripCompilationInfoPass :
    Pass<"iree-codegen-strip-compilation-info", "">{
   let summary = "Remove all the the lowering configuration and translation info attributes.";
}

// TODO: Replace with upstream: https://github.com/iree-org/iree/issues/18759
def IREELoopInvariantCodeMotionPass :
  Pass<"iree-loop-invariant-code-motion", ""> {
  let summary = "Performs LICM on loops guaranteed to have >= 1 trip";
  let description = [{
    This is a mirror of the upstream LICM pass that restricts to loops that are
    guaranteed to have at least one trip. This currently only supports loops
    that expose a lower and upper bound as the generic loop-like interface does
    not expose a way to query for trip count.

    Additionally code motion of `scf.forall` ops with mappings is always unsafe
    and is explicitly disabled.
  }];
}

def SplitFullPartialTransferPass :
    InterfacePass<"iree-codegen-split-full-partial-transfer", "mlir::FunctionOpInterface"> {
  let summary =
      "Split a vector.transfer operation into an in-bounds (i.e., no "
      "out-of-bounds masking) fastpath and a slowpath.";
  let options = [
    Option<"splitVectorTransfersTo", "split-transfers", "std::string",
      /*default=*/"",
      [{Split vector transfers between slow (masked) and fast "
        "(unmasked) variants. Possible options are:\n"
          "\tnone [default]: keep unsplit vector.transfer and pay the price\n"
          "\tlinalg-copy: use memref.copy for the slow path\n"
          "\tvector-transfers: use extra small unmasked vector.transfers for"
          " the slow path\n}]>,
  ];
}

def TensorToVectorVectorizePadPass :
    InterfacePass<"iree-codegen-vectorize-tensor-pad", "mlir::FunctionOpInterface"> {
  let summary = "Vectorize a very specific form of tensor.pad with "
                "control flows";
}

def TestExecutablePreprocessingPass :
    Pass<"iree-codegen-test-executable-preprocessing", ""> {
  let summary = "Tests iree-hal-preprocess-executables-with behavior.";
}

def TestMaterializeSMTConstraintAssignmentsPass :
    Pass<"iree-codegen-test-materialize-smt-constraint-assignments", ""> {
  let summary = "Test materializing a constraints op knob assignment.";
}

def TestPartitionableLoopsInterfacePass :
    Pass<"iree-codegen-test-partitionable-loops-interface", ""> {
  let summary = "Test the PartitionableLoopsInterface";
}

def TestVectorLayoutAnalysisPass : InterfacePass<"iree-codegen-test-vector-layout-analysis", "mlir::FunctionOpInterface"> {
  let summary = "Test the vector layout analysis.";
  let description = [{
    Run VectorLayoutAnalysis on the root operation. The analysis emits remarks
    for the layout for each SSA value inferred on it's owning operation.
  }];
}

def TileAndDistributeToWorkgroupsUsingForallOpPass :
    InterfacePass<"iree-codegen-tile-and-distribute-to-workgroups-using-forall-op",
                  "mlir::FunctionOpInterface"> {
  let summary = "Tile and distribute operation to workgroups (using scf.forall op)";
  let dependentDialects = [
    "affine::AffineDialect",
    "IREE::Codegen::IREECodegenDialect",
    "IREE::LinalgExt::IREELinalgExtDialect",
    "scf::SCFDialect",
    "tensor::TensorDialect",
  ];
  let options = [
    Option<"transposeWorkgroup", "transpose-workgroup", "bool", /*default=*/"false",
           "Swaps the workgroup mapping attribute x and y."
            "Only swaps when the loop bounds are static.">,
  ];
}

def TileLargeTensorsPass :
    InterfacePass<"iree-codegen-tile-large-tensors", "mlir::FunctionOpInterface"> {
  let summary = "Greedily tiles all linalg ops that are beyond a certain size";
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::affine::AffineDialect",
    "::mlir::scf::SCFDialect",
  ];
  let options = [
    Option<"maxVectorSize", "max-vector-size", "int64_t",
           /*default=*/"64",
           "Maximum static size to tile to (i.e. all remaining ops will be smaller)">,
  ];
}

def TransformDialectInterpreterPass :
    Pass<"iree-transform-dialect-interpreter"> {
  let summary = "Pass to apply transform dialect operations.";
  let description = [{
    This pass runs the transform dialect interpreter and applies the named
    sequence transformation specified by the provided name (defaults to
    `TransformDialect::kTransformEntryPointSymbolName` (i.e. `__transform_main`)).
  }];
  let options = [
    Option<"entryPoint", "entry-point", "std::string",
           /*default=*/"::mlir::transform::TransformDialect::kTransformEntryPointSymbolName.str()",
           "Entry point of the pass pipeline.">,
    Option<"libraryFileName", "library-file-name", "std::string",
           /*default=*/[{""}],
           "File path to load a library of transform dialect strategies from.">,
  ];
}

def TypePropagationPass :
    InterfacePass<"iree-codegen-type-propagation", "mlir::FunctionOpInterface"> {
  let summary = "Propagate the type of tensor to avoid load/stores of illegal bit widths";
}

def UnrollAnnotatedLoopsPass :
    InterfacePass<"iree-codegen-unroll-annotated-loops", "mlir::FunctionOpInterface"> {
  let summary = "Unrolls all scf.for loops marked with `unroll_loop`";
}

def VectorizeMemrefCopyPass :
    Pass<"iree-codegen-vectorize-memref-copy", ""> {
  let summary = "Vectorizes memref copy operations.";
}

def VectorTransferLoweringPass :
    InterfacePass<"iree-codegen-vector-transfer-lowering", "mlir::FunctionOpInterface"> {
  let summary = "Pass to lower transfer ops to simpler ops like `vector.load`, `vector.store`, `vector.broadcast`, and a set of scf ops.";
  let options = [
    Option<"enableScalableLowerings", "enable-scalable-lowerings", "bool",
      /*default=*/"false",
      "Enables scalable vector specific transfer lowerings">,
    Option<"preserveSubByteMasks", "preserve-sub-byte-masks", "bool",
      /*default=*/"false",
      "Keeps vector.create_mask in functions with packed sub-byte memrefs, "
      "so narrow-type emulation can compress the masks">,
  ];
}

def VerifyWorkgroupDistributionPass :
    InterfacePass<"iree-codegen-verify-workgroup-distribution", "mlir::FunctionOpInterface"> {
  let summary = "Pass to verify proper distribution to workgroups.";
  let description = [{
    Pass to verify that all writes to global memory are explicitly mapped to
    workgroups. This means that in cases where we use loops (scf.forall) to
    manage distribution to workgroups, we require that all ops with write
    side effects are contained within a workgroup distributed loop.
  }];
}

def InsertSMTConstraintsPass :
    InterfacePass<"iree-codegen-insert-smt-constraints", "mlir::FunctionOpInterface"> {
  let summary = "Insert SMT constraints for root ops via pipeline attribute interface";
  let description = [{
    Collects root ops (those with `root_op` attr) and calls the
    PipelineAttrInterface::emitConstraints on each available pipeline attribute.
    The interface implementation handles supported pipelines and creates
    complete ConstraintsOps with knobs, common constraints (static dim
    values, util.assume.int bounds), and pipeline-specific constraints.
  }];
  let dependentDialects = [
    "IREE::Codegen::IREECodegenDialect",
    "mlir::smt::SMTDialect",
    "mlir::arith::ArithDialect"
  ];
}

def VerifySMTConstraintsPass :
    InterfacePass<"iree-codegen-verify-smt-constraints", "mlir::FunctionOpInterface"> {
  let summary = "Verify SMT constraints against chosen lowering configs";
  let description = [{
    After strategy selection, evaluates iree_codegen.smt.constraints ops
    by substituting concrete knob values from the lowering config into the
    constraint region and reporting violations as errors. Assertions
    involving unresolved knob values are silently skipped.
    Always erases all constraints ops afterward.
  }];
  let dependentDialects = [
    "IREE::Codegen::IREECodegenDialect",
    "mlir::smt::SMTDialect"
  ];
}

#endif // IREE_CODEGEN_COMMON_PASSES
