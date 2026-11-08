// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_CODEGEN_DIALECT_CPU_IREECPUATTRS
#define IREE_COMPILER_CODEGEN_DIALECT_CPU_IREECPUATTRS

include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUDialect.td"
include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUEnums.td"
include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// MMA intrinsic
//===----------------------------------------------------------------------===//

def IREECPU_MMAIntrinsicAttr
    : EnumAttr<IREECPU_Dialect, IREECPU_MMAIntrinsic, "mma_intrinsic">;

//===----------------------------------------------------------------------===//
// InnerTiledSemantics (for use with iree_codegen.inner_tiled)
//===----------------------------------------------------------------------===//

def IREECPU_InnerTiledSemanticsAttr
    : AttrDef<
          IREECPU_Dialect, "InnerTiledSemantics",
          [DeclareAttrInterfaceMethods<
              IREECodegen_InnerTiledSemanticsAttrInterface, ["getTileTypes",
                                                             "getOpaque"]>]> {
  let mnemonic = "mma_semantics";
  let cppNamespace = "::mlir::iree_compiler::IREE::CPU";

  let description = [{
    Attribute describing aspects of inner-tiled MMA semantics that are
    orthogonal to the data_tiled_mma_layout kind. On CPU, tiles are always
    undistributed (no thread distribution) and always expanded (opaque = false),
    so there is currently no parameter here, making this temporarily a unit
    attribute, but this could evolve in the future to look more like
    IREEGPU_InnerTiledSemanticsAttr.
  }];

  let parameters = (ins);

  let assemblyFormat = "`<` `>`";
}

//===----------------------------------------------------------------------===//
// DataTiled MMA Attributes
//===----------------------------------------------------------------------===//
//
// CPU analogue of IREEGPU_DataTiledMMAAttr, for use with
// iree_codegen.inner_tiled. Like the GPU case, this wraps an intrinsic-enum and
// some intrinsics_{m,n,k} unrolling factor. Unlike the GPU case, there is no
// thread-distribution, no concept of subgroups and no interleaving of
// intrinsics' layout.
//
// Some GPU-specific methods in IREECodegen_InnerTileDescAttrInterface are left
// here but are unused.
//

def IREECPU_DataTiledMMAAttr
    : AttrDef<
          IREECPU_Dialect, "DataTiledMMA",
          [DeclareAttrInterfaceMethods<
              IREECodegen_InnerTileDescAttrInterface,
              ["getExpectedNumInputs", "getExpectedNumOutputs",
               "verifyIndexingMaps", "getUndistributedTileTypes",
               "getDistributedTileTypes", "getUndistributedTileDimExpansion",
               "populateOperandOffsetsSizesStrides",
               "getDistributionMappingKind", "getDistributionWorkerCount",
               "buildUnderlyingOperations",
]>]> {
  let mnemonic = "data_tiled_mma_layout";
  let cppNamespace = "::mlir::iree_compiler::IREE::CPU";

  let description = [{
    CPU analogue of IREEGPU_DataTiledMMAAttr, for use with
    iree_codegen.inner_tiled. Like the GPU case, this wraps an intrinsic-enum and
    some intrinsics_{m,n,k} unrolling factor. Unlike the GPU case, there is no
    thread-distribution, no concept of subgroups and no interleaving of
    intrinsics' layout.

    Each non-square hardware MMA appears as two `MMAIntrinsic` enum values —
    one per orientation (e.g. `MMA_X86_AVX512_1x16x1_F32_F32` and its
    M↔N-swapped sibling `MMA_X86_AVX512_16x1x1_F32_F32`). The cost model
    treats them as distinct candidates and picks whichever fits the matmul
    shape better.

    For most `intrinsic` values the (LHS, RHS, ACC) element types are baked
    into the enum and `lhs_type` / `rhs_type` / `acc_type` are unused. The
    one exception is `MMA_GENERIC_SCALAR_1x1x1`: it is a type-polymorphic
    fallback used when no element-type-specific intrinsic matches the
    target, and it carries its element types in those three optional
    parameters instead. This deliberately breaks the otherwise-strong
    invariant that an `MMAIntrinsic` enum value pins down a specific element
    type triple, in exchange for not having to add one enum value per
    supported (LHS, RHS, ACC) combination.

    Some GPU-specific methods in IREECodegen_InnerTileDescAttrInterface are left
    here but are unused.
  }];

  let assemblyFormat = "`<` struct(params) `>`";

  let parameters =
      (ins EnumParameter<IREECPU_MMAIntrinsic>:$intrinsic,
          DefaultValuedParameter<
              "int64_t", "1",
              "Intrinsic count along the M dimension.">:$intrinsics_m,
          DefaultValuedParameter<
              "int64_t", "1",
              "Intrinsic count along the N dimension.">:$intrinsics_n,
          DefaultValuedParameter<
              "int64_t", "1",
              "Intrinsic count along the K dimension.">:$intrinsics_k,
          DefaultValuedParameter<
              "::mlir::Type", "::mlir::Type()",
              "LHS element type, used only by type-polymorphic intrinsics "
              "such as MMA_GENERIC_SCALAR_1x1x1.">:$lhs_type,
          DefaultValuedParameter<
              "::mlir::Type", "::mlir::Type()",
              "RHS element type, used only by type-polymorphic intrinsics "
              "such as MMA_GENERIC_SCALAR_1x1x1.">:$rhs_type,
          DefaultValuedParameter<
              "::mlir::Type", "::mlir::Type()",
              "ACC element type, used only by type-polymorphic intrinsics "
              "such as MMA_GENERIC_SCALAR_1x1x1.">:$acc_type,
          DefaultValuedParameter<
              "int64_t", "0",
              "Vector register length in bits, for intrinsics whose tile "
              "shape and register budget are a function of an "
              "implementation-defined vector length (RISC-V V).">:$vlen);

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// UKernelProvider attribute
//===----------------------------------------------------------------------===//

def IREECPU_UKernelProviderAttr  :
    AttrDef<IREECPU_Dialect, "UKernelProvider", [
    DeclareAttrInterfaceMethods<IREECodegen_UKernelProviderInterface, [
        "createAndReplaceWithUkernelOp"
      ]>
    ]> {
  let mnemonic = "ukernel_provider";
  let summary = [{
    Provides built-in C-bitcode ukernel implementations for the LLVMCPU
    target backend.
  }];
  let description = [{
    Implements the `UKernelProviderInterface` for the LLVMCPU target.
    `createAndReplaceWithUkernelOp` rewrites an `iree_codegen.inner_tiled` op
    carrying an `iree_cpu.data_tiled_mma_layout` and an
    `iree_codegen.ukernel = "<name>"` descriptor into an
    `iree_codegen.ukernel.generic` call, and attaches the matching ukernel
    bitcode as a `hal.executable_object` on the dispatch's executable variant.

    Bitcode is resolved by name: first against any `hal.executable.objects`
    already attached above the op (so user-supplied bitcode wins), then
    against ukernels embedded into `iree-compile` at LLVMCPU plugin init.
  }];
  let parameters = (ins);
  let assemblyFormat = [{}];
}

//===----------------------------------------------------------------------===//
// CPU Pipeline Attribute
//===----------------------------------------------------------------------===//

def IREECPU_PipelineAttr : AttrDef<IREECPU_Dialect, "Pipeline", [
    DeclareAttrInterfaceMethods<IREECodegen_PipelineAttrInterface>]> {
  let mnemonic = "pipeline";
  let summary = "CPU lowering pipeline identifier.";
  let description = [{
    Identifies a CPU lowering pipeline. Implements PipelineAttrInterface
    by delegating to a builder callback registered via
    registerCPUPipelineBuilder(). The builder must handle all
    LoweringPipeline enum values.
  }];
  let parameters = (ins
    EnumParameter<IREECPU_LoweringPipeline>:$value
  );
  let assemblyFormat = "`<` $value `>`";
}

//===----------------------------------------------------------------------===//
// CPU Specific Lowering Config Attributes
//===----------------------------------------------------------------------===//

def IREECPU_LoweringConfigAttr :
    AttrDef<IREECPU_Dialect, "LoweringConfig", [
      DeclareAttrInterfaceMethods<IREECodegen_LoweringConfigAttrInterface, [
        "getWorkgroupTileSizes",
        "getWorkgroupInterchange",
        "getTilingLevelSizes",
        "hasTilingLevel",
        "hasWorkgroupTilingLevel",
        "getNumTilingLevels",
        "getStaticTilingLevelSizes",
        "getTilingLevelAttr",
        "getVectorSizes",
        "getVectorScalableFlags",
      ]>
    ]> {
  let mnemonic = "lowering_config";
  let summary = [{Drive lowering of an operation for cpu compilation.}];
  let description = [{
    CPU specific implementation of a lowering config. This carries just a
    dictionary attribute to store any relevant fields. This is the simplest
    form of a lowering config, offering flexibility at the cost of structure.

    For some key entries, e.g., distribution, etc., they must be
    IREE::Codegen::LoweringConfigTilingLevelAttr, which is a list of tile sizes
    with optional scalable representation like vector types. E.g.,

      #iree_cpu.lowering_config<
        distribution = [128, 128, 0],
        cache_parallel = [64, 64, 0],
        cache_reduction = [0, 0, 16],
        vector_common_parallel = [[4], [4], 0],
        vector_reduction = [0, 0, [4]],
        vector_inner_parallel = [0, 0, 0]
      >

    For more details, see the implementation in IREECPUAttrs.cpp.

    Note that it is undefined if more than one of vector tiling levels set a
    value on a dimension. They are expected to be disjoint. It is not enforced
    in the verifier, because we want to keep the flexibility when something is
    wrong in a lowering config. E.g., some transformations still work even if
    they are not disjoint.
  }];
  let parameters = (ins
    AttrParameter<"DictionaryAttr",
        "The configured fields, including tiling levels.">:$config
  );
  let builders = [
    AttrBuilder<(ins "llvm::SmallVector<mlir::NamedAttribute>":$items)>,
  ];
  let extraClassDeclaration = [{
    /// Returns the attribute that indicates the tiling sizes.
    static Attribute getTilingLevelAttr(MLIRContext *ctx,
                                   ArrayRef<int64_t> tileSizes);
    static Attribute getTilingLevelAttr(MLIRContext *ctx,
                                   ArrayRef<int64_t> tileSizes,
                                   ArrayRef<bool> scalableFlags);

    /// Returns a vector that contains all the tiling information in the config.
    SmallVector<LoweringConfigLevelInfo> getAvailableTilingInfo();
  }];
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def IREECPU_InnerTileAlignmentsAttr :
    AttrDef<IREECPU_Dialect, "InnerTileAlignments"> {
  let mnemonic = "inner_tile_alignments";
  let summary = [{Per-tiling-level inner-tile alignment hints for pack/unpack ops.}];
  let description = [{
    A discardable hint attached to a scalable `linalg.pack`/`linalg.unpack`
    during tile-size selection, recording, per tiling level, the
    `mlir::InnerTileAlignment` (`Unknown`, `Multiple` or `Equal`) of each
    iteration-domain dimension.
  }];
  let parameters = (ins
    AttrParameter<"DictionaryAttr",
        "Maps a tiling-level name to its per-dim InnerTileAlignment array.">:$alignments
  );
  let extraClassDeclaration = [{
    /// Builds a hint from per-tiling-level `InnerTileAlignment` values and attaches
    ///  it to `op` under the attribute's mnemonic, overwriting any existing one.
    static void setOnOp(
        ::mlir::Operation *op,
        ::llvm::ArrayRef<
            ::std::pair<TilingLevel, ::llvm::SmallVector<int64_t>>> perLevel);

    /// Returns the hint attached to `op`, or a null attribute if it has none.
    static InnerTileAlignmentsAttr getFromOp(::mlir::Operation *op);
  }];
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// Encoding Resolvers.
//===----------------------------------------------------------------------===//

def IREECPU_CPUEncodingResolverAttr :
    AttrDef<IREECPU_Dialect, "CPUEncodingResolver"> {
  let mnemonic = "cpu_encoding_resolver";
  let summary = [{The encoding layout attribute for CPU backends.}];
  let description = [{
    This attribute can implement any layout interface methods for encoding
    serialization and or materialization, e.g., Encoding::LayoutMaterializerAttr,
    Codegen::PackedLayoutMaterializerAttr, etc. They are implemented through external model
    mechanism See the implementation in compiler/Codegen/ExternalInterfaces/*.
  }];

  let assemblyFormat = "`<` struct(params) `>`";

  let parameters = (ins
    OptionalParameter<"DictionaryAttr", "Executable target configuration. It is "
    "expected to be used in a pass scope, but not the final IR output.">:$configuration
  );
}

def IREECPU_VMVXEncodingResolverAttr :
    AttrDef<IREECPU_Dialect, "VMVXEncodingResolver"> {
  let mnemonic = "vmvx_encoding_resolver";
  let summary = [{The encoding layout attribute for VMVX backend.}];
  let description = [{
    This attribute can implement any layout interface methods for encoding
    serialization and or materialization, e.g., Encoding::LayoutMaterializerAttr,
    Codegen::PackedLayoutMaterializerAttr, etc. They are implemented through external model
    mechanism See the implementation in compiler/Codegen/ExternalInterfaces/*.
  }];

  let assemblyFormat = "`<` struct(params) `>`";

  let parameters = (ins
    OptionalParameter<"DictionaryAttr", "Executable target configuration. It is "
    "expected to be used in a pass scope, but not the final IR output.">:$configuration
  );
}

#endif // IREE_COMPILER_CODEGEN_DIALECT_CPU_IREECPUATTRS
