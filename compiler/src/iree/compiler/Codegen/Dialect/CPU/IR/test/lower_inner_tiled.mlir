// RUN: iree-opt %s -iree-transform-dialect-interpreter -iree-transform-dialect-drop-schedule --split-input-file | FileCheck %s

// AVX-512 1×16×1 f32 → f32 with intrinsics_m=1, intrinsics_n=1, intrinsics_k=1.
// Exercises the FMA shape (no widening) on the simplest singly-unrolled case.

#contraction_accesses = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_avx512_1x16x1_f32(
    %lhs: vector<1x1xf32>, %rhs: vector<16x1xf32>, %acc: vector<1x16xf32>)
    -> vector<1x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512_1x16x1_F32_F32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf32>, vector<16x1xf32> into vector<1x16xf32>
  return %0 : vector<1x16xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_avx512_1x16x1_f32
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//       CHECK:   %[[BCST:.+]] = vector.broadcast %[[SCALAR]] : f32 to vector<16xf32>
//       CHECK:   llvm.call_intrinsic "llvm.fma.v16f32"(%{{.+}}, %[[BCST]], %{{.+}}) : (vector<16xf32>, vector<16xf32>, vector<16xf32>) -> vector<16xf32>

// -----

// AVX-512 1×16×1 f16 → f32 (CASTF32). Exercises the FMA shape with arith.extf
// widening (f16 → f32) on lhs/rhs after the broadcast, before the FMA call.

#contraction_accesses = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_avx512_1x16x1_f16_castf32(
    %lhs: vector<1x1xf16>, %rhs: vector<16x1xf16>, %acc: vector<1x16xf32>)
    -> vector<1x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512_1x16x1_F32_F16_CASTF32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<16x1xf16> into vector<1x16xf32>
  return %0 : vector<1x16xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_avx512_1x16x1_f16_castf32
//       CHECK:   arith.extf {{.*}} : vector<1xf16> to vector<1xf32>
//       CHECK:   arith.extf {{.*}} : vector<16xf16> to vector<16xf32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : f32 from vector<1xf32>
//       CHECK:   %[[BCST:.+]] = vector.broadcast %[[SCALAR]] : f32 to vector<16xf32>
//       CHECK:   llvm.call_intrinsic "llvm.fma.v16f32"({{.*}}) : (vector<16xf32>, vector<16xf32>, vector<16xf32>) -> vector<16xf32>

// -----

// AVX-512 (non-VNNI) 1×16×2 i8 → i32 via i16 (CASTI16). Exercises the
// DotNonAccumulating shape: arith.extsi widens i8→i16, `pmaddw.d.512`
// returns a partial dot, and the lowering finishes with arith.addi to fold
// into the accumulator.

#contraction_accesses = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_avx512_1x16x2_i8_casti16(
    %lhs: vector<1x2xi8>, %rhs: vector<16x2xi8>, %acc: vector<1x16xi32>)
    -> vector<1x16xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512_1x16x2_I32_I8_CASTI16>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x2xi8>, vector<16x2xi8> into vector<1x16xi32>
  return %0 : vector<1x16xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_avx512_1x16x2_i8_casti16
//       CHECK:   arith.extsi {{.*}} : vector<2xi8> to vector<2xi16>
//       CHECK:   arith.extsi {{.*}} : vector<32xi8> to vector<32xi16>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : i32 from vector<1xi32>
//       CHECK:   %[[BCST:.+]] = vector.broadcast %[[SCALAR]] : i32 to vector<16xi32>
//       CHECK:   vector.bitcast %[[BCST]] : vector<16xi32> to vector<32xi16>
//       CHECK:   %[[DOT:.+]] = llvm.call_intrinsic "llvm.x86.avx512.pmaddw.d.512"({{.*}}) : (vector<32xi16>, vector<32xi16>) -> vector<16xi32>
//       CHECK:   arith.addi {{.*}}, %[[DOT]] : vector<16xi32>

// -----

// The MMA_GENERIC_SCALAR_1x1x1_REG* family is type-polymorphic and 1×1×1;
// after applying `intrinsics_m` / `intrinsics_n` / `intrinsics_k`, the
// operand tiles are row-major (M, K) / (N, K) / (M, N) — exactly the shape
// `linalg.mmt4d` vectorizes to. So these lower directly to a single
// `vector.contract` over the unrolled tile, bypassing the swizzle-
// distribute machinery the other (architecture-specific) intrinsics use.
// Mixed-precision element types (e.g. bf16 inputs, f32 accumulator) are
// handled by an explicit `arith.extf` widen of LHS/RHS to ACC's element
// type before the contract; a homogeneous integer case lowers analogously
// through `arith.extsi`. The `_REG*` budget suffix is a property of the
// cost model — at lowering time all variants behave identically.

#contraction_accesses_g = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_generic_bf16_f32(
    %lhs: vector<8x1xbf16>, %rhs: vector<8x1xbf16>, %acc: vector<8x8xf32>)
    -> vector<8x8xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_g,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_GENERIC_SCALAR_1x1x1_REG8, intrinsics_m = 8, intrinsics_n = 8, lhs_type = bf16, rhs_type = bf16, acc_type = f32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<8x1xbf16>, vector<8x1xbf16> into vector<8x8xf32>
  return %0 : vector<8x8xf32>
}

func.func @lower_generic_i32_i8(
    %lhs: vector<4x1xi8>, %rhs: vector<4x1xi8>, %acc: vector<4x4xi32>)
    -> vector<4x4xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_g,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_GENERIC_SCALAR_1x1x1_REG8, intrinsics_m = 4, intrinsics_n = 4, lhs_type = i8, rhs_type = i8, acc_type = i32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<4x1xi8>, vector<4x1xi8> into vector<4x4xi32>
  return %0 : vector<4x4xi32>
}

// Same shape as above but with unsigned LHS/RHS — widening to acc must
// use `arith.extui`, not `arith.extsi`. Storage stays signless (the inner
// tile types come from `getABCElementTypes`, which strips signedness);
// the unsigned annotation lives on the attr's `lhs_type` / `rhs_type`.
// Acc stays signed.
func.func @lower_generic_i32_ui8(
    %lhs: vector<4x1xi8>, %rhs: vector<4x1xi8>, %acc: vector<4x4xi32>)
    -> vector<4x4xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_g,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_GENERIC_SCALAR_1x1x1_REG8, intrinsics_m = 4, intrinsics_n = 4, lhs_type = ui8, rhs_type = ui8, acc_type = i32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<4x1xi8>, vector<4x1xi8> into vector<4x4xi32>
  return %0 : vector<4x4xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_generic_bf16_f32
//       CHECK:   %[[LHS_F32:.+]] = arith.extf %{{.+}} : vector<8x1xbf16> to vector<8x1xf32>
//       CHECK:   %[[RHS_F32:.+]] = arith.extf %{{.+}} : vector<8x1xbf16> to vector<8x1xf32>
//       CHECK:   vector.contract
//  CHECK-SAME:     iterator_types = ["parallel", "parallel", "reduction"]
//  CHECK-SAME:     kind = #vector.kind<add>
//  CHECK-SAME:     %[[LHS_F32]], %[[RHS_F32]], %{{.+}} : vector<8x1xf32>, vector<8x1xf32> into vector<8x8xf32>

// CHECK-LABEL: func @lower_generic_i32_i8
//       CHECK:   %[[LHS_I32:.+]] = arith.extsi %{{.+}} : vector<4x1xi8> to vector<4x1xi32>
//       CHECK:   %[[RHS_I32:.+]] = arith.extsi %{{.+}} : vector<4x1xi8> to vector<4x1xi32>
//       CHECK:   vector.contract
//  CHECK-SAME:     iterator_types = ["parallel", "parallel", "reduction"]
//  CHECK-SAME:     kind = #vector.kind<add>
//  CHECK-SAME:     %[[LHS_I32]], %[[RHS_I32]], %{{.+}} : vector<4x1xi32>, vector<4x1xi32> into vector<4x4xi32>

// CHECK-LABEL: func @lower_generic_i32_ui8
//       CHECK:   %[[LHS_UI32:.+]] = arith.extui %{{.+}} : vector<4x1xi8> to vector<4x1xi32>
//       CHECK:   %[[RHS_UI32:.+]] = arith.extui %{{.+}} : vector<4x1xi8> to vector<4x1xi32>
//       CHECK:   vector.contract
//  CHECK-SAME:     %[[LHS_UI32]], %[[RHS_UI32]], %{{.+}} : vector<4x1xi32>, vector<4x1xi32> into vector<4x4xi32>

// -----

// Generic-scalar with `intrinsics_n = 1` (narrow N): the ACC operand
// arrives as rank-3 `vector<4x1x1xf32>` rather than the rank-2 `(M, N)`
// form `vector.contract` consumes. The non-unit M dim is at position 0,
// and the trailing two unit dims come from the swizzle's `Internal(1)`
// placeholders for the K-side and N-side of the 1×1×1 base intrinsic.
// The lowering must `shape_cast` the rank-3 operand into the rank-2
// `(M, N)` shape for the contract, then `shape_cast` the contract result
// back to the original rank-3 ACC type so the inner_tiled op's result
// type is preserved downstream.

#contraction_accesses_n = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_generic_narrow_n_f32(
    %lhs: vector<4x1xf32>, %rhs: vector<1x1xf32>, %acc: vector<4x1x1xf32>)
    -> vector<4x1x1xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_n,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_GENERIC_SCALAR_1x1x1_REG16, intrinsics_m = 4, lhs_type = f32, rhs_type = f32, acc_type = f32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<4x1xf32>, vector<1x1xf32> into vector<4x1x1xf32>
  return %0 : vector<4x1x1xf32>
}
module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_generic_narrow_n_f32
//       CHECK:   %[[ACC_2D:.+]] = vector.shape_cast %{{.+}} : vector<4x1x1xf32> to vector<4x1xf32>
//       CHECK:   %[[RES_2D:.+]] = vector.contract
//  CHECK-SAME:     %{{.+}}, %{{.+}}, %[[ACC_2D]] : vector<4x1xf32>, vector<1x1xf32> into vector<4x1xf32>
//       CHECK:   vector.shape_cast %[[RES_2D]] : vector<4x1xf32> to vector<4x1x1xf32>

// -----

// AVX-512 16×1×1 f32 (M↔N-swapped orientation of 1×16×1) with intrinsics_m=2,
// intrinsics_n=4. The narrow side is RHS, so broadcast widens RHS 1→16; FMA
// is LHS/RHS-symmetric so the call args don't swap.
//
// First test to exercise a non-identity ACC swizzle permutation. The
// swizzle's `expandShape` dims `[2, 16, 4, 1]` are reordered by the
// permutation `[0, 2, 1, 3]` (cross-intrinsic dims placed before internal
// dims), giving the distributed N-D shape `<2x4x16x1>`. The `inner_tiled`
// op uses a more-compact form with the trailing 1 dropped (`<2x4x16>` —
// matchable against the full shape by `matchTileTypes`' filter); the
// lowering shape_casts that into and out of the `<2x4x16x1>` form for
// the per-intrinsic distribute/reassemble.

#contraction_accesses_t = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_avx512_16x1x1_f32(
    %lhs: vector<2x16xf32>, %rhs: vector<4x1xf32>, %acc: vector<2x4x16xf32>)
    -> vector<2x4x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_t,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512_16x1x1_F32_F32, intrinsics_m = 2, intrinsics_n = 4>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<2x16xf32>, vector<4x1xf32> into vector<2x4x16xf32>
  return %0 : vector<2x4x16xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_avx512_16x1x1_f32
//       CHECK:   util.hoistable_conversion "shape_cast_to_intrinsic"
//       CHECK:     vector.shape_cast {{.*}} : vector<2x4x16xf32> to vector<2x4x16x1xf32>
//       CHECK:   vector.broadcast {{.*}} : f32 to vector<16xf32>
//       CHECK:   llvm.call_intrinsic "llvm.fma.v16f32"
//       CHECK:   util.hoistable_conversion "shape_cast_from_intrinsic"
//       CHECK:     vector.shape_cast {{.*}} : vector<2x4x16x1xf32> to vector<2x4x16xf32>

// -----

// vpdpbusd is asymmetric (first byte source unsigned, second signed). The
// natural variant lowers as `(acc, lhs, rhs)`; the swapped variant flips
// the args at the call so the unsigned operand still lands first.

#contraction_accesses_b = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_avx512vnni_1x16x4_vpdpbusd(
    %lhs: vector<1x4xi8>, %rhs: vector<16x4xi8>, %acc: vector<1x16xi32>)
    -> vector<1x16xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_b,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512VNNI_1x16x4_I32_UI8_I8>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x4xi8>, vector<16x4xi8> into vector<1x16xi32>
  return %0 : vector<1x16xi32>
}

func.func @lower_avx512vnni_16x1x4_vpdpbusd(
    %lhs: vector<16x4xi8>, %rhs: vector<1x4xi8>, %acc: vector<16x1xi32>)
    -> vector<16x1xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_b,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512VNNI_16x1x4_I32_I8_UI8>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<16x4xi8>, vector<1x4xi8> into vector<16x1xi32>
  return %0 : vector<16x1xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// Natural: LHS (ui8, narrow) is broadcast and routed into vpdpbusd's
// first (unsigned) byte-source slot.
// CHECK-LABEL: func @lower_avx512vnni_1x16x4_vpdpbusd(
//  CHECK-SAME:   %[[N_LHS:[a-zA-Z0-9]+]]: vector<1x4xi8>
//  CHECK-SAME:   %[[N_RHS:[a-zA-Z0-9]+]]: vector<16x4xi8>
//       CHECK:   %[[N_RHS_FLAT:.+]] = vector.shape_cast %[[N_RHS]] : vector<16x4xi8> to vector<64xi8>
//       CHECK:   %[[N_BCAST_I32:.+]] = vector.broadcast %{{.+}} : i32 to vector<16xi32>
//       CHECK:   %[[N_LHS_FLAT:.+]] = vector.bitcast %[[N_BCAST_I32]] : vector<16xi32> to vector<64xi8>
//       CHECK:   llvm.call_intrinsic "llvm.x86.avx512.vpdpbusd.512"(%{{.+}}, %[[N_LHS_FLAT]], %[[N_RHS_FLAT]])

// Swapped: RHS (ui8, narrow) is broadcast; the lowering swaps arg order at
// the call so the broadcast result still lands in vpdpbusd's first slot.
// CHECK-LABEL: func @lower_avx512vnni_16x1x4_vpdpbusd(
//  CHECK-SAME:   %[[S_LHS:[a-zA-Z0-9]+]]: vector<16x4xi8>
//  CHECK-SAME:   %[[S_RHS:[a-zA-Z0-9]+]]: vector<1x4xi8>
//       CHECK:   %[[S_LHS_FLAT:.+]] = vector.shape_cast %[[S_LHS]] : vector<16x4xi8> to vector<64xi8>
//       CHECK:   %[[S_BCAST_I32:.+]] = vector.broadcast %{{.+}} : i32 to vector<16xi32>
//       CHECK:   %[[S_RHS_FLAT:.+]] = vector.bitcast %[[S_BCAST_I32]] : vector<16xi32> to vector<64xi8>
//       CHECK:   llvm.call_intrinsic "llvm.x86.avx512.vpdpbusd.512"(%{{.+}}, %[[S_RHS_FLAT]], %[[S_LHS_FLAT]])

// -----

// AVX-512 VNNI 16×16×2 i8 → i32. Unlike the 1×16×2 / 16×1×2 CASTI16 variants
// (one row per intrinsic, with a per-row i8→i16 widen + broadcast), this
// processes whole 16×2 i8 panels: one `vpmovsxbw` widen per panel, 4 in-lane
// `vector.shuffle`s (→ `vpshufd`) fanning the LHS rows, 4 128-bit-block
// `vector.shuffle`s (→ `vbroadcasti32x4`) fanning the RHS columns, then 16
// `vpdpwssd` over the 4×4 grid. The ACC tile is the block-interleaved
// `vector<4x4x4x4xi32>` from `getIntrinsicSwizzle`.

#contraction_accesses_16x16 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_avx512vnni_16x16x2_i8(
    %lhs: vector<16x2xi8>, %rhs: vector<16x2xi8>, %acc: vector<4x4x4x4xi32>)
    -> vector<4x4x4x4xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_16x16,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512VNNI_16x16x2_I32_I8_CASTI16>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<16x2xi8>, vector<16x2xi8> into vector<4x4x4x4xi32>
  return %0 : vector<4x4x4x4xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_avx512vnni_16x16x2_i8
//       CHECK:   arith.extsi {{.*}} : vector<32xi8> to vector<32xi16>
//       CHECK:   arith.extsi {{.*}} : vector<32xi8> to vector<32xi16>
//   CHECK-DAG:   vector.shuffle %{{.+}} [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12]
//   CHECK-DAG:   vector.shuffle %{{.+}} [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
//       CHECK-COUNT-16:   llvm.call_intrinsic "llvm.x86.avx512.vpdpwssd.512"

// -----

// RISC-V VLEN=256 1×32×1 f32: scalar .vf, not splat.

#contraction_accesses_rvv = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_f32_vlen256(
    %lhs: vector<1x1xf32>, %rhs: vector<32x1xf32>, %acc: vector<1x32xf32>)
    -> vector<1x32xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F32, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf32>, vector<32x1xf32> into vector<1x32xf32>
  return %0 : vector<1x32xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_f32_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<32xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<[8]xf32>
//       CHECK:   vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>

// -----

// RISC-V VLEN=128: lane count tracks vlen/8.

#contraction_accesses_rvv128 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_f32_vlen128(
    %lhs: vector<1x1xf32>, %rhs: vector<16x1xf32>, %acc: vector<1x16xf32>)
    -> vector<1x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv128,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F32, vlen = 128>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf32>, vector<16x1xf32> into vector<1x16xf32>
  return %0 : vector<1x16xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_f32_vlen128
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<16xf32> into vector<[8]xf32>
//       CHECK:   vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<[8]xf32>
//       CHECK:   vector.scalable.insert {{.*}} : vector<16xf32> into vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<16xf32> from vector<[8]xf32>

// -----

// RISC-V VLEN=256 32×1×1 f32: scalar from unit-N RHS.

#contraction_accesses_rvv_t = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_8vlsx1x1_f32_vlen256(
    %lhs: vector<32x1xf32>, %rhs: vector<1x1xf32>, %acc: vector<32x1xf32>)
    -> vector<32x1xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_t,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F32, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<32x1xf32>, vector<1x1xf32> into vector<32x1xf32>
  return %0 : vector<32x1xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_8vlsx1x1_f32_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<32xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<[8]xf32>
//       CHECK:   vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>

// -----

// RISC-V VLEN=256 1×32×1 f16: scalar .vf.

#contraction_accesses_rvv_f16 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_f16_vlen256(
    %lhs: vector<1x1xf16>, %rhs: vector<32x1xf16>, %acc: vector<1x32xf16>)
    -> vector<1x32xf16> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_f16,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<32x1xf16> into vector<1x32xf16>
  return %0 : vector<1x32xf16>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_f16_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf16>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf16> into vector<[8]xf16>
//       CHECK:   vector.extract {{.*}} : f16 from vector<{{1x1|1}}xf16>
//   CHECK-NOT:   vector.broadcast {{.*}} : f16 to vector<32xf16>
//   CHECK-NOT:   vector.broadcast {{.*}} : f16 to vector<[8]xf16>
//       CHECK:   vector.scalable.insert {{.*}} : vector<32xf16> into vector<[8]xf16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf16>, f16, vector<[8]xf16>, i64, i64, i64) -> vector<[8]xf16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf16> from vector<[8]xf16>

// -----

// RISC-V VLEN=128 f16: lane count tracks vlen/8.

#contraction_accesses_rvv_f16_128 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_f16_vlen128(
    %lhs: vector<1x1xf16>, %rhs: vector<16x1xf16>, %acc: vector<1x16xf16>)
    -> vector<1x16xf16> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_f16_128,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16, vlen = 128>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<16x1xf16> into vector<1x16xf16>
  return %0 : vector<1x16xf16>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_f16_vlen128
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf16>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<16xf16> into vector<[8]xf16>
//       CHECK:   vector.extract {{.*}} : f16 from vector<{{1x1|1}}xf16>
//   CHECK-NOT:   vector.broadcast {{.*}} : f16 to vector<[8]xf16>
//       CHECK:   vector.scalable.insert {{.*}} : vector<16xf16> into vector<[8]xf16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf16>, f16, vector<[8]xf16>, i64, i64, i64) -> vector<[8]xf16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<16xf16> from vector<[8]xf16>

// -----

// RISC-V VLEN=256 f16→f32 CASTF32.

#contraction_accesses_rvv_castf32 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_f16_castf32_vlen256(
    %lhs: vector<1x1xf16>, %rhs: vector<32x1xf16>, %acc: vector<1x32xf32>)
    -> vector<1x32xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_castf32,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F16_CASTF32, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<32x1xf16> into vector<1x32xf32>
  return %0 : vector<1x32xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_f16_castf32_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{1x1|1}}xf16> to vector<{{1x1|1}}xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{32x1|32}}xf16> to vector<{{32x1|32}}xf32>
//       CHECK:   vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<32xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<[8]xf32>
//       CHECK:   vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>

// -----

// RISC-V VLEN=256 swapped CASTF32: scalar from unit-N RHS.

#contraction_accesses_rvv_castf32_t = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_8vlsx1x1_f16_castf32_vlen256(
    %lhs: vector<32x1xf16>, %rhs: vector<1x1xf16>, %acc: vector<32x1xf32>)
    -> vector<32x1xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_castf32_t,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_8VLsx1x1_F32_F16_CASTF32, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<32x1xf16>, vector<1x1xf16> into vector<32x1xf32>
  return %0 : vector<32x1xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_8vlsx1x1_f16_castf32_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{32x1|32}}xf16> to vector<{{32x1|32}}xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{1x1|1}}xf16> to vector<{{1x1|1}}xf32>
//       CHECK:   vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<32xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<[8]xf32>
//       CHECK:   vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>

// -----

// RISC-V VLEN=128 f16→f32 CASTF32.

#contraction_accesses_rvv_castf32_128 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_f16_castf32_vlen128(
    %lhs: vector<1x1xf16>, %rhs: vector<16x1xf16>, %acc: vector<1x16xf32>)
    -> vector<1x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_castf32_128,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F32_F16_CASTF32, vlen = 128>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<16x1xf16> into vector<1x16xf32>
  return %0 : vector<1x16xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_f16_castf32_vlen128
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<16xf32> into vector<[8]xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{1x1|1}}xf16> to vector<{{1x1|1}}xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{16x1|16}}xf16> to vector<{{16x1|16}}xf32>
//       CHECK:   vector.extract {{.*}} : f32 from vector<{{1x1|1}}xf32>
//   CHECK-NOT:   vector.broadcast {{.*}} : f32 to vector<[8]xf32>
//       CHECK:   vector.scalable.insert {{.*}} : vector<16xf32> into vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<16xf32> from vector<[8]xf32>

// -----

// RISC-V VLEN=256 swapped f16: scalar from unit-N RHS.

#contraction_accesses_rvv_f16_t = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_8vlsx1x1_f16_vlen256(
    %lhs: vector<32x1xf16>, %rhs: vector<1x1xf16>, %acc: vector<32x1xf16>)
    -> vector<32x1xf16> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_f16_t,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_8VLsx1x1_F16_F16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<32x1xf16>, vector<1x1xf16> into vector<32x1xf16>
  return %0 : vector<32x1xf16>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_8vlsx1x1_f16_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//       CHECK:   ub.poison : vector<[8]xf16>
//       CHECK:   vector.extract {{.*}} : f16 from vector<{{1x1|1}}xf16>
//   CHECK-NOT:   vector.broadcast {{.*}} : f16 to vector<[8]xf16>
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[VL]], %[[POL]]) : (vector<[8]xf16>, f16, vector<[8]xf16>, i64, i64, i64) -> vector<[8]xf16>

// -----

// RISC-V VLEN=256 f16×f16→f32 vfwmacc.vf. No extf; vl is vlen/8.

#contraction_accesses_rvv_vfwmacc = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_vfwmacc_f16_vlen256(
    %lhs: vector<1x1xf16>, %rhs: vector<32x1xf16>, %acc: vector<1x32xf32>)
    -> vector<1x32xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_vfwmacc,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFWMACC_1x8VLsx1_F32_F16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<32x1xf16> into vector<1x32xf32>
  return %0 : vector<1x32xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_vfwmacc_f16_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//   CHECK-NOT:   arith.extf
//       CHECK:   vector.extract {{.*}} : f16 from vector<{{1x1|1}}xf16>
//   CHECK-NOT:   vector.broadcast {{.*}} : f16 to vector<[8]xf16>
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfwmacc"({{.*}}, %[[VL]], %[[POL]]) : (vector<[8]xf32>, f16, vector<[8]xf16>, i64, i64, i64) -> vector<[8]xf32>

// -----

// RISC-V VLEN=256 swapped vfwmacc: scalar from unit-N RHS.

#contraction_accesses_rvv_vfwmacc_t = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_vfwmacc_f16_swapped_vlen256(
    %lhs: vector<32x1xf16>, %rhs: vector<1x1xf16>, %acc: vector<32x1xf32>)
    -> vector<32x1xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_vfwmacc_t,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFWMACC_8VLsx1x1_F32_F16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<32x1xf16>, vector<1x1xf16> into vector<32x1xf32>
  return %0 : vector<32x1xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_vfwmacc_f16_swapped_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//   CHECK-NOT:   arith.extf
//       CHECK:   vector.extract {{.*}} : f16 from vector<{{1x1|1}}xf16>
//   CHECK-NOT:   vector.broadcast {{.*}} : f16 to vector<[8]xf16>
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfwmacc"({{.*}}, %[[VL]], %[[POL]]) : (vector<[8]xf32>, f16, vector<[8]xf16>, i64, i64, i64) -> vector<[8]xf32>

// -----

// Zvfhmin f16 accumulator: extf inside distribute, truncf inside reassemble.

#contraction_accesses_rvv_widenf32 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_f16_widenf32_vlen256(
    %lhs: vector<1x1xf16>, %rhs: vector<32x1xf16>, %acc: vector<1x32xf16>)
    -> vector<1x32xf16> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_widenf32,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16_WIDENF32, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xf16>, vector<32x1xf16> into vector<1x32xf16>
  return %0 : vector<1x32xf16>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_f16_widenf32_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//       CHECK:   util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     arith.extf {{.*}} : vector<{{1x32|32}}xf16> to vector<{{1x32|32}}xf32>
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{1x1|1}}xf16> to vector<{{1x1|1}}xf32>
//       CHECK:   arith.extf {{.*}} : vector<{{32x1|32}}xf16> to vector<{{32x1|32}}xf32
//       CHECK:   llvm.call_intrinsic "llvm.riscv.vfmacc"({{.*}}, %[[VL]], %[[POL]]) : (vector<[8]xf32>, f32, vector<[8]xf32>, i64, i64, i64) -> vector<[8]xf32>
//       CHECK:   util.hoistable_conversion "data_tiled_acc_reassemble"
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>
//       CHECK:     arith.truncf {{.*}} : vector<32xf32> to vector<32xf16>

// -----

// RISC-V VLEN=256 bf16×bf16→f32 vfwmaccbf16.vf. No extf; vl is vlen/8.

#contraction_accesses_rvv_bf16 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_bf16_vlen256(
    %lhs: vector<1x1xbf16>, %rhs: vector<32x1xbf16>, %acc: vector<1x32xf32>)
    -> vector<1x32xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_bf16,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFWMACCBF16_1x8VLsx1_F32_BF16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xbf16>, vector<32x1xbf16> into vector<1x32xf32>
  return %0 : vector<1x32xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_bf16_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//       CHECK:   %[[FRM:.+]] = arith.constant 7 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute" inverts("data_tiled_acc_reassemble")
//   CHECK-NOT:   arith.extf
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : bf16 from vector<{{1x1|1}}xbf16>
//   CHECK-NOT:   arith.extf
//   CHECK-NOT:   vector.broadcast {{.*}} : bf16 to vector<[8]xbf16>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<32xbf16> into vector<[8]xbf16>
//   CHECK-NOT:   arith.extf
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vfwmaccbf16"(%[[ACC]], %[[SCALAR]], %[[VEC]], %[[FRM]], %[[VL]], %[[POL]]) : (vector<[8]xf32>, bf16, vector<[8]xbf16>, i64, i64, i64) -> vector<[8]xf32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble" inverts("data_tiled_acc_distribute")
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>
//       CHECK:   return %[[OUT]]

// -----

// RISC-V VLEN=128 bf16: lane count tracks vlen/8.

#contraction_accesses_rvv_bf16_128 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_1x8vlsx1_bf16_vlen128(
    %lhs: vector<1x1xbf16>, %rhs: vector<16x1xbf16>, %acc: vector<1x16xf32>)
    -> vector<1x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_bf16_128,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFWMACCBF16_1x8VLsx1_F32_BF16, vlen = 128>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xbf16>, vector<16x1xbf16> into vector<1x16xf32>
  return %0 : vector<1x16xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_1x8vlsx1_bf16_vlen128
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 16 : i64
//       CHECK:   %[[FRM:.+]] = arith.constant 7 : i64
//       CHECK:   ub.poison : vector<[8]xf32>
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute" inverts("data_tiled_acc_reassemble")
//   CHECK-NOT:   arith.extf
//       CHECK:     vector.scalable.insert {{.*}} : vector<16xf32> into vector<[8]xf32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : bf16 from vector<{{1x1|1}}xbf16>
//   CHECK-NOT:   arith.extf
//   CHECK-NOT:   vector.broadcast {{.*}} : bf16 to vector<[8]xbf16>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<16xbf16> into vector<[8]xbf16>
//   CHECK-NOT:   arith.extf
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vfwmaccbf16"(%[[ACC]], %[[SCALAR]], %[[VEC]], %[[FRM]], %[[VL]], %[[POL]]) : (vector<[8]xf32>, bf16, vector<[8]xbf16>, i64, i64, i64) -> vector<[8]xf32>
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble" inverts("data_tiled_acc_distribute")
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<16xf32> from vector<[8]xf32>
//       CHECK:   return %[[OUT]]

// -----

// RISC-V VLEN=256 swapped bf16: scalar from unit-N RHS.

#contraction_accesses_rvv_bf16_t = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @lower_riscv_v_8vlsx1x1_bf16_vlen256(
    %lhs: vector<32x1xbf16>, %rhs: vector<1x1xbf16>, %acc: vector<32x1xf32>)
    -> vector<32x1xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses_rvv_bf16_t,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFWMACCBF16_8VLsx1x1_F32_BF16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<32x1xbf16>, vector<1x1xbf16> into vector<32x1xf32>
  return %0 : vector<32x1xf32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_8vlsx1x1_bf16_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//       CHECK:   %[[FRM:.+]] = arith.constant 7 : i64
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute" inverts("data_tiled_acc_reassemble")
//   CHECK-NOT:   arith.extf
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xf32> into vector<[8]xf32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : bf16 from vector<{{1x1|1}}xbf16>
//   CHECK-NOT:   arith.extf
//   CHECK-NOT:   vector.broadcast {{.*}} : bf16 to vector<[8]xbf16>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<32xbf16> into vector<[8]xbf16>
//   CHECK-NOT:   arith.extf
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vfwmaccbf16"(%[[ACC]], %[[SCALAR]], %[[VEC]], %[[FRM]], %[[VL]], %[[POL]]) : (vector<[8]xf32>, bf16, vector<[8]xbf16>, i64, i64, i64) -> vector<[8]xf32>
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble" inverts("data_tiled_acc_distribute")
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xf32> from vector<[8]xf32>
//       CHECK:   return %[[OUT]]

// -----

// Signed i8 operands widen to i16 for vwmacc.vx; ACC stays scalable i32.
#accesses = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]
func.func @lower_riscv_v_i8_casti16_vlen128(
    %lhs: vector<1x1xi8>, %rhs: vector<16x1xi8>, %acc: vector<1x16xi32>)
    -> vector<1x16xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16, vlen = 128>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xi8>, vector<16x1xi8> into vector<1x16xi32>
  return %0 : vector<1x16xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_i8_casti16_vlen128
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 16 : i64
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<16xi32> into vector<[8]xi32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : i8 from vector<{{1x1|1}}xi8>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<16xi8> into vector<[8]xi8>
//       CHECK:   %[[WIDE_SCALAR:.+]] = arith.extsi %[[SCALAR]] : i8 to i16
//       CHECK:   %[[WIDE_VEC:.+]] = llvm.call_intrinsic "llvm.riscv.vsext"({{.*}}, %[[VEC]], %[[VL]]) : (vector<[8]xi16>, vector<[8]xi8>, i64) -> vector<[8]xi16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vwmacc"(%[[ACC]], %[[WIDE_SCALAR]], %[[WIDE_VEC]], %[[VL]], %[[POL]]) : (vector<[8]xi32>, i16, vector<[8]xi16>, i64, i64) -> vector<[8]xi32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble"
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<16xi32> from vector<[8]xi32>
//       CHECK:   return %[[OUT]]

// -----

// Signed i8 operands widen to i16 for vwmacc.vx; ACC stays scalable i32.
#accesses = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]
func.func @lower_riscv_v_i8_casti16_vlen256(
    %lhs: vector<1x1xi8>, %rhs: vector<32x1xi8>, %acc: vector<1x32xi32>)
    -> vector<1x32xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xi8>, vector<32x1xi8> into vector<1x32xi32>
  return %0 : vector<1x32xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_i8_casti16_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xi32> into vector<[8]xi32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : i8 from vector<{{1x1|1}}xi8>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<32xi8> into vector<[8]xi8>
//       CHECK:   %[[WIDE_SCALAR:.+]] = arith.extsi %[[SCALAR]] : i8 to i16
//       CHECK:   %[[WIDE_VEC:.+]] = llvm.call_intrinsic "llvm.riscv.vsext"({{.*}}, %[[VEC]], %[[VL]]) : (vector<[8]xi16>, vector<[8]xi8>, i64) -> vector<[8]xi16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vwmacc"(%[[ACC]], %[[WIDE_SCALAR]], %[[WIDE_VEC]], %[[VL]], %[[POL]]) : (vector<[8]xi32>, i16, vector<[8]xi16>, i64, i64) -> vector<[8]xi32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble"
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xi32> from vector<[8]xi32>
//       CHECK:   return %[[OUT]]

// -----

// Signed i8 operands widen to i16 for vwmacc.vx; ACC stays scalable i32.
#accesses = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]
func.func @lower_riscv_v_i8_casti16_vlen512(
    %lhs: vector<1x1xi8>, %rhs: vector<64x1xi8>, %acc: vector<1x64xi32>)
    -> vector<1x64xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16, vlen = 512>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1xi8>, vector<64x1xi8> into vector<1x64xi32>
  return %0 : vector<1x64xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_i8_casti16_vlen512
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 64 : i64
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<64xi32> into vector<[8]xi32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : i8 from vector<{{1x1|1}}xi8>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<64xi8> into vector<[8]xi8>
//       CHECK:   %[[WIDE_SCALAR:.+]] = arith.extsi %[[SCALAR]] : i8 to i16
//       CHECK:   %[[WIDE_VEC:.+]] = llvm.call_intrinsic "llvm.riscv.vsext"({{.*}}, %[[VEC]], %[[VL]]) : (vector<[8]xi16>, vector<[8]xi8>, i64) -> vector<[8]xi16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vwmacc"(%[[ACC]], %[[WIDE_SCALAR]], %[[WIDE_VEC]], %[[VL]], %[[POL]]) : (vector<[8]xi32>, i16, vector<[8]xi16>, i64, i64) -> vector<[8]xi32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble"
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<64xi32> from vector<[8]xi32>
//       CHECK:   return %[[OUT]]

// -----

// Signed i8 operands widen to i16 for vwmacc.vx; ACC stays scalable i32.
#accesses = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]
func.func @lower_riscv_v_i8_casti16_swapped_vlen256(
    %lhs: vector<32x1xi8>, %rhs: vector<1x1xi8>, %acc: vector<32x1xi32>)
    -> vector<32x1xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VWMACC_8VLsx1x1_I32_I8_CASTI16, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<32x1xi8>, vector<1x1xi8> into vector<32x1xi32>
  return %0 : vector<32x1xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_i8_casti16_swapped_vlen256
//       CHECK:   %[[POL:.+]] = arith.constant 1 : i64
//       CHECK:   %[[VL:.+]] = arith.constant 32 : i64
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xi32> into vector<[8]xi32>
//       CHECK:   %[[SCALAR:.+]] = vector.extract {{.*}} : i8 from vector<{{1x1|1}}xi8>
//       CHECK:   %[[VEC:.+]] = vector.scalable.insert {{.*}} : vector<32xi8> into vector<[8]xi8>
//       CHECK:   %[[WIDE_SCALAR:.+]] = arith.extsi %[[SCALAR]] : i8 to i16
//       CHECK:   %[[WIDE_VEC:.+]] = llvm.call_intrinsic "llvm.riscv.vsext"({{.*}}, %[[VEC]], %[[VL]]) : (vector<[8]xi16>, vector<[8]xi8>, i64) -> vector<[8]xi16>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[RES:.+]] = llvm.call_intrinsic "llvm.riscv.vwmacc"(%[[ACC]], %[[WIDE_SCALAR]], %[[WIDE_VEC]], %[[VL]], %[[POL]]) : (vector<[8]xi32>, i16, vector<[8]xi16>, i64, i64) -> vector<[8]xi32>
//   CHECK-NOT:   vector.scalable.insert
//   CHECK-NOT:   vector.scalable.extract
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble"
//  CHECK-SAME:     (%{{.*}} = %[[RES]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xi32> from vector<[8]xi32>
//       CHECK:   return %[[OUT]]

// -----

// Two K steps share the scalable accumulator without round-tripping to fixed.
#accesses = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]
func.func @lower_riscv_v_i8_casti16_unroll_k(
    %lhs: vector<2x1x1xi8>, %rhs: vector<2x32x1xi8>, %acc: vector<1x32xi32>)
    -> vector<1x32xi32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #accesses,
    iterator_types = [],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VWMACC_1x8VLsx1_I32_I8_CASTI16, intrinsics_k = 2, vlen = 256>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<2x1x1xi8>, vector<2x32x1xi8> into vector<1x32xi32>
  return %0 : vector<1x32xi32>
}

module attributes { transform.with_named_sequence } {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.iree.lower_inner_tiled
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func @lower_riscv_v_i8_casti16_unroll_k
//       CHECK:   %[[ACC:.+]] = util.hoistable_conversion "data_tiled_acc_distribute"
//       CHECK:     vector.scalable.insert {{.*}} : vector<32xi32> into vector<[8]xi32>
//       CHECK:   %[[FIRST:.+]] = llvm.call_intrinsic "llvm.riscv.vwmacc"(%[[ACC]],
//   CHECK-NOT:   vector.scalable.extract
//   CHECK-NOT:   vector.scalable.insert {{.*}} : vector<32xi32>
//       CHECK:   %[[SECOND:.+]] = llvm.call_intrinsic "llvm.riscv.vwmacc"(%[[FIRST]],
//       CHECK:   %[[OUT:.+]] = util.hoistable_conversion "data_tiled_acc_reassemble"
//  CHECK-SAME:     (%{{.*}} = %[[SECOND]])
//       CHECK:     vector.scalable.extract {{.*}} : vector<32xi32> from vector<[8]xi32>
//       CHECK:   return %[[OUT]]
