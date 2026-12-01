// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering))" --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{skip-intermediate-roundings=false}))" --split-input-file %s | FileCheck %s --check-prefix=KEEP
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{skip-intermediate-roundings=true}))" --split-input-file %s | FileCheck %s --check-prefix=SKIP

// For an n-D row-major contiguous memref, the gather lowering should add the
// gather index directly into the innermost offset rather than emit a per-lane
// affine.linearize_index/affine.delinearize_index pair.

func.func @gather_contiguous_3d(%buffer: memref<50x40x40xi8>,
                                %idx: vector<8xindex>,
                                %mask: vector<8xi1>,
                                %pass: vector<8xi8>,
                                %i: index, %j: index, %k: index)
    -> vector<8xi8> {
  %r = vector.gather %buffer[%i, %j, %k] [%idx], %mask, %pass
     : memref<50x40x40xi8>, vector<8xindex>, vector<8xi1>, vector<8xi8>
       into vector<8xi8>
  return %r : vector<8xi8>
}

// CHECK-LABEL:   func.func @gather_contiguous_3d(
// CHECK-SAME:        %[[BUF:[^:]+]]: memref<50x40x40xi8>
// CHECK-SAME:        %[[I:[^:]+]]: index, %[[J:[^:]+]]: index, %[[K:[^:]+]]: index
// CHECK-NOT:   vector.gather
// CHECK-NOT:   affine.linearize_index
// CHECK-NOT:   affine.delinearize_index
// CHECK:       arith.addi %[[K]],
// CHECK:       vector.load %[[BUF]][%[[I]], %[[J]], %{{.+}}] : memref<50x40x40xi8>, vector<1xi8>

// -----

// For a non-contiguous (strided, non-row-major) memref, the gather lowering
// must keep the linearize/delinearize path because the per-dimension and
// linearized addresses no longer agree.

func.func @gather_non_contiguous_2d(
    %buffer: memref<10x20xf32, strided<[40, 1]>>,
    %idx: vector<4xindex>, %mask: vector<4xi1>, %pass: vector<4xf32>,
    %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : memref<10x20xf32, strided<[40, 1]>>, vector<4xindex>,
       vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_non_contiguous_2d(
// CHECK-NOT:   vector.gather
// CHECK:       affine.linearize_index
// CHECK:       affine.delinearize_index

// -----

// Dynamic-shape identity-layout memref also qualifies as row-major contiguous,
// so the gather lowering should still take the contiguous path even though
// `memref::isStaticShapeAndContiguousRowMajor` returns false here.

func.func @gather_dynamic_identity_2d(%buffer: memref<?x?xf32>,
                                      %idx: vector<4xindex>,
                                      %mask: vector<4xi1>,
                                      %pass: vector<4xf32>,
                                      %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : memref<?x?xf32>, vector<4xindex>, vector<4xi1>, vector<4xf32>
       into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_dynamic_identity_2d(
// CHECK-SAME:        %[[BUF:[^:]+]]: memref<?x?xf32>
// CHECK-SAME:        %[[I:[^:]+]]: index, %[[J:[^:]+]]: index
// CHECK-NOT:   vector.gather
// CHECK-NOT:   affine.linearize_index
// CHECK-NOT:   affine.delinearize_index
// CHECK:       arith.addi %[[J]],
// CHECK:       vector.load %[[BUF]][%[[I]], %{{.+}}] : memref<?x?xf32>, vector<1xf32>

// -----

// A static-shape memref with an explicit strided<[N, 1]> layout whose strides
// match the row-major contiguous sequence should also take the contiguous
// path via `isStaticShapeAndContiguousRowMajor`.

func.func @gather_strided_contiguous_2d(
    %buffer: memref<10x20xf32, strided<[20, 1]>>,
    %idx: vector<4xindex>, %mask: vector<4xi1>, %pass: vector<4xf32>,
    %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : memref<10x20xf32, strided<[20, 1]>>, vector<4xindex>,
       vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_strided_contiguous_2d(
// CHECK-SAME:        %[[BUF:[^:]+]]: memref<10x20xf32, strided<[20, 1]>>
// CHECK-SAME:        %[[I:[^:]+]]: index, %[[J:[^:]+]]: index
// CHECK-NOT:   vector.gather
// CHECK-NOT:   affine.linearize_index
// CHECK-NOT:   affine.delinearize_index
// CHECK:       arith.addi %[[J]],
// CHECK:       vector.load %[[BUF]][%[[I]], %{{.+}}] : memref<10x20xf32, strided<[20, 1]>>, vector<1xf32>

// -----

// Tensor base falls through to the upstream pattern, which lowers each lane
// to a `tensor.extract`. The IREE-local pattern does not match (memref-only)
// and must not interfere.

func.func @gather_tensor_base_2d(%buffer: tensor<10x20xf32>,
                                 %idx: vector<4xindex>,
                                 %mask: vector<4xi1>,
                                 %pass: vector<4xf32>,
                                 %i: index, %j: index) -> vector<4xf32> {
  %r = vector.gather %buffer[%i, %j] [%idx], %mask, %pass
     : tensor<10x20xf32>, vector<4xindex>, vector<4xi1>, vector<4xf32>
       into vector<4xf32>
  return %r : vector<4xf32>
}

// CHECK-LABEL:   func.func @gather_tensor_base_2d(
// CHECK-SAME:        %[[BUF:[^:]+]]: tensor<10x20xf32>
// CHECK-NOT:   vector.gather
// CHECK:       tensor.extract %[[BUF]]

// -----

// `iree_codegen.inner_tiled` lowering. The pass runs three pattern sets in
// sequence on the op (unroll non-unit iter dims to unit, drop the now-unit
// iter domain, lower the iter-free vector `inner_tiled` to
// `llvm.call_intrinsic` via the kind's `buildUnderlyingOperations`) and ends
// with `IREE::Util::eliminateHoistableConversions` to cancel the inverse
// conversion pairs the lowering patterns leave around the ACC. On a single-
// tile AVX-512 1x16x1 f32 matmul, the end result is one `llvm.fma.v16f32`
// call with no surviving `util.hoistable_conversion`s.

#contraction_accesses = [
 affine_map<(i, j, k) -> (i, k)>,
 affine_map<(i, j, k) -> (j, k)>,
 affine_map<(i, j, k) -> (i, j)>
]
func.func @lower_avx512_1x16x1_f32(
    %lhs: vector<1x1x1x1xf32>, %rhs: vector<1x1x16x1xf32>,
    %acc: vector<1x1x1x16xf32>) -> vector<1x1x1x16xf32> {
  %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
    indexing_maps = #contraction_accesses,
    iterator_types = [#linalg.iterator_type<parallel>,
                      #linalg.iterator_type<parallel>,
                      #linalg.iterator_type<reduction>],
    kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_X86_AVX512_1x16x1_F32_F32>,
    semantics = #iree_cpu.mma_semantics<>
  > : vector<1x1x1x1xf32>, vector<1x1x16x1xf32> into vector<1x1x1x16xf32>
  return %0 : vector<1x1x1x16xf32>
}

// CHECK-LABEL: func @lower_avx512_1x16x1_f32
//   CHECK-NOT:   iree_codegen.inner_tiled
//   CHECK-NOT:   util.hoistable_conversion
//       CHECK:   llvm.call_intrinsic "llvm.fma.v16f32"({{.*}}) : (vector<16xf32>, vector<16xf32>, vector<16xf32>) -> vector<16xf32>

// -----

// Zvfhmin WIDENF32 f16 accumulator in a K loop. With
// `skip-intermediate-roundings=false` the lossy extf/truncf accumulator pair
// must stay inside the loop so each K iteration rounds back to f16. With the
// default (`true`) the pair is hoisted/cancelled and the accumulator stays f32
// across K.

#contraction_accesses_widenf32 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @widenf32_kloop(
    %lhs: vector<1x1xf16>, %rhs: vector<32x1xf16>,
    %acc_init: vector<1x32xf16>, %k: index) -> vector<1x32xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %res = scf.for %i = %c0 to %k step %c1
      iter_args(%acc = %acc_init) -> (vector<1x32xf16>) {
    %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
      indexing_maps = #contraction_accesses_widenf32,
      iterator_types = [],
      kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16_WIDENF32, vlen = 256>,
      semantics = #iree_cpu.mma_semantics<>
    > : vector<1x1xf16>, vector<32x1xf16> into vector<1x32xf16>
    scf.yield %0 : vector<1x32xf16>
  }
  return %res : vector<1x32xf16>
}

// KEEP-LABEL: func.func @widenf32_kloop
// KEEP: scf.for {{.*}} iter_args({{.*}}) -> (vector<1x32xf16>, {{.*}})
// KEEP:   arith.extf {{.*}} : vector<32xf16> to vector<32xf32>
// KEEP:   llvm.call_intrinsic "llvm.riscv.vfmacc"
// KEEP:   arith.truncf {{.*}} : vector<32xf32> to vector<32xf16>
// KEEP:   scf.yield {{.*}} : vector<1x32xf16>

// SKIP-LABEL: func.func @widenf32_kloop
// SKIP: scf.for {{.*}} iter_args({{.*}}) -> ({{.*}}vector<[8]xf32>)
// SKIP-NOT: arith.truncf
// SKIP: llvm.call_intrinsic "llvm.riscv.vfmacc"
// SKIP-NEXT: scf.yield

// -----

// With `intrinsics_k = 2`, the inner_tiled op performs two MA steps. When
// intermediate roundings are kept, the accumulator is rounded back to f16
// after each step, so a truncf/extf pair separates the two vfmacc calls.

#contraction_accesses_widenf32 = [
 affine_map<() -> ()>,
 affine_map<() -> ()>,
 affine_map<() -> ()>
]
func.func @widenf32_k2(
    %lhs: vector<2x1x1xf16>, %rhs: vector<2x32x1xf16>,
    %acc_init: vector<1x32xf16>, %k: index) -> vector<1x32xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %res = scf.for %i = %c0 to %k step %c1
      iter_args(%acc = %acc_init) -> (vector<1x32xf16>) {
    %0 = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc) <
      indexing_maps = #contraction_accesses_widenf32,
      iterator_types = [],
      kind = #iree_cpu.data_tiled_mma_layout<intrinsic = MMA_RISCV_V_VFMACC_1x8VLsx1_F16_F16_WIDENF32, vlen = 256, intrinsics_k = 2>,
      semantics = #iree_cpu.mma_semantics<>
    > : vector<2x1x1xf16>, vector<2x32x1xf16> into vector<1x32xf16>
    scf.yield %0 : vector<1x32xf16>
  }
  return %res : vector<1x32xf16>
}

// KEEP-LABEL: func.func @widenf32_k2
// KEEP: scf.for {{.*}} iter_args({{.*}}) -> (vector<1x32xf16>, {{.*}})
// KEEP:   arith.extf {{.*}} : vector<32xf16> to vector<32xf32>
// KEEP:   llvm.call_intrinsic "llvm.riscv.vfmacc"
// KEEP:   arith.truncf {{.*}} : vector<32xf32> to vector<32xf16>
// KEEP:   arith.extf {{.*}} : vector<32xf16> to vector<32xf32>
// KEEP:   llvm.call_intrinsic "llvm.riscv.vfmacc"
// KEEP:   arith.truncf {{.*}} : vector<32xf32> to vector<32xf16>
// KEEP:   scf.yield {{.*}} : vector<1x32xf16>

// SKIP-LABEL: func.func @widenf32_k2
// SKIP: scf.for {{.*}} iter_args({{.*}}) -> ({{.*}}vector<[8]xf32>)
// SKIP-NOT: arith.truncf
// SKIP: llvm.call_intrinsic "llvm.riscv.vfmacc"
// SKIP-NOT: arith.truncf
// SKIP: llvm.call_intrinsic "llvm.riscv.vfmacc"
// SKIP-NOT: arith.truncf
// SKIP: scf.yield {{.*}} : vector<1x32xf16>, vector<[8]xf32>

// -----

func.func @gather_static_subview(%buffer: memref<4x3xf32>, %indices: vector<2xindex>, %mask: vector<2xi1>, %pass: vector<2xf32>, %offset: index) -> vector<2xf32> {
  %view = memref.subview %buffer[0, 1] [4, 1] [1, 1] : memref<4x3xf32> to memref<4xf32, strided<[3], offset: 1>>
  %result = vector.gather %view[%offset] [%indices], %mask, %pass : memref<4xf32, strided<[3], offset: 1>>, vector<2xindex>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  return %result : vector<2xf32>
}
// CHECK-LABEL: func.func @gather_static_subview(
// CHECK: memref.collapse_shape
// CHECK: arith.muli
// CHECK: scf.if
// CHECK-NEXT: vector.load {{.*}} : memref<12xf32>, vector<1xf32>

// -----
module attributes {hal.executable.target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {target_triple = "riscv64-unknown-elf", cpu_features = "+v"}>} {
  func.func @gather_rvv(%buffer: memref<16xf32>, %indices: vector<2xindex>, %mask: vector<2xi1>, %pass: vector<2xf32>, %offset: index) -> vector<2xf32> {
    %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<16xf32>, vector<2xindex>, vector<2xi1>, vector<2xf32> into vector<2xf32>
    return %result : vector<2xf32>
  }
}
// CHECK-LABEL: func.func @gather_rvv(
// CHECK-NOT: scf.if
// CHECK: vector.gather

// -----
func.func @gather_scalable(%buffer: memref<?xf32, strided<[3], offset: ?>>, %indices: vector<[2]xindex>, %mask: vector<[2]xi1>, %pass: vector<[2]xf32>, %offset: index) -> vector<[2]xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<?xf32, strided<[3], offset: ?>>, vector<[2]xindex>, vector<[2]xi1>, vector<[2]xf32> into vector<[2]xf32>
  return %result : vector<[2]xf32>
}
// CHECK-LABEL: func.func @gather_scalable(
// CHECK-NOT: scf.if
// CHECK: vector.gather
