// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-i8mm=true enable-arm-bf16=true},cse))" --split-input-file | FileCheck %s
// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering))" --split-input-file | FileCheck %s --check-prefix=OFF
// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-i8mm=true}))" --split-input-file | FileCheck %s --check-prefix=I8MM
// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-bf16=true}))" --split-input-file | FileCheck %s --check-prefix=BF16
// RUN: iree-opt %s --iree-llvmcpu-force-arm-streaming --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-i8mm=true enable-arm-bf16=true}))" --split-input-file | FileCheck %s --check-prefix=STREAMING

// Lowers scalable i8 and bf16 contractions to SVE MMLA instructions and pads
// M = 1 (vecmat) contractions to two rows so that they lower to MMLA too.

// OFF-NOT: arm_sve.

// CHECK-LABEL: func.func @matmul_i8_extsi
// CHECK-COUNT-16: arm_sve.smmla
// CHECK-NOT: arm_sve.smmla
// CHECK-NOT: vector.contract
// CHECK: return
func.func @matmul_i8_extsi(%lhs: vector<8x8xi8>, %rhs: vector<[8]x8xi8>, %acc: vector<8x[8]xi32>) -> vector<8x[8]xi32> {
  %0 = arith.extsi %lhs : vector<8x8xi8> to vector<8x8xi32>
  %1 = arith.extsi %rhs : vector<[8]x8xi8> to vector<[8]x8xi32>
  %2 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %0, %1, %acc : vector<8x8xi32>, vector<[8]x8xi32> into vector<8x[8]xi32>
  return %2 : vector<8x[8]xi32>
}

// -----

// CHECK-LABEL: func.func @matmul_i8_raw
// CHECK-COUNT-16: arm_sve.smmla
// CHECK-NOT: arm_sve.smmla
// CHECK-NOT: vector.contract
// CHECK: return

// I8MM-LABEL: func.func @matmul_i8_raw
// I8MM-COUNT-16: arm_sve.smmla
// I8MM: return

// BF16-LABEL: func.func @matmul_i8_raw
// BF16-NOT: arm_sve.
// BF16: return

func.func @matmul_i8_raw(%lhs: vector<8x8xi8>, %rhs: vector<[8]x8xi8>, %acc: vector<8x[8]xi32>) -> vector<8x[8]xi32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8x8xi8>, vector<[8]x8xi8> into vector<8x[8]xi32>
  return %0 : vector<8x[8]xi32>
}

// -----

// CHECK-LABEL: func.func @matmul_bf16
// CHECK-COUNT-16: arm_sve.intr.bfmmla
// CHECK-NOT: arm_sve.intr.bfmmla
// CHECK-NOT: vector.contract
// CHECK: return

// I8MM-LABEL: func.func @matmul_bf16
// I8MM-NOT: arm_sve.
// I8MM: return

// BF16-LABEL: func.func @matmul_bf16
// BF16-COUNT-16: arm_sve.intr.bfmmla
// BF16: return

func.func @matmul_bf16(%lhs: vector<8x4xbf16>, %rhs: vector<[8]x4xbf16>, %acc: vector<8x[8]xf32>) -> vector<8x[8]xf32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8x4xbf16>, vector<[8]x4xbf16> into vector<8x[8]xf32>
  return %0 : vector<8x[8]xf32>
}

// -----

// The MMLA RHS read has a non-trailing scalable dim; it is collapsed into a
// 1-D scalable read.

// CHECK-LABEL: func.func @read_rhs_i8
// CHECK-SAME:    %[[MEM:[a-zA-Z0-9]+]]: memref<?x8xi8>
// CHECK:         %[[COLLAPSED:.+]] = memref.collapse_shape %[[MEM]] {{\[}}[0, 1]] : memref<?x8xi8> into memref<?xi8>
// CHECK:         %[[READ:.+]] = vector.transfer_read %[[COLLAPSED]]{{.*}} : memref<?xi8>, vector<[64]xi8>
// CHECK:         vector.shape_cast %[[READ]] : vector<[64]xi8> to vector<[8]x8xi8>
func.func @read_rhs_i8(%mem: memref<?x8xi8>, %i: index) -> vector<[8]x8xi8> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i8
  %0 = vector.transfer_read %mem[%i, %c0], %pad {in_bounds = [true, true]} : memref<?x8xi8>, vector<[8]x8xi8>
  return %0 : vector<[8]x8xi8>
}

// -----

// The vecmat is padded to two rows: the LHS row is duplicated, the accumulator
// is interleaved with itself, and the even (row 0) results are kept.

// CHECK-LABEL: func.func @vecmat_i8
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]: vector<8xi8>
// CHECK-SAME:    %[[ACC:[a-zA-Z0-9]+]]: vector<[8]xi32>
// CHECK:         %[[LHS2:.+]] = vector.shuffle %[[LHS]], %[[LHS]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
// CHECK:         %[[LHS2_INS:.+]] = vector.scalable.insert %[[LHS2]]
// CHECK:         %[[LHSQ:.+]] = arm_sve.dupq_lane %[[LHS2_INS]][0]
// CHECK:         %[[ACC64:.+]] = vector.bitcast %[[ACC]] : vector<[8]xi32> to vector<[4]xi64>
// CHECK:         vector.interleave %[[ACC64]], %[[ACC64]]
// CHECK-COUNT-4: arm_sve.smmla %{{.+}}, %[[LHSQ]], %{{.+}} : vector<[16]xi8> to vector<[4]xi32>
// CHECK-NOT:     arm_sve.smmla
// CHECK:         %[[EVEN:.+]], %{{.+}} = vector.deinterleave
// CHECK:         %[[RES:.+]] = vector.bitcast %[[EVEN]] : vector<[4]xi64> to vector<[8]xi32>
// CHECK-NOT:     vector.contract
// CHECK:         return %[[RES]]
// I8MM-LABEL: func.func @vecmat_i8
// I8MM-COUNT-4: arm_sve.smmla
// I8MM: return

// BF16-LABEL: func.func @vecmat_i8
// BF16-NOT: arm_sve.
// BF16: return

func.func @vecmat_i8(%lhs: vector<8xi8>, %rhs: vector<[8]x8xi8>, %acc: vector<[8]xi32>) -> vector<[8]xi32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8xi8>, vector<[8]x8xi8> into vector<[8]xi32>
  return %0 : vector<[8]xi32>
}

// -----

// CHECK-LABEL: func.func @vecmat_bf16
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]: vector<4xbf16>
// CHECK-SAME:    %[[ACC:[a-zA-Z0-9]+]]: vector<[8]xf32>
// CHECK:         %[[LHS2:.+]] = vector.shuffle %[[LHS]], %[[LHS]] [0, 1, 2, 3, 4, 5, 6, 7]
// CHECK:         %[[LHS2_INS:.+]] = vector.scalable.insert %[[LHS2]]
// CHECK:         %[[LHSQ:.+]] = arm_sve.dupq_lane %[[LHS2_INS]][0]
// CHECK:         %[[ACC64:.+]] = vector.bitcast %[[ACC]] : vector<[8]xf32> to vector<[4]xi64>
// CHECK:         vector.interleave %[[ACC64]], %[[ACC64]]
// CHECK-COUNT-4: arm_sve.intr.bfmmla %{{.+}}, %[[LHSQ]], %{{.+}} : vector<[8]xbf16> to vector<[4]xf32>
// CHECK-NOT:     arm_sve.intr.bfmmla
// CHECK:         %[[EVEN:.+]], %{{.+}} = vector.deinterleave
// CHECK:         %[[RES:.+]] = vector.bitcast %[[EVEN]] : vector<[4]xi64> to vector<[8]xf32>
// CHECK-NOT:     vector.contract
// CHECK:         return %[[RES]]
// I8MM-LABEL: func.func @vecmat_bf16
// I8MM-NOT: arm_sve.
// I8MM: return

// BF16-LABEL: func.func @vecmat_bf16
// BF16-COUNT-4: arm_sve.intr.bfmmla
// BF16: return

func.func @vecmat_bf16(%lhs: vector<4xbf16>, %rhs: vector<[8]x4xbf16>, %acc: vector<[8]xf32>) -> vector<[8]xf32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<4xbf16>, vector<[8]x4xbf16> into vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// -----

// Vecmats that the SVE MMLA patterns cannot lower are not padded: K = 16, and a
// fixed-width RHS (left to the NEON i8mm patterns).

// CHECK-LABEL: func.func @vecmat_i8_k16
// CHECK-NOT:     vector.broadcast {{.*}} to vector<2x
// CHECK-NOT:     arm_sve.
// CHECK:         return
func.func @vecmat_i8_k16(%lhs: vector<16xi8>, %rhs: vector<[8]x16xi8>, %acc: vector<[8]xi32>) -> vector<[8]xi32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<16xi8>, vector<[8]x16xi8> into vector<[8]xi32>
  return %0 : vector<[8]xi32>
}

// CHECK-LABEL: func.func @vecmat_i8_fixed_rhs
// CHECK-NOT:     vector.broadcast {{.*}} to vector<2x
// CHECK-NOT:     arm_sve.
// CHECK-COUNT-4: arm_neon.intr.smmla
// CHECK-NOT:     arm_sve.
// CHECK:         return
func.func @vecmat_i8_fixed_rhs(%lhs: vector<8xi8>, %rhs: vector<8x8xi8>, %acc: vector<8xi32>) -> vector<8xi32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8xi8>, vector<8x8xi8> into vector<8xi32>
  return %0 : vector<8xi32>
}

// -----

// An odd N is rejected by both SVE MMLA patterns, so the vecmat is not padded.

// CHECK-LABEL: func.func @vecmat_i8_odd_n
// CHECK-NOT:     vector.broadcast {{.*}} to vector<2x
// CHECK-NOT:     arm_sve.
// CHECK:         return
func.func @vecmat_i8_odd_n(%lhs: vector<8xi8>, %rhs: vector<[3]x8xi8>, %acc: vector<[3]xi32>) -> vector<[3]xi32> {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8xi8>, vector<[3]x8xi8> into vector<[3]xi32>
  return %0 : vector<[3]xi32>
}

// -----

// Masked contractions are left to the generic, mask-aware lowering: the MMLA
// rewrites would put several ops into the vector.mask region.

// CHECK-LABEL: func.func @masked_matmul_i8
// CHECK-NOT:     arm_sve.
// CHECK:         return
func.func @masked_matmul_i8(%lhs: vector<8x8xi8>, %rhs: vector<[8]x8xi8>, %acc: vector<8x[8]xi32>, %m: index, %n: index) -> vector<8x[8]xi32> {
  %c8 = arith.constant 8 : index
  %mask = vector.create_mask %m, %n, %c8 : vector<8x[8]x8xi1>
  %0 = vector.mask %mask { vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8x8xi8>, vector<[8]x8xi8> into vector<8x[8]xi32> } : vector<8x[8]x8xi1> -> vector<8x[8]xi32>
  return %0 : vector<8x[8]xi32>
}

// CHECK-LABEL: func.func @masked_vecmat_bf16
// CHECK-NOT:     vector.broadcast {{.*}} to vector<2x
// CHECK-NOT:     arm_sve.
// CHECK:         return
func.func @masked_vecmat_bf16(%lhs: vector<4xbf16>, %rhs: vector<[8]x4xbf16>, %acc: vector<[8]xf32>, %n: index) -> vector<[8]xf32> {
  %c4 = arith.constant 4 : index
  %mask = vector.create_mask %n, %c4 : vector<[8]x4xi1>
  %0 = vector.mask %mask { vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<4xbf16>, vector<[8]x4xbf16> into vector<[8]xf32> } : vector<[8]x4xi1> -> vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// -----

// Classic SVE instructions are illegal in streaming mode (without
// FEAT_SME_FA64), so forced streaming on an SME target keeps the generic
// lowering.

// STREAMING-LABEL: func.func @matmul_i8_sme
// STREAMING-NOT:     arm_sve.
// STREAMING:         return
// STREAMING-LABEL: func.func @matmul_i8_sme_fa64
// STREAMING-COUNT-16: arm_sve.smmla
// STREAMING:         return
#target_sme = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+v9a,+sve,+sve2,+i8mm,+sme", target_triple = "aarch64-none-elf"}>
#target_sme_fa64 = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+v9a,+sve,+sve2,+i8mm,+sme,+sme-fa64", target_triple = "aarch64-none-elf"}>
func.func @matmul_i8_sme(%lhs: vector<8x8xi8>, %rhs: vector<[8]x8xi8>, %acc: vector<8x[8]xi32>) -> vector<8x[8]xi32> attributes {hal.executable.target = #target_sme} {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8x8xi8>, vector<[8]x8xi8> into vector<8x[8]xi32>
  return %0 : vector<8x[8]xi32>
}
func.func @matmul_i8_sme_fa64(%lhs: vector<8x8xi8>, %rhs: vector<[8]x8xi8>, %acc: vector<8x[8]xi32>) -> vector<8x[8]xi32> attributes {hal.executable.target = #target_sme_fa64} {
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %lhs, %rhs, %acc : vector<8x8xi8>, vector<[8]x8xi8> into vector<8x[8]xi32>
  return %0 : vector<8x[8]xi32>
}
