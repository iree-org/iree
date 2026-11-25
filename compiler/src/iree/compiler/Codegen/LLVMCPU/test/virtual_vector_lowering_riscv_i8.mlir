// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering))" --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering))" --split-input-file %s | FileCheck %s --check-prefix=LOADS

// On RVV, an i8 x i8 -> i32 contraction is lowered so that each LHS element is
// loaded and extended as a scalar. LLVM then selects `vsext.vf2` (i8 -> i16)
// and `vwmacc.vx` (widening multiply-accumulate into i32) instead of extending
// the whole LHS column to i32 and broadcasting it with `vrgather.vi`.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_i8_contract(%lhs_mem: memref<7xi8>, %rhs: vector<[8]x1xi8>,
    %acc: vector<7x[8]xi32>) -> vector<7x[8]xi32>
    attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %read = vector.transfer_read %lhs_mem[%c0], %c0_i8 {in_bounds = [true]}
      : memref<7xi8>, vector<7xi8>
  %lhs = vector.shape_cast %read : vector<7xi8> to vector<7x1xi8>
  %0 = vector.contract {
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                       affine_map<(m, n, k) -> (n, k)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %lhs, %rhs, %acc
      : vector<7x1xi8>, vector<[8]x1xi8> into vector<7x[8]xi32>
  return %0 : vector<7x[8]xi32>
}
// CHECK-LABEL: func.func @rvv_i8_contract
// CHECK-SAME:    %[[LHS:[A-Za-z0-9]+]]: memref<7xi8>
// CHECK-NOT:     arith.extsi {{.*}} : vector<7xi8> to vector<7xi32>
// CHECK-DAG:     %[[RHS:.+]] = arith.extsi %{{.+}} : vector<[8]xi8> to vector<[8]xi32>
// CHECK-DAG:     %[[A:.+]] = memref.load %[[LHS]][%{{.+}}] : memref<7xi8>
// CHECK-DAG:     %[[A_EXT:.+]] = arith.extsi %[[A]] : i8 to i32
// CHECK-DAG:     %[[A_BCAST:.+]] = vector.broadcast %[[A_EXT]] : i32 to vector<[8]xi32>
// CHECK-DAG:     %[[MUL:.+]] = arith.muli %[[A_BCAST]], %[[RHS]] : vector<[8]xi32>
// CHECK-DAG:     arith.addi %[[MUL]], %{{.+}} : vector<[8]xi32>
// CHECK-NOT:     vector.transfer_read
// CHECK-NOT:     arith.extsi {{.*}} : vector<7xi8> to vector<7xi32>
// CHECK:         return

// The seven LHS elements are loaded as scalars, in any order and position.
// LOADS-LABEL:   func.func @rvv_i8_contract(
// LOADS-COUNT-7: memref.load %{{.+}}[%{{.+}}] : memref<7xi8>
// LOADS-NOT:     memref.load
// LOADS:         return

// -----

// The same contraction with i32 operands produced by `arith.extsi` from i8.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_i8_contract_extsi_operands(%lhs_mem: memref<7xi8>,
    %rhs: vector<[8]x1xi8>, %acc: vector<7x[8]xi32>) -> vector<7x[8]xi32>
    attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %read = vector.transfer_read %lhs_mem[%c0], %c0_i8 {in_bounds = [true]}
      : memref<7xi8>, vector<7xi8>
  %lhs = vector.shape_cast %read : vector<7xi8> to vector<7x1xi8>
  %lhs_ext = arith.extsi %lhs : vector<7x1xi8> to vector<7x1xi32>
  %rhs_ext = arith.extsi %rhs : vector<[8]x1xi8> to vector<[8]x1xi32>
  %0 = vector.contract {
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                       affine_map<(m, n, k) -> (n, k)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %lhs_ext, %rhs_ext, %acc
      : vector<7x1xi32>, vector<[8]x1xi32> into vector<7x[8]xi32>
  return %0 : vector<7x[8]xi32>
}
// CHECK-LABEL: func.func @rvv_i8_contract_extsi_operands
// CHECK-SAME:    %[[LHS:[A-Za-z0-9]+]]: memref<7xi8>
// CHECK-NOT:     vector<7x1xi32>
// CHECK-DAG:     %[[A:.+]] = memref.load %[[LHS]][%{{.+}}] : memref<7xi8>
// CHECK-DAG:     %[[A_EXT:.+]] = arith.extsi %[[A]] : i8 to i32
// CHECK-DAG:     vector.broadcast %[[A_EXT]] : i32 to vector<[8]xi32>
// CHECK-NOT:     vector.transfer_read
// CHECK:         return

// LOADS-LABEL:   func.func @rvv_i8_contract_extsi_operands
// LOADS-COUNT-7: memref.load %{{.+}}[%{{.+}}] : memref<7xi8>
// LOADS-NOT:     memref.load
// LOADS:         return

// -----

// The extension is moved only when all of its users are scalar extracts.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_extsi_with_vector_user(%v: vector<4xi8>)
    -> (i32, vector<4xi32>) attributes {hal.executable.target = #target} {
  %ext = arith.extsi %v : vector<4xi8> to vector<4xi32>
  %e = vector.extract %ext[1] : i32 from vector<4xi32>
  return %e, %ext : i32, vector<4xi32>
}
// CHECK-LABEL: func.func @rvv_extsi_with_vector_user
// CHECK:         %[[EXT:.+]] = arith.extsi %{{.+}} : vector<4xi8> to vector<4xi32>
// CHECK:         %[[E:.+]] = vector.extract %[[EXT]][1] : i32 from vector<4xi32>
// CHECK:         return %[[E]], %[[EXT]]

// -----

// A vector-result extract (a row of a 2-D extension) is not a scalar user, so
// the extension stays.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_extsi_with_row_extract_user(%v: vector<2x4xi8>)
    -> (i32, vector<4xi32>) attributes {hal.executable.target = #target} {
  %ext = arith.extsi %v : vector<2x4xi8> to vector<2x4xi32>
  %e = vector.extract %ext[0, 1] : i32 from vector<2x4xi32>
  %row = vector.extract %ext[1] : vector<4xi32> from vector<2x4xi32>
  return %e, %row : i32, vector<4xi32>
}
// CHECK-LABEL: func.func @rvv_extsi_with_row_extract_user
// CHECK:         %[[EXT:.+]] = arith.extsi %{{.+}} : vector<2x4xi8> to vector<2x4xi32>
// CHECK-DAG:     %[[E:.+]] = vector.extract %[[EXT]][0, 1] : i32 from vector<2x4xi32>
// CHECK-DAG:     %[[ROW:.+]] = vector.extract %[[EXT]][1] : vector<4xi32> from vector<2x4xi32>
// CHECK:         return %[[E]], %[[ROW]]

// -----

// Zero extensions are moved the same way.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_extui_scalar_extracts(%v: vector<4xi8>) -> (i32, i32)
    attributes {hal.executable.target = #target} {
  %ext = arith.extui %v : vector<4xi8> to vector<4xi32>
  %e0 = vector.extract %ext[0] : i32 from vector<4xi32>
  %e3 = vector.extract %ext[3] : i32 from vector<4xi32>
  return %e0, %e3 : i32, i32
}
// CHECK-LABEL: func.func @rvv_extui_scalar_extracts
// CHECK-SAME:    %[[V:[A-Za-z0-9]+]]: vector<4xi8>
// CHECK-NOT:     arith.extui {{.*}} : vector<4xi8> to vector<4xi32>
// CHECK-DAG:     %[[X0:.+]] = vector.extract %[[V]][0] : i8 from vector<4xi8>
// CHECK-DAG:     %[[X3:.+]] = vector.extract %[[V]][3] : i8 from vector<4xi8>
// CHECK-DAG:     %[[E0:.+]] = arith.extui %[[X0]] : i8 to i32
// CHECK-DAG:     %[[E3:.+]] = arith.extui %[[X3]] : i8 to i32
// CHECK:         return %[[E0]], %[[E3]]

// -----

// The `nneg` flag of a zero extension is kept on the scalar extensions.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_extui_nneg_scalar_extract(%v: vector<4xi8>) -> i32
    attributes {hal.executable.target = #target} {
  %ext = arith.extui %v nneg : vector<4xi8> to vector<4xi32>
  %e = vector.extract %ext[2] : i32 from vector<4xi32>
  return %e : i32
}
// CHECK-LABEL: func.func @rvv_extui_nneg_scalar_extract
// CHECK:         %[[X:.+]] = vector.extract %{{.+}}[2] : i8 from vector<4xi8>
// CHECK:         %[[E:.+]] = arith.extui %[[X]] nneg : i8 to i32
// CHECK:         return %[[E]]

// -----

// The scalar loads observe the memory at the transfer_read, not at the
// extracts: they stay before a store to the same memref.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @rvv_extsi_extracts_after_store(%mem: memref<4xi8>, %x: i8)
    -> (i32, i32) attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c0_i8 = arith.constant 0 : i8
  %read = vector.transfer_read %mem[%c0], %c0_i8 {in_bounds = [true]}
      : memref<4xi8>, vector<4xi8>
  %ext = arith.extsi %read : vector<4xi8> to vector<4xi32>
  memref.store %x, %mem[%c1] : memref<4xi8>
  %e1 = vector.extract %ext[1] : i32 from vector<4xi32>
  %e2 = vector.extract %ext[2] : i32 from vector<4xi32>
  return %e1, %e2 : i32, i32
}
// CHECK-LABEL: func.func @rvv_extsi_extracts_after_store
// CHECK-SAME:    %[[MEM:[A-Za-z0-9]+]]: memref<4xi8>
// CHECK-SAME:    %[[X:[A-Za-z0-9]+]]: i8
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[L1:.+]] = memref.load %[[MEM]][%[[C1]]] : memref<4xi8>
// CHECK-DAG:     %[[L2:.+]] = memref.load %[[MEM]][%[[C2]]] : memref<4xi8>
// CHECK:         memref.store %[[X]], %[[MEM]][%[[C1]]] : memref<4xi8>
// CHECK-NOT:     memref.load
// CHECK-DAG:     %[[E1:.+]] = arith.extsi %[[L1]] : i8 to i32
// CHECK-DAG:     %[[E2:.+]] = arith.extsi %[[L2]] : i8 to i32
// CHECK:         return %[[E1]], %[[E2]]

// -----

// RISC-V without a vector extension keeps the vector extension.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c", target_triple = "riscv64-unknown-unknown-eabi-elf"}>
func.func @riscv_no_v_extsi_scalar_extracts(%v: vector<4xi8>) -> (i32, i32)
    attributes {hal.executable.target = #target} {
  %ext = arith.extsi %v : vector<4xi8> to vector<4xi32>
  %e0 = vector.extract %ext[0] : i32 from vector<4xi32>
  %e3 = vector.extract %ext[3] : i32 from vector<4xi32>
  return %e0, %e3 : i32, i32
}
// CHECK-LABEL: func.func @riscv_no_v_extsi_scalar_extracts
// CHECK:         %[[EXT:.+]] = arith.extsi %{{.+}} : vector<4xi8> to vector<4xi32>
// CHECK-DAG:     %[[E0:.+]] = vector.extract %[[EXT]][0] : i32 from vector<4xi32>
// CHECK-DAG:     %[[E3:.+]] = vector.extract %[[EXT]][3] : i32 from vector<4xi32>
// CHECK:         return %[[E0]], %[[E3]]

// -----

// Targets without RVV keep the vector extension of the LHS.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu_features = "+avx2", target_triple = "x86_64-unknown-unknown-eabi-elf"}>
func.func @x86_i8_contract(%lhs_mem: memref<7xi8>, %rhs: vector<8x1xi8>,
    %acc: vector<7x8xi32>) -> vector<7x8xi32>
    attributes {hal.executable.target = #target} {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %read = vector.transfer_read %lhs_mem[%c0], %c0_i8 {in_bounds = [true]}
      : memref<7xi8>, vector<7xi8>
  %lhs = vector.shape_cast %read : vector<7xi8> to vector<7x1xi8>
  %0 = vector.contract {
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                       affine_map<(m, n, k) -> (n, k)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %lhs, %rhs, %acc
      : vector<7x1xi8>, vector<8x1xi8> into vector<7x8xi32>
  return %0 : vector<7x8xi32>
}
// CHECK-LABEL: func.func @x86_i8_contract
// CHECK:         vector.transfer_read {{.*}} : memref<7xi8>, vector<7xi8>
// CHECK:         arith.extsi {{.*}} : vector<7xi8> to vector<7xi32>
// CHECK-NOT:     memref.load
// CHECK:         return
