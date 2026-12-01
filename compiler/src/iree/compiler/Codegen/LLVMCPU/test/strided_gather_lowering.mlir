// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering,canonicalize))' --split-input-file %s | FileCheck %s --implicit-check-not=vector.gather
// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering,canonicalize),iree-convert-to-llvm)' --split-input-file %s | FileCheck %s --check-prefix=LLVM --implicit-check-not=vector.gather --implicit-check-not=unrealized_conversion_cast

// Strided rank-one bases with dynamic offsets must lower to conditional scalar
// loads. Each active lane applies the gather's base offset and the memref layout.
func.func private @gather_static_stride(%buffer: memref<?xf32, strided<[3], offset: ?>>, %offset: index, %indices: vector<2xindex>, %mask: vector<2xi1>, %pass: vector<2xf32>) -> vector<2xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass alignment = 4 : memref<?xf32, strided<[3], offset: ?>>, vector<2xindex>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  return %result : vector<2xf32>
}
// CHECK-LABEL: func.func private @gather_static_stride(
// CHECK-SAME: %[[BUF:[^:]+]]: memref<?xf32, strided<[3], offset: ?>>
// CHECK-SAME: %[[OFFSET:[^:]+]]: index, %[[INDICES:[^:]+]]: vector<2xindex>, %[[MASK:[^:]+]]: vector<2xi1>, %[[PASS:[^:]+]]: vector<2xf32>
// CHECK: %[[COND0:.+]] = vector.extract %[[MASK]][0]
// CHECK: %[[INDEX0:.+]] = vector.extract %[[INDICES]][0]
// CHECK: %[[ADDRESS0:.+]] = arith.addi %[[OFFSET]], %[[INDEX0]]
// CHECK: %[[RESULT0:.+]] = scf.if %[[COND0]]
// CHECK-NEXT: %[[VALUE0:.+]] = memref.load %[[BUF]][%[[ADDRESS0]]] alignment(4)
// CHECK-NEXT: %[[INSERT0:.+]] = vector.insert %[[VALUE0]], %[[PASS]] [0]
// CHECK-NEXT: scf.yield %[[INSERT0]]
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[PASS]]
// CHECK: %[[COND1:.+]] = vector.extract %[[MASK]][1]
// CHECK: %[[INDEX1:.+]] = vector.extract %[[INDICES]][1]
// CHECK: %[[ADDRESS1:.+]] = arith.addi %[[OFFSET]], %[[INDEX1]]
// CHECK: scf.if %[[COND1]]
// CHECK-NEXT: %[[VALUE1:.+]] = memref.load %[[BUF]][%[[ADDRESS1]]] alignment(4)
// CHECK-NEXT: vector.insert %[[VALUE1]], %[[RESULT0]] [1]
// LLVM-LABEL: llvm.func @gather_static_stride(
// LLVM: llvm.cond_br
// LLVM: llvm.mul
// LLVM: llvm.load {{.*}} <alignment = 4> : !llvm.ptr -> f32
// LLVM: llvm.cond_br
// LLVM: llvm.load {{.*}} <alignment = 4> : !llvm.ptr -> f32

// -----
func.func private @gather_dynamic_stride(%buffer: memref<?xf32, strided<[?], offset: ?>>, %offset: index, %indices: vector<2xi32>, %mask: vector<2xi1>, %pass: vector<2xf32>) -> vector<2xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<?xf32, strided<[?], offset: ?>>, vector<2xi32>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  return %result : vector<2xf32>
}
// CHECK-LABEL: func.func private @gather_dynamic_stride(
// CHECK: arith.index_cast {{.*}} : vector<2xi32> to vector<2xindex>
// CHECK: scf.if
// CHECK-NEXT: memref.load {{.*}} : memref<?xf32, strided<[?], offset: ?>>
// CHECK: } else {
// CHECK-NEXT: scf.yield
// CHECK: scf.if
// CHECK-NEXT: memref.load {{.*}} : memref<?xf32, strided<[?], offset: ?>>
// LLVM-LABEL: llvm.func @gather_dynamic_stride(
// LLVM: llvm.cond_br
// LLVM: llvm.mul
// LLVM: llvm.load {{.*}} : !llvm.ptr -> f32
// LLVM: llvm.cond_br
// LLVM: llvm.load {{.*}} : !llvm.ptr -> f32

// -----
// Masked lanes may have out-of-bounds indices and must preserve passthrough.
func.func private @gather_masked_oob(%buffer: memref<4xf32, strided<[3], offset: ?>>, %pass: vector<2xf32>) -> vector<2xf32> {
  %offset = arith.constant 0 : index
  %indices = arith.constant dense<[1, 100000]> : vector<2xindex>
  %mask = arith.constant dense<[true, false]> : vector<2xi1>
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<4xf32, strided<[3], offset: ?>>, vector<2xindex>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  return %result : vector<2xf32>
}
// CHECK-LABEL: func.func private @gather_masked_oob(
// CHECK-SAME: %[[PASS:[^:]+]]: vector<2xf32>
// CHECK: %[[VALUE:.+]] = memref.load
// CHECK-NEXT: %[[RESULT:.+]] = vector.insert %[[VALUE]], %[[PASS]] [0]
// CHECK-NEXT: return %[[RESULT]] : vector<2xf32>
// LLVM-LABEL: llvm.func @gather_masked_oob(
// LLVM: llvm.load
// LLVM-NOT: llvm.load
// LLVM: llvm.return


// -----

func.func private @gather_single_lane(%buffer: memref<?xf32, strided<[3], offset: ?>>, %offset: index, %indices: vector<1xindex>, %mask: vector<1xi1>, %pass: vector<1xf32>) -> vector<1xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<?xf32, strided<[3], offset: ?>>, vector<1xindex>, vector<1xi1>, vector<1xf32> into vector<1xf32>
  return %result : vector<1xf32>
}
// CHECK-LABEL: func.func private @gather_single_lane(
// CHECK: scf.if
// CHECK-NEXT: memref.load {{.*}} : memref<?xf32, strided<[3], offset: ?>>
// LLVM-LABEL: llvm.func @gather_single_lane(
// LLVM: llvm.cond_br
// LLVM: llvm.load {{.*}} : !llvm.ptr -> f32
