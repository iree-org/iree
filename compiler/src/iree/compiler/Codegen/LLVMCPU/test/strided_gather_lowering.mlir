// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering,canonicalize))' --split-input-file %s | FileCheck %s --implicit-check-not=vector.gather
// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering,canonicalize),iree-convert-to-llvm)' --split-input-file %s | FileCheck %s --check-prefix=LLVM --implicit-check-not=vector.gather --implicit-check-not=unrealized_conversion_cast

// Strided rank-one bases with dynamic offsets must lower to conditional scalar
// loads. Each active lane applies the gather's base offset and the memref layout.
func.func private @gather_static_stride(%buffer: memref<?xf32, strided<[3], offset: ?>>, %offset: index, %indices: vector<2xindex>, %mask: vector<2xi1>, %pass: vector<2xf32>) -> vector<2xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass alignment = 16 : memref<?xf32, strided<[3], offset: ?>>, vector<2xindex>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  return %result : vector<2xf32>
}
// CHECK-LABEL: func.func private @gather_static_stride(
// CHECK-SAME: %[[BUF:[^:]+]]: memref<?xf32, strided<[3], offset: ?>>, %[[OFFSET:[^:]+]]: index, %[[INDICES:[^:]+]]: vector<2xindex>, %[[MASK:[^:]+]]: vector<2xi1>
// CHECK-DAG: %[[COND:.+]] = vector.extract %[[MASK]][0]
// CHECK-DAG: %[[INDEX:.+]] = vector.extract %[[INDICES]][0]
// CHECK: %[[ADDRESS:.+]] = arith.addi %[[OFFSET]], %[[INDEX]]
// CHECK: scf.if %[[COND]]
// CHECK-NEXT: memref.load %[[BUF]][%[[ADDRESS]]] alignment(16)

// -----
func.func private @gather_dynamic_stride(%buffer: memref<?xf32, strided<[?], offset: ?>>, %offset: index, %indices: vector<2xi32>, %mask: vector<2xi1>, %pass: vector<2xf32>) -> vector<2xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<?xf32, strided<[?], offset: ?>>, vector<2xi32>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  return %result : vector<2xf32>
}
// CHECK-LABEL: func.func private @gather_dynamic_stride(
// CHECK: memref.load {{.*}} : memref<?xf32, strided<[?], offset: ?>>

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
// CHECK-SAME: %[[BUF:[^:]+]]: memref<4xf32, strided<[3], offset: ?>>, %[[PASS:[^:]+]]: vector<2xf32>
// CHECK-NOT: memref.load
// CHECK: %[[ONE:.+]] = arith.constant 1 : index
// CHECK-NEXT: %[[VALUE:.+]] = memref.load %[[BUF]][%[[ONE]]]
// CHECK-NEXT: %[[RESULT:.+]] = vector.insert %[[VALUE]], %[[PASS]] [0]
// CHECK-NEXT: return %[[RESULT]]

// -----
func.func private @gather_single_lane(%buffer: memref<?xf32, strided<[3], offset: ?>>, %offset: index, %indices: vector<1xindex>, %mask: vector<1xi1>, %pass: vector<1xf32>) -> vector<1xf32> {
  %result = vector.gather %buffer[%offset] [%indices], %mask, %pass : memref<?xf32, strided<[3], offset: ?>>, vector<1xindex>, vector<1xi1>, vector<1xf32> into vector<1xf32>
  return %result : vector<1xf32>
}
// LLVM-LABEL: llvm.func @gather_single_lane(
// LLVM: llvm.load {{.*}} : !llvm.ptr -> f32
