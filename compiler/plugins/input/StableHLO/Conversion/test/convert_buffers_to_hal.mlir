// RUN: iree-opt --split-input-file --iree-stablehlo-convert-buffers-to-hal %s | FileCheck %s

// Marked allocations become HAL buffer views; the copy is a queue copy and the
// tensor imports the destination view.
// CHECK-LABEL: func.func @create_pin
// CHECK-SAME:    (%[[X:.+]]: tensor<3x5xf32>)
// CHECK:         %[[SRC:.+]] = hal.buffer_view.create {{.+}} shape([%{{.+}}, %{{.+}}]) type(%{{.+}})
// CHECK:         %[[DST:.+]] = hal.buffer_view.create {{.+}} shape([%{{.+}}, %{{.+}}]) type(%{{.+}})
// CHECK:         hal.device.queue.copy
// CHECK:         %[[TENSOR:.+]] = hal.tensor.import consume %[[DST]] : !hal.buffer_view -> tensor<3x5xf32>
// CHECK:         stablehlo.add %[[TENSOR]], %[[X]]
// CHECK-NOT:     memref.
func.func @create_pin(%arg0: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %alloc = memref.alloc() {iree.stablehlo.buffer} : memref<3x5xf32>
  %alloc_0 = memref.alloc() {iree.stablehlo.buffer} : memref<3x5xf32>
  memref.copy %alloc, %alloc_0 : memref<3x5xf32> to memref<3x5xf32>
  %0 = bufferization.to_tensor %alloc_0 restrict : memref<3x5xf32> to tensor<3x5xf32>
  memref.dealloc %alloc : memref<3x5xf32>
  %1 = stablehlo.add %0, %arg0 : tensor<3x5xf32>
  return %1 : tensor<3x5xf32>
}

// -----

// A module without marked buffers is left alone.
// CHECK-LABEL: func.func @unmarked
// CHECK:         memref.alloc() : memref<4x2xi32>
func.func @unmarked() -> memref<4x2xi32> {
  %alloc = memref.alloc() : memref<4x2xi32>
  return %alloc : memref<4x2xi32>
}

// -----

// A dimension query does not compromise the copied snapshot's immutability.
// CHECK-LABEL: func.func private @snapshot_dimension
// CHECK: hal.buffer_view.dim
// CHECK: hal.tensor.import
func.func private @snapshot_dimension(%source: memref<?xf32>, %size: index) -> (tensor<?xf32>, index) {
  %allocation = memref.alloc(%size) {iree.stablehlo.buffer} : memref<?xf32>
  memref.copy %source, %allocation : memref<?xf32> to memref<?xf32>
  %zero = arith.constant 0 : index
  %dimension = memref.dim %allocation, %zero : memref<?xf32>
  %snapshot = bufferization.to_tensor %allocation restrict : memref<?xf32> to tensor<?xf32>
  return %snapshot, %dimension : tensor<?xf32>, index
}
