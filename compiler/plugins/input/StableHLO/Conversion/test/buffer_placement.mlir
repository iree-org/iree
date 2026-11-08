// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o %t
// RUN: FileCheck %s --check-prefix=CPU --implicit-check-not='stream.context.resolve :' < %t
// RUN: FileCheck %s --check-prefix=NPU --implicit-check-not='stream.context.resolve :' < %t
// RUN: FileCheck %s --check-prefix=OPTIMAL --implicit-check-not='stream.context.resolve :' < %t

// The shared helper gains its caller's placement before physical allocations
// resolve their device. The NPU-first optimal set must survive until the shared
// context resolver can select its device.
func.func @run(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
  %cpu = stablehlo.composite "test.cpu_buffer" %input {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @buffer_helper
  } : (tensor<4xi32>) -> tensor<4xi32>
  %npu = stablehlo.composite "test.npu_buffer" %input {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @buffer_helper
  } : (tensor<4xi32>) -> tensor<4xi32>
  %optimal = stablehlo.composite "test.optimal_buffer" %input {
    composite_attributes = {iree.affinity = #hal.device.optimal<[#hal.device.promise<@npu>, #hal.device.promise<@cpu>]>},
    decomposition = @buffer_helper
  } : (tensor<4xi32>) -> tensor<4xi32>
  return %cpu, %npu, %optimal : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
}

func.func private @buffer_helper(%input: tensor<4xi32>) -> tensor<4xi32> {
  %buffer = stablehlo.custom_call @Pin(%input) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true
  } : (tensor<4xi32>) -> memref<4xi32>
  %tensor = stablehlo.custom_call @Unpin(%buffer) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true
  } : (memref<4xi32>) -> tensor<4xi32>
  return %tensor : tensor<4xi32>
}

// CPU-LABEL: util.func private @buffer_helper{{.*}}attributes {stream.affinity = #hal.device.promise<@cpu>}
// CPU: stream.context.resolve on(#hal.device.promise<@cpu>)
// CPU: hal.allocator.allocate
// CPU: util.return

// NPU-LABEL: util.func private @buffer_helper{{.*}}attributes {stream.affinity = #hal.device.promise<@npu>}
// NPU: stream.context.resolve on(#hal.device.promise<@npu>)
// NPU: hal.allocator.allocate
// NPU: util.return

// OPTIMAL-LABEL: util.func private @buffer_helper{{.*}}attributes {stream.affinity = #hal.device.optimal<[#hal.device.promise<@npu>, #hal.device.promise<@cpu>]>}
// OPTIMAL: stream.context.resolve on(#hal.device.optimal<[#hal.device.promise<@npu>, #hal.device.promise<@cpu>]>)
// OPTIMAL: hal.allocator.allocate
// OPTIMAL: util.return
