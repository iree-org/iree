// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o %t
// RUN: FileCheck %s --check-prefix=CPU --implicit-check-not='hal.device.resolve :' < %t
// RUN: FileCheck %s --check-prefix=NPU --implicit-check-not='hal.device.resolve :' < %t

// The shared helper gains its caller's placement before physical allocations
// resolve their device. The default CPU device must not capture the NPU copy.
func.func @run(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
  %cpu = stablehlo.composite "test.cpu_buffer" %input {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @buffer_helper
  } : (tensor<4xi32>) -> tensor<4xi32>
  %npu = stablehlo.composite "test.npu_buffer" %input {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @buffer_helper
  } : (tensor<4xi32>) -> tensor<4xi32>
  return %cpu, %npu : tensor<4xi32>, tensor<4xi32>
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
// CPU: hal.device.resolve on(#hal.device.affinity<@cpu>)
// CPU: hal.allocator.allocate
// CPU: util.return

// NPU-LABEL: util.func private @buffer_helper{{.*}}attributes {stream.affinity = #hal.device.promise<@npu>}
// NPU: hal.device.resolve on(#hal.device.affinity<@npu>)
// NPU: hal.allocator.allocate
// NPU: util.return
