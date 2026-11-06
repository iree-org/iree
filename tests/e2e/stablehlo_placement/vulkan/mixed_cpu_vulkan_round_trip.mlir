// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=gpu=vulkan \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic \
// RUN:   --iree-hal-default-device=cpu -o %t.vmfb
// RUN: iree-run-module --device=local-task --device=vulkan --module=%t.vmfb \
// RUN:   --function=main --input="4x3xf32=1 2 3 4 5 6 7 8 9 10 11 12" \
// RUN:   --expected_output="4x3xf32=1 2 3 7 8 9 13 14 15 19 20 21" \
// RUN:   --expected_output="4x3xf32=1 2 3 8 9 10 15 16 17 22 23 24" | \
// RUN: FileCheck %s
// RUN: iree-run-module --device=vulkan --device=local-task --module=%t.vmfb \
// RUN:   --function=main --input="4x3xf32=1 2 3 4 5 6 7 8 9 10 11 12" \
// RUN:   --expected_output="4x3xf32=1 2 3 7 8 9 13 14 15 19 20 21" \
// RUN:   --expected_output="4x3xf32=1 2 3 8 9 10 15 16 17 22 23 24" | \
// RUN: FileCheck %s

// A CPU composite feeds two GPU composites run back to back, and a CPU
// composite consumes the second: the data crosses to the GPU and back, and one
// result leaves from each device. Both device orders place the input and read
// the results on their owners.

// CHECK: [SUCCESS]

func.func @main(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %cpu = stablehlo.composite "test.zeroth" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %0 = stablehlo.composite "test.first" %cpu {
    composite_attributes = {iree.affinity = #hal.device.promise<@gpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %1 = stablehlo.composite "test.second" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@gpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %2 = stablehlo.composite "test.third" %1 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %1, %2 : tensor<4x3xf32>, tensor<4x3xf32>
}

func.func private @add_row_index(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.iota dim = 0 : tensor<4x3xf32>
  %1 = stablehlo.add %arg0, %0 : tensor<4x3xf32>
  return %1 : tensor<4x3xf32>
}
