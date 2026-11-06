// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=gpu=vulkan \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic \
// RUN:   --iree-hal-default-device=cpu -o %t.vmfb
// RUN: iree-run-module --device=local-task --device=vulkan --module=%t.vmfb \
// RUN:   --function=main --input="4x3xf32=1 2 3 4 5 6 7 8 9 10 11 12" \
// RUN:   --expected_output="4x3xf32=1 2 3 4 5 6 7 8 9 10 11 12" \
// RUN:   --expected_output="4x3xf32=1 2 3 6 7 8 11 12 13 16 17 18" | \
// RUN: FileCheck %s
// RUN: iree-run-module --device=vulkan --device=local-task --module=%t.vmfb \
// RUN:   --function=main --input="4x3xf32=1 2 3 4 5 6 7 8 9 10 11 12" \
// RUN:   --expected_output="4x3xf32=1 2 3 4 5 6 7 8 9 10 11 12" \
// RUN:   --expected_output="4x3xf32=1 2 3 6 7 8 11 12 13 16 17 18" | \
// RUN: FileCheck %s

// The argument, placed on the CPU, is also returned unchanged: its host
// buffer is read where it is, whichever device is listed first.

// CHECK: [SUCCESS]

func.func @main(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %0 = stablehlo.composite "test.cpu" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %1 = stablehlo.composite "test.gpu" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@gpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %arg0, %1 : tensor<4x3xf32>, tensor<4x3xf32>
}
func.func private @add_row_index(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.iota dim = 0 : tensor<4x3xf32>
  %1 = stablehlo.add %arg0, %0 : tensor<4x3xf32>
  return %1 : tensor<4x3xf32>
}
