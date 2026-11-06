// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=gpu=vulkan \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic \
// RUN:   --iree-hal-default-device=cpu -o %t.vmfb
// RUN: iree-check-module --device=local-task --device=vulkan --module=%t.vmfb | FileCheck %s
// RUN: iree-check-module --device=vulkan --device=local-task --module=%t.vmfb | FileCheck %s

// The check harness reads a GPU result and a CPU result on their owners.

// CHECK: [  PASSED  ] 1 test.

func.func @mixed_results() {
  %input = util.unfoldable_constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]> : tensor<4x3xf32>
  %gpu = stablehlo.composite "test.gpu" %input {
    composite_attributes = {iree.affinity = #hal.device.promise<@gpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %cpu = stablehlo.composite "test.cpu" %gpu {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @add_row_index
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  check.expect_eq_const(%gpu, dense<[[1.0, 2.0, 3.0], [5.0, 6.0, 7.0], [9.0, 10.0, 11.0], [13.0, 14.0, 15.0]]> : tensor<4x3xf32>) : tensor<4x3xf32>
  check.expect_eq_const(%cpu, dense<[[1.0, 2.0, 3.0], [6.0, 7.0, 8.0], [11.0, 12.0, 13.0], [16.0, 17.0, 18.0]]> : tensor<4x3xf32>) : tensor<4x3xf32>
  return
}

func.func private @add_row_index(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.iota dim = 0 : tensor<4x3xf32>
  %1 = stablehlo.add %arg0, %0 : tensor<4x3xf32>
  return %1 : tensor<4x3xf32>
}
