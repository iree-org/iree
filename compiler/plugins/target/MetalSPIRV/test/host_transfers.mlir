// RUN: iree-compile %s \
// RUN:   --iree-input-type=stablehlo --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=gpu=metal \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic --iree-hal-default-device=cpu \
// RUN:   --iree-metal-compile-to-metallib=false -o %t.vmfb

// A CPU input returned unchanged alongside a Metal result needs staging
// owned by Metal; an optimal CPU/GPU allocation cannot be lowered to the VM.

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
