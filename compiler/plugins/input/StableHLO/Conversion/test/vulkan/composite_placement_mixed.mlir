// RUN: iree-compile --iree-input-type=stablehlo --compile-to=stream \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=gpu=vulkan \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-cpu=generic \
// RUN:   --iree-hal-default-device=cpu %s | FileCheck %s

// Two composites placed on the GPU run there back to back, with no transfer
// between them; a CPU-placed consumer of the second takes it through staging
// the GPU owns, one copy on each device, and each result leaves from the
// device that produced it.

// CHECK-LABEL: util.func public @main
//       CHECK:   stream.tensor.import on(#hal.device.affinity<@gpu>)
//       CHECK:   stream.cmd.execute on(#hal.device.affinity<@gpu>)
//   CHECK-NOT:     stream.cmd.copy
//       CHECK:     stream.cmd.dispatch
//   CHECK-NOT:     stream.cmd.copy
//       CHECK:     stream.cmd.dispatch
//       CHECK:     stream.cmd.copy
//       CHECK:   stream.cmd.execute on(#hal.device.affinity<@cpu>)
//       CHECK:     stream.cmd.copy
//       CHECK:     stream.cmd.dispatch
//       CHECK:   stream.tensor.export on(#hal.device.affinity<@gpu>)
//       CHECK:   stream.tensor.export on(#hal.device.affinity<@cpu>)
func.func @main(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %0 = stablehlo.composite "test.first" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@gpu>},
    decomposition = @reference
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %1 = stablehlo.composite "test.second" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@gpu>},
    decomposition = @reference
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %2 = stablehlo.composite "test.third" %1 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @reference
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %1, %2 : tensor<4x3xf32>, tensor<4x3xf32>
}
func.func private @reference(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.iota dim = 0 : tensor<4x3xf32>
  %1 = stablehlo.add %arg0, %0 : tensor<4x3xf32>
  return %1 : tensor<4x3xf32>
}
