// RUN: not iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s

// A present device keeps its placement: computation the placed code cannot
// hold is diagnosed.
// CHECK: error: 'func.call' op opaque tensor call in placed computation
func.func @unsupported(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.composite "test.opaque" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @opaque_impl
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @opaque_impl(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = call @host_kernel(%arg0) : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @host_kernel(tensor<4x3xf32>) -> tensor<4x3xf32>
