// RUN: not iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s

// Strict policy turns the absent-device fallback into an error.
// CHECK: error: composite 'test.negate' version 1 requested #hal.device.promise<@dsp>; missing #hal.device.promise<@dsp>; no requested device is available and 'iree.stablehlo.placement_policy' is "strict"
// CHECK-NOT: remark:
module attributes {iree.stablehlo.placement_policy = "strict"} {
  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.composite "test.negate" %arg0 {
      composite_attributes = {iree.affinity = #hal.device.promise<@dsp>},
      decomposition = @negate, version = 1 : i32
    } : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
  func.func private @negate(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.negate %arg0 : tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
}
