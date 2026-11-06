// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu --iree-opt-const-eval=false \
// RUN:   --compile-to=stream --mlir-print-ir-after=iree-stream-conversion \
// RUN:   -o /dev/null 2> %t
// RUN: FileCheck %s < %t
// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu --iree-opt-const-eval=false | \
// RUN: iree-run-module --device=local-task --device=local-task --module=- \
// RUN:   --function=main --input="2x3xf32=-1.5 0.25 0.5 1 2 -0.75" \
// RUN:   --expected_output="2x3xf32=-1.5 1.25 2.5 1 3 1.25" | \
// RUN: FileCheck %s --check-prefix=EXEC

// A composite without tensor inputs keeps its placement while constant
// evaluation is off.

// CHECK-LABEL: util.func private @placed.test.ramp(
// CHECK: stream.tensor.dispatch on(#hal.device.affinity<@npu>)

// EXEC: [SUCCESS]

func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.composite "test.ramp" {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @ramp
  } : () -> tensor<2x3xf32>
  %1 = stablehlo.add %x, %0 : tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}
func.func private @ramp() -> tensor<2x3xf32> {
  %0 = stablehlo.iota dim = 1 : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
