// RUN: iree-compile --iree-input-type=stablehlo --compile-to=stream \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] --iree-hal-default-device=npu \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --mlir-print-ir-after=iree-stream-conversion %s -o /dev/null 2> %t
// RUN: FileCheck %s --check-prefix=EXP < %t
// RUN: FileCheck %s --check-prefix=ADD < %t
// RUN: FileCheck %s --check-prefix=MUL < %t
// RUN: iree-compile --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] --iree-hal-default-device=npu \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o /dev/null

// exp@cpu -> add@npu -> multiply@cpu under an @npu default: CPU work must be
// placed explicitly, and each placement holds against the default.

// EXP-LABEL: util.func private @placed.test.exp(
// EXP: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)

// ADD-LABEL: util.func private @placed.test.add(
// ADD: stream.async.transfer {{.+}} from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@npu>)
// ADD: stream.tensor.dispatch on(#hal.device.affinity<@npu>)

// MUL-LABEL: util.func private @placed.test.multiply(
// MUL: stream.async.transfer {{.+}} from(#hal.device.affinity<@npu>) -> to(#hal.device.affinity<@cpu>)
// MUL: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
func.func @surround(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.composite "test.exp" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @exp
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %1 = stablehlo.composite "test.add" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @add
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %2 = stablehlo.composite "test.multiply" %1, %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @multiply
  } : (tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<4x3xf32>
  return %2 : tensor<4x3xf32>
}
func.func private @exp(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.exponential %arg0 : tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @add(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.add %arg0, %arg0 : tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @multiply(%arg0: tensor<4x3xf32>, %arg1: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
