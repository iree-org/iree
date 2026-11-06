// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu --compile-to=stream \
// RUN:   --mlir-print-ir-after=iree-stream-conversion -o /dev/null 2> %t
// RUN: FileCheck %s --check-prefix=SPLIT < %t
// RUN: FileCheck %s --check-prefix=CPU < %t
// RUN: FileCheck %s --check-prefix=NPU < %t
// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu | \
// RUN: iree-run-module --device=local-task --device=local-task --module=- \
// RUN:   --function=main --input="2x3xf32=-1.5 0.25 0.5 1 2 -0.75" \
// RUN:   --expected_output="2x3xf32=0.33469522 -0.3210064 -0.8243606 -2.718282 -14.778111 0.3542749" \
// RUN:   --expected_output="2x3xf32=0.049787063 1.6487216 2.7182817 7.389057 54.598145 0.22313015" \
// RUN:   --expected_output="2x3xf32=1.5 -0.25 -0.5 -1 -2 0.75" | \
// RUN: FileCheck %s --check-prefix=EXEC

// Two results of an NPU composite feed a CPU consumer, an NPU consumer and the
// function result.

// SPLIT-LABEL: util.func private @placed.test.split(
// SPLIT: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// SPLIT: util.return

// CPU-LABEL: util.func private @placed.test.mul_cpu(
// CPU: stream.async.transfer {{.+}} from(#hal.device.affinity<@npu>) -> to(#hal.device.affinity<@cpu>)
// CPU: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)

// NPU-LABEL: util.func private @placed.test.mul_npu(
// NPU-NOT: stream.async.transfer
// NPU: stream.tensor.dispatch on(#hal.device.affinity<@npu>)

// EXEC: [SUCCESS]

func.func @main(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) {
  %pair:2 = stablehlo.composite "test.split" %x {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @split
  } : (tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>)
  %on_cpu = stablehlo.composite "test.mul_cpu" %pair#0, %pair#1 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @mul
  } : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %on_npu = stablehlo.composite "test.mul_npu" %pair#1, %pair#1 {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @mul
  } : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %on_cpu, %on_npu, %pair#0 : tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>
}
func.func private @split(%arg0: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  %0 = stablehlo.negate %arg0 : tensor<2x3xf32>
  %1 = stablehlo.exponential %arg0 : tensor<2x3xf32>
  return %0, %1 : tensor<2x3xf32>, tensor<2x3xf32>
}
func.func private @mul(%arg0: tensor<2x3xf32>, %arg1: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
