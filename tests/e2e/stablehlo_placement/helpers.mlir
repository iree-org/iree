// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu --compile-to=stream \
// RUN:   --mlir-print-ir-after=iree-stream-conversion -o /dev/null 2> %t
// RUN: FileCheck %s --check-prefix=A < %t
// RUN: FileCheck %s --check-prefix=B < %t
// RUN: FileCheck %s --check-prefix=C < %t
// RUN: FileCheck %s --check-prefix=CHILD < %t
// RUN: iree-compile %s --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu | \
// RUN: iree-run-module --device=local-task --device=local-task --module=- \
// RUN:   --function=main --input="2x3xf32=-1.5 0.25 0.5 1 2 -0.75" \
// RUN:   --expected_output="2x3xf32=2.25 0.0625 0.25 1 4 0.5625" \
// RUN:   --expected_output="2x3xf32=2.25 0.0625 0.25 1 4 0.5625" \
// RUN:   --expected_output="2x3xf32=9.487736 1.0644945 1.2840255 2.718282 54.59815 1.7550546" \
// RUN:   --expected_output="2x3xf32=2.25 0.0625 0.25 1 4 0.5625" | \
// RUN: FileCheck %s --check-prefix=EXEC

// RUN: iree-compile %s --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-target-backends=llvm-cpu | FileCheck %s --check-prefix=TARGETS

// Explicit names retain their placements even when legacy backends are set.
// TARGETS: module attributes {hal.device.targets = {cpu = #hal.device.alias<"local"[0]> : !hal.device, npu = #hal.device.alias<"local"[1]> : !hal.device}}

// The three affinity forms over one decomposition whose retained helper is
// shared with an unplaced call; a nested CPU child under an NPU parent.

// A-LABEL: util.func private @placed.test.scale_a(
// A: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
// A: util.return

// B-LABEL: util.func private @placed.test.scale_b(
// B: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// B: util.return

// C-LABEL: util.func private @placed.test.scale_c(
// C: stream.tensor.dispatch on(#hal.device.optimal<[#hal.device.affinity<@npu>]>)
// C: util.call @placed.test.exp_cpu(
// C: util.return

// CHILD-LABEL: util.func private @placed.test.exp_cpu(
// CHILD: stream.async.transfer {{.+}} from(#hal.device.optimal<[#hal.device.affinity<@npu>]>) -> to(#hal.device.affinity<@cpu>)
// CHILD: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)

// EXEC: [SUCCESS]

func.func @main(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) {
  // One decomposition under three affinity forms, and once unplaced.
  %a = stablehlo.composite "test.scale_a" %x {
    composite_attributes = {iree.affinity = #hal.device.affinity<@cpu>},
    decomposition = @scale
  } : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %b = stablehlo.composite "test.scale_b" %x {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @scale
  } : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %c = stablehlo.composite "test.scale_c" %x {
    composite_attributes = {iree.affinity = #hal.device.optimal<[#hal.device.affinity<@npu>]>},
    decomposition = @nested
  } : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %d = func.call @helper(%x) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %a, %b, %c, %d : tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>
}
// The retained helper: no_inline keeps it a function, so it is cloned per
// placement.
func.func private @scale(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = func.call @helper(%arg0) <{no_inline}> : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @helper(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.multiply %arg0, %arg0 : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
// An NPU decomposition with an explicitly CPU child; its own helper inherits
// the NPU placement.
func.func private @nested(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = func.call @helper(%arg0) <{no_inline}> : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %1 = stablehlo.composite "test.exp_cpu" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @exp
  } : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}
func.func private @exp(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.exponential %arg0 : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
