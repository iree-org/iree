// RUN: iree-compile --split-input-file --iree-input-type=stablehlo \
// RUN:   --compile-to=stream --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --mlir-print-ir-after=iree-stream-conversion %s -o /dev/null 2> %t.one
// RUN: FileCheck %s --check-prefix=ONE < %t.one
// RUN: iree-compile --split-input-file --iree-input-type=stablehlo \
// RUN:   --compile-to=stream --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] --iree-hal-default-device=cpu \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --mlir-print-ir-after=iree-stream-conversion %s -o /dev/null 2> %t.two
// RUN: FileCheck %s --check-prefix=TWO < %t.two

// One device: the default is the only device and placement adds nothing.
// ONE: module attributes {stream.affinity.default = #hal.device.affinity<@__device_0>}
// ONE-NEXT: util.global private @__device_0
// ONE-NOT: util.global private @
// ONE-LABEL: util.func public @unannotated
// ONE: stream.tensor.dispatch on(#hal.device.affinity<@__device_0>)

// Two flag devices: the late assignment adds no device, and the unused @npu
// global is gone by Stream conversion.
// TWO: module attributes {stream.affinity.default = #hal.device.affinity<@cpu>}
// TWO-NEXT: util.global private @cpu
// TWO-NOT: util.global private @
// TWO-LABEL: util.func public @unannotated
// TWO: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
func.func @unannotated(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.exponential %arg0 : tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}

// -----

// The module default overrides --iree-hal-default-device.
// TWO: module attributes {stream.affinity.default = #hal.device.affinity<@npu>}
// TWO-LABEL: util.func public @module_default
// TWO: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
module attributes {hal.device.default = "npu"} {
  func.func @module_default(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
    %0 = stablehlo.exponential %arg0 : tensor<4x3xf32>
    return %0 : tensor<4x3xf32>
  }
}

// -----

// Module targets override the flags: @cpu is absent, so its composite
// decomposes; @npu is declared, so its composite is placed.
// TWO: module attributes {stream.affinity.default = #hal.device.affinity<@npu>}
// TWO-NEXT: util.global private @npu
// TWO-NOT: util.global private @
// TWO-LABEL: util.func public @module_targets
// TWO-NOT: placed.test.on_cpu
// TWO: util.call @placed.test.on_npu(
// TWO-LABEL: util.func private @placed.test.on_npu(
// TWO: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
module attributes {
  hal.device.default = "npu",
  hal.device.targets = {npu = #hal.device.alias<"local"> : !hal.device}
} {
  func.func @module_targets(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
    %0 = stablehlo.composite "test.on_cpu" %arg0 {
      composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
      decomposition = @reference
    } : (tensor<4x3xf32>) -> tensor<4x3xf32>
    %1 = stablehlo.composite "test.on_npu" %arg0 {
      composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
      decomposition = @reference
    } : (tensor<4x3xf32>) -> tensor<4x3xf32>
    return %0, %1 : tensor<4x3xf32>, tensor<4x3xf32>
  }
  func.func private @reference(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
    %0 = stablehlo.exponential %arg0 : tensor<4x3xf32>
    return %0 : tensor<4x3xf32>
  }
}

// -----

// Two placed composites of one name get one wrapper each.
// TWO-LABEL: util.func public @placed_twice
// TWO-DAG: util.call @placed.test.twice(
// TWO-DAG: util.call @placed.test.twice_0(
module attributes {
  hal.device.default = "npu",
  hal.device.targets = {npu = #hal.device.alias<"local"> : !hal.device}
} {
  func.func @placed_twice(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
    %0 = stablehlo.composite "test.twice" %arg0 {
      composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
      decomposition = @reference
    } : (tensor<4x3xf32>) -> tensor<4x3xf32>
    %1 = stablehlo.composite "test.twice" %0 {
      composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
      decomposition = @reference
    } : (tensor<4x3xf32>) -> tensor<4x3xf32>
    return %0, %1 : tensor<4x3xf32>, tensor<4x3xf32>
  }
  func.func private @reference(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
    %0 = stablehlo.exponential %arg0 : tensor<4x3xf32>
    return %0 : tensor<4x3xf32>
  }
}
