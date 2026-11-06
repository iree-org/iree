// RUN: iree-compile --iree-input-type=stablehlo --compile-to=stream \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu \
// RUN:   --mlir-print-ir-after=iree-stream-conversion %s -o /dev/null 2> %t
// RUN: FileCheck %s --check-prefix=MAIN \
// RUN:   --implicit-check-not='affinity<@dsp>' \
// RUN:   --implicit-check-not=placed.test.third < %t
// RUN: FileCheck %s --check-prefix=REMARK < %t
// RUN: FileCheck %s --check-prefix=CPU < %t
// RUN: FileCheck %s --check-prefix=NPU < %t
// RUN: FileCheck %s --check-prefix=TUPLE < %t
// RUN: iree-compile --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-target-device=npu=local[1] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-hal-default-device=cpu \
// RUN:   %s -o /dev/null

// Two composites share one decomposition under different placements; the
// third names an absent device and decomposes in @main.

// REMARK: remark: composite 'test.third' version 0 requested #hal.device.promise<@dsp>; missing #hal.device.promise<@dsp>; decomposing in the enclosing placement context{{$}}
// REMARK-NOT: remark:

// MAIN-LABEL: util.func public @main
// MAIN: util.call @placed.test.first(
// MAIN: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
// MAIN: util.call @placed.test.second(
// MAIN: stream.tensor.dispatch

// CPU-LABEL: util.func private @placed.test.first(
// CPU: stream.tensor.dispatch on(#hal.device.affinity<@cpu>)
// CPU: util.return

// NPU-LABEL: util.func private @placed.test.second(
// NPU: stream.async.transfer {{.+}} from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@npu>)
// NPU: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// NPU: util.return
func.func @main(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %0 = stablehlo.composite "test.first" %arg0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@cpu>},
    decomposition = @reference
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %1 = stablehlo.exponential %0 : tensor<4x3xf32>
  %2 = stablehlo.composite "test.second" %1 {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @reference
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %3 = stablehlo.composite "test.third" %2 {
    composite_attributes = {iree.affinity = #hal.device.promise<@dsp>},
    decomposition = @reference
  } : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %2, %3 : tensor<4x3xf32>, tensor<4x3xf32>
}
func.func private @reference(%arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %0 = stablehlo.iota dim = 0 : tensor<4x3xf32>
  %1 = stablehlo.add %arg0, %0 : tensor<4x3xf32>
  return %1 : tensor<4x3xf32>
}

// A tuple-valued wrapper is called with the tuple's leaves.

// TUPLE-LABEL: util.func public @pair
// TUPLE: util.call @placed.test.swap({{.+}}) : (!stream.resource<*>, index, !stream.resource<*>, index) -> (!stream.resource<*>, index, !stream.resource<*>, index)
// TUPLE-LABEL: util.func private @placed.test.swap(
// TUPLE: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// TUPLE: stream.tensor.dispatch on(#hal.device.affinity<@npu>)
// TUPLE: util.return
func.func @pair(%arg0: tensor<4x3xf32>, %arg1: tensor<2x5xi32>) -> (tensor<4x3xf32>, tensor<2x5xi32>) {
  %0 = stablehlo.tuple %arg0, %arg1 : tuple<tensor<4x3xf32>, tensor<2x5xi32>>
  %1 = stablehlo.composite "test.swap" %0 {
    composite_attributes = {iree.affinity = #hal.device.promise<@npu>},
    decomposition = @pair_reference
  } : (tuple<tensor<4x3xf32>, tensor<2x5xi32>>) -> tuple<tensor<4x3xf32>, tensor<2x5xi32>>
  %2 = stablehlo.get_tuple_element %1[0] : (tuple<tensor<4x3xf32>, tensor<2x5xi32>>) -> tensor<4x3xf32>
  %3 = stablehlo.get_tuple_element %1[1] : (tuple<tensor<4x3xf32>, tensor<2x5xi32>>) -> tensor<2x5xi32>
  return %2, %3 : tensor<4x3xf32>, tensor<2x5xi32>
}
func.func private @pair_reference(%arg0: tuple<tensor<4x3xf32>, tensor<2x5xi32>>) -> tuple<tensor<4x3xf32>, tensor<2x5xi32>> {
  %0 = stablehlo.get_tuple_element %arg0[0] : (tuple<tensor<4x3xf32>, tensor<2x5xi32>>) -> tensor<4x3xf32>
  %1 = stablehlo.get_tuple_element %arg0[1] : (tuple<tensor<4x3xf32>, tensor<2x5xi32>>) -> tensor<2x5xi32>
  %2 = stablehlo.exponential %0 : tensor<4x3xf32>
  %3 = stablehlo.add %1, %1 : tensor<2x5xi32>
  %4 = stablehlo.tuple %2, %3 : tuple<tensor<4x3xf32>, tensor<2x5xi32>>
  return %4 : tuple<tensor<4x3xf32>, tensor<2x5xi32>>
}
