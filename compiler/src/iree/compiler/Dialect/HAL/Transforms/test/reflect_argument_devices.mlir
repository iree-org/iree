// RUN: iree-opt --split-input-file --iree-hal-reflect-argument-devices %s | FileCheck %s

// Each buffer argument reports the device its import resolves to; scalars and
// arguments imported on two devices report none.

util.global private @cpu : !hal.device
util.global private @gpu : !hal.device

// CHECK-LABEL: util.func public @main(
//  CHECK-SAME: iree.reflection = {iree.abi.argument_devices = "main$argument_devices", iree.abi.declaration = "sync func @main"}
util.func public @main(%lhs: !hal.buffer_view, %scale: i32, %rhs: !hal.buffer_view, %shared: !hal.buffer_view) attributes {
  iree.abi.stub,
  iree.reflection = {iree.abi.declaration = "sync func @main"}
} {
  %c48 = arith.constant 48 : index
  %c24 = arith.constant 24 : index
  %lhs_resource = stream.tensor.import on(#hal.device.affinity<@gpu>) %lhs : !hal.buffer_view -> tensor<4x3xf32> in !stream.resource<external>{%c48}
  %rhs_resource = stream.tensor.import on(#hal.device.affinity<@cpu>) %rhs : !hal.buffer_view -> tensor<2x3xf32> in !stream.resource<external>{%c24}
  %shared_cpu = stream.tensor.import on(#hal.device.affinity<@cpu>) %shared : !hal.buffer_view -> tensor<2x3xf32> in !stream.resource<external>{%c24}
  %shared_gpu = stream.tensor.import on(#hal.device.affinity<@gpu>) %shared : !hal.buffer_view -> tensor<2x3xf32> in !stream.resource<external>{%c24}
  util.return
}

// CHECK-LABEL: util.func public @main$argument_devices() -> (!hal.device, !hal.device, !hal.device, !hal.device)
//   CHECK-DAG:   %[[GPU:.+]] = hal.device.resolve on(#hal.device.affinity<@gpu>) : !hal.device
//   CHECK-DAG:   %[[CPU:.+]] = hal.device.resolve on(#hal.device.affinity<@cpu>) : !hal.device
//   CHECK-DAG:   %[[NONE:.+]] = util.null : !hal.device
//       CHECK:   util.return %[[GPU]], %[[NONE]], %[[CPU]], %[[NONE]]

// -----

// A module with one device keeps its reflection unchanged.

util.global private @cpu : !hal.device

// CHECK-LABEL: util.func public @single(
//  CHECK-SAME: iree.reflection = {iree.abi.declaration = "sync func @single"}
//   CHECK-NOT: argument_devices
util.func public @single(%arg: !hal.buffer_view) attributes {
  iree.abi.stub,
  iree.reflection = {iree.abi.declaration = "sync func @single"}
} {
  %c48 = arith.constant 48 : index
  %resource = stream.tensor.import on(#hal.device.affinity<@cpu>) %arg : !hal.buffer_view -> tensor<4x3xf32> in !stream.resource<external>{%c48}
  util.return
}
