// RUN: iree-opt --split-input-file --iree-hal-conversion %s | FileCheck %s

util.global private @device : !hal.device

// Even checks that already hold buffer views need the device import argument.
// CHECK-LABEL: util.func public @implicit_device
// CHECK-SAME: (%[[LHS:[^:]+]]: !hal.buffer_view, %[[RHS:[^:]+]]: !hal.buffer_view)
util.func public @implicit_device(%lhs: !hal.buffer_view, %rhs: !hal.buffer_view) attributes {
  stream.affinity = #hal.device.affinity<@device>
} {
  // CHECK: %[[ALL_DEVICE:.+]] = util.global.load immutable @device
  // CHECK: check.expect_all_true<%[[ALL_DEVICE]]>(%[[LHS]]) : !hal.buffer_view
  check.expect_all_true(%lhs) : !hal.buffer_view
  // CHECK: %[[EQ_DEVICE:.+]] = util.global.load immutable @device
  // CHECK: check.expect_eq<%[[EQ_DEVICE]]>(%[[LHS]], %[[RHS]]) : !hal.buffer_view
  check.expect_eq(%lhs, %rhs) : !hal.buffer_view
  // CHECK: %[[ALMOST_DEVICE:.+]] = util.global.load immutable @device
  // CHECK: check.expect_almost_eq<%[[ALMOST_DEVICE]]>(%[[LHS]], %[[RHS]], atol 0.00999999977, rtol 1.000000e-03) : !hal.buffer_view
  check.expect_almost_eq(%lhs, %rhs, atol 1.0e-2, rtol 1.0e-3) : !hal.buffer_view
  util.return
}

// -----

// A supplied device is retained without another resolution or operand.
// CHECK-LABEL: util.func public @explicit_device
// CHECK-SAME: (%[[DEVICE:[^:]+]]: !hal.device, %[[LHS:[^:]+]]: !hal.buffer_view, %[[RHS:[^:]+]]: !hal.buffer_view)
util.func public @explicit_device(%device: !hal.device, %lhs: !hal.buffer_view, %rhs: !hal.buffer_view) {
  // CHECK-NOT: stream.context.resolve
  // CHECK: check.expect_eq<%[[DEVICE]]>(%[[LHS]], %[[RHS]]) : !hal.buffer_view
  check.expect_eq<%device>(%lhs, %rhs) : !hal.buffer_view
  util.return
}

// -----

// Tensor conversion must also keep exactly one explicitly supplied device.
// CHECK-LABEL: util.func public @explicit_device_tensors
// CHECK-SAME: (%[[DEVICE:[^:]+]]: !hal.device, %[[LHS:[^:]+]]: !hal.buffer_view, %[[RHS:[^:]+]]: !hal.buffer_view)
util.func public @explicit_device_tensors(%device: !hal.device, %lhs: tensor<2xi32>, %rhs: tensor<2xi32>) {
  // CHECK: check.expect_eq<%[[DEVICE]]>(%[[LHS]], %[[RHS]]) : !hal.buffer_view
  check.expect_eq<%device>(%lhs, %rhs) : tensor<2xi32>
  util.return
}
