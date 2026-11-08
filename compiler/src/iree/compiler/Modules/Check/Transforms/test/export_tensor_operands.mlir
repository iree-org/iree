// RUN: iree-opt --split-input-file --iree-check-export-tensor-operands %s | FileCheck %s

// Dynamic operands are exported with their dims, read before Flow erases the
// shape ties that carry them.
// CHECK-LABEL: util.func public @expect_eq_dynamic
// CHECK-SAME: (%[[LHS:.+]]: tensor<?x5xf32>, %[[RHS:.+]]: tensor<?x5xf32>)
util.func public @expect_eq_dynamic(%lhs: tensor<?x5xf32>, %rhs: tensor<?x5xf32>) {
  // CHECK: %[[LHS_DIM:.+]] = tensor.dim %[[LHS]]
  // CHECK: %[[LHS_VIEW:.+]] = hal.tensor.export %[[LHS]] : tensor<?x5xf32>{%[[LHS_DIM]]} -> !hal.buffer_view
  // CHECK: %[[RHS_DIM:.+]] = tensor.dim %[[RHS]]
  // CHECK: %[[RHS_VIEW:.+]] = hal.tensor.export %[[RHS]] : tensor<?x5xf32>{%[[RHS_DIM]]} -> !hal.buffer_view
  // CHECK: check.expect_eq(%[[LHS_VIEW]], %[[RHS_VIEW]]) : !hal.buffer_view
  check.expect_eq(%lhs, %rhs) : tensor<?x5xf32>
  util.return
}

// -----

// CHECK-LABEL: util.func public @static_operand
// CHECK-SAME: (%[[OPERAND:.+]]: tensor<3x4xi32>)
util.func public @static_operand(%operand: tensor<3x4xi32>) {
  // CHECK: %[[VIEW:.+]] = hal.tensor.export %[[OPERAND]] : tensor<3x4xi32> -> !hal.buffer_view
  // CHECK: check.expect_all_true(%[[VIEW]]) : !hal.buffer_view
  check.expect_all_true(%operand) : tensor<3x4xi32>
  util.return
}

// -----

// A constant check compares against the exported constant.
// CHECK-LABEL: util.func public @eq_const
// CHECK-SAME: (%[[OPERAND:.+]]: tensor<2x3xi32>)
util.func public @eq_const(%operand: tensor<2x3xi32>) {
  // CHECK-DAG: %[[CONSTANT:.+]] = arith.constant dense<{{\[}}[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  // CHECK-DAG: %[[VIEW:.+]] = hal.tensor.export %[[OPERAND]] : tensor<2x3xi32> -> !hal.buffer_view
  // CHECK-DAG: %[[CONSTANT_VIEW:.+]] = hal.tensor.export %[[CONSTANT]] : tensor<2x3xi32> -> !hal.buffer_view
  // CHECK: check.expect_eq(%[[VIEW]], %[[CONSTANT_VIEW]]) : !hal.buffer_view
  check.expect_eq_const(%operand, dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>) : tensor<2x3xi32>
  util.return
}

// -----

// CHECK-LABEL: util.func public @almost_eq_tolerances
util.func public @almost_eq_tolerances(%lhs: tensor<4x2xf32>, %rhs: tensor<4x2xf32>) {
  // CHECK: check.expect_almost_eq(%{{.+}}, %{{.+}}, atol 0.00999999977, rtol 1.000000e-03) : !hal.buffer_view
  check.expect_almost_eq(%lhs, %rhs, atol 1.0e-2, rtol 1.0e-3) : tensor<4x2xf32>
  util.return
}

// -----

// CHECK-LABEL: util.func public @buffer_view_operands
// CHECK-SAME: (%[[LHS:.+]]: !hal.buffer_view, %[[RHS:.+]]: !hal.buffer_view)
util.func public @buffer_view_operands(%lhs: !hal.buffer_view, %rhs: !hal.buffer_view) {
  // CHECK-NOT: hal.tensor.export
  // CHECK: check.expect_eq(%[[LHS]], %[[RHS]]) : !hal.buffer_view
  check.expect_eq(%lhs, %rhs) : !hal.buffer_view
  util.return
}
