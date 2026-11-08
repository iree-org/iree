// maximum and minimum propagate a NaN from either operand. Signed-zero ties
// are outside this case.

func.func @maximum_minimum_nan() {
  %lhs = util.unfoldable_constant dense<[[1.5, 0x7FC00000, -2.0], [0x7FC00000, 4.0, -7.5]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[0x7FC00000, 3.0, -3.0], [0x7FC00000, 0x7FC00000, 2.25]]> : tensor<2x3xf32>
  %max = stablehlo.maximum %lhs, %rhs : tensor<2x3xf32>
  %min = stablehlo.minimum %lhs, %rhs : tensor<2x3xf32>
  check.expect_eq_const(%max, dense<[[0x7FC00000, 0x7FC00000, -2.0], [0x7FC00000, 0x7FC00000, 2.25]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  check.expect_eq_const(%min, dense<[[0x7FC00000, 0x7FC00000, -3.0], [0x7FC00000, 0x7FC00000, -7.5]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  return
}
