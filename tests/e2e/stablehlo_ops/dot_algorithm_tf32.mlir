// TF32 rounds both operands to 10 mantissa bits, ties to even, then
// accumulates in f32; these operands make the result exact in f32.
func.func @dot_general_tf32_algorithm() {
  %lhs = util.unfoldable_constant dense<[[1.000244140625, 1.00048828125, 1.000732421875], [1.5, 1.999755859375, 1.00146484375]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[1.001220703125, 1.00146484375, 1.001708984375, 1.50048828125], [1.25, 1.000732421875, 1.00048828125, 1.999267578125], [1.0, 1.99951171875, 1.499755859375, 1.500244140625]]> : tensor<3x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.251953125, 4.0048828125, 3.50341796875, 5.00048828125], [5.00341796875, 5.5087890625, 5.005859375, 7.7509765625]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}
