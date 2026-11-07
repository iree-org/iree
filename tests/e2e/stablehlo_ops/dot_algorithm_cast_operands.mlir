// BF16 and F16 algorithms cast f32 operands to the precision type, ties to
// even, then accumulate in f32; these operands make the result exact in f32.

func.func @dot_general_bf16_algorithm_f32_operands() {
  %lhs = util.unfoldable_constant dense<[[1.0009765625, 1.001953125, 1.0029296875], [1.5, 1.9990234375, 1.005859375]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[1.0048828125, 1.005859375, 1.0068359375, 1.501953125], [1.25, 1.0029296875, 1.001953125, 1.9970703125], [1.0, 1.998046875, 1.4990234375, 1.5009765625]]> : tensor<3x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.2578125, 4.0078125, 3.5078125, 5.0], [5.01953125, 5.52734375, 5.0234375, 7.76171875]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}

func.func @dot_general_f16_algorithm_f32_operands() {
  %lhs = util.unfoldable_constant dense<[[1.0001220703125, 1.000244140625, 1.0003662109375], [1.5, 1.9998779296875, 1.000732421875]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[1.0006103515625, 1.000732421875, 1.0008544921875, 1.500244140625], [1.25, 1.0003662109375, 1.000244140625, 1.9996337890625], [1.0, 1.999755859375, 1.4998779296875, 1.5001220703125]]> : tensor<3x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f16, rhs_precision_type = f16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.2509765625, 4.0009765625, 3.5009765625, 5.0], [5.00244140625, 5.50341796875, 5.0029296875, 7.75146484375]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}
