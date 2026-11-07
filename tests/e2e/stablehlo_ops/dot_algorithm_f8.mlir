// F8 operands accumulate in f32; every product and sum here is exact.
func.func @dot_general_f8_algorithm() {
  %lhs_f32 = util.unfoldable_constant dense<[[1.5, -2.0, 0.25], [3.0, 0.5, -1.75]]> : tensor<2x3xf32>
  %rhs_f32 = util.unfoldable_constant dense<[[2.0, -0.5, 1.0, 4.0], [1.25, 3.0, -2.0, 0.75], [-1.0, 2.5, 0.5, -3.0]]> : tensor<3x4xf32>
  %lhs = stablehlo.convert %lhs_f32 : (tensor<2x3xf32>) -> tensor<2x3xf8E4M3FN>
  %rhs = stablehlo.convert %rhs_f32 : (tensor<3x4xf32>) -> tensor<3x4xf8E4M3FN>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<2x3xf8E4M3FN>, tensor<3x4xf8E4M3FN>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[0.25, -6.125, 5.625, 3.75], [8.375, -4.375, 1.125, 17.625]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}

// Mixed f8 types with fast accumulation, which exact f32 accumulation meets.
func.func @dot_general_mixed_f8_fast_accumulation() {
  %lhs_f32 = util.unfoldable_constant dense<[[1.5, -2.0, 0.25], [3.0, 0.5, -1.75]]> : tensor<2x3xf32>
  %rhs_f32 = util.unfoldable_constant dense<[[2.0, -0.5, 1.0, 4.0], [1.25, 3.0, -2.0, 0.75], [-1.0, 2.5, 0.5, -3.0]]> : tensor<3x4xf32>
  %lhs = stablehlo.convert %lhs_f32 : (tensor<2x3xf32>) -> tensor<2x3xf8E4M3FN>
  %rhs = stablehlo.convert %rhs_f32 : (tensor<3x4xf32>) -> tensor<3x4xf8E5M2>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E5M2, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = true> : (tensor<2x3xf8E4M3FN>, tensor<3x4xf8E5M2>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[0.25, -6.125, 5.625, 3.75], [8.375, -4.375, 1.125, 17.625]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}
