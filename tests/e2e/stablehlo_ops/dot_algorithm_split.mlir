// Multi-pass algorithms split each f32 operand into 2 or 3 components rounded
// to BF16 or TF32 and sum the selected partial products, smallest first. With
// a contraction of one element every result is a fixed-order sum of exact
// products, so the expected values are exact emulations; X3, X6 and X9 each
// differ from one another and from a plain f32 product on some elements.

func.func @dot_general_bf16_x3_algorithm() {
  %lhs = util.unfoldable_constant dense<[[1.9017996788024902], [-1.4886194467544556]]> : tensor<2x1xf32>
  %rhs = util.unfoldable_constant dense<[[1.755523443222046, -1.7972588539123535, 1.3319660425186157, 1.768764853477478]]> : tensor<1x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false> : (tensor<2x1xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.3386528491973877, -3.4180147647857666, 2.533120632171631, 3.363823175430298], [-2.6132941246032715, 2.6754305362701416, -1.9828071594238281, -2.6330296993255615]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}

func.func @dot_general_bf16_x6_algorithm() {
  %lhs = util.unfoldable_constant dense<[[1.9017996788024902], [-1.4886194467544556]]> : tensor<2x1xf32>
  %rhs = util.unfoldable_constant dense<[[1.755523443222046, -1.7972588539123535, 1.3319660425186157, 1.768764853477478]]> : tensor<1x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 6, allow_imprecise_accumulation = false> : (tensor<2x1xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.338654041290283, -3.4180262088775635, 2.533132553100586, 3.3638365268707275], [-2.6133062839508057, 2.6754345893859863, -1.982790470123291, -2.6330177783966064]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}

func.func @dot_general_bf16_x9_algorithm() {
  %lhs = util.unfoldable_constant dense<[[1.9017996788024902], [-1.4886194467544556]]> : tensor<2x1xf32>
  %rhs = util.unfoldable_constant dense<[[1.755523443222046, -1.7972588539123535, 1.3319660425186157, 1.768764853477478]]> : tensor<1x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 9, allow_imprecise_accumulation = false> : (tensor<2x1xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.338653802871704, -3.4180262088775635, 2.533132553100586, 3.3638365268707275], [-2.6133062839508057, 2.6754345893859863, -1.9827905893325806, -2.6330177783966064]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}

func.func @dot_general_tf32_x3_algorithm() {
  %lhs = util.unfoldable_constant dense<[[1.9017996788024902], [-1.4886194467544556]]> : tensor<2x1xf32>
  %rhs = util.unfoldable_constant dense<[[1.755523443222046, -1.7972588539123535, 1.3319660425186157, 1.768764853477478]]> : tensor<1x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false> : (tensor<2x1xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[3.338654041290283, -3.4180262088775635, 2.533132553100586, 3.3638362884521484], [-2.6133062839508057, 2.675434112548828, -1.982790470123291, -2.6330175399780273]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}

// An infinite operand times a finite one is infinite, as in a plain f32 dot:
// the cross products see zero for an infinite leading component.
func.func @dot_general_bf16_x6_algorithm_infinity() {
  %lhs = util.unfoldable_constant dense<[[0x7F800000], [2.0]]> : tensor<2x1xf32>
  %rhs = util.unfoldable_constant dense<[[2.0, -1.0, 0.5, 0xFF800000]]> : tensor<1x4xf32>
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 6, allow_imprecise_accumulation = false> : (tensor<2x1xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  check.expect_eq_const(%result, dense<[[0x7F800000, 0xFF800000, 0x7F800000, 0xFF800000], [4.0, -2.0, 1.0, 0xFF800000]]> : tensor<2x4xf32>) : tensor<2x4xf32>
  return
}
