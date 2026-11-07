// RUN: iree-opt --iree-stablehlo-to-stablehlo-preprocessing \
// RUN:   --iree-stablehlo-to-iree-input --split-input-file --verify-diagnostics %s

func.func @dot_general_with_unsupported_algorithm(
    %lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>) -> tensor<2x4xf32> {
  // expected-error @+1 {{unsupported dot algorithm #stablehlo.dot_algorithm<lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false>}}
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      precision = [DEFAULT, DEFAULT],
      algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E4M3FN,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 3,
                   allow_imprecise_accumulation = false>
      : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

// F16 accumulation is a known algorithm but is not supported by this lowering.
func.func @dot_general_with_unsupported_f16_accumulation(
    %lhs: tensor<2x3xf16>, %rhs: tensor<3x4xf16>) -> tensor<2x4xf16> {
  // expected-error @+1 {{unsupported dot algorithm #stablehlo.dot_algorithm<lhs_precision_type = f16, rhs_precision_type = f16, accumulation_type = f16, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>}}
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      precision = [DEFAULT, DEFAULT],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
                   accumulation_type = f16, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<2x3xf16>, tensor<3x4xf16>) -> tensor<2x4xf16>
  return %0 : tensor<2x4xf16>
}
