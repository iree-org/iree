// RUN: iree-opt --iree-stablehlo-to-stablehlo-preprocessing \
// RUN:   --split-input-file %s | FileCheck %s

// CHECK-LABEL: @aliased_topk
// CHECK-NOT: chlo.top_k
// CHECK: stablehlo.custom_call @TopK
// CHECK-SAME: output_operand_aliases
func.func @aliased_topk(%arg0: tensor<4x40xbf16>) -> (tensor<4x40xbf16>, tensor<4x40xi32>) {
  %0:2 = stablehlo.custom_call @TopK(%arg0) {
    called_computations = [@comparison], has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [0], operand_index = 0,
      operand_tuple_indices = []>]
  } : (tensor<4x40xbf16>) -> (tensor<4x40xbf16>, tensor<4x40xi32>)
  return %0#0, %0#1 : tensor<4x40xbf16>, tensor<4x40xi32>
}
func.func private @comparison(%arg0: tensor<bf16>, %arg1: tensor<bf16>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> tensor<i1> {
  %0 = stablehlo.compare  GT, %arg0, %arg1,  TOTALORDER : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
  return %0 : tensor<i1>
}

// -----

func.func private @top_k_gt_f32_comparator(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> tensor<i1> {
  %0 = stablehlo.compare  GT, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  stablehlo.return %0 : tensor<i1>
}

// CHECK-LABEL: @aliased_approx_topk
// CHECK-NOT: chlo.top_k
// CHECK: stablehlo.custom_call @ApproxTopK
// CHECK-SAME: output_operand_aliases
func.func @aliased_approx_topk(%arg0 : tensor<2x16xf32>, %arg1 : tensor<f32>, %arg2 : tensor<i32>) -> (tensor<2x16xf32>, tensor<2x16xi32>) {
  %iota = stablehlo.iota dim = 1 : tensor<2x16xi32>
  %approx:2 = stablehlo.custom_call @ApproxTopK(%arg0, %iota, %arg1, %arg2) {
    called_computations = [@top_k_gt_f32_comparator], has_side_effect = true,
    mhlo.backend_config = {aggregate_to_topk = true, is_fallback = true, recall_target = 8.500000e-01 : f32, reduction_dim = 1 : i64, reduction_input_size_override = -1 : i64, top_k = 16 : i64},
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [1], operand_index = 1,
      operand_tuple_indices = []>]
  } : (tensor<2x16xf32>, tensor<2x16xi32>, tensor<f32>, tensor<i32>) -> (tensor<2x16xf32>, tensor<2x16xi32>)
  return %approx#0, %approx#1 : tensor<2x16xf32>, tensor<2x16xi32>
}
