// RUN: not iree-compile --split-input-file --iree-input-type=stablehlo \
// RUN:   --compile-to=input --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s

// CHECK: error: custom call 'test.unknown' has unresolved output_operand_aliases: no applicable alias-aware lowering accepted this call
// CHECK: note: output [1] aliases operand 1 []
func.func @effectful_unknown(%scale: tensor<2x5xf32>, %input: tensor<4x3xi32>)
    -> (tensor<2x5xf32>, tensor<4x3xi32>) {
  %result:2 = stablehlo.custom_call @test.unknown(%scale, %input) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [1], operand_index = 1,
      operand_tuple_indices = []>]
  } : (tensor<2x5xf32>, tensor<4x3xi32>) -> (tensor<2x5xf32>, tensor<4x3xi32>)
  return %result#0, %result#1 : tensor<2x5xf32>, tensor<4x3xi32>
}

// -----

// CHECK: error: custom call 'TopK' has unresolved output_operand_aliases
func.func @aliased_topk(%input: tensor<4x40xbf16>) -> (tensor<4x40xbf16>, tensor<4x40xi32>) {
  %result:2 = stablehlo.custom_call @TopK(%input) {
    called_computations = [@comparison], has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [0], operand_index = 0,
      operand_tuple_indices = []>]
  } : (tensor<4x40xbf16>) -> (tensor<4x40xbf16>, tensor<4x40xi32>)
  return %result#0, %result#1 : tensor<4x40xbf16>, tensor<4x40xi32>
}
func.func private @comparison(%lhs: tensor<bf16>, %rhs: tensor<bf16>, %lhs_index: tensor<i32>, %rhs_index: tensor<i32>) -> tensor<i1> {
  %greater = stablehlo.compare GT, %lhs, %rhs, TOTALORDER : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
  return %greater : tensor<i1>
}

// -----

// CHECK: error: custom call 'ApproxTopK' has unresolved output_operand_aliases
func.func @aliased_approx_topk(%input: tensor<2x16xf32>, %init: tensor<f32>, %init_index: tensor<i32>) -> (tensor<2x16xf32>, tensor<2x16xi32>) {
  %iota = stablehlo.iota dim = 1 : tensor<2x16xi32>
  %result:2 = stablehlo.custom_call @ApproxTopK(%input, %iota, %init, %init_index) {
    called_computations = [@greater], has_side_effect = true,
    mhlo.backend_config = {aggregate_to_topk = true, is_fallback = true, recall_target = 8.500000e-01 : f32, reduction_dim = 1 : i64, reduction_input_size_override = -1 : i64, top_k = 16 : i64},
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [1], operand_index = 1,
      operand_tuple_indices = []>]
  } : (tensor<2x16xf32>, tensor<2x16xi32>, tensor<f32>, tensor<i32>) -> (tensor<2x16xf32>, tensor<2x16xi32>)
  return %result#0, %result#1 : tensor<2x16xf32>, tensor<2x16xi32>
}
func.func private @greater(%lhs: tensor<f32>, %rhs: tensor<f32>, %lhs_index: tensor<i32>, %rhs_index: tensor<i32>) -> tensor<i1> {
  %greater = stablehlo.compare GT, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
  stablehlo.return %greater : tensor<i1>
}
