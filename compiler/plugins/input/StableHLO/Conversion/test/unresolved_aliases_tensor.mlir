// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --iree-stablehlo-verify-unresolved-aliases %s

func.func @effectful_unknown(%scale: tensor<2x5xf32>, %input: tensor<4x3xi32>)
    -> (tensor<2x5xf32>, tensor<4x3xi32>) {
  // expected-error@+2 {{custom call 'test.unknown' has unresolved output_operand_aliases: no applicable alias-aware lowering accepted this call}}
  // expected-note@+1 {{output [1] aliases operand 1 []}}
  %result:2 = stablehlo.custom_call @test.unknown(%scale, %input) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [1], operand_index = 1,
      operand_tuple_indices = []>]
  } : (tensor<2x5xf32>, tensor<4x3xi32>) -> (tensor<2x5xf32>, tensor<4x3xi32>)
  return %result#0, %result#1 : tensor<2x5xf32>, tensor<4x3xi32>
}

// -----

func.func private @helper(%input: tensor<4x3xi32>) -> tensor<4x3xi32> {
  // expected-error@+2 {{custom call 'test.helper' has unresolved output_operand_aliases: no applicable alias-aware lowering accepted this call}}
  // expected-note@+1 {{output [] aliases operand 0 []}}
  %result = stablehlo.custom_call @test.helper(%input) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [], operand_index = 0,
      operand_tuple_indices = []>]
  } : (tensor<4x3xi32>) -> tensor<4x3xi32>
  return %result : tensor<4x3xi32>
}

func.func @calls_helper(%input: tensor<4x3xi32>) -> tensor<4x3xi32> {
  %result = func.call @helper(%input) : (tensor<4x3xi32>) -> tensor<4x3xi32>
  return %result : tensor<4x3xi32>
}

// -----

func.func @encoded(%input: tensor<4x3xi32, "enc">) -> tensor<4x3xi32, "enc"> {
  // expected-error@+2 {{custom call 'test.encoded' has unresolved output_operand_aliases: tensor leaf has an encoding}}
  // expected-note@+1 {{output [] aliases operand 0 []}}
  %result = stablehlo.custom_call @test.encoded(%input) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [], operand_index = 0,
      operand_tuple_indices = []>]
  } : (tensor<4x3xi32, "enc">) -> tensor<4x3xi32, "enc">
  return %result : tensor<4x3xi32, "enc">
}
