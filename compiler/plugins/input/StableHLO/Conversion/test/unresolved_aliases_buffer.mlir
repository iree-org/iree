// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --iree-stablehlo-verify-unresolved-aliases %s

func.func @declined_buffer(%buffer: memref<4x3xf32>) -> memref<4x3xf32> {
  // expected-error@+2 {{custom call 'my.buffer_op' has unresolved output_operand_aliases: no applicable alias-aware lowering accepted this call}}
  // expected-note@+1 {{output [] aliases operand 0 []}}
  %result = stablehlo.custom_call @my.buffer_op(%buffer) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = true,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [], operand_index = 0,
      operand_tuple_indices = []>]
  } : (memref<4x3xf32>) -> memref<4x3xf32>
  return %result : memref<4x3xf32>
}
