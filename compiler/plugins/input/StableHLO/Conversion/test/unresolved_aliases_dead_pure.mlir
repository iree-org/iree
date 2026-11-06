// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-hal-target-device=cpu=local[0] \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu %s \
// RUN:   | FileCheck %s

// CHECK-LABEL: util.func public @dead_pure
// CHECK-NOT: custom_call
// CHECK: util.return
func.func @dead_pure(%input: tensor<4x3xi32>) -> tensor<4x3xi32> {
  %unused = stablehlo.custom_call @test.unknown(%input) {
    api_version = 4 : i32, backend_config = {}, has_side_effect = false,
    output_operand_aliases = [#stablehlo.output_operand_alias<
      output_tuple_indices = [], operand_index = 0,
      operand_tuple_indices = []>]
  } : (tensor<4x3xi32>) -> tensor<4x3xi32>
  return %input : tensor<4x3xi32>
}
