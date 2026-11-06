module {
  func.func private @native_alias.result_dims(
      %prefix: tensor<1xi32>, %a: tensor<?xf32>,
      %b: tensor<2x?xf32>, %c: tensor<4xi8>)
      -> (tensor<?xf32> {iree.abi.tied = 1 : i64},
          tensor<2x?xf32> {iree.abi.tied = 2 : i64},
          tensor<4xi8> {iree.abi.tied = 3 : i64})
      attributes {iree.abi.streamable,
                  iree.abi.result_dims = @shape_scope::@calculate_dims}

  func.func private @calculate_dims(
      %prefix: tensor<1xi32>, %a: tensor<?xf32>,
      %b: tensor<2x?xf32>, %c: tensor<4xi8>) -> (index, index) {
    %wrong = arith.constant 99 : index
    return %wrong, %wrong : index, index
  }

  module @shape_scope {
    func.func nested @calculate_dims(
        %prefix: tensor<1xi32>, %a: tensor<?xf32>,
        %b: tensor<2x?xf32>, %c: tensor<4xi8>) -> (index, index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim_a = tensor.dim %a, %c0 : tensor<?xf32>
      %dim_b = tensor.dim %b, %c1 : tensor<2x?xf32>
      return %dim_a, %dim_b : index, index
    }
  }

  func.func public @run(
      %prefix: tensor<1xi32>, %a: tensor<?xf32>,
      %b: tensor<2x?xf32>, %c: tensor<4xi8>)
      -> (tensor<?xf32>, tensor<?xf32>,
          tensor<2x?xf32>, tensor<2x?xf32>,
          tensor<4xi8>, tensor<4xi8>) {
    %mutated_a, %mutated_b, %mutated_c = func.call @native_alias.result_dims(
        %prefix, %a, %b, %c)
        : (tensor<1xi32>, tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>)
          -> (tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>)
    return %a, %mutated_a, %b, %mutated_b, %c, %mutated_c
        : tensor<?xf32>, tensor<?xf32>, tensor<2x?xf32>, tensor<2x?xf32>,
          tensor<4xi8>, tensor<4xi8>
  }
}
