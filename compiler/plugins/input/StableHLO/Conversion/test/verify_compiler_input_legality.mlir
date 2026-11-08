// RUN: iree-opt --split-input-file --iree-stablehlo-verify-compiler-input-legality \
// RUN:   --verify-diagnostics %s

// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
func.func @illegal_chlo(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
  // expected-note@+1 {{failed to legalize operation 'chlo.broadcast_add' that was explicitly marked illegal}}
  %0 = chlo.broadcast_add %arg0, %arg1 : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
}

// -----
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
func.func @illegal_stablehlo(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
  // expected-note@+1 {{failed to legalize operation 'stablehlo.add' that was explicitly marked illegal}}
  %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
  return %0 : tensor<4xf32>
}
}

// -----
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
func.func @illegal_shape(%arg0: tensor<*xf32>) -> index {
  // expected-note@+1 {{failed to legalize operation 'shape.shape_of' that was explicitly marked illegal}}
  %arg_shape = shape.shape_of %arg0 : tensor<*xf32> -> tensor<?xindex>
  %rank = shape.rank %arg_shape : tensor<?xindex> -> index
  return %rank : index
}
}

// -----
// Types nested in tuples still reach the ABI and are rejected recursively.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func @public_nested_token(%arg0: tuple<tensor<4xf32>, tuple<!stablehlo.token>>) -> tuple<tensor<4xf32>, tuple<!stablehlo.token>> {
  return %arg0 : tuple<tensor<4xf32>, tuple<!stablehlo.token>>
}
}

// -----
// Private functions must obey the same input type boundary.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func private @private_shape_witness(%arg0: !shape.witness) -> !shape.witness
}

// -----
// An input type nested in a tensor element type is illegal.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func @nested_element_type(%arg0: tensor<4x!stablehlo.token>) -> tensor<4x!stablehlo.token> {
  return %arg0 : tensor<4x!stablehlo.token>
}
}

// -----
// A token hidden in an entry-point encoding cannot reach ABI generation.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func public @illegal_abi_encoding(%arg0: tensor<i1> {iree.abi.encoding = !stablehlo.token}) -> tensor<i1> {
  return %arg0 : tensor<i1>
}
}

// -----
// A token carried only in a region argument is still rejected.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func @illegal_region_token(%lb: index) {
  return
^bb1(%token: !stablehlo.token):
  return
}
}

// -----
// A StableHLO encoding is input metadata on an otherwise builtin tensor type.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func @illegal_bounds_encoding(%arg0: tensor<?xf32, #stablehlo.bounds<16>>) -> tensor<?xf32, #stablehlo.bounds<16>> {
  return %arg0 : tensor<?xf32, #stablehlo.bounds<16>>
}
}

// -----
// Input dialect names in unrelated metadata do not make legal executable
// types illegal. Ordinary unsigned ABI encodings remain supported.
module attributes {mhlo.num_replicas = 1 : i32} {
  func.func public @legal_public_encoding(%arg0: tensor<4xi32> {iree.abi.encoding = tensor<4xui32>}) -> tensor<4xi32> {
    return %arg0 : tensor<4xi32>
  }
  func.func private @legal_private(%arg0: tensor<4xf32>) -> tensor<4xf32> attributes {stablehlo.annotation = "allowed"} {
    return %arg0 : tensor<4xf32>
  }
}

// -----
// A result-only encoding obeys the same boundary as an argument encoding.
// expected-error@+1 {{one or more illegal operations or types were found in the compiler input}}
module {
// expected-note@+1 {{failed to legalize operation 'func.func' that was explicitly marked illegal}}
func.func @illegal_result_abi_encoding(%arg0: tensor<i1>) -> (tensor<i1> {iree.abi.encoding = !stablehlo.token}) {
  return %arg0 : tensor<i1>
}
}
