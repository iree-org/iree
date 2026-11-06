// RUN: iree-opt --split-input-file --iree-stablehlo-to-iree-input --verify-diagnostics %s

// expected-error@+1 {{await_token_arguments requires token argument indices}}
func.func @unit_marker(%token: !stablehlo.token) attributes {iree.stablehlo.await_token_arguments} {
  return
}

// -----

// expected-error@+1 {{await_token_arguments must name distinct direct token arguments}}
func.func @data_argument(%data: !hal.fence) attributes {iree.stablehlo.await_token_arguments = array<i64: 0>} {
  return
}

// -----

// expected-error@+1 {{await_token_arguments must name distinct direct token arguments}}
func.func @duplicate_indices(%token: !stablehlo.token) attributes {iree.stablehlo.await_token_arguments = array<i64: 0, 0>} {
  return
}

// -----

// expected-error@+1 {{await_token_arguments must name distinct direct token arguments}}
func.func @out_of_bounds(%token: !stablehlo.token) attributes {iree.stablehlo.await_token_arguments = array<i64: 1>} {
  return
}
