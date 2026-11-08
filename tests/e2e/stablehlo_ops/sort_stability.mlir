// Equal keys preserve the input order when is_stable is true.
func.func @stable_float_sort_preserves_ties() {
  %values = util.unfoldable_constant dense<[3.0, 5.0, 5.0, 1.0]> : tensor<4xf32>
  %indices = util.unfoldable_constant dense<[0, 1, 2, 3]> : tensor<4xi32>
  %payload = util.unfoldable_constant dense<[10, 11, 12, 13]> : tensor<4xi32>
  %sorted_values, %sorted_indices, %sorted_payload = "stablehlo.sort"(%values, %indices, %payload) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>, %lhs_index: tensor<i32>, %rhs_index: tensor<i32>, %lhs_payload: tensor<i32>, %rhs_payload: tensor<i32>):
      %greater = "stablehlo.compare"(%lhs, %rhs) {comparison_direction = #stablehlo<comparison_direction GT>, compare_type = #stablehlo<comparison_type TOTALORDER>} : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%greater) : (tensor<i1>) -> ()
  }) {dimension = -1 : i64, is_stable = true} : (tensor<4xf32>, tensor<4xi32>, tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>, tensor<4xi32>)
  check.expect_eq_const(%sorted_values, dense<[5.0, 5.0, 3.0, 1.0]> : tensor<4xf32>) : tensor<4xf32>
  check.expect_eq_const(%sorted_indices, dense<[1, 2, 0, 3]> : tensor<4xi32>) : tensor<4xi32>
  check.expect_eq_const(%sorted_payload, dense<[11, 12, 10, 13]> : tensor<4xi32>) : tensor<4xi32>
  return
}

// All-equal keys retain payload order with an ascending integer comparator.
func.func @stable_integer_sort_preserves_all_equal_order() {
  %values = util.unfoldable_constant dense<[7, 7, 7, 7]> : tensor<4xi32>
  %payload = util.unfoldable_constant dense<[0, 1, 2, 3]> : tensor<4xi32>
  %sorted_values, %sorted_payload = "stablehlo.sort"(%values, %payload) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>, %lhs_payload: tensor<i32>, %rhs_payload: tensor<i32>):
      %less = "stablehlo.compare"(%lhs, %rhs) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%less) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = true} : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
  check.expect_eq_const(%sorted_values, dense<[7, 7, 7, 7]> : tensor<4xi32>) : tensor<4xi32>
  check.expect_eq_const(%sorted_payload, dense<[0, 1, 2, 3]> : tensor<4xi32>) : tensor<4xi32>
  return
}
