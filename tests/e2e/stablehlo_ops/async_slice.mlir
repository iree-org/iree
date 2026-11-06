// Slices run inside async_start/async_done; results equal the synchronous ones.

func.func @async_slice() {
  %input = util.unfoldable_constant dense<[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]> : tensor<6x4xi32>
  %f = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xi32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 1, 1>, limit_indices = array<i64: 6, 4>, strides = array<i64: 2, 2>}
          : (tensor<6x4xi32>) -> tensor<3x2xi32>
      "stablehlo.return"(%s) : (tensor<3x2xi32>) -> ()
  }) : (tensor<6x4xi32>) -> !stablehlo.future<tensor<3x2xi32>>
  %out = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<3x2xi32>>) -> tensor<3x2xi32>
  check.expect_eq_const(%out, dense<[[5, 7], [13, 15], [21, 23]]> : tensor<3x2xi32>) : tensor<3x2xi32>
  return
}

// The future crosses a private helper; both starts precede both dones.
func.func @async_through_helper() {
  %input = util.unfoldable_constant dense<[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]> : tensor<6x4xi32>
  %f0 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xi32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>}
          : (tensor<6x4xi32>) -> tensor<2x4xi32>
      "stablehlo.return"(%s) : (tensor<2x4xi32>) -> ()
  }) : (tensor<6x4xi32>) -> !stablehlo.future<tensor<2x4xi32>>
  %f1 = "stablehlo.async_start"(%input) ({
    ^bb0(%x: tensor<6x4xi32>):
      %s = "stablehlo.slice"(%x) {start_indices = array<i64: 3, 1>, limit_indices = array<i64: 6, 3>, strides = array<i64: 1, 1>}
          : (tensor<6x4xi32>) -> tensor<3x2xi32>
      "stablehlo.return"(%s) : (tensor<3x2xi32>) -> ()
  }) : (tensor<6x4xi32>) -> !stablehlo.future<tensor<3x2xi32>>
  %o0 = func.call @finish(%f0) : (!stablehlo.future<tensor<2x4xi32>>) -> tensor<2x4xi32>
  %o1 = "stablehlo.async_done"(%f1) : (!stablehlo.future<tensor<3x2xi32>>) -> tensor<3x2xi32>
  check.expect_eq_const(%o0, dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi32>) : tensor<2x4xi32>
  check.expect_eq_const(%o1, dense<[[13, 14], [17, 18], [21, 22]]> : tensor<3x2xi32>) : tensor<3x2xi32>
  return
}
func.func private @finish(%f: !stablehlo.future<tensor<2x4xi32>>) -> tensor<2x4xi32> {
  %o = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x4xi32>>) -> tensor<2x4xi32>
  return %o : tensor<2x4xi32>
}

// A run-time extent on the sliced operand.
func.func @async_dynamic_operand() {
  %input = flow.tensor.dynamic_constant dense<[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]]> : tensor<3x4xf32> -> tensor<?x4xf32>
  %i = util.unfoldable_constant dense<1> : tensor<i64>
  %j = util.unfoldable_constant dense<1> : tensor<i64>
  %f = "stablehlo.async_start"(%input, %i, %j) ({
    ^bb0(%x: tensor<?x4xf32>, %a: tensor<i64>, %b: tensor<i64>):
      %s = "stablehlo.dynamic_slice"(%x, %a, %b) {slice_sizes = array<i64: 2, 3>}
          : (tensor<?x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
      "stablehlo.return"(%s) : (tensor<2x3xf32>) -> ()
  }) : (tensor<?x4xf32>, tensor<i64>, tensor<i64>) -> !stablehlo.future<tensor<2x3xf32>>
  %out = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<2x3xf32>>) -> tensor<2x3xf32>
  check.expect_eq_const(%out, dense<[[5.0, 6.0, 7.0], [9.0, 10.0, 11.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  return
}

// An async dynamic_update_slice; its submission precedes the done's wait.
func.func @async_dynamic_update_slice() {
  %base = util.unfoldable_constant dense<[[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0], [10.0, 11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0, 19.0]]> : tensor<4x5xf32>
  %update = util.unfoldable_constant dense<[[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]]> : tensor<2x3xf32>
  %i = util.unfoldable_constant dense<1> : tensor<i64>
  %j = util.unfoldable_constant dense<2> : tensor<i64>
  %f = "stablehlo.async_start"(%base, %update, %i, %j) ({
    ^bb0(%x: tensor<4x5xf32>, %u: tensor<2x3xf32>, %a: tensor<i64>, %b: tensor<i64>):
      %s = "stablehlo.dynamic_update_slice"(%x, %u, %a, %b)
          : (tensor<4x5xf32>, tensor<2x3xf32>, tensor<i64>, tensor<i64>) -> tensor<4x5xf32>
      "stablehlo.return"(%s) : (tensor<4x5xf32>) -> ()
  }) : (tensor<4x5xf32>, tensor<2x3xf32>, tensor<i64>, tensor<i64>) -> !stablehlo.future<tensor<4x5xf32>>
  %out = "stablehlo.async_done"(%f) : (!stablehlo.future<tensor<4x5xf32>>) -> tensor<4x5xf32>
  check.expect_eq_const(%out, dense<[[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, -1.0, -2.0, -3.0], [10.0, 11.0, -4.0, -5.0, -6.0], [15.0, 16.0, 17.0, 18.0, 19.0]]> : tensor<4x5xf32>) : tensor<4x5xf32>
  return
}
