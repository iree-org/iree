func.func @reshape_1D_2D() {
  %input = util.unfoldable_constant dense<[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]> : tensor<12xi32>
  %result = "stablehlo.reshape"(%input) : (tensor<12xi32>) -> tensor<3x4xi32>
  check.expect_eq_const(%result, dense<[
      [1, 2, 3, 4],
      [5, 6, 7, 8],
      [9, 10, 11, 12]]> : tensor<3x4xi32>) : tensor<3x4xi32>
  return
}

// func.func @reshape_1D_3D() {
//   %input = util.unfoldable_constant dense<[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]> : tensor<12xi32>
//   %result = "stablehlo.reshape"(%input) : (tensor<12xi32>) -> tensor<2x2x3xi32>
//   check.expect_eq_const(%result, dense<[
//       [[1, 2, 3], [4, 5, 6]],
//       [[7, 8, 9], [10, 11, 12]]]> : tensor<2x2x3xi32>) : tensor<2x2x3xi32>
//   return
// }

// func.func @reshape_2D_3D() {
//   %input = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]> : tensor<2x6xi32>
//   %result = "stablehlo.reshape"(%input) : (tensor<2x6xi32>) -> tensor<2x1x6xi32>
//   check.expect_eq_const(%result, dense<[[[1, 2, 3, 4, 5, 6]], [[7, 8, 9, 10, 11, 12]]]> : tensor<2x1x6xi32>) : tensor<2x1x6xi32>
//   return
// }

// func.func @reshape_3D_1D() {
//   %input = util.unfoldable_constant dense<[[[1, 2, 3, 4, 5, 6]], [[7, 8, 9, 10, 11, 12]]]> : tensor<2x1x6xi32>
//   %result = "stablehlo.reshape"(%input) : (tensor<2x1x6xi32>) -> tensor<2x6xi32>
//   check.expect_eq_const(%result, dense<[[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]> : tensor<2x6xi32>) : tensor<2x6xi32>
//   return
// }

func.func @dynamic_flatten_round_trip() {
  %a = flow.tensor.dynamic_constant dense<[[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]],
                                           [[12.0, 13.0, 14.0, 15.0], [16.0, 17.0, 18.0, 19.0], [20.0, 21.0, 22.0, 23.0]]]> : tensor<2x3x4xf32> -> tensor<?x?x?xf32>
  %b = stablehlo.get_dimension_size %a, dim = 0 : (tensor<?x?x?xf32>) -> tensor<i32>
  %s = stablehlo.get_dimension_size %a, dim = 1 : (tensor<?x?x?xf32>) -> tensor<i32>
  %d = stablehlo.get_dimension_size %a, dim = 2 : (tensor<?x?x?xf32>) -> tensor<i32>
  %one_i32 = stablehlo.constant dense<1> : tensor<i32>
  %b_ok = stablehlo.compare GE, %b, %one_i32, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.custom_call @shape_assertion(%b_ok) {error_message = "b >= 1", has_side_effect = true} : (tensor<i1>) -> ()
  %s_ok = stablehlo.compare GE, %s, %one_i32, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.custom_call @shape_assertion(%s_ok) {error_message = "s >= 1", has_side_effect = true} : (tensor<i1>) -> ()
  %d_ok = stablehlo.compare GE, %d, %one_i32, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.custom_call @shape_assertion(%d_ok) {error_message = "d >= 1", has_side_effect = true} : (tensor<i1>) -> ()
  %bs = stablehlo.multiply %b, %s : tensor<i32>
  %bs_vec = stablehlo.reshape %bs : (tensor<i32>) -> tensor<1xi32>
  %b_vec = stablehlo.reshape %b : (tensor<i32>) -> tensor<1xi32>
  %s_vec = stablehlo.reshape %s : (tensor<i32>) -> tensor<1xi32>
  %d_vec = stablehlo.reshape %d : (tensor<i32>) -> tensor<1xi32>
  %flat_shape = stablehlo.concatenate %bs_vec, %d_vec, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  %shape = stablehlo.concatenate %b_vec, %s_vec, %d_vec, dim = 0 : (tensor<1xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<3xi32>
  %flat = stablehlo.dynamic_reshape %a, %flat_shape : (tensor<?x?x?xf32>, tensor<2xi32>) -> tensor<?x?xf32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %ones = stablehlo.dynamic_broadcast_in_dim %one, %flat_shape, dims = [] : (tensor<f32>, tensor<2xi32>) -> tensor<?x?xf32>
  %next = stablehlo.add %flat, %ones : tensor<?x?xf32>
  %expected_flat = flow.tensor.dynamic_constant dense<[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0],
                                                       [13.0, 14.0, 15.0, 16.0], [17.0, 18.0, 19.0, 20.0], [21.0, 22.0, 23.0, 24.0]]> : tensor<6x4xf32> -> tensor<?x?xf32>
  check.expect_eq(%next, %expected_flat) : tensor<?x?xf32>
  %restored = stablehlo.dynamic_reshape %next, %shape : (tensor<?x?xf32>, tensor<3xi32>) -> tensor<?x?x?xf32>
  %expected = flow.tensor.dynamic_constant dense<[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
                                                  [[13.0, 14.0, 15.0, 16.0], [17.0, 18.0, 19.0, 20.0], [21.0, 22.0, 23.0, 24.0]]]> : tensor<2x3x4xf32> -> tensor<?x?x?xf32>
  check.expect_eq(%restored, %expected) : tensor<?x?x?xf32>
  return
}

func.func @dynamic_flatten_empty() {
  %a = flow.tensor.dynamic_constant dense<> : tensor<0x3x4xf32> -> tensor<?x?x?xf32>
  %b = stablehlo.get_dimension_size %a, dim = 0 : (tensor<?x?x?xf32>) -> tensor<i32>
  %s = stablehlo.get_dimension_size %a, dim = 1 : (tensor<?x?x?xf32>) -> tensor<i32>
  %d = stablehlo.get_dimension_size %a, dim = 2 : (tensor<?x?x?xf32>) -> tensor<i32>
  %bs = stablehlo.multiply %b, %s : tensor<i32>
  %bs_vec = stablehlo.reshape %bs : (tensor<i32>) -> tensor<1xi32>
  %d_vec = stablehlo.reshape %d : (tensor<i32>) -> tensor<1xi32>
  %flat_shape = stablehlo.concatenate %bs_vec, %d_vec, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  %flat = stablehlo.dynamic_reshape %a, %flat_shape : (tensor<?x?x?xf32>, tensor<2xi32>) -> tensor<?x?xf32>
  %expected = flow.tensor.dynamic_constant dense<> : tensor<0x4xf32> -> tensor<?x?xf32>
  check.expect_eq(%flat, %expected) : tensor<?x?xf32>
  return
}
