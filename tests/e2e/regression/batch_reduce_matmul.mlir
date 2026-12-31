// batch_reduce_matmul loops are (b, m, n, k) with b and k both reductions. The
// batch reduction must not be distributed across threads (iree-org/iree#25154).

func.func @batch_reduce_matmul_2x2x2() {
  %lhs = util.unfoldable_constant dense<[[[-6, 5], [3, 7]],
                                         [[0, 2], [8, 4]]]> : tensor<2x2x2xi32>
  %rhs = util.unfoldable_constant dense<[[[2, 1], [1, 7]],
                                         [[-4, 5], [3, -8]]]> : tensor<2x2x2xi32>
  %c0 = arith.constant 0 : i32
  %init = tensor.empty() : tensor<2x2xi32>
  %fill = linalg.fill ins(%c0 : i32) outs(%init : tensor<2x2xi32>) -> tensor<2x2xi32>
  %result = linalg.batch_reduce_matmul
      ins(%lhs, %rhs : tensor<2x2x2xi32>, tensor<2x2x2xi32>)
      outs(%fill : tensor<2x2xi32>) -> tensor<2x2xi32>
  check.expect_eq_const(%result, dense<[[-1, 13], [-7, 60]]> : tensor<2x2xi32>) : tensor<2x2xi32>
  return
}

func.func @batch_reduce_matmul_3x4x5x6() {
  %lhs = util.unfoldable_constant dense<[
      [[0, 3, 4, 0, -5], [-5, -4, 2, 1, 4], [-3, -1, 0, -3, -1], [5, -3, -1, 2, 2]],
      [[4, -4, 2, -5, 1], [4, 4, 2, 1, 4], [-4, -5, -4, 3, 3], [-2, 5, 4, 3, 2]],
      [[-2, 1, 0, -4, 4], [-2, -1, 3, -4, 5], [-1, -5, -2, 4, -3], [-5, -1, 4, -3, 2]]
      ]> : tensor<3x4x5xi32>
  %rhs = util.unfoldable_constant dense<[
      [[2, 5, 4, 3, 1, 4], [-2, 2, 2, -1, 0, 4], [-2, 1, 3, -5, -3, 5], [2, 2, 4, 2, -2, 5], [-5, 3, 2, 2, -4, -4]],
      [[-2, -5, 3, 1, -1, 0], [1, -3, 0, 2, 3, -1], [-1, 2, 2, -1, 4, -5], [-3, -5, 5, 2, -4, 2], [4, 3, 5, -1, -5, -4]],
      [[4, 3, -3, -2, -4, -3], [2, -3, 5, 1, -5, 4], [-3, 1, 1, -3, 2, 2], [-5, 1, 0, -4, 5, -1], [1, -5, 1, 0, -4, -3]]
      ]> : tensor<3x5x6xi32>
  %c0 = arith.constant 0 : i32
  %init = tensor.empty() : tensor<4x6xi32>
  %fill = linalg.fill ins(%c0 : i32) outs(%init : tensor<4x6xi32>) -> tensor<4x6xi32>
  %result = linalg.batch_reduce_matmul
      ins(%lhs, %rhs : tensor<3x4x5xi32>, tensor<3x5x6xi32>)
      outs(%fill : tensor<4x6xi32>) -> tensor<4x6xi32>
  check.expect_eq_const(%result, dense<[
      [34, -14, 19, -29, -18, 34],
      [-11, -67, 40, 7, -58, -68],
      [-26, 24, -45, -36, 10, -24],
      [-1, 1, 66, 48, 17, -6]]> : tensor<4x6xi32>) : tensor<4x6xi32>
  return
}
