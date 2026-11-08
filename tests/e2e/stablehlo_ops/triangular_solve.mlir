// Expected values: L = [[2, 0], [1, 2]], solved exactly in f32. The unread
// upper triangle of each a holds 99.

// Left lower: L x = b per batch; batch k scales b by k + 1.
func.func @left_lower() {
  %a = util.unfoldable_constant dense<[[[2.0, 99.0], [1.0, 2.0]], [[2.0, 99.0], [1.0, 2.0]], [[2.0, 99.0], [1.0, 2.0]]]> : tensor<3x2x2xf32>
  %b = util.unfoldable_constant dense<[[[2.0, 4.0], [5.0, 10.0]], [[4.0, 8.0], [10.0, 20.0]], [[6.0, 12.0], [15.0, 30.0]]]> : tensor<3x2x2xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<3x2x2xf32>, tensor<3x2x2xf32>) -> tensor<3x2x2xf32>
  check.expect_almost_eq_const(%x, dense<[[[1.0, 2.0], [2.0, 4.0]], [[2.0, 4.0], [4.0, 8.0]], [[3.0, 6.0], [6.0, 12.0]]]> : tensor<3x2x2xf32>) : tensor<3x2x2xf32>
  return
}

// Right lower: x L = b with b = [[4, 4]] gives [[1, 2]]; three right-hand
// sides as rows.
func.func @right_lower() {
  %a = util.unfoldable_constant dense<[[2.0, 99.0], [1.0, 2.0]]> : tensor<2x2xf32>
  %b = util.unfoldable_constant dense<[[4.0, 4.0], [8.0, 8.0], [2.0, 0.0]]> : tensor<3x2xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = false, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<2x2xf32>, tensor<3x2xf32>) -> tensor<3x2xf32>
  check.expect_almost_eq_const(%x, dense<[[1.0, 2.0], [2.0, 4.0], [1.0, 0.0]]> : tensor<3x2xf32>) : tensor<3x2xf32>
  return
}

// Right with transpose: x L^T = b; L^T = [[2, 1], [0, 2]] and x = [[1, 2]]
// gives b = [[2, 5]].
func.func @right_transpose() {
  %a = util.unfoldable_constant dense<[[2.0, 99.0], [1.0, 2.0]]> : tensor<2x2xf32>
  %b = util.unfoldable_constant dense<[[2.0, 5.0], [4.0, 10.0], [0.0, 2.0]]> : tensor<3x2xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = false, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose TRANSPOSE>
  } : (tensor<2x2xf32>, tensor<3x2xf32>) -> tensor<3x2xf32>
  check.expect_almost_eq_const(%x, dense<[[1.0, 2.0], [2.0, 4.0], [0.0, 1.0]]> : tensor<3x2xf32>) : tensor<3x2xf32>
  return
}

// Adjoint equals transpose for real coefficients.
func.func @right_adjoint_real() {
  %a = util.unfoldable_constant dense<[[2.0, 99.0], [1.0, 2.0]]> : tensor<2x2xf32>
  %b = util.unfoldable_constant dense<[[2.0, 5.0], [4.0, 10.0], [0.0, 2.0]]> : tensor<3x2xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = false, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose ADJOINT>
  } : (tensor<2x2xf32>, tensor<3x2xf32>) -> tensor<3x2xf32>
  check.expect_almost_eq_const(%x, dense<[[1.0, 2.0], [2.0, 4.0], [0.0, 1.0]]> : tensor<3x2xf32>) : tensor<3x2xf32>
  return
}

// Left adjoint on complex input: a = [[2, 0], [1+i, 3]], a^H = [[2, 1-i],
// [0, 3]]; x = [[1], [i]] gives b = [[3+i], [3i]]. The second column solves
// x = [[0], [1]] from b = [[1-i], [3]].
func.func @left_adjoint_complex() {
  %a = util.unfoldable_constant dense<[[(2.0, 0.0), (99.0, 99.0)], [(1.0, 1.0), (3.0, 0.0)]]> : tensor<2x2xcomplex<f32>>
  %b = util.unfoldable_constant dense<[[(3.0, 1.0), (1.0, -1.0)], [(0.0, 3.0), (3.0, 0.0)]]> : tensor<2x2xcomplex<f32>>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose ADJOINT>
  } : (tensor<2x2xcomplex<f32>>, tensor<2x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
  %re = stablehlo.real %x : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xf32>
  %im = stablehlo.imag %x : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xf32>
  check.expect_almost_eq_const(%re, dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  check.expect_almost_eq_const(%im, dense<[[0.0, 0.0], [1.0, 0.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  return
}

// Left transpose on complex input conjugates nothing: a^T = [[2, 1+i], [0, 3]];
// x = [[1], [i]] gives b = [[1+i], [3i]], and x = [[0], [1]] gives
// b = [[1+i], [3]].
func.func @left_transpose_complex() {
  %a = util.unfoldable_constant dense<[[(2.0, 0.0), (99.0, 99.0)], [(1.0, 1.0), (3.0, 0.0)]]> : tensor<2x2xcomplex<f32>>
  %b = util.unfoldable_constant dense<[[(1.0, 1.0), (1.0, 1.0)], [(0.0, 3.0), (3.0, 0.0)]]> : tensor<2x2xcomplex<f32>>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose TRANSPOSE>
  } : (tensor<2x2xcomplex<f32>>, tensor<2x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
  %re = stablehlo.real %x : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xf32>
  %im = stablehlo.imag %x : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xf32>
  check.expect_almost_eq_const(%re, dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  check.expect_almost_eq_const(%im, dense<[[0.0, 0.0], [1.0, 0.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  return
}

// The diagonal satisfies StableHLO's unit-diagonal precondition.
func.func @unit_diagonal() {
  %a = util.unfoldable_constant dense<[[1.0, 99.0], [2.0, 1.0]]> : tensor<2x2xf32>
  %b = util.unfoldable_constant dense<[[1.0, 3.0, 0.0], [4.0, 6.0, 5.0]]> : tensor<2x3xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = true,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq_const(%x, dense<[[1.0, 3.0, 0.0], [2.0, 0.0, 5.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  return
}

// A batch extent known only at run time.
func.func @dynamic_batch() {
  %a = flow.tensor.dynamic_constant dense<[[[2.0, 99.0], [1.0, 2.0]], [[2.0, 99.0], [1.0, 2.0]]]> : tensor<2x2x2xf32> -> tensor<?x2x2xf32>
  %b = flow.tensor.dynamic_constant dense<[[[2.0], [5.0]], [[4.0], [10.0]]]> : tensor<2x2x1xf32> -> tensor<?x2x1xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<?x2x2xf32>, tensor<?x2x1xf32>) -> tensor<?x2x1xf32>
  %static = tensor.cast %x : tensor<?x2x1xf32> to tensor<2x2x1xf32>
  check.expect_almost_eq_const(%static, dense<[[[1.0], [2.0]], [[2.0], [4.0]]]> : tensor<2x2x1xf32>) : tensor<2x2x1xf32>
  return
}

// No right-hand sides: an empty result.
func.func @empty_rhs() {
  %a = util.unfoldable_constant dense<[[2.0, 99.0], [1.0, 2.0]]> : tensor<2x2xf32>
  %b = util.unfoldable_constant dense<> : tensor<2x0xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<2x2xf32>, tensor<2x0xf32>) -> tensor<2x0xf32>
  check.expect_eq_const(%x, dense<> : tensor<2x0xf32>) : tensor<2x0xf32>
  return
}

// Run-time empty right-hand sides reach the dispatch.
func.func @empty_rhs_dynamic() {
  %a = util.unfoldable_constant dense<[[2.0, 99.0], [1.0, 2.0]]> : tensor<2x2xf32>
  %full = util.unfoldable_constant dense<[[2.0, 4.0], [5.0, 10.0]]> : tensor<2x2xf32>
  %n = util.unfoldable_constant 0 : index
  %b = tensor.extract_slice %full[0, 0] [2, %n] [1, 1] : tensor<2x2xf32> to tensor<2x?xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<2x2xf32>, tensor<2x?xf32>) -> tensor<2x?xf32>
  check.expect_eq(%x, %b) : tensor<2x?xf32>
  return
}

// Left upper: U = [[2, 1, 3], [0, 4, 1], [0, 0, 5]] with 99 in the unread
// lower triangle; x = [[1, 2], [2, 1], [1, 3]] gives b = U x.
func.func @left_upper() {
  %a = util.unfoldable_constant dense<[[2.0, 1.0, 3.0], [99.0, 4.0, 1.0], [99.0, 99.0, 5.0]]> : tensor<3x3xf32>
  %b = util.unfoldable_constant dense<[[7.0, 14.0], [9.0, 7.0], [5.0, 15.0]]> : tensor<3x2xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = false, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<3x3xf32>, tensor<3x2xf32>) -> tensor<3x2xf32>
  check.expect_almost_eq_const(%x, dense<[[1.0, 2.0], [2.0, 1.0], [1.0, 3.0]]> : tensor<3x2xf32>) : tensor<3x2xf32>
  return
}

// Right upper with transpose: x U^T = b, the transpose of @left_upper.
func.func @right_upper_transpose() {
  %a = util.unfoldable_constant dense<[[2.0, 1.0, 3.0], [99.0, 4.0, 1.0], [99.0, 99.0, 5.0]]> : tensor<3x3xf32>
  %b = util.unfoldable_constant dense<[[7.0, 9.0, 5.0], [14.0, 7.0, 15.0]]> : tensor<2x3xf32>
  %x = "stablehlo.triangular_solve"(%a, %b) {
    left_side = false, lower = false, unit_diagonal = false,
    transpose_a = #stablehlo<transpose TRANSPOSE>
  } : (tensor<3x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq_const(%x, dense<[[1.0, 2.0, 1.0], [2.0, 1.0, 3.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  return
}
