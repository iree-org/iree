// Expected values: [[4, 2], [2, 5]] factors as L = [[2, 0], [1, 2]], exactly
// in f32. The zeroed opposite triangle is IREE's implementation choice;
// StableHLO leaves it unspecified.

// Lower, batch k scaled by (k + 1)^2 so L scales by k + 1.
func.func @lower() {
  %a = util.unfoldable_constant dense<[[[4.0, 2.0], [2.0, 5.0]], [[16.0, 8.0], [8.0, 20.0]], [[36.0, 18.0], [18.0, 45.0]]]> : tensor<3x2x2xf32>
  %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x2x2xf32>) -> tensor<3x2x2xf32>
  check.expect_almost_eq_const(%l, dense<[[[2.0, 0.0], [1.0, 2.0]], [[4.0, 0.0], [2.0, 4.0]], [[6.0, 0.0], [3.0, 6.0]]]> : tensor<3x2x2xf32>) : tensor<3x2x2xf32>
  return
}

// Upper gives L^T.
func.func @upper() {
  %a = util.unfoldable_constant dense<[[[4.0, 2.0], [2.0, 5.0]], [[16.0, 8.0], [8.0, 20.0]], [[36.0, 18.0], [18.0, 45.0]]]> : tensor<3x2x2xf32>
  %u = "stablehlo.cholesky"(%a) {lower = false} : (tensor<3x2x2xf32>) -> tensor<3x2x2xf32>
  check.expect_almost_eq_const(%u, dense<[[[2.0, 1.0], [0.0, 2.0]], [[4.0, 2.0], [0.0, 4.0]], [[6.0, 3.0], [0.0, 6.0]]]> : tensor<3x2x2xf32>) : tensor<3x2x2xf32>
  return
}

// Three columns exercise the inner sums: L = [[2, 0, 0], [1, 2, 0], [3, 1, 1]].
func.func @lower_3x3() {
  %a = util.unfoldable_constant dense<[[4.0, 2.0, 6.0], [2.0, 5.0, 5.0], [6.0, 5.0, 11.0]]> : tensor<3x3xf32>
  %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x3xf32>) -> tensor<3x3xf32>
  check.expect_almost_eq_const(%l, dense<[[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 1.0, 1.0]]> : tensor<3x3xf32>) : tensor<3x3xf32>
  return
}

// Complex upper: L = [[2, 0], [1+i, 2]] gives A = L L^H = [[4, 2-2i],
// [2+2i, 6]] and U = L^H = [[2, 1-i], [0, 2]].
func.func @upper_complex() {
  %a = util.unfoldable_constant dense<[[(4.0, 0.0), (2.0, -2.0)], [(2.0, 2.0), (6.0, 0.0)]]> : tensor<2x2xcomplex<f32>>
  %u = "stablehlo.cholesky"(%a) {lower = false} : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
  %re = stablehlo.real %u : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xf32>
  %im = stablehlo.imag %u : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xf32>
  check.expect_almost_eq_const(%re, dense<[[2.0, 1.0], [0.0, 2.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  check.expect_almost_eq_const(%im, dense<[[0.0, -1.0], [0.0, 0.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  return
}

// Complex 3x3: L = [[1, 0, 0], [i, 1, 0], [1, 1+i, 1]] gives A = L L^H =
// [[1, -i, 1], [i, 2, 1], [1, 1, 4]]. L[2][1] needs the conjugate in the inner
// sum; without it the result is 1-i.
func.func @lower_complex_3x3() {
  %a = util.unfoldable_constant dense<[[(1.0, 0.0), (0.0, -1.0), (1.0, 0.0)], [(0.0, 1.0), (2.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (1.0, 0.0), (4.0, 0.0)]]> : tensor<3x3xcomplex<f32>>
  %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x3xcomplex<f32>>) -> tensor<3x3xcomplex<f32>>
  %re = stablehlo.real %l : (tensor<3x3xcomplex<f32>>) -> tensor<3x3xf32>
  %im = stablehlo.imag %l : (tensor<3x3xcomplex<f32>>) -> tensor<3x3xf32>
  check.expect_almost_eq_const(%re, dense<[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]> : tensor<3x3xf32>) : tensor<3x3xf32>
  check.expect_almost_eq_const(%im, dense<[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]> : tensor<3x3xf32>) : tensor<3x3xf32>
  return
}

// The same A read from its upper triangle gives U = L^H =
// [[1, -i, 1], [0, 1, 1-i], [0, 0, 1]].
func.func @upper_complex_3x3() {
  %a = util.unfoldable_constant dense<[[(1.0, 0.0), (0.0, -1.0), (1.0, 0.0)], [(0.0, 1.0), (2.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (1.0, 0.0), (4.0, 0.0)]]> : tensor<3x3xcomplex<f32>>
  %u = "stablehlo.cholesky"(%a) {lower = false} : (tensor<3x3xcomplex<f32>>) -> tensor<3x3xcomplex<f32>>
  %re = stablehlo.real %u : (tensor<3x3xcomplex<f32>>) -> tensor<3x3xf32>
  %im = stablehlo.imag %u : (tensor<3x3xcomplex<f32>>) -> tensor<3x3xf32>
  check.expect_almost_eq_const(%re, dense<[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]> : tensor<3x3xf32>) : tensor<3x3xf32>
  check.expect_almost_eq_const(%im, dense<[[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]> : tensor<3x3xf32>) : tensor<3x3xf32>
  return
}

// Empty matrices and an empty batch give empty results.
func.func @empty() {
  %a = util.unfoldable_constant dense<> : tensor<2x0x0xf32>
  %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<2x0x0xf32>) -> tensor<2x0x0xf32>
  check.expect_eq_const(%l, dense<> : tensor<2x0x0xf32>) : tensor<2x0x0xf32>
  %b = util.unfoldable_constant dense<> : tensor<0x3x3xf32>
  %u = "stablehlo.cholesky"(%b) {lower = false} : (tensor<0x3x3xf32>) -> tensor<0x3x3xf32>
  check.expect_eq_const(%u, dense<> : tensor<0x3x3xf32>) : tensor<0x3x3xf32>
  return
}

// Run-time matrix extents.
func.func @dynamic_matrix() {
  %a = flow.tensor.dynamic_constant dense<[[[4.0, 2.0], [2.0, 5.0]], [[16.0, 8.0], [8.0, 20.0]]]> : tensor<2x2x2xf32> -> tensor<2x?x?xf32>
  %e = flow.tensor.dynamic_constant dense<[[[2.0, 0.0], [1.0, 2.0]], [[4.0, 0.0], [2.0, 4.0]]]> : tensor<2x2x2xf32> -> tensor<2x?x?xf32>
  %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<2x?x?xf32>) -> tensor<2x?x?xf32>
  check.expect_almost_eq(%l, %e) : tensor<2x?x?xf32>
  return
}

// Run-time empty matrices reach the dispatch, whose column loop is empty.
func.func @empty_dynamic() {
  %full = util.unfoldable_constant dense<[[[4.0, 2.0], [2.0, 5.0]], [[16.0, 8.0], [8.0, 20.0]]]> : tensor<2x2x2xf32>
  %n = util.unfoldable_constant 0 : index
  %a = tensor.extract_slice %full[0, 0, 0] [2, %n, %n] [1, 1, 1] : tensor<2x2x2xf32> to tensor<2x?x?xf32>
  %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<2x?x?xf32>) -> tensor<2x?x?xf32>
  check.expect_eq(%l, %a) : tensor<2x?x?xf32>
  return
}
