// f16 tensors keep two bytes per element on targets without 16-bit storage.

func.func @f16_tail_3x1() {
  %input = util.unfoldable_constant dense<[[1.0], [2.0], [3.0]]> : tensor<3x1xf16>
  %sum = arith.addf %input, %input : tensor<3x1xf16>
  check.expect_eq_const(%sum, dense<[[2.0], [4.0], [6.0]]> : tensor<3x1xf16>) : tensor<3x1xf16>
  return
}

// Neighbouring elements share a 32-bit word and are written by different
// invocations.
func.func @f16_odd_3x5() {
  %input = util.unfoldable_constant dense<[[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0, 15.0]]> : tensor<3x5xf16>
  %sum = arith.addf %input, %input : tensor<3x5xf16>
  check.expect_eq_const(%sum, dense<[[2.0, 4.0, 6.0, 8.0, 10.0], [12.0, 14.0, 16.0, 18.0, 20.0], [22.0, 24.0, 26.0, 28.0, 30.0]]> : tensor<3x5xf16>) : tensor<3x5xf16>
  return
}

func.func @f16_rows_4x128() {
  %lhs = util.unfoldable_constant dense<1.5> : tensor<4x128xf16>
  %rhs = util.unfoldable_constant dense<2.25> : tensor<4x128xf16>
  %sum = arith.addf %lhs, %rhs : tensor<4x128xf16>
  check.expect_eq_const(%sum, dense<3.75> : tensor<4x128xf16>) : tensor<4x128xf16>
  return
}

// Vectorised accesses: four f16 per thread, two per 32-bit word.
func.func @f16_vector_4x256() {
  %lhs = util.unfoldable_constant dense<1.5> : tensor<4x256xf16>
  %rhs = util.unfoldable_constant dense<2.25> : tensor<4x256xf16>
  %sum = arith.addf %lhs, %rhs : tensor<4x256xf16>
  check.expect_eq_const(%sum, dense<3.75> : tensor<4x256xf16>) : tensor<4x256xf16>
  return
}

func.func @f16_matmul_64x32x48() {
  %lhs = util.unfoldable_constant dense<0.5> : tensor<64x32xf16>
  %rhs = util.unfoldable_constant dense<0.25> : tensor<32x48xf16>
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x48xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<64x48xf16>) -> tensor<64x48xf16>
  %product = linalg.matmul ins(%lhs, %rhs : tensor<64x32xf16>, tensor<32x48xf16>) outs(%init : tensor<64x48xf16>) -> tensor<64x48xf16>
  check.expect_eq_const(%product, dense<4.0> : tensor<64x48xf16>) : tensor<64x48xf16>
  return
}
