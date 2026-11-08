func.func @math_sin() {
  %real = util.unfoldable_constant dense<[0., 1., 1., -1.]> : tensor<4xf32>
  %imag = util.unfoldable_constant dense<[0., 1., -1., 1.]> : tensor<4xf32>
  %complex = "stablehlo.complex"(%real, %imag) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xcomplex<f32>>
  %result = "stablehlo.sine"(%complex) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %result_real = "stablehlo.real"(%result) : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  %result_imag = "stablehlo.imag"(%result) : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  check.expect_almost_eq_const(%result_real, dense<[0., 1.29846, 1.29846, -1.29846]> : tensor<4xf32>) : tensor<4xf32>
  check.expect_almost_eq_const(%result_imag, dense<[0., 0.634964, -0.634964, 0.634964]> : tensor<4xf32>) : tensor<4xf32>
  return
}

func.func @math_exp() {
  %real = util.unfoldable_constant dense<[0., 1., 1., -1.]> : tensor<4xf32>
  %imag = util.unfoldable_constant dense<[0., 1., -1., 1.]> : tensor<4xf32>
  %complex = "stablehlo.complex"(%real, %imag) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xcomplex<f32>>
  %result = "stablehlo.exponential"(%complex) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %result_real = "stablehlo.real"(%result) : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  %result_imag = "stablehlo.imag"(%result) : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  check.expect_almost_eq_const(%result_real, dense<[1., 1.46869, 1.46869, 0.19876]> : tensor<4xf32>) : tensor<4xf32>
  check.expect_almost_eq_const(%result_imag, dense<[0., 2.28735, -2.28735, 0.30956]> : tensor<4xf32>) : tensor<4xf32>
  return
}

// Squaring either component would overflow or underflow even though the
// quotient is finite. Cover both branches of range-reduced division.
func.func @divide_finite_range() {
  %real = util.unfoldable_constant dense<[1.e20, 1.e-20, 1.e20, 1.e-20]> : tensor<4xf32>
  %imag = util.unfoldable_constant dense<[1.e20, 1.e-20, 2.e20, 2.e-20]> : tensor<4xf32>
  %value = stablehlo.complex %real, %imag : tensor<4xcomplex<f32>>
  %quotient = stablehlo.divide %value, %value : tensor<4xcomplex<f32>>
  %result_real = stablehlo.real %quotient : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  %result_imag = stablehlo.imag %quotient : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  check.expect_almost_eq_const(%result_real, dense<1.> : tensor<4xf32>) : tensor<4xf32>
  check.expect_almost_eq_const(%result_imag, dense<0.> : tensor<4xf32>) : tensor<4xf32>
  return
}

// Normalize the small result before comparing so an underflow to zero cannot
// pass the absolute tolerance.
func.func @abs_finite_range() {
  %real = util.unfoldable_constant dense<[3.e20, 3.e-20]> : tensor<2xf32>
  %imag = util.unfoldable_constant dense<[4.e20, 4.e-20]> : tensor<2xf32>
  %scale = util.unfoldable_constant dense<[1.e20, 1.e-20]> : tensor<2xf32>
  %value = stablehlo.complex %real, %imag : tensor<2xcomplex<f32>>
  %magnitude = stablehlo.abs %value : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  %normalized = stablehlo.divide %magnitude, %scale : tensor<2xf32>
  check.expect_almost_eq_const(%normalized, dense<5.> : tensor<2xf32>) : tensor<2xf32>
  return
}
