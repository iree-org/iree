// f64 sign at native precision; it crashed AMDGPU instruction selection
// (iree-org/iree#24879).

func.func @sign_f64() {
  %x = util.unfoldable_constant dense<[[-2.5, 0.0, 3.0, -0.0, 7.25], [1.0e300, -1.0e-300, -4.0, 0.5, -0.5], [9.0, -9.0, 0.0, 2.0, -3.0]]> : tensor<3x5xf64>
  %0 = stablehlo.sign %x : tensor<3x5xf64>
  check.expect_eq_const(%0, dense<[[-1.0, 0.0, 1.0, -0.0, 1.0], [1.0, -1.0, -1.0, 1.0, -1.0], [1.0, -1.0, 0.0, 1.0, -1.0]]> : tensor<3x5xf64>) : tensor<3x5xf64>
  return
}
