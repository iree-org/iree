// Bit patterns of f64 values, which targets without f64 hold demoted to f32.
// Every f64 here is the widening of an f32 or rounds to one.

func.func @widened_bits() {
  %input = util.unfoldable_constant dense<[[-0.0, 1.0, 0.5], [-2.0, 1024.0, 0.0]]> : tensor<2x3xf64>
  %bits = stablehlo.bitcast_convert %input : (tensor<2x3xf64>) -> tensor<2x3xi64>
  check.expect_eq_const(%bits, dense<[[-9223372036854775808, 4607182418800017408, 4602678819172646912], [-4611686018427387904, 4652218415073722368, 0]]> : tensor<2x3xi64>) : tensor<2x3xi64>
  return
}

// f32 subnormals widen to normal f64 values.
func.func @widened_subnormal_bits() {
  %f32_bits = util.unfoldable_constant dense<[[1, 4194304, -2147483645]]> : tensor<1x3xi32>
  %narrow = stablehlo.bitcast_convert %f32_bits : (tensor<1x3xi32>) -> tensor<1x3xf32>
  %wide = stablehlo.convert %narrow : (tensor<1x3xf32>) -> tensor<1x3xf64>
  %bits = stablehlo.bitcast_convert %wide : (tensor<1x3xf64>) -> tensor<1x3xi64>
  check.expect_eq_const(%bits, dense<[[3936146074321813504, 4035225266123964416, -5280470563091906560]]> : tensor<1x3xi64>) : tensor<1x3xi64>
  return
}

// Ties round to even, including the tie above the largest f32, and a NaN
// stays a NaN.
func.func @bits_rounded_to_f32() {
  %bits = util.unfoldable_constant dense<[[4607182418800017409, 4607182419068452864], [4607182419605323776, 3936146074321813504], [9218868437227405313, 5183643171103440896]]> : tensor<3x2xi64>
  %values = stablehlo.bitcast_convert %bits : (tensor<3x2xi64>) -> tensor<3x2xf64>
  %narrow = stablehlo.convert %values : (tensor<3x2xf64>) -> tensor<3x2xf32>
  %result = stablehlo.bitcast_convert %narrow : (tensor<3x2xf32>) -> tensor<3x2xi32>
  check.expect_eq_const(%result, dense<[[1065353216, 1065353216], [1065353218, 1], [2143289344, 2139095040]]> : tensor<3x2xi32>) : tensor<3x2xi32>
  return
}


// Signalling NaNs quiet during widening without losing their sign or payload.
func.func @widened_signalling_nan_bits() {
  %raw = util.unfoldable_constant dense<[2139095041, -8388607]> : tensor<2xi32>
  %input = stablehlo.bitcast_convert %raw : (tensor<2xi32>) -> tensor<2xf32>
  %wide = stablehlo.convert %input : (tensor<2xf32>) -> tensor<2xf64>
  %bits = stablehlo.bitcast_convert %wide : (tensor<2xf64>) -> tensor<2xi64>
  check.expect_eq_const(%bits, dense<[9221120237577961472, -2251799276814336]> : tensor<2xi64>) : tensor<2xi64>
  return
}
