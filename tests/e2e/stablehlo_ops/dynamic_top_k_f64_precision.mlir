// Cases that need f64 bits f32 cannot hold; targets that demote f64 to
// f32 cannot run them.

func.func @f64_adjacent() {
  %raw = util.unfoldable_constant dense<[4607182418800017408, 4607182418800017409]> : tensor<2xi64>
  %input = stablehlo.bitcast_convert %raw : (tensor<2xi64>) -> tensor<2xf64>
  %k = util.unfoldable_constant dense<1> : tensor<i64>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<2xf64>, tensor<i64>) -> (tensor<?xf64>, tensor<?xi32>)
  %value_bits = stablehlo.bitcast_convert %values : (tensor<?xf64>) -> tensor<?xi64>
  %static_bits = tensor.cast %value_bits : tensor<?xi64> to tensor<1xi64>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<1xi32>
  check.expect_eq_const(%static_bits, dense<[4607182418800017409]> : tensor<1xi64>) : tensor<1xi64>
  check.expect_eq_const(%static_indices, dense<[1]> : tensor<1xi32>) : tensor<1xi32>
  return
}
