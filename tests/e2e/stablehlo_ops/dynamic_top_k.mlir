func.func @dynamic_top_k_f32_k2() {
  %input = util.unfoldable_constant dense<[3.0, 5.0, 5.0, 1.0]> : tensor<4xf32>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf32>, tensor<i32>) -> (tensor<?xf32>, tensor<?xi32>)
  %static_values = tensor.cast %values : tensor<?xf32> to tensor<2xf32>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<2xi32>
  check.expect_eq_const(%static_values, dense<[5.0, 5.0]> : tensor<2xf32>) : tensor<2xf32>
  check.expect_eq_const(%static_indices, dense<[1, 2]> : tensor<2xi32>) : tensor<2xi32>
  return
}

func.func @dynamic_top_k_f32_k0() {
  %input = util.unfoldable_constant dense<[3.0, 5.0, 5.0, 1.0]> : tensor<4xf32>
  %k = util.unfoldable_constant dense<0> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf32>, tensor<i32>) -> (tensor<?xf32>, tensor<?xi32>)
  %static_values = tensor.cast %values : tensor<?xf32> to tensor<0xf32>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<0xi32>
  check.expect_eq_const(%static_values, dense<> : tensor<0xf32>) : tensor<0xf32>
  check.expect_eq_const(%static_indices, dense<> : tensor<0xi32>) : tensor<0xi32>
  return
}

func.func @dynamic_top_k_f32_k4() {
  %input = util.unfoldable_constant dense<[3.0, 5.0, 5.0, 1.0]> : tensor<4xf32>
  %k = util.unfoldable_constant dense<4> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf32>, tensor<i32>) -> (tensor<?xf32>, tensor<?xi32>)
  %static_values = tensor.cast %values : tensor<?xf32> to tensor<4xf32>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<4xi32>
  check.expect_eq_const(%static_values, dense<[5.0, 5.0, 3.0, 1.0]> : tensor<4xf32>) : tensor<4xf32>
  check.expect_eq_const(%static_indices, dense<[1, 2, 0, 3]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @dynamic_top_k_signed_i32() {
  %input = util.unfoldable_constant dense<[-1, 5, 2, -3]> : tensor<4xi32>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xi32>, tensor<i32>) -> (tensor<?xi32>, tensor<?xi32>)
  %static_values = tensor.cast %values : tensor<?xi32> to tensor<2xi32>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<2xi32>
  check.expect_eq_const(%static_values, dense<[5, 2]> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%static_indices, dense<[1, 2]> : tensor<2xi32>) : tensor<2xi32>
  return
}

func.func @dynamic_top_k_unsigned_ui32() {
  %bits = util.unfoldable_constant dense<[-1, 1, -2147483648, 0]> : tensor<4xi32>
  %input = stablehlo.bitcast_convert %bits : (tensor<4xi32>) -> tensor<4xui32>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xui32>, tensor<i32>) -> (tensor<?xui32>, tensor<?xi32>)
  %values_i32 = stablehlo.bitcast_convert %values : (tensor<?xui32>) -> tensor<?xi32>
  %static_values = tensor.cast %values_i32 : tensor<?xi32> to tensor<2xi32>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<2xi32>
  check.expect_eq_const(%static_values, dense<[-1, -2147483648]> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%static_indices, dense<[0, 2]> : tensor<2xi32>) : tensor<2xi32>
  return
}

func.func private @dynamic_top_k_2d(%input: tensor<?x?xf32>, %k: tensor<i32>) -> (tensor<?x?xf32>, tensor<?x?xi32>) attributes {no_inline} {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<?x?xf32>, tensor<i32>) -> (tensor<?x?xf32>, tensor<?x?xi32>)
  return %values, %indices : tensor<?x?xf32>, tensor<?x?xi32>
}

func.func @dynamic_top_k_2d_runtime() {
  %input = util.unfoldable_constant dense<[[1.0, 5.0, 5.0, 2.0], [7.0, 3.0, 7.0, 0.0]]> : tensor<2x4xf32>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %dynamic_input = tensor.cast %input : tensor<2x4xf32> to tensor<?x?xf32>
  %values, %indices = func.call @dynamic_top_k_2d(%dynamic_input, %k) : (tensor<?x?xf32>, tensor<i32>) -> (tensor<?x?xf32>, tensor<?x?xi32>)
  %static_values = tensor.cast %values : tensor<?x?xf32> to tensor<2x2xf32>
  %static_indices = tensor.cast %indices : tensor<?x?xi32> to tensor<2x2xi32>
  check.expect_eq_const(%static_values, dense<[[5.0, 5.0], [7.0, 7.0]]> : tensor<2x2xf32>) : tensor<2x2xf32>
  check.expect_eq_const(%static_indices, dense<[[1, 2], [0, 2]]> : tensor<2x2xi32>) : tensor<2x2xi32>
  return
}

func.func @dynamic_top_k_static_batch() {
  %input = util.unfoldable_constant dense<[[3.0, 1.0, 4.0, 1.0, 5.0], [9.0, 2.0, 6.0, 5.0, 3.0], [5.0, 5.0, 5.0, 0.0, -1.0]]> : tensor<3x5xf32>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<3x5xf32>, tensor<i32>) -> (tensor<3x?xf32>, tensor<3x?xi32>)
  %static_values = tensor.cast %values : tensor<3x?xf32> to tensor<3x2xf32>
  %static_indices = tensor.cast %indices : tensor<3x?xi32> to tensor<3x2xi32>
  check.expect_eq_const(%static_values, dense<[[5.0, 4.0], [9.0, 6.0], [5.0, 5.0]]> : tensor<3x2xf32>) : tensor<3x2xf32>
  check.expect_eq_const(%static_indices, dense<[[4, 2], [0, 2], [0, 1]]> : tensor<3x2xi32>) : tensor<3x2xi32>
  return
}

func.func @f64_totalorder() {
  %raw = util.unfoldable_constant dense<[-9223372036854775808, 0, 4607182418800017408, -4616189618054758400]> : tensor<4xi64>
  %input = stablehlo.bitcast_convert %raw : (tensor<4xi64>) -> tensor<4xf64>
  %k = util.unfoldable_constant dense<4> : tensor<i64>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf64>, tensor<i64>) -> (tensor<?xf64>, tensor<?xi32>)
  %value_bits = stablehlo.bitcast_convert %values : (tensor<?xf64>) -> tensor<?xi64>
  %static_bits = tensor.cast %value_bits : tensor<?xi64> to tensor<4xi64>
  %static_indices = tensor.cast %indices : tensor<?xi32> to tensor<4xi32>
  check.expect_eq_const(%static_bits, dense<[4607182418800017408, 0, -9223372036854775808, -4616189618054758400]> : tensor<4xi64>) : tensor<4xi64>
  check.expect_eq_const(%static_indices, dense<[2, 1, 0, 3]> : tensor<4xi32>) : tensor<4xi32>
  return
}

// The all-ones -NaN is the least f32 in total order and ties with the topk
// fill; it must still appear with its own index.
func.func @f32_nan_totalorder() {
  %raw = util.unfoldable_constant dense<[[-1, 2143289344, -8388608], [1065353216, -2147483648, 0]]> : tensor<2x3xi32>
  %input = stablehlo.bitcast_convert %raw : (tensor<2x3xi32>) -> tensor<2x3xf32>
  %k = util.unfoldable_constant dense<3> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<2x3xf32>, tensor<i32>) -> (tensor<2x?xf32>, tensor<2x?xi32>)
  %value_bits = stablehlo.bitcast_convert %values : (tensor<2x?xf32>) -> tensor<2x?xi32>
  %static_bits = tensor.cast %value_bits : tensor<2x?xi32> to tensor<2x3xi32>
  %static_indices = tensor.cast %indices : tensor<2x?xi32> to tensor<2x3xi32>
  check.expect_eq_const(%static_bits, dense<[[2143289344, -8388608, -1], [1065353216, 0, -2147483648]]> : tensor<2x3xi32>) : tensor<2x3xi32>
  check.expect_eq_const(%static_indices, dense<[[1, 2, 0], [0, 2, 1]]> : tensor<2x3xi32>) : tensor<2x3xi32>
  return
}

func.func @dynamic_top_k_boolean() {
  %input = util.unfoldable_constant dense<[false, true, true, false]> : tensor<4xi1>
  %k = util.unfoldable_constant dense<3> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xi1>, tensor<i32>) -> (tensor<?xi1>, tensor<?xi32>)
  %v = tensor.cast %values : tensor<?xi1> to tensor<3xi1>
  %i = tensor.cast %indices : tensor<?xi32> to tensor<3xi32>
  check.expect_eq_const(%v, dense<[true, true, false]> : tensor<3xi1>) : tensor<3xi1>
  check.expect_eq_const(%i, dense<[1, 2, 0]> : tensor<3xi32>) : tensor<3xi32>
  return
}

// Minimum-valued inputs must displace the initialization sentinel and retain
// their own indices even when the complete input is selected.
func.func @dynamic_top_k_minimum_values() {
  %input = util.unfoldable_constant dense<[-2147483648, -2147483648]> : tensor<2xi32>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<2xi32>, tensor<i32>) -> (tensor<?xi32>, tensor<?xi32>)
  %v = tensor.cast %values : tensor<?xi32> to tensor<2xi32>
  %i = tensor.cast %indices : tensor<?xi32> to tensor<2xi32>
  check.expect_eq_const(%v, dense<-2147483648> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%i, dense<[0, 1]> : tensor<2xi32>) : tensor<2xi32>
  return
}

func.func @dynamic_top_k_empty_input() {
  %input = util.unfoldable_constant dense<> : tensor<2x0xf32>
  %k = util.unfoldable_constant dense<0> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<2x0xf32>, tensor<i32>) -> (tensor<2x?xf32>, tensor<2x?xi32>)
  %v = tensor.cast %values : tensor<2x?xf32> to tensor<2x0xf32>
  %i = tensor.cast %indices : tensor<2x?xi32> to tensor<2x0xi32>
  check.expect_eq_const(%v, dense<> : tensor<2x0xf32>) : tensor<2x0xf32>
  check.expect_eq_const(%i, dense<> : tensor<2x0xi32>) : tensor<2x0xi32>
  return
}

func.func @dynamic_top_k_signed_i8() {
  %input = util.unfoldable_constant dense<[-128, 127, 127, -1]> : tensor<4xi8>
  %k = util.unfoldable_constant dense<3> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xi8>, tensor<i32>) -> (tensor<?xi8>, tensor<?xi32>)
  %v = tensor.cast %values : tensor<?xi8> to tensor<3xi8>
  %i = tensor.cast %indices : tensor<?xi32> to tensor<3xi32>
  check.expect_eq_const(%v, dense<[127, 127, -1]> : tensor<3xi8>) : tensor<3xi8>
  check.expect_eq_const(%i, dense<[1, 2, 3]> : tensor<3xi32>) : tensor<3xi32>
  return
}

func.func @dynamic_top_k_unsigned_ui8() {
  %bits = util.unfoldable_constant dense<[-1, 1, -128, 0]> : tensor<4xi8>
  %input = stablehlo.bitcast_convert %bits : (tensor<4xi8>) -> tensor<4xui8>
  %k = util.unfoldable_constant dense<2> : tensor<i32>
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xui8>, tensor<i32>) -> (tensor<?xui8>, tensor<?xi32>)
  %out_bits = stablehlo.bitcast_convert %values : (tensor<?xui8>) -> tensor<?xi8>
  %v = tensor.cast %out_bits : tensor<?xi8> to tensor<2xi8>
  %i = tensor.cast %indices : tensor<?xi32> to tensor<2xi32>
  check.expect_eq_const(%v, dense<[-1, -128]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%i, dense<[0, 2]> : tensor<2xi32>) : tensor<2xi32>
  return
}
