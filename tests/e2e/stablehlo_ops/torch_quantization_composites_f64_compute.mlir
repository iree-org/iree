// Oracle source pins: PyTorch b50a07471edbdf47bdd042a13b774d3a7a1664d2
// and its FBGEMM dependency bf6dce360a4fe133bc779e2fd036277678509f95.
// Per-channel dequantization multiplies by the f64 scales; targets without
// f64 arithmetic cannot compile it.
module {
  func.func @qint8_per_channel_negative_axis() {
    %input_bits = util.unfoldable_constant dense<[[1056964608, 1065353216], [-1090519040, -1082130432]]> : tensor<2x2xi32>
    %input = stablehlo.bitcast_convert %input_bits : (tensor<2x2xi32>) -> tensor<2x2xf32>
    %scales = stablehlo.constant dense<[0.5, 1.0]> : tensor<2xf64>
    %zero_points = stablehlo.constant dense<[0, 1]> : tensor<2xi64>
    %payload = func.call @quantize_qint8_per_channel(%input, %scales, %zero_points) : (tensor<2x2xf32>, tensor<2xf64>, tensor<2xi64>) -> tensor<2x2xi8>
    %dequantized = func.call @dequantize_qint8_per_channel(%payload, %scales, %zero_points) : (tensor<2x2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2x2xf32>
    %dequantized_bits = stablehlo.bitcast_convert %dequantized : (tensor<2x2xf32>) -> tensor<2x2xi32>
    check.expect_eq_const(%payload, dense<[[1, 2], [1, 0]]> : tensor<2x2xi8>) : tensor<2x2xi8>
    check.expect_eq_const(%dequantized_bits, dense<[[1056964608, 1065353216], [0, -1082130432]]> : tensor<2x2xi32>) : tensor<2x2xi32>
    return
  }

  func.func private @quantize_qint8_per_channel(%input: tensor<2x2xf32>, %scales: tensor<2xf64>, %zero_points: tensor<2xi64>) -> tensor<2x2xi8> {
    %0 = stablehlo.composite "torch.quantize_per_channel" %input, %scales, %zero_points {
      composite_attributes = {axis = -2 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
      decomposition = @quantize_qint8_per_channel_impl, version = 1 : i32
    } : (tensor<2x2xf32>, tensor<2xf64>, tensor<2xi64>) -> tensor<2x2xi8>
    return %0 : tensor<2x2xi8>
  }

  func.func private @dequantize_qint8_per_channel(%payload: tensor<2x2xi8>, %scales: tensor<2xf64>, %zero_points: tensor<2xi64>) -> tensor<2x2xf32> {
    %0 = stablehlo.composite "torch.dequantize" %payload, %scales, %zero_points {
      composite_attributes = {axis = -2 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
      decomposition = @dequantize_qint8_per_channel_impl, version = 1 : i32
    } : (tensor<2x2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }

  func.func private @quantize_qint8_per_channel_impl(%input: tensor<2x2xf32>, %scales: tensor<2xf64>, %zero_points: tensor<2xi64>) -> tensor<2x2xi8> {
    %scales32 = stablehlo.convert %scales : (tensor<2xf64>) -> tensor<2xf32>
    %one = stablehlo.constant dense<1.0> : tensor<2xf32>
    %inverse = stablehlo.divide %one, %scales32 : tensor<2xf32>
    %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [0] : (tensor<2xf32>) -> tensor<2x2xf32>
    %scaled = stablehlo.multiply %input, %inverse_b : tensor<2x2xf32>
    %rounded = stablehlo.round_nearest_even %scaled : tensor<2x2xf32>
    %zero32 = stablehlo.convert %zero_points : (tensor<2xi64>) -> tensor<2xf32>
    %zero_b = stablehlo.broadcast_in_dim %zero32, dims = [0] : (tensor<2xf32>) -> tensor<2x2xf32>
    %shifted = stablehlo.add %rounded, %zero_b : tensor<2x2xf32>
    %min = stablehlo.constant dense<-128.0> : tensor<2x2xf32>
    %max = stablehlo.constant dense<127.0> : tensor<2x2xf32>
    %clamped = stablehlo.clamp %min, %shifted, %max : tensor<2x2xf32>
    %payload = stablehlo.convert %clamped : (tensor<2x2xf32>) -> tensor<2x2xi8>
    return %payload : tensor<2x2xi8>
  }

  func.func private @dequantize_qint8_per_channel_impl(%payload: tensor<2x2xi8>, %scales: tensor<2xf64>, %zero_points: tensor<2xi64>) -> tensor<2x2xf32> {
    %payload64 = stablehlo.convert %payload : (tensor<2x2xi8>) -> tensor<2x2xi64>
    %zero_b = stablehlo.broadcast_in_dim %zero_points, dims = [0] : (tensor<2xi64>) -> tensor<2x2xi64>
    %difference = stablehlo.subtract %payload64, %zero_b : tensor<2x2xi64>
    %difference32 = stablehlo.convert %difference : (tensor<2x2xi64>) -> tensor<2x2xf32>
    %scales32 = stablehlo.convert %scales : (tensor<2xf64>) -> tensor<2xf32>
    %scale_b = stablehlo.broadcast_in_dim %scales32, dims = [0] : (tensor<2xf32>) -> tensor<2x2xf32>
    %result = stablehlo.multiply %difference32, %scale_b : tensor<2x2xf32>
    return %result : tensor<2x2xf32>
  }

  // Per-channel dequantization multiplies by the f64 scale before rounding to
  // f32; f32 arithmetic gives different bits for four of these values.
  func.func @qint8_per_channel_axis1() {
    %input = util.unfoldable_constant dense<[[-5.703668, 0.81379306, -7.550279], [2.6531696, 1.25, -0.35], [3.14159, -2.71828, 9.9], [0.05, -0.15, 0.45]]> : tensor<4x3xf32>
    %scales = stablehlo.constant dense<[0.1, 0.2, 0.3]> : tensor<3xf64>
    %zero_points = stablehlo.constant dense<[0, 5, -9]> : tensor<3xi64>
    %payload = func.call @quantize_qint8_axis1(%input, %scales, %zero_points) : (tensor<4x3xf32>, tensor<3xf64>, tensor<3xi64>) -> tensor<4x3xi8>
    %dequantized = func.call @dequantize_qint8_axis1(%payload, %scales, %zero_points) : (tensor<4x3xi8>, tensor<3xf64>, tensor<3xi64>) -> tensor<4x3xf32>
    %dequantized_bits = stablehlo.bitcast_convert %dequantized : (tensor<4x3xf32>) -> tensor<4x3xi32>
    check.expect_eq_const(%payload, dense<[[-57, 9, -34], [27, 11, -10], [31, -9, 24], [0, 4, -8]]> : tensor<4x3xi8>) : tensor<4x3xi8>
    check.expect_eq_const(%dequantized_bits, dense<[[-1061788058, 1061997773, -1058013184], [1076677837, 1067030938, -1097229926], [1078355558, -1070386381, 1092511334], [0, -1102263091, 1050253722]]> : tensor<4x3xi32>) : tensor<4x3xi32>
    return
  }

  func.func private @quantize_qint8_axis1(%input: tensor<4x3xf32>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xi8> {
    %0 = stablehlo.composite "torch.quantize_per_channel" %input, %scales, %zero_points {
      composite_attributes = {axis = 1 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
      decomposition = @quantize_qint8_axis1_impl, version = 1 : i32
    } : (tensor<4x3xf32>, tensor<3xf64>, tensor<3xi64>) -> tensor<4x3xi8>
    return %0 : tensor<4x3xi8>
  }

  func.func private @dequantize_qint8_axis1(%payload: tensor<4x3xi8>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xf32> {
    %0 = stablehlo.composite "torch.dequantize" %payload, %scales, %zero_points {
      composite_attributes = {axis = 1 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
      decomposition = @dequantize_qint8_axis1_impl, version = 1 : i32
    } : (tensor<4x3xi8>, tensor<3xf64>, tensor<3xi64>) -> tensor<4x3xf32>
    return %0 : tensor<4x3xf32>
  }

  func.func private @quantize_qint8_axis1_impl(%input: tensor<4x3xf32>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xi8> {
    %scale32 = stablehlo.convert %scales : (tensor<3xf64>) -> tensor<3xf32>
    %one = stablehlo.constant dense<1.0> : tensor<3xf32>
    %inverse = stablehlo.divide %one, %scale32 : tensor<3xf32>
    %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [1] : (tensor<3xf32>) -> tensor<4x3xf32>
    %scaled = stablehlo.multiply %input, %inverse_b : tensor<4x3xf32>
    %rounded = stablehlo.round_nearest_even %scaled : tensor<4x3xf32>
    %zero32 = stablehlo.convert %zero_points : (tensor<3xi64>) -> tensor<3xf32>
    %zero_b = stablehlo.broadcast_in_dim %zero32, dims = [1] : (tensor<3xf32>) -> tensor<4x3xf32>
    %shifted = stablehlo.add %rounded, %zero_b : tensor<4x3xf32>
    %min = stablehlo.constant dense<-128.0> : tensor<4x3xf32>
    %max = stablehlo.constant dense<127.0> : tensor<4x3xf32>
    %clamped = stablehlo.clamp %min, %shifted, %max : tensor<4x3xf32>
    %payload = stablehlo.convert %clamped : (tensor<4x3xf32>) -> tensor<4x3xi8>
    return %payload : tensor<4x3xi8>
  }

  func.func private @dequantize_qint8_axis1_impl(%payload: tensor<4x3xi8>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xf32> {
    %payload64 = stablehlo.convert %payload : (tensor<4x3xi8>) -> tensor<4x3xi64>
    %zero_b = stablehlo.broadcast_in_dim %zero_points, dims = [1] : (tensor<3xi64>) -> tensor<4x3xi64>
    %difference = stablehlo.subtract %payload64, %zero_b : tensor<4x3xi64>
    %difference64 = stablehlo.convert %difference : (tensor<4x3xi64>) -> tensor<4x3xf64>
    %scale_b = stablehlo.broadcast_in_dim %scales, dims = [1] : (tensor<3xf64>) -> tensor<4x3xf64>
    %product = stablehlo.multiply %difference64, %scale_b : tensor<4x3xf64>
    %result = stablehlo.convert %product : (tensor<4x3xf64>) -> tensor<4x3xf32>
    return %result : tensor<4x3xf32>
  }
}
