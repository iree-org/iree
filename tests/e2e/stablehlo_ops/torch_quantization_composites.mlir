// Oracle source pins: PyTorch b50a07471edbdf47bdd042a13b774d3a7a1664d2
// and its FBGEMM dependency bf6dce360a4fe133bc779e2fd036277678509f95.
// Exercises the Torch eager static quantization composites.
// Keep parameter tensors flowing through private function arguments so the
// affine rewrite cannot rely on the qparam defining operation.
module {
  func.func @qint8_reciprocal_witness() {
    %input_bits = util.unfoldable_constant dense<1070714345> : tensor<1xi32>
    %input = stablehlo.bitcast_convert %input_bits : (tensor<1xi32>) -> tensor<1xf32>
    %scale = stablehlo.constant dense<0.014826823025941849> : tensor<f64>
    %zero_point = stablehlo.constant dense<0> : tensor<i64>
    %payload = func.call @quantize_qint8(%input, %scale, %zero_point) : (tensor<1xf32>, tensor<f64>, tensor<i64>) -> tensor<1xi8>
    %dequantized = func.call @dequantize_qint8(%payload, %scale, %zero_point) : (tensor<1xi8>, tensor<f64>, tensor<i64>) -> tensor<1xf32>
    %dequantized_bits = stablehlo.bitcast_convert %dequantized : (tensor<1xf32>) -> tensor<1xi32>
    check.expect_eq_const(%payload, dense<111> : tensor<1xi8>) : tensor<1xi8>
    check.expect_eq_const(%dequantized_bits, dense<1070770389> : tensor<1xi32>) : tensor<1xi32>
    return
  }

  func.func private @quantize_qint8(%input: tensor<1xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<1xi8> {
    %0 = stablehlo.composite "torch.quantize_per_tensor" %input, %scale, %zero_point {
      composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
      decomposition = @quantize_qint8_impl, version = 1 : i32
    } : (tensor<1xf32>, tensor<f64>, tensor<i64>) -> tensor<1xi8>
    return %0 : tensor<1xi8>
  }

  func.func private @dequantize_qint8(%payload: tensor<1xi8>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<1xf32> {
    %0 = stablehlo.composite "torch.dequantize" %payload, %scale, %zero_point {
      composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
      decomposition = @dequantize_qint8_impl, version = 1 : i32
    } : (tensor<1xi8>, tensor<f64>, tensor<i64>) -> tensor<1xf32>
    return %0 : tensor<1xf32>
  }

  func.func private @quantize_qint8_impl(%input: tensor<1xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<1xi8> {
    %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
    %one = stablehlo.constant dense<1.0> : tensor<f32>
    %inverse = stablehlo.divide %one, %scale32 : tensor<f32>
    %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %scaled = stablehlo.multiply %input, %inverse_b : tensor<1xf32>
    %rounded = stablehlo.round_nearest_even %scaled : tensor<1xf32>
    %zero32 = stablehlo.convert %zero_point : (tensor<i64>) -> tensor<f32>
    %zero_b = stablehlo.broadcast_in_dim %zero32, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %shifted = stablehlo.add %rounded, %zero_b : tensor<1xf32>
    %min = stablehlo.constant dense<-128.0> : tensor<1xf32>
    %max = stablehlo.constant dense<127.0> : tensor<1xf32>
    %clamped = stablehlo.clamp %min, %shifted, %max : tensor<1xf32>
    %payload = stablehlo.convert %clamped : (tensor<1xf32>) -> tensor<1xi8>
    return %payload : tensor<1xi8>
  }

  func.func private @dequantize_qint8_impl(%payload: tensor<1xi8>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<1xf32> {
    %payload64 = stablehlo.convert %payload : (tensor<1xi8>) -> tensor<1xi64>
    %zero_b = stablehlo.broadcast_in_dim %zero_point, dims = [] : (tensor<i64>) -> tensor<1xi64>
    %difference = stablehlo.subtract %payload64, %zero_b : tensor<1xi64>
    %difference32 = stablehlo.convert %difference : (tensor<1xi64>) -> tensor<1xf32>
    %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
    %scale_b = stablehlo.broadcast_in_dim %scale32, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %result = stablehlo.multiply %difference32, %scale_b : tensor<1xf32>
    return %result : tensor<1xf32>
  }

  func.func @qint32_storage_endpoints() {
    %input_bits = util.unfoldable_constant dense<[1356825718, -790657930]> : tensor<2xi32>
    %input = stablehlo.bitcast_convert %input_bits : (tensor<2xi32>) -> tensor<2xf32>
    %scale = stablehlo.constant dense<1.0> : tensor<f64>
    %zero_point = stablehlo.constant dense<0> : tensor<i64>
    %payload = func.call @quantize_qint32(%input, %scale, %zero_point) : (tensor<2xf32>, tensor<f64>, tensor<i64>) -> tensor<2xi32>
    %dequantized = func.call @dequantize_qint32(%payload, %scale, %zero_point) : (tensor<2xi32>, tensor<f64>, tensor<i64>) -> tensor<2xf32>
    %dequantized_bits = stablehlo.bitcast_convert %dequantized : (tensor<2xf32>) -> tensor<2xi32>
    check.expect_eq_const(%payload, dense<[2147483647, -2147483648]> : tensor<2xi32>) : tensor<2xi32>
    check.expect_eq_const(%dequantized_bits, dense<[1325400064, -822083584]> : tensor<2xi32>) : tensor<2xi32>
    return
  }

  func.func private @quantize_qint32(%input: tensor<2xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<2xi32> {
    %0 = stablehlo.composite "torch.quantize_per_tensor" %input, %scale, %zero_point {
      composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint32"},
      decomposition = @quantize_qint32_impl, version = 1 : i32
    } : (tensor<2xf32>, tensor<f64>, tensor<i64>) -> tensor<2xi32>
    return %0 : tensor<2xi32>
  }

  func.func private @dequantize_qint32(%payload: tensor<2xi32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<2xf32> {
    %0 = stablehlo.composite "torch.dequantize" %payload, %scale, %zero_point {
      composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint32"},
      decomposition = @dequantize_qint32_impl, version = 1 : i32
    } : (tensor<2xi32>, tensor<f64>, tensor<i64>) -> tensor<2xf32>
    return %0 : tensor<2xf32>
  }

  func.func private @quantize_qint32_impl(%input: tensor<2xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<2xi32> {
    %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
    %one = stablehlo.constant dense<1.0> : tensor<f32>
    %inverse = stablehlo.divide %one, %scale32 : tensor<f32>
    %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %scaled = stablehlo.multiply %input, %inverse_b : tensor<2xf32>
    %rounded = stablehlo.round_nearest_even %scaled : tensor<2xf32>
    %zero32 = stablehlo.convert %zero_point : (tensor<i64>) -> tensor<f32>
    %zero_b = stablehlo.broadcast_in_dim %zero32, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %shifted = stablehlo.add %rounded, %zero_b : tensor<2xf32>
    %wide = stablehlo.convert %shifted : (tensor<2xf32>) -> tensor<2xf64>
    %min = stablehlo.constant dense<-2.147483648e+09> : tensor<2xf64>
    %max = stablehlo.constant dense<2.147483647e+09> : tensor<2xf64>
    %clamped = stablehlo.clamp %min, %wide, %max : tensor<2xf64>
    %payload = stablehlo.convert %clamped : (tensor<2xf64>) -> tensor<2xi32>
    return %payload : tensor<2xi32>
  }

  func.func private @dequantize_qint32_impl(%payload: tensor<2xi32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<2xf32> {
    %payload64 = stablehlo.convert %payload : (tensor<2xi32>) -> tensor<2xi64>
    %zero_b = stablehlo.broadcast_in_dim %zero_point, dims = [] : (tensor<i64>) -> tensor<2xi64>
    %difference = stablehlo.subtract %payload64, %zero_b : tensor<2xi64>
    %difference32 = stablehlo.convert %difference : (tensor<2xi64>) -> tensor<2xf32>
    %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
    %scale_b = stablehlo.broadcast_in_dim %scale32, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %result = stablehlo.multiply %difference32, %scale_b : tensor<2xf32>
    return %result : tensor<2xf32>
  }

  func.func @quint8_payload_and_dequantization() {
    %input_bits = util.unfoldable_constant dense<[-1073741824, 0, 1067030938]> : tensor<3xi32>
    %input = stablehlo.bitcast_convert %input_bits : (tensor<3xi32>) -> tensor<3xf32>
    %scale = stablehlo.constant dense<1.0> : tensor<f64>
    %zero_point = stablehlo.constant dense<128> : tensor<i64>
    %payload = func.call @quantize_quint8(%input, %scale, %zero_point) : (tensor<3xf32>, tensor<f64>, tensor<i64>) -> tensor<3xi8>
    %payload_unsigned = stablehlo.bitcast_convert %payload : (tensor<3xi8>) -> tensor<3xui8>
    %payload_i32 = stablehlo.convert %payload_unsigned : (tensor<3xui8>) -> tensor<3xi32>
    %dequantized = func.call @dequantize_quint8(%payload, %scale, %zero_point) : (tensor<3xi8>, tensor<f64>, tensor<i64>) -> tensor<3xf32>
    %dequantized_bits = stablehlo.bitcast_convert %dequantized : (tensor<3xf32>) -> tensor<3xi32>
    check.expect_eq_const(%payload_i32, dense<[126, 128, 129]> : tensor<3xi32>) : tensor<3xi32>
    check.expect_eq_const(%dequantized_bits, dense<[-1073741824, 0, 1065353216]> : tensor<3xi32>) : tensor<3xi32>
    return
  }

  func.func private @quantize_quint8(%input: tensor<3xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3xi8> {
    %0 = stablehlo.composite "torch.quantize_per_tensor" %input, %scale, %zero_point {
      composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "quint8"},
      decomposition = @quantize_quint8_impl, version = 1 : i32
    } : (tensor<3xf32>, tensor<f64>, tensor<i64>) -> tensor<3xi8>
    return %0 : tensor<3xi8>
  }

  func.func private @dequantize_quint8(%payload: tensor<3xi8>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3xf32> {
    %0 = stablehlo.composite "torch.dequantize" %payload, %scale, %zero_point {
      composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "quint8"},
      decomposition = @dequantize_quint8_impl, version = 1 : i32
    } : (tensor<3xi8>, tensor<f64>, tensor<i64>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }

  func.func private @quantize_quint8_impl(%input: tensor<3xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3xi8> {
    %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
    %one = stablehlo.constant dense<1.0> : tensor<f32>
    %inverse = stablehlo.divide %one, %scale32 : tensor<f32>
    %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %scaled = stablehlo.multiply %input, %inverse_b : tensor<3xf32>
    %rounded = stablehlo.round_nearest_even %scaled : tensor<3xf32>
    %zero32 = stablehlo.convert %zero_point : (tensor<i64>) -> tensor<f32>
    %zero_b = stablehlo.broadcast_in_dim %zero32, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %shifted = stablehlo.add %rounded, %zero_b : tensor<3xf32>
    %min = stablehlo.constant dense<0.0> : tensor<3xf32>
    %max = stablehlo.constant dense<255.0> : tensor<3xf32>
    %clamped = stablehlo.clamp %min, %shifted, %max : tensor<3xf32>
    %payload = stablehlo.convert %clamped : (tensor<3xf32>) -> tensor<3xi8>
    return %payload : tensor<3xi8>
  }

  func.func private @dequantize_quint8_impl(%payload: tensor<3xi8>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3xf32> {
    %payload_unsigned = stablehlo.bitcast_convert %payload : (tensor<3xi8>) -> tensor<3xui8>
    %payload64 = stablehlo.convert %payload_unsigned : (tensor<3xui8>) -> tensor<3xi64>
    %zero_b = stablehlo.broadcast_in_dim %zero_point, dims = [] : (tensor<i64>) -> tensor<3xi64>
    %difference = stablehlo.subtract %payload64, %zero_b : tensor<3xi64>
    %difference32 = stablehlo.convert %difference : (tensor<3xi64>) -> tensor<3xf32>
    %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
    %scale_b = stablehlo.broadcast_in_dim %scale32, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %result = stablehlo.multiply %difference32, %scale_b : tensor<3xf32>
    return %result : tensor<3xf32>
  }
}
