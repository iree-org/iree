// Pinned f64 buffers keep bits that f32 cannot hold; targets that demote f64
// to f32 cannot run this.

func.func @pin_unpin_complex_f64() {
  %real_bits = util.unfoldable_constant dense<[-9223372036854775808, 4607182418800017409]> : tensor<2xi64>
  %imag_bits = util.unfoldable_constant dense<[0, -4616189618054758400]> : tensor<2xi64>
  %real = stablehlo.bitcast_convert %real_bits : (tensor<2xi64>) -> tensor<2xf64>
  %imag = stablehlo.bitcast_convert %imag_bits : (tensor<2xi64>) -> tensor<2xf64>
  %input = stablehlo.complex %real, %imag : tensor<2xcomplex<f64>>
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<2xcomplex<f64>>) -> memref<2xcomplex<f64>>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<2xcomplex<f64>>) -> tensor<2xcomplex<f64>>
  %output_real = stablehlo.real %output : (tensor<2xcomplex<f64>>) -> tensor<2xf64>
  %output_imag = stablehlo.imag %output : (tensor<2xcomplex<f64>>) -> tensor<2xf64>
  %output_real_bits = stablehlo.bitcast_convert %output_real : (tensor<2xf64>) -> tensor<2xi64>
  %output_imag_bits = stablehlo.bitcast_convert %output_imag : (tensor<2xf64>) -> tensor<2xi64>
  check.expect_eq_const(%output_real_bits, dense<[-9223372036854775808, 4607182418800017409]> : tensor<2xi64>) : tensor<2xi64>
  check.expect_eq_const(%output_imag_bits, dense<[0, -4616189618054758400]> : tensor<2xi64>) : tensor<2xi64>
  return
}

func.func @pin_unpin_f64_bitpatterns() {
  %input = util.unfoldable_constant dense<[-0.0, 0.0, 1.0, -2.0]> : tensor<4xf64>
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<4xf64>) -> memref<4xf64>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4xf64>) -> tensor<4xf64>
  %bits = stablehlo.bitcast_convert %output : (tensor<4xf64>) -> tensor<4xi64>
  check.expect_eq_const(%bits, dense<[-9223372036854775808, 0, 4607182418800017408, -4611686018427387904]> : tensor<4xi64>) : tensor<4xi64>
  return
}
