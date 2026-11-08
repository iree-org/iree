// Under f64 demotion, f64 values are their f32 values: bitcast_convert sees
// their f64 widening and pinned buffers hold f64 storage. Every value here is
// exact in f32.

func.func @bitcast_convert_f64_to_bits() {
  %input = util.unfoldable_constant dense<[[-0.0, 0.0, 1.0], [-2.0, 0.5, 1024.0]]> : tensor<2x3xf64>
  %bits = stablehlo.bitcast_convert %input : (tensor<2x3xf64>) -> tensor<2x3xi64>
  check.expect_eq_const(%bits, dense<[[-9223372036854775808, 0, 4607182418800017408], [-4611686018427387904, 4602678819172646912, 4652218415073722368]]> : tensor<2x3xi64>) : tensor<2x3xi64>
  return
}

func.func @bitcast_convert_bits_to_f64() {
  %bits = util.unfoldable_constant dense<[[4607182418800017408, -4611686018427387904], [4602678819172646912, 0], [-9223372036854775808, 4652218415073722368]]> : tensor<3x2xi64>
  %values = stablehlo.bitcast_convert %bits : (tensor<3x2xi64>) -> tensor<3x2xf64>
  check.expect_eq_const(%values, dense<[[1.0, -2.0], [0.5, 0.0], [-0.0, 1024.0]]> : tensor<3x2xf64>) : tensor<3x2xf64>
  return
}

func.func @pin_unpin_f64() {
  %input = util.unfoldable_constant dense<[[1.5, -3.0, 0.25, 8.0], [-0.5, 2.0, 7.0, -64.0], [0.125, 16.0, -1.0, 3.5]]> : tensor<3x4xf64>
  %buffer = stablehlo.custom_call @Pin(%input) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (tensor<3x4xf64>) -> memref<3x4xf64>
  %output = stablehlo.custom_call @Unpin(%buffer) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (memref<3x4xf64>) -> tensor<3x4xf64>
  check.expect_eq(%output, %input) : tensor<3x4xf64>
  return
}

func.func @pin_unpin_complex_f64() {
  %real = util.unfoldable_constant dense<[[1.0, -2.5, 4.0], [0.75, -8.0, 3.0]]> : tensor<2x3xf64>
  %imag = util.unfoldable_constant dense<[[-0.5, 6.0, 0.0], [2.0, -1.25, 9.0]]> : tensor<2x3xf64>
  %input = stablehlo.complex %real, %imag : tensor<2x3xcomplex<f64>>
  %buffer = stablehlo.custom_call @Pin(%input) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (tensor<2x3xcomplex<f64>>) -> memref<2x3xcomplex<f64>>
  %output = stablehlo.custom_call @Unpin(%buffer) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (memref<2x3xcomplex<f64>>) -> tensor<2x3xcomplex<f64>>
  %output_real = stablehlo.real %output : (tensor<2x3xcomplex<f64>>) -> tensor<2x3xf64>
  %output_imag = stablehlo.imag %output : (tensor<2x3xcomplex<f64>>) -> tensor<2x3xf64>
  check.expect_eq(%output_real, %real) : tensor<2x3xf64>
  check.expect_eq(%output_imag, %imag) : tensor<2x3xf64>
  return
}


// Inspect the physical f64 representation through an integer view. A float
// round trip alone would not detect a wrongly demoted external encoding.
func.func @export_f64_storage_bits() {
  %input = util.unfoldable_constant dense<[0x3FF0000000000000, 0x8000000000000000, 0x36A0000000000000, 0xB6A0000000000000, 0x7FF0000000000000, 0x7FF8000020000000]> : tensor<6xf64>
  %view = hal.tensor.export %input : tensor<6xf64> -> !hal.buffer_view
  %bits = hal.tensor.import %view : !hal.buffer_view -> tensor<6xf64> as tensor<6xi64>
  check.expect_eq_const(%bits, dense<[4607182418800017408, -9223372036854775808, 3936146074321813504, -5287225962532962304, 9218868437227405312, 9221120237577961472]> : tensor<6xi64>) : tensor<6xi64>
  return
}

func.func @export_complex_f64_storage_bits() {
  %real = util.unfoldable_constant dense<[1.0, -2.0]> : tensor<2xf64>
  %imag = util.unfoldable_constant dense<[0.5, -0.0]> : tensor<2xf64>
  %input = stablehlo.complex %real, %imag : tensor<2xcomplex<f64>>
  %view = hal.tensor.export %input : tensor<2xcomplex<f64>> -> !hal.buffer_view
  %bits = hal.tensor.import %view : !hal.buffer_view -> tensor<2xcomplex<f64>> as tensor<2x2xi64>
  check.expect_eq_const(%bits, dense<[[4607182418800017408, 4602678819172646912], [-4611686018427387904, -9223372036854775808]]> : tensor<2x2xi64>) : tensor<2x2xi64>
  return
}
