// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline="builtin.module(func.func(iree-stablehlo-to-linalg-ext))" %s

// The LinalgExt conversion owns every FFT; it names an unsupported length.
func.func @rfft_non_power_of_two(%arg0: tensor<3x6xf32>) -> tensor<3x4xcomplex<f32>> {
  // expected-error @+1 {{FFT length 6 is not a power of two}}
  %0 = stablehlo.fft %arg0, type = RFFT, length = [6] : (tensor<3x6xf32>) -> tensor<3x4xcomplex<f32>>
  return %0 : tensor<3x4xcomplex<f32>>
}

// -----

func.func @fft_non_power_of_two_inner_axis(%arg0: tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>> {
  // expected-error @+1 {{FFT length 3 is not a power of two}}
  %0 = stablehlo.fft %arg0, type = FFT, length = [3, 8] : (tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>>
  return %0 : tensor<2x3x8xcomplex<f32>>
}

// -----

// FFT names the operand extent 3, not the requested length 4.
func.func @fft_non_power_of_two_extent(%arg0: tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>> {
  // expected-error @+1 {{FFT length 3 is not a power of two}}
  %0 = "stablehlo.fft"(%arg0) {
    fft_length = array<i64: 4, 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<2x3x8xcomplex<f32>>) -> tensor<2x3x8xcomplex<f32>>
  return %0 : tensor<2x3x8xcomplex<f32>>
}
