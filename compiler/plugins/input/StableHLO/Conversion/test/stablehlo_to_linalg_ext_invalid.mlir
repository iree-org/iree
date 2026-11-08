// RUN: iree-opt --split-input-file --verify-diagnostics --pass-pipeline="builtin.module(func.func(iree-stablehlo-to-linalg-ext))" %s | FileCheck %s --allow-empty

// A scatter the general lowering cannot take fails the pass instead of
// staying behind after its diagnostic.
// CHECK-NOT: stablehlo.scatter
func.func @scatter_unsigned_batched_indices(%input: tensor<2x5xi32>, %indices: tensor<2x3x1xui32>, %updates: tensor<2x3xi32>) -> tensor<2x5xi32> {
  // expected-error @+1 {{general scatter lowering requires unsigned index normalization}}
  %result = "stablehlo.scatter"(%input, %indices, %updates) ({
  ^bb0(%current: tensor<i32>, %update: tensor<i32>):
    stablehlo.return %update : tensor<i32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [1], input_batching_dims = [0],
      scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1],
      index_vector_dim = 2>
  } : (tensor<2x5xi32>, tensor<2x3x1xui32>, tensor<2x3xi32>) -> tensor<2x5xi32>
  return %result : tensor<2x5xi32>
}

// -----

// A dynamic window attribute is verifier-valid upstream, but cannot drive the
// static-window LinalgExt operation.
func.func @select_and_scatter_dynamic_window(%operand: tensor<3xf32>, %source: tensor<?xf32>, %init: tensor<f32>) -> tensor<3xf32> {
  // expected-error @+1 {{failed to legalize operation 'stablehlo.select_and_scatter'}}
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %keep = stablehlo.compare GE, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: -9223372036854775808>} : (tensor<3xf32>, tensor<?xf32>, tensor<f32>) -> tensor<3xf32>
  return %result : tensor<3xf32>
}

// -----

// Complex transforms use the operand extent, independently of fft_length.
func.func @fft_non_power_of_two_operand(%input: tensor<3xcomplex<f32>>) -> tensor<3xcomplex<f32>> {
  // expected-error @+1 {{FFT length 3 is not a power of two}}
  %result = stablehlo.fft %input, type = FFT, length = [4] : (tensor<3xcomplex<f32>>) -> tensor<3xcomplex<f32>>
  return %result : tensor<3xcomplex<f32>>
}

// -----

func.func @rfft_non_power_of_two_length(%input: tensor<3xf32>) -> tensor<2xcomplex<f32>> {
  // expected-error @+1 {{FFT length 3 is not a power of two}}
  %result = stablehlo.fft %input, type = RFFT, length = [3] : (tensor<3xf32>) -> tensor<2xcomplex<f32>>
  return %result : tensor<2xcomplex<f32>>
}

// -----

func.func @irfft_non_power_of_two_length(%input: tensor<4xcomplex<f32>>) -> tensor<6xf32> {
  // expected-error @+1 {{FFT length 6 is not a power of two}}
  %result = stablehlo.fft %input, type = IRFFT, length = [6] : (tensor<4xcomplex<f32>>) -> tensor<6xf32>
  return %result : tensor<6xf32>
}
