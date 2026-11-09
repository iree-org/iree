// RUN: not iree-compile --split-input-file --iree-input-type=stablehlo --iree-input-demote-f64-to-f32=false --iree-vm-target-extension-f64 \
// RUN:   --iree-hal-target-device=vulkan %s -o /dev/null 2>&1 | FileCheck %s
// RUN: not iree-compile --split-input-file --iree-input-type=stablehlo --iree-input-demote-f64-to-f32=true --iree-vm-target-extension-f64 \
// RUN:   --iree-hal-target-device=vulkan %s -o /dev/null 2>&1 | FileCheck %s

// A runtime f64 scale keeps the pt2e quantize arithmetic in f64.

// CHECK: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK-NOT: error:
// CHECK: note: from composite quantized_decomposed.quantize_per_tensor (pt2e_decomposed_v1)
func.func @qdq_runtime_fp64_parameter_requires_capability(
    %input: tensor<3x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>)
    -> tensor<3x5xi8> {
  %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %input, %scale, %zero_point {
    composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"},
    decomposition = @quantize_impl, version = 1 : i32
  } : (tensor<3x5xf32>, tensor<f64>, tensor<i64>) -> tensor<3x5xi8>
  return %0 : tensor<3x5xi8>
}
func.func private @quantize_impl(%input: tensor<3x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3x5xi8> {
  %payload = stablehlo.convert %input : (tensor<3x5xf32>) -> tensor<3x5xi8>
  return %payload : tensor<3x5xi8>
}

// -----

// The per-channel dequantize multiplies by the f64 scales.

// CHECK: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK-NOT: error:
// CHECK: note: from composite torch.dequantize (fbgemm_scalar_f32_v1)
func.func @qdq_per_channel_fp64_requires_capability(
    %payload: tensor<4x3xi8>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>)
    -> tensor<4x3xf32> {
  %0 = stablehlo.composite "torch.dequantize" %payload, %scales, %zero_points {
    composite_attributes = {axis = 1 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dequantize_impl, version = 1 : i32
  } : (tensor<4x3xi8>, tensor<3xf64>, tensor<3xi64>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @dequantize_impl(%payload: tensor<4x3xi8>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xf32> {
  %result = stablehlo.convert %payload : (tensor<4x3xi8>) -> tensor<4x3xf32>
  return %result : tensor<4x3xf32>
}
