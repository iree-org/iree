// RUN: iree-compile --iree-input-type=stablehlo --iree-input-demote-f64-to-f32=true --iree-vm-target-extension-f64 \
// RUN:   --iree-hal-target-device=vulkan \
// RUN:   --iree-vulkan-target=ampere --compile-to=executable-targets %s | FileCheck %s
// RUN: iree-compile --iree-input-type=stablehlo --iree-input-demote-f64-to-f32=false --iree-vm-target-extension-f64 \
// RUN:   --iree-hal-target-device=vulkan \
// RUN:   --iree-vulkan-target=ampere --compile-to=executable-targets %s | FileCheck %s

// Per-channel dequantization keeps f64 scale arithmetic on a Float64 target
// with either input-demotion setting.

// CHECK-LABEL: spirv.module
// CHECK-SAME: Float64
// CHECK: spirv.func @qdq_fp64_capable_target_preserves_precision_dispatch_0
// CHECK: %[[SCALE:.+]] = spirv.Load "StorageBuffer" %{{.+}} : f64
// CHECK: %[[DIFFERENCE:.+]] = spirv.ConvertSToF %{{.+}} : {{i[0-9]+}} to f64
// CHECK: %[[PRODUCT:.+]] = spirv.FMul %[[DIFFERENCE]], %[[SCALE]] : f64
// CHECK: spirv.FConvert %[[PRODUCT]] : f64 to f32
func.func @qdq_fp64_capable_target_preserves_precision(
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
