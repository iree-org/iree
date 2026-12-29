// RUN: iree-opt --pass-pipeline="builtin.module(func.func(tosa-infer-shapes))" %s | FileCheck %s

// Infer the static clamp result while preserving the dynamic return type.
func.func @infer_static_shape(%arg0: tensor<2x4xf32>) -> tensor<?x4xf32> {
  %0 = tosa.clamp %arg0 min_val(0.0 : f32) max_val(1.0 : f32) : (tensor<2x4xf32>) -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}
// CHECK-LABEL: func.func @infer_static_shape
// CHECK: tosa.clamp {{.*}} -> tensor<2x4xf32>
// CHECK: tensor.cast {{.*}} : tensor<2x4xf32> to tensor<?x4xf32>
