// RUN: iree-opt --split-input-file --iree-stablehlo-input-transformation-pipeline \
// RUN:   --mlir-print-debuginfo --mlir-print-local-scope %s | FileCheck %s

// A lowered composite's ops name it and its numerical profile around the
// composite's location.

// CHECK-LABEL: func.func @quantize_per_tensor
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     loc("composite torch.quantize_per_tensor (fbgemm_scalar_f32_v1)"("model.py":12:3))
func.func @quantize_per_tensor(%data: tensor<3x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3x5xi8> {
  %0 = stablehlo.composite "torch.quantize_per_tensor" %data, %scale, %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @quantize_impl, version = 1 : i32
  } : (tensor<3x5xf32>, tensor<f64>, tensor<i64>) -> tensor<3x5xi8> loc("model.py":12:3)
  return %0 : tensor<3x5xi8>
}
func.func private @quantize_impl(%data: tensor<3x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<3x5xi8> {
  %0 = stablehlo.convert %data : (tensor<3x5xf32>) -> tensor<3x5xi8>
  return %0 : tensor<3x5xi8>
}

// -----

// Without a numerical profile the name stands alone.

// CHECK-LABEL: func.func @sdpa
//       CHECK:   iree_linalg_ext.attention
//       CHECK:   } -> tensor<2x3x5x6xf32> loc("composite torch.scaled_dot_product_attention"("model.py":20:7))
func.func @sdpa(%q: tensor<2x3x5x4xf32>, %k: tensor<2x3x7x4xf32>, %v: tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32> {
  %0 = stablehlo.composite "torch.scaled_dot_product_attention" %q, %k, %v {
    composite_attributes = {enable_gqa = false, is_causal = false},
    decomposition = @sdpa_impl, version = 1 : i32
  } : (tensor<2x3x5x4xf32>, tensor<2x3x7x4xf32>, tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32> loc("model.py":20:7)
  return %0 : tensor<2x3x5x6xf32>
}
func.func private @sdpa_impl(%q: tensor<2x3x5x4xf32>, %k: tensor<2x3x7x4xf32>, %v: tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32> {
  %0 = stablehlo.dot_general %q, %k, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<2x3x5x4xf32>, tensor<2x3x7x4xf32>) -> tensor<2x3x5x7xf32>
  %1 = stablehlo.dot_general %0, %v, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x3x5x7xf32>, tensor<2x3x7x6xf32>) -> tensor<2x3x5x6xf32>
  return %1 : tensor<2x3x5x6xf32>
}
