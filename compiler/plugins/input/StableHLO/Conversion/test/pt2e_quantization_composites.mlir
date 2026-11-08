// RUN: iree-opt --split-input-file --iree-stablehlo-input-transformation-pipeline %s | FileCheck %s

// Per-tensor quantization multiplies by the f64 reciprocal rounded to f32.
// CHECK-LABEL: func.func @quantize_per_tensor_uint8
//  CHECK-SAME:     (%[[DATA:.+]]: tensor<6x5xf32>, %[[SCALE:.+]]: tensor<f64>, %[[ZP:.+]]: tensor<i64>)
//   CHECK-NOT:   util.status.check_ok
//       CHECK:   linalg.generic
//       CHECK:     arith.divf %{{.+}}, %{{.+}} : f64
//       CHECK:   %[[INVERSE:.+]] = linalg.generic
//       CHECK:     arith.truncf %{{.+}} : f64 to f32
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     quant_min = 10, quant_max = 250, storage_unsigned, inverse_scale
//  CHECK-SAME:     ins(%[[DATA]], %[[INVERSE]], %[[ZP]] : tensor<6x5xf32>, tensor<f32>, tensor<i64>)
//  CHECK-SAME:     -> tensor<6x5xi8>
func.func @quantize_per_tensor_uint8(%data: tensor<6x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xui8> {
  %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %data, %scale, %zero_point {
    composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 250 : i64, quant_min = 10 : i64, storage_kind = "uint8"},
    decomposition = @quantize_per_tensor_uint8_impl, version = 1 : i32
  } : (tensor<6x5xf32>, tensor<f64>, tensor<i64>) -> tensor<6x5xui8>
  return %0 : tensor<6x5xui8>
}
func.func private @quantize_per_tensor_uint8_impl(%data: tensor<6x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xui8> {
  %0 = stablehlo.convert %data : (tensor<6x5xf32>) -> tensor<6x5xui8>
  return %0 : tensor<6x5xui8>
}

// -----

// Per-tensor dequantization multiplies in f32.
// CHECK-LABEL: func.func @dequantize_per_tensor_int16
//  CHECK-SAME:     (%[[PAYLOAD:.+]]: tensor<6x5xi16>, %{{.+}}: tensor<f64>, %[[ZP:.+]]: tensor<i64>)
//   CHECK-NOT:   util.status.check_ok
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     quant_min = -32768, quant_max = 32767
//  CHECK-SAME:     ins(%[[PAYLOAD]], %{{.+}}, %[[ZP]] : tensor<6x5xi16>, tensor<f32>, tensor<i64>)
//  CHECK-SAME:     -> tensor<6x5xf32>
func.func @dequantize_per_tensor_int16(%payload: tensor<6x5xi16>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %payload, %scale, %zero_point {
    composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 32767 : i64, quant_min = -32768 : i64, storage_kind = "int16"},
    decomposition = @dequantize_per_tensor_int16_impl, version = 1 : i32
  } : (tensor<6x5xi16>, tensor<f64>, tensor<i64>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}
func.func private @dequantize_per_tensor_int16_impl(%payload: tensor<6x5xi16>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.convert %payload : (tensor<6x5xi16>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}

// -----

// Per-tensor int32 dequantization lowers to the affine op without runtime
// zero point checks.
// CHECK-LABEL: func.func @dequantize_per_tensor_int32
//   CHECK-NOT:   util.status.check_ok
//       CHECK:   iree_linalg_ext.dequantize_affine
func.func @dequantize_per_tensor_int32(%payload: tensor<6x5xi32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %payload, %scale, %zero_point {
    composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 2147483647 : i64, quant_min = -2147483648 : i64, storage_kind = "int32"},
    decomposition = @dequantize_per_tensor_int32_impl, version = 1 : i32
  } : (tensor<6x5xi32>, tensor<f64>, tensor<i64>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}
func.func private @dequantize_per_tensor_int32_impl(%payload: tensor<6x5xi32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.convert %payload : (tensor<6x5xi32>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}

// -----

// Per-channel quantization computes through the reciprocal in the scales' type.
//       CHECK: #[[$CHANNEL:.+]] = affine_map<(d0, d1, d2) -> (d2)>
// CHECK-LABEL: func.func @quantize_per_channel_f64
//  CHECK-SAME:     (%[[DATA:.+]]: tensor<4x5x3xf32>, %[[SCALES:.+]]: tensor<3xf64>, %[[ZPS:.+]]: tensor<3xi32>)
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     indexing_maps = [#{{.+}}, #[[$CHANNEL]], #[[$CHANNEL]], #{{.+}}]
//  CHECK-SAME:     reciprocal_scale
//  CHECK-SAME:     ins(%[[DATA]], %[[SCALES]], %[[ZPS]] : tensor<4x5x3xf32>, tensor<3xf64>, tensor<3xi32>)
//  CHECK-SAME:     -> tensor<4x5x3xi8>
func.func @quantize_per_channel_f64(%data: tensor<4x5x3xf32>, %scales: tensor<3xf64>, %zero_points: tensor<3xi32>) -> tensor<4x5x3xi8> {
  %0 = stablehlo.composite "quantized_decomposed.quantize_per_channel" %data, %scales, %zero_points {
    composite_attributes = {axis = -1 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -127 : i64, storage_kind = "int8"},
    decomposition = @quantize_per_channel_f64_impl, version = 1 : i32
  } : (tensor<4x5x3xf32>, tensor<3xf64>, tensor<3xi32>) -> tensor<4x5x3xi8>
  return %0 : tensor<4x5x3xi8>
}
func.func private @quantize_per_channel_f64_impl(%data: tensor<4x5x3xf32>, %scales: tensor<3xf64>, %zero_points: tensor<3xi32>) -> tensor<4x5x3xi8> {
  %0 = stablehlo.convert %data : (tensor<4x5x3xf32>) -> tensor<4x5x3xi8>
  return %0 : tensor<4x5x3xi8>
}

// -----

// Without zero points per-channel dequantization is symmetric.
// CHECK-LABEL: func.func @dequantize_per_channel_symmetric
//  CHECK-SAME:     (%[[PAYLOAD:[a-z0-9]+]]: tensor<5x7xi8> {iree.abi.encoding = tensor<5x7xui8>}, %[[SCALES:[a-z0-9]+]]: tensor<5xf32>)
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     input_unsigned
//  CHECK-SAME:     ins(%[[PAYLOAD]], %[[SCALES]] : tensor<5x7xi8>, tensor<5xf32>)
//  CHECK-SAME:     -> tensor<5x7xf32>
func.func @dequantize_per_channel_symmetric(%payload: tensor<5x7xui8>, %scales: tensor<5xf32>) -> tensor<5x7xf32> {
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %payload, %scales {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 255 : i64, quant_min = 0 : i64, storage_kind = "uint8"},
    decomposition = @dequantize_per_channel_symmetric_impl, version = 1 : i32
  } : (tensor<5x7xui8>, tensor<5xf32>) -> tensor<5x7xf32>
  return %0 : tensor<5x7xf32>
}
func.func private @dequantize_per_channel_symmetric_impl(%payload: tensor<5x7xui8>, %scales: tensor<5xf32>) -> tensor<5x7xf32> {
  %0 = stablehlo.convert %payload : (tensor<5x7xui8>) -> tensor<5x7xf32>
  return %0 : tensor<5x7xf32>
}

// -----

// A constant zero point off the storage grid keeps the decomposition.
// CHECK-LABEL: func.func @dequantize_off_grid_zero_point
//   CHECK-NOT:   iree_linalg_ext.dequantize_affine
//       CHECK:   return
func.func @dequantize_off_grid_zero_point(%payload: tensor<6x5xi8>, %scale: tensor<f64>) -> tensor<6x5xf32> {
  %zero_point = stablehlo.constant dense<300> : tensor<i64>
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %payload, %scale, %zero_point {
    composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"},
    decomposition = @dequantize_off_grid_zero_point_impl, version = 1 : i32
  } : (tensor<6x5xi8>, tensor<f64>, tensor<i64>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}
func.func private @dequantize_off_grid_zero_point_impl(%payload: tensor<6x5xi8>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.convert %payload : (tensor<6x5xi8>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}

// -----

// The fbgemm profile under a PT2E name keeps the decomposition.
// CHECK-LABEL: func.func @unknown_profile_falls_back
//   CHECK-NOT:   iree_linalg_ext.quantize_affine
//       CHECK:   return
func.func @unknown_profile_falls_back(%data: tensor<6x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xi8> {
  %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %data, %scale, %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"},
    decomposition = @unknown_profile_falls_back_impl, version = 1 : i32
  } : (tensor<6x5xf32>, tensor<f64>, tensor<i64>) -> tensor<6x5xi8>
  return %0 : tensor<6x5xi8>
}
func.func private @unknown_profile_falls_back_impl(%data: tensor<6x5xf32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xi8> {
  %0 = stablehlo.convert %data : (tensor<6x5xf32>) -> tensor<6x5xi8>
  return %0 : tensor<6x5xi8>
}

// -----

// Range arguments do not check or clamp the dequantized payload.
// CHECK-LABEL: func.func @unknown_payload_range
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: quant_min
// CHECK: return
func.func @unknown_payload_range(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %payload, %scales {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 7 : i64, quant_min = -8 : i64, storage_kind = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2x1xi8>, tensor<2xf32>) -> tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
func.func private @reference(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %real = stablehlo.convert %payload : (tensor<2x1xi8>) -> tensor<2x1xf32>
  %scale = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<2xf32>) -> tensor<2x1xf32>
  %0 = stablehlo.multiply %real, %scale : tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}

// -----

// Range arguments do not check or clamp the dequantized payload.
// CHECK-LABEL: func.func @known_payload_range
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: quant_min = -8, quant_max = 7
// CHECK: return
func.func @known_payload_range(%scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %payload = stablehlo.constant dense<[[-8], [7]]> : tensor<2x1xi8>
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %payload, %scales {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 7 : i64, quant_min = -8 : i64, storage_kind = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2x1xi8>, tensor<2xf32>) -> tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
func.func private @reference(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %real = stablehlo.convert %payload : (tensor<2x1xi8>) -> tensor<2x1xf32>
  %scale = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<2xf32>) -> tensor<2x1xf32>
  %0 = stablehlo.multiply %real, %scale : tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}

// -----

// Range arguments do not check or clamp the dequantized payload.
// CHECK-LABEL: func.func @payload_outside_range
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: quant_min
// CHECK: return
func.func @payload_outside_range(%scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %payload = stablehlo.constant dense<[[127], [7]]> : tensor<2x1xi8>
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %payload, %scales {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 7 : i64, quant_min = -8 : i64, storage_kind = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2x1xi8>, tensor<2xf32>) -> tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
func.func private @reference(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %real = stablehlo.convert %payload : (tensor<2x1xi8>) -> tensor<2x1xf32>
  %scale = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<2xf32>) -> tensor<2x1xf32>
  %0 = stablehlo.multiply %real, %scale : tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}

// -----

// CHECK-LABEL: func.func @wrapping_channel_difference
// CHECK-NOT: iree_linalg_ext.dequantize_affine
// CHECK: arith.subi
// CHECK: return
func.func @wrapping_channel_difference(%payload: tensor<2xi8>, %scales: tensor<2xf32>, %zps: tensor<2xi8>) -> tensor<2xf32> {
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %payload, %scales, %zps {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%payload: tensor<2xi8>, %scales: tensor<2xf32>, %zps: tensor<2xi8>) -> tensor<2xf32> {
  %diff = stablehlo.subtract %payload, %zps : tensor<2xi8>
  %real = stablehlo.convert %diff : (tensor<2xi8>) -> tensor<2xf32>
  %0 = stablehlo.multiply %real, %scales : tensor<2xf32>
  return %0 : tensor<2xf32>
}
