// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(torch-iree-torch-quantization-to-linalg-ext))" %s | FileCheck %s

// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @per_tensor(
// CHECK: arith.truncf %{{.+}} : f64 to f32
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: quant_min = 0
// CHECK-SAME: quant_max = 255
// CHECK-SAME: storage_unsigned
// CHECK-SAME: ins({{.*}} : tensor<4x8xf32>, f32, i64)
// CHECK-SAME: outs({{.*}} : tensor<4x8xi8>)
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: input_unsigned
// CHECK-SAME: ins({{.*}} : tensor<4x8xi8>, f32, i64)
func.func @per_tensor(%input: !torch.vtensor<[4,8],f32>)
    -> !torch.vtensor<[4,8],f32> {
  %scale = torch.constant.float 3.000000e-01
  %zero_point = torch.constant.int 10
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 255
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %out_dtype = torch.derefine %none : !torch.none to !torch.optional<int>
  %quantized = torch.quantized_decomposed.quantize_per_tensor
      %input, %scale, %zero_point, %minimum, %maximum, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],ui8>
  %result = torch.quantized_decomposed.dequantize_per_tensor
      %quantized, %scale, %zero_point, %minimum, %maximum, %dtype, %out_dtype
      : !torch.vtensor<[4,8],ui8>, !torch.float, !torch.int, !torch.int,
        !torch.int, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// A negative axis is normalized before constructing the parameter maps.
// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> (d1)>
// CHECK-LABEL: func.func @per_channel(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: zp_unsigned
// CHECK-SAME: ins({{.*}} : tensor<4x8xf32>, tensor<8xf32>, tensor<8xi8>)
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: zp_unsigned
func.func @per_channel(
    %input: !torch.vtensor<[4,8],f32>,
    %scales: !torch.vtensor<[8],f32>,
    %zero_points: !torch.vtensor<[8],ui8>)
    -> !torch.vtensor<[4,8],f32> {
  %axis = torch.constant.int -1
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %out_dtype = torch.derefine %none : !torch.none to !torch.optional<int>
  %quantized = torch.quantized_decomposed.quantize_per_channel
      %input, %scales, %zero_points, %axis, %minimum, %maximum, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.vtensor<[8],f32>,
        !torch.vtensor<[8],ui8>, !torch.int, !torch.int, !torch.int, !torch.int
        -> !torch.vtensor<[4,8],si8>
  %result = torch.quantized_decomposed.dequantize_per_channel
      %quantized, %scales, %zero_points, %axis, %minimum, %maximum, %dtype,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[8],f32>,
        !torch.vtensor<[8],ui8>, !torch.int, !torch.int, !torch.int, !torch.int,
        !torch.optional<int> -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @symmetric_per_channel(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map]
// CHECK-SAME: ins({{.*}} : tensor<4x8xi8>, tensor<4xf32>)
func.func @symmetric_per_channel(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4,8],f32> {
  %axis = torch.constant.int 0
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %out_dtype = torch.derefine %none : !torch.none to !torch.optional<int>
  %result = torch.quantized_decomposed.dequantize_per_channel
      %input, %scales, %none, %axis, %minimum, %maximum, %dtype, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4],f32>, !torch.none,
        !torch.int, !torch.int, !torch.int, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// The parameter maps of a single channel index no dimension, so the unit scale
// is collapsed to a rank-0 tensor.
// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @single_channel(
// CHECK: %[[SCALE:.+]] = tensor.collapse_shape %{{.+}} []
// CHECK-SAME: tensor<1xf32> into tensor<f32>
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map]
// CHECK-SAME: ins(%{{.+}}, %[[SCALE]] : tensor<1x8xi8>, tensor<f32>)
func.func @single_channel(
    %input: !torch.vtensor<[1,8],si8>,
    %scales: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,8],f32> {
  %axis = torch.constant.int 0
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %out_dtype = torch.derefine %none : !torch.none to !torch.optional<int>
  %result = torch.quantized_decomposed.dequantize_per_channel
      %input, %scales, %none, %axis, %minimum, %maximum, %dtype, %out_dtype
      : !torch.vtensor<[1,8],si8>, !torch.vtensor<[1],f32>, !torch.none,
        !torch.int, !torch.int, !torch.int, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[1,8],f32>
  return %result : !torch.vtensor<[1,8],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @per_channel_group(
// CHECK: %[[BLOCKED_INPUT:.+]] = tensor.expand_shape %{{.+}} {{\[}}[0], [1, 2]]
// CHECK-SAME: output_shape [4, 2, 4] : tensor<4x8xf32> into tensor<4x2x4xf32>
// CHECK: %[[QUANTIZED:.+]] = iree_linalg_ext.quantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: ins(%[[BLOCKED_INPUT]], %{{.+}}, %{{.+}} : tensor<4x2x4xf32>,
// CHECK-SAME: tensor<4x2xf32>, tensor<4x2xi8>)
// CHECK: %[[STORAGE:.+]] = tensor.collapse_shape %[[QUANTIZED]]
// CHECK-SAME: {{\[}}[0], [1, 2]] : tensor<4x2x4xi8> into tensor<4x8xi8>
// CHECK: %[[BLOCKED_STORAGE:.+]] = tensor.expand_shape %[[STORAGE]]
// CHECK-SAME: {{\[}}[0], [1, 2]] output_shape [4, 2, 4]
// CHECK-SAME: tensor<4x8xi8> into tensor<4x2x4xi8>
// CHECK: %[[DEQUANTIZED:.+]] = iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: ins(%[[BLOCKED_STORAGE]], %{{.+}}, %{{.+}} : tensor<4x2x4xi8>,
// CHECK-SAME: tensor<4x2xf32>, tensor<4x2xi8>)
// CHECK: tensor.collapse_shape %[[DEQUANTIZED]]
// CHECK-SAME: {{\[}}[0], [1, 2]] : tensor<4x2x4xf32> into tensor<4x8xf32>
func.func @per_channel_group(
    %input: !torch.vtensor<[4,8],f32>,
    %scales: !torch.vtensor<[4,2],f32>,
    %zero_points: !torch.vtensor<[4,2],si8>) -> !torch.vtensor<[4,8],f32> {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %quantized = torch.quantized_decomposed.quantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size
      : !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],si8>, !torch.int, !torch.int, !torch.int,
        !torch.int -> !torch.vtensor<[4,8],si8>
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %quantized, %scales, %zero_points, %minimum, %maximum, %dtype,
      %group_size, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],si8>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// A group spanning the whole row has one scale per row, so the scales are
// collapsed and indexed by the row.
// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @group_spanning_row(
// CHECK-NOT: tensor.expand_shape
// CHECK: %[[SCALES:.+]] = tensor.collapse_shape %{{.+}} {{\[}}[0, 1]]
// CHECK-SAME: tensor<4x1xf32> into tensor<4xf32>
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map]
// CHECK-SAME: ins(%{{.+}}, %[[SCALES]] : tensor<4x8xi8>, tensor<4xf32>)
func.func @group_spanning_row(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,1],f32>) -> !torch.vtensor<[4,8],f32> {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 8
  %none = torch.constant.none
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %none, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,1],f32>, !torch.none,
        !torch.int, !torch.int, !torch.int, !torch.int, !torch.int
        -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// Each vector along the last dimension is a token with its own scale and zero
// point. PT2E keeps a unit last dimension in their shape, which is dropped so
// that LinalgExt indexes them by the leading dimensions.
// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @per_token(
// CHECK-NOT: tensor.expand_shape
// CHECK: %[[SCALES:.+]] = tensor.collapse_shape %{{.+}} {{\[}}[0], [1, 2]]
// CHECK-SAME: tensor<2x?x1xf64> into tensor<2x?xf64>
// CHECK: %[[ZERO_POINTS:.+]] = tensor.collapse_shape %{{.+}} {{\[}}[0], [1, 2]]
// CHECK-SAME: tensor<2x?x1xi64> into tensor<2x?xi64>
// CHECK: %[[QUANTIZED:.+]] = iree_linalg_ext.quantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: ins(%{{.+}}, %[[SCALES]], %[[ZERO_POINTS]] : tensor<2x?x8xf32>,
// CHECK-SAME: tensor<2x?xf64>, tensor<2x?xi64>)
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: ins(%[[QUANTIZED]], %{{.+}}, %{{.+}} : tensor<2x?x8xi8>,
// CHECK-SAME: tensor<2x?xf64>, tensor<2x?xi64>)
func.func @per_token(
    %input: !torch.vtensor<[2,?,8],f32>,
    %scales: !torch.vtensor<[2,?,1],f64>,
    %zero_points: !torch.vtensor<[2,?,1],si64>) -> !torch.vtensor<[2,?,8],f32> {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %out_dtype = torch.constant.int 6
  %quantized = torch.quantized_decomposed.quantize_per_token
      %input, %scales, %zero_points, %minimum, %maximum, %dtype
      : !torch.vtensor<[2,?,8],f32>, !torch.vtensor<[2,?,1],f64>,
        !torch.vtensor<[2,?,1],si64>, !torch.int, !torch.int, !torch.int
        -> !torch.vtensor<[2,?,8],si8>
  %result = torch.quantized_decomposed.dequantize_per_token
      %quantized, %scales, %zero_points, %minimum, %maximum, %dtype,
      %out_dtype
      : !torch.vtensor<[2,?,8],si8>, !torch.vtensor<[2,?,1],f64>,
        !torch.vtensor<[2,?,1],si64>, !torch.int, !torch.int, !torch.int,
        !torch.int -> !torch.vtensor<[2,?,8],f32>
  return %result : !torch.vtensor<[2,?,8],f32>
}

// -----

// Dynamic bounds cannot be represented as LinalgExt attributes. The pass
// leaves this op for the general Torch-to-Linalg lowering that follows it.
// CHECK-LABEL: func.func @dynamic_bounds(
// CHECK: torch.quantized_decomposed.quantize_per_tensor
// CHECK-NOT: iree_linalg_ext.quantize_affine
func.func @dynamic_bounds(
    %input: !torch.vtensor<[4,8],f32>, %minimum: !torch.int)
    -> !torch.vtensor<[4,8],si8> {
  %scale = torch.constant.float 3.000000e-01
  %zero_point = torch.constant.int 0
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %result = torch.quantized_decomposed.quantize_per_tensor
      %input, %scale, %zero_point, %minimum, %maximum, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],si8>
  return %result : !torch.vtensor<[4,8],si8>
}

// -----

// LinalgExt storage is a signless integer, so fp8 storage is left for the
// Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @float_storage(
// CHECK: torch.quantized_decomposed.quantize_per_tensor
// CHECK-NOT: iree_linalg_ext.quantize_affine
func.func @float_storage(%input: !torch.vtensor<[4,8],f32>)
    -> !torch.vtensor<[4,8],f8E4M3FN> {
  %scale = torch.constant.float 3.000000e-01
  %zero_point = torch.constant.int 0
  %minimum = torch.constant.int -448
  %maximum = torch.constant.int 448
  %dtype = torch.constant.int 24
  %result = torch.quantized_decomposed.quantize_per_tensor
      %input, %scale, %zero_point, %minimum, %maximum, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f8E4M3FN>
  return %result : !torch.vtensor<[4,8],f8E4M3FN>
}

// -----

// LinalgExt cannot mix distinct float types of equal width, so bf16 values
// with f16 scales are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @equal_width_scale(
// CHECK: torch.quantized_decomposed.quantize_per_channel
// CHECK-NOT: iree_linalg_ext.quantize_affine
func.func @equal_width_scale(
    %input: !torch.vtensor<[4,8],bf16>,
    %scales: !torch.vtensor<[4],f16>,
    %zero_points: !torch.vtensor<[4],si8>) -> !torch.vtensor<[4,8],si8> {
  %axis = torch.constant.int 0
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %result = torch.quantized_decomposed.quantize_per_channel
      %input, %scales, %zero_points, %axis, %minimum, %maximum, %dtype
      : !torch.vtensor<[4,8],bf16>, !torch.vtensor<[4],f16>,
        !torch.vtensor<[4],si8>, !torch.int, !torch.int, !torch.int,
        !torch.int -> !torch.vtensor<[4,8],si8>
  return %result : !torch.vtensor<[4,8],si8>
}

// -----

// Inductor applies a per-tensor scale in f32 and rounds once to the result
// dtype, so the scale stays f32 for an f16 result.
// CHECK-LABEL: func.func @per_tensor_f16_result(
// CHECK: %[[SCALE:.+]] = arith.truncf %{{.+}} : f64 to f32
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: ins(%{{.+}}, %[[SCALE]], %{{.+}} : tensor<4x8xi8>, f32, i64)
// CHECK-SAME: outs({{.*}} : tensor<4x8xf16>)
func.func @per_tensor_f16_result(%input: !torch.vtensor<[4,8],si8>)
    -> !torch.vtensor<[4,8],f16> {
  %scale = torch.constant.float 3.000000e-01
  %zero_point = torch.constant.int 0
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %half = torch.constant.int 5
  %out_dtype = torch.derefine %half : !torch.int to !torch.optional<int>
  %result = torch.quantized_decomposed.dequantize_per_tensor
      %input, %scale, %zero_point, %minimum, %maximum, %dtype, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int, !torch.int,
        !torch.int, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[4,8],f16>
  return %result : !torch.vtensor<[4,8],f16>
}

// -----

// Inductor also computes f64 results in f32 before widening them.
// CHECK-LABEL: func.func @per_tensor_f64_result(
// CHECK: %[[SCALE:.+]] = arith.truncf %{{.+}} : f64 to f32
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: ins(%{{.+}}, %[[SCALE]], %{{.+}} : tensor<4x8xi8>, f32, i64)
// CHECK-SAME: outs({{.*}} : tensor<4x8xf64>)
func.func @per_tensor_f64_result(%input: !torch.vtensor<[4,8],si8>)
    -> !torch.vtensor<[4,8],f64> {
  %scale = torch.constant.float 3.000000e-01
  %zero_point = torch.constant.int 0
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %double = torch.constant.int 7
  %out_dtype = torch.derefine %double : !torch.int to !torch.optional<int>
  %result = torch.quantized_decomposed.dequantize_per_tensor
      %input, %scale, %zero_point, %minimum, %maximum, %dtype, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int, !torch.int,
        !torch.int, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[4,8],f64>
  return %result : !torch.vtensor<[4,8],f64>
}

// -----

// Exports store the zero points of symmetric weights as float zeros. They are
// dropped like a None zero point.
// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @float_zero_point_zeros(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map]
// CHECK-SAME: ins({{.*}} : tensor<4x2x4xi8>, tensor<4x2xf32>)
func.func @float_zero_point_zeros(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<0.000000e+00> : tensor<4x2xf32>)
      : !torch.vtensor<[4,2],f32>
  %minimum = torch.constant.int -7
  %maximum = torch.constant.int 7
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],f32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// Asymmetric weights can have integral float zero points, which the FX importer
// gives as resources. They become i32 constants.
// CHECK-LABEL: func.func @integral_float_zero_point(
// CHECK: %[[ZERO_POINTS:.+]] = arith.constant
// CHECK-SAME: dense<{{\[}}[1, 8], [15, 0], [2, 3], [4, 5]]> : tensor<4x2xi32>
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: ins(%{{.+}}, %{{.+}}, %[[ZERO_POINTS]] :
func.func @integral_float_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense_resource<float_zero_points>
      : tensor<4x2xf32>) : !torch.vtensor<[4,2],f32>
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 15
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],f32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

{-#
  dialect_resources: {
    builtin: {
      float_zero_points: "0x040000000000803F0000004100007041000000000000004000004040000080400000A040"
    }
  }
#-}

// -----

// A splat f16 zero point, narrower than the f32 scales, becomes a splat i32
// constant.
// CHECK-LABEL: func.func @splat_integral_float_zero_point(
// CHECK: %[[ZERO_POINTS:.+]] = arith.constant dense<8> : tensor<4x2xi32>
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: ins(%{{.+}}, %{{.+}}, %[[ZERO_POINTS]] :
func.func @splat_integral_float_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<8.000000e+00> : tensor<4x2xf16>)
      : !torch.vtensor<[4,2],f16>
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 15
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],f16>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// torchao zero points can also be integral floats, such as bf16 ones on a
// quantize op.
// CHECK-LABEL: func.func @torchao_integral_float_zero_point(
// CHECK: %[[ZERO_POINT:.+]] = arith.constant
// CHECK-SAME: dense<{{\[}}[-128, 127], [0, 3], [-1, 1], [64, -64]]>
// CHECK-SAME: : tensor<4x2xi32>
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: ins(%{{.+}}, %{{.+}}, %[[ZERO_POINT]] :
func.func @torchao_integral_float_zero_point(
    %input: !torch.vtensor<[4,8],bf16>,
    %scale: !torch.vtensor<[4,2],bf16>) -> !torch.vtensor<[4,8],si8> {
  %zero_point = torch.vtensor.literal(dense<[
      [-1.280000e+02, 1.270000e+02], [0.000000e+00, 3.000000e+00],
      [-1.000000e+00, 1.000000e+00], [6.400000e+01, -6.400000e+01]]>
      : tensor<4x2xbf16>) : !torch.vtensor<[4,2],bf16>
  %one = torch.constant.int 1
  %group_size = torch.constant.int 4
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %block_size = torch.prim.ListConstruct %one, %group_size
      : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.torchao.quantize_affine
      %input, %block_size, %scale, %zero_point, %dtype, %none, %none
      : !torch.vtensor<[4,8],bf16>, !torch.list<int>,
        !torch.vtensor<[4,2],bf16>, !torch.vtensor<[4,2],bf16>, !torch.int,
        !torch.none, !torch.none -> !torch.vtensor<[4,8],si8>
  return %result : !torch.vtensor<[4,8],si8>
}

// -----

// A flattened integral float zero point cannot be indexed per group, so the op
// is left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @flattened_integral_float_zero_point(
// CHECK: torch.quantized_decomposed.dequantize_per_channel_group
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @flattened_integral_float_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<[
      1.000000e+00, 8.000000e+00, 1.500000e+01, 0.000000e+00,
      2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00]>
      : tensor<8xf32>) : !torch.vtensor<[8],f32>
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 15
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[8],f32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// Integral float zero points outside the bounds are left for the
// Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @out_of_bounds_float_zero_point(
// CHECK: torch.quantized_decomposed.dequantize_per_channel_group
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @out_of_bounds_float_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<[
      [1.000000e+00, 8.000000e+00], [1.600000e+01, 0.000000e+00],
      [2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00]]>
      : tensor<4x2xf32>) : !torch.vtensor<[4,2],f32>
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 15
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],f32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// PT2E dequantizes in the promoted type of a float zero point and the scales,
// so wider zero points are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @widening_float_zero_point(
// CHECK: torch.quantized_decomposed.dequantize_per_channel_group
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @widening_float_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f16>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<[
      [1.000000e+00, 8.000000e+00], [1.500000e+01, 0.000000e+00],
      [2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00]]>
      : tensor<4x2xf32>) : !torch.vtensor<[4,2],f32>
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 15
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f16>,
        !torch.vtensor<[4,2],f32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// LinalgExt zero points are integers, so fractional float zero points, such as
// those of HQQ, are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @fractional_float_zero_point(
// CHECK: torch.quantized_decomposed.dequantize_per_channel_group
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @fractional_float_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<5.000000e-01> : tensor<4x2xf32>)
      : !torch.vtensor<[4,2],f32>
  %minimum = torch.constant.int -8
  %maximum = torch.constant.int 7
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],f32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// Constant zero points within the bounds convert. ui8 values are read as
// unsigned, so 255 lies within [0, 255].
// CHECK-LABEL: func.func @constant_unsigned_zero_point(
// CHECK: iree_linalg_ext.dequantize_affine
func.func @constant_unsigned_zero_point(
    %input: !torch.vtensor<[4,8],ui8>,
    %scales: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<[0, 128, 255, 7]> : tensor<4xui8>)
      : !torch.vtensor<[4],ui8>
  %axis = torch.constant.int 0
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 255
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %out_dtype = torch.derefine %none : !torch.none to !torch.optional<int>
  %result = torch.quantized_decomposed.dequantize_per_channel
      %input, %scales, %zero_points, %axis, %minimum, %maximum, %dtype,
      %out_dtype
      : !torch.vtensor<[4,8],ui8>, !torch.vtensor<[4],f32>,
        !torch.vtensor<[4],ui8>, !torch.int, !torch.int, !torch.int, !torch.int,
        !torch.optional<int> -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// LinalgExt narrows zero points to the storage type, so constant ones outside
// the bounds are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @out_of_bounds_integer_zero_point(
// CHECK: torch.quantized_decomposed.dequantize_per_channel_group
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @out_of_bounds_integer_zero_point(
    %input: !torch.vtensor<[4,8],si8>,
    %scales: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %zero_points = torch.vtensor.literal(dense<[[1, 8], [300, 0], [2, 3], [4, 5]]>
      : tensor<4x2xsi32>) : !torch.vtensor<[4,2],si32>
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %group_size = torch.constant.int 4
  %out_dtype = torch.constant.int 6
  %result = torch.quantized_decomposed.dequantize_per_channel_group
      %input, %scales, %zero_points, %minimum, %maximum, %dtype, %group_size,
      %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[4,2],f32>,
        !torch.vtensor<[4,2],si32>, !torch.int, !torch.int, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// Each token has its own scale and zero point, indexed by the leading
// dimensions, including the dynamic one.
// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @torchao_per_token(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: quant_min = -128
// CHECK-SAME: quant_max = 127
// CHECK-SAME: ins({{.*}} : tensor<?x3x16xbf16>, tensor<?x3xf32>,
// CHECK-SAME: tensor<?x3xi8>)
func.func @torchao_per_token(
    %input: !torch.vtensor<[?,3,16],bf16>,
    %scale: !torch.vtensor<[?,3],f32>,
    %zero_point: !torch.vtensor<[?,3],si8>) -> !torch.vtensor<[?,3,16],si8> {
  %one = torch.constant.int 1
  %token_size = torch.constant.int 16
  %dtype = torch.constant.int 1
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %block_size = torch.prim.ListConstruct %one, %one, %token_size
      : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.torchao.quantize_affine
      %input, %block_size, %scale, %zero_point, %dtype, %minimum, %maximum
      : !torch.vtensor<[?,3,16],bf16>, !torch.list<int>,
        !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],si8>, !torch.int,
        !torch.int, !torch.int -> !torch.vtensor<[?,3,16],si8>
  return %result : !torch.vtensor<[?,3,16],si8>
}

// -----

// torch.export gives the block entry of a dynamic dimension as its size, which
// spans the dimension, and per-tensor parameters as rank-0 tensors, which the
// parameter maps index by no dimension.
// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> ()>
// CHECK-LABEL: func.func @torchao_dynamic_per_tensor(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1, #map]
// CHECK-SAME: ins({{.*}} : tensor<2x?x64xf32>, tensor<f32>, tensor<i32>)
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: ins({{.*}} : tensor<2x?x64xi8>, tensor<f32>, tensor<i32>)
func.func @torchao_dynamic_per_tensor(
    %input: !torch.vtensor<[2,?,64],f32>,
    %scale: !torch.vtensor<[],f32>,
    %zero_point: !torch.vtensor<[],si32>) -> !torch.vtensor<[2,?,64],f32> {
  %dim = torch.constant.int 1
  %batch = torch.constant.int 2
  %features = torch.constant.int 64
  %dtype = torch.constant.int 1
  %out_dtype = torch.constant.int 6
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %size = torch.aten.size.int %input, %dim
      : !torch.vtensor<[2,?,64],f32>, !torch.int -> !torch.int
  %block_size = torch.prim.ListConstruct %batch, %size, %features
      : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %quantized = torch.torchao.quantize_affine
      %input, %block_size, %scale, %zero_point, %dtype, %minimum, %maximum
      : !torch.vtensor<[2,?,64],f32>, !torch.list<int>, !torch.vtensor<[],f32>,
        !torch.vtensor<[],si32>, !torch.int, !torch.int, !torch.int
        -> !torch.vtensor<[2,?,64],si8>
  %result = torch.torchao.dequantize_affine
      %quantized, %block_size, %scale, %zero_point, %dtype, %minimum,
      %maximum, %out_dtype
      : !torch.vtensor<[2,?,64],si8>, !torch.list<int>, !torch.vtensor<[],f32>,
        !torch.vtensor<[],si32>, !torch.int, !torch.int, !torch.int, !torch.int
        -> !torch.vtensor<[2,?,64],f32>
  return %result : !torch.vtensor<[2,?,64],f32>
}

// -----

// 2x4 blocks split both dimensions, so the scales are indexed by the block row
// and column of the expanded input. None bounds are the bounds of the storage
// dtype.
// CHECK: #map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK: #map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2)>
// CHECK-LABEL: func.func @torchao_symmetric_per_block(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map]
// CHECK-SAME: quant_min = -128
// CHECK-SAME: quant_max = 127
// CHECK-SAME: ins({{.*}} : tensor<2x2x2x4xi8>, tensor<2x2xf32>)
func.func @torchao_symmetric_per_block(
    %input: !torch.vtensor<[4,8],si8>,
    %scale: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[4,8],bf16> {
  %block_rows = torch.constant.int 2
  %block_columns = torch.constant.int 4
  %dtype = torch.constant.int 1
  %out_dtype = torch.constant.int 15
  %none = torch.constant.none
  %block_size = torch.prim.ListConstruct %block_rows, %block_columns
      : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.torchao.dequantize_affine
      %input, %block_size, %scale, %none, %dtype, %none, %none, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.list<int>, !torch.vtensor<[2,2],f32>,
        !torch.none, !torch.int, !torch.none, !torch.none, !torch.int
        -> !torch.vtensor<[4,8],bf16>
  return %result : !torch.vtensor<[4,8],bf16>
}

// -----

// Expanding a dimension into its blocks needs a static size, so an op whose
// block splits a dynamic dimension is left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @torchao_dynamic_blocked_dimension(
// CHECK: torch.torchao.dequantize_affine
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @torchao_dynamic_blocked_dimension(
    %input: !torch.vtensor<[4,?],si8>,
    %scale: !torch.vtensor<[4,?],f32>) -> !torch.vtensor<[4,?],f32> {
  %one = torch.constant.int 1
  %group_size = torch.constant.int 4
  %dtype = torch.constant.int 1
  %out_dtype = torch.constant.int 6
  %none = torch.constant.none
  %block_size = torch.prim.ListConstruct %one, %group_size
      : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.torchao.dequantize_affine
      %input, %block_size, %scale, %none, %dtype, %none, %none, %out_dtype
      : !torch.vtensor<[4,?],si8>, !torch.list<int>, !torch.vtensor<[4,?],f32>,
        !torch.none, !torch.int, !torch.none, !torch.none, !torch.int
        -> !torch.vtensor<[4,?],f32>
  return %result : !torch.vtensor<[4,?],f32>
}

// -----

// A flattened scale cannot be indexed per block, so the op is left for the
// Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @torchao_flattened_scale(
// CHECK: torch.torchao.dequantize_affine
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @torchao_flattened_scale(
    %input: !torch.vtensor<[4,8],si8>,
    %scale: !torch.vtensor<[8],f32>) -> !torch.vtensor<[4,8],f32> {
  %one = torch.constant.int 1
  %group_size = torch.constant.int 4
  %dtype = torch.constant.int 1
  %out_dtype = torch.constant.int 6
  %none = torch.constant.none
  %block_size = torch.prim.ListConstruct %one, %group_size
      : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.torchao.dequantize_affine
      %input, %block_size, %scale, %none, %dtype, %none, %none, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.list<int>, !torch.vtensor<[8],f32>,
        !torch.none, !torch.int, !torch.none, !torch.none, !torch.int
        -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// LinalgExt requires quant_min <= quant_max, so reversed bounds are left for
// the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @torchao_reversed_bounds(
// CHECK: torch.torchao.dequantize_affine
// CHECK-NOT: iree_linalg_ext.dequantize_affine
func.func @torchao_reversed_bounds(
    %input: !torch.vtensor<[4,8],si8>,
    %scale: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,8],f32> {
  %one = torch.constant.int 1
  %group_size = torch.constant.int 4
  %dtype = torch.constant.int 1
  %minimum = torch.constant.int 100
  %maximum = torch.constant.int 50
  %out_dtype = torch.constant.int 6
  %none = torch.constant.none
  %block_size = torch.prim.ListConstruct %one, %group_size
      : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.torchao.dequantize_affine
      %input, %block_size, %scale, %none, %dtype, %minimum, %maximum, %out_dtype
      : !torch.vtensor<[4,8],si8>, !torch.list<int>, !torch.vtensor<[4,2],f32>,
        !torch.none, !torch.int, !torch.int, !torch.int, !torch.int
        -> !torch.vtensor<[4,8],f32>
  return %result : !torch.vtensor<[4,8],f32>
}

// -----

// The parameters of choose_qparams.tensor describe the whole tensor, so their
// maps index no dimension. PT2E gives them a unit dimension, into which the
// rank-0 results are expanded.
// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @choose_qparams_tensor(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1]
// CHECK-SAME: mapping = asymmetric
// CHECK-SAME: quant_min = -128
// CHECK-SAME: quant_max = 127
// CHECK-SAME: eps = 1.000000e-08
// CHECK-SAME: ins({{.*}} : tensor<4x8xf32>)
// CHECK-SAME: outs({{.*}} : tensor<f64>, tensor<i64>)
// CHECK: tensor.expand_shape %[[RESULTS]]#0 [] output_shape [1]
// CHECK-SAME: tensor<f64> into tensor<1xf64>
// CHECK: tensor.expand_shape %[[RESULTS]]#1 [] output_shape [1]
// CHECK-SAME: tensor<i64> into tensor<1xi64>
func.func @choose_qparams_tensor(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// PT2E places the symmetric zero point of uint8 at 128, the middle of the
// range.
// CHECK-LABEL: func.func @choose_qparams_symmetric_tensor(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: mapping = symmetric
// CHECK-SAME: quant_min = 0
// CHECK-SAME: quant_max = 255
func.func @choose_qparams_symmetric_tensor(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 255
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 0
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_symmetric.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// PT2E picks the symmetric zero point from the dtype (128 for uint8, else 0)
// regardless of the bounds, while iree_linalg_ext.choose_qparams_affine with
// mapping = symmetric takes the middle of [quant_min, quant_max]. They agree
// for the bounds that quantizers use, but the op takes the bounds as
// arguments, so bounds whose middle differs, such as [-128, 0], are left for
// the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_symmetric_off_center(
// CHECK: torch.quantized_decomposed.choose_qparams_symmetric.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_symmetric_off_center(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 0
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_symmetric.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// The per-tensor references clamp to eps and compute the zero point of 16-bit
// inputs in f32, unlike LinalgExt, so such inputs are left for the
// Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_tensor_f16(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_f16(%input: !torch.vtensor<[4,8],f16>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f16>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// The zero point of LinalgExt is integer, so float zero points result
// are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_tensor_float_zero_point(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_float_zero_point(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],f32>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],f32>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],f32>
}

// -----

// LinalgExt's scale and zero point share one shape, so results of
// different shapes are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_tensor_mismatched_shapes(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_mismatched_shapes(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[2],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[2],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[2],si64>
}

// -----

// Results that are more than the parameters plus unit dimensions are left for
// the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_tensor_wrong_shape(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_wrong_shape(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[2],f64>, !torch.vtensor<[2],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[2],f64>, !torch.vtensor<[2],si64>
  return %scale, %zero_point
      : !torch.vtensor<[2],f64>, !torch.vtensor<[2],si64>
}

// -----

// CHECK-LABEL: func.func @choose_qparams_per_token_wrong_shape(
// CHECK: torch.quantized_decomposed.choose_qparams_per_token_asymmetric
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_per_token_wrong_shape(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[3],f64>, !torch.vtensor<[3],si64>) {
  %dtype = torch.constant.int 1
  %scale, %zero_point =
      torch.quantized_decomposed.choose_qparams_per_token_asymmetric
      %input, %dtype : !torch.vtensor<[4,8],f32>, !torch.int
        -> !torch.vtensor<[3],f64>, !torch.vtensor<[3],si64>
  return %scale, %zero_point
      : !torch.vtensor<[3],f64>, !torch.vtensor<[3],si64>
}

// -----

// Each token has its own parameters, indexed by the leading dimensions,
// including the dynamic one, and the int8 dtype gives the bounds. The results
// are expanded into the unit last dimension of PT2E.
// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @choose_qparams_per_token_asymmetric(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1]
// CHECK-SAME: mapping = asymmetric_min_error
// CHECK-SAME: quant_min = -128
// CHECK-SAME: quant_max = 127
// CHECK-SAME: eps = 1.1920928955078125E-7
// CHECK-SAME: ins({{.*}} : tensor<2x?x8xbf16>)
// CHECK-SAME: outs({{.*}} : tensor<2x?xf64>, tensor<2x?xi64>)
// CHECK: tensor.expand_shape %[[RESULTS]]#0 {{\[}}[0], [1, 2]]
// CHECK-SAME: tensor<2x?xf64> into tensor<2x?x1xf64>
// CHECK: tensor.expand_shape %[[RESULTS]]#1 {{\[}}[0], [1, 2]]
// CHECK-SAME: tensor<2x?xi64> into tensor<2x?x1xi64>
func.func @choose_qparams_per_token_asymmetric(
    %input: !torch.vtensor<[2,?,8],bf16>)
    -> (!torch.vtensor<[2,?,1],f64>, !torch.vtensor<[2,?,1],si64>) {
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_per_token_asymmetric
      %input, %dtype
      : !torch.vtensor<[2,?,8],bf16>, !torch.int
        -> !torch.vtensor<[2,?,1],f64>, !torch.vtensor<[2,?,1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[2,?,1],f64>, !torch.vtensor<[2,?,1],si64>
}

// -----

// CHECK: #map = affine_map<(d0, d1) -> (d0, d1)>
// CHECK: #map1 = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @choose_qparams_per_token(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1]
// CHECK-SAME: mapping = symmetric_qmax
// CHECK-SAME: eps = 1.000000e-05
// CHECK-SAME: ins({{.*}} : tensor<4x8xbf16>)
// CHECK-SAME: outs({{.*}} : tensor<4xf32>, tensor<4xi64>)
func.func @choose_qparams_per_token(%input: !torch.vtensor<[4,8],bf16>)
    -> (!torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],si64>) {
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_per_token
      %input, %dtype
      : !torch.vtensor<[4,8],bf16>, !torch.int
        -> !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],si64>
}

// -----

// choose_qparams_per_token promotes f16 inputs to f32, unlike LinalgExt, so
// they are left for the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_per_token_f16(
// CHECK: torch.quantized_decomposed.choose_qparams_per_token
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_per_token_f16(%input: !torch.vtensor<[4,8],f16>)
    -> (!torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],si64>) {
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_per_token
      %input, %dtype
      : !torch.vtensor<[4,8],f16>, !torch.int
        -> !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],si64>
}

// -----

// PT2E only supports int8 for the per-token ops, so other dtypes are left for
// the Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_per_token_uint8(
// CHECK: torch.quantized_decomposed.choose_qparams_per_token_asymmetric
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_per_token_uint8(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4,1],f64>, !torch.vtensor<[4,1],si64>) {
  %dtype = torch.constant.int 0
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_per_token_asymmetric
      %input, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int
        -> !torch.vtensor<[4,1],f64>, !torch.vtensor<[4,1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[4,1],f64>, !torch.vtensor<[4,1],si64>
}

// -----

// An unsigned zero point marks the signless LinalgExt zero point as unsigned.
// CHECK-LABEL: func.func @choose_qparams_tensor_uint8(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: quant_min = 0, quant_max = 255
// CHECK-SAME: zp_unsigned
func.func @choose_qparams_tensor_uint8(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],ui8>) {
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 255
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 0
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],ui8>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],ui8>
}

// -----

// LinalgExt requires a non-negative eps, so a negative one is left for the
// Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @choose_qparams_tensor_negative_eps(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_negative_eps(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float -1.000000e-08
  %dtype = torch.constant.int 0
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// CHECK-LABEL: func.func @choose_qparams_tensor_dynamic_eps(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_dynamic_eps(
    %input: !torch.vtensor<[4,8],f32>, %eps: !torch.float)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// LinalgExt requires a non-negative eps, which a NaN one is not.
// CHECK-LABEL: func.func @choose_qparams_tensor_nan_eps(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_nan_eps(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 0x7FF8000000000000
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int
        -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// An si8 zero point cannot hold the bounds [0, 255], which LinalgExt requires.
// CHECK-LABEL: func.func @choose_qparams_tensor_unrepresentable_zero_point(
// CHECK: torch.quantized_decomposed.choose_qparams.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_tensor_unrepresentable_zero_point(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si8>) {
  %minimum = torch.constant.int 0
  %maximum = torch.constant.int 255
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 0
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int
        -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si8>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si8>
}

// -----

// A ui8 zero point cannot hold the int8 bounds of the per-token ops.
// CHECK-LABEL: func.func @choose_qparams_per_token_unrepresentable_zero_point(
// CHECK: torch.quantized_decomposed.choose_qparams_per_token_asymmetric
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_per_token_unrepresentable_zero_point(%input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4,1],f64>, !torch.vtensor<[4,1],ui8>) {
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_per_token_asymmetric
      %input, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.int
        -> !torch.vtensor<[4,1],f64>, !torch.vtensor<[4,1],ui8>
  return %scale, %zero_point
      : !torch.vtensor<[4,1],f64>, !torch.vtensor<[4,1],ui8>
}

// A rank-0 input has no token dimension.
// CHECK-LABEL: func.func @choose_qparams_per_token_rank0(
// CHECK: torch.quantized_decomposed.choose_qparams_per_token
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_per_token_rank0(%input: !torch.vtensor<[],f32>)
    -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si64>) {
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_per_token
      %input, %dtype
      : !torch.vtensor<[],f32>, !torch.int
        -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
  return %scale, %zero_point
      : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
}

// -----

// bf16 is promoted to f32 by the per-tensor references, like f16.
// CHECK-LABEL: func.func @choose_qparams_symmetric_tensor_bf16(
// CHECK: torch.quantized_decomposed.choose_qparams_symmetric.tensor
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @choose_qparams_symmetric_tensor_bf16(
    %input: !torch.vtensor<[4,8],bf16>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams_symmetric.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[4,8],bf16>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// A rank-3 per-tensor input reduces all of its dimensions.
// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> ()>
// CHECK-LABEL: func.func @choose_qparams_tensor_rank3(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#map, #map1, #map1]
// CHECK-SAME: ins({{.*}} : tensor<2x?x8xf32>)
// CHECK-SAME: outs({{.*}} : tensor<f64>, tensor<i64>)
// CHECK: tensor.expand_shape %[[RESULTS]]#0 [] output_shape [1]
// CHECK: tensor.expand_shape %[[RESULTS]]#1 [] output_shape [1]
func.func @choose_qparams_tensor_rank3(%input: !torch.vtensor<[2,?,8],f32>)
    -> (!torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>) {
  %minimum = torch.constant.int -128
  %maximum = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %dtype = torch.constant.int 1
  %scale, %zero_point = torch.quantized_decomposed.choose_qparams.tensor
      %input, %minimum, %maximum, %eps, %dtype
      : !torch.vtensor<[2,?,8],f32>, !torch.int, !torch.int, !torch.float,
        !torch.int -> !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
  return %scale, %zero_point
      : !torch.vtensor<[1],f64>, !torch.vtensor<[1],si64>
}

// -----

// torchao per-token parameters drop the spanned last dimension without
// keepdim. None eps is the smallest normal f32.
// CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[$TOKEN:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @torchao_choose_qparams_asymmetric_per_token(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#[[$IDENTITY]], #[[$TOKEN]], #[[$TOKEN]]]
// CHECK-SAME: mapping = asymmetric, quant_min = -128, quant_max = 127
// CHECK-SAME: eps = 1.1754943508222875E-38
// CHECK-SAME: ins({{.*}} : tensor<2x4x8xf32>)
// CHECK-SAME: -> tensor<2x4xf32>, tensor<2x4xi8>
// CHECK-NOT: tensor.expand_shape
// CHECK: return
func.func @torchao_choose_qparams_asymmetric_per_token(
    %input: !torch.vtensor<[2,4,8],f32>)
    -> (!torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int1, %int8
      : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %qmin, %qmax, %none, %none,
      %dtype, %false
      : !torch.vtensor<[2,4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],si8>
}

// -----

// Groups split the last dimension into blocks, which index the parameters.
// CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[$GROUP:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @torchao_choose_qparams_symmetric_per_group(
// CHECK-SAME: %[[INPUT:[a-zA-Z0-9]+]]
// CHECK: %[[BUILTIN:.+]] = torch_c.to_builtin_tensor %[[INPUT]]
// CHECK: %[[BLOCKED:.+]] = tensor.expand_shape %[[BUILTIN]] {{\[\[}}0], [1, 2]] output_shape [4, 4, 8]
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#[[$IDENTITY]], #[[$GROUP]], #[[$GROUP]]]
// CHECK-SAME: mapping = symmetric, quant_min = -8, quant_max = 7
// CHECK-SAME: eps = 9.9999999999999995E-7
// CHECK-SAME: ins(%[[BLOCKED]] : tensor<4x4x8xf32>)
// CHECK-SAME: -> tensor<4x4xf32>, tensor<4x4xi32>
func.func @torchao_choose_qparams_symmetric_per_group(
    %input: !torch.vtensor<[4,32],f32>)
    -> (!torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si32>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %zp_dtype = torch.constant.int 3
  %qmin = torch.constant.int -8
  %qmax = torch.constant.int 7
  %eps = torch.constant.float 1.000000e-06
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "SYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %qmin, %qmax, %eps, %none,
      %zp_dtype, %true
      : !torch.vtensor<[4,32],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si32>
  return %scale, %zero_point
      : !torch.vtensor<[4,4],f32>, !torch.vtensor<[4,4],si32>
}

// -----

// With keepdim, the spanned last dimension stays as a unit dimension. uint8
// bounds give an unsigned zero point.
// CHECK-LABEL: func.func @torchao_choose_qparams_keepdim_uint8(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: quant_min = 0, quant_max = 255
// CHECK-SAME: zp_unsigned
// CHECK-SAME: -> tensor<4xf32>, tensor<4xi8>
// CHECK: tensor.expand_shape %[[RESULTS]]#0 {{\[\[}}0, 1]] output_shape [4, 1]
// CHECK: tensor.expand_shape %[[RESULTS]]#1 {{\[\[}}0, 1]] output_shape [4, 1]
func.func @torchao_choose_qparams_keepdim_uint8(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],ui8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %true
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],ui8>
  return %scale, %zero_point
      : !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],ui8>
}

// -----

// A dynamic block entry spans its dimension, so these parameters are
// per-tensor.
// CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$TENSOR:.+]] = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @torchao_choose_qparams_per_tensor_dynamic(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#[[$IDENTITY]], #[[$TENSOR]], #[[$TENSOR]]]
// CHECK-SAME: ins({{.*}} : tensor<?x16xf32>)
// CHECK-SAME: -> tensor<f32>, tensor<i32>
func.func @torchao_choose_qparams_per_tensor_dynamic(
    %input: !torch.vtensor<[?,16],f32>)
    -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si32>) {
  %int0 = torch.constant.int 0
  %int16 = torch.constant.int 16
  %dtype = torch.constant.int 1
  %zp_dtype = torch.constant.int 3
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %size = torch.aten.size.int %input, %int0
      : !torch.vtensor<[?,16],f32>, !torch.int -> !torch.int
  %block_size = torch.prim.ListConstruct %size, %int16
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %zp_dtype, %false
      : !torch.vtensor<[?,16],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si32>
  return %scale, %zero_point
      : !torch.vtensor<[],f32>, !torch.vtensor<[],si32>
}

// -----

// A dynamic block entry gets past the torchao verifier's shape check, but these
// per-tensor parameters cannot fill results of 4 values.
// CHECK-LABEL: func.func @torchao_choose_qparams_dynamic_block_wrong_shape(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_dynamic_block_wrong_shape(
    %input: !torch.vtensor<[?,32],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int0 = torch.constant.int 0
  %int32 = torch.constant.int 32
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %size = torch.aten.size.int %input, %int0
      : !torch.vtensor<[?,32],f32>, !torch.int -> !torch.int
  %block_size = torch.prim.ListConstruct %size, %int32
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %false
      : !torch.vtensor<[?,32],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// CHECK-LABEL: func.func @torchao_choose_qparams_no_clipping_err(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: mapping = symmetric_no_clipping_err, quant_min = -128, quant_max = 127
// CHECK-SAME: -> tensor<4xf32>, tensor<4xi8>
func.func @torchao_choose_qparams_no_clipping_err(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "SYMMETRIC_NO_CLIPPING_ERR"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// torchao computes bf16 parameters in f32, rounding each step to bf16, and its
// None zero point dtype is a float. Both are left for Torch-to-Linalg.
// CHECK-LABEL: func.func @torchao_choose_qparams_bf16(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_bf16(%input: !torch.vtensor<[4,32],bf16>)
    -> (!torch.vtensor<[4,4],bf16>, !torch.vtensor<[4,4],bf16>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %qmin = torch.constant.int -8
  %qmax = torch.constant.int 7
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "SYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %qmin, %qmax, %none, %none,
      %none, %true
      : !torch.vtensor<[4,32],bf16>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.none, !torch.none, !torch.none,
        !torch.bool -> !torch.vtensor<[4,4],bf16>, !torch.vtensor<[4,4],bf16>
  return %scale, %zero_point
      : !torch.vtensor<[4,4],bf16>, !torch.vtensor<[4,4],bf16>
}

// -----

// A float zero point cannot be represented, even with an f32 input. Symmetric
// mappings get one by default, when zero_point_dtype is None.
// CHECK-LABEL: func.func @torchao_choose_qparams_float_zero_point(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_float_zero_point(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "SYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %none, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.none,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>
}

// -----

// With uint8 bounds, SYMMETRIC_NO_CLIPPING_ERR takes the scale of max_pos.
// CHECK-LABEL: func.func @torchao_choose_qparams_no_clipping_err_uint8(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: mapping = symmetric_no_clipping_err, quant_min = 0, quant_max = 255
// CHECK-SAME: zp_unsigned
func.func @torchao_choose_qparams_no_clipping_err_uint8(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],ui8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "SYMMETRIC_NO_CLIPPING_ERR"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],ui8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],ui8>
}

// -----

// LinalgExt requires a non-negative eps, so a negative one is left for the
// Torch-to-Linalg lowering.
// CHECK-LABEL: func.func @torchao_choose_qparams_negative_eps(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_negative_eps(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %min = torch.constant.int -128
  %max = torch.constant.int 127
  %eps = torch.constant.float -1.000000e-08
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// Unlike PT2E, torchao accepts bounds that exclude 0, which LinalgExt does not.
// CHECK-LABEL: func.func @torchao_choose_qparams_range_without_zero(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_range_without_zero(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %min = torch.constant.int 1
  %max = torch.constant.int 127
  %eps = torch.constant.float 1.000000e-08
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// Bounds below 0 exclude it as well.
// CHECK-LABEL: func.func @torchao_choose_qparams_negative_range(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_negative_range(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %min = torch.constant.int -8
  %max = torch.constant.int -1
  %eps = torch.constant.float 1.000000e-08
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// LinalgExt also requires quant_min < quant_max.
// CHECK-LABEL: func.func @torchao_choose_qparams_empty_range(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_empty_range(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %min = torch.constant.int 0
  %max = torch.constant.int 0
  %eps = torch.constant.float 1.000000e-08
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// A NaN eps fails the LinalgExt verifier, so it is left for Torch-to-Linalg.
// CHECK-LABEL: func.func @torchao_choose_qparams_nan_eps(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_nan_eps(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %zp_dtype = torch.constant.int 1
  %min = torch.constant.int -128
  %max = torch.constant.int 127
  %eps = torch.constant.float 0x7FF8000000000000
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %zp_dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// An si8 zero point cannot hold the bounds [0, 255].
// CHECK-LABEL: func.func @torchao_choose_qparams_unrepresentable_zero_point(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_unrepresentable_zero_point(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 0
  %zp_dtype = torch.constant.int 1
  %min = torch.constant.int 0
  %max = torch.constant.int 255
  %eps = torch.constant.float 1.000000e-08
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %zp_dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// For [-128, 126], torchao truncates the middle of the range to 0, while
// LinalgExt rounds it down to -1.
// CHECK-LABEL: func.func @torchao_choose_qparams_symmetric_off_center(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_symmetric_off_center(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %zp_dtype = torch.constant.int 1
  %min = torch.constant.int -128
  %max = torch.constant.int 126
  %eps = torch.constant.float 1.000000e-08
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "SYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %eps, %none,
      %zp_dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.float, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// Blocks of [2, 8] split the first dimension and span the second, so the
// parameters are indexed by the block of the first dimension.
// CHECK-LABEL: func.func @torchao_choose_qparams_block_leading(
// CHECK: tensor.expand_shape %{{.+}} {{\[\[}}0, 1], [2]] output_shape [2, 2, 8]
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: -> tensor<2xf32>, tensor<2xi8>
// CHECK: tensor.expand_shape %[[RESULTS]]#0 {{\[\[}}0, 1]] output_shape [2, 1]
// CHECK: tensor.expand_shape %[[RESULTS]]#1 {{\[\[}}0, 1]] output_shape [2, 1]
func.func @torchao_choose_qparams_block_leading(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[2,1],f32>, !torch.vtensor<[2,1],si8>) {
  %int2 = torch.constant.int 2
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int2, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %true
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[2,1],f32>, !torch.vtensor<[2,1],si8>
  return %scale, %zero_point
      : !torch.vtensor<[2,1],f32>, !torch.vtensor<[2,1],si8>
}

// -----

// Blocks of [1, 4, 8] over [2, 8, 16] split the last two dimensions. With
// keepdim, the parameters keep the rank of the input.
// CHECK-DAG: #[[$BLOCKED:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
// CHECK-DAG: #[[$PARAMS:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>
// CHECK-LABEL: func.func @torchao_choose_qparams_multi_dim_block(
// CHECK: tensor.expand_shape %{{.+}} {{\[\[}}0], [1, 2], [3, 4]] output_shape [2, 2, 4, 2, 8]
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#[[$BLOCKED]], #[[$PARAMS]], #[[$PARAMS]]]
// CHECK-SAME: -> tensor<2x2x2xf32>, tensor<2x2x2xi8>
// CHECK-NOT: tensor.expand_shape
func.func @torchao_choose_qparams_multi_dim_block(
    %input: !torch.vtensor<[2,8,16],f32>)
    -> (!torch.vtensor<[2,2,2],f32>, !torch.vtensor<[2,2,2],si8>) {
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int4, %int8
      : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %true
      : !torch.vtensor<[2,8,16],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[2,2,2],si8>
  return %scale, %zero_point
      : !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[2,2,2],si8>
}

// -----

// An f64 scale_dtype converts the scale after the f32 computation.
// CHECK-LABEL: func.func @torchao_choose_qparams_f64_scale(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: ins(%{{.+}} : tensor<4x8xf32>)
// CHECK-SAME: -> tensor<4xf64>, tensor<4xi8>
func.func @torchao_choose_qparams_f64_scale(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f64>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %f64 = torch.constant.int 7
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %f64,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.int, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f64>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f64>, !torch.vtensor<[4],si8>
}

// -----

// With keepdim, a dynamic dimension that is not split is expanded next to the
// unit dimension.
// CHECK-LABEL: func.func @torchao_choose_qparams_dynamic_keepdim(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: -> tensor<?xf32>, tensor<?xi8>
// CHECK: %[[DIM:.+]] = tensor.dim %[[RESULTS]]#0
// CHECK: tensor.expand_shape %[[RESULTS]]#0 {{\[\[}}0, 1]] output_shape [%[[DIM]], 1]
func.func @torchao_choose_qparams_dynamic_keepdim(
    %input: !torch.vtensor<[?,8],f32>)
    -> (!torch.vtensor<[?,1],f32>, !torch.vtensor<[?,1],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %true
      : !torch.vtensor<[?,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[?,1],f32>, !torch.vtensor<[?,1],si8>
  return %scale, %zero_point
      : !torch.vtensor<[?,1],f32>, !torch.vtensor<[?,1],si8>
}

// -----

// A dynamic input with static results needs only a cast.
// CHECK-LABEL: func.func @torchao_choose_qparams_dynamic_input_static_result(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: -> tensor<?xf32>, tensor<?xi8>
// CHECK-NOT: tensor.expand_shape
// CHECK: tensor.cast %[[RESULTS]]#0 : tensor<?xf32> to tensor<4xf32>
// CHECK: tensor.cast %[[RESULTS]]#1 : tensor<?xi8> to tensor<4xi8>
func.func @torchao_choose_qparams_dynamic_input_static_result(
    %input: !torch.vtensor<[?,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %false
      : !torch.vtensor<[?,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// keepdim with an all-ones block_size is left for Torch-to-Linalg.
// CHECK-LABEL: func.func @torchao_choose_qparams_keepdim_unit_blocks(
// CHECK: torch.torchao.choose_qparams_affine
// CHECK-NOT: iree_linalg_ext.choose_qparams_affine
func.func @torchao_choose_qparams_keepdim_unit_blocks(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8],si8>) {
  %int1 = torch.constant.int 1
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int1
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %true
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8],si8>
}

// -----

// [-7, 0] gives SYMMETRIC_NO_CLIPPING_ERR the non-finite max_pos / 0, as in
// torchao.
// CHECK-LABEL: func.func @torchao_choose_qparams_no_clipping_err_nonpositive(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: mapping = symmetric_no_clipping_err, quant_min = -7, quant_max = 0
func.func @torchao_choose_qparams_no_clipping_err_nonpositive(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>) {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %dtype = torch.constant.int 1
  %min = torch.constant.int -7
  %max = torch.constant.int 0
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "SYMMETRIC_NO_CLIPPING_ERR"
  %block_size = torch.prim.ListConstruct %int1, %int8
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %min, %max, %none, %none,
      %dtype, %false
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.int, !torch.int, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
  return %scale, %zero_point
      : !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>
}

// -----

// Without keepdim, the spanned middle dimension of [1, 4, 1] blocks is dropped.
// CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[$OUTER:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-LABEL: func.func @torchao_choose_qparams_block_middle(
// CHECK: iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#[[$IDENTITY]], #[[$OUTER]], #[[$OUTER]]]
// CHECK-SAME: -> tensor<2x8xf32>, tensor<2x8xi8>
// CHECK-NOT: tensor.expand_shape
func.func @torchao_choose_qparams_block_middle(
    %input: !torch.vtensor<[2,4,8],f32>)
    -> (!torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],si8>) {
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %false = torch.constant.bool false
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int1, %int4, %int1
      : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %false
      : !torch.vtensor<[2,4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],si8>
  return %scale, %zero_point
      : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],si8>
}

// -----

// With keepdim, the spanned leading dimension stays as a unit dimension.
// CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$COLUMN:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK-LABEL: func.func @torchao_choose_qparams_keepdim_leading(
// CHECK: %[[RESULTS:.+]]:2 = iree_linalg_ext.choose_qparams_affine
// CHECK-SAME: indexing_maps = [#[[$IDENTITY]], #[[$COLUMN]], #[[$COLUMN]]]
// CHECK-SAME: -> tensor<8xf32>, tensor<8xi8>
// CHECK: tensor.expand_shape %[[RESULTS]]#0 {{\[\[}}0, 1]] output_shape [1, 8]
// CHECK: tensor.expand_shape %[[RESULTS]]#1 {{\[\[}}0, 1]] output_shape [1, 8]
func.func @torchao_choose_qparams_keepdim_leading(
    %input: !torch.vtensor<[4,8],f32>)
    -> (!torch.vtensor<[1,8],f32>, !torch.vtensor<[1,8],si8>) {
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %true = torch.constant.bool true
  %mapping = torch.constant.str "ASYMMETRIC"
  %block_size = torch.prim.ListConstruct %int4, %int1
      : (!torch.int, !torch.int) -> !torch.list<int>
  %scale, %zero_point = torch.torchao.choose_qparams_affine
      %input, %mapping, %block_size, %dtype, %none, %none, %none, %none,
      %dtype, %true
      : !torch.vtensor<[4,8],f32>, !torch.str, !torch.list<int>, !torch.int,
        !torch.none, !torch.none, !torch.none, !torch.none, !torch.int,
        !torch.bool -> !torch.vtensor<[1,8],f32>, !torch.vtensor<[1,8],si8>
  return %scale, %zero_point
      : !torch.vtensor<[1,8],f32>, !torch.vtensor<[1,8],si8>
}
