// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-global-opt-propagate-affine-quantization))" %s | FileCheck %s

// A rank-zero expansion has empty reassociation and must still move to the
// quantized side. Scalar parameters broadcast over the new unit dimensions.
func.func @absorb_scalar_expand(%aq: tensor<i8>, %scale: f32) -> tensor<1x1xf32> {
  %init = tensor.empty() : tensor<f32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]>
      ins(%aq, %scale : tensor<i8>, f32) outs(%init : tensor<f32>) -> tensor<f32>
  %expanded = tensor.expand_shape %a [] output_shape [1, 1]
      : tensor<f32> into tensor<1x1xf32>
  return %expanded : tensor<1x1xf32>
}
// CHECK-LABEL: func.func @absorb_scalar_expand(
// CHECK-SAME: %[[AQ:[a-zA-Z0-9_]+]]: tensor<i8>
// CHECK: %[[EXPANDED:.+]] = tensor.expand_shape %[[AQ]] [] output_shape [1, 1]
// CHECK-SAME: tensor<i8> into tensor<1x1xi8>
// CHECK: %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
// CHECK-SAME: ins(%[[EXPANDED]], %{{.+}} : tensor<1x1xi8>, f32)
// CHECK-SAME: outs(%{{.+}} : tensor<1x1xf32>) -> tensor<1x1xf32>
// CHECK: return %[[DEQ]]

// -----

// Rank-zero tensor parameters stay rank zero. Preserve unsigned storage and
// zero-point attributes as well as the declared quantization range.
func.func @absorb_scalar_expand_with_zero_point(%aq: tensor<i8>, %scale: tensor<f32>, %zp: tensor<i8>) -> tensor<1x1x1xf32> {
  %init = tensor.empty() : tensor<f32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>],
       input_unsigned, zp_unsigned, quant_min = 0, quant_max = 255>
      ins(%aq, %scale, %zp : tensor<i8>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<f32>) -> tensor<f32>
  %expanded = tensor.expand_shape %a [] output_shape [1, 1, 1]
      : tensor<f32> into tensor<1x1x1xf32>
  return %expanded : tensor<1x1x1xf32>
}
// CHECK-LABEL: func.func @absorb_scalar_expand_with_zero_point(
// CHECK-SAME: %[[AQ:[a-zA-Z0-9_]+]]: tensor<i8>, %[[SCALE:[a-zA-Z0-9_]+]]: tensor<f32>, %[[ZP:[a-zA-Z0-9_]+]]: tensor<i8>
// CHECK: %[[EXPANDED:.+]] = tensor.expand_shape %[[AQ]] [] output_shape [1, 1, 1]
// CHECK: %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
// CHECK-SAME: quant_min = 0
// CHECK-SAME: quant_max = 255
// CHECK-SAME: input_unsigned
// CHECK-SAME: zp_unsigned
// CHECK-SAME: ins(%[[EXPANDED]], %[[SCALE]], %[[ZP]] : tensor<1x1x1xi8>, tensor<f32>, tensor<i8>)
// CHECK: return %[[DEQ]]

// -----

func.func @decline_scalar_expand_with_multiple_consumers(%aq: tensor<i8>, %scale: f32) -> (tensor<1xf32>, tensor<f32>) {
  %init = tensor.empty() : tensor<f32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]>
      ins(%aq, %scale : tensor<i8>, f32) outs(%init : tensor<f32>) -> tensor<f32>
  %expanded = tensor.expand_shape %a [] output_shape [1]
      : tensor<f32> into tensor<1xf32>
  return %expanded, %a : tensor<1xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @decline_scalar_expand_with_multiple_consumers(
// CHECK: %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
// CHECK-SAME: outs(%{{.+}} : tensor<f32>) -> tensor<f32>
// CHECK: %[[EXPANDED:.+]] = tensor.expand_shape %[[DEQ]]
// CHECK: return %[[EXPANDED]], %[[DEQ]]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// A collapse_shape feeding quantize moves onto the quantized side, leaving the
// quantize next to its real-valued producer.
func.func @absorb_quantize_producer_collapse(%input: tensor<2x3x4xf32>, %scale: f32)
    -> tensor<6x4xi8> {
  %collapsed = tensor.collapse_shape %input [[0, 1], [2]]
      : tensor<2x3x4xf32> into tensor<6x4xf32>
  %init = tensor.empty() : tensor<6x4xi8>
  %quantized = iree_linalg_ext.quantize_affine
      <indexing_maps = [#id2, #scalar2, #id2],
       quant_min = -128, quant_max = 127>
      ins(%collapsed, %scale : tensor<6x4xf32>, f32)
      outs(%init : tensor<6x4xi8>) -> tensor<6x4xi8>
  return %quantized : tensor<6x4xi8>
}
// CHECK-LABEL: func.func @absorb_quantize_producer_collapse(
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]: tensor<2x3x4xf32>
//       CHECK:   %[[QUANTIZED:.+]] = iree_linalg_ext.quantize_affine
//  CHECK-SAME:     ins(%[[INPUT]]
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[QUANTIZED]]
//       CHECK:   return %[[COLLAPSED]]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#row2 = affine_map<(d0, d1) -> (d0)>

// Only a collapse_shape on the quantize's value operand is folded. Folding one
// that produces the scale would add an expand_shape on the real-valued input
// rather than remove the collapse_shape.
func.func @decline_quantize_scale_collapse(%input: tensor<6x4xf32>,
    %scale: tensor<2x3xf32>) -> tensor<6x4xi8> {
  %collapsed = tensor.collapse_shape %scale [[0, 1]]
      : tensor<2x3xf32> into tensor<6xf32>
  %init = tensor.empty() : tensor<6x4xi8>
  %quantized = iree_linalg_ext.quantize_affine
      <indexing_maps = [#id2, #row2, #id2],
       quant_min = -128, quant_max = 127>
      ins(%input, %collapsed : tensor<6x4xf32>, tensor<6xf32>)
      outs(%init : tensor<6x4xi8>) -> tensor<6x4xi8>
  return %quantized : tensor<6x4xi8>
}
// CHECK-LABEL: func.func @decline_quantize_scale_collapse(
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]: tensor<6x4xf32>
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     ins(%[[INPUT]], %[[COLLAPSED]] :

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// An expand_shape consuming a dequantize moves onto the quantized side, so the
// consumers of the expand_shape read the dequantize directly.
func.func @absorb_consumer_expand(%aq: tensor<3x6x6xi8>, %sa: f32, %za: i64) -> tensor<1x3x6x6xf32> {
  %init = tensor.empty() : tensor<3x6x6xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, #scalar3, #id3]>
      ins(%aq, %sa, %za : tensor<3x6x6xi8>, f32, i64)
      outs(%init : tensor<3x6x6xf32>) -> tensor<3x6x6xf32>
  %expanded = tensor.expand_shape %a [[0, 1], [2], [3]] output_shape [1, 3, 6, 6]
      : tensor<3x6x6xf32> into tensor<1x3x6x6xf32>
  return %expanded : tensor<1x3x6x6xf32>
}
// CHECK-LABEL: func.func @absorb_consumer_expand(
//  CHECK-SAME:     %[[AQ:[a-zA-Z0-9_]+]]: tensor<3x6x6xi8>
//       CHECK:   %[[EXPANDED:.+]] = tensor.expand_shape %[[AQ]]
//  CHECK-SAME:     tensor<3x6x6xi8> into tensor<1x3x6x6xi8>
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[EXPANDED]]
//       CHECK:   return %[[DEQ]]

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// An expand_shape is not absorbed when the dequantize has another consumer.
// Expanding the dequantize would put a collapse_shape on that consumer's path
// instead of removing the expand_shape.
func.func @decline_expand_with_multiple_consumers(%aq: tensor<3x6x6xi8>, %sa: f32, %za: i64)
    -> (tensor<1x3x6x6xf32>, tensor<3x6x6xf32>) {
  %init = tensor.empty() : tensor<3x6x6xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, #scalar3, #id3]>
      ins(%aq, %sa, %za : tensor<3x6x6xi8>, f32, i64)
      outs(%init : tensor<3x6x6xf32>) -> tensor<3x6x6xf32>
  %expanded = tensor.expand_shape %a [[0, 1], [2], [3]] output_shape [1, 3, 6, 6]
      : tensor<3x6x6xf32> into tensor<1x3x6x6xf32>
  return %expanded, %a : tensor<1x3x6x6xf32>, tensor<3x6x6xf32>
}
// CHECK-LABEL: func.func @decline_expand_with_multiple_consumers(
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     outs(%{{.+}} : tensor<3x6x6xf32>) -> tensor<3x6x6xf32>
//       CHECK:   %[[EXPANDED:.+]] = tensor.expand_shape %[[DEQ]]
//       CHECK:   return %[[EXPANDED]], %[[DEQ]]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// Padding a dequantized value with zero is the same as padding the quantized
// value with the zero point, because the zero point is the quantized
// representation of 0.0. Bubbling the pad above the dequantize pads i8 instead
// of f32 data and makes the dequantize the direct producer of the pad's
// consumer.
func.func @bubble_pad_through_asymmetric_dequantize(%aq: tensor<4x4xi8>, %sa: f32, %za: i64)
    -> tensor<6x6xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #scalar2, #scalar2, #id2]>
      ins(%aq, %sa, %za : tensor<4x4xi8>, f32, i64)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[1, 1] high[1, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<6x6xf32>
  return %padded : tensor<6x6xf32>
}
// CHECK-LABEL: func.func @bubble_pad_through_asymmetric_dequantize(
//  CHECK-SAME:     %[[AQ:[a-zA-Z0-9_]+]]: tensor<4x4xi8>
//  CHECK-SAME:     %[[ZA:[a-zA-Z0-9_]+]]: i64
// The quantized side is padded with the zero point, truncated to the storage type.
//       CHECK:   %[[ZP:.+]] = arith.trunci %[[ZA]] : i64 to i8
//       CHECK:   %[[PADDED:.+]] = tensor.pad %[[AQ]] low[1, 1] high[1, 1]
//       CHECK:     tensor.yield %[[ZP]] : i8
//       CHECK:   } : tensor<4x4xi8> to tensor<6x6xi8>
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[PADDED]]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// A pad bubbles through a dequantize that has other users: the pad reads a new
// dequantize of the padded quantized value, and the other users keep the
// original dequantize.
func.func @bubble_pad_through_multi_use_dequantize(%aq: tensor<4x4xi8>, %sa: f32, %za: i64)
    -> (tensor<6x6xf32>, tensor<4x4xf32>) {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #scalar2, #scalar2, #id2]>
      ins(%aq, %sa, %za : tensor<4x4xi8>, f32, i64)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[1, 1] high[1, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<6x6xf32>
  return %padded, %a : tensor<6x6xf32>, tensor<4x4xf32>
}
// CHECK-LABEL: func.func @bubble_pad_through_multi_use_dequantize(
//  CHECK-SAME:     %[[AQ:[a-zA-Z0-9_]+]]: tensor<4x4xi8>
//   CHECK-DAG:   %[[UNPADDED:.+]] = iree_linalg_ext.dequantize_affine <{{.*}}> ins(%[[AQ]],
//   CHECK-DAG:   %[[PADDED_Q:.+]] = tensor.pad %[[AQ]] low[1, 1] high[1, 1]
//   CHECK-DAG:   %[[PADDED:.+]] = iree_linalg_ext.dequantize_affine <{{.*}}> ins(%[[PADDED_Q]],
//       CHECK:   return %[[PADDED]], %[[UNPADDED]]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// A per-tensor zero point may also be a 0-d tensor. Its single element pads
// the quantized side.
func.func @bubble_pad_through_0d_zero_point_dequantize(%aq: tensor<4x4xi8>,
    %sa: tensor<f32>, %za: tensor<i8>) -> tensor<6x6xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #scalar2, #scalar2, #id2]>
      ins(%aq, %sa, %za : tensor<4x4xi8>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[1, 1] high[1, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<6x6xf32>
  return %padded : tensor<6x6xf32>
}
// CHECK-LABEL: func.func @bubble_pad_through_0d_zero_point_dequantize(
//  CHECK-SAME:     %[[AQ:[a-zA-Z0-9_]+]]: tensor<4x4xi8>
//  CHECK-SAME:     %[[SA:[a-zA-Z0-9_]+]]: tensor<f32>
//  CHECK-SAME:     %[[ZA:[a-zA-Z0-9_]+]]: tensor<i8>
//       CHECK:   %[[ZP:.+]] = tensor.extract %[[ZA]][] : tensor<i8>
//       CHECK:   %[[PADDED:.+]] = tensor.pad %[[AQ]] low[1, 1] high[1, 1]
//       CHECK:     tensor.yield %[[ZP]] : i8
//       CHECK:   } : tensor<4x4xi8> to tensor<6x6xi8>
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[PADDED]], %[[SA]], %[[ZA]] :
//  CHECK-SAME:     -> tensor<6x6xf32>

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// A pad may have a static result type for a dynamic source; the quantized pad
// keeps that static result type.
func.func @bubble_pad_keeps_static_result_type(%aq: tensor<?x4xi8>, %sa: f32, %za: i8)
    -> tensor<6x6xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %aq, %c0 : tensor<?x4xi8>
  %init = tensor.empty(%dim) : tensor<?x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #scalar2, #scalar2, #id2]>
      ins(%aq, %sa, %za : tensor<?x4xi8>, f32, i8)
      outs(%init : tensor<?x4xf32>) -> tensor<?x4xf32>
  %padded = tensor.pad %a low[1, 1] high[1, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<?x4xf32> to tensor<6x6xf32>
  return %padded : tensor<6x6xf32>
}
// CHECK-LABEL: func.func @bubble_pad_keeps_static_result_type(
//  CHECK-SAME:     %[[AQ:[a-zA-Z0-9_]+]]: tensor<?x4xi8>
//       CHECK:   %[[PADDED:.+]] = tensor.pad %[[AQ]] low[1, 1] high[1, 1]
//       CHECK:   } : tensor<?x4xi8> to tensor<6x6xi8>
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[PADDED]]
//  CHECK-SAME:     -> tensor<6x6xf32>

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#row2 = affine_map<(d0, d1) -> (d0)>

// A symmetric dequantize has an implicit zero point of zero, so the quantized
// side is padded with a zero of the storage type.
func.func @bubble_pad_through_symmetric_dequantize(%aq: tensor<4x4xi8>, %sa: tensor<4xf32>)
    -> tensor<4x6xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #row2, #id2]>
      ins(%aq, %sa : tensor<4x4xi8>, tensor<4xf32>)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[0, 1] high[0, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<4x6xf32>
  return %padded : tensor<4x6xf32>
}
// CHECK-LABEL: func.func @bubble_pad_through_symmetric_dequantize(
//  CHECK-SAME:     %[[AQ:[a-zA-Z0-9_]+]]: tensor<4x4xi8>
//   CHECK-DAG:   %[[ZERO:.+]] = arith.constant 0 : i8
//       CHECK:   %[[PADDED:.+]] = tensor.pad %[[AQ]] low[0, 1] high[0, 1]
//       CHECK:     tensor.yield %[[ZERO]] : i8
//       CHECK:   } : tensor<4x4xi8> to tensor<4x6xi8>
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[PADDED]]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#row2 = affine_map<(d0, d1) -> (d0)>

// The padded dimension indexes the scale, so the padded rows have no scale to
// read and the pad cannot move above the dequantize.
func.func @decline_pad_along_quantized_axis(%aq: tensor<4x4xi8>, %sa: tensor<4xf32>)
    -> tensor<6x4xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #row2, #id2]>
      ins(%aq, %sa : tensor<4x4xi8>, tensor<4xf32>)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[1, 0] high[1, 0] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<6x4xf32>
  return %padded : tensor<6x4xf32>
}
// CHECK-LABEL: func.func @decline_pad_along_quantized_axis(
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//       CHECK:   tensor.pad %[[DEQ]] low[1, 0] high[1, 0]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// A per-channel zero point cannot pad the quantized side: the quantized pad
// would have to read the zero point from its body using the channel index, and
// tensor.pad tiling only supports a padding value defined outside the pad.
func.func @decline_pad_with_per_channel_zero_point(%aq: tensor<4x4xi8>, %sa: tensor<4xf32>,
    %za: tensor<4xi8>) -> tensor<4x6xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, #id2]>
      ins(%aq, %sa, %za : tensor<4x4xi8>, tensor<4xf32>, tensor<4xi8>)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[0, 1] high[0, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<4x6xf32>
  return %padded : tensor<4x6xf32>
}
// CHECK-LABEL: func.func @decline_pad_with_per_channel_zero_point(
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//       CHECK:   tensor.pad %[[DEQ]] low[0, 1] high[0, 1]

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// A pad on storage that is not byte-aligned, such as i4, can move values off
// byte boundaries, so the pad stays on the real-valued side.
func.func @decline_pad_sub_byte_storage(%aq: tensor<4x4xi4>, %sa: f32)
    -> tensor<4x6xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %init = tensor.empty() : tensor<4x4xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id2, #scalar2, #id2]>
      ins(%aq, %sa : tensor<4x4xi4>, f32)
      outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %padded = tensor.pad %a low[0, 1] high[0, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<4x4xf32> to tensor<4x6xf32>
  return %padded : tensor<4x6xf32>
}
// CHECK-LABEL: func.func @decline_pad_sub_byte_storage(
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//       CHECK:   tensor.pad %[[DEQ]] low[0, 1] high[0, 1]

// -----

// Output dimension zero corresponds to quantized input dimension one, so the
// pad on output dimension zero becomes a pad on input dimension one. The
// per-channel scale varies along the other dimension and stays unchanged.
func.func @pad_permuted_output(%q: tensor<2x3xi8>, %scale: tensor<2xf32>,
    %zp: i8) -> tensor<5x2xf32> {
  %init = tensor.empty() : tensor<3x2xf32>
  %d = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d1, d0)>]>
      ins(%q, %scale, %zp : tensor<2x3xi8>, tensor<2xf32>, i8)
      outs(%init : tensor<3x2xf32>) -> tensor<3x2xf32>
  %zero = arith.constant 0.0 : f32
  %p = tensor.pad %d low[1, 0] high[1, 0] {
  ^bb0(%i: index, %j: index):
    tensor.yield %zero : f32
  } : tensor<3x2xf32> to tensor<5x2xf32>
  return %p : tensor<5x2xf32>
}
// CHECK-LABEL: func.func @pad_permuted_output(
//  CHECK-SAME:     %[[Q:[a-zA-Z0-9_]+]]: tensor<2x3xi8>
//       CHECK:   %[[PADDED:.+]] = tensor.pad %[[Q]] low[0, 1] high[0, 1]
//       CHECK:     tensor<2x3xi8> to tensor<2x5xi8>
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[PADDED]]
//  CHECK-SAME:     outs(%{{.+}} : tensor<5x2xf32>) -> tensor<5x2xf32>

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#win = affine_map<(d0, d1, d2, d3, d4) -> (d3, d4)>
#out = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// A max pooling with stride 2 over (channel, height, width).
#pool = {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 * 2 + d3, d2 * 2 + d4)>, #win, #out],
         iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
// The same pooling with stride 1, which keeps the size of an image padded by 1.
#same_pool = {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 + d3, d2 + d4)>, #win, #out],
              iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}

// The pooling and its pad run on the quantized values, and the result is
// dequantized. The -inf pad and init become the storage minimum, and each pad
// amount keeps its side.
func.func @sink_dequantize_through_padded_max_pool(%q: tensor<4x8x8xi8>, %init: tensor<4x8x8xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>) -> tensor<4x4x4xf32> {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, #id3], quant_min = 0, quant_max = 255, input_unsigned>
      ins(%q, %scale : tensor<4x8x8xi8>, f32) outs(%init : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %padded = tensor.pad %dq low[0, 1, 0] high[0, 1, 2] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %pool = linalg.generic #pool
      ins(%padded, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %pool : tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @sink_dequantize_through_padded_max_pool(
//  CHECK-SAME:     %[[Q:[a-zA-Z0-9_]+]]: tensor<4x8x8xi8>
//  CHECK-SAME:     %[[EMPTY:[a-zA-Z0-9_]+]]: tensor<4x4x4xf32>
//   CHECK-DAG:   %[[SCALE:.+]] = arith.constant 2.500000e-01 : f32
//   CHECK-DAG:   %[[QMIN:.+]] = arith.constant 0 : i8
//       CHECK:   %[[PADDED:.+]] = tensor.pad %[[Q]] low[0, 1, 0] high[0, 1, 2]
//       CHECK:     tensor.yield %[[QMIN]] : i8
//       CHECK:   %[[FILL:.+]] = linalg.fill ins(%[[QMIN]] : i8)
//       CHECK:   %[[POOL:.+]] = linalg.generic
//  CHECK-SAME:     ins(%[[PADDED]], %{{.+}} : tensor<4x10x10xi8>, tensor<3x3xf32>) outs(%[[FILL]] :
//       CHECK:     arith.maxui
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     input_unsigned
//  CHECK-SAME:     ins(%[[POOL]], %[[SCALE]] : tensor<4x4x4xi8>, f32) outs(%[[EMPTY]] :

// Signed storage takes a signed max and the signed storage minimum, also with
// a narrower declared quant_min. Per-channel parameters index the channel,
// which the pooling keeps. The lowest finite init and maxnumf are accepted
// like -inf and maximumf.
func.func @sink_dequantize_through_per_channel_max_pool(%q: tensor<4x9x9xi8>, %zp: tensor<4xi8>,
    %init: tensor<4x9x9xf32>, %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>) -> tensor<4x4x4xf32> {
  %scale = arith.constant dense<[5.000000e-01, 2.500000e-01, 1.000000e+00, 2.000000e+00]> : tensor<4xf32>
  %lowest = arith.constant -3.40282347E+38 : f32
  %dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0)>, #id3],
       quant_min = -127, quant_max = 127>
      ins(%q, %scale, %zp : tensor<4x9x9xi8>, tensor<4xf32>, tensor<4xi8>)
      outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%lowest : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %pool = linalg.generic #pool
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maxnumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %pool : tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @sink_dequantize_through_per_channel_max_pool(
//  CHECK-SAME:     %[[Q:[a-zA-Z0-9_]+]]: tensor<4x9x9xi8>
//  CHECK-SAME:     %[[ZP:[a-zA-Z0-9_]+]]: tensor<4xi8>
//   CHECK-DAG:   %[[SCALE:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
//   CHECK-DAG:   %[[QMIN:.+]] = arith.constant -128 : i8
//       CHECK:   %[[FILL:.+]] = linalg.fill ins(%[[QMIN]] : i8)
//       CHECK:   %[[POOL:.+]] = linalg.generic
//  CHECK-SAME:     ins(%[[Q]], %{{.+}} : tensor<4x9x9xi8>, tensor<3x3xf32>) outs(%[[FILL]] :
//       CHECK:     arith.maxsi
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     quant_min = -127, quant_max = 127
//  CHECK-SAME:     ins(%[[POOL]], %[[SCALE]], %[[ZP]] :

// A pooling is matched through its pad, so in a chain each pooling is only
// rewritten one iteration after the one that feeds its pad. Ten of them are
// still rewritten, and only the last result is dequantized. The pad of signed
// storage is its minimum.
func.func @sink_dequantize_through_chained_padded_max_pools(%q: tensor<4x8x8xi8>, %init: tensor<4x8x8xf32>,
    %window: tensor<3x3xf32>) -> tensor<4x8x8xf32> {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x8x8xi8>, f32) outs(%init : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%init : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %padded0 = tensor.pad %dq low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool0 = linalg.generic #same_pool
      ins(%padded0, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded1 = tensor.pad %pool0 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool1 = linalg.generic #same_pool
      ins(%padded1, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded2 = tensor.pad %pool1 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool2 = linalg.generic #same_pool
      ins(%padded2, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded3 = tensor.pad %pool2 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool3 = linalg.generic #same_pool
      ins(%padded3, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded4 = tensor.pad %pool3 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool4 = linalg.generic #same_pool
      ins(%padded4, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded5 = tensor.pad %pool4 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool5 = linalg.generic #same_pool
      ins(%padded5, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded6 = tensor.pad %pool5 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool6 = linalg.generic #same_pool
      ins(%padded6, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded7 = tensor.pad %pool6 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool7 = linalg.generic #same_pool
      ins(%padded7, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded8 = tensor.pad %pool7 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool8 = linalg.generic #same_pool
      ins(%padded8, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  %padded9 = tensor.pad %pool8 low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %pool9 = linalg.generic #same_pool
      ins(%padded9, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x8x8xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x8x8xf32>
  return %pool9 : tensor<4x8x8xf32>
}
// CHECK-LABEL: func.func @sink_dequantize_through_chained_padded_max_pools(
//       CHECK:   %[[QMIN:.+]] = arith.constant -128 : i8
//   CHECK-NOT:   iree_linalg_ext.dequantize_affine
//       CHECK:     tensor.yield %[[QMIN]] : i8
// CHECK-COUNT-10:   arith.maxsi
//       CHECK:   %[[DQ:.+]] = iree_linalg_ext.dequantize_affine
//       CHECK:   return %[[DQ]]

// Each pooling below changes one thing in the valid pooling of a dequantized
// image above, and stays real-valued.

// An image access with a constant offset is not a pooling window.
func.func @decline_max_with_shifted_access(%q: tensor<4x10xi8>, %init: tensor<4x10xf32>,
    %other: tensor<4x9xf32>, %empty: tensor<4x9xf32>) -> tensor<4x9xf32> {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%q, %scale : tensor<4x10xi8>, f32) outs(%init : tensor<4x10xf32>) -> tensor<4x10xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x9xf32>) -> tensor<4x9xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1 + 1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%dq, %other : tensor<4x10xf32>, tensor<4x9xf32>) outs(%fill : tensor<4x9xf32>) {
  ^bb0(%in: f32, %o: f32, %acc: f32):
    %m = arith.maximumf %acc, %in : f32
    linalg.yield %m : f32
  } -> tensor<4x9xf32>
  return %max : tensor<4x9xf32>
}
// CHECK-LABEL: func.func @decline_max_with_shifted_access(
//   CHECK-NOT:   arith.max{{u|s}}i
//       CHECK:   arith.maximumf

// A third operand is not part of a pooling.
func.func @decline_max_pool_with_extra_operand(%q: tensor<4x9x9xi8>, %init: tensor<4x9x9xf32>,
    %window: tensor<3x3xf32>, %extra: tensor<4x4x4xf32>, %empty: tensor<4x4x4xf32>) -> tensor<4x4x4xf32> {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %pool = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 * 2 + d3, d2 * 2 + d4)>, #win, #out, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%dq, %window, %extra : tensor<4x9x9xf32>, tensor<3x3xf32>, tensor<4x4x4xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %e: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %pool : tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_extra_operand(
//   CHECK-NOT:   arith.max{{u|s}}i
//       CHECK:   arith.maximumf

// The combiner must be a max, and of the image itself rather than a function
// of it.
func.func @decline_pool_with_other_body(%q: tensor<4x9x9xi8>, %init: tensor<4x9x9xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>) -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %two = arith.constant 2.000000e+00 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %scaled_pool = linalg.generic #pool
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %scaled = arith.mulf %in, %two : f32
    %max = arith.maximumf %acc, %scaled : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %min_pool = linalg.generic #pool
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %min = arith.minimumf %acc, %in : f32
    linalg.yield %min : f32
  } -> tensor<4x4x4xf32>
  return %scaled_pool, %min_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_pool_with_other_body(
//   CHECK-NOT:   arith.max{{u|s}}i
//       CHECK:   arith.maximumf
//       CHECK:   arith.minimumf

// A pooling that also reduces the channels has a result of lower rank than the
// image, so the dequantize cannot move to the result with its maps.
func.func @decline_max_pool_across_channels(%q: tensor<4x9x9xi8>, %init: tensor<4x9x9xf32>,
    %window: tensor<4x3x3xf32>, %empty: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4xf32>) -> tensor<4x4xf32>
  %pool = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d4, d0 * 2 + d2, d1 * 2 + d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d4, d2, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<4x3x3xf32>) outs(%fill : tensor<4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4xf32>
  return %pool : tensor<4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_across_channels(
//   CHECK-NOT:   arith.max{{u|s}}i
//       CHECK:   arith.maximumf

// A window of unknown or zero extent may be empty, which yields the -inf init.
func.func @decline_max_pool_with_empty_window(%q: tensor<4x9x9xi8>, %init: tensor<4x9x9xf32>,
    %dyn_window: tensor<?x3xf32>, %zero_window: tensor<3x0xf32>, %empty: tensor<4x4x4xf32>)
    -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %dyn_pool = linalg.generic #pool
      ins(%dq, %dyn_window : tensor<4x9x9xf32>, tensor<?x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %zero_pool = linalg.generic #pool
      ins(%dq, %zero_window : tensor<4x9x9xf32>, tensor<3x0xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %dyn_pool, %zero_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_empty_window(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-2:   arith.maximumf

// An init other than a filled max identity, such as the largest finite value
// or earlier maxima, takes part in every maximum.
func.func @decline_max_pool_with_other_init(%q: tensor<4x9x9xi8>, %init: tensor<4x9x9xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>, %maxima: tensor<4x4x4xf32>)
    -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %largest = arith.constant 3.40282347E+38 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%largest : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %largest_pool = linalg.generic #pool
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %running_pool = linalg.generic #pool
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%maxima : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %largest_pool, %running_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_other_init(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-2:   arith.maximumf

// A pad above the smallest dequantized value can be a window's maximum, also
// when it is negative like the max identities. A zero pad would first move
// above the dequantize, so this uses -1.0. A pad value that is not a constant
// is unknown.
func.func @decline_max_pool_with_nonzero_pad(%q: tensor<4x8x8xi8>, %init: tensor<4x8x8xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>) -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %negative_one = arith.constant -1.000000e+00 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x8x8xi8>, f32) outs(%init : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %padded = tensor.pad %dq low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %negative_one : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %index_padded = tensor.pad %dq low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    %channel = arith.index_cast %i : index to i32
    %value = arith.sitofp %channel : i32 to f32
    tensor.yield %value : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %pool = linalg.generic #pool
      ins(%padded, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %index_pool = linalg.generic #pool
      ins(%index_padded, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %pool, %index_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_nonzero_pad(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-2:   arith.maximumf

// A padded dimension needs a window without dilation, so that the pad amounts
// bound the padding each window covers. The channel has no window at all, and
// a height read through the sum of two result loops has one position per
// result instead of a window.
func.func @decline_max_pool_with_padding_outside_unit_windows(%q: tensor<4x8x8xi8>, %init: tensor<4x8x8xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x3x3xf32>, %channel_empty: tensor<6x4x4xf32>)
    -> (tensor<4x3x3xf32>, tensor<6x4x4xf32>, tensor<4x3x3xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3], input_unsigned>
      ins(%q, %scale : tensor<4x8x8xi8>, f32) outs(%init : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %padded = tensor.pad %dq low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x10xf32>
  %channel_padded = tensor.pad %dq low[1, 1, 1] high[1, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<6x10x10xf32>
  %height_padded = tensor.pad %dq low[0, 1, 0] high[0, 1, 0] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x10x8xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x3x3xf32>) -> tensor<4x3x3xf32>
  %channel_fill = linalg.fill ins(%ninf : f32) outs(%channel_empty : tensor<6x4x4xf32>) -> tensor<6x4x4xf32>
  %dilated_pool = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 * 2 + d3 * 2, d2 * 2 + d4 * 2)>, #win, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%padded, %window : tensor<4x10x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x3x3xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x3x3xf32>
  %channel_pool = linalg.generic #pool
      ins(%channel_padded, %window : tensor<6x10x10xf32>, tensor<3x3xf32>) outs(%channel_fill : tensor<6x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<6x4x4xf32>
  %result_sum_pool = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 + d2, d3 + d4)>, #win, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%height_padded, %window : tensor<4x10x8xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x3x3xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x3x3xf32>
  return %dilated_pool, %channel_pool, %result_sum_pool : tensor<4x3x3xf32>, tensor<6x4x4xf32>, tensor<4x3x3xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_padding_outside_unit_windows(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-3:   arith.maximumf

// A pad as wide as the window, on either side, leaves a window with only
// padding, whose -inf maximum the quantized pooling cannot represent.
func.func @decline_max_pool_with_window_of_padding(%q: tensor<4x6x6xi8>, %init: tensor<4x6x6xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>) -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3], input_unsigned>
      ins(%q, %scale : tensor<4x6x6xi8>, f32) outs(%init : tensor<4x6x6xf32>) -> tensor<4x6x6xf32>
  %low_padded = tensor.pad %dq low[0, 3, 3] high[0, 0, 0] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x6x6xf32> to tensor<4x9x9xf32>
  %high_padded = tensor.pad %dq low[0, 0, 0] high[0, 3, 3] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x6x6xf32> to tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %low_pool = linalg.generic #pool
      ins(%low_padded, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %high_pool = linalg.generic #pool
      ins(%high_padded, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %low_pool, %high_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_window_of_padding(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-2:   arith.maximumf

// An unknown pad amount, or a source of unknown or zero size, does not bound
// the padding a window covers.
func.func @decline_max_pool_with_unbounded_padding(%q: tensor<4x8x8xi8>, %init: tensor<4x8x8xf32>,
    %low: index, %dyn_q: tensor<4x?x8xi8>, %dyn_init: tensor<4x?x8xf32>, %zero_q: tensor<4x0x8xi8>,
    %zero_init: tensor<4x0x8xf32>, %window: tensor<3x3xf32>, %empty: tensor<4x?x4xf32>,
    %one_empty: tensor<4x1x4xf32>) -> (tensor<4x?x4xf32>, tensor<4x?x4xf32>, tensor<4x1x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x8x8xi8>, f32) outs(%init : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %dyn_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%dyn_q, %scale : tensor<4x?x8xi8>, f32) outs(%dyn_init : tensor<4x?x8xf32>) -> tensor<4x?x8xf32>
  %zero_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%zero_q, %scale : tensor<4x0x8xi8>, f32) outs(%zero_init : tensor<4x0x8xf32>) -> tensor<4x0x8xf32>
  %amount_padded = tensor.pad %dq low[0, %low, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x8x8xf32> to tensor<4x?x10xf32>
  %dyn_padded = tensor.pad %dyn_dq low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x?x8xf32> to tensor<4x?x10xf32>
  %zero_padded = tensor.pad %zero_dq low[0, 2, 1] high[0, 2, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<4x0x8xf32> to tensor<4x4x10xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x?x4xf32>) -> tensor<4x?x4xf32>
  %one_fill = linalg.fill ins(%ninf : f32) outs(%one_empty : tensor<4x1x4xf32>) -> tensor<4x1x4xf32>
  %amount_pool = linalg.generic #pool
      ins(%amount_padded, %window : tensor<4x?x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x?x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x?x4xf32>
  %dyn_pool = linalg.generic #pool
      ins(%dyn_padded, %window : tensor<4x?x10xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x?x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x?x4xf32>
  %zero_pool = linalg.generic #pool
      ins(%zero_padded, %window : tensor<4x4x10xf32>, tensor<3x3xf32>) outs(%one_fill : tensor<4x1x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x1x4xf32>
  return %amount_pool, %dyn_pool, %zero_pool : tensor<4x?x4xf32>, tensor<4x?x4xf32>, tensor<4x1x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_unbounded_padding(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-3:   arith.maximumf

// An image that is not dequantized stays as it is. The max identity check must
// not assert on float types without infinity, such as f4E2M1FN, or without a
// sign, such as f8E8M0FNU.
func.func @decline_max_pool_of_real_value(%dq: tensor<4x9x9xf32>, %f4: tensor<4x9x9xf4E2M1FN>,
    %e8m0: tensor<4x9x9xf8E8M0FNU>, %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>,
    %f4_empty: tensor<4x4x4xf4E2M1FN>, %e8m0_empty: tensor<4x4x4xf8E8M0FNU>)
    -> (tensor<4x4x4xf32>, tensor<4x4x4xf4E2M1FN>, tensor<4x4x4xf8E8M0FNU>) {
  %ninf = arith.constant 0xFF800000 : f32
  %f4_lowest = arith.constant -6.000000e+00 : f4E2M1FN
  %e8m0_one = arith.constant 1.000000e+00 : f8E8M0FNU
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %f4_fill = linalg.fill ins(%f4_lowest : f4E2M1FN) outs(%f4_empty : tensor<4x4x4xf4E2M1FN>) -> tensor<4x4x4xf4E2M1FN>
  %e8m0_fill = linalg.fill ins(%e8m0_one : f8E8M0FNU) outs(%e8m0_empty : tensor<4x4x4xf8E8M0FNU>) -> tensor<4x4x4xf8E8M0FNU>
  %pool = linalg.generic #pool
      ins(%dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %f4_pool = linalg.generic #pool
      ins(%f4, %window : tensor<4x9x9xf4E2M1FN>, tensor<3x3xf32>) outs(%f4_fill : tensor<4x4x4xf4E2M1FN>) {
  ^bb0(%in: f4E2M1FN, %w: f32, %acc: f4E2M1FN):
    %max = arith.maximumf %acc, %in : f4E2M1FN
    linalg.yield %max : f4E2M1FN
  } -> tensor<4x4x4xf4E2M1FN>
  %e8m0_pool = linalg.generic #pool
      ins(%e8m0, %window : tensor<4x9x9xf8E8M0FNU>, tensor<3x3xf32>) outs(%e8m0_fill : tensor<4x4x4xf8E8M0FNU>) {
  ^bb0(%in: f8E8M0FNU, %w: f32, %acc: f8E8M0FNU):
    %max = arith.maximumf %acc, %in : f8E8M0FNU
    linalg.yield %max : f8E8M0FNU
  } -> tensor<4x4x4xf8E8M0FNU>
  return %pool, %f4_pool, %e8m0_pool : tensor<4x4x4xf32>, tensor<4x4x4xf4E2M1FN>, tensor<4x4x4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @decline_max_pool_of_real_value(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-3:   arith.maximumf

// Pooling sub-byte storage would read values off byte boundaries, an i24 pad
// has no splat, and the storage range that provides the pad and init value
// ends below 32 bits.
func.func @decline_max_pool_unsupported_storage(%q4: tensor<4x9x9xi4>, %q24: tensor<4x9x9xi24>,
    %q32: tensor<4x9x9xi32>, %init: tensor<4x9x9xf32>, %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>)
    -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %dq4 = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q4, %scale : tensor<4x9x9xi4>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %dq24 = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q24, %scale : tensor<4x9x9xi24>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %dq32 = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q32, %scale : tensor<4x9x9xi32>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %pool4 = linalg.generic #pool
      ins(%dq4, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %pool24 = linalg.generic #pool
      ins(%dq24, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %pool32 = linalg.generic #pool
      ins(%dq32, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %pool4, %pool24, %pool32 : tensor<4x4x4xf32>, tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_unsupported_storage(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-3:   arith.maximumf

// A dequantize that transposes its input would need the pooling to read the
// quantized image through the transposed map.
func.func @decline_max_pool_of_transposed_dequantize(%q: tensor<4x9x9xi8>, %init: tensor<4x9x9xf32>,
    %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>) -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %input_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %output_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, affine_map<(d0, d1, d2) -> (d0, d2, d1)>]>
      ins(%q, %scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %input_pool = linalg.generic #pool
      ins(%input_dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %output_pool = linalg.generic #pool
      ins(%output_dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %input_pool, %output_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_of_transposed_dequantize(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-2:   arith.maximumf

// A negative scale, even -0.0 and for a single channel, reverses the order of
// the dequantized values, and a runtime scale, as from dynamic quantization,
// has an unknown sign.
func.func @decline_max_pool_with_unsupported_scale(%q: tensor<4x9x9xi8>, %runtime_scale: f32,
    %init: tensor<4x9x9xf32>, %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>)
    -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>) {
  %negative_scale = arith.constant dense<[2.500000e-01, -0.000000e+00, 1.000000e+00, 2.000000e+00]> : tensor<4xf32>
  %ninf = arith.constant 0xFF800000 : f32
  %negative_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, affine_map<(d0, d1, d2) -> (d0)>, #id3]>
      ins(%q, %negative_scale : tensor<4x9x9xi8>, tensor<4xf32>) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %runtime_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %runtime_scale : tensor<4x9x9xi8>, f32) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %negative_pool = linalg.generic #pool
      ins(%negative_dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %runtime_pool = linalg.generic #pool
      ins(%runtime_dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  return %negative_pool, %runtime_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_with_unsupported_scale(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-2:   arith.maximumf

// A dequantized value that overflows breaks the maximum. With an f32 scale of
// 512 on one channel, -128 dequantizes to -65536, which is finite in f32 and
// rounds to -inf in the f16 result, below its lowest finite init. So does -128
// with an unsigned zero point of 255 and an f16 scale of 200. An f8E4M3FNUZ
// scale has no infinity, so -128 times 4 overflows to NaN, which the f4E2M1FN
// result cannot represent.
func.func @decline_max_pool_with_overflowing_dequantize(%q: tensor<4x9x9xi8>, %f16_init: tensor<4x9x9xf16>,
    %f4_init: tensor<4x9x9xf4E2M1FN>, %window: tensor<3x3xf32>, %f16_empty: tensor<4x4x4xf16>,
    %f4_empty: tensor<4x4x4xf4E2M1FN>) -> (tensor<4x4x4xf16>, tensor<4x4x4xf16>, tensor<4x4x4xf4E2M1FN>) {
  %f32_scale = arith.constant dense<[5.000000e-01, 5.120000e+02, 1.000000e+00, 2.000000e+00]> : tensor<4xf32>
  %zp_scale = arith.constant 2.000000e+02 : f16
  %zp = arith.constant -1 : i8
  %f8_scale = arith.constant 4.000000e+00 : f8E4M3FNUZ
  %lowest = arith.constant -6.550400e+04 : f16
  %f4_lowest = arith.constant -6.000000e+00 : f4E2M1FN
  %f16_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, affine_map<(d0, d1, d2) -> (d0)>, #id3]>
      ins(%q, %f32_scale : tensor<4x9x9xi8>, tensor<4xf32>) outs(%f16_init : tensor<4x9x9xf16>) -> tensor<4x9x9xf16>
  %zp_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #scalar3, #id3], zp_unsigned>
      ins(%q, %zp_scale, %zp : tensor<4x9x9xi8>, f16, i8) outs(%f16_init : tensor<4x9x9xf16>) -> tensor<4x9x9xf16>
  %f8_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %f8_scale : tensor<4x9x9xi8>, f8E4M3FNUZ) outs(%f4_init : tensor<4x9x9xf4E2M1FN>) -> tensor<4x9x9xf4E2M1FN>
  %f16_fill = linalg.fill ins(%lowest : f16) outs(%f16_empty : tensor<4x4x4xf16>) -> tensor<4x4x4xf16>
  %f4_fill = linalg.fill ins(%f4_lowest : f4E2M1FN) outs(%f4_empty : tensor<4x4x4xf4E2M1FN>) -> tensor<4x4x4xf4E2M1FN>
  %f16_pool = linalg.generic #pool
      ins(%f16_dq, %window : tensor<4x9x9xf16>, tensor<3x3xf32>) outs(%f16_fill : tensor<4x4x4xf16>) {
  ^bb0(%in: f16, %w: f32, %acc: f16):
    %max = arith.maximumf %acc, %in : f16
    linalg.yield %max : f16
  } -> tensor<4x4x4xf16>
  %zp_pool = linalg.generic #pool
      ins(%zp_dq, %window : tensor<4x9x9xf16>, tensor<3x3xf32>) outs(%f16_fill : tensor<4x4x4xf16>) {
  ^bb0(%in: f16, %w: f32, %acc: f16):
    %max = arith.maximumf %acc, %in : f16
    linalg.yield %max : f16
  } -> tensor<4x4x4xf16>
  %f8_pool = linalg.generic #pool
      ins(%f8_dq, %window : tensor<4x9x9xf4E2M1FN>, tensor<3x3xf32>) outs(%f4_fill : tensor<4x4x4xf4E2M1FN>) {
  ^bb0(%in: f4E2M1FN, %w: f32, %acc: f4E2M1FN):
    %max = arith.maximumf %acc, %in : f4E2M1FN
    linalg.yield %max : f4E2M1FN
  } -> tensor<4x4x4xf4E2M1FN>
  return %f16_pool, %zp_pool, %f8_pool : tensor<4x4x4xf16>, tensor<4x4x4xf16>, tensor<4x4x4xf4E2M1FN>
}
// CHECK-LABEL: func.func @decline_max_pool_with_overflowing_dequantize(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-3:   arith.maximumf

// A scale or zero point that varies along a pooled dimension differs within a
// window. Per-channel scales verified against a dynamic channel extent do not
// fit a result with another static extent, which verifies while the pooling
// has a dynamic loop.
func.func @decline_max_pool_along_quantized_axis(%q: tensor<4x9x9xi8>, %zp: tensor<9xi8>,
    %init: tensor<4x9x9xf32>, %window: tensor<3x3xf32>, %empty: tensor<4x4x4xf32>,
    %dyn_q: tensor<?x9x9xi8>, %dyn_init: tensor<?x9x9xf32>, %narrow_empty: tensor<3x4x4xf32>)
    -> (tensor<4x4x4xf32>, tensor<4x4x4xf32>, tensor<3x4x4xf32>) {
  %scales = arith.constant dense<2.500000e-01> : tensor<9xf32>
  %channel_scales = arith.constant dense<2.500000e-01> : tensor<4xf32>
  %scale = arith.constant 2.500000e-01 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %scale_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, affine_map<(d0, d1, d2) -> (d1)>, #id3]>
      ins(%q, %scales : tensor<4x9x9xi8>, tensor<9xf32>) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %zp_dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, affine_map<(d0, d1, d2) -> (d1)>, #id3]>
      ins(%q, %scale, %zp : tensor<4x9x9xi8>, f32, tensor<9xi8>) outs(%init : tensor<4x9x9xf32>) -> tensor<4x9x9xf32>
  %channel_dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, affine_map<(d0, d1, d2) -> (d0)>, #id3]>
      ins(%dyn_q, %channel_scales : tensor<?x9x9xi8>, tensor<4xf32>) outs(%dyn_init : tensor<?x9x9xf32>) -> tensor<?x9x9xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
  %narrow_fill = linalg.fill ins(%ninf : f32) outs(%narrow_empty : tensor<3x4x4xf32>) -> tensor<3x4x4xf32>
  %scale_pool = linalg.generic #pool
      ins(%scale_dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %zp_pool = linalg.generic #pool
      ins(%zp_dq, %window : tensor<4x9x9xf32>, tensor<3x3xf32>) outs(%fill : tensor<4x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<4x4x4xf32>
  %channel_pool = linalg.generic #pool
      ins(%channel_dq, %window : tensor<?x9x9xf32>, tensor<3x3xf32>) outs(%narrow_fill : tensor<3x4x4xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<3x4x4xf32>
  return %scale_pool, %zp_pool, %channel_pool : tensor<4x4x4xf32>, tensor<4x4x4xf32>, tensor<3x4x4xf32>
}
// CHECK-LABEL: func.func @decline_max_pool_along_quantized_axis(
//   CHECK-NOT:   arith.max{{u|s}}i
// CHECK-COUNT-3:   arith.maximumf

// -----

// The control function admits a generic transpose of a dequantized value, so it
// is specialized and then fused into the dequantize in the same rewrite.
func.func @generic_transpose_after_dequantize(%q: tensor<2x3xi8>, %scale: f32)
    -> tensor<3x2xf32> {
  %init = tensor.empty() : tensor<2x3xf32>
  %d = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%q, %scale : tensor<2x3xi8>, f32)
      outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
  %transpose_init = tensor.empty() : tensor<3x2xf32>
  %t = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%d : tensor<2x3xf32>) outs(%transpose_init : tensor<3x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<3x2xf32>
  return %t : tensor<3x2xf32>
}
// CHECK-LABEL: func.func @generic_transpose_after_dequantize(
//   CHECK-NOT:   linalg.generic
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     -> tensor<3x2xf32>
//   CHECK-NOT:   linalg.generic
//   CHECK-NOT:   linalg.transpose
//       CHECK:   return %[[DEQ]]

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#block3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Blockwise operands as produced by the Torch frontend for a linear layer:
// both dequantize over (rows, blocks, block elements) and collapse the blocks
// back into K, and the weight is transposed. The transpose absorbs the weight
// collapse_shape and folds into the dequantize, then the matmul absorbs both
// collapse_shapes and iterates over (m, n, g, l), reading the dequantizes
// directly.
func.func @expand_matmul_over_collapsed_dequantizes(
    %aq: tensor<?x2x32xi8>, %sa: tensor<?x2xf32>, %za: tensor<?x2xi64>,
    %bq: tensor<8x2x32xi8>, %sb: tensor<8x2xf32>, %zb: tensor<8x2xi8>)
    -> tensor<?x8xf32> {
  %c0 = arith.constant 0 : index
  %m = tensor.dim %aq, %c0 : tensor<?x2x32xi8>
  %ainit = tensor.empty(%m) : tensor<?x2x32xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #block3, #block3, #id3],
       quant_min = -128, quant_max = 127>
      ins(%aq, %sa, %za : tensor<?x2x32xi8>, tensor<?x2xf32>, tensor<?x2xi64>)
      outs(%ainit : tensor<?x2x32xf32>) -> tensor<?x2x32xf32>
  %ac = tensor.collapse_shape %a [[0], [1, 2]]
      : tensor<?x2x32xf32> into tensor<?x64xf32>
  %binit = tensor.empty() : tensor<8x2x32xf32>
  %b = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #block3, #block3, #id3],
       quant_min = 0, quant_max = 255, input_unsigned, zp_unsigned>
      ins(%bq, %sb, %zb : tensor<8x2x32xi8>, tensor<8x2xf32>, tensor<8x2xi8>)
      outs(%binit : tensor<8x2x32xf32>) -> tensor<8x2x32xf32>
  %bc = tensor.collapse_shape %b [[0], [1, 2]]
      : tensor<8x2x32xf32> into tensor<8x64xf32>
  %tinit = tensor.empty() : tensor<64x8xf32>
  %bt = linalg.transpose ins(%bc : tensor<8x64xf32>)
      outs(%tinit : tensor<64x8xf32>) permutation = [1, 0]
  %cst = arith.constant 0.0 : f32
  %init = tensor.empty(%m) : tensor<?x8xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%init : tensor<?x8xf32>)
      -> tensor<?x8xf32>
  %c = linalg.matmul ins(%ac, %bt : tensor<?x64xf32>, tensor<64x8xf32>)
      outs(%fill : tensor<?x8xf32>) -> tensor<?x8xf32>
  return %c : tensor<?x8xf32>
}
//   CHECK-DAG: #[[$LHS:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
//   CHECK-DAG: #[[$RHS:.+]] = affine_map<(d0, d1, d2, d3) -> (d2, d3, d1)>
//   CHECK-DAG: #[[$OUT:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1)>
//   CHECK-DAG: #[[$TRANSPOSED:.+]] = affine_map<(d0, d1, d2) -> (d1, d2, d0)>
// CHECK-LABEL: func.func @expand_matmul_over_collapsed_dequantizes(
//   CHECK-NOT:   tensor.collapse_shape
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[A:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     -> tensor<?x2x32xf32>
//       CHECK:   %[[B:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     #[[$TRANSPOSED]]]
//  CHECK-SAME:     -> tensor<2x32x8xf32>
//       CHECK:   %[[C:.+]] = linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$LHS]], #[[$RHS]], #[[$OUT]]]
//  CHECK-SAME:     iterator_types = ["parallel", "parallel", "reduction", "reduction"]
//  CHECK-SAME:     ins(%[[A]], %[[B]] : tensor<?x2x32xf32>, tensor<2x32x8xf32>)
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   return %[[C]]

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// A transpose of a collapsed dequantize moves the collapse_shape after itself,
// so the transpose folds into the dequantize's output map.
func.func @transpose_absorbs_collapsed_dequantize(%q: tensor<8x2x32xi8>,
    %scale: f32) -> tensor<64x8xf32> {
  %init = tensor.empty() : tensor<8x2x32xf32>
  %d = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<8x2x32xi8>, f32)
      outs(%init : tensor<8x2x32xf32>) -> tensor<8x2x32xf32>
  %collapsed = tensor.collapse_shape %d [[0], [1, 2]]
      : tensor<8x2x32xf32> into tensor<8x64xf32>
  %tinit = tensor.empty() : tensor<64x8xf32>
  %t = linalg.transpose ins(%collapsed : tensor<8x64xf32>)
      outs(%tinit : tensor<64x8xf32>) permutation = [1, 0]
  return %t : tensor<64x8xf32>
}
// CHECK-LABEL: func.func @transpose_absorbs_collapsed_dequantize(
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     -> tensor<2x32x8xf32>
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[DEQ]] {{\[}}[0, 1], [2]]
//  CHECK-SAME:     tensor<2x32x8xf32> into tensor<64x8xf32>
//       CHECK:   return %[[COLLAPSED]]

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// Expanding the matmul would reshape the real-valued rhs without producing a
// contraction of dequantized operands, so the collapse_shape stays.
func.func @decline_expand_matmul_with_real_operand(%aq: tensor<4x2x32xi8>,
    %sa: f32, %b: tensor<64x8xf32>) -> tensor<4x8xf32> {
  %ainit = tensor.empty() : tensor<4x2x32xf32>
  %a = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%aq, %sa : tensor<4x2x32xi8>, f32)
      outs(%ainit : tensor<4x2x32xf32>) -> tensor<4x2x32xf32>
  %ac = tensor.collapse_shape %a [[0], [1, 2]]
      : tensor<4x2x32xf32> into tensor<4x64xf32>
  %cst = arith.constant 0.0 : f32
  %init = tensor.empty() : tensor<4x8xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%init : tensor<4x8xf32>)
      -> tensor<4x8xf32>
  %c = linalg.matmul ins(%ac, %b : tensor<4x64xf32>, tensor<64x8xf32>)
      outs(%fill : tensor<4x8xf32>) -> tensor<4x8xf32>
  return %c : tensor<4x8xf32>
}
// CHECK-LABEL: func.func @decline_expand_matmul_with_real_operand(
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape
//       CHECK:   linalg.matmul ins(%[[COLLAPSED]],

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>

// Only contractions and transposes absorb the collapse_shape; an elementwise
// consumer is left to the general reshape propagation.
func.func @decline_expand_elementwise_consumer(%q: tensor<4x2x32xi8>,
    %scale: f32) -> tensor<4x64xf32> {
  %init = tensor.empty() : tensor<4x2x32xf32>
  %d = iree_linalg_ext.dequantize_affine
      <indexing_maps = [#id3, #scalar3, #id3]>
      ins(%q, %scale : tensor<4x2x32xi8>, f32)
      outs(%init : tensor<4x2x32xf32>) -> tensor<4x2x32xf32>
  %collapsed = tensor.collapse_shape %d [[0], [1, 2]]
      : tensor<4x2x32xf32> into tensor<4x64xf32>
  %einit = tensor.empty() : tensor<4x64xf32>
  %e = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%collapsed : tensor<4x64xf32>) outs(%einit : tensor<4x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %neg = arith.negf %in : f32
      linalg.yield %neg : f32
    } -> tensor<4x64xf32>
  return %e : tensor<4x64xf32>
}
// CHECK-LABEL: func.func @decline_expand_elementwise_consumer(
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape
//       CHECK:   linalg.generic
//  CHECK-SAME:     ins(%[[COLLAPSED]] :
