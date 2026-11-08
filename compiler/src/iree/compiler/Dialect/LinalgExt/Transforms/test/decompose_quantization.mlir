// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-linalg-ext-decompose-aggregated-ops{filter-ops=iree_linalg_ext.quantize_affine,iree_linalg_ext.dequantize_affine}))" --split-input-file %s | FileCheck %s

func.func @dequantize_affine_per_channel(%input: tensor<128x64xi8>, %scale: tensor<128xf32>,
    %zp: tensor<128xi8>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xi8>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @dequantize_affine_per_channel(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[SCALE:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[ZP:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INIT:[a-zA-Z0-9_]+]]
//       CHECK:   linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$QPARAM]], #[[$QPARAM]], #[[$IDENTITY]]]
//  CHECK-SAME:     iterator_types = ["parallel", "parallel"]
//  CHECK-SAME:     ins(%[[INPUT]], %[[SCALE]], %[[ZP]] :
//  CHECK-SAME:     outs(%[[INIT]] :
//       CHECK:   ^bb0(%[[Q:.+]]: i8, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: f32):
// The zero point subtraction widens to i16 first: i8 - i8 needs 9 bits.
//       CHECK:     %[[EXTQ:.+]] = arith.extsi %[[Q]] : i8 to i16
//       CHECK:     %[[EXTZ:.+]] = arith.extsi %[[Z]] : i8 to i16
//       CHECK:     %[[SUB:.+]] = arith.subi %[[EXTQ]], %[[EXTZ]] : i16
//       CHECK:     %[[REAL:.+]] = arith.sitofp %[[SUB]] : i16 to f32
//       CHECK:     %[[MUL:.+]] = arith.mulf %[[REAL]], %[[S]] : f32
//       CHECK:     linalg.yield %[[MUL]]

// -----

// An unsigned storage value zero extends. The subtraction width comes from the
// storage type alone, so a zero point whose element type is wider is narrowed
// to it: its values lie on the storage type's grid whatever type they arrive in.
func.func @dequantize_affine_unsigned_input(%input: tensor<128x64xi8>, %scale: tensor<128xf32>,
    %zp: tensor<128xi32>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>], input_unsigned>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xi32>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// CHECK-LABEL: func.func @dequantize_affine_unsigned_input(
//       CHECK:   ^bb0(%[[Q:.+]]: i8, %[[S:.+]]: f32, %[[Z:.+]]: i32, %{{.+}}: f32):
//       CHECK:     %[[EXTQ:.+]] = arith.extui %[[Q]] : i8 to i16
//       CHECK:     %[[TRUNCZ:.+]] = arith.trunci %[[Z]] : i32 to i16
//       CHECK:     %[[SUB:.+]] = arith.subi %[[EXTQ]], %[[TRUNCZ]] : i16
//       CHECK:     arith.sitofp %[[SUB]] : i16 to f32

// -----

// PT2E emits i64 zero points for i8 data. The subtraction still happens in i16,
// not i64.
func.func @dequantize_affine_i64_zp(%input: tensor<128x64xi8>, %scale: tensor<128xf32>,
    %zp: tensor<128xi64>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xi64>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// CHECK-LABEL: func.func @dequantize_affine_i64_zp(
//       CHECK:   ^bb0(%[[Q:.+]]: i8, %[[S:.+]]: f32, %[[Z:.+]]: i64, %{{.+}}: f32):
//       CHECK:     %[[EXTQ:.+]] = arith.extsi %[[Q]] : i8 to i16
//       CHECK:     %[[TRUNCZ:.+]] = arith.trunci %[[Z]] : i64 to i16
//       CHECK:     %[[SUB:.+]] = arith.subi %[[EXTQ]], %[[TRUNCZ]] : i16
//       CHECK:     arith.sitofp %[[SUB]] : i16 to f32

// -----

// Symmetric dequantization skips the subtraction entirely.
func.func @dequantize_affine_symmetric(%input: tensor<128x64xi4>, %scale: tensor<128xf16>,
    %init: tensor<128x64xf16>) -> tensor<128x64xf16> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale : tensor<128x64xi4>, tensor<128xf16>)
      outs(%init : tensor<128x64xf16>) -> tensor<128x64xf16>
  return %0 : tensor<128x64xf16>
}
// CHECK-LABEL: func.func @dequantize_affine_symmetric(
//       CHECK:   ^bb0(%[[Q:.+]]: i4, %[[S:.+]]: f16, %{{.+}}: f16):
//   CHECK-NOT:     arith.subi
//       CHECK:     %[[REAL:.+]] = arith.sitofp %[[Q]] : i4 to f16
//       CHECK:     %[[MUL:.+]] = arith.mulf %[[REAL]], %[[S]] : f16
//       CHECK:     linalg.yield %[[MUL]]

// -----

// The arithmetic happens in the scale's type, so the i8 goes straight to f32
// and the f32 product is narrowed to the f16 output at the end.
func.func @dequantize_affine_wider_scale(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %init: tensor<128x64xf16>) -> tensor<128x64xf16> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale : tensor<128x64xi8>, tensor<128xf32>)
      outs(%init : tensor<128x64xf16>) -> tensor<128x64xf16>
  return %0 : tensor<128x64xf16>
}
// CHECK-LABEL: func.func @dequantize_affine_wider_scale(
//       CHECK:   ^bb0(%[[Q:.+]]: i8, %[[S:.+]]: f32, %{{.+}}: f16):
//       CHECK:     %[[REAL:.+]] = arith.sitofp %[[Q]] : i8 to f32
//       CHECK:     %[[MUL:.+]] = arith.mulf %[[REAL]], %[[S]] : f32
//       CHECK:     %[[RES:.+]] = arith.truncf %[[MUL]] : f32 to f16
//       CHECK:     linalg.yield %[[RES]]

// -----

func.func @quantize_affine_per_channel(%input: tensor<128x64xf32>, %scale: tensor<128xf32>,
    %zp: tensor<128xi8>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<128xf32>, tensor<128xi8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}
// CHECK-LABEL: func.func @quantize_affine_per_channel(
//       CHECK:   ^bb0(%[[X:.+]]: f32, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: i8):
//       CHECK:     %[[DIV:.+]] = arith.divf %[[X]], %[[S]] : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[DIV]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp %[[Z]] : i8 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//       CHECK:     %[[MIN:.+]] = arith.constant -1.280000e+02 : f32
//       CHECK:     %[[MAX:.+]] = arith.constant 1.270000e+02 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[MIN]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[MAX]] : f32
//       CHECK:     %[[RES:.+]] = arith.fptosi %[[HI]] : f32 to i8
//       CHECK:     linalg.yield %[[RES]]

// -----

// Narrow range symmetric weights clamp to the declared range, not to the range
// of the storage type, and there is no zero point to add.
func.func @quantize_affine_symmetric_narrow_range(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -127, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}
// CHECK-LABEL: func.func @quantize_affine_symmetric_narrow_range(
//       CHECK:   ^bb0(%[[X:.+]]: f32, %[[S:.+]]: f32, %{{.+}}: i8):
//       CHECK:     %[[DIV:.+]] = arith.divf %[[X]], %[[S]] : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[DIV]] : f32
//   CHECK-NOT:     arith.addf
//       CHECK:     %[[MIN:.+]] = arith.constant -1.270000e+02 : f32
//       CHECK:     %[[MAX:.+]] = arith.constant 1.270000e+02 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[RND]], %[[MIN]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[MAX]] : f32
//       CHECK:     arith.fptosi %[[HI]] : f32 to i8

// -----

// Unsigned storage converts with fptoui and clamps to the unsigned range.
func.func @quantize_affine_unsigned_storage(%input: tensor<128x64xf32>,
    %scale: tensor<f32>, %zp: tensor<i8>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = 0, quant_max = 255,
       storage_unsigned, zp_unsigned>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}
// CHECK-LABEL: func.func @quantize_affine_unsigned_storage(
//       CHECK:   ^bb0(%[[X:.+]]: f32, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: i8):
//       CHECK:     arith.uitofp %[[Z]] : i8 to f32
//       CHECK:     %[[MAX:.+]] = arith.constant 2.550000e+02 : f32
//       CHECK:     arith.minnumf %{{.+}}, %[[MAX]] : f32
//       CHECK:     arith.fptoui %{{.+}} : f32 to i8

// -----

// A zero point narrower than the storage type is extended to the same width the
// storage type needs.
func.func @dequantize_affine_narrow_zp(%input: tensor<128x64xi16>, %scale: tensor<128xf32>,
    %zp: tensor<128xi8>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi16>, tensor<128xf32>, tensor<128xi8>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// CHECK-LABEL: func.func @dequantize_affine_narrow_zp(
//       CHECK:   ^bb0(%[[Q:.+]]: i16, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: f32):
//       CHECK:     %[[EXTQ:.+]] = arith.extsi %[[Q]] : i16 to i32
//       CHECK:     %[[EXTZ:.+]] = arith.extsi %[[Z]] : i8 to i32
//       CHECK:     %[[SUB:.+]] = arith.subi %[[EXTQ]], %[[EXTZ]] : i32
//       CHECK:     arith.sitofp %[[SUB]] : i32 to f32

// -----

// A transpose folded into the op carries straight over to the generic's
// indexing maps; no transpose is materialized.
func.func @dequantize_affine_transposed(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %init: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d1, d0)>]>
      ins(%input, %scale : tensor<128x64xi8>, tensor<128xf32>)
      outs(%init : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %0 : tensor<64x128xf32>
}
//   CHECK-DAG: #[[$INPUT:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1) -> (d0)>
//   CHECK-DAG: #[[$OUTPUT:.+]] = affine_map<(d0, d1) -> (d1, d0)>
// CHECK-LABEL: func.func @dequantize_affine_transposed(
//   CHECK-NOT:   linalg.transpose
//       CHECK:   linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$INPUT]], #[[$QPARAM]], #[[$OUTPUT]]]
//  CHECK-SAME:     iterator_types = ["parallel", "parallel"]
//       CHECK:   ^bb0(%[[Q:.+]]: i8, %[[S:.+]]: f32, %{{.+}}: f32):
//       CHECK:     %[[F:.+]] = arith.sitofp %[[Q]] : i8 to f32
//       CHECK:     arith.mulf %[[F]], %[[S]] : f32

// -----

// HWCF convolution weights use a scale and zero point per output channel.
// The f16 input is extended to f32 before the divide; clamp bounds are f32 too.
func.func @quantize_affine_wider_scale(%input: tensor<3x3x8x16xf16>,
    %scale: tensor<16xf32>, %zp: tensor<16xi8>,
    %init: tensor<3x3x8x16xi8>) -> tensor<3x3x8x16xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                        affine_map<(d0, d1, d2, d3) -> (d3)>,
                        affine_map<(d0, d1, d2, d3) -> (d3)>,
                        affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<3x3x8x16xf16>, tensor<16xf32>, tensor<16xi8>)
      outs(%init : tensor<3x3x8x16xi8>) -> tensor<3x3x8x16xi8>
  return %0 : tensor<3x3x8x16xi8>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
//   CHECK-DAG: #[[$CHANNEL:.+]] = affine_map<(d0, d1, d2, d3) -> (d3)>
// CHECK-LABEL: func.func @quantize_affine_wider_scale(
//       CHECK:   linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$CHANNEL]], #[[$CHANNEL]], #[[$IDENTITY]]]
//  CHECK-SAME:     iterator_types = ["parallel", "parallel", "parallel", "parallel"]
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}}, %{{.+}} : tensor<3x3x8x16xf16>, tensor<16xf32>, tensor<16xi8>)
//  CHECK-SAME:     outs(%{{.+}} : tensor<3x3x8x16xi8>)
//       CHECK:   ^bb0(%[[X:.+]]: f16, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: i8):
//       CHECK:     %[[XF:.+]] = arith.extf %[[X]] : f16 to f32
//       CHECK:     %[[DIV:.+]] = arith.divf %[[XF]], %[[S]] : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[DIV]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp %[[Z]] : i8 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//       CHECK:     %[[MIN:.+]] = arith.constant -1.280000e+02 : f32
//       CHECK:     %[[MAX:.+]] = arith.constant 1.270000e+02 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[MIN]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[MAX]] : f32
//       CHECK:     %[[RES:.+]] = arith.fptosi %[[HI]] : f32 to i8
//       CHECK:     linalg.yield %[[RES]]

// -----

func.func @quantize_affine_reciprocal_scale(%input: tensor<4xf32>, %scale: tensor<f32>,
    %zp: tensor<i8>, %init: tensor<4xi8>) -> tensor<4xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -128, quant_max = 127,
       reciprocal_scale>
      ins(%input, %scale, %zp : tensor<4xf32>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}
// CHECK-LABEL: func.func @quantize_affine_reciprocal_scale(
//       CHECK:   ^bb0(%[[X:.+]]: f32, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: i8):
//       CHECK:     %[[ONE:.+]] = arith.constant 1.000000e+00 : f32
//       CHECK:     %[[RECIP:.+]] = arith.divf %[[ONE]], %[[S]] : f32
//       CHECK:     %[[SCALED:.+]] = arith.mulf %[[X]], %[[RECIP]] : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[SCALED]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp %[[Z]] : i8 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %{{.+}} : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %{{.+}} : f32
//       CHECK:     arith.fptosi %[[HI]] : f32 to i8

// -----

func.func @quantize_affine_reciprocal_scale_2d(%input: tensor<6x5xf32>, %scale: tensor<f32>,
    %zp: tensor<i8>, %init: tensor<6x5xi8>) -> tensor<6x5xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127,
       reciprocal_scale>
      ins(%input, %scale, %zp : tensor<6x5xf32>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<6x5xi8>) -> tensor<6x5xi8>
  return %0 : tensor<6x5xi8>
}
// CHECK-LABEL: func.func @quantize_affine_reciprocal_scale_2d(
//       CHECK:   ^bb0(%[[X:.+]]: f32, %[[S:.+]]: f32, %[[Z:.+]]: i8, %{{.+}}: i8):
//       CHECK:     %[[ONE:.+]] = arith.constant 1.000000e+00 : f32
//       CHECK:     %[[RECIP:.+]] = arith.divf %[[ONE]], %[[S]] : f32
//       CHECK:     %[[SCALED:.+]] = arith.mulf %[[X]], %[[RECIP]] : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[SCALED]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp %[[Z]] : i8 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %{{.+}} : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %{{.+}} : f32
//       CHECK:     arith.fptosi %[[HI]] : f32 to i8

// -----

func.func @quantize_affine_inverse_scale(%input: tensor<6x5xf32>, %scale: tensor<f32>,
    %zp: tensor<i64>, %init: tensor<6x5xi8>) -> tensor<6x5xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127,
       inverse_scale>
      ins(%input, %scale, %zp : tensor<6x5xf32>, tensor<f32>, tensor<i64>)
      outs(%init : tensor<6x5xi8>) -> tensor<6x5xi8>
  return %0 : tensor<6x5xi8>
}
// CHECK-LABEL: func.func @quantize_affine_inverse_scale(
//       CHECK:   ^bb0(%[[X:.+]]: f32, %[[S:.+]]: f32, %[[Z:.+]]: i64, %{{.+}}: i8):
//   CHECK-NOT:     arith.divf
//       CHECK:     %[[SCALED:.+]] = arith.mulf %[[X]], %[[S]] : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[SCALED]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp %[[Z]] : i64 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//       CHECK:     arith.fptosi {{.*}} : f32 to i8

// -----

func.func @quantize_affine_reciprocal_i32(%input: tensor<4xf32>, %scale: tensor<f32>,
    %zp: tensor<i32>, %init: tensor<4xi32>) -> tensor<4xi32> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -2147483648, quant_max = 2147483647,
       reciprocal_scale>
      ins(%input, %scale, %zp : tensor<4xf32>, tensor<f32>, tensor<i32>)
      outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}
// CHECK-LABEL: func.func @quantize_affine_reciprocal_i32(
//       CHECK:     %[[RECIP:.+]] = arith.divf {{.*}} : f32
//       CHECK:     %[[SCALED:.+]] = arith.mulf {{.*}} : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[SCALED]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp {{.*}} : i32 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//   CHECK-NOT:     f64
//       CHECK:     %[[GLO:.+]] = arith.constant -2.14748365E+9 : f32
//       CHECK:     %[[GHI:.+]] = arith.constant 2.14748352E+9 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[GHI]] : f32
//       CHECK:     %[[INTEGER:.+]] = arith.fptosi %[[HI]] : f32 to i32
//       CHECK:     %[[QMIN:.+]] = arith.constant -2147483648 : i32
//       CHECK:     %[[SATLO:.+]] = arith.maxsi %[[INTEGER]], %[[QMIN]] : i32
//       CHECK:     %[[QMAX:.+]] = arith.constant 2147483647 : i32
//       CHECK:     %[[SAT:.+]] = arith.minsi %[[SATLO]], %[[QMAX]] : i32
//       CHECK:     %[[ABOVE:.+]] = arith.cmpf ogt, %[[ADD]], %[[GHI]] : f32
//       CHECK:     %[[UPPER:.+]] = arith.select %[[ABOVE]], %[[QMAX]], %[[SAT]] : i32
//       CHECK:     %[[BELOW:.+]] = arith.cmpf ult, %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[RESULT:.+]] = arith.select %[[BELOW]], %[[QMIN]], %[[UPPER]] : i32
//   CHECK-NOT:     f64

// -----

func.func @quantize_affine_reciprocal_i32_2d(%input: tensor<6x5xf32>, %scale: tensor<f32>,
    %zp: tensor<i32>, %init: tensor<6x5xi32>) -> tensor<6x5xi32> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -2147483648, quant_max = 2147483647,
       reciprocal_scale>
      ins(%input, %scale, %zp : tensor<6x5xf32>, tensor<f32>, tensor<i32>)
      outs(%init : tensor<6x5xi32>) -> tensor<6x5xi32>
  return %0 : tensor<6x5xi32>
}
// CHECK-LABEL: func.func @quantize_affine_reciprocal_i32_2d(
//       CHECK:     %[[RECIP:.+]] = arith.divf {{.*}} : f32
//       CHECK:     %[[SCALED:.+]] = arith.mulf {{.*}} : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[SCALED]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp {{.*}} : i32 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//   CHECK-NOT:     f64
//       CHECK:     %[[GLO:.+]] = arith.constant -2.14748365E+9 : f32
//       CHECK:     %[[GHI:.+]] = arith.constant 2.14748352E+9 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[GHI]] : f32
//       CHECK:     %[[INTEGER:.+]] = arith.fptosi %[[HI]] : f32 to i32
//       CHECK:     %[[QMIN:.+]] = arith.constant -2147483648 : i32
//       CHECK:     %[[SATLO:.+]] = arith.maxsi %[[INTEGER]], %[[QMIN]] : i32
//       CHECK:     %[[QMAX:.+]] = arith.constant 2147483647 : i32
//       CHECK:     %[[SAT:.+]] = arith.minsi %[[SATLO]], %[[QMAX]] : i32
//       CHECK:     %[[ABOVE:.+]] = arith.cmpf ogt, %[[ADD]], %[[GHI]] : f32
//       CHECK:     %[[UPPER:.+]] = arith.select %[[ABOVE]], %[[QMAX]], %[[SAT]] : i32
//       CHECK:     %[[BELOW:.+]] = arith.cmpf ult, %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[RESULT:.+]] = arith.select %[[BELOW]], %[[QMIN]], %[[UPPER]] : i32
//   CHECK-NOT:     f64

// -----

// The default division mode keeps division, rounding, and zero-point addition
// in f32, then widens the rounded sum for an exact qint32 clamp.
func.func @quantize_affine_division_i32(%input: tensor<4xf32>, %scale: tensor<f32>,
    %zp: tensor<i32>, %init: tensor<4xi32>) -> tensor<4xi32> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -2147483648, quant_max = 2147483647>
      ins(%input, %scale, %zp : tensor<4xf32>, tensor<f32>, tensor<i32>)
      outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}
// CHECK-LABEL: func.func @quantize_affine_division_i32(
//       CHECK:     %[[DIV:.+]] = arith.divf {{.*}} : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[DIV]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp {{.*}} : i32 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//   CHECK-NOT:     f64
//       CHECK:     %[[GLO:.+]] = arith.constant -2.14748365E+9 : f32
//       CHECK:     %[[GHI:.+]] = arith.constant 2.14748352E+9 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[GHI]] : f32
//       CHECK:     %[[INTEGER:.+]] = arith.fptosi %[[HI]] : f32 to i32
//       CHECK:     %[[QMIN:.+]] = arith.constant -2147483648 : i32
//       CHECK:     %[[SATLO:.+]] = arith.maxsi %[[INTEGER]], %[[QMIN]] : i32
//       CHECK:     %[[QMAX:.+]] = arith.constant 2147483647 : i32
//       CHECK:     %[[SAT:.+]] = arith.minsi %[[SATLO]], %[[QMAX]] : i32
//       CHECK:     %[[ABOVE:.+]] = arith.cmpf ogt, %[[ADD]], %[[GHI]] : f32
//       CHECK:     %[[UPPER:.+]] = arith.select %[[ABOVE]], %[[QMAX]], %[[SAT]] : i32
//       CHECK:     %[[BELOW:.+]] = arith.cmpf ult, %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[RESULT:.+]] = arith.select %[[BELOW]], %[[QMIN]], %[[UPPER]] : i32
//   CHECK-NOT:     f64

// -----

func.func @quantize_affine_division_i32_2d(%input: tensor<6x5xf32>, %scale: tensor<f32>,
    %zp: tensor<i32>, %init: tensor<6x5xi32>) -> tensor<6x5xi32> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -2147483648, quant_max = 2147483647>
      ins(%input, %scale, %zp : tensor<6x5xf32>, tensor<f32>, tensor<i32>)
      outs(%init : tensor<6x5xi32>) -> tensor<6x5xi32>
  return %0 : tensor<6x5xi32>
}
// CHECK-LABEL: func.func @quantize_affine_division_i32_2d(
//       CHECK:     %[[DIV:.+]] = arith.divf {{.*}} : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[DIV]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp {{.*}} : i32 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//   CHECK-NOT:     f64
//       CHECK:     %[[GLO:.+]] = arith.constant -2.14748365E+9 : f32
//       CHECK:     %[[GHI:.+]] = arith.constant 2.14748352E+9 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[GHI]] : f32
//       CHECK:     %[[INTEGER:.+]] = arith.fptosi %[[HI]] : f32 to i32
//       CHECK:     %[[QMIN:.+]] = arith.constant -2147483648 : i32
//       CHECK:     %[[SATLO:.+]] = arith.maxsi %[[INTEGER]], %[[QMIN]] : i32
//       CHECK:     %[[QMAX:.+]] = arith.constant 2147483647 : i32
//       CHECK:     %[[SAT:.+]] = arith.minsi %[[SATLO]], %[[QMAX]] : i32
//       CHECK:     %[[ABOVE:.+]] = arith.cmpf ogt, %[[ADD]], %[[GHI]] : f32
//       CHECK:     %[[UPPER:.+]] = arith.select %[[ABOVE]], %[[QMAX]], %[[SAT]] : i32
//       CHECK:     %[[BELOW:.+]] = arith.cmpf ult, %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[RESULT:.+]] = arith.select %[[BELOW]], %[[QMIN]], %[[UPPER]] : i32
//   CHECK-NOT:     f64

// -----

// The default division mode keeps division, rounding, and zero-point addition
// in f32, then widens the rounded sum for an exact qint32 clamp.
func.func @quantize_affine_inverse_i32(%input: tensor<4xf32>, %scale: tensor<f32>,
    %zp: tensor<i32>, %init: tensor<4xi32>) -> tensor<4xi32> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -2147483648, quant_max = 2147483647, inverse_scale>
      ins(%input, %scale, %zp : tensor<4xf32>, tensor<f32>, tensor<i32>)
      outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}
// CHECK-LABEL: func.func @quantize_affine_inverse_i32(
//       CHECK:     %[[SCALED:.+]] = arith.mulf {{.*}} : f32
//       CHECK:     %[[RND:.+]] = math.roundeven %[[SCALED]] : f32
//       CHECK:     %[[ZF:.+]] = arith.sitofp {{.*}} : i32 to f32
//       CHECK:     %[[ADD:.+]] = arith.addf %[[RND]], %[[ZF]] : f32
//   CHECK-NOT:     f64
//       CHECK:     %[[GLO:.+]] = arith.constant -2.14748365E+9 : f32
//       CHECK:     %[[GHI:.+]] = arith.constant 2.14748352E+9 : f32
//       CHECK:     %[[LO:.+]] = arith.maxnumf %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[HI:.+]] = arith.minnumf %[[LO]], %[[GHI]] : f32
//       CHECK:     %[[INTEGER:.+]] = arith.fptosi %[[HI]] : f32 to i32
//       CHECK:     %[[QMIN:.+]] = arith.constant -2147483648 : i32
//       CHECK:     %[[SATLO:.+]] = arith.maxsi %[[INTEGER]], %[[QMIN]] : i32
//       CHECK:     %[[QMAX:.+]] = arith.constant 2147483647 : i32
//       CHECK:     %[[SAT:.+]] = arith.minsi %[[SATLO]], %[[QMAX]] : i32
//       CHECK:     %[[ABOVE:.+]] = arith.cmpf ogt, %[[ADD]], %[[GHI]] : f32
//       CHECK:     %[[UPPER:.+]] = arith.select %[[ABOVE]], %[[QMAX]], %[[SAT]] : i32
//       CHECK:     %[[BELOW:.+]] = arith.cmpf ult, %[[ADD]], %[[GLO]] : f32
//       CHECK:     %[[RESULT:.+]] = arith.select %[[BELOW]], %[[QMIN]], %[[UPPER]] : i32
//   CHECK-NOT:     f64

// -----

// Nonrepresentable integer bounds must not round in the computation type.
// CHECK-LABEL: func.func @quantize_affine_f16_i16
func.func @quantize_affine_f16_i16(%x: tensor<2xf16>, %scale: tensor<f16>, %init: tensor<2xi16>) -> tensor<2xi16> {
  %r = iree_linalg_ext.quantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], quant_min = -2049, quant_max = 2049, inverse_scale>
    ins(%x, %scale : tensor<2xf16>, tensor<f16>) outs(%init : tensor<2xi16>) -> tensor<2xi16>
  return %r : tensor<2xi16>
}
// CHECK: arith.maxnumf
// CHECK: arith.minnumf
// CHECK: arith.fptosi {{.*}} : f16 to i16
// CHECK: arith.maxsi
// CHECK: arith.minsi
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: arith.cmpf ult
// CHECK: arith.select

// -----

// Nonrepresentable integer bounds must not round in the computation type.
// CHECK-LABEL: func.func @quantize_affine_f32_i64
func.func @quantize_affine_f32_i64(%x: tensor<2xf32>, %scale: tensor<f32>, %init: tensor<2xi64>) -> tensor<2xi64> {
  %r = iree_linalg_ext.quantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], quant_min = -9223372036854775808, quant_max = 9223372036854775807, inverse_scale>
    ins(%x, %scale : tensor<2xf32>, tensor<f32>) outs(%init : tensor<2xi64>) -> tensor<2xi64>
  return %r : tensor<2xi64>
}
// CHECK: arith.maxnumf
// CHECK: arith.minnumf
// CHECK: arith.fptosi {{.*}} : f32 to i64
// CHECK: arith.maxsi
// CHECK: arith.minsi
// CHECK: arith.cmpf ogt
// CHECK: arith.select
// CHECK: arith.cmpf ult
// CHECK: arith.select
