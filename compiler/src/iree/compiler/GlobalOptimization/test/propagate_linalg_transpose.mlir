// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose))" --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose{enable-aggressive-propagation=true}))" --split-input-file %s | FileCheck %s --check-prefix=APROP
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose{test-sinking-only=true}))" --split-input-file %s | FileCheck %s --check-prefix=SINK
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose{test-bubbling-only=true}))" --split-input-file %s | FileCheck %s --check-prefix=BUBBLE
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose{enable-aggressive-propagation-through-conv=true}))" --split-input-file %s | FileCheck %s --check-prefix=CONV
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose{enable-edge-reshape-propagation=true}))" %s -o - --split-input-file | FileCheck %s --check-prefix=ENABLE-EDGE-PROP
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-global-opt-propagate-linalg-transpose{enable-sink-transpose-through-pad=true}))" --split-input-file %s | FileCheck %s --check-prefix=SINK-PAD

// A transpose fuses into the dequantize's output map. The output map is
// already permuted and the transpose permutation is not its own inverse, so the
// fused map is their composition in transpose order. The input and scale maps
// are unchanged.
util.func public @fuse_transpose_into_dequantize(%q: tensor<2x3x4xi8>,
    %scale: tensor<2xf32>) -> tensor<4x3x2xf32> {
  %init = tensor.empty() : tensor<3x2x4xf32>
  %d = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                        affine_map<(d0, d1, d2) -> (d0)>,
                        affine_map<(d0, d1, d2) -> (d1, d0, d2)>]>
      ins(%q, %scale : tensor<2x3x4xi8>, tensor<2xf32>)
      outs(%init : tensor<3x2x4xf32>) -> tensor<3x2x4xf32>
  %transpose_init = tensor.empty() : tensor<4x3x2xf32>
  %t = linalg.transpose ins(%d : tensor<3x2x4xf32>)
      outs(%transpose_init : tensor<4x3x2xf32>) permutation = [2, 0, 1]
  util.return %t : tensor<4x3x2xf32>
}
//   CHECK-DAG: #[[$IN_MAP:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
//   CHECK-DAG: #[[$SCALE_MAP:.+]] = affine_map<(d0, d1, d2) -> (d0)>
//   CHECK-DAG: #[[$OUT_MAP:.+]] = affine_map<(d0, d1, d2) -> (d2, d1, d0)>
// CHECK-LABEL: util.func public @fuse_transpose_into_dequantize(
//  CHECK-SAME:     %[[Q:[a-zA-Z0-9_]+]]: tensor<2x3x4xi8>
//   CHECK-NOT:   linalg.transpose
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$IN_MAP]], #[[$SCALE_MAP]], #[[$OUT_MAP]]]
//  CHECK-SAME:     ins(%[[Q]]
//  CHECK-SAME:     -> tensor<4x3x2xf32>
//   CHECK-NOT:   linalg.transpose

// -----

// A transpose does not fuse when the dequantize has another consumer, since the
// untransposed dequantize would have to stay for that consumer.
util.func public @decline_transpose_into_multi_use_dequantize(%q: tensor<2x3xi8>,
    %scale: f32) -> (tensor<3x2xf32>, tensor<2x3xf32>) {
  %init = tensor.empty() : tensor<2x3xf32>
  %d = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%q, %scale : tensor<2x3xi8>, f32)
      outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
  %transpose_init = tensor.empty() : tensor<3x2xf32>
  %t = linalg.transpose ins(%d : tensor<2x3xf32>)
      outs(%transpose_init : tensor<3x2xf32>) permutation = [1, 0]
  util.return %t, %d : tensor<3x2xf32>, tensor<2x3xf32>
}
// CHECK-LABEL: util.func public @decline_transpose_into_multi_use_dequantize(
//       CHECK:   %[[DEQ:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     -> tensor<2x3xf32>
//       CHECK:   %[[T:.+]] = linalg.transpose ins(%[[DEQ]]
//       CHECK:   util.return %[[T]], %[[DEQ]]

// -----

util.func public @specialize_transpose_op(%arg0 : tensor<1x2x3xf32>,
                                   %empty : tensor<3x2x1xf32>) -> tensor<3x2x1xf32> {
  %transposed = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d2, d1)>,
                    affine_map<(d0, d1, d2) -> (d1, d2, d0)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%arg0 : tensor<1x2x3xf32>)
                outs(%empty : tensor<3x2x1xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    linalg.yield %in : f32
                  } -> tensor<3x2x1xf32>
  util.return %transposed : tensor<3x2x1xf32>
}
// CHECK-LABEL: util.func public @specialize_transpose_op
//       CHECK:   %[[TRANSPOSE:.+]] = linalg.transpose
//  CHECK-SAME:     permutation = [2, 1, 0]
//       CHECK:   util.return %[[TRANSPOSE]]

// -----

util.func public @specialize_non_involution_transpose_op(%arg0 : tensor<1x2x3xf32>,
                                   %empty : tensor<2x3x1xf32>) -> tensor<2x3x1xf32> {
  %transposed = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d2, d0, d1)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%arg0 : tensor<1x2x3xf32>)
                outs(%empty : tensor<2x3x1xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    linalg.yield %in : f32
                  } -> tensor<2x3x1xf32>
  util.return %transposed : tensor<2x3x1xf32>
}
// CHECK-LABEL: util.func public @specialize_non_involution_transpose_op
//       CHECK:   %[[TRANSPOSE:.+]] = linalg.transpose
//  CHECK-SAME:     permutation = [1, 2, 0]
//       CHECK:   util.return %[[TRANSPOSE]]

// -----

util.func public @fold_transpose_of_fill() -> tensor<32x128xf32> {
  %cst = arith.constant 1.0 : f32
  %empty = tensor.empty(): tensor<128x32xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%empty : tensor<128x32xf32>) -> tensor<128x32xf32>
  %empty_t = tensor.empty(): tensor<32x128xf32>
  %transposed = linalg.transpose ins(%fill : tensor<128x32xf32>)
      outs(%empty_t : tensor<32x128xf32>) permutation = [1, 0]
  util.return %transposed : tensor<32x128xf32>
}
// CHECK-LABEL: util.func public @fold_transpose_of_fill
//       CHECK:   %[[FILL:.+]] = linalg.fill
//       CHECK:   util.return %[[FILL]]

// -----

util.func public @propagate_through_extract_slice(%arg0 : tensor<1x256x128xf32>) -> tensor<1x128x32xf32> {
  %empty = tensor.empty(): tensor<1x128x256xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<1x256x128xf32>)
      outs(%empty : tensor<1x128x256xf32>) permutation = [0, 2, 1]
  %slice = tensor.extract_slice %transposed[0, 0, 0] [1, 128, 32] [1, 1, 1] : tensor<1x128x256xf32> to tensor<1x128x32xf32>
  util.return %slice : tensor<1x128x32xf32>
}
// CHECK-LABEL: util.func public @propagate_through_extract_slice
//       CHECK:   %[[SLICE:.+]] = tensor.extract_slice {{.*}}[0, 0, 0] [1, 32, 128] [1, 1, 1]
//  CHECK-SAME:                     tensor<1x256x128xf32> to tensor<1x32x128xf32>
//       CHECK:   %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[SLICE]] : tensor<1x32x128xf32>)
//  CHECK-SAME:     permutation = [0, 2, 1]
//       CHECK:   util.return %[[TRANSPOSE]]

// -----

util.func public @propagate_through_rank_reduced_extract_slice(%arg0 : tensor<1x256x1x128x1xf32>) -> tensor<128x32xf32> {
  %empty = tensor.empty(): tensor<1x128x1x256x1xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<1x256x1x128x1xf32>)
      outs(%empty : tensor<1x128x1x256x1xf32>) permutation = [0, 3, 2, 1, 4]
  %slice = tensor.extract_slice %transposed[0, 0, 0, 0, 0] [1, 128, 1, 32, 1] [1, 1, 1, 1, 1]
             : tensor<1x128x1x256x1xf32> to tensor<128x32xf32>
  util.return %slice : tensor<128x32xf32>
}
// CHECK-LABEL: util.func public @propagate_through_rank_reduced_extract_slice
//       CHECK:   %[[SLICE:.+]] = tensor.extract_slice
//  CHECK-SAME:                     [0, 0, 0, 0, 0] [1, 32, 1, 128, 1] [1, 1, 1, 1, 1]
//  CHECK-SAME:                     tensor<1x256x1x128x1xf32> to tensor<32x128xf32>
//       CHECK:   %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[SLICE]] : tensor<32x128xf32>)
//  CHECK-SAME:     permutation = [1, 0]
//       CHECK:   util.return %[[TRANSPOSE]]

// -----

util.func public @propagate_through_rank_reduced_extract_slice_2(%arg0: tensor<80x80x1x1x1203xf16>) -> tensor<1203x5x80xf16> {
  %empty = tensor.empty() : tensor<1x1203x80x80x1xf16>
  %transposed = linalg.transpose ins(%arg0 : tensor<80x80x1x1x1203xf16>) outs(%empty : tensor<1x1203x80x80x1xf16>) permutation = [3, 4, 0, 1, 2]
  %extracted_slice = tensor.extract_slice %transposed[0, 0, 0, 0, 0] [1, 1203, 5, 80, 1] [1, 1, 1, 1, 1] : tensor<1x1203x80x80x1xf16> to tensor<1203x5x80xf16>
  util.return %extracted_slice : tensor<1203x5x80xf16>
}
// CHECK-LABEL:   util.func public @propagate_through_rank_reduced_extract_slice_2(
//  CHECK-SAME:     %[[ARG0:.*]]: tensor<80x80x1x1x1203xf16>) -> tensor<1203x5x80xf16> {
//       CHECK:     %[[EXTRACT_SLICE_0:.*]] = tensor.extract_slice %[[ARG0]][0, 0, 0, 0, 0] [5, 80, 1, 1, 1203] [1, 1, 1, 1, 1] : tensor<80x80x1x1x1203xf16> to tensor<5x80x1203xf16>
//       CHECK:     %[[EMPTY_0:.*]] = tensor.empty() : tensor<1203x5x80xf16>
//       CHECK:     %[[TRANSPOSE_0:.*]] = linalg.transpose ins(%[[EXTRACT_SLICE_0]] : tensor<5x80x1203xf16>) outs(%[[EMPTY_0]] : tensor<1203x5x80xf16>) permutation = [2, 0, 1]
//       CHECK:     util.return %[[TRANSPOSE_0]] : tensor<1203x5x80xf16>
//       CHECK:   }

// -----

util.func public @rank_reduced_extract_transposed_unit_dim(%arg0: tensor<256x1x32x128xf32>, %arg1: tensor<1x32x256x128xf32>) -> tensor<32x64x128xf32> {
  %transposed = linalg.transpose ins(%arg0 : tensor<256x1x32x128xf32>) outs(%arg1 : tensor<1x32x256x128xf32>) permutation = [1, 2, 0, 3]
  %extracted_slice = tensor.extract_slice %transposed[0, 0, 0, 0] [1, 32, 64, 128] [1, 1, 1, 1] : tensor<1x32x256x128xf32> to tensor<32x64x128xf32>
  util.return %extracted_slice : tensor<32x64x128xf32>
}
// SINK-LABEL: util.func public @rank_reduced_extract_transposed_unit_dim
//       SINK:   %[[EXT:.+]] = tensor.extract_slice
//  SINK-SAME:                   tensor<256x1x32x128xf32> to tensor<64x32x128xf32>
//       SINK:   %[[RES:.+]] = linalg.transpose ins(%[[EXT]] : tensor<64x32x128xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<32x64x128xf32>)
//  SINK-SAME:                    permutation = [1, 0, 2]
//       SINK:   util.return %[[RES]] : tensor<32x64x128xf32>

// -----

util.func public @propagate_to_matmul_ops(%lhs: tensor<16x16xf32>,
                                   %transposed_a: tensor<16x16xf32>,
                                   %transposed_b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %empty = tensor.empty(): tensor<16x16xf32>
  %rhs = linalg.transpose ins(%transposed_b : tensor<16x16xf32>)
      outs(%empty : tensor<16x16xf32>) permutation = [1, 0]
  %first_mm = linalg.matmul ins(%lhs, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
                            outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>

  %second_lhs = linalg.transpose ins(%transposed_a : tensor<16x16xf32>)
      outs(%empty : tensor<16x16xf32>) permutation = [1, 0]
  %second_mm = linalg.matmul ins(%second_lhs, %first_mm : tensor<16x16xf32>, tensor<16x16xf32>)
                            outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  util.return %second_mm : tensor<16x16xf32>
}
//   CHECK-DAG: #[[$MAP0:.*]] = affine_map<(d0, d1, d2) -> (d0, d2)>
//   CHECK-DAG: #[[$MAP1:.*]] = affine_map<(d0, d1, d2) -> (d1, d2)>
//   CHECK-DAG: #[[$MAP2:.*]] = affine_map<(d0, d1, d2) -> (d0, d1)>
//   CHECK-DAG: #[[$MAP3:.*]] = affine_map<(d0, d1, d2) -> (d2, d0)>
//   CHECK-DAG: #[[$MAP4:.*]] = affine_map<(d0, d1, d2) -> (d2, d1)>
// CHECK-LABEL: util.func public @propagate_to_matmul_ops
//       CHECK:   linalg.matmul
//  CHECK-SAME:     indexing_maps = [#[[$MAP0]], #[[$MAP1]], #[[$MAP2]]]
//       CHECK:   %[[SECOND_MM:.+]] = linalg.matmul
//  CHECK-SAME:     indexing_maps = [#[[$MAP3]], #[[$MAP4]], #[[$MAP2]]]
//       CHECK:   util.return %[[SECOND_MM]]

// -----

util.func public @fold_transpose_into_matvec(%matrix: tensor<5x3xf32>,
    %vector: tensor<5xf32>, %init: tensor<3xf32>) -> tensor<3xf32> {
  %empty = tensor.empty() : tensor<3x5xf32>
  %transposed = linalg.transpose ins(%matrix : tensor<5x3xf32>)
      outs(%empty : tensor<3x5xf32>) permutation = [1, 0]
  %result = linalg.matvec ins(%transposed, %vector : tensor<3x5xf32>, tensor<5xf32>)
      outs(%init : tensor<3xf32>) -> tensor<3xf32>
  util.return %result : tensor<3xf32>
}
// CHECK-LABEL: util.func public @fold_transpose_into_matvec(
//  CHECK-SAME:   %[[MATRIX:[a-zA-Z0-9_]+]]: tensor<5x3xf32>,
//  CHECK-SAME:   %[[VECTOR:[a-zA-Z0-9_]+]]: tensor<5xf32>,
//  CHECK-SAME:   %[[INIT:[a-zA-Z0-9_]+]]: tensor<3xf32>)
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[RESULT:.+]] = linalg.vecmat ins(%[[VECTOR]], %[[MATRIX]] : tensor<5xf32>, tensor<5x3xf32>)
//  CHECK-SAME:       outs(%[[INIT]] : tensor<3xf32>)
//       CHECK:   util.return %[[RESULT]]

// -----

util.func public @propagate_to_transposed_matmul_ops(%lhs: tensor<16x16xf32>,
                                              %second_lhs: tensor<16x16xf32>,
                                              %rhs: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %empty = tensor.empty(): tensor<16x16xf32>
  %transpose_b = linalg.transpose ins(%rhs : tensor<16x16xf32>)
      outs(%empty : tensor<16x16xf32>) permutation = [1, 0]
  %first_mm = linalg.matmul
    indexing_maps = [
      affine_map<(d0, d1, d2) -> (d0, d2)>,
      affine_map<(d0, d1, d2) -> (d1, d2)>,
      affine_map<(d0, d1, d2) -> (d0, d1)>
    ]
    ins(%lhs, %transpose_b : tensor<16x16xf32>, tensor<16x16xf32>)
    outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>

  %transpose_a = linalg.transpose ins(%second_lhs : tensor<16x16xf32>)
      outs(%empty : tensor<16x16xf32>) permutation = [1, 0]
  %second_mm = linalg.matmul
    indexing_maps = [
      affine_map<(d0, d1, d2) -> (d2, d0)>,
      affine_map<(d0, d1, d2) -> (d2, d1)>,
      affine_map<(d0, d1, d2) -> (d0, d1)>
    ]
    ins(%transpose_a, %first_mm : tensor<16x16xf32>, tensor<16x16xf32>)
    outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  util.return %second_mm : tensor<16x16xf32>
}
// CHECK-LABEL: util.func public @propagate_to_transposed_matmul_ops
//       CHECK:   linalg.matmul ins
//       CHECK:   %[[SECOND_MM:.+]] = linalg.matmul ins
//       CHECK:   util.return %[[SECOND_MM]]

// -----

util.func public @propagate_to_bmm_ops(%lhs: tensor<2x16x16xf32>,
                                   %transposed_a: tensor<2x16x16xf32>,
                                   %transposed_b: tensor<2x16x16xf32>) -> tensor<2x16x16xf32> {
  %empty = tensor.empty(): tensor<2x16x16xf32>
  %rhs = linalg.transpose ins(%transposed_b : tensor<2x16x16xf32>)
      outs(%empty : tensor<2x16x16xf32>) permutation = [0, 2, 1]
  %first_bmm = linalg.batch_matmul ins(%lhs, %rhs : tensor<2x16x16xf32>, tensor<2x16x16xf32>)
                            outs(%empty : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>

  %second_lhs = linalg.transpose ins(%transposed_a : tensor<2x16x16xf32>)
      outs(%empty : tensor<2x16x16xf32>) permutation = [0, 2, 1]
  %second_bmm = linalg.batch_matmul ins(%second_lhs, %first_bmm : tensor<2x16x16xf32>, tensor<2x16x16xf32>)
                            outs(%empty : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>
  util.return %second_bmm : tensor<2x16x16xf32>
}
//   CHECK-DAG: #[[$MAP0:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
//   CHECK-DAG: #[[$MAP1:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
//   CHECK-DAG: #[[$MAP2:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
//   CHECK-DAG: #[[$MAP3:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
//   CHECK-DAG: #[[$MAP4:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
// CHECK-LABEL: util.func public @propagate_to_bmm_ops
//       CHECK:   linalg.batch_matmul
//  CHECK-SAME:     indexing_maps = [#[[$MAP0]], #[[$MAP1]], #[[$MAP2]]]
//       CHECK:   %[[SECOND_MM:.+]] = linalg.batch_matmul
//  CHECK-SAME:     indexing_maps = [#[[$MAP3]], #[[$MAP4]], #[[$MAP2]]]
//       CHECK:   util.return %[[SECOND_MM]]

// -----

util.func public @propagate_to_transposed_bmm_ops(%lhs: tensor<2x16x16xf32>,
                                              %second_lhs: tensor<2x16x16xf32>,
                                              %rhs: tensor<2x16x16xf32>) -> tensor<2x16x16xf32> {
  %empty = tensor.empty(): tensor<2x16x16xf32>
  %transpose_b = linalg.transpose ins(%rhs : tensor<2x16x16xf32>)
      outs(%empty : tensor<2x16x16xf32>) permutation = [0, 2, 1]
  %first_bmm = linalg.batch_matmul
    indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
    ]
    ins(%lhs, %transpose_b : tensor<2x16x16xf32>, tensor<2x16x16xf32>)
    outs(%empty : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>

  %transpose_a = linalg.transpose ins(%second_lhs : tensor<2x16x16xf32>)
      outs(%empty : tensor<2x16x16xf32>) permutation = [0, 2, 1]
  %second_bmm = linalg.batch_matmul
    indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
    ]
    ins(%transpose_a, %first_bmm : tensor<2x16x16xf32>, tensor<2x16x16xf32>)
    outs(%empty : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>
  util.return %second_bmm : tensor<2x16x16xf32>
}
// CHECK-LABEL: util.func public @propagate_to_transposed_bmm_ops
//       CHECK:   linalg.batch_matmul ins
//       CHECK:   %[[SECOND_MM:.+]] = linalg.batch_matmul ins
//       CHECK:   util.return %[[SECOND_MM]]

// -----

util.func public @do_not_propagate_to_matmul_in_dispatch(%lhs: tensor<16x16xf32>,
                                                  %transposed_b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %empty = tensor.empty(): tensor<16x16xf32>
  %rhs = linalg.transpose ins(%transposed_b : tensor<16x16xf32>)
      outs(%empty : tensor<16x16xf32>) permutation = [1, 0]
  %dispatch = flow.dispatch.region[] -> (tensor<16x16xf32>) {
    %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
                              outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    flow.return %mm : tensor<16x16xf32>
  }
  util.return %dispatch : tensor<16x16xf32>
}
// CHECK-LABEL: util.func public @do_not_propagate_to_matmul_in_dispatch
//       CHECK:   linalg.transpose
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region
//       CHECK:     linalg.matmul ins
//       CHECK:   util.return %[[DISPATCH]]

// -----

util.func public @propagate_to_gather_like_ops(%arg0: tensor<2x3x4x5xf32>, %arg1: tensor<1xi16>) -> tensor<2x3x4x5xf32> {
  %cst = arith.constant 0xFF800000 : f32
  %empty_transposed = tensor.empty() : tensor<2x4x5x3xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x3x4x5xf32>) outs(%empty_transposed : tensor<2x4x5x3xf32>) permutation = [0, 2, 3, 1]
  %empty = tensor.empty() : tensor<2x4x5x3xf32>
  %collapsed = tensor.collapse_shape %arg1 [] : tensor<1xi16> into tensor<i16>
  %mask = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> ()>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%transposed, %collapsed : tensor<2x4x5x3xf32>, tensor<i16>) outs(%empty : tensor<2x4x5x3xf32>) {
  ^bb0(%in: f32, %in_0: i16, %out: f32):
    %11 = linalg.index 3 : index
    %12 = arith.index_cast %in_0 : i16 to index
    %13 = arith.cmpi ult, %11, %12 : index
    %14 = arith.select %13, %in, %cst : f32
    linalg.yield %14 : f32
  } -> tensor<2x4x5x3xf32>
  %empty_transposed_0 = tensor.empty() : tensor<2x3x4x5xf32>
  %transposed_0 = linalg.transpose ins(%mask : tensor<2x4x5x3xf32>) outs(%empty_transposed_0 : tensor<2x3x4x5xf32>) permutation = [0, 3, 1, 2]
  util.return %transposed_0 : tensor<2x3x4x5xf32>
}

//   CHECK-DAG: #[[$MAP_0:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
//   CHECK-DAG: #[[$MAP_1:.+]] = affine_map<(d0, d1, d2, d3) -> ()>
// CHECK-LABEL:   util.func public @propagate_to_gather_like_ops(
//  CHECK-SAME:     %[[ARG0:.*]]: tensor<2x3x4x5xf32>,
//  CHECK-SAME:     %[[ARG1:.*]]: tensor<1xi16>) -> tensor<2x3x4x5xf32> {
//       CHECK:     %[[VAL_0:.*]] = arith.constant 0xFF800000 : f32
//       CHECK:     %[[VAL_1:.*]] = tensor.collapse_shape %[[ARG1]] [] : tensor<1xi16> into tensor<i16>
//       CHECK:     %[[VAL_2:.*]] = tensor.empty() : tensor<2x3x4x5xf32>
//       CHECK:     %[[VAL_3:.*]] = linalg.generic {indexing_maps = [#[[$MAP_0]], #[[$MAP_1]], #[[$MAP_0]]], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[ARG0]], %[[VAL_1]] : tensor<2x3x4x5xf32>, tensor<i16>) outs(%[[VAL_2]] : tensor<2x3x4x5xf32>) {
//       CHECK:     ^bb0(%[[VAL_4:.*]]: f32, %[[VAL_5:.*]]: i16, %[[VAL_6:.*]]: f32):
//       CHECK:       %[[VAL_7:.*]] = linalg.index 1 : index
//       CHECK:       %[[VAL_8:.*]] = arith.index_cast %[[VAL_5]] : i16 to index
//       CHECK:       %[[VAL_9:.*]] = arith.cmpi ult, %[[VAL_7]], %[[VAL_8]] : index
//       CHECK:       %[[VAL_10:.*]] = arith.select %[[VAL_9]], %[[VAL_4]], %[[VAL_0]] : f32
//       CHECK:       linalg.yield %[[VAL_10]] : f32
//       CHECK:     } -> tensor<2x3x4x5xf32>
//       CHECK:     util.return %[[VAL_3]] : tensor<2x3x4x5xf32>
//       CHECK:   }

// -----

util.func public @propagate_to_bmm_transpose_batch(%transposed_lhs: tensor<16x2x16xf32>,
                                            %rhs: tensor<2x16x16xf32>) -> tensor<2x16x16xf32> {
  %empty = tensor.empty(): tensor<2x16x16xf32>
  %lhs = linalg.transpose ins(%transposed_lhs : tensor<16x2x16xf32>)
      outs(%empty : tensor<2x16x16xf32>) permutation = [1, 0, 2]
  %bmm = linalg.batch_matmul ins(%lhs, %rhs : tensor<2x16x16xf32>, tensor<2x16x16xf32>)
                            outs(%empty : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>
  util.return %bmm : tensor<2x16x16xf32>
}
// APROP: #[[$MAP:.+]] = affine_map<(d0, d1, d2, d3) -> (d1, d0, d3)>
// APROP: #[[$MAP1:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
// APROP: #[[$MAP2:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

// APROP-LABEL: util.func public @propagate_to_bmm_transpose_batch
//  APROP-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<16x2x16xf32>
//  APROP-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<2x16x16xf32>
//       APROP:   %[[GENERIC:.+]] = linalg.generic
//  APROP-SAME:     indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP2]]]
//  APROP-SAME:     iterator_types = ["parallel", "parallel", "parallel", "reduction"]
//  APROP-SAME:     ins(%[[ARG0]], %[[ARG1]] : tensor<16x2x16xf32>, tensor<2x16x16xf32>
//       APROP:   util.return %[[GENERIC]] : tensor<2x16x16xf32>

// -----

util.func public @do_not_propagate_to_conv(%transposed_lhs: tensor<18x2x18x8xf32>,
                                           %rhs: tensor<3x3x8x32xf32>) -> tensor<2x16x16x32xf32> {
  %empty = tensor.empty(): tensor<2x18x18x8xf32>
  %lhs = linalg.transpose ins(%transposed_lhs : tensor<18x2x18x8xf32>)
      outs(%empty : tensor<2x18x18x8xf32>) permutation = [1, 0, 2, 3]
  %out = tensor.empty(): tensor<2x16x16x32xf32>
  %conv = linalg.conv_2d_nhwc_hwcf {strides = dense<1> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}
    ins(%lhs, %rhs : tensor<2x18x18x8xf32>, tensor<3x3x8x32xf32>)
    outs(%out : tensor<2x16x16x32xf32>) -> tensor<2x16x16x32xf32>
  util.return %conv : tensor<2x16x16x32xf32>
}

// APROP-LABEL: util.func public @do_not_propagate_to_conv
//       APROP:   linalg.conv_2d_nhwc_hwcf

// CONV-LABEL:   util.func public @do_not_propagate_to_conv
//  CONV-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<18x2x18x8xf32>
//       CONV:   linalg.generic {{.*}} ins(%[[ARG0]]

// -----

#map = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>
#map1 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>
#map2 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>
module {
  util.func public @do_not_propagate_to_conv_generic(%arg0: tensor<18x2x18x8xf32>, %arg1: tensor<3x3x8x32xf32>) -> tensor<2x16x16x32xf32> {
    %0 = tensor.empty() : tensor<2x18x18x8xf32>
    %transposed = linalg.transpose ins(%arg0 : tensor<18x2x18x8xf32>) outs(%0 : tensor<2x18x18x8xf32>) permutation = [1, 0, 2, 3]
    %1 = tensor.empty() : tensor<2x16x16x32xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%transposed, %arg1 : tensor<2x18x18x8xf32>, tensor<3x3x8x32xf32>) outs(%1 : tensor<2x16x16x32xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %3 = arith.mulf %in, %in_0 : f32
      %4 = arith.addf %out, %3 : f32
      linalg.yield %4 : f32
    } -> tensor<2x16x16x32xf32>
    util.return %2 : tensor<2x16x16x32xf32>
  }
}

// APROP-LABEL: util.func public @do_not_propagate_to_conv_generic
//       APROP:   linalg.transpose
//       APROP:   linalg.generic

// CONV-LABEL:   util.func public @do_not_propagate_to_conv_generic
//  CONV-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<18x2x18x8xf32>
//       CONV:   linalg.generic {{.*}} ins(%[[ARG0]]

// -----

util.func public @sink_through_expand_shape(%arg0: tensor<?x?x?xf32>) -> tensor<32x?x16x?x?xf32> {
  %c4 = arith.constant 4 : index
  %c3 = arith.constant 3 : index
  %c32 = arith.constant 32 : index
  %c16 = arith.constant 16 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %arg0, %c0 : tensor<?x?x?xf32>
  %dim_0 = tensor.dim %arg0, %c1 : tensor<?x?x?xf32>
  %dim_1 = tensor.dim %arg0, %c2 : tensor<?x?x?xf32>
  %0 = arith.divui %dim, %c16 : index
  %1 = arith.divui %dim_0, %c32 : index
  %expanded = tensor.expand_shape %arg0 [[0, 1], [2, 3], [4]] output_shape [16, %0, 32, %1, %dim_1] : tensor<?x?x?xf32> into tensor<16x?x32x?x?xf32>
  %dim_2 = tensor.dim %expanded, %c1 : tensor<16x?x32x?x?xf32>
  %dim_3 = tensor.dim %expanded, %c3 : tensor<16x?x32x?x?xf32>
  %dim_4 = tensor.dim %expanded, %c4 : tensor<16x?x32x?x?xf32>
  %2 = tensor.empty(%dim_3, %dim_2, %dim_4) : tensor<32x?x16x?x?xf32>
  %transposed = linalg.transpose ins(%expanded : tensor<16x?x32x?x?xf32>) outs(%2 : tensor<32x?x16x?x?xf32>) permutation = [2, 3, 0, 1, 4]
  util.return %transposed : tensor<32x?x16x?x?xf32>
}
// SINK-LABEL: util.func public @sink_through_expand_shape
//       SINK:   %[[EXP:.+]] = tensor.expand_shape {{.*}} {{\[\[}}0, 1], [2, 3], [4]]
//  SINK-SAME:                   tensor<?x?x?xf32> into tensor<16x?x32x?x?xf32>
//       SINK:   %[[RES:.+]] = linalg.transpose ins(%[[EXP]] : tensor<16x?x32x?x?xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<32x?x16x?x?xf32>)
//  SINK-SAME:                    permutation = [2, 3, 0, 1, 4]
//       SINK:   util.return %[[RES]] : tensor<32x?x16x?x?xf32>

// -----

util.func public @propagate_transpose_through_unary_elementwise(%arg0 : tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
  %empty = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x3x4xf32>)
      outs(%empty : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed : tensor<3x4x2xf32>)
                outs(%empty : tensor<3x4x2xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    %sqrt = math.rsqrt %in : f32
                    linalg.yield %sqrt : f32
                  } -> tensor<3x4x2xf32>
  util.return %0 : tensor<3x4x2xf32>
}
// SINK-LABEL: util.func public @propagate_transpose_through_unary_elementwise
//       SINK:   %[[ELEM:.+]] = linalg.generic {{.*}} ins(%{{.*}} : tensor<2x3x4xf32>
//       SINK:     math.rsqrt
//       SINK:   %[[RES:.+]] = linalg.transpose ins(%[[ELEM]] : tensor<2x3x4xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<3x4x2xf32>)
//  SINK-SAME:                    permutation = [1, 2, 0]
//       SINK:   util.return %[[RES]] : tensor<3x4x2xf32>

// -----

util.func public @propagate_transpose_up_through_unary_elementwise(%arg0 : tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
  %empty = tensor.empty(): tensor<2x3x4xf32>
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%arg0 : tensor<2x3x4xf32>)
                outs(%empty : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    %sqrt = math.rsqrt %in : f32
                    linalg.yield %sqrt : f32
                  } -> tensor<2x3x4xf32>
  %empty1 = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%0 : tensor<2x3x4xf32>)
      outs(%empty1 : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  util.return %transposed : tensor<3x4x2xf32>
}
// BUBBLE-LABEL: util.func public @propagate_transpose_through_unary_elementwise
//       BUBBLE:   %[[TRANSPOSE:.+]] = linalg.transpose ins({{.*}} : tensor<2x3x4xf32>
//  BUBBLE-SAME:                    outs({{.*}} : tensor<3x4x2xf32>)
//  BUBBLE-SAME:                    permutation = [1, 2, 0]
//       BUBBLE:   %[[ELEM:.+]] = linalg.generic {{.*}} ins(%[[TRANSPOSE]] : tensor<3x4x2xf32>
//       BUBBLE:     math.rsqrt
//       BUBBLE:   util.return %[[ELEM]] : tensor<3x4x2xf32>

// -----

util.func public @sink_transpose_to_unary_transpose(%arg0 : tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %empty = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x3x4xf32>)
      outs(%empty : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  %empty2 = tensor.empty(): tensor<2x3x4xf32>
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d1, d2, d0)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed : tensor<3x4x2xf32>)
                outs(%empty2 : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    %sqrt = math.rsqrt %in : f32
                    linalg.yield %sqrt : f32
                  } -> tensor<2x3x4xf32>
  util.return %0 : tensor<2x3x4xf32>
}
// SINK-LABEL: util.func public @sink_transpose_to_unary_transpose
//  SINK-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<2x3x4xf32>
//       SINK:   %[[ELEM:.+]] = linalg.generic
//  SINK-SAME:     ins(%[[ARG0]] : tensor<2x3x4xf32>
//  SINK-SAME:     outs(%{{.*}} : tensor<2x3x4xf32>
//       SINK:     math.rsqrt
//       SINK:   util.return %[[ELEM]] : tensor<2x3x4xf32>

// -----

util.func public @do_not_sink_multi_use(%arg0 : tensor<2x3x4xf32>) -> (tensor<3x4x2xf32>, tensor<3x4x2xf32>) {
  %empty = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x3x4xf32>)
      outs(%empty : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed : tensor<3x4x2xf32>)
                outs(%empty : tensor<3x4x2xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    %sqrt = math.rsqrt %in : f32
                    linalg.yield %sqrt : f32
                  } -> tensor<3x4x2xf32>
  %1 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed : tensor<3x4x2xf32>)
                outs(%empty : tensor<3x4x2xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    %sqrt = math.exp %in : f32
                    linalg.yield %sqrt : f32
                  } -> tensor<3x4x2xf32>
  util.return %0, %1 : tensor<3x4x2xf32>, tensor<3x4x2xf32>
}
// SINK-LABEL: util.func public @do_not_sink_multi_use
//  SINK-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<2x3x4xf32>
//       SINK:   %[[T:.+]] = linalg.transpose ins(%[[ARG0]] : tensor<2x3x4xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<3x4x2xf32>)
//  SINK-SAME:                    permutation = [1, 2, 0]
//       SINK:   %[[ELEM0:.+]] = linalg.generic {{.*}} ins(%[[T]]
//       SINK:     math.rsqrt
//       SINK:   %[[ELEM1:.+]] = linalg.generic {{.*}} ins(%[[T]]
//       SINK:     math.exp
//       SINK:   util.return %[[ELEM0]], %[[ELEM1]]

// -----

util.func public @do_not_sink_unary_multi_use(%arg0 : tensor<2x3x4xf32>) -> (tensor<3x4x2xf32>, tensor<3x4x2xf32>) {
  %empty = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x3x4xf32>)
      outs(%empty : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed : tensor<3x4x2xf32>)
                outs(%empty : tensor<3x4x2xf32>) {
                  ^bb0(%in: f32, %out: f32):
                    %sqrt = math.rsqrt %in : f32
                    linalg.yield %sqrt : f32
                  } -> tensor<3x4x2xf32>
  util.return %0, %transposed : tensor<3x4x2xf32>, tensor<3x4x2xf32>
}
// SINK-LABEL: util.func public @do_not_sink_unary_multi_use
//  SINK-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<2x3x4xf32>
//       SINK:   %[[T:.+]] = linalg.transpose ins(%[[ARG0]] : tensor<2x3x4xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<3x4x2xf32>)
//  SINK-SAME:                    permutation = [1, 2, 0]
//       SINK:   %[[ELEM:.+]] = linalg.generic {{.*}} ins(%[[T]]
//       SINK:     math.rsqrt
//       SINK:   util.return %[[ELEM]], %[[T]]

// -----

util.func public @bubble_through_matmul(%lhs: tensor<16x16xf32>,
                                        %rhs: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %empty = tensor.empty(): tensor<16x16xf32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
                            outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  %transpose = linalg.transpose ins(%mm : tensor<16x16xf32>)
      outs(%empty : tensor<16x16xf32>) permutation = [1, 0]
  util.return %transpose : tensor<16x16xf32>
}
//   APROP-DAG: #[[MAP:.+]] = affine_map<(d0, d1, d2) -> (d1, d2)>
//   APROP-DAG: #[[MAP1:.+]] = affine_map<(d0, d1, d2) -> (d2, d0)>
//   APROP-DAG: #[[MAP2:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
//       APROP: util.func public @bubble_through_matmul
//       APROP:   %[[EMPTY:.+]] = tensor.empty() : tensor<16x16xf32>
//       APROP:   %[[MATMUL:.+]] = linalg.generic
//  APROP-SAME:     indexing_maps = [#[[MAP]], #[[MAP1]], #[[MAP2]]]
//  APROP-SAME:     outs(%[[EMPTY]] : tensor<16x16xf32>)
//       APROP:   util.return %[[MATMUL]]

// -----

util.func public @propagate_transpose_down_through_broadcast_elementwise(%arg0: tensor<3x4x2xf32>, %arg1: tensor<3x4xf32>) -> tensor<2x3x4xf32> {
  %empty = tensor.empty(): tensor<2x3x4xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<3x4x2xf32>)
      outs(%empty : tensor<2x3x4xf32>) permutation = [2, 0, 1]
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed, %arg1 : tensor<2x3x4xf32>, tensor<3x4xf32>)
                outs(%empty : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %in1: f32, %out: f32):
                    %add = arith.addf %in, %in1 : f32
                    linalg.yield %add : f32
                  } -> tensor<2x3x4xf32>
  util.return %0 : tensor<2x3x4xf32>
}

//   SINK-DAG: #[[$MAP:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
//   SINK-DAG: #[[$MAP1:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// SINK-LABEL: util.func public @propagate_transpose_down_through_broadcast_elementwise
//  SINK-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<3x4x2xf32>
//  SINK-SAME:   %[[ARG1:[A-Za-z0-9]+]]: tensor<3x4xf32>
//       SINK:   %[[ELEM:.+]] = linalg.generic
//  SINK-SAME:     indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP]]]
//  SINK-SAME:     ins(%[[ARG0]], %[[ARG1]] : tensor<3x4x2xf32>, tensor<3x4xf32>
//       SINK:     arith.addf
//       SINK:   %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[ELEM]] : tensor<3x4x2xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<2x3x4xf32>)
//  SINK-SAME:                    permutation = [2, 0, 1]
//       SINK:   util.return %[[TRANSPOSE]] : tensor<2x3x4xf32>

// -----

util.func public @propagate_transpose_down_through_multi_operand_elementwise(%arg0: tensor<3x4x2xf32>, %arg1: tensor<3x4xf32>) -> tensor<2x3x4xf32> {
  %empty = tensor.empty(): tensor<2x3x4xf32>
  %t1 = linalg.transpose ins(%arg0 : tensor<3x4x2xf32>)
      outs(%empty : tensor<2x3x4xf32>) permutation = [2, 0, 1]
  %empty2 = tensor.empty(): tensor<4x3xf32>
  %t2 = linalg.transpose ins(%arg1 : tensor<3x4xf32>)
      outs(%empty2 : tensor<4x3xf32>) permutation = [1, 0]
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d2, d1)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%t2, %t1 : tensor<4x3xf32>, tensor<2x3x4xf32>)
                outs(%empty : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %in1: f32, %out: f32):
                    %add = arith.addf %in, %in1 : f32
                    linalg.yield %add : f32
                  } -> tensor<2x3x4xf32>
  util.return %0 : tensor<2x3x4xf32>
}

// Verify that it first selects the correct transpose to propagate and then
// fuses the transpose on the broadcasted operand.

//   SINK-DAG: #[[$MAP:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
//   SINK-DAG: #[[$MAP1:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// SINK-LABEL: util.func public @propagate_transpose_down_through_multi_operand_elementwise
//  SINK-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<3x4x2xf32>
//  SINK-SAME:   %[[ARG1:[A-Za-z0-9]+]]: tensor<3x4xf32>
//       SINK:   %[[ELEM:.+]] = linalg.generic
//  SINK-SAME:     indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP1]]]
//  SINK-SAME:     ins(%[[ARG1]], %[[ARG0]] : tensor<3x4xf32>, tensor<3x4x2xf32>
//       SINK:     arith.addf
//       SINK:   %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[ELEM]] : tensor<3x4x2xf32>
//  SINK-SAME:                    outs({{.*}} : tensor<2x3x4xf32>)
//  SINK-SAME:                    permutation = [2, 0, 1]
//       SINK:   util.return %[[TRANSPOSE]] : tensor<2x3x4xf32>

// -----

util.func public @sink_transpose_down_to_broadcast_elementwise(%arg0: tensor<3x4x2xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x3x4xf32> {
  %empty = tensor.empty(): tensor<2x3x4xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<3x4x2xf32>)
      outs(%empty : tensor<2x3x4xf32>) permutation = [2, 0, 1]
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%transposed, %arg1 : tensor<2x3x4xf32>, tensor<2x4xf32>)
                outs(%empty : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %in1: f32, %out: f32):
                    %add = arith.addf %in, %in1 : f32
                    linalg.yield %add : f32
                  } -> tensor<2x3x4xf32>
  util.return %0 : tensor<2x3x4xf32>
}

// Verify that the transpose is fused rather than propagated because the
// broadcast operand would be affected by the transpose.

//   SINK-DAG: #[[$MAP:.+]] = affine_map<(d0, d1, d2) -> (d1, d2, d0)>
//   SINK-DAG: #[[$MAP1:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
//   SINK-DAG: #[[$MAP2:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// SINK-LABEL: util.func public @sink_transpose_down_to_broadcast_elementwise
//  SINK-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<3x4x2xf32>
//  SINK-SAME:   %[[ARG1:[A-Za-z0-9]+]]: tensor<2x4xf32>
//       SINK:   %[[ELEM:.+]] = linalg.generic
//  SINK-SAME:     indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP2]]]
//  SINK-SAME:     ins(%[[ARG0]], %[[ARG1]] : tensor<3x4x2xf32>, tensor<2x4xf32>
//       SINK:     arith.addf
//       SINK:   util.return %[[ELEM]] : tensor<2x3x4xf32>

// -----

util.func public @propagate_transpose_up_through_broadcast_elementwise(%arg0: tensor<2x3x4xf32>, %arg1: tensor<3x4xf32>) -> tensor<3x4x2xf32> {
  %empty = tensor.empty(): tensor<2x3x4xf32>
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%arg0, %arg1 : tensor<2x3x4xf32>, tensor<3x4xf32>)
                outs(%empty : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %in1: f32, %out: f32):
                    %add = arith.addf %in, %in1 : f32
                    linalg.yield %add : f32
                  } -> tensor<2x3x4xf32>
  %empty1 = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%0 : tensor<2x3x4xf32>)
      outs(%empty1 : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  util.return %transposed : tensor<3x4x2xf32>
}

//   BUBBLE-DAG: #[[$MAP:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
//   BUBBLE-DAG: #[[$MAP1:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// BUBBLE-LABEL: util.func public @propagate_transpose_up_through_broadcast_elementwise
//  BUBBLE-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<2x3x4xf32>
//  BUBBLE-SAME:   %[[ARG1:[A-Za-z0-9]+]]: tensor<3x4xf32>
//       BUBBLE:   %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[ARG0]] : tensor<2x3x4xf32>
//  BUBBLE-SAME:                    outs({{.*}} : tensor<3x4x2xf32>)
//  BUBBLE-SAME:                    permutation = [1, 2, 0]
//       BUBBLE:   %[[ELEM:.+]] = linalg.generic
//  BUBBLE-SAME:     indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP]]]
//  BUBBLE-SAME:     ins(%[[TRANSPOSE]], %[[ARG1]] : tensor<3x4x2xf32>, tensor<3x4xf32>
//       BUBBLE:     arith.addf
//       BUBBLE:   util.return %[[ELEM]] : tensor<3x4x2xf32>

// -----

util.func public @bubble_transpose_to_broadcast_elementwise(%arg0: tensor<2x3x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<3x4x2xf32> {
  %empty = tensor.empty(): tensor<2x3x4xf32>
  %0 = linalg.generic {indexing_maps = [
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d2)>,
                    affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
                iterator_types = ["parallel", "parallel", "parallel"]}
                ins(%arg0, %arg1 : tensor<2x3x4xf32>, tensor<2x4xf32>)
                outs(%empty : tensor<2x3x4xf32>) {
                  ^bb0(%in: f32, %in1: f32, %out: f32):
                    %add = arith.addf %in, %in1 : f32
                    linalg.yield %add : f32
                  } -> tensor<2x3x4xf32>
  %empty1 = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%0 : tensor<2x3x4xf32>)
      outs(%empty1 : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  util.return %transposed : tensor<3x4x2xf32>
}

// Verify that the transpose is fused rather than propagated because the
// broadcast operand would be affected by the transpose.

//   BUBBLE-DAG: #[[$MAP:.+]] = affine_map<(d0, d1, d2) -> (d2, d0, d1)>
//   BUBBLE-DAG: #[[$MAP1:.+]] = affine_map<(d0, d1, d2) -> (d2, d1)>
//   BUBBLE-DAG: #[[$MAP2:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// BUBBLE-LABEL: util.func public @bubble_transpose_to_broadcast_elementwise
//  BUBBLE-SAME:   %[[ARG0:[A-Za-z0-9]+]]: tensor<2x3x4xf32>
//  BUBBLE-SAME:   %[[ARG1:[A-Za-z0-9]+]]: tensor<2x4xf32>
//       BUBBLE:   %[[ELEM:.+]] = linalg.generic
//  BUBBLE-SAME:     indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP2]]]
//  BUBBLE-SAME:     ins(%[[ARG0]], %[[ARG1]] : tensor<2x3x4xf32>, tensor<2x4xf32>
//       BUBBLE:     arith.addf
//       BUBBLE:   util.return %[[ELEM]] : tensor<3x4x2xf32>

// -----

util.func public @bubble_transpose_v_from_attention(%q: tensor<2x10x4096x64xf16>, %k: tensor<2x10x4096x64xf16>, %quantized_v: tensor<2x10x4096x64xi32>, %quant_offset: tensor<10x64xi32>, %quant_scale: tensor<10x64xf32>, %scale: f16) -> tensor<2x10x4096x64xf16> {
  // Dequantize int-quantization of V
  %init_dequant = tensor.empty() : tensor<2x10x4096x64xf16>
  %v = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%quantized_v, %quant_offset, %quant_scale : tensor<2x10x4096x64xi32>, tensor<10x64xi32>, tensor<10x64xf32>) outs(%init_dequant : tensor<2x10x4096x64xf16>) {
  ^bb0(%in: i32, %in_0: i32, %in_1: f32, %out: f16):
      %19 = arith.addi %in, %in_0 : i32
      %20 = arith.sitofp %19 : i32 to f32
      %21 = arith.mulf %20, %in_1 : f32
      %22 = arith.truncf %21 : f32 to f16
      linalg.yield %22 : f16
  } -> tensor<2x10x4096x64xf16>

  // Attention with transposed V
  %init_attention = tensor.empty() : tensor<2x10x4096x64xf16>
  %attention = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> ()>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]> ins(%q, %k, %v, %scale : tensor<2x10x4096x64xf16>, tensor<2x10x4096x64xf16>, tensor<2x10x4096x64xf16>, f16) outs(%init_attention : tensor<2x10x4096x64xf16>) {
    ^bb0(%score: f16):
      iree_linalg_ext.yield %score: f16
  } -> tensor<2x10x4096x64xf16>
  util.return %attention : tensor<2x10x4096x64xf16>
}


// CHECK-DAG: #[[$MAP_Q:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>
// CHECK-DAG: #[[$MAP_K:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>
// CHECK-DAG: #[[$MAP_V:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d5, d4)>
// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> ()>
// CHECK-DAG: #[[$MAP_O:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>

// CHECK-LABEL:         util.func public @bubble_transpose_v_from_attention(
// CHECK-SAME:         %[[ARG0:.*]]: tensor<2x10x4096x64xf16>, %[[ARG1:.*]]: tensor<2x10x4096x64xf16>, %[[ARG2:.*]]: tensor<2x10x4096x64xi32>,
// CHECK-SAME:         %[[ARG3:.*]]: tensor<10x64xi32>, %[[ARG4:.*]]: tensor<10x64xf32>, %[[ARG5:.*]]: f16) -> tensor<2x10x4096x64xf16> {
// CHECK:         %[[EMPTY:.*]] = tensor.empty() : tensor<2x10x4096x64xf16>
// CHECK:         %[[DEQUANT_V:.+]] = linalg.generic
// CHECK-SAME:    ins(%[[ARG2]], %[[ARG3]], %[[ARG4]] : tensor<2x10x4096x64xi32>, tensor<10x64xi32>, tensor<10x64xf32>)
// CHECK-SAME:    outs(%{{.*}} : tensor<2x10x4096x64xf16>)
// CHECK:         %[[TRANS_V:.*]] = linalg.transpose ins(%[[DEQUANT_V]] : tensor<2x10x4096x64xf16>) outs({{.*}} : tensor<2x10x64x4096xf16>) permutation = [0, 1, 3, 2]
// CHECK:         %[[ATTN:.*]] = iree_linalg_ext.attention
// CHECK-SAME:    <indexing_maps = [#[[$MAP_Q]], #[[$MAP_K]], #[[$MAP_V]], #[[$MAP_S]], #[[$MAP_O]]]>
// CHECK-SAME:    ins(%[[ARG0]], %[[ARG1]], %[[TRANS_V]], %[[ARG5]] : tensor<2x10x4096x64xf16>, tensor<2x10x4096x64xf16>, tensor<2x10x64x4096xf16>, f16)
// CHECK-SAME:    outs(%[[EMPTY]] : tensor<2x10x4096x64xf16>)
// CHECK:         util.return %[[ATTN]] : tensor<2x10x4096x64xf16>

// -----

util.func public @dont_reshape_reduction(%arg0: tensor<16x4x4xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %empty1 = tensor.empty(): tensor<16x4x4xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<16x4x4xf32>)
      outs(%empty1 : tensor<16x4x4xf32>) permutation = [0, 2, 1]
  %collapse = tensor.collapse_shape %0 [[0], [1, 2]] : tensor<16x4x4xf32> into tensor<16x16xf32>
  %empty2 = tensor.empty(): tensor<16x16xf32>
  %1 = linalg.matmul ins(%collapse, %arg1: tensor<16x16xf32>, tensor<16x16xf32>)
                            outs(%empty2 : tensor<16x16xf32>) -> tensor<16x16xf32>

  util.return %1 : tensor<16x16xf32>
}
// APROP-LABEL: util.func public @dont_reshape_reduction
//       APROP:   %[[V0:.+]] = linalg.transpose
//       APROP:   %[[V1:.+]] = tensor.collapse_shape %[[V0]]
//       APROP:   %[[V2:.+]] = linalg.matmul ins(%[[V1]]
//       APROP:   util.return %[[V2]]

// -----

util.func @dont_propagate_edge_reshapes(%arg0: tensor<10x10x10xi32>) -> tensor<10x100xi32> {
  %collapsed = tensor.collapse_shape %arg0[[0, 1], [2]] : tensor<10x10x10xi32> into tensor<100x10xi32>
  %empty = tensor.empty() : tensor<10x100xi32>
  %transpose = linalg.transpose ins(%collapsed : tensor<100x10xi32>) outs(%empty : tensor<10x100xi32>) permutation = [1, 0]
  util.return %transpose : tensor<10x100xi32>
}
// CHECK-LABEL: util.func public @dont_propagate_edge_reshapes
//  CHECK-SAME:   %[[ARG0:[0-9a-zA-Z]+]]
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]]
//       CHECK:   %[[VAL:.+]] = linalg.transpose ins(%[[COLLAPSED]]
//       CHECK:   util.return %[[VAL]]
// ENABLE-EDGE-PROP-LABEL: util.func public @dont_propagate_edge_reshapes
//  ENABLE-EDGE-PROP-SAME:   %[[ARG0:[0-9a-zA-Z]+]]
//       ENABLE-EDGE-PROP:   %[[TRANSPOSED:.+]] = linalg.transpose ins(%[[ARG0]]
//       ENABLE-EDGE-PROP:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[TRANSPOSED]]
//       ENABLE-EDGE-PROP:   util.return %[[COLLAPSED]]

// -----

util.func public @dont_sink_through_edge_expand_shape(%arg0 : tensor<2x3x4xf32>) -> tensor<1x3x4x2xf32> {
  %empty = tensor.empty(): tensor<3x4x2xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x3x4xf32>)
      outs(%empty : tensor<3x4x2xf32>) permutation = [1, 2, 0]
  %expanded = tensor.expand_shape %transposed [[0, 1], [2], [3]] output_shape [1, 3, 4, 2] : tensor<3x4x2xf32> into tensor<1x3x4x2xf32>
  util.return %expanded : tensor<1x3x4x2xf32>
}
// SINK-LABEL: util.func public @dont_sink_through_edge_expand_shape
//       SINK:   %[[TRANSPOSE:.+]] = linalg.transpose
//       SINK:   %[[RES:.+]] = tensor.expand_shape %[[TRANSPOSE]]
//       SINK:   util.return %[[RES]] : tensor<1x3x4x2xf32>
// ENABLE-EDGE-PROP-LABEL: util.func public @dont_sink_through_edge_expand_shape
//       ENABLE-EDGE-PROP:   %[[EXP:.+]] = tensor.expand_shape
//       ENABLE-EDGE-PROP:   %[[RES:.+]] = linalg.transpose
//       ENABLE-EDGE-PROP:   util.return %[[RES]]

// -----

// Matmul generic transpose fusion.
#map_lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#map_rhs = affine_map<(d0, d1, d2) -> (d2, d1)>
#map_out = affine_map<(d0, d1, d2) -> (d0, d1)>
util.func public @fuse_transpose_through_generic_matmul(
  %lhs: tensor<16x32xf32>, %transposed_rhs: tensor<16x32xf32>) -> tensor<16x16xf32> {
  %empty = tensor.empty(): tensor<32x16xf32>
  %rhs = linalg.transpose ins(%transposed_rhs : tensor<16x32xf32>)
      outs(%empty : tensor<32x16xf32>) permutation = [1, 0]
  %init = tensor.empty(): tensor<16x16xf32>
  %cst = arith.constant 0.0 : f32
  %fill = linalg.fill ins(%cst : f32) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %matmul = linalg.generic {
      indexing_maps = [#map_lhs, #map_rhs, #map_out],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%lhs, %rhs : tensor<16x32xf32>, tensor<32x16xf32>)
      outs(%fill : tensor<16x16xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %mul = arith.mulf %a, %b : f32
      %add = arith.addf %c, %mul : f32
      linalg.yield %add : f32
  } -> tensor<16x16xf32>
  util.return %matmul : tensor<16x16xf32>
}
//   CHECK-DAG: #[[$MAP_LHS:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
//   CHECK-DAG: #[[$MAP_RHS_TRANSPOSED:.+]] = affine_map<(d0, d1, d2) -> (d1, d2)>
//   CHECK-DAG: #[[$MAP_OUT:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: util.func public @fuse_transpose_through_generic_matmul
//  CHECK-SAME:     %[[LHS:[a-zA-Z0-9]+]]: tensor<16x32xf32>
//  CHECK-SAME:     %[[TRANSPOSED_RHS:[a-zA-Z0-9]+]]: tensor<16x32xf32>
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[MATMUL:.+]] = linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$MAP_LHS]], #[[$MAP_RHS_TRANSPOSED]], #[[$MAP_OUT]]]
//  CHECK-SAME:     ins(%[[LHS]], %[[TRANSPOSED_RHS]] : tensor<16x32xf32>, tensor<16x32xf32>)
//       CHECK:   util.return %[[MATMUL]]

// -----

// Batch matmul generic transpose fusion.
#map_bmm_lhs = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map_bmm_rhs = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map_bmm_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
util.func public @fuse_transpose_through_generic_batch_matmul(
  %lhs: tensor<2x16x32xf32>, %transposed_rhs: tensor<2x16x32xf32>) -> tensor<2x16x16xf32> {
  %empty = tensor.empty(): tensor<2x32x16xf32>
  %rhs = linalg.transpose ins(%transposed_rhs : tensor<2x16x32xf32>)
      outs(%empty : tensor<2x32x16xf32>) permutation = [0, 2, 1]
  %init = tensor.empty(): tensor<2x16x16xf32>
  %cst = arith.constant 0.0 : f32
  %fill = linalg.fill ins(%cst : f32) outs(%init : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>
  %bmm = linalg.generic {
      indexing_maps = [#map_bmm_lhs, #map_bmm_rhs, #map_bmm_out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%lhs, %rhs : tensor<2x16x32xf32>, tensor<2x32x16xf32>)
      outs(%fill : tensor<2x16x16xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %mul = arith.mulf %a, %b : f32
      %add = arith.addf %c, %mul : f32
      linalg.yield %add : f32
  } -> tensor<2x16x16xf32>
  util.return %bmm : tensor<2x16x16xf32>
}
//   CHECK-DAG: #[[$MAP_BMM_LHS:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
//   CHECK-DAG: #[[$MAP_BMM_RHS_TRANSPOSED:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
//   CHECK-DAG: #[[$MAP_BMM_OUT:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
// CHECK-LABEL: util.func public @fuse_transpose_through_generic_batch_matmul
//  CHECK-SAME:     %[[LHS:[a-zA-Z0-9]+]]: tensor<2x16x32xf32>
//  CHECK-SAME:     %[[TRANSPOSED_RHS:[a-zA-Z0-9]+]]: tensor<2x16x32xf32>
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[BMM:.+]] = linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$MAP_BMM_LHS]], #[[$MAP_BMM_RHS_TRANSPOSED]], #[[$MAP_BMM_OUT]]]
//  CHECK-SAME:     ins(%[[LHS]], %[[TRANSPOSED_RHS]] : tensor<2x16x32xf32>, tensor<2x16x32xf32>)
//       CHECK:   util.return %[[BMM]]
// -----

// Generic reduction transpose fusion.
#map_red_in = affine_map<(d0, d1) -> (d0)>
#map_red_rhs = affine_map<(d0, d1) -> (d1, d0)>
#map_red_out = affine_map<(d0, d1) -> (d0)>
util.func public @fuse_transpose_through_generic_reduction(
  %lhs: tensor<4xf32>, %transposed_rhs: tensor<4x8xf32>) -> tensor<4xf32> {
  %empty = tensor.empty(): tensor<8x4xf32>
  %rhs = linalg.transpose ins(%transposed_rhs : tensor<4x8xf32>)
      outs(%empty : tensor<8x4xf32>) permutation = [1, 0]
  %init = tensor.empty(): tensor<4xf32>
  %reduce = linalg.generic {
      indexing_maps = [#map_red_in, #map_red_rhs, #map_red_out],
      iterator_types = ["parallel", "reduction"]}
      ins(%lhs, %rhs : tensor<4xf32>, tensor<8x4xf32>)
      outs(%init : tensor<4xf32>) {
    ^bb0(%a: f32, %b: f32, %acc: f32):
      %mul = arith.mulf %a, %b : f32
      %add = arith.addf %acc, %mul : f32
      linalg.yield %add : f32
  } -> tensor<4xf32>
  util.return %reduce : tensor<4xf32>
}
//   CHECK-DAG: #[[$MAP_RED_IN:.+]] = affine_map<(d0, d1) -> (d0)>
//   CHECK-DAG: #[[$MAP_RED_RHS:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: util.func public @fuse_transpose_through_generic_reduction
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[GEN:.+]] = linalg.generic
//  CHECK-SAME:     indexing_maps = [#[[$MAP_RED_IN]], #[[$MAP_RED_RHS]], #[[$MAP_RED_IN]]]
//  CHECK-SAME:     ins(%{{.*}}, %{{.*}} : tensor<4xf32>, tensor<4x8xf32>)
//       CHECK:   util.return %[[GEN]]

// -----

// Do not fuse transposes with multiple uses when it makes it less contiguous.
#map2 = affine_map<(d0, d1) -> (d0)>
#map3 = affine_map<(d0, d1) -> (d0, d1)>
util.func public @dont_fuse_transpose_through_generic_reduction(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<8x4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %0 = tensor.empty() : tensor<4x8xf32>
  %transposed = linalg.transpose ins(%arg2 : tensor<8x4xf32>) outs(%0 : tensor<4x8xf32>) permutation = [1, 0]
  %1 = tensor.empty() : tensor<4xf32>
  %2 = linalg.generic {indexing_maps = [#map2, #map3, #map2], iterator_types = ["parallel", "reduction"]} ins(%arg0, %transposed : tensor<4xf32>, tensor<4x8xf32>) outs(%1 : tensor<4xf32>) {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %3 = arith.mulf %in, %in_0 : f32
    %4 = arith.addf %out, %3 : f32
    linalg.yield %4 : f32
  } -> tensor<4xf32>
  %3 = linalg.generic {indexing_maps = [#map2, #map3, #map2], iterator_types = ["parallel", "reduction"]} ins(%arg1, %transposed : tensor<4xf32>, tensor<4x8xf32>) outs(%1 : tensor<4xf32>) {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %3 = arith.mulf %in, %in_0 : f32
    %4 = arith.addf %out, %3 : f32
    linalg.yield %4 : f32
  } -> tensor<4xf32>
  util.return %2, %3 : tensor<4xf32>, tensor<4xf32>
}
// CHECK-LABEL: util.func public @dont_fuse_transpose_through_generic_reduction
//       CHECK:   %[[TRANSPOSE:.+]] = linalg.transpose
//       CHECK:   %[[GEN:.+]] = linalg.generic
//  CHECK-SAME:     ins(%{{.*}}, %[[TRANSPOSE]] : tensor<4xf32>, tensor<4x8xf32>)
//       CHECK:   util.return %[[GEN]]

// -----

// For convolutions followed by elementwise and transpose, bubble the transpose through the elementwise op and fuse with the convolution output.
#map = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d1, d2 + d5 * 2, d3 + d6 * 2)>
#map1 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d0, d5, d6)>
#map2 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
util.func public @bubble_transpose_through_truncf_and_fuse_with_conv(
    %arg0: tensor<16x16x225x225xbf16>, %arg1: tensor<16x4x450x450xbf16>) -> tensor<16x2x2x4xbf16> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<16x4x2x2xf32>
  %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<16x4x2x2xf32>) -> tensor<16x4x2x2xf32>
  %2 = linalg.generic {indexing_maps = [#map, #map1, #map2],  iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%arg1, %arg0 : tensor<16x4x450x450xbf16>, tensor<16x16x225x225xbf16>) outs(%1 : tensor<16x4x2x2xf32>) {
  ^bb0(%in: bf16, %in_0: bf16, %out: f32):
    %6 = arith.extf %in : bf16 to f32
    %7 = arith.extf %in_0 : bf16 to f32
    %8 = arith.mulf %6, %7 : f32
    %9 = arith.addf %8, %out : f32
    linalg.yield %9 : f32
  } -> tensor<16x4x2x2xf32>
  %3 = tensor.empty() : tensor<16x4x2x2xbf16>
  %4 = linalg.generic {indexing_maps = [#map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%2 : tensor<16x4x2x2xf32>) outs(%3 : tensor<16x4x2x2xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %6 = arith.truncf %in : f32 to bf16
    linalg.yield %6 : bf16
  } -> tensor<16x4x2x2xbf16>
  %5 = tensor.empty() : tensor<16x2x2x4xbf16>
  %transposed = linalg.transpose ins(%4 : tensor<16x4x2x2xbf16>)
      outs(%5 : tensor<16x2x2x4xbf16>) permutation = [0, 2, 3, 1]
  util.return %transposed : tensor<16x2x2x4xbf16>
}

// With test-bubbling-only, transpose is bubbled through truncf but not yet fused with conv.
// Expected: Conv(CNHW: 16x4x2x2) → Transpose → Truncf(CHWN: 16x2x2x4)
// BUBBLE-LABEL: util.func public @bubble_transpose_through_truncf_and_fuse_with_conv
//       BUBBLE:   linalg.generic
//       BUBBLE:   } -> tensor<16x4x2x2xf32>
//       BUBBLE:   linalg.transpose
//       BUBBLE:   linalg.generic
//       BUBBLE:   } -> tensor<16x2x2x4xbf16>
//   BUBBLE-NOT:   linalg.transpose
//       BUBBLE:   util.return

// With enable-aggressive-propagation-through-conv, transpose is fully fused with conv.
// CONV-LABEL: util.func public @bubble_transpose_through_truncf_and_fuse_with_conv
//       CONV:   %[[CONV:.+]] = linalg.generic
//       CONV:   } -> tensor<16x2x2x4xf32>
//       CONV:   %[[TRUNCF:.+]] = linalg.generic
//  CONV-SAME:   ins(%[[CONV]] : tensor<16x2x2x4xf32>)
//       CONV:   } -> tensor<16x2x2x4xbf16>
//   CONV-NOT:   linalg.transpose
//       CONV:   util.return %[[TRUNCF]]

// -----

util.func public @sink_transpose_through_pad(%arg0: tensor<16x64x64x128xf16>) -> tensor<16x128x66x66xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %empty = tensor.empty() : tensor<16x128x64x64xf16>
  %transposed = linalg.transpose ins(%arg0 : tensor<16x64x64x128xf16>) outs(%empty : tensor<16x128x64x64xf16>) permutation = [0, 3, 1, 2]
  %padded = tensor.pad %transposed low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%arg1: index, %arg2: index, %arg3: index, %arg4: index):
    tensor.yield %cst : f16
  } : tensor<16x128x64x64xf16> to tensor<16x128x66x66xf16>
  util.return %padded : tensor<16x128x66x66xf16>
}
// With enable-sink-transpose-through-pad=true, transpose sinks through pad.
// SINK-PAD-LABEL: util.func public @sink_transpose_through_pad
//       SINK-PAD:   %[[PAD:.+]] = tensor.pad
//       SINK-PAD:   %[[TRANSPOSE:.+]] = linalg.transpose
//  SINK-PAD-SAME:     ins(%[[PAD]]
//       SINK-PAD:   util.return %[[TRANSPOSE]]

// Without the flag, transpose does not sink through pad.
// SINK-LABEL: util.func public @sink_transpose_through_pad
//       SINK:   %[[TRANSPOSE:.+]] = linalg.transpose
//       SINK:   %[[PAD:.+]] = tensor.pad %[[TRANSPOSE]]
//       SINK:   util.return %[[PAD]]

// -----

util.func public @sink_transpose_through_expand_shape_and_pad(%arg0: tensor<16x2x48x32x288xbf16>) -> tensor<16x3x96x4x48x32xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %empty = tensor.empty() : tensor<16x288x2x48x32xbf16>
  %transposed = linalg.transpose ins(%arg0 : tensor<16x2x48x32x288xbf16>) outs(%empty : tensor<16x288x2x48x32xbf16>) permutation = [0, 4, 1, 2, 3]
  %expanded = tensor.expand_shape %transposed [[0], [1, 2], [3], [4], [5]] output_shape [16, 3, 96, 2, 48, 32] : tensor<16x288x2x48x32xbf16> into tensor<16x3x96x2x48x32xbf16>
  %padded = tensor.pad %expanded low[0, 0, 0, 1, 0, 0] high[0, 0, 0, 1, 0, 0] {
  ^bb0(%arg1: index, %arg2: index, %arg3: index, %arg4: index, %arg5: index, %arg6: index):
    tensor.yield %cst : bf16
  } : tensor<16x3x96x2x48x32xbf16> to tensor<16x3x96x4x48x32xbf16>
  util.return %padded : tensor<16x3x96x4x48x32xbf16>
}
// With enable-sink-transpose-through-pad=true, transpose sinks through both
// expand_shape and pad.
// SINK-PAD-LABEL: util.func public @sink_transpose_through_expand_shape_and_pad
//       SINK-PAD:   %[[EXPAND:.+]] = tensor.expand_shape %arg0
//       SINK-PAD:   %[[PAD:.+]] = tensor.pad %[[EXPAND]]
//       SINK-PAD:   %[[TRANSPOSE:.+]] = linalg.transpose
//  SINK-PAD-SAME:     ins(%[[PAD]]
//       SINK-PAD:   util.return %[[TRANSPOSE]]

// Without the flag, transpose sinks through expand_shape but not pad.
// SINK-LABEL: util.func public @sink_transpose_through_expand_shape_and_pad
//       SINK:   %[[EXPAND:.+]] = tensor.expand_shape %arg0
//       SINK:   %[[TRANSPOSE:.+]] = linalg.transpose
//  SINK-SAME:     ins(%[[EXPAND]]
//       SINK:   %[[PAD:.+]] = tensor.pad %[[TRANSPOSE]]
//       SINK:   util.return %[[PAD]]

// -----

util.func public @sink_transpose_through_dynamic_expand_shape(
    %arg0: tensor<?x?xf32>, %sz0: index, %sz1: index, %sz2: index)
    -> tensor<?x?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dim0 = tensor.dim %arg0, %c0 : tensor<?x?xf32>
  %dim1 = tensor.dim %arg0, %c1 : tensor<?x?xf32>
  %empty = tensor.empty(%dim1, %dim0) : tensor<?x?xf32>
  %transposed = linalg.transpose ins(%arg0 : tensor<?x?xf32>)
      outs(%empty : tensor<?x?xf32>) permutation = [1, 0]
  %expanded = tensor.expand_shape %transposed [[0, 1], [2]]
      output_shape [%sz0, %sz1, %sz2] : tensor<?x?xf32> into tensor<?x?x?xf32>
  util.return %expanded : tensor<?x?x?xf32>
}

// Test sinking transpose through expand_shape with fully dynamic expansion,
// verifying proper output_shape handling in the pattern.
// ENABLE-EDGE-PROP-LABEL: util.func public @sink_transpose_through_dynamic_expand_shape
//  ENABLE-EDGE-PROP-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<?x?xf32>
//  ENABLE-EDGE-PROP-SAME:   %[[SZ0:[a-zA-Z0-9]+]]: index
//  ENABLE-EDGE-PROP-SAME:   %[[SZ1:[a-zA-Z0-9]+]]: index
//  ENABLE-EDGE-PROP-SAME:   %[[SZ2:[a-zA-Z0-9]+]]: index
//       ENABLE-EDGE-PROP:   %[[EXPAND:.+]] = tensor.expand_shape %[[ARG0]] {{\[\[}}0], [1, 2]]
//  ENABLE-EDGE-PROP-SAME:       output_shape [%[[SZ2]], %[[SZ0]], %[[SZ1]]]
//  ENABLE-EDGE-PROP-SAME:       tensor<?x?xf32> into tensor<?x?x?xf32>
//       ENABLE-EDGE-PROP:   %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[EXPAND]] : tensor<?x?x?xf32>)
//  ENABLE-EDGE-PROP-SAME:       permutation = [1, 2, 0]
//       ENABLE-EDGE-PROP:   util.return %[[TRANSPOSE]] : tensor<?x?x?xf32>
