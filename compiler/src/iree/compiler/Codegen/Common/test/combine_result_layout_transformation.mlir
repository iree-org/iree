// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-combine-result-layout-transformation{scope=dispatch},canonicalize,cse))" \
// RUN:   -split-input-file %s | FileCheck %s --check-prefixes=DISPATCH-SCOPE
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-combine-result-layout-transformation{scope=workgroup},canonicalize,cse))" \
// RUN:   -split-input-file %s | FileCheck %s --check-prefixes=WORKGROUP-SCOPE
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-combine-result-layout-transformation{scope=dispatch-reshape},canonicalize,cse))" \
// RUN:   -split-input-file %s | FileCheck %s --check-prefixes=RESHAPE-SCOPE
// Scalarize the index transformations to show that the per-group fold keeps
// the lowered body division-free, while a global `delinearize_index` over a
// dynamic shape would scalarize to runtime-divisor `arith.divsi`/`remsi`.
// Gated on the EXPAND prefix.
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-combine-result-layout-transformation{scope=dispatch},canonicalize,cse,affine-expand-index-ops,canonicalize,cse))" \
// RUN:   -split-input-file %s | FileCheck %s --check-prefixes=EXPAND

func.func @fold_collapse_shape_op(%source : tensor<2x4x16xf32>, %result : memref<8x16xf32>) {
  %collapse = tensor.collapse_shape %source [[0, 1], [2]] : tensor<2x4x16xf32> into tensor<8x16xf32>
  iree_codegen.store_to_buffer %collapse, %result : tensor<8x16xf32> into memref<8x16xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_collapse_shape_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[TRUE:.+]] = arith.constant true
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<8x16xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index):
//       DISPATCH-SCOPE:     %[[LINEARIZE:.+]] = affine.linearize_index
//  DISPATCH-SCOPE-SAME:       [%[[IDX0]], %[[IDX1]]] by (2, 4)
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[LINEARIZE]], %[[IDX2]], %[[TRUE]]
//       DISPATCH-SCOPE:   } : tensor<2x4x16xf32> into tensor<8x16xf32> -> tensor<8x16xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<8x16xf32> into memref<8x16xf32>

// -----

func.func @fold_expand_shape_op(%source : tensor<8x16xf32>, %result : memref<2x4x16xf32>) {
  %expand = tensor.expand_shape %source [[0, 1], [2]] output_shape [2, 4, 16] : tensor<8x16xf32> into tensor<2x4x16xf32>
  iree_codegen.store_to_buffer %expand, %result : tensor<2x4x16xf32> into memref<2x4x16xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_expand_shape_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[TRUE:.+]] = arith.constant true
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<2x4x16xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       DISPATCH-SCOPE:     %[[DELINEARIZE:.+]]:2 = affine.delinearize_index %[[IDX0]] into (2, 4)
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[DELINEARIZE]]#0, %[[DELINEARIZE]]#1, %[[IDX1]], %[[TRUE]]
//       DISPATCH-SCOPE:   } : tensor<8x16xf32> into tensor<2x4x16xf32> -> tensor<2x4x16xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<2x4x16xf32> into memref<2x4x16xf32>

// -----

// Verify that expand_shape from rank-0 (scalar) does not fold into map_store,
// because map_store requires non-zero rank input.
func.func @no_fold_rank0_expand_shape_op(%source : tensor<f32>, %result : memref<1x1x1xf32>) {
  %expand = tensor.expand_shape %source [] output_shape [1, 1, 1] : tensor<f32> into tensor<1x1x1xf32>
  iree_codegen.store_to_buffer %expand, %result : tensor<1x1x1xf32> into memref<1x1x1xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @no_fold_rank0_expand_shape_op
//       DISPATCH-SCOPE:   tensor.expand_shape
//   DISPATCH-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

// Verify that collapse_shape to rank-0 (scalar) does not fold into map_store,
// because the delinearization would produce no indices.
func.func @no_fold_rank0_collapse_shape_op(%source : tensor<1x1x1xf32>, %result : memref<f32>) {
  %collapse = tensor.collapse_shape %source [] : tensor<1x1x1xf32> into tensor<f32>
  iree_codegen.store_to_buffer %collapse, %result : tensor<f32> into memref<f32>
  return
}
// DISPATCH-SCOPE-LABEL: @no_fold_rank0_collapse_shape_op
//       DISPATCH-SCOPE:   tensor.collapse_shape
//   DISPATCH-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

func.func @fold_transpose_op(%source : tensor<2x4x16xf32>, %result : memref<4x16x2xf32>) {
  %init = tensor.empty() : tensor<4x16x2xf32>
  %transposed = linalg.transpose ins(%source : tensor<2x4x16xf32>) outs(%init : tensor<4x16x2xf32>) permutation = [1, 2, 0]
  iree_codegen.store_to_buffer %transposed, %result : tensor<4x16x2xf32> into memref<4x16x2xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_transpose_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[TRUE:.+]] = arith.constant true
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<4x16x2xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index):
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[IDX1]], %[[IDX2]], %[[IDX0]], %[[TRUE]]
//       DISPATCH-SCOPE:   } : tensor<2x4x16xf32> into tensor<4x16x2xf32> -> tensor<4x16x2xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<4x16x2xf32> into memref<4x16x2xf32>

// -----

func.func @fold_transpose_generic_op(%source : tensor<2x4x16xf32>, %result : memref<4x16x2xf32>) {
  %init = tensor.empty() : tensor<4x16x2xf32>
  %transposed = linalg.generic {
    indexing_maps = [
      affine_map<(d0, d1, d2) -> (d2, d0, d1)>,
      affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    ],
    iterator_types = ["parallel", "parallel", "parallel"]
  } ins(%source : tensor<2x4x16xf32>) outs(%init : tensor<4x16x2xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x16x2xf32>
  iree_codegen.store_to_buffer %transposed, %result : tensor<4x16x2xf32> into memref<4x16x2xf32>
  return
}
// The transpose generic is specialized to linalg.transpose by
// simplifyComplexRelayoutOps, then folded into map_store.
// DISPATCH-SCOPE-LABEL: @fold_transpose_generic_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[TRUE:.+]] = arith.constant true
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<4x16x2xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index):
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[IDX1]], %[[IDX2]], %[[IDX0]], %[[TRUE]]
//       DISPATCH-SCOPE:   } : tensor<2x4x16xf32> into tensor<4x16x2xf32> -> tensor<4x16x2xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<4x16x2xf32> into memref<4x16x2xf32>

// -----

func.func @fold_extract_slice_op(%source : tensor<64xf32>, %result : memref<63xf32>) {
  %slice = tensor.extract_slice %source[0] [63] [1] : tensor<64xf32> to tensor<63xf32>
  iree_codegen.store_to_buffer %slice, %result : tensor<63xf32> into memref<63xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_extract_slice_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[C63:.+]] = arith.constant 63 : index
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<63xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index):
//       DISPATCH-SCOPE:     %[[MASK:.+]] = arith.cmpi ult, %[[IDX0]], %[[C63]]
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[IDX0]], %[[MASK]]
//       DISPATCH-SCOPE:   } : tensor<64xf32> into tensor<63xf32> -> tensor<63xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<63xf32> into memref<63xf32>

// -----

func.func @no_fold_offset_extract_slice_op(%source : tensor<64xf32>, %result : memref<4xf32>) {
  %slice = tensor.extract_slice %source[42] [4] [1] : tensor<64xf32> to tensor<4xf32>
  iree_codegen.store_to_buffer %slice, %result : tensor<4xf32> into memref<4xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @no_fold_offset_extract_slice_op
//       DISPATCH-SCOPE:   tensor.extract_slice
//   DISPATCH-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

func.func @no_fold_strided_extract_slice_op(%source : tensor<64xf32>, %result : memref<16xf32>) {
  %slice = tensor.extract_slice %source[0] [16] [4] : tensor<64xf32> to tensor<16xf32>
  iree_codegen.store_to_buffer %slice, %result : tensor<16xf32> into memref<16xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @no_fold_strided_extract_slice_op
//       DISPATCH-SCOPE:   tensor.extract_slice
//   DISPATCH-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

func.func @fold_pad_op(%source : tensor<120x250xf32>, %result : memref<128x256xf32>) {
  %cst = arith.constant 0.0 : f32
  %padded = tensor.pad %source low[1, 2] high[7, 4] {
  ^bb0(%arg0: index, %arg1: index):
    tensor.yield %cst : f32
  } : tensor<120x250xf32> to tensor<128x256xf32>
  iree_codegen.store_to_buffer %padded, %result : tensor<128x256xf32> into memref<128x256xf32>
  return
}
//       DISPATCH-SCOPE: #[[$MAP:.+]] = affine_map<(d0) -> (256, d0 + 64)>
//       DISPATCH-SCOPE: #[[$MAP1:.+]] = affine_map<(d0) -> (128, d0 + 1)>
//       DISPATCH-SCOPE: #[[$MAP2:.+]] = affine_map<(d0) -> (121, d0 + 1)>
// DISPATCH-SCOPE-LABEL: @fold_pad_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[PAD_VAL:.+]] = arith.constant 0.000000e+00 : f32
//   DISPATCH-SCOPE-DAG:   %[[TRUE:.+]] = arith.constant true
//   DISPATCH-SCOPE-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   DISPATCH-SCOPE-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   DISPATCH-SCOPE-DAG:   %[[C2:.+]] = arith.constant 2 : index
//   DISPATCH-SCOPE-DAG:   %[[C252:.+]] = arith.constant 252 : index
//   DISPATCH-SCOPE-DAG:   %[[C256:.+]] = arith.constant 256 : index
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<128x256xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[TRUE]]
//       DISPATCH-SCOPE:   } : tensor<120x250xf32> into tensor<128x256xf32> -> tensor<128x256xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]]

// Low padding for dimension 0

//       DISPATCH-SCOPE:   scf.forall (%[[WG_LOOP0_IV0:.+]], %[[WG_LOOP0_IV1:.+]]) = (0, 0) to (1, 256) step (1, 64) {
//       DISPATCH-SCOPE:     %[[WG_TILE0_UB1:.+]] = affine.min #[[$MAP]](%[[WG_LOOP0_IV1]])
//       DISPATCH-SCOPE:     scf.for %[[LOW0_IDX1:.+]] = %[[WG_LOOP0_IV1]] to %[[WG_TILE0_UB1]] step %[[C1]] {
//  DISPATCH-SCOPE-NEXT:       memref.store %[[PAD_VAL]], %[[RESULT]][%[[C0]], %[[LOW0_IDX1]]] : memref<128x256xf32>
//       DISPATCH-SCOPE:     }
//       DISPATCH-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}

// High padding for dimension 0

//       DISPATCH-SCOPE:   scf.forall (%[[WG_LOOP1_IV0:.+]], %[[WG_LOOP1_IV1:.+]]) = (121, 0) to (128, 256) step (1, 64) {
//   DISPATCH-SCOPE-DAG:     %[[WG_TILE1_UB0:.+]] = affine.min #[[$MAP1]](%[[WG_LOOP1_IV0]])
//   DISPATCH-SCOPE-DAG:     %[[WG_TILE1_UB1:.+]] = affine.min #[[$MAP]](%[[WG_LOOP1_IV1]])
//       DISPATCH-SCOPE:     scf.for %[[HIGH0_IDX0:.+]] = %[[WG_LOOP1_IV0]] to %[[WG_TILE1_UB0]] step %[[C1]] {
//       DISPATCH-SCOPE:       scf.for %[[HIGH0_IDX1:.+]] = %[[WG_LOOP1_IV1]] to %[[WG_TILE1_UB1]] step %[[C1]] {
//  DISPATCH-SCOPE-NEXT:         memref.store %[[PAD_VAL]], %[[RESULT]][%[[HIGH0_IDX0]], %[[HIGH0_IDX1]]] : memref<128x256xf32>
//       DISPATCH-SCOPE:       }
//       DISPATCH-SCOPE:     }
//       DISPATCH-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}

// Low padding for dimension 1. It only spans the unpadded range [1, 121) of
// dimension 0, so it does not overlap with the padding loops of dimension 0.

//       DISPATCH-SCOPE:   scf.forall (%[[WG_LOOP2_IV0:.+]], %[[WG_LOOP2_IV1:.+]]) = (1, 0) to (121, 2) step (1, 64) {
//   DISPATCH-SCOPE-DAG:     %[[WG_TILE2_UB0:.+]] = affine.min #[[$MAP2]](%[[WG_LOOP2_IV0]])
//       DISPATCH-SCOPE:     scf.for %[[LOW1_IDX0:.+]] = %[[WG_LOOP2_IV0]] to %[[WG_TILE2_UB0]] step %[[C1]] {
//       DISPATCH-SCOPE:       scf.for %[[LOW1_IDX1:.+]] = %[[C0]] to %[[C2]] step %[[C1]] {
//  DISPATCH-SCOPE-NEXT:         memref.store %[[PAD_VAL]], %[[RESULT]][%[[LOW1_IDX0]], %[[LOW1_IDX1]]] : memref<128x256xf32>
//       DISPATCH-SCOPE:       }
//       DISPATCH-SCOPE:     }
//       DISPATCH-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}

// High padding for dimension 1, also only over the unpadded range of dimension 0.

//       DISPATCH-SCOPE:   scf.forall (%[[WG_LOOP3_IV0:.+]], %[[WG_LOOP3_IV1:.+]]) = (1, 252) to (121, 256) step (1, 64) {
//   DISPATCH-SCOPE-DAG:     %[[WG_TILE3_UB0:.+]] = affine.min #[[$MAP2]](%[[WG_LOOP3_IV0]])
//       DISPATCH-SCOPE:     scf.for %[[HIGH1_IDX0:.+]] = %[[WG_LOOP3_IV0]] to %[[WG_TILE3_UB0]] step %[[C1]] {
//       DISPATCH-SCOPE:       scf.for %[[HIGH1_IDX1:.+]] = %[[C252]] to %[[C256]] step %[[C1]] {
//  DISPATCH-SCOPE-NEXT:         memref.store %[[PAD_VAL]], %[[RESULT]][%[[HIGH1_IDX0]], %[[HIGH1_IDX1]]] : memref<128x256xf32>
//       DISPATCH-SCOPE:       }
//       DISPATCH-SCOPE:     }
//       DISPATCH-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
// -----

func.func @fold_unpack_op(%source : tensor<?x?x128x128xf32>, %result : memref<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = memref.dim %result, %c0 : memref<?x?xf32>
  %d1 = memref.dim %result, %c1 : memref<?x?xf32>
  %dest = tensor.empty(%d0, %d1) : tensor<?x?xf32>
  %unpack = linalg.unpack %source
      outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [128, 128]
      into %dest : tensor<?x?x128x128xf32> -> tensor<?x?xf32>
  iree_codegen.store_to_buffer %unpack, %result : tensor<?x?xf32> into memref<?x?xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_unpack_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   DISPATCH-SCOPE-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   DISPATCH-SCOPE-DAG:   %[[RES_D0:.+]] = memref.dim %[[RESULT]], %[[C0]] : memref<?x?xf32>
//   DISPATCH-SCOPE-DAG:   %[[RES_D1:.+]] = memref.dim %[[RESULT]], %[[C1]] : memref<?x?xf32>
//   DISPATCH-SCOPE-DAG:   %[[SRC_D0:.+]] = tensor.dim %[[SOURCE]], %[[C0]] : tensor<?x?x128x128xf32>
//   DISPATCH-SCOPE-DAG:   %[[SRC_D1:.+]] = tensor.dim %[[SOURCE]], %[[C1]] : tensor<?x?x128x128xf32>
//   DISPATCH-SCOPE-DAG:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty(%[[RES_D0]], %[[RES_D1]]) : tensor<?x?xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index, %[[IDX3:.+]]: index):
// Each collapsed dimension folds independently, so the merge factors stay
// per-group rather than going through one global linearize + delinearize.
//       DISPATCH-SCOPE:     %[[LIN0:.+]] = affine.linearize_index disjoint
//  DISPATCH-SCOPE-SAME:       [%[[IDX0]], %[[IDX2]]] by (%[[SRC_D0]], 128)
//       DISPATCH-SCOPE:     %[[LIN1:.+]] = affine.linearize_index disjoint
//  DISPATCH-SCOPE-SAME:       [%[[IDX1]], %[[IDX3]]] by (%[[SRC_D1]], 128)
//       DISPATCH-SCOPE:     %[[BOUND0:.+]] = arith.cmpi ult, %[[LIN0]], %[[RES_D0]]
//       DISPATCH-SCOPE:     %[[BOUND1:.+]] = arith.cmpi ult, %[[LIN1]], %[[RES_D1]]
//       DISPATCH-SCOPE:     %[[MASK:.+]] = arith.andi %[[BOUND0]], %[[BOUND1]] : i1
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[LIN0]], %[[LIN1]], %[[MASK]]
//       DISPATCH-SCOPE:   } : tensor<?x?x128x128xf32> into tensor<?x?xf32> -> tensor<?x?xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<?x?xf32> into memref<?x?xf32>

// -----

// Dynamic-shape companion of @fold_pack_op. Mirrors @fold_unpack_op's
// 2-reassociation-group shape (dim -> dynamic-outer + 128-tile), but going
// the other way -- exercises the expand-case per-group `delinearize_index`
// path on dimensions that don't canonicalize away (the case the pre-PR
// global linearize + delinearize would have scalarized to a per-element
// dynamic integer division).
func.func @fold_pack_op_dynamic(%source : tensor<?x?xf32>, %result : memref<?x?x128x128xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f32
  %d0 = memref.dim %result, %c0 : memref<?x?x128x128xf32>
  %d1 = memref.dim %result, %c1 : memref<?x?x128x128xf32>
  %dest = tensor.empty(%d0, %d1) : tensor<?x?x128x128xf32>
  %pack = linalg.pack %source padding_value(%cst : f32)
      outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [128, 128]
      into %dest : tensor<?x?xf32> -> tensor<?x?x128x128xf32>
  iree_codegen.store_to_buffer %pack, %result : tensor<?x?x128x128xf32> into memref<?x?x128x128xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_pack_op_dynamic
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   DISPATCH-SCOPE-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   DISPATCH-SCOPE-DAG:   %[[RES_D0:.+]] = memref.dim %[[RESULT]], %[[C0]] : memref<?x?x128x128xf32>
//   DISPATCH-SCOPE-DAG:   %[[RES_D1:.+]] = memref.dim %[[RESULT]], %[[C1]] : memref<?x?x128x128xf32>
//   DISPATCH-SCOPE-DAG:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty(%[[RES_D0]], %[[RES_D1]]) : tensor<?x?x128x128xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
// Each expanded dimension folds independently, so the split factors stay
// per-group rather than going through one global linearize + delinearize.
//       DISPATCH-SCOPE:     %[[DELIN0:.+]]:2 = affine.delinearize_index %[[IDX0]] into (%[[RES_D0]], 128)
//       DISPATCH-SCOPE:     %[[DELIN1:.+]]:2 = affine.delinearize_index %[[IDX1]] into (%[[RES_D1]], 128)
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[DELIN0]]#0, %[[DELIN1]]#0, %[[DELIN0]]#1, %[[DELIN1]]#1
//       DISPATCH-SCOPE:   } : tensor<?x?xf32> into tensor<?x?x128x128xf32> -> tensor<?x?x128x128xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<?x?x128x128xf32> into memref<?x?x128x128xf32>

// -----

func.func @fold_pack_op(%source : tensor<250x250xf32>, %result : memref<2x2x128x128xf32>) {
  %cst = arith.constant 0.0 : f32
  %dest = tensor.empty() : tensor<2x2x128x128xf32>
  %unpack = linalg.pack %source padding_value(%cst : f32)
      outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [128, 128]
      into %dest : tensor<250x250xf32> -> tensor<2x2x128x128xf32>
  iree_codegen.store_to_buffer %unpack, %result : tensor<2x2x128x128xf32> into memref<2x2x128x128xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @fold_pack_op
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//   DISPATCH-SCOPE-DAG:   %[[TRUE:.+]] = arith.constant true
//       DISPATCH-SCOPE:   %[[MAP_SCATTER_DEST:.+]] = tensor.empty() : tensor<2x2x128x128xf32>
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  DISPATCH-SCOPE-SAME:     %[[SOURCE]] into %[[MAP_SCATTER_DEST]] {
//  DISPATCH-SCOPE-NEXT:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       DISPATCH-SCOPE:     %[[DELINEARIZE0:.+]]:2 = affine.delinearize_index %[[IDX0]]
//  DISPATCH-SCOPE-SAME:       into (2, 128)
//       DISPATCH-SCOPE:     %[[DELINEARIZE1:.+]]:2 = affine.delinearize_index %[[IDX1]]
//  DISPATCH-SCOPE-SAME:       into (2, 128)
//       DISPATCH-SCOPE:     iree_linalg_ext.yield %[[DELINEARIZE0]]#0, %[[DELINEARIZE1]]#0, %[[DELINEARIZE0]]#1, %[[DELINEARIZE1]]#1, %[[TRUE]]
//       DISPATCH-SCOPE:   } : tensor<250x250xf32> into tensor<2x2x128x128xf32> -> tensor<2x2x128x128xf32>
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]], %[[RESULT]] : tensor<2x2x128x128xf32> into memref<2x2x128x128xf32>

// -----

func.func @propagate_relayout_ops(%source : tensor<?x?x128x128xf32>,
                                  %result : memref<?xf16>,
                                  %size0: index, %size1: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dest = tensor.empty(%size0, %size1) : tensor<?x?xf32>
  %unpack = linalg.unpack %source
      outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [128, 128]
      into %dest : tensor<?x?x128x128xf32> -> tensor<?x?xf32>
  %collapse = tensor.collapse_shape %unpack [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
  %flat_size = arith.muli %size0, %size1 : index
  %init = tensor.empty(%flat_size) : tensor<?xf16>
  %compute_op = linalg.generic
      {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
       iterator_types = ["parallel"]}
       ins(%collapse : tensor<?xf32>) outs(%init : tensor<?xf16>) {
  ^bb0(%in: f32, %out: f16):
    %trunc = arith.truncf %in : f32 to f16
    linalg.yield %trunc : f16
  } -> tensor<?xf16>
  iree_codegen.store_to_buffer %compute_op, %result : tensor<?xf16> into memref<?xf16>
  return
}
// DISPATCH-SCOPE-LABEL: @propagate_relayout_ops
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//       DISPATCH-SCOPE:   %[[INIT:.+]] = tensor.empty{{.*}} : tensor<?x?x128x128xf16>
//       DISPATCH-SCOPE:   %[[COMPUTE_OP:.+]] = linalg.generic
//  DISPATCH-SCOPE-SAME:     ins(%[[SOURCE]] : tensor<?x?x128x128xf32>)
//  DISPATCH-SCOPE-SAME:     outs(%[[INIT]] : tensor<?x?x128x128xf16>)
//       DISPATCH-SCOPE:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store %[[COMPUTE_OP]]
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer %[[MAP_SCATTER]]

// WORKGROUP-SCOPE-LABEL: @propagate_relayout_ops
//       WORKGROUP-SCOPE: linalg.generic {{.*}} outs(%{{.*}} : tensor<?xf16>) {

// -----

func.func @insert_in_workgroup_forall(%2 : tensor<32xbf16>, %3 : tensor<32xbf16>, %9 : tensor<10xbf16>) -> (tensor<32xbf16>, tensor<32xbf16>) {
  %6:2 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg2 = %2, %arg3 = %3) -> (tensor<32xbf16>, tensor<32xbf16>) {
    %extract = tensor.extract_slice %9 [0] [8] [1] : tensor<10xbf16> to tensor<8xbf16>
    %extract_0 = tensor.extract_slice %9 [0] [7] [1] : tensor<10xbf16> to tensor<7xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %extract into %arg2[%arg0] [8] [1] : tensor<8xbf16> into tensor<32xbf16>
      tensor.parallel_insert_slice %extract_0 into %arg3[%arg0] [7] [1] : tensor<7xbf16> into tensor<32xbf16>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  return %6#0, %6#1 : tensor<32xbf16>, tensor<32xbf16>
}

//   WORKGROUP-SCOPE-LABEL: @insert_in_workgroup_forall
//         WORKGROUP-SCOPE:   scf.forall
// WORKGROUP-SCOPE-COUNT-2:     iree_linalg_ext.map_store
//         WORKGROUP-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<x>]}

// -----

func.func @no_insert_reshape_only(%2 : tensor<196608x35xbf16>, %9 : tensor<8x16x1x16xbf16>) -> tensor<196608x35xbf16> {
  %6 = scf.forall (%arg0, %arg1) = (0, 0) to (196608, 35) step (128, 16) shared_outs(%arg2 = %2) -> tensor<196608x35xbf16> {
    %collapsed = tensor.collapse_shape %9 [[0, 1], [2, 3]] : tensor<8x16x1x16xbf16> into tensor<128x16xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %collapsed into %arg2[%arg0, %arg1] [128, 16] [1, 1] : tensor<128x16xbf16> into tensor<196608x35xbf16>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return %6  : tensor<196608x35xbf16>
}

// WORKGROUP-SCOPE-LABEL: @no_insert_reshape_only
//   WORKGROUP-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

func.func @no_insert_in_non_workgroup_forall(%2 : tensor<32xbf16>, %9 : tensor<10xbf16>) -> tensor<32xbf16>{
  %6 = scf.forall (%arg0) = (0) to (32) step (8) shared_outs(%arg2 = %2) -> (tensor<32xbf16>) {
    %extract = tensor.extract_slice %9 [0] [8] [1] : tensor<10xbf16> to tensor<8xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %extract into %arg2[%arg0] [8] [1] : tensor<8xbf16> into tensor<32xbf16>
    }
  } {mapping = [#gpu.thread<linear_dim_0>]}
  return %6 : tensor<32xbf16>
}
// WORKGROUP-SCOPE-LABEL: @no_insert_in_non_workgroup_forall
//   WORKGROUP-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

func.func @workgroup_and_dispatch_scope(%arg0 : tensor<32xbf16>, %arg1 : tensor<10xbf16>, %arg2 : memref<20xbf16>) {
  %0 = tensor.empty() : tensor<32xbf16>
  %1 = scf.forall (%arg3) = (0) to (32) step (8) shared_outs(%arg4 = %0) -> tensor<32xbf16> {
    %extract = tensor.extract_slice %arg1 [0] [8] [1] : tensor<10xbf16> to tensor<8xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %extract into %arg4[%arg3] [8] [1] : tensor<8xbf16> into tensor<32xbf16>
    }
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  %barrier = util.optimization_barrier %1 : tensor<32xbf16>
  %extract = tensor.extract_slice %barrier [0] [20] [1] : tensor<32xbf16> to tensor<20xbf16>
  iree_codegen.store_to_buffer %extract, %arg2 : tensor<20xbf16> into memref<20xbf16>
  return
}

// DISPATCH-SCOPE-LABEL: @workgroup_and_dispatch_scope
//       DISPATCH-SCOPE:   scf.forall
//       DISPATCH-SCOPE:     tensor.extract_slice
//       DISPATCH-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<x>]}
//       DISPATCH-SCOPE:   iree_linalg_ext.map_store

// WORKGROUP-SCOPE-LABEL: @workgroup_and_dispatch_scope
//       WORKGROUP-SCOPE:   scf.forall
//       WORKGROUP-SCOPE:     iree_linalg_ext.map_store
//       WORKGROUP-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<x>]}
//   WORKGROUP-SCOPE-NOT:   iree_linalg_ext.map_store
//       WORKGROUP-SCOPE:   tensor.extract_slice

// -----

// Tests that the consumer fusion pattern stops after fusion fails, and the
// consumer ops are not added back to the worklist (more context in #21622).

#map = affine_map<(d0) -> (d0 * 8)>
func.func @consumer_unfusable_due_to_init(%arg0: tensor<?xi32>, %arg1: tensor<?xi32>) -> tensor<?xi32> {
  %c0 = arith.constant 0 : index
  %1 = scf.forall (%arg2) in (64) shared_outs(%arg3 = %arg1) -> (tensor<?xi32>) {
    %2 = affine.apply #map(%arg2)
    %extracted_slice = tensor.extract_slice %arg0[%2] [8] [1] : tensor<?xi32> to tensor<8xi32>
    %extracted_slice0 = tensor.extract_slice %arg3[%2] [8] [1] : tensor<?xi32> to tensor<8xi32>
    %copied = linalg.copy ins(%extracted_slice : tensor<8xi32>) outs(%extracted_slice0 : tensor<8xi32>) -> tensor<8xi32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %copied into %arg3[%2] [8] [1] : tensor<8xi32> into tensor<?xi32>
    }
  }
  %barrier = util.optimization_barrier %1 : tensor<?xi32>
  %dim = tensor.dim %barrier, %c0 : tensor<?xi32>
  %empty = tensor.empty(%dim) : tensor<?xi32>
  %consumer = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%1 : tensor<?xi32>) outs(%empty : tensor<?xi32>) {
  ^bb0(%in: i32, %out: i32):
    %add = arith.addi %in, %in : i32
    linalg.yield %add : i32
  } -> tensor<?xi32>
  return %consumer : tensor<?xi32>
}

// DISPATCH-SCOPE-LABEL: func @consumer_unfusable_due_to_init
//       DISPATCH-SCOPE:   scf.forall
//       DISPATCH-SCOPE:     linalg.copy
//       DISPATCH-SCOPE:     scf.forall.in_parallel
//       DISPATCH-SCOPE:       tensor.parallel_insert_slice
//       DISPATCH-SCOPE:   linalg.generic

// -----

// Test that unpack without padding, so map_store doesn't need masking.
func.func @unpack_no_padding_no_masking(%dim : index, %result : memref<?x16384xf32>) {
  %assumed = util.assume.int %dim<umin = 1024, umax = 16384, udiv = 128> : index
  %workload = iree_tensor_ext.dispatch.workload.ordinal %assumed, 0 : index
  %tiled_dim = affine.apply affine_map<()[s0] -> (s0 ceildiv 128)>()[%workload]
  %source = tensor.empty(%tiled_dim) : tensor<?x64x128x256xf32>
  %dest = tensor.empty(%workload) : tensor<?x16384xf32>
  %unpack = linalg.unpack %source outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [128, 256] into %dest : tensor<?x64x128x256xf32> -> tensor<?x16384xf32>
  iree_codegen.store_to_buffer %unpack, %result : tensor<?x16384xf32> into memref<?x16384xf32>
  return
}
// DISPATCH-SCOPE-LABEL: func @unpack_no_padding_no_masking
// DISPATCH-SCOPE: iree_linalg_ext.map_store
// DISPATCH-SCOPE-NOT: arith.cmpi ult

// -----

// Tests that no padding scf.forall loops are emitted when
// padding in linalg.pack is effectively a no-op.

func.func @pack_dynamic_dim_tile_size_1_no_pad_loop(%source : tensor<16x?x128xf16>, %result : memref<16x8x?x16x1xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %cst_1 = arith.constant 1 : index
  %dim = tensor.dim %source, %cst_1 : tensor<16x?x128xf16>
  %dest = tensor.empty(%dim) : tensor<16x8x?x16x1xf16>
  %pack = linalg.pack %source padding_value(%cst : f16)
    outer_dims_perm = [0, 2, 1]
    inner_dims_pos = [2, 1]
    inner_tiles = [16, 1]
    into %dest : tensor<16x?x128xf16> -> tensor<16x8x?x16x1xf16>
  iree_codegen.store_to_buffer %pack, %result : tensor<16x8x?x16x1xf16> into memref<16x8x?x16x1xf16>
  return
}
// DISPATCH-SCOPE-LABEL: @pack_dynamic_dim_tile_size_1_no_pad_loop
//       DISPATCH-SCOPE:   iree_linalg_ext.map_store
// Verify no padding loops are generated.
//   DISPATCH-SCOPE-NOT:   scf.forall
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer

// -----

// The source and padded sizes are equal through the expand_shape output shape,
// and the zero high padding is provable by value-bounds analysis.

func.func @pack_expanded_dynamic_dim_tile_size_1_no_pad_loop(%source : tensor<16x?xf16>, %n : index, %result : memref<16x8x?x16x1xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %expanded = tensor.expand_shape %source [[0], [1, 2]] output_shape [16, %n, 128] : tensor<16x?xf16> into tensor<16x?x128xf16>
  %dest = tensor.empty(%n) : tensor<16x8x?x16x1xf16>
  %pack = linalg.pack %expanded padding_value(%cst : f16)
    outer_dims_perm = [0, 2, 1]
    inner_dims_pos = [2, 1]
    inner_tiles = [16, 1]
    into %dest : tensor<16x?x128xf16> -> tensor<16x8x?x16x1xf16>
  iree_codegen.store_to_buffer %pack, %result : tensor<16x8x?x16x1xf16> into memref<16x8x?x16x1xf16>
  return
}
// DISPATCH-SCOPE-LABEL: @pack_expanded_dynamic_dim_tile_size_1_no_pad_loop
//       DISPATCH-SCOPE:   iree_linalg_ext.map_store
//   DISPATCH-SCOPE-NOT:   scf.forall
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer

// -----

func.func @pack_divisible_static_dim_tile_size_8_no_pad_loop(%source : tensor<16x?xf16>, %result : memref<2x?x8x1xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %cst_1 = arith.constant 1 : index
  %dim = tensor.dim %source, %cst_1 : tensor<16x?xf16>
  %dest = tensor.empty(%dim) : tensor<2x?x8x1xf16>
  %pack = linalg.pack %source padding_value(%cst : f16)
    inner_dims_pos = [0, 1]
    inner_tiles = [8, 1]
    into %dest : tensor<16x?xf16> -> tensor<2x?x8x1xf16>
  iree_codegen.store_to_buffer %pack, %result : tensor<2x?x8x1xf16> into memref<2x?x8x1xf16>
  return
}
// DISPATCH-SCOPE-LABEL: @pack_divisible_static_dim_tile_size_8_no_pad_loop
//       DISPATCH-SCOPE:   iree_linalg_ext.map_store
// Verify no padding loops are generated.
//   DISPATCH-SCOPE-NOT:   scf.forall
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer

// -----

// Test: Pack with dynamic (vscale-based) inner tile generates padding only
// for the dynamic dimension, not for the tile-1 dimension.
func.func @fold_pack_op_dynamic_inner_tiles(%source : tensor<250x250xf32>, %result : memref<?x250x?x1xf32>) {
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %c8_vscale = arith.muli %c8, %vscale : index
  %dim0 = affine.apply affine_map<()[s0] -> (250 ceildiv s0)>()[%c8_vscale]
  %cst = arith.constant 0.0 : f32
  %dest = tensor.empty(%dim0, %c8_vscale) : tensor<?x250x?x1xf32>
  %pack = linalg.pack %source padding_value(%cst : f32)
      outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [%c8_vscale, 1]
      into %dest : tensor<250x250xf32> -> tensor<?x250x?x1xf32>
  iree_codegen.store_to_buffer %pack, %result : tensor<?x250x?x1xf32> into memref<?x250x?x1xf32>
  return
}
//       DISPATCH-SCOPE: #[[$CEILDIV_MAP:.+]] = affine_map<()[s0] -> (250 ceildiv s0)>
//       DISPATCH-SCOPE: #[[$PAD_UB_MAP:.+]] = affine_map<()[s0] -> (s0 * (250 ceildiv s0))>
//       DISPATCH-SCOPE: #[[$TILE_MIN0_MAP:.+]] = affine_map<(d0)[s0] -> (d0 + 1, s0 * (250 ceildiv s0))>
//       DISPATCH-SCOPE: #[[$TILE_MIN1_MAP:.+]] = affine_map<(d0) -> (250, d0 + 64)>
// DISPATCH-SCOPE-LABEL: @fold_pack_op_dynamic_inner_tiles
//  DISPATCH-SCOPE-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
//  DISPATCH-SCOPE-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//       DISPATCH-SCOPE:   %[[C8_VSCALE:.+]] = arith.muli %{{.+}}, %{{.+}} : index
//       DISPATCH-SCOPE:   %[[DIM0:.+]] = affine.apply #[[$CEILDIV_MAP]]()[%[[C8_VSCALE]]]
//       DISPATCH-SCOPE:   iree_linalg_ext.map_store
//       DISPATCH-SCOPE:   iree_codegen.store_to_buffer
// High padding for dimension 0 (dynamic vscale tile)
//       DISPATCH-SCOPE:   %[[PAD_UB:.+]] = affine.apply #[[$PAD_UB_MAP]]()[%[[C8_VSCALE]]]
//       DISPATCH-SCOPE:   scf.forall (%[[IV0:.+]], %[[IV1:.+]]) = (250, 0) to (%[[PAD_UB]], 250) step (1, 64) {
//  DISPATCH-SCOPE-DAG:     %[[TILE_UB0:.+]] = affine.min #[[$TILE_MIN0_MAP]](%[[IV0]])[%[[C8_VSCALE]]]
//  DISPATCH-SCOPE-DAG:     %[[TILE_UB1:.+]] = affine.min #[[$TILE_MIN1_MAP]](%[[IV1]])
//       DISPATCH-SCOPE:     scf.for %[[IDX0:.+]] = %[[IV0]] to %[[TILE_UB0]] step %{{.+}} {
//       DISPATCH-SCOPE:       scf.for %[[IDX1:.+]] = %[[IV1]] to %[[TILE_UB1]] step %{{.+}} {
//       DISPATCH-SCOPE:         %[[DELIN:.+]]:2 = affine.delinearize_index %[[IDX0]] into (%[[DIM0]], %[[C8_VSCALE]])
//       DISPATCH-SCOPE:         memref.store %{{.+}}, %[[RESULT]][%[[DELIN]]#0, %[[IDX1]], %[[DELIN]]#1, %{{.+}}] : memref<?x250x?x1xf32>
//       DISPATCH-SCOPE:   } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
// Verify no second padding loop (inner tile size 1 needs no padding)
//   DISPATCH-SCOPE-NOT:   scf.forall
//       DISPATCH-SCOPE:   return

// -----

// The `dispatch-reshape` scope folds a relayout chain only when its backward
// slice contains a non-tileable `expand_shape`/`collapse_shape`. Here the
// chain is `expand_shape` -> `transpose`, so it folds into a single map_store.
func.func @reshape_chain_folds_under_dispatch_reshape(
    %source : tensor<8x16xf32>, %result : memref<4x16x2xf32>) {
  %expand = tensor.expand_shape %source [[0, 1], [2]] output_shape [2, 4, 16]
      : tensor<8x16xf32> into tensor<2x4x16xf32>
  %init = tensor.empty() : tensor<4x16x2xf32>
  %transposed = linalg.transpose ins(%expand : tensor<2x4x16xf32>)
      outs(%init : tensor<4x16x2xf32>) permutation = [1, 2, 0]
  iree_codegen.store_to_buffer %transposed, %result
      : tensor<4x16x2xf32> into memref<4x16x2xf32>
  return
}
// RESHAPE-SCOPE-LABEL: @reshape_chain_folds_under_dispatch_reshape
//   RESHAPE-SCOPE-NOT:   tensor.expand_shape
//   RESHAPE-SCOPE-NOT:   linalg.transpose
//       RESHAPE-SCOPE:   iree_linalg_ext.map_store

// -----

// A pure transpose chain carries no reshape, so the `dispatch-reshape` scope
// leaves it untouched for tile-and-fuse. The plain `dispatch` scope, which is
// not gated on a reshape, still folds it into a map_store -- this contrast is
// the whole point of the `dispatch-reshape` scope.
func.func @pure_transpose_skipped_under_dispatch_reshape(
    %source : tensor<2x4x16xf32>, %result : memref<4x16x2xf32>) {
  %init = tensor.empty() : tensor<4x16x2xf32>
  %transposed = linalg.transpose ins(%source : tensor<2x4x16xf32>)
      outs(%init : tensor<4x16x2xf32>) permutation = [1, 2, 0]
  iree_codegen.store_to_buffer %transposed, %result
      : tensor<4x16x2xf32> into memref<4x16x2xf32>
  return
}
// DISPATCH-SCOPE-LABEL: @pure_transpose_skipped_under_dispatch_reshape
//       DISPATCH-SCOPE:   iree_linalg_ext.map_store
//
// RESHAPE-SCOPE-LABEL: @pure_transpose_skipped_under_dispatch_reshape
//       RESHAPE-SCOPE:   linalg.transpose
//   RESHAPE-SCOPE-NOT:   iree_linalg_ext.map_store

// -----

// Lowering contrast: scalarizing the per-group `(de)linearize_index` the
// combine pass emits leaves the body division-free -- multiplies and adds by
// the static tile size -- while a global `delinearize_index` over the full
// dynamic result shape scalarizes to runtime-divisor `arith.divsi`/`remsi`.

func.func @lowered_per_group_no_division(%source : tensor<?x?x128x128xf32>,
                                          %result : memref<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = memref.dim %result, %c0 : memref<?x?xf32>
  %d1 = memref.dim %result, %c1 : memref<?x?xf32>
  %dest = tensor.empty(%d0, %d1) : tensor<?x?xf32>
  %unpack = linalg.unpack %source
      outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [128, 128]
      into %dest : tensor<?x?x128x128xf32> -> tensor<?x?xf32>
  iree_codegen.store_to_buffer %unpack, %result : tensor<?x?xf32> into memref<?x?xf32>
  return
}
// The per-group `linearize_index` lowers to `muli`/`addi` by the static tile
// size 128 -- no division of any kind.
//       EXPAND-LABEL: @lowered_per_group_no_division
//         EXPAND-DAG: %[[C128:.+]] = arith.constant 128 : index
//             EXPAND: iree_linalg_ext.map_store
//             EXPAND: arith.muli %{{.+}}, %[[C128]]
//             EXPAND: arith.addi
//             EXPAND: arith.muli %{{.+}}, %[[C128]]
//             EXPAND: arith.addi
//         EXPAND-NOT: arith.divsi
//         EXPAND-NOT: arith.floordivsi
//         EXPAND-NOT: arith.remsi

// -----

// Negative case for contrast: a global `affine.delinearize_index` over a
// fully dynamic result shape -- the per-group fold avoids producing this IR.
func.func @lowered_global_dynamic_divisor(
    %idx: index, %d0: index, %d1: index, %d2: index, %d3: index
) -> (index, index, index, index) {
  %r:4 = affine.delinearize_index %idx into (%d0, %d1, %d2, %d3)
       : index, index, index, index
  return %r#0, %r#1, %r#2, %r#3 : index, index, index, index
}
// Scalarizes to runtime-divisor `arith.divsi`/`remsi` (divisors are
// `arith.muli` products of the dynamic factors) -- the cost the per-group
// fold avoids.
//       EXPAND-LABEL: @lowered_global_dynamic_divisor
//             EXPAND: arith.muli
//             EXPAND: arith.divsi
//             EXPAND: arith.remsi
