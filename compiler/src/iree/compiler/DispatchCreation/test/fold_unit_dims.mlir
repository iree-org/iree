// RUN: iree-opt --pass-pipeline="builtin.module(iree-dispatch-creation-fold-unit-extent-dims)" %s --split-input-file --mlir-print-local-scope | FileCheck %s

util.func public @no_fold_unit_dims_in_dispatches(%arg0 : tensor<1x1x10xf32>) -> tensor<1x1x10xf32> {
  %0 = tensor.empty() : tensor<1x1x10xf32>
  %1 = flow.dispatch.region[] -> (tensor<1x1x10xf32>) {
    %2 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%arg0 : tensor<1x1x10xf32>) outs(%0 : tensor<1x1x10xf32>) {
    ^bb0(%b0 : f32, %b1 : f32):
      %3 = arith.addf %b0, %b0 : f32
      linalg.yield %3 : f32
    } -> tensor<1x1x10xf32>
    flow.return %2 : tensor<1x1x10xf32>
  }
  util.return %1 : tensor<1x1x10xf32>
}
//      CHECK: util.func public @no_fold_unit_dims_in_dispatches(%[[ARG0:.+]]: tensor<1x1x10xf32>)
//      CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region
//      CHECK:     %[[GENERIC:.+]] = linalg.generic
// CHECK-SAME:         ins(%[[ARG0]] : tensor<1x1x10xf32>)
//      CHECK:     flow.return %[[GENERIC]]
//      CHECK:   util.return %[[DISPATCH]]


// -----

#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (0, 0)>
module @fold_unit_dims {
  util.global private mutable @global <inlining_policy = #util.inline.never> = #util.uninitialized : tensor<1x32x1x1x64xf32>
  util.global private mutable @unit_global = #util.uninitialized : tensor<1x1xf32>
  util.func public @fold_global_unit_dims() -> tensor<32x64xf32> {
    %global = util.global.load @global : tensor<1x32x1x1x64xf32>
    %unit_global = util.global.load @unit_global : tensor<1x1xf32>
    %collapsed = tensor.collapse_shape %global [[0, 1], [2, 3, 4]] : tensor<1x32x1x1x64xf32> into tensor<32x64xf32>
    %0 = tensor.empty() : tensor<32x64xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%collapsed, %unit_global : tensor<32x64xf32>, tensor<1x1xf32>) outs(%0 : tensor<32x64xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %2 = arith.addf %in, %in_0 : f32
      linalg.yield %2 : f32
    } -> tensor<32x64xf32>
    %expanded = tensor.expand_shape %1 [[0, 1], [2, 3, 4]] output_shape[1, 32, 1, 1, 64] : tensor<32x64xf32> into tensor<1x32x1x1x64xf32>
    util.global.store %expanded, @global : tensor<1x32x1x1x64xf32>
    util.return %1 : tensor<32x64xf32>
  }
}

//      CHECK: module @fold_unit_dims
//      CHECK:   util.global private mutable @[[GLOBAL:.+]] <inlining_policy = #util.inline.never> = #util.uninitialized : tensor<32x64xf32>
//      CHECK:   util.global private mutable @[[UNIT_GLOBAL:.+]] = #util.uninitialized : tensor<f32>
//      CHECK:   util.func public @fold_global_unit_dims
//      CHECK:     %[[LOAD0:.+]] = util.global.load @[[GLOBAL]] : tensor<32x64xf32>
//      CHECK:     %[[LOAD1:.+]] = util.global.load @[[UNIT_GLOBAL]] : tensor<f32>
//      CHECK:     %[[GENERIC:.+]] = linalg.generic
// CHECK-SAME:     ins(%[[LOAD0]], %[[LOAD1]]
//      CHECK:     util.global.store %[[GENERIC]], @[[GLOBAL]] : tensor<32x64xf32>
//      CHECK:     util.return %[[GENERIC]]

// -----

module @no_fold_immutable {
  util.global private @global : tensor<1x32x1x1x64xf32>
  util.func public @no_fold_global_unit_dims() -> tensor<32x64xf32> {
    %global = util.global.load @global : tensor<1x32x1x1x64xf32>
    %collapsed = tensor.collapse_shape %global [[0, 1], [2, 3, 4]] : tensor<1x32x1x1x64xf32> into tensor<32x64xf32>
    util.return %collapsed : tensor<32x64xf32>
  }
}

//      CHECK: module @no_fold_immutable
//      CHECK:   util.global private @[[GLOBAL:.+]] : tensor<1x32x1x1x64xf32>
//      CHECK:   util.func public @no_fold_global_unit_dims
//      CHECK:     %[[LOAD:.+]] = util.global.load @[[GLOBAL]] : tensor<1x32x1x1x64xf32>
//      CHECK:     %[[COLLAPSE:.+]] = tensor.collapse_shape %[[LOAD]]
//      CHECK:     util.return %[[COLLAPSE]]

// -----

module @no_fold_public {
  util.global public mutable @global : tensor<1x32x1x1x64xf32>
  util.func public @no_fold_global_unit_dims() -> tensor<32x64xf32> {
    %global = util.global.load @global : tensor<1x32x1x1x64xf32>
    %collapsed = tensor.collapse_shape %global [[0, 1], [2, 3, 4]] : tensor<1x32x1x1x64xf32> into tensor<32x64xf32>
    util.return %collapsed : tensor<32x64xf32>
  }
}

//      CHECK: module @no_fold_public
//      CHECK:   util.global public mutable @[[GLOBAL:.+]] : tensor<1x32x1x1x64xf32>
//      CHECK:   util.func public @no_fold_global_unit_dims
//      CHECK:     %[[LOAD:.+]] = util.global.load @[[GLOBAL]] : tensor<1x32x1x1x64xf32>
//      CHECK:     %[[COLLAPSE:.+]] = tensor.collapse_shape %[[LOAD]]

// -----

module @fold_stream_parameter {
  util.global private mutable @global = #stream.parameter.named<"module"::"global"> : tensor<1x1x10xf32>
  util.func public @fold_stream_parameter() -> tensor<1x1x10xf32> {
    %global = util.global.load @global : tensor<1x1x10xf32>
    util.return %global : tensor<1x1x10xf32>
  }
}

//      CHECK: module @fold_stream_parameter
//      CHECK:   util.global private mutable @[[GLOBAL:.+]] = #stream.parameter.named<"module"::"global"> : tensor<10xf32>
//      CHECK:   util.func public @fold_stream_parameter
//      CHECK:     %[[LOAD:.+]] = util.global.load @[[GLOBAL]] : tensor<10xf32>

// -----

module @fold_flow_parameter {
  util.global private mutable @global = #flow.parameter.named<"module"::"global"> : tensor<1x1x10xf32>
  util.func public @fold_flow_parameter() -> tensor<1x1x10xf32> {
    %global = util.global.load @global : tensor<1x1x10xf32>
    util.return %global : tensor<1x1x10xf32>
  }
}

//      CHECK: module @fold_flow_parameter
//      CHECK:   util.global private mutable @[[GLOBAL:.+]] = #flow.parameter.named<"module"::"global"> : tensor<10xf32>
//      CHECK:   util.func public @fold_flow_parameter
//      CHECK:     %[[LOAD:.+]] = util.global.load @[[GLOBAL]] : tensor<10xf32>

// -----

util.func public @scatter(%arg0 : tensor<4xi64>, %arg1 : tensor<4x1xi32>, %arg2 : tensor<4xi64>) -> tensor<4xi64> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(false) ins(%arg0, %arg1: tensor<4xi64>, tensor<4x1xi32>) outs(%arg2 : tensor<4xi64>) {
  ^bb0(%arg3: i64, %arg4: i64):
    %16 = arith.addi %arg4, %arg3 : i64
    iree_linalg_ext.yield %16 : i64
  } -> tensor<4xi64>
  util.return %0 : tensor<4xi64>
}
// CHECK-LABEL: func public @scatter
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[ARG2:[a-zA-Z0-9]+]]
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG1]]
//  CHECK-SAME:     tensor<4x1xi32> into tensor<4xi32>
//       CHECK:   %[[SCATTER:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     ins(%[[ARG0]], %[[COLLAPSED]]
//  CHECK-SAME:     outs(%[[ARG2]]
//       CHECK:   util.return %[[SCATTER]]

// -----

util.func public @attention_mask_multi_m_dims(%arg0: tensor<8x4x1x128xf32>, %arg1: tensor<?x32x8x128xf32>, %arg2: tensor<?x32x8x128xf32>, %arg3: f32, %arg4: tensor<8x4x1x?x32xf32>) -> tensor<8x4x1x128xf32> {
  %0 = tensor.empty() : tensor<8x4x1x128xf32>
  %1 = iree_linalg_ext.attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d5, d6, d0, d4)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d5, d6, d0, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> ()>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d5, d6)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]>
    ins(%arg0, %arg1, %arg2, %arg3, %arg4 : tensor<8x4x1x128xf32>, tensor<?x32x8x128xf32>, tensor<?x32x8x128xf32>, f32, tensor<8x4x1x?x32xf32>)
    outs(%0 : tensor<8x4x1x128xf32>) {
  ^bb0(%arg5: f32):
    iree_linalg_ext.yield %arg5 : f32
  } -> tensor<8x4x1x128xf32>
  util.return %1 : tensor<8x4x1x128xf32>
}
// CHECK-LABEL: func public @attention_mask_multi_m_dims
//  CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG2:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG3:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG4:[a-zA-Z0-9]+]]
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG4]]
//  CHECK-SAME:     tensor<8x4x1x?x32xf32> into tensor<8x4x?x32xf32>
//       CHECK:   %[[ATTN:.+]] = iree_linalg_ext.attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5, d0, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5, d0, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>
//  CHECK-SAME:     ins({{.+}}, %[[COLLAPSED]]
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ATTN]]
//  CHECK-SAME:     tensor<8x4x128xf32> into tensor<8x4x1x128xf32>
//       CHECK:   util.return %[[EXPAND]]


// -----

util.func public @attention_mask_single_m_dim(%arg0 : tensor<32x1x128xf16>, %arg1 : tensor<32x?x128xf16>, %arg2 : tensor<32x128x?xf16>, %arg3 : f16, %arg4 : tensor<32x1x?xf16>) -> tensor<32x1x128xf16> {
  %0 = tensor.empty() : tensor<32x1x128xf16>
  %1 = iree_linalg_ext.attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> ()>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]>
    ins(%arg0, %arg1, %arg2, %arg3, %arg4 : tensor<32x1x128xf16>, tensor<32x?x128xf16>, tensor<32x128x?xf16>, f16, tensor<32x1x?xf16>)
    outs(%0 : tensor<32x1x128xf16>) {
  ^bb0(%arg7: f32):
    iree_linalg_ext.yield %arg7 : f32
  } -> tensor<32x1x128xf16>
  util.return %1 : tensor<32x1x128xf16>
}
// CHECK-LABEL: func public @attention_mask_single_m_dim
//  CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG2:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG3:[a-zA-Z0-9]+]]
//  CHECK-SAME:    %[[ARG4:[a-zA-Z0-9]+]]
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG4]]
//  CHECK-SAME:     tensor<32x1x?xf16> into tensor<32x?xf16>
//       CHECK:   %[[ATTN:.+]] = iree_linalg_ext.attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> ()>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d1)>
//  CHECK-SAME:     ins({{.+}}, %[[COLLAPSED]]
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ATTN]]
//  CHECK-SAME:     tensor<32x128xf16> into tensor<32x1x128xf16>
//       CHECK:   util.return %[[EXPAND]]

// -----

util.func public @attention_preserve_unit_k1_and_n_dims(
    %arg0: tensor<1x2x4x1xf16>,
    %arg1: tensor<1x2x4x1xf16>,
    %arg2: tensor<1x2x4x1xf16>,
    %arg3: f16) -> tensor<1x2x4x1xf16> {
  %0 = tensor.empty() : tensor<1x2x4x1xf16>
  %1 = iree_linalg_ext.attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]>
    ins(%arg0, %arg1, %arg2, %arg3
      : tensor<1x2x4x1xf16>, tensor<1x2x4x1xf16>, tensor<1x2x4x1xf16>, f16)
    outs(%0 : tensor<1x2x4x1xf16>) {
  ^bb0(%arg4: f32):
    iree_linalg_ext.yield %arg4 : f32
  } -> tensor<1x2x4x1xf16>
  util.return %1 : tensor<1x2x4x1xf16>
}
// CHECK-LABEL: func public @attention_preserve_unit_k1_and_n_dims
//  CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf16>
//  CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf16>
//  CHECK-SAME:    %[[ARG2:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf16>
//  CHECK-SAME:    %[[ARG3:[a-zA-Z0-9]+]]: f16
//       CHECK:   %[[ATTN:.+]] = iree_linalg_ext.attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> ()>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>
//  CHECK-SAME:     ins({{.+}} : tensor<2x4x1xf16>, tensor<2x4x1xf16>, tensor<2x4x1xf16>, f16)
//  CHECK-SAME:     outs({{.+}} : tensor<2x4x1xf16>)
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ATTN]]
//  CHECK-SAME:     tensor<2x4x1xf16> into tensor<1x2x4x1xf16>
//       CHECK:   util.return %[[EXPAND]]

// -----

util.func public @online_attention_preserve_unit_k1_and_n_dims(
    %arg0: tensor<1x2x4x1xf16>,
    %arg1: tensor<1x2x4x1xf16>,
    %arg2: tensor<1x2x4x1xf16>,
    %arg3: f32,
    %arg4: tensor<1x2x4x1xf32>,
    %arg5: tensor<1x2x4xf32>,
    %arg6: tensor<1x2x4xf32>) -> (tensor<1x2x4x1xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>) {
  %result:3 = iree_linalg_ext.online_attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>]>
    ins(%arg0, %arg1, %arg2, %arg3
      : tensor<1x2x4x1xf16>, tensor<1x2x4x1xf16>,
        tensor<1x2x4x1xf16>, f32)
    outs(%arg4, %arg5, %arg6
      : tensor<1x2x4x1xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<1x2x4x1xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>
  util.return %result#0, %result#1, %result#2
    : tensor<1x2x4x1xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>
}
// CHECK-LABEL: func public @online_attention_preserve_unit_k1_and_n_dims
//  CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf16>
//  CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf16>
//  CHECK-SAME:    %[[ARG2:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf16>
//  CHECK-SAME:    %[[ARG3:[a-zA-Z0-9]+]]: f32
//  CHECK-SAME:    %[[ARG4:[a-zA-Z0-9]+]]: tensor<1x2x4x1xf32>
//  CHECK-SAME:    %[[ARG5:[a-zA-Z0-9]+]]: tensor<1x2x4xf32>
//  CHECK-SAME:    %[[ARG6:[a-zA-Z0-9]+]]: tensor<1x2x4xf32>
//       CHECK:   %[[ATTN:.+]]:3 = iree_linalg_ext.online_attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> ()>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>
//  CHECK-SAME:     ins({{.+}} : tensor<2x4x1xf16>, tensor<2x4x1xf16>, tensor<2x4x1xf16>, f32)
//  CHECK-SAME:     outs({{.+}} : tensor<2x4x1xf32>, tensor<2x4xf32>, tensor<2x4xf32>)
//       CHECK:   %[[EXPAND0:.+]] = tensor.expand_shape %[[ATTN]]#0
//  CHECK-SAME:     tensor<2x4x1xf32> into tensor<1x2x4x1xf32>
//       CHECK:   %[[EXPAND1:.+]] = tensor.expand_shape %[[ATTN]]#1
//  CHECK-SAME:     tensor<2x4xf32> into tensor<1x2x4xf32>
//       CHECK:   %[[EXPAND2:.+]] = tensor.expand_shape %[[ATTN]]#2
//  CHECK-SAME:     tensor<2x4xf32> into tensor<1x2x4xf32>
//       CHECK:   util.return %[[EXPAND0]], %[[EXPAND1]], %[[EXPAND2]]

// -----

util.func @collapse_of_expand_0(%arg0: tensor<?x128xf16>, %arg1: index) -> tensor<4x?x128xf16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2], [3, 4]] output_shape [4, %arg1, 1, 1, 128] : tensor<?x128xf16> into tensor<4x?x1x1x128xf16>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2, 3], [4]] : tensor<4x?x1x1x128xf16> into tensor<4x?x128xf16>
  util.return %collapsed : tensor<4x?x128xf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_0
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<?x128xf16>, %[[ARG1:.+]]: index
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ARG0]]
//  CHECK-SAME:     tensor<?x128xf16> into tensor<4x?x128xf16>
//       CHECK:   util.return %[[EXPAND]] : tensor<4x?x128xf16>

// -----

util.func @collapse_of_expand_1(%arg0: tensor<?x128xf16>, %arg1: index) -> tensor<4x?x64xf16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2], [3, 4]] output_shape [4, %arg1, 1, 2, 64] : tensor<?x128xf16> into tensor<4x?x1x2x64xf16>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2, 3], [4]] : tensor<4x?x1x2x64xf16> into tensor<4x?x64xf16>
  util.return %collapsed : tensor<4x?x64xf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_1
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<?x128xf16>, %[[ARG1:.+]]: index
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ARG0]]
//  CHECK-SAME:     tensor<?x128xf16> into tensor<4x?x2x64xf16>
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[EXPAND]]
//  CHECK-SAME:     tensor<4x?x2x64xf16> into tensor<4x?x64xf16>
//       CHECK:   util.return %[[COLLAPSE]] : tensor<4x?x64xf16>

// -----

util.func @collapse_of_expand_to_expand(%arg0: tensor<?x1xf16>, %arg1: index) -> tensor<4x?x1xf16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2], [3, 4]] output_shape [4, %arg1, 1, 1, 1] : tensor<?x1xf16> into tensor<4x?x1x1x1xf16>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2, 3], [4]] : tensor<4x?x1x1x1xf16> into tensor<4x?x1xf16>
  util.return %collapsed : tensor<4x?x1xf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_to_expand
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<?x1xf16>, %[[ARG1:.+]]: index
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ARG0]]
//  CHECK-SAME:     tensor<?x1xf16> into tensor<4x?x1xf16>
//       CHECK:   util.return %[[EXPAND]] : tensor<4x?x1xf16>

// -----

util.func @collapse_of_expand_fully_dynamic(%arg0: tensor<?x?xf16>, %arg1: index, %arg2: index) -> tensor<?x?xf16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1], [2, 3]] output_shape [%arg1, 1, 1, %arg2] : tensor<?x?xf16> into tensor<?x1x1x?xf16>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2, 3]] : tensor<?x1x1x?xf16> into tensor<?x?xf16>
  util.return %collapsed : tensor<?x?xf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_fully_dynamic
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<?x?xf16>
//       CHECK:   util.return %[[ARG0]] : tensor<?x?xf16>

// -----

util.func @collapse_of_expand_all_unit_dim_groups(%arg0: tensor<1x1xf16>) -> tensor<1xf16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2], [3]] output_shape [1, 1, 1, 1] : tensor<1x1xf16> into tensor<1x1x1x1xf16>
  %collapsed = tensor.collapse_shape %expanded [[0, 1, 2, 3]] : tensor<1x1x1x1xf16> into tensor<1xf16>
  util.return %collapsed : tensor<1xf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_all_unit_dim_groups
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<1x1xf16>
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]]
//  CHECK-SAME:     tensor<1x1xf16> into tensor<1xf16>
//       CHECK:   util.return %[[COLLAPSED]] : tensor<1xf16>

// -----

util.func @collapse_of_expand_to_collapse(%arg0: tensor<1x?x4x32xf16>, %arg1: index) -> tensor<?x4x32xf16> {
  %expanded = tensor.expand_shape %arg0 [[0], [1], [2], [3, 4]] output_shape [1, %arg1, 4, 1, 32] : tensor<1x?x4x32xf16> into tensor<1x?x4x1x32xf16>
  %collapsed = tensor.collapse_shape %expanded [[0, 1], [2, 3], [4]] : tensor<1x?x4x1x32xf16> into tensor<?x4x32xf16>
  util.return %collapsed : tensor<?x4x32xf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_to_collapse
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<1x?x4x32xf16>
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]]
//  CHECK-SAME:     tensor<1x?x4x32xf16> into tensor<?x4x32xf16>
//       CHECK:   util.return %[[COLLAPSED]] : tensor<?x4x32xf16>

// -----

util.func @collapse_of_expand_to_scalar(%arg0: tensor<1x1xf16>) -> tensor<f16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2], [3]] output_shape [1, 1, 1, 1] : tensor<1x1xf16> into tensor<1x1x1x1xf16>
  %collapsed = tensor.collapse_shape %expanded [] : tensor<1x1x1x1xf16> into tensor<f16>
  util.return %collapsed : tensor<f16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_to_scalar
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<1x1xf16>
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]]
//  CHECK-SAME:     tensor<1x1xf16> into tensor<f16>
//       CHECK:   util.return %[[COLLAPSED]] : tensor<f16>

// -----

util.func @collapse_of_expand_trailing_unit_dims(%arg0: tensor<23040x1xbf16>) -> tensor<4x5760xbf16> {
  %expanded = tensor.expand_shape %arg0 [[0, 1], [2, 3]] output_shape [4, 5760, 1, 1] : tensor<23040x1xbf16> into tensor<4x5760x1x1xbf16>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2, 3]] : tensor<4x5760x1x1xbf16> into tensor<4x5760xbf16>
  util.return %collapsed : tensor<4x5760xbf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_trailing_unit_dims
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<23040x1xbf16>
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ARG0]]
//  CHECK-SAME:     tensor<23040x1xbf16> into tensor<4x5760x1xbf16>
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[EXPAND]]
//  CHECK-SAME:     tensor<4x5760x1xbf16> into tensor<4x5760xbf16>
//       CHECK:   util.return %[[COLLAPSE]] : tensor<4x5760xbf16>

// -----

// This test considers the case where we have multiple trailing unit dims but must preserve one for the output,
// as well as an isolated unit dim that must be preserved for the collapse's reassociation dims.
util.func @collapse_of_expand_preserved_trailing_unit_dims(%arg0: tensor<1x23040xbf16>) -> tensor<4x5760x1xbf16> {
  %expanded = tensor.expand_shape %arg0 [[0], [1, 2, 3, 4, 5]] output_shape [1, 4, 5760, 1, 1, 1] : tensor<1x23040xbf16> into tensor<1x4x5760x1x1x1xbf16>
  %collapsed = tensor.collapse_shape %expanded [[0, 1], [2], [3, 4, 5]] : tensor<1x4x5760x1x1x1xbf16> into tensor<4x5760x1xbf16>
  util.return %collapsed : tensor<4x5760x1xbf16>
}
// CHECK-LABEL: util.func public @collapse_of_expand_preserved_trailing_unit_dims
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<1x23040xbf16>
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ARG0]]
//  CHECK-SAME:     tensor<1x23040xbf16> into tensor<1x4x5760x1xbf16>
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[EXPAND]]
//  CHECK-SAME:     tensor<1x4x5760x1xbf16> into tensor<4x5760x1xbf16>
//       CHECK:   util.return %[[COLLAPSE]] : tensor<4x5760x1xbf16>

// -----

// This test considers the case where we have no shape at all on the source for the expand,
// but still need one unit dim for the output.
util.func @collapse_of_expand_no_source_shape(%arg0: tensor<f32>) -> tensor<1xf32> {
  %expanded = tensor.expand_shape %arg0 [] output_shape[1, 1] : tensor<f32> into tensor<1x1xf32>
  %collapsed = tensor.collapse_shape %expanded [[0, 1]] : tensor<1x1xf32> into tensor<1xf32>
  util.return %collapsed : tensor<1xf32>
}
// CHECK-LABEL:   util.func public @collapse_of_expand_no_source_shape
// CHECK-SAME:      %[[ARG0:.+]]: tensor<f32>
// CHECK:           %[[EXPAND:.*]] = tensor.expand_shape %[[ARG0]]
// CHECK-SAME:        tensor<f32> into tensor<1xf32>
// CHECK:           util.return %[[EXPAND]] : tensor<1xf32>

// -----

util.func @fold_unit_dims_from_extract_leading(%arg0: tensor<1x4x8xf32>, %idx0: index, %idx1: index, %idx2: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2] : tensor<1x4x8xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_leading
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x4x8xf32>
//  CHECK-SAME:   %[[IDX0:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX1:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX2:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] {{\[}}[0, 1], [2]{{\]}}
//  CHECK-SAME:     tensor<1x4x8xf32> into tensor<4x8xf32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]][%[[IDX1]], %[[IDX2]]]
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

util.func @fold_unit_dims_from_extract_trailing(%arg0: tensor<4x8x1xf32>, %idx0: index, %idx1: index, %idx2: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2] : tensor<4x8x1xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_trailing
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x8x1xf32>
//  CHECK-SAME:   %[[IDX0:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX1:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX2:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] {{\[}}[0], [1, 2]{{\]}}
//  CHECK-SAME:     tensor<4x8x1xf32> into tensor<4x8xf32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]][%[[IDX0]], %[[IDX1]]]
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

util.func @fold_unit_dims_from_extract_middle(%arg0: tensor<4x1x8xf32>, %idx0: index, %idx1: index, %idx2: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2] : tensor<4x1x8xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_middle
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1x8xf32>
//  CHECK-SAME:   %[[IDX0:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX1:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX2:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] {{\[}}[0], [1, 2]{{\]}}
//  CHECK-SAME:     tensor<4x1x8xf32> into tensor<4x8xf32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]][%[[IDX0]], %[[IDX2]]]
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

util.func @fold_unit_dims_from_extract_multiple(%arg0: tensor<1x4x1x8x1xf32>, %idx0: index, %idx1: index, %idx2: index, %idx3: index, %idx4: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2, %idx3, %idx4] : tensor<1x4x1x8x1xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_multiple
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x4x1x8x1xf32>
//  CHECK-SAME:   %[[IDX0:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX1:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX2:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX3:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX4:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] {{\[}}[0, 1], [2, 3, 4]{{\]}}
//  CHECK-SAME:     tensor<1x4x1x8x1xf32> into tensor<4x8xf32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]]
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

// Test folding consecutive unit dims from tensor.extract
util.func @fold_unit_dims_from_extract_consecutive(%arg0: tensor<1x1x1x8xf32>, %idx0: index, %idx1: index, %idx2: index, %idx3: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2, %idx3] : tensor<1x1x1x8xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_consecutive
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x1x1x8xf32>
//  CHECK-SAME:   %[[IDX0:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX1:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX2:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX3:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] {{\[}}[0, 1, 2, 3]{{\]}}
//  CHECK-SAME:     tensor<1x1x1x8xf32> into tensor<8xf32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]][%[[IDX3]]]
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

// Test folding unit dims with dynamic dimensions
util.func @fold_unit_dims_from_extract_dynamic(%arg0: tensor<1x?x1xf32>, %idx0: index, %idx1: index, %idx2: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2] : tensor<1x?x1xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_dynamic
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x?x1xf32>
//  CHECK-SAME:   %[[IDX0:[a-zA-Z0-9]+]]: index
//  CHECK-SAME:   %[[IDX1:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] {{\[}}[0, 1, 2]{{\]}}
//  CHECK-SAME:     tensor<1x?x1xf32> into tensor<?xf32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]][%[[IDX1]]]
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

util.func @fold_unit_dims_from_extract_all_unit(%arg0: tensor<1x1x1xf32>, %idx0: index, %idx1: index, %idx2: index) -> f32 {
  %extracted = tensor.extract %arg0[%idx0, %idx1, %idx2] : tensor<1x1x1xf32>
  util.return %extracted : f32
}
// CHECK-LABEL: util.func public @fold_unit_dims_from_extract_all_unit
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x1x1xf32>
//       CHECK:   %[[COLLAPSED:.+]] = tensor.collapse_shape %[[ARG0]] []
//  CHECK-SAME:     tensor<1x1x1xf32> into tensor<f32>
//       CHECK:   %[[EXTRACT:.+]] = tensor.extract %[[COLLAPSED]]
//  CHECK-SAME:     tensor<f32>
//       CHECK:   util.return %[[EXTRACT]] : f32

// -----

util.func @fold_unit_dims_with_encoding(%arg0: tensor<1x1x4x8xi1, #iree_encoding.packed_storage>, %arg1: tensor<4xi8>) -> tensor<1x1x4x8xi1, #iree_encoding.packed_storage> {
  %arg1_encoded = flow.tensor.bitcast %arg1 : tensor<4xi8> -> tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
  %0 = tensor.empty() : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
  %result = linalg.generic{
    indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
    iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
    ins(%arg0, %arg1_encoded : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>, tensor<1x1x4x8xi1, #iree_encoding.packed_storage>)
    outs(%0 : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>) {
  ^bb0(%in_0: i1, %in_1: i1, %out: i1):
    %1 = arith.ori %in_0, %in_1 : i1
    linalg.yield %1 : i1
  } -> tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
  util.return %result : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
}

// CHECK-LABEL:   util.func public @fold_unit_dims_with_encoding(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<1x1x4x8xi1, #iree_encoding.packed_storage>,
// CHECK-SAME:      %[[ARG1:.*]]: tensor<4xi8>) -> tensor<1x1x4x8xi1, #iree_encoding.packed_storage> {
// CHECK:           %[[TENSOR_0:.*]] = flow.tensor.bitcast %[[ARG1]] : tensor<4xi8> -> tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
// CHECK:           %[[COLLAPSE_SHAPE_0:.*]] = tensor.collapse_shape %[[ARG0]] {{\[\[}}0, 1, 2], [3]] : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
// CHECK-SAME:        into tensor<4x8xi1, #iree_encoding.packed_storage>
// CHECK:           %[[COLLAPSE_SHAPE_1:.*]] = tensor.collapse_shape %[[TENSOR_0]] {{\[\[}}0, 1, 2], [3]] : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
// CHECK-SAME:        into tensor<4x8xi1, #iree_encoding.packed_storage>
// CHECK:           %[[EMPTY_0:.*]] = tensor.empty() : tensor<4x8xi1, #iree_encoding.packed_storage>
// CHECK:           %[[GENERIC_0:.*]] = linalg.generic
// CHECK-SAME:        {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-SAME:        iterator_types = ["parallel", "parallel"]}
// CHECK-SAME:        ins(%[[COLLAPSE_SHAPE_0]], %[[COLLAPSE_SHAPE_1]] : tensor<4x8xi1, #iree_encoding.packed_storage>, tensor<4x8xi1, #iree_encoding.packed_storage>)
// CHECK-SAME:        outs(%[[EMPTY_0]] : tensor<4x8xi1, #iree_encoding.packed_storage>) {
// CHECK:           ^bb0(%[[VAL_0:.*]]: i1, %[[VAL_1:.*]]: i1, %[[VAL_2:.*]]: i1):
// CHECK:             %[[ORI_0:.*]] = arith.ori %[[VAL_0]], %[[VAL_1]] : i1
// CHECK:             linalg.yield %[[ORI_0]] : i1
// CHECK:           } -> tensor<4x8xi1, #iree_encoding.packed_storage>
// CHECK:           %[[EXPAND_SHAPE_0:.*]] = tensor.expand_shape %[[GENERIC_0]] {{\[\[}}0, 1, 2], [3]] output_shape [1, 1, 4, 8] : tensor<4x8xi1, #iree_encoding.packed_storage>
// CHECK-SAME:        into tensor<1x1x4x8xi1, #iree_encoding.packed_storage>
// CHECK:           util.return %[[EXPAND_SHAPE_0]] : tensor<1x1x4x8xi1, #iree_encoding.packed_storage>

// -----

util.func public @no_fold_attention_with_non_collapsible_encoding(%arg0 : tensor<1x32x128xf16>, %arg1 : tensor<32x?x128xf16>, %arg2 : tensor<32x128x?xf16>, %arg3 : f16, %arg4 : tensor<1x32x?xf16, #iree_encoding.testing<>>) -> tensor<1x32x128xf16> {
  %0 = tensor.empty() : tensor<1x32x128xf16>
  %1 = iree_linalg_ext.attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d1, d4, d3)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d1, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> ()>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]>
    ins(%arg0, %arg1, %arg2, %arg3, %arg4 : tensor<1x32x128xf16>, tensor<32x?x128xf16>, tensor<32x128x?xf16>, f16, tensor<1x32x?xf16, #iree_encoding.testing<>>)
    outs(%0 : tensor<1x32x128xf16>) {
  ^bb0(%arg7: f32):
    iree_linalg_ext.yield %arg7 : f32
  } -> tensor<1x32x128xf16>
  util.return %1 : tensor<1x32x128xf16>
}
// CHECK-LABEL: func public @no_fold_attention_with_non_collapsible_encoding
//  CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]: tensor<1x32x128xf16>
//  CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]: tensor<32x?x128xf16>
//  CHECK-SAME:    %[[ARG2:[a-zA-Z0-9]+]]: tensor<32x128x?xf16>
//  CHECK-SAME:    %[[ARG3:[a-zA-Z0-9]+]]: f16
//  CHECK-SAME:    %[[ARG4:[a-zA-Z0-9]+]]: tensor<1x32x?xf16, #iree_encoding.testing<>>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<1x32x128xf16>
//       CHECK:   %[[ATTN:.+]] = iree_linalg_ext.attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d1, d4, d3)>
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d1, d2, d4)>
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> ()>
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
//  CHECK-SAME:     ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]], %[[ARG4]]
//  CHECK-SAME:     outs(%[[EMPTY]]
//       CHECK:   util.return %[[ATTN]]

// -----

util.func public @online_attention_unit_m_dim(
    %arg0: tensor<8x4x1x128xf32>,
    %arg1: tensor<?x32x8x128xf32>,
    %arg2: tensor<?x32x8x128xf32>,
    %arg3: f32,
    %arg4: tensor<8x4x1x128xf32>,
    %arg5: tensor<8x4x1xf32>,
    %arg6: tensor<8x4x1xf32>) -> (tensor<8x4x1x128xf32>, tensor<8x4x1xf32>, tensor<8x4x1xf32>) {
  %result:3 = iree_linalg_ext.online_attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d5, d6, d0, d4)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d5, d6, d0, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> ()>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2)>,
      affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2)>]>
    ins(%arg0, %arg1, %arg2, %arg3
      : tensor<8x4x1x128xf32>, tensor<?x32x8x128xf32>,
        tensor<?x32x8x128xf32>, f32)
    outs(%arg4, %arg5, %arg6
      : tensor<8x4x1x128xf32>, tensor<8x4x1xf32>, tensor<8x4x1xf32>) {
  ^bb0(%score: f32):
    iree_linalg_ext.yield %score : f32
  } -> tensor<8x4x1x128xf32>, tensor<8x4x1xf32>, tensor<8x4x1xf32>
  util.return %result#0, %result#1, %result#2
    : tensor<8x4x1x128xf32>, tensor<8x4x1xf32>, tensor<8x4x1xf32>
}
// CHECK-LABEL: func public @online_attention_unit_m_dim
//       CHECK:   %[[ATTN:.+]]:3 = iree_linalg_ext.online_attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5, d0, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5, d0, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1)>
//  CHECK-SAME:     ins({{.+}} : tensor<8x4x128xf32>, tensor<?x32x8x128xf32>, tensor<?x32x8x128xf32>, f32)
//  CHECK-SAME:     outs({{.+}} : tensor<8x4x128xf32>, tensor<8x4xf32>, tensor<8x4xf32>)
//   CHECK-NOT:     iree_linalg_ext.index
//       CHECK:     ^bb0(%[[SCORE:[a-zA-Z0-9]+]]: f32):
//       CHECK:       iree_linalg_ext.yield %[[SCORE]] : f32
//   CHECK-NOT:     iree_linalg_ext.index
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[ATTN]]#0
//  CHECK-SAME:     tensor<8x4x128xf32> into tensor<8x4x1x128xf32>
//       CHECK:   %[[EXPAND1:.+]] = tensor.expand_shape %[[ATTN]]#1
//  CHECK-SAME:     tensor<8x4xf32> into tensor<8x4x1xf32>
//       CHECK:   %[[EXPAND2:.+]] = tensor.expand_shape %[[ATTN]]#2
//  CHECK-SAME:     tensor<8x4xf32> into tensor<8x4x1xf32>
//       CHECK:   util.return %[[EXPAND]], %[[EXPAND1]], %[[EXPAND2]]

// -----

util.func public @online_attention_remap_index_after_unit_dim_drop(
    %query: tensor<1x8x64x64xf16>,
    %key: tensor<1x8x64x64xf16>,
    %value: tensor<1x8x64x64xf16>,
    %scale: f32,
    %output: tensor<1x8x64x64xf32>,
    %max: tensor<1x8x64xf32>,
    %sum: tensor<1x8x64xf32>) -> (tensor<1x8x64x64xf32>, tensor<1x8x64xf32>, tensor<1x8x64xf32>) {
  %result:3 = iree_linalg_ext.online_attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> ()>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]>
    ins(%query, %key, %value, %scale
      : tensor<1x8x64x64xf16>, tensor<1x8x64x64xf16>,
        tensor<1x8x64x64xf16>, f32)
    outs(%output, %max, %sum
      : tensor<1x8x64x64xf32>, tensor<1x8x64xf32>, tensor<1x8x64xf32>) {
  ^bb0(%score: f32):
    %q_index = iree_linalg_ext.index 2 : index
    %kv_index = iree_linalg_ext.index 3 : index
    %masked = arith.cmpi sge, %q_index, %kv_index : index
    %zero = arith.constant 0.000000e+00 : f32
    %result_score = arith.select %masked, %zero, %score : f32
    iree_linalg_ext.yield %result_score : f32
  } -> tensor<1x8x64x64xf32>, tensor<1x8x64xf32>, tensor<1x8x64xf32>
  util.return %result#0, %result#1, %result#2
    : tensor<1x8x64x64xf32>, tensor<1x8x64xf32>, tensor<1x8x64xf32>
}
// CHECK-LABEL: func public @online_attention_remap_index_after_unit_dim_drop
//       CHECK:   %[[ATTN:.+]]:3 = iree_linalg_ext.online_attention
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> ()>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d1)>,
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0, d1)>
//  CHECK-SAME:     ins({{.+}} : tensor<8x64x64xf16>, tensor<8x64x64xf16>, tensor<8x64x64xf16>, f32)
//  CHECK-SAME:     outs({{.+}} : tensor<8x64x64xf32>, tensor<8x64xf32>, tensor<8x64xf32>)
//       CHECK:     %[[Q_INDEX:.+]] = iree_linalg_ext.index 1 : index
//       CHECK:     %[[KV_INDEX:.+]] = iree_linalg_ext.index 2 : index
//   CHECK-NOT:     iree_linalg_ext.index 3
//       CHECK:     arith.cmpi sge, %[[Q_INDEX]], %[[KV_INDEX]] : index
//       CHECK:   %[[EXPAND0:.+]] = tensor.expand_shape %[[ATTN]]#0
//  CHECK-SAME:     tensor<8x64x64xf32> into tensor<1x8x64x64xf32>
//       CHECK:   %[[EXPAND1:.+]] = tensor.expand_shape %[[ATTN]]#1
//  CHECK-SAME:     tensor<8x64xf32> into tensor<1x8x64xf32>
//       CHECK:   %[[EXPAND2:.+]] = tensor.expand_shape %[[ATTN]]#2
//  CHECK-SAME:     tensor<8x64xf32> into tensor<1x8x64xf32>
//       CHECK:   util.return %[[EXPAND0]], %[[EXPAND1]], %[[EXPAND2]]

// -----

// Folding the unit batch dim shared by a dequantize and its convolution
// consumer collapses the quantized input, so the dequantize still feeds the
// convolution directly.
util.func public @dequantize_conv_unit_batch(%q: tensor<1x4x4x2xi8>, %s: tensor<f32>,
    %z: tensor<i8>, %filter: tensor<2x2x2x2xf32>) -> tensor<1x3x3x2xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %dqinit = tensor.empty() : tensor<1x4x4x2xf32>
  %dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                        affine_map<(d0, d1, d2, d3) -> ()>,
                        affine_map<(d0, d1, d2, d3) -> ()>,
                        affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]>
      ins(%q, %s, %z : tensor<1x4x4x2xi8>, tensor<f32>, tensor<i8>)
      outs(%dqinit : tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %init = tensor.empty() : tensor<1x3x3x2xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%init : tensor<1x3x3x2xf32>) -> tensor<1x3x3x2xf32>
  %conv = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>,
                       affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>,
                       affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel",
                        "reduction", "reduction", "reduction"]}
      ins(%dq, %filter : tensor<1x4x4x2xf32>, tensor<2x2x2x2xf32>)
      outs(%fill : tensor<1x3x3x2xf32>) {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %m = arith.mulf %in, %in_0 : f32
    %a = arith.addf %out, %m : f32
    linalg.yield %a : f32
  } -> tensor<1x3x3x2xf32>
  util.return %conv : tensor<1x3x3x2xf32>
}
// CHECK-LABEL: util.func public @dequantize_conv_unit_batch
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]:
//       CHECK:   %[[INPUT:.+]] = tensor.collapse_shape %[[ARG0]]
//  CHECK-SAME:       tensor<1x4x4x2xi8> into tensor<4x4x2xi8>
//       CHECK:   %[[DQ:.+]] = iree_linalg_ext.dequantize_affine
//  CHECK-SAME:       indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>
//  CHECK-SAME:       ins(%[[INPUT]],
//  CHECK-SAME:       -> tensor<4x4x2xf32>
// The dequantize feeds the convolution directly, with no collapse_shape in
// between.
//       CHECK:   linalg.generic
//  CHECK-SAME:       ins(%[[DQ]],

// -----

// A constant value may supply a dimension whose tensor type is still dynamic.
// Folding unit dimensions must preserve that type while shortening the reshape.
util.func public @fold_constant_dynamic_size(%arg0: tensor<?xf32>) -> tensor<?x784xf32> {
  %c1 = arith.constant 1 : index
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [%c1, 1, 1, 784] : tensor<?xf32> into tensor<?x1x1x784xf32>
  %collapsed = tensor.collapse_shape %expanded [[0, 1, 2], [3]] : tensor<?x1x1x784xf32> into tensor<?x784xf32>
  util.return %collapsed : tensor<?x784xf32>
}
// CHECK-LABEL: util.func public @fold_constant_dynamic_size
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[EXPANDED:.+]] = tensor.expand_shape %[[ARG0]] {{\[}}[0, 1]] output_shape [%[[C1]], 784] : tensor<?xf32> into tensor<?x784xf32>
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   util.return %[[EXPANDED]] : tensor<?x784xf32>

// -----

// non constant size stays dynamic
util.func public @preserve_unknown_dynamic_size(%arg0: tensor<?xf32>, %size: index) -> tensor<?x784xf32> {
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [%size, 1, 1, 784] : tensor<?xf32> into tensor<?x1x1x784xf32>
  %collapsed = tensor.collapse_shape %expanded [[0, 1, 2], [3]] : tensor<?x1x1x784xf32> into tensor<?x784xf32>
  util.return %collapsed : tensor<?x784xf32>
}
// CHECK-LABEL: util.func public @preserve_unknown_dynamic_size
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>, %[[SIZE:[a-zA-Z0-9]+]]: index
//       CHECK:   %[[EXPANDED:.+]] = tensor.expand_shape %[[ARG0]] {{\[}}[0, 1]] output_shape [%[[SIZE]], 784] : tensor<?xf32> into tensor<?x784xf32>
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   util.return %[[EXPANDED]] : tensor<?x784xf32>

// -----

// The 2x4 window with strides 8 and 6 reads rows 0 and 1 of the three input
// rows into the single output row.
util.func public @floor_mode_pooling_unit_output_row(%input: tensor<7x3x29x11xf32>, %init: tensor<7x1x5x11xf32>) -> tensor<7x1x5x11xf32> {
  %window = tensor.empty() : tensor<2x4xf32>
  %pool = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%input, %window : tensor<7x3x29x11xf32>, tensor<2x4xf32>)
      outs(%init : tensor<7x1x5x11xf32>) {
  ^bb0(%in: f32, %w: f32, %out: f32):
    %sum = arith.addf %in, %out : f32
    linalg.yield %sum : f32
  } -> tensor<7x1x5x11xf32>
  util.return %pool : tensor<7x1x5x11xf32>
}
// CHECK-LABEL: util.func public @floor_mode_pooling_unit_output_row
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   linalg.generic
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>
//  CHECK-SAME:       ins(%{{.+}}, %{{.+}} : tensor<7x3x29x11xf32>, tensor<2x4xf32>)
//  CHECK-SAME:       outs(%{{.+}} : tensor<7x1x5x11xf32>)
//   CHECK-NOT:   tensor.expand_shape

// -----

// The same reads in a strided convolution.
util.func public @strided_conv_unit_output_row(%input: tensor<7x3x29x11xf32>, %filter: tensor<2x4x11x13xf32>, %init: tensor<7x1x5x13xf32>) -> tensor<7x1x5x13xf32> {
  %conv = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d6)>,
                       affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>,
                       affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%input, %filter : tensor<7x3x29x11xf32>, tensor<2x4x11x13xf32>)
      outs(%init : tensor<7x1x5x13xf32>) {
  ^bb0(%in: f32, %f: f32, %out: f32):
    %mul = arith.mulf %in, %f : f32
    %sum = arith.addf %mul, %out : f32
    linalg.yield %sum : f32
  } -> tensor<7x1x5x13xf32>
  util.return %conv : tensor<7x1x5x13xf32>
}
// CHECK-LABEL: util.func public @strided_conv_unit_output_row
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   linalg.generic
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d6)>
//  CHECK-SAME:       ins(%{{.+}}, %{{.+}} : tensor<7x3x29x11xf32>, tensor<2x4x11x13xf32>)
//  CHECK-SAME:       outs(%{{.+}} : tensor<7x1x5x13xf32>)
//   CHECK-NOT:   tensor.expand_shape

// -----

// The window reads both input rows, so the unit output row folds away.
util.func public @window_spans_input_rows(%input: tensor<7x2x29x11xf32>, %init: tensor<7x1x5x11xf32>) -> tensor<7x1x5x11xf32> {
  %window = tensor.empty() : tensor<2x4xf32>
  %pool = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%input, %window : tensor<7x2x29x11xf32>, tensor<2x4xf32>)
      outs(%init : tensor<7x1x5x11xf32>) {
  ^bb0(%in: f32, %w: f32, %out: f32):
    %sum = arith.addf %in, %out : f32
    linalg.yield %sum : f32
  } -> tensor<7x1x5x11xf32>
  util.return %pool : tensor<7x1x5x11xf32>
}
// CHECK-LABEL: util.func public @window_spans_input_rows
//       CHECK:   tensor.collapse_shape %{{.+}} {{\[}}[0, 1], [2], [3]] : tensor<7x1x5x11xf32> into tensor<7x5x11xf32>
//       CHECK:   linalg.generic
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1 * 6 + d4, d2)>
//  CHECK-SAME:       ins(%{{.+}}, %{{.+}} : tensor<7x2x29x11xf32>, tensor<2x4xf32>)
//  CHECK-SAME:       outs(%{{.+}} : tensor<7x5x11xf32>)
//       CHECK:   tensor.expand_shape %{{.+}} {{\[}}[0, 1], [2], [3]] output_shape [7, 1, 5, 11]

// -----

// A dynamic row count cannot be compared with the window extent.
util.func public @floor_mode_pooling_dynamic_input_rows(%input: tensor<7x?x29x11xf32>, %init: tensor<7x1x5x11xf32>) -> tensor<7x1x5x11xf32> {
  %window = tensor.empty() : tensor<2x4xf32>
  %pool = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%input, %window : tensor<7x?x29x11xf32>, tensor<2x4xf32>)
      outs(%init : tensor<7x1x5x11xf32>) {
  ^bb0(%in: f32, %w: f32, %out: f32):
    %sum = arith.addf %in, %out : f32
    linalg.yield %sum : f32
  } -> tensor<7x1x5x11xf32>
  util.return %pool : tensor<7x1x5x11xf32>
}
// CHECK-LABEL: util.func public @floor_mode_pooling_dynamic_input_rows
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   linalg.generic
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>
//  CHECK-SAME:       ins(%{{.+}}, %{{.+}} : tensor<7x?x29x11xf32>, tensor<2x4xf32>)
//  CHECK-SAME:       outs(%{{.+}} : tensor<7x1x5x11xf32>)

// -----

// Keeping d0 for the read of %x turns the second read into d0 alone, so d1
// stays as well.
util.func public @window_kept_loop_exposes_second_read(%x: tensor<?x5xf32>, %y: tensor<2x5xf32>) -> tensor<1x1x3x5xf32> {
  %init = tensor.empty() : tensor<1x1x3x5xf32>
  %sum = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0 + d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0 + d1, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%x, %y : tensor<?x5xf32>, tensor<2x5xf32>)
      outs(%init : tensor<1x1x3x5xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<1x1x3x5xf32>
  util.return %sum : tensor<1x1x3x5xf32>
}
// CHECK-LABEL: util.func public @window_kept_loop_exposes_second_read
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   linalg.generic
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0 + d2, d3)>
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3) -> (d0 + d1, d3)>
//  CHECK-SAME:       ins(%{{.+}}, %{{.+}} : tensor<?x5xf32>, tensor<2x5xf32>)
//  CHECK-SAME:       outs(%{{.+}} : tensor<1x1x3x5xf32>)
//   CHECK-NOT:   tensor.expand_shape

// -----

// A dynamic window extent cannot be shown to span the single input row.
util.func public @floor_mode_pooling_dynamic_window(%input: tensor<7x1x29x11xf32>, %window: tensor<?x4xf32>, %init: tensor<7x1x5x11xf32>) -> tensor<7x1x5x11xf32> {
  %pool = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d4, d5)>,
                       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%input, %window : tensor<7x1x29x11xf32>, tensor<?x4xf32>)
      outs(%init : tensor<7x1x5x11xf32>) {
  ^bb0(%in: f32, %w: f32, %out: f32):
    %sum = arith.addf %in, %out : f32
    linalg.yield %sum : f32
  } -> tensor<7x1x5x11xf32>
  util.return %pool : tensor<7x1x5x11xf32>
}
// CHECK-LABEL: util.func public @floor_mode_pooling_dynamic_window
//   CHECK-NOT:   tensor.collapse_shape
//       CHECK:   linalg.generic
//  CHECK-SAME:       affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1 * 8 + d4, d2 * 6 + d5, d3)>
//  CHECK-SAME:       ins(%{{.+}}, %{{.+}} : tensor<7x1x29x11xf32>, tensor<?x4xf32>)
//  CHECK-SAME:       outs(%{{.+}} : tensor<7x1x5x11xf32>)
//   CHECK-NOT:   tensor.expand_shape
