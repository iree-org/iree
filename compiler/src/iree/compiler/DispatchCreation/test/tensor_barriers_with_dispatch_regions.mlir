// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(util.func(iree-dispatch-creation-insert-tensor-barriers, iree-dispatch-creation-fold-reshapes-into-tensor-barriers, iree-dispatch-creation-collapse-dimensions))" %s | FileCheck %s

// A reshape in a dispatch region that exists before the barriers are inserted
// must still be hoisted out of the region.

util.func public @static_reshape(%arg0: !hal.buffer_view) -> !hal.buffer_view {
  %0 = hal.tensor.import %arg0 : !hal.buffer_view -> tensor<2x3x4xf32>
  %1 = flow.dispatch.region -> (tensor<2x12xf32>) {
    %2 = tensor.collapse_shape %0 [[0], [1, 2]] : tensor<2x3x4xf32> into tensor<2x12xf32>
    flow.return %2 : tensor<2x12xf32>
  }
  %3 = hal.tensor.export %1 : tensor<2x12xf32> -> !hal.buffer_view
  util.return %3 : !hal.buffer_view
}
// CHECK-LABEL: util.func public @static_reshape
//       CHECK:   %[[IMPORT:.+]] = hal.tensor.import
//       CHECK:   %[[START:.+]] = iree_tensor_ext.compute_barrier.start %[[IMPORT]]
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[START]]
//       CHECK:   %[[REGION:.+]] = flow.dispatch.region
//   CHECK-NOT:     tensor.collapse_shape
//       CHECK:     flow.return
//       CHECK:   %[[END:.+]] = iree_tensor_ext.compute_barrier.end %[[REGION]]
//       CHECK:   hal.tensor.export %[[END]]

// -----

util.func public @dynamic_reshape(%arg0: tensor<?x4xf32>, %arg1: index) -> tensor<?xf32> {
  %0 = flow.dispatch.region -> (tensor<?xf32>{%arg1}) {
    %1 = tensor.collapse_shape %arg0 [[0, 1]] : tensor<?x4xf32> into tensor<?xf32>
    flow.return %1 : tensor<?xf32>
  }
  util.return %0 : tensor<?xf32>
}
// CHECK-LABEL: util.func public @dynamic_reshape
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?x4xf32>
//       CHECK:   %[[START:.+]] = iree_tensor_ext.compute_barrier.start %[[ARG0]]
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[START]]
//       CHECK:   %[[REGION:.+]] = flow.dispatch.region
//   CHECK-NOT:     tensor.collapse_shape
//       CHECK:     flow.return
//       CHECK:   %[[END:.+]] = iree_tensor_ext.compute_barrier.end %[[REGION]]
//       CHECK:   util.return %[[END]]

// -----

// Two reshapes in sequence. The first one is hoisted above the region and the
// second one below it.
util.func public @reshape_chain(%arg0: tensor<2x3x4xf32>) -> tensor<6x2x2xf32> {
  %0 = flow.dispatch.region -> (tensor<6x2x2xf32>) {
    %1 = tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>
    %2 = tensor.expand_shape %1 [[0], [1, 2]] output_shape [6, 2, 2] : tensor<6x4xf32> into tensor<6x2x2xf32>
    flow.return %2 : tensor<6x2x2xf32>
  }
  util.return %0 : tensor<6x2x2xf32>
}
// CHECK-LABEL: util.func public @reshape_chain
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<2x3x4xf32>
//       CHECK:   %[[START:.+]] = iree_tensor_ext.compute_barrier.start %[[ARG0]]
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[START]]
//       CHECK:   %[[REGION:.+]] = flow.dispatch.region
//       CHECK:     flow.return %[[COLLAPSE]]
//       CHECK:   %[[EXPAND:.+]] = tensor.expand_shape %[[REGION]]
//       CHECK:   %[[END:.+]] = iree_tensor_ext.compute_barrier.end %[[EXPAND]]
//       CHECK:   util.return %[[END]]
