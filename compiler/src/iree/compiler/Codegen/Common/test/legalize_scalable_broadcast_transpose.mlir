// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization))" --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering))" --split-input-file %s | FileCheck %s --check-prefix=CPU

// The broadcast introduces a non-trailing scalable dim that the transpose
// makes trailing (as when vectorizing `linalg.index` of a non-trailing dim with
// scalable vector sizes): broadcast to a unit dim, transpose, then broadcast to
// the scalable result.
func.func @broadcast_new_scalable_dim_transpose(%v: vector<8xindex>) -> vector<1x1x8x[8]xindex> {
  %0 = vector.broadcast %v : vector<8xindex> to vector<1x1x[8]x8xindex>
  %1 = vector.transpose %0, [0, 1, 3, 2] : vector<1x1x[8]x8xindex> to vector<1x1x8x[8]xindex>
  return %1 : vector<1x1x8x[8]xindex>
}
// CHECK-LABEL: func.func @broadcast_new_scalable_dim_transpose
//  CHECK-SAME:     %[[V:[a-zA-Z0-9_]+]]: vector<8xindex>
//       CHECK:   %[[B:.+]] = vector.broadcast %[[V]] : vector<8xindex> to vector<1x1x1x8xindex>
//       CHECK:   %[[T:.+]] = vector.transpose %[[B]], [0, 1, 3, 2] : vector<1x1x1x8xindex> to vector<1x1x8x1xindex>
//       CHECK:   %[[R:.+]] = vector.broadcast %[[T]] : vector<1x1x8x1xindex> to vector<1x1x8x[8]xindex>
//       CHECK:   return %[[R]]

// -----

// The leading scalable dim is a new dim of the broadcast. The transpose of the
// unit-dim vector only moves unit dims and folds away.
func.func @broadcast_leading_scalable_dim_transpose(%v: vector<1xindex>) -> vector<1x1x8x[8]xindex> {
  %0 = vector.broadcast %v : vector<1xindex> to vector<[8]x1x8x1xindex>
  %1 = vector.transpose %0, [3, 1, 2, 0] : vector<[8]x1x8x1xindex> to vector<1x1x8x[8]xindex>
  return %1 : vector<1x1x8x[8]xindex>
}
// CHECK-LABEL: func.func @broadcast_leading_scalable_dim_transpose
//  CHECK-SAME:     %[[V:[a-zA-Z0-9_]+]]: vector<1xindex>
//       CHECK:   %[[B:.+]] = vector.broadcast %[[V]] : vector<1xindex> to vector<1x1x8x1xindex>
//   CHECK-NOT:   vector.transpose
//       CHECK:   %[[R:.+]] = vector.broadcast %[[B]] : vector<1x1x8x1xindex> to vector<1x1x8x[8]xindex>
//       CHECK:   return %[[R]]

// -----

// The scalable dim is in the middle of the broadcast result.
func.func @broadcast_inner_scalable_dim_transpose(%v: vector<1xindex>) -> vector<1x1x8x[8]xindex> {
  %0 = vector.broadcast %v : vector<1xindex> to vector<1x[8]x8x1xindex>
  %1 = vector.transpose %0, [0, 3, 2, 1] : vector<1x[8]x8x1xindex> to vector<1x1x8x[8]xindex>
  return %1 : vector<1x1x8x[8]xindex>
}
// CHECK-LABEL: func.func @broadcast_inner_scalable_dim_transpose
//  CHECK-SAME:     %[[V:[a-zA-Z0-9_]+]]: vector<1xindex>
//       CHECK:   %[[B:.+]] = vector.broadcast %[[V]] : vector<1xindex> to vector<1x1x8x1xindex>
//   CHECK-NOT:   vector.transpose
//       CHECK:   %[[R:.+]] = vector.broadcast %[[B]] : vector<1x1x8x1xindex> to vector<1x1x8x[8]xindex>
//       CHECK:   return %[[R]]

// -----

// The broadcast is seen through a shape_cast that drops its new leading unit
// dims (as left by unit-dim dropping).
func.func @broadcast_shape_cast_transpose(%v: vector<8xindex>) -> vector<8x[8]xindex> {
  %0 = vector.broadcast %v : vector<8xindex> to vector<1x1x[8]x8xindex>
  %1 = vector.shape_cast %0 : vector<1x1x[8]x8xindex> to vector<[8]x8xindex>
  %2 = vector.transpose %1, [1, 0] : vector<[8]x8xindex> to vector<8x[8]xindex>
  return %2 : vector<8x[8]xindex>
}
// CHECK-LABEL: func.func @broadcast_shape_cast_transpose
//  CHECK-SAME:     %[[V:[a-zA-Z0-9_]+]]: vector<8xindex>
//       CHECK:   %[[B:.+]] = vector.broadcast %[[V]] : vector<8xindex> to vector<1x8xindex>
//       CHECK:   %[[T:.+]] = vector.transpose %[[B]], [1, 0] : vector<1x8xindex> to vector<8x1xindex>
//       CHECK:   %[[R:.+]] = vector.broadcast %[[T]] : vector<8x1xindex> to vector<8x[8]xindex>
//       CHECK:   return %[[R]]

// The same chain, as left by unit-dim dropping before CPU virtual vector
// lowering, is also legalized there.
// CPU-LABEL: func.func @broadcast_shape_cast_transpose
//  CPU-SAME:     %[[V:[a-zA-Z0-9_]+]]: vector<8xindex>
//       CPU:   %[[B:.+]] = vector.broadcast %[[V]] : vector<8xindex> to vector<1x8xindex>
//       CPU:   %[[T:.+]] = vector.transpose %[[B]], [1, 0] : vector<1x8xindex> to vector<8x1xindex>
//       CPU:   %[[R:.+]] = vector.broadcast %[[T]] : vector<8x1xindex> to vector<8x[8]xindex>
//       CPU:   return %[[R]]

// -----

// Negative: the shape_cast drops the unit dim that the broadcast source maps
// to, so it is not looked through. Broadcasting the source directly to the
// cast type would be legal, but would change the lane order: the first four
// lanes of the cast are a, b, a, b, while a direct broadcast gives a, a, b, b.
func.func @no_legalize_shape_cast_drops_source_dim(%v: vector<2x1xindex>) -> vector<2x2x[4]xindex> {
  %0 = vector.broadcast %v : vector<2x1xindex> to vector<[4]x2x2x1xindex>
  %1 = vector.shape_cast %0 : vector<[4]x2x2x1xindex> to vector<[4]x2x2xindex>
  %2 = vector.transpose %1, [1, 2, 0] : vector<[4]x2x2xindex> to vector<2x2x[4]xindex>
  return %2 : vector<2x2x[4]xindex>
}
// CHECK-LABEL: func.func @no_legalize_shape_cast_drops_source_dim
//       CHECK:   %[[B:.+]] = vector.broadcast %{{.+}} : vector<2x1xindex> to vector<[4]x2x2x1xindex>
//       CHECK:   %[[C:.+]] = vector.shape_cast %[[B]] : vector<[4]x2x2x1xindex> to vector<[4]x2x2xindex>
//       CHECK:   %[[T:.+]] = vector.transpose %[[C]], [1, 2, 0] : vector<[4]x2x2xindex> to vector<2x2x[4]xindex>
//       CHECK:   return %[[T]]

// -----

// Negative: the source dim under the non-trailing scalable dim is not a unit
// dim, so the scalable dim is not broadcast and cannot be replaced.
func.func @no_legalize_scalable_source_dim(%v: vector<[8]x8xindex>) -> vector<1x8x[8]xindex> {
  %0 = vector.broadcast %v : vector<[8]x8xindex> to vector<1x[8]x8xindex>
  %1 = vector.transpose %0, [0, 2, 1] : vector<1x[8]x8xindex> to vector<1x8x[8]xindex>
  return %1 : vector<1x8x[8]xindex>
}
// CHECK-LABEL: func.func @no_legalize_scalable_source_dim
//       CHECK:   %[[B:.+]] = vector.broadcast %{{.+}} : vector<[8]x8xindex> to vector<1x[8]x8xindex>
//       CHECK:   %[[T:.+]] = vector.transpose %[[B]], [0, 2, 1] : vector<1x[8]x8xindex> to vector<1x8x[8]xindex>
//       CHECK:   return %[[T]]

// -----

// Negative: the source dim under the non-trailing scalable dim is a scalable
// unit dim `[1]`, which holds vscale distinct lanes, so the scalable dim is not
// broadcast and cannot be replaced.
func.func @no_legalize_scalable_unit_source_dim(%v: vector<[1]x8xindex>) -> vector<1x8x[1]xindex> {
  %0 = vector.broadcast %v : vector<[1]x8xindex> to vector<1x[1]x8xindex>
  %1 = vector.transpose %0, [0, 2, 1] : vector<1x[1]x8xindex> to vector<1x8x[1]xindex>
  return %1 : vector<1x8x[1]xindex>
}
// CHECK-LABEL: func.func @no_legalize_scalable_unit_source_dim
//       CHECK:   %[[B:.+]] = vector.broadcast %{{.+}} : vector<[1]x8xindex> to vector<1x[1]x8xindex>
//       CHECK:   %[[T:.+]] = vector.transpose %[[B]], [0, 2, 1] : vector<1x[1]x8xindex> to vector<1x8x[1]xindex>
//       CHECK:   return %[[T]]

// -----

// Negative: the transpose result still has a non-trailing scalable dim.
func.func @no_legalize_non_trailing_scalable_result(%v: vector<8xindex>) -> vector<2x[4]x8xindex> {
  %0 = vector.broadcast %v : vector<8xindex> to vector<[4]x2x8xindex>
  %1 = vector.transpose %0, [1, 0, 2] : vector<[4]x2x8xindex> to vector<2x[4]x8xindex>
  return %1 : vector<2x[4]x8xindex>
}
// CHECK-LABEL: func.func @no_legalize_non_trailing_scalable_result
//       CHECK:   %[[B:.+]] = vector.broadcast %{{.+}} : vector<8xindex> to vector<[4]x2x8xindex>
//       CHECK:   %[[T:.+]] = vector.transpose %[[B]], [1, 0, 2] : vector<[4]x2x8xindex> to vector<2x[4]x8xindex>
//       CHECK:   return %[[T]]
