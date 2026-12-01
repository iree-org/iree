// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-dispatch-creation-form-scalar-dispatches))" --split-input-file %s | FileCheck %s

#map = affine_map<() -> ()>
util.func public @simpleDAG(
    %arg0 : tensor<f32>, %arg1 : tensor<f32>, %arg2 : tensor<f32>, %arg3 : tensor<f32>)
    -> (tensor<f32>, tensor<f32>) {
  %0 = tensor.empty() : tensor<f32>
  %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = []}
      ins(%arg0, %arg1 : tensor<f32>, tensor<f32>) outs(%0 : tensor<f32>) {
    ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
      %2 = arith.addf %b0, %b1 : f32
      linalg.yield %2 : f32
    } -> tensor<f32>
  %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = []}
      ins(%1, %arg3 : tensor<f32>, tensor<f32>) outs(%0 : tensor<f32>) {
    ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
      %4 = arith.mulf %b0, %b1 : f32
      linalg.yield %4 : f32
    } -> tensor<f32>
  %5 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = []}
      ins(%arg2, %3 : tensor<f32>, tensor<f32>) outs(%0 : tensor<f32>) {
    ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
      %6 = arith.subf %b1, %b0 : f32
      linalg.yield %6 : f32
    } -> tensor<f32>
  util.return %1, %5 : tensor<f32>, tensor<f32>
}
// CHECK-LABEL: util.func public @simpleDAG(
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<f32>
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<f32>
//  CHECK-SAME:     %[[ARG2:[a-zA-Z0-9]+]]: tensor<f32>
//  CHECK-SAME:     %[[ARG3:[a-zA-Z0-9]+]]: tensor<f32>)
//       CHECK:   %[[RESULT:.+]]:2 = flow.dispatch.region
//       CHECK:     %[[GENERIC1:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[ARG0]], %[[ARG1]] :
//       CHECK:     %[[GENERIC2:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[GENERIC1]], %[[ARG3]] :
//       CHECK:     %[[GENERIC3:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[ARG2]], %[[GENERIC2]] :
//       CHECK:     flow.return %[[GENERIC3]], %[[GENERIC1]]
//       CHECK:     count() -> (index, index, index)
//  CHECK-NEXT:       %[[C1:.+]] = arith.constant 1 : index
//  CHECK-NEXT:       flow.return %[[C1]], %[[C1]], %[[C1]]
//       CHECK:   util.return %[[RESULT]]#1, %[[RESULT]]#0

// -----

#map = affine_map<() -> ()>
util.func public @simpleHorizontal(
    %arg0 : tensor<f32>, %arg1 : tensor<f32>, %arg2 : tensor<f32>, %arg3 : tensor<f32>)
    -> (tensor<f32>, tensor<f32>) {
  %0 = tensor.empty() : tensor<f32>
  %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = []}
      ins(%arg0, %arg1 : tensor<f32>, tensor<f32>) outs(%0 : tensor<f32>) {
    ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
      %2 = arith.addf %b0, %b1 : f32
      linalg.yield %2 : f32
    } -> tensor<f32>
  %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = []}
      ins(%1, %arg2 : tensor<f32>, tensor<f32>) outs(%0 : tensor<f32>) {
    ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
      %4 = arith.mulf %b0, %b1 : f32
      linalg.yield %4 : f32
    } -> tensor<f32>
  %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []}
      ins(%arg3 : tensor<f32>) outs(%0 : tensor<f32>) {
    ^bb0(%b0: f32, %b1 : f32) :
      %6 = arith.addf %b0, %b0 : f32
      linalg.yield %6 : f32
    } -> tensor<f32>
  util.return %3, %5 : tensor<f32>, tensor<f32>
}
// CHECK-LABEL: util.func public @simpleHorizontal
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<f32>
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<f32>
//  CHECK-SAME:     %[[ARG2:[a-zA-Z0-9]+]]: tensor<f32>
//  CHECK-SAME:     %[[ARG3:[a-zA-Z0-9]+]]: tensor<f32>
//       CHECK:   %[[RESULT:.+]]:2 = flow.dispatch.region
//       CHECK:     %[[GENERIC1:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[ARG0]], %[[ARG1]] :
//       CHECK:     %[[GENERIC2:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[GENERIC1]], %[[ARG2]] :
//       CHECK:     %[[GENERIC3:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[ARG3]] :
//       CHECK:     flow.return %[[GENERIC3]], %[[GENERIC2]]
//       CHECK:     count() -> (index, index, index)
//  CHECK-NEXT:       %[[C1:.+]] = arith.constant 1 : index
//  CHECK-NEXT:       flow.return %[[C1]], %[[C1]], %[[C1]]
//       CHECK:   util.return %[[RESULT]]#1, %[[RESULT]]#0

// -----

#map0 = affine_map<() -> ()>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (d0)>
#map3 = affine_map<(d0) -> (d0)>
util.func public @interleaving(
      %arg0 : tensor<1x1xf32>, %arg1 : tensor<1xf32>, %arg2 : tensor<f32>, %arg3 : tensor<f32>)
      -> (tensor<f32>, tensor<1xf32>) {
    %cst = arith.constant 0.0 : f32
    %0 = tensor.empty() : tensor<1xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<1xf32>) -> tensor<1xf32>
    %2 = linalg.generic {indexing_maps = [#map1, #map2, #map2], iterator_types = ["parallel", "reduction"]}
        ins(%arg0, %arg1 : tensor<1x1xf32>, tensor<1xf32>) outs(%1 : tensor<1xf32>) {
      ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
        %3 = arith.mulf %b0, %b1 : f32
        %4 = arith.addf %3, %b2 : f32
        linalg.yield %4 : f32
      } -> tensor<1xf32>
    %5 = tensor.empty() : tensor<f32>
    %6 = linalg.generic {indexing_maps = [#map0, #map0, #map0], iterator_types = []}
        ins(%arg2, %arg3 : tensor<f32>, tensor<f32>) outs(%5 : tensor<f32>) {
      ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
        %7 = arith.subf %b1, %b0 : f32
        linalg.yield %7 : f32
      } -> tensor<f32>
      cf.br ^b1
  ^b1:
    %7 = linalg.generic {indexing_maps = [#map3, #map3, #map3], iterator_types = ["parallel"]}
        ins(%2, %arg1 : tensor<1xf32>, tensor<1xf32>) outs(%0 : tensor<1xf32>) {
      ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
        %8 = arith.mulf %b0, %b1 : f32
        linalg.yield %8 : f32
      } -> tensor<1xf32>
    %9 = linalg.generic {indexing_maps = [#map0, #map0, #map0], iterator_types = []}
        ins(%6, %arg3 : tensor<f32>, tensor<f32>) outs(%5 : tensor<f32>) {
      ^bb0(%b0: f32, %b1 : f32, %b2 : f32) :
        %10 = arith.divf %b1, %b0 : f32
        linalg.yield %10 : f32
      } -> tensor<f32>
    util.return %9, %7 : tensor<f32>, tensor<1xf32>
}
// CHECK-LABEL: util.func public @interleaving(
//  CHECK-SAME:     %[[ARG0:.+]]: tensor<1x1xf32>,
//  CHECK-SAME:     %[[ARG1:.+]]: tensor<1xf32>,
//  CHECK-SAME:     %[[ARG2:.+]]: tensor<f32>,
//  CHECK-SAME:     %[[ARG3:.+]]: tensor<f32>)
//       CHECK:     %[[EMPTY0:.+]] = tensor.empty() : tensor<1xf32>
//       CHECK:     %[[FILL:.+]] = linalg.fill
//  CHECK-SAME:         outs(%[[EMPTY0]] :
//       CHECK:     %[[EMPTY1:.+]] = tensor.empty() : tensor<f32>
//       CHECK:   %[[DISPATCH0:.+]]:2 = flow.dispatch.region
//       CHECK:     %[[GENERIC0:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[ARG0]], %[[ARG1]] :
//  CHECK-SAME:         outs(%[[FILL]] :
//       CHECK:     %[[GENERIC1:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[ARG2]], %[[ARG3]] :
//  CHECK-SAME:         outs(%[[EMPTY1]] :
//       CHECK:    flow.return %[[GENERIC1]], %[[GENERIC0]]
//       CHECK: ^bb1:
//   CHECK-DAG:   %[[DISPATCH1:.+]]:2 = flow.dispatch.region
//       CHECK:     %[[GENERIC2:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[DISPATCH0]]#1, %[[ARG1]] :
//  CHECK-SAME:         outs(%[[EMPTY0]] :
//       CHECK:     %[[GENERIC3:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[DISPATCH0]]#0, %[[ARG3]] :
//  CHECK-SAME:         outs(%[[EMPTY1]] :
//       CHECK:    flow.return %[[GENERIC3]], %[[GENERIC2]]
//       CHECK:  util.return %[[DISPATCH1]]#0, %[[DISPATCH1]]#1

// -----

#map = affine_map<() -> ()>
util.func public @cloneable_op_in_chain(%arg0: i32, %arg1: i1, %arg2: tensor<i32>, %arg7: i32) -> (tensor<i32>, tensor<i32>) {
  %0 = linalg.generic {indexing_maps = [#map], iterator_types = []} outs(%arg2 : tensor<i32>) {
  ^bb0(%out: i32):
    %2 = arith.select %arg1, %arg7, %arg0 : i32
    linalg.yield %2 : i32
  } -> tensor<i32>
  %extracted = tensor.extract %0[] : tensor<i32>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = []} outs(%arg2 : tensor<i32>) {
  ^bb0(%out: i32):
    %2 = arith.select %arg1, %arg7, %extracted : i32
    linalg.yield %2 : i32
  } -> tensor<i32>
  util.return %0, %1 : tensor<i32>, tensor<i32>
}

// CHECK-LABEL: util.func public @cloneable_op_in_chain(
//       CHECK:   %[[DISPATCH0:.+]] = flow.dispatch.region
//       CHECK:   %[[DISPATCH1:.+]] = flow.dispatch.region

// -----

#map = affine_map<() -> ()>
util.func public @cloneable_op_used_after(%arg0: i32, %arg1: i1, %arg2: tensor<i32>, %arg7: i32) -> (tensor<i32>, tensor<i32>, i32) {
  %0 = linalg.generic {indexing_maps = [#map], iterator_types = []} outs(%arg2 : tensor<i32>) {
  ^bb0(%out: i32):
    %2 = arith.select %arg1, %arg7, %arg0 : i32
    linalg.yield %2 : i32
  } -> tensor<i32>
  %extracted = tensor.extract %0[] : tensor<i32>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = []} outs(%arg2 : tensor<i32>) {
  ^bb0(%out: i32):
    %2 = arith.select %arg1, %arg7, %extracted : i32
    linalg.yield %2 : i32
  } -> tensor<i32>
  util.return %0, %1, %extracted : tensor<i32>, tensor<i32>, i32
}

// CHECK-LABEL: util.func public @cloneable_op_used_after
//       CHECK:   %[[DISPATCH0:.+]] = flow.dispatch.region
//       CHECK:   %[[DISPATCH1:.+]] = flow.dispatch.region

// -----

#map = affine_map<() -> ()>
util.func public @cloneable_op_only_used_after(%arg0: i32, %arg1: i1, %arg2: tensor<i32>, %arg7: i32) -> (tensor<i32>, tensor<i32>, i32) {
  %0 = linalg.generic {indexing_maps = [#map], iterator_types = []} outs(%arg2 : tensor<i32>) {
  ^bb0(%out: i32):
    %2 = arith.select %arg1, %arg7, %arg0 : i32
    linalg.yield %2 : i32
  } -> tensor<i32>
  %extracted = tensor.extract %0[] : tensor<i32>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = []} outs(%arg2 : tensor<i32>) {
  ^bb0(%out: i32):
    %extracted2 = tensor.extract %arg2[] : tensor<i32>
    %2 = arith.select %arg1, %arg7, %extracted2 : i32
    linalg.yield %2 : i32
  } -> tensor<i32>
  util.return %0, %1, %extracted : tensor<i32>, tensor<i32>, i32
}

// CHECK-LABEL: util.func public @cloneable_op_only_used_after
//       CHECK:   %[[DISPATCH0:.+]] = flow.dispatch.region
//       CHECK:   %[[DISPATCH1:.+]] = flow.dispatch.region

// -----

#map = affine_map<() -> ()>
util.func public @horizontal_binding_budget(%arg0: tensor<i32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> (tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>) {
  %empty = tensor.empty() : tensor<i64>
  %result0 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg1 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg2 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result4 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result6 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result9 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result10 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result11 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  %result13 = linalg.generic {indexing_maps = [#map, #map], iterator_types = []} ins(%arg0 : tensor<i32>) outs(%empty : tensor<i64>) {
  ^bb0(%in: i32, %out: i64):
    %cast = arith.extsi %in : i32 to i64
    linalg.yield %cast : i64
  } -> tensor<i64>
  util.return %result0, %result1, %result2, %result3, %result4, %result5, %result6, %result7, %result8, %result9, %result10, %result11, %result12, %result13 : tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>
}

// Fourteen escaping outputs plus three distinct inputs exceed the portable
// budget of sixteen. The later thirteen-output group exactly fits with its
// three inputs, even though one of those inputs is used repeatedly.
// CHECK-LABEL: util.func public @horizontal_binding_budget(
// CHECK: %[[FIRST:.+]] = flow.dispatch.region -> (tensor<i64>)
// CHECK-COUNT-1: linalg.generic
// CHECK: flow.return
// CHECK: %[[SECOND:.+]]:13 = flow.dispatch.region -> (tensor<i64>
// CHECK-COUNT-13: linalg.generic
// CHECK: flow.return
// CHECK: util.return %[[FIRST]], %[[SECOND]]#1, %[[SECOND]]#2, %[[SECOND]]#3, %[[SECOND]]#4, %[[SECOND]]#5, %[[SECOND]]#6, %[[SECOND]]#7, %[[SECOND]]#8, %[[SECOND]]#9, %[[SECOND]]#10, %[[SECOND]]#11, %[[SECOND]]#12, %[[SECOND]]#0
