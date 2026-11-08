// RUN: iree-opt --split-input-file --mlir-print-op-generic %s | iree-opt --split-input-file | FileCheck %s
// RUN: iree-opt --split-input-file %s | iree-opt --split-input-file | FileCheck %s

func.func @sort_tensor(%arg0: tensor<128xi32>) -> tensor<128xi32> {
  %empty = tensor.empty() : tensor<128xi32>
  %0 = iree_linalg_ext.sort
    dimension(0)
    ins(%arg0 : tensor<128xi32>) outs(%empty : tensor<128xi32>) {
  ^bb0(%arg1: i32, %arg2: i32):
    %1 = arith.cmpi sgt, %arg1, %arg2 : i32
    iree_linalg_ext.yield %1 : i1
  } -> tensor<128xi32>
  return %0 : tensor<128xi32>
}
// CHECK-LABEL: func.func @sort_tensor(
// CHECK:         %[[EMPTY:.+]] = tensor.empty() : tensor<128xi32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK:           dimension(0)
// CHECK:           ins(%{{.+}} : tensor<128xi32>) outs(%[[EMPTY]] : tensor<128xi32>)
// CHECK:           iree_linalg_ext.yield

// -----

func.func @sort_stable_tensor(%arg0: tensor<128xi32>) -> tensor<128xi32> {
  %empty = tensor.empty() : tensor<128xi32>
  %0 = iree_linalg_ext.sort
    dimension(0) is_stable(true)
    ins(%arg0 : tensor<128xi32>) outs(%empty : tensor<128xi32>) {
  ^bb0(%arg1: i32, %arg2: i32):
    %1 = arith.cmpi sgt, %arg1, %arg2 : i32
    iree_linalg_ext.yield %1 : i1
  } -> tensor<128xi32>
  return %0 : tensor<128xi32>
}
// CHECK-LABEL: func.func @sort_stable_tensor(
// CHECK:         iree_linalg_ext.sort
// CHECK-SAME:      dimension(0) is_stable(true)
// CHECK-SAME:      ins(%{{.+}} : tensor<128xi32>)

// -----

func.func @sort_memref(%arg0: memref<128xi32>) {
  iree_linalg_ext.sort dimension(0)
    ins(%arg0 : memref<128xi32>) outs(%arg0 : memref<128xi32>) {
  ^bb0(%arg1: i32, %arg2: i32):
    %0 = arith.cmpi sgt, %arg1, %arg2 : i32
    iree_linalg_ext.yield %0 : i1
  }
  return
}
// CHECK-LABEL: func.func @sort_memref(
// CHECK:         iree_linalg_ext.sort
// CHECK-SAME:      dimension(0)
// CHECK-SAME:      outs({{.*}})
// CHECK:           iree_linalg_ext.yield

// -----

func.func @sort_multi_result_tensor(
    %arg0: tensor<?x?xi32>, %arg1: tensor<?x?xf32>)
    -> (tensor<?x?xi32>, tensor<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?xi32>
  %c1 = arith.constant 1 : index
  %d1 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
  %d2 = tensor.dim %arg1, %c0 : tensor<?x?xf32>
  %d3 = tensor.dim %arg1, %c1 : tensor<?x?xf32>
  %empty0 = tensor.empty(%d0, %d1) : tensor<?x?xi32>
  %empty1 = tensor.empty(%d2, %d3) : tensor<?x?xf32>
  %0:2 = iree_linalg_ext.sort dimension(0)
      ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xf32>) outs(%empty0, %empty1 : tensor<?x?xi32>, tensor<?x?xf32>) {
      ^bb0(%arg2: i32, %arg3: i32, %arg4 : f32, %arg5 : f32):
        %1 = arith.cmpf ogt, %arg4, %arg5 : f32
        iree_linalg_ext.yield %1 : i1
      } -> tensor<?x?xi32>, tensor<?x?xf32>
  return %0#0, %0#1 : tensor<?x?xi32>, tensor<?x?xf32>
}
// CHECK-LABEL: func.func @sort_multi_result_tensor(
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<?x?xi32>
//  CHECK-SAME:   %[[ARG1:.+]]: tensor<?x?xf32>
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[D0:.+]] = tensor.dim %[[ARG0]], %[[C0]] : tensor<?x?xi32>
//   CHECK-DAG:   %[[D1:.+]] = tensor.dim %[[ARG0]], %[[C1]] : tensor<?x?xi32>
//   CHECK-DAG:   %[[D2:.+]] = tensor.dim %[[ARG1]], %[[C0]] : tensor<?x?xf32>
//   CHECK-DAG:   %[[D3:.+]] = tensor.dim %[[ARG1]], %[[C1]] : tensor<?x?xf32>
//   CHECK-DAG:   %[[EMPTY0:.+]] = tensor.empty(%[[D0]], %[[D1]]) : tensor<?x?xi32>
//   CHECK-DAG:   %[[EMPTY1:.+]] = tensor.empty(%[[D2]], %[[D3]]) : tensor<?x?xf32>
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.sort
//       CHECK:       dimension(0)
//       CHECK:       ins(%[[ARG0]], %[[ARG1]] : tensor<?x?xi32>,
//       CHECK:           tensor<?x?xf32>) outs(%[[EMPTY0]], %[[EMPTY1]] : tensor<?x?xi32>, tensor<?x?xf32>)
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @sort_multi_result_memref(
    %arg0: memref<?x?xi32>, %arg1: memref<?x?xf32>) {
  iree_linalg_ext.sort dimension(0)
     ins(%arg0, %arg1 : memref<?x?xi32>, memref<?x?xf32>) outs(%arg0, %arg1 : memref<?x?xi32>, memref<?x?xf32>) {
     ^bb0(%arg2: i32, %arg3: i32, %arg4 : f32, %arg5 : f32):
       %1 = arith.cmpf ogt, %arg4, %arg5 : f32
       iree_linalg_ext.yield %1 : i1
     }
  return
}
// CHECK-LABEL: func.func @sort_multi_result_memref(
//  CHECK-SAME:   %[[ARG0:.+]]: memref<?x?xi32>
//  CHECK-SAME:   %[[ARG1:.+]]: memref<?x?xf32>
//       CHECK:   iree_linalg_ext.sort dimension(0)
//  CHECK-SAME:      outs(%[[ARG0]], %[[ARG1]]

// -----

func.func @scatter_tensor_dynamic(
    %original: tensor<?x?xf32>, %indices: tensor<?x1xi32>,
    %update: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<?x?xf32>, tensor<?x1xi32>)
    outs(%original: tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @scatter_tensor_dynamic(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<?x1xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_tensor_masked(
    %original: tensor<8xi32>, %indices: tensor<3x1xi32>,
    %mask: tensor<3xi1>, %update: tensor<3xi32>) -> tensor<8xi32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices, %mask : tensor<3xi32>, tensor<3x1xi32>, tensor<3xi1>)
    outs(%original: tensor<8xi32>) {
    ^bb0(%arg1: i32, %arg2: i32):
      %1 = arith.addi %arg1, %arg2 : i32
      iree_linalg_ext.yield %1 : i32
    } -> tensor<8xi32>
  return %0 : tensor<8xi32>
}
// CHECK-LABEL: func.func @scatter_tensor_masked(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<8xi32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<3x1xi32>
//  CHECK-SAME:   %[[MASK:[a-zA-Z0-9_]+]]: tensor<3xi1>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<3xi32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]], %[[MASK]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : i32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_tensor_partial_dynamic(
    %original: tensor<?x?xf32>, %indices: tensor<?x1xi32>,
    %update: tensor<?x10xf32>) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<?x10xf32>, tensor<?x1xi32>)
    outs(%original: tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @scatter_tensor_partial_dynamic(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<?x1xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<?x10xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_tensor_dynamic_implicit_indices(
    %original: tensor<?x?xf32>, %indices: tensor<?xi32>,
    %update: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<?x?xf32>, tensor<?xi32>)
    outs(%original: tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @scatter_tensor_dynamic_implicit_indices(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<?xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_repeated_tensor_dynamic(
    %original: tensor<?x?xf32>, %indices: tensor<?x1xi32>,
    %update: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(false)
    ins(%update, %indices : tensor<?x?xf32>, tensor<?x1xi32>)
    outs(%original: tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @scatter_repeated_tensor_dynamic(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<?x1xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(false)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_tensor_static(
    %original: tensor<128x3xf32>, %indices: tensor<48x1xi32>,
    %update: tensor<48x3xf32>) -> tensor<128x3xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<48x3xf32>, tensor<48x1xi32>)
    outs(%original: tensor<128x3xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<128x3xf32>
  return %0 : tensor<128x3xf32>
}
// CHECK-LABEL: func.func @scatter_tensor_static(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<128x3xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<48x1xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<48x3xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//       CHECK:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_tensor_static_implicit_indices(
    %original: tensor<128x3xf32>, %indices: tensor<48xi32>,
    %update: tensor<48x3xf32>) -> tensor<128x3xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<48x3xf32>, tensor<48xi32>)
    outs(%original: tensor<128x3xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<128x3xf32>
  return %0 : tensor<128x3xf32>
}
// CHECK-LABEL: func.func @scatter_tensor_static_implicit_indices(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<128x3xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<48xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<48x3xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//       CHECK:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_tensor_multi_index_depth(
    %original: tensor<1x128x3xf32>, %indices: tensor<48x2xi32>,
    %update: tensor<48x3xf32>) -> tensor<1x128x3xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0, 1]
    unique_indices(true)
    ins(%update, %indices : tensor<48x3xf32>, tensor<48x2xi32>)
    outs(%original: tensor<1x128x3xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<1x128x3xf32>
  return %0 : tensor<1x128x3xf32>
}
// CHECK-LABEL: func.func @scatter_tensor_multi_index_depth(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: tensor<1x128x3xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: tensor<48x2xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: tensor<48x3xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0, 1]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_memref_dynamic(
    %original: memref<?x?xf32>, %indices: memref<?x1xi32>,
    %update: memref<?x?xf32>) {
  iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : memref<?x?xf32>, memref<?x1xi32>)
    outs(%original: memref<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    }
  return
}
// CHECK-LABEL: func.func @scatter_memref_dynamic(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: memref<?x?xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: memref<?x1xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: memref<?x?xf32>
//       CHECK:   iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return

// -----

func.func @scatter_memref_static(
    %original: memref<128x3xf32>, %indices: memref<48x1xi32>,
    %update: memref<48x3xf32>) {
  iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : memref<48x3xf32>, memref<48x1xi32>)
    outs(%original: memref<128x3xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    }
  return
}
// CHECK-LABEL: func.func @scatter_memref_static(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: memref<128x3xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: memref<48x1xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: memref<48x3xf32>
//       CHECK:   iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return

// -----

func.func @scatter_memref_multi_index_depth(
    %original: memref<1x128x3xf32>, %indices: memref<48x2xi32>,
    %update: memref<48x3xf32>) {
  iree_linalg_ext.scatter
    dimension_map = [0, 1]
    unique_indices(true)
    ins(%update, %indices : memref<48x3xf32>, memref<48x2xi32>)
    outs(%original: memref<1x128x3xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    }
  return
}
// CHECK-LABEL: func.func @scatter_memref_multi_index_depth(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]: memref<1x128x3xf32>
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]: memref<48x2xi32>
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]: memref<48x3xf32>
//       CHECK:   iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0, 1]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return

// -----

func.func @scatter_update_scalar_1D(
    %original: tensor<8xi32>, %indices: tensor<3xi32>,
    %updates: tensor<3xi32>) -> tensor<8xi32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%updates, %indices : tensor<3xi32>, tensor<3xi32>)
    outs(%original : tensor<8xi32>)  {
    ^bb0(%arg0: i32, %arg1: i32):
      iree_linalg_ext.yield %arg0 : i32
    } -> tensor<8xi32>
  return %0 : tensor<8xi32>
}
// CHECK-LABEL: func.func @scatter_update_scalar_1D(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : i32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_update_i64_scalar_1D(
    %original: tensor<8xi32>, %indices: tensor<3x1xi64>,
    %updates: tensor<3xi32>) -> tensor<8xi32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%updates, %indices : tensor<3xi32>, tensor<3x1xi64>)
    outs(%original : tensor<8xi32>)  {
    ^bb0(%arg0: i32, %arg1: i32):
      iree_linalg_ext.yield %arg0 : i32
    } -> tensor<8xi32>
  return %0 : tensor<8xi32>
}
// CHECK-LABEL: func.func @scatter_update_i64_scalar_1D(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : i32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_update_scalar_2D(
    %original: tensor<4x3xi32>, %indices: tensor<3x2xi32>,
    %updates: tensor<3xi32>) -> tensor<4x3xi32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0, 1]
    unique_indices(true)
    ins(%updates, %indices : tensor<3xi32>, tensor<3x2xi32>)
    outs(%original : tensor<4x3xi32>)  {
    ^bb0(%arg0: i32, %arg1: i32):
      iree_linalg_ext.yield %arg0 : i32
    } -> tensor<4x3xi32>
  return %0 : tensor<4x3xi32>
}
// CHECK-LABEL: func.func @scatter_update_scalar_2D(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0, 1]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : i32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_update_slice_2D(
    %original: tensor<4x3xi32>, %indices: tensor<1x1xi32>,
    %updates: tensor<1x3xi32>) -> tensor<4x3xi32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%updates, %indices : tensor<1x3xi32>, tensor<1x1xi32>)
    outs(%original : tensor<4x3xi32>)  {
    ^bb0(%arg0: i32, %arg1: i32):
      iree_linalg_ext.yield %arg0 : i32
    } -> tensor<4x3xi32>
  return %0 : tensor<4x3xi32>
}
// CHECK-LABEL: func.func @scatter_update_slice_2D(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : i32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_batch_2D_dynamic(
    %update : tensor<48x?x?xf32>, %indices : tensor<48x?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<48x?x?xf32>, tensor<48x?x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @scatter_batch_2D_dynamic(
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_batch_2D_static(
    %update : tensor<48x?x1x10xf32>, %indices : tensor<48x?x1xi32>,
    %original : tensor<?x10xf32>) -> tensor<?x10xf32> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<48x?x1x10xf32>, tensor<48x?x1xi32>)
    outs(%original : tensor<?x10xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x10xf32>
  return %0 : tensor<?x10xf32>
}
// CHECK-LABEL: func.func @scatter_batch_2D_static(
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_rank_reduced(
    %update : tensor<48x10xf32>, %indices : tensor<48x1xi32>,
    %original : tensor<?x10xf32>) -> tensor<?x10xf32> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<48x10xf32>, tensor<48x1xi32>)
    outs(%original : tensor<?x10xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x10xf32>
  return %0 : tensor<?x10xf32>
}
// CHECK-LABEL: func.func @scatter_rank_reduced(
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_batch_2D_rank_reduced(
    %update : tensor<48x?x10xf32>, %indices : tensor<48x?x1xi32>,
    %original : tensor<?x10xf32>) -> tensor<?x10xf32> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<48x?x10xf32>, tensor<48x?x1xi32>)
    outs(%original : tensor<?x10xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x10xf32>
  return %0 : tensor<?x10xf32>
}
// CHECK-LABEL: func.func @scatter_batch_2D_rank_reduced(
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : f32
//       CHECK:   return %[[RESULT]]

// -----

func.func @scatter_update_slice_2D(
    %original: tensor<4x?xi32>, %indices: tensor<1x1xi32>,
    %updates: tensor<1x?xi32>) -> tensor<4x?xi32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%updates, %indices : tensor<1x?xi32>, tensor<1x1xi32>)
    outs(%original : tensor<4x?xi32>)  {
    ^bb0(%arg0: i32, %arg1: i32):
      iree_linalg_ext.yield %arg0 : i32
    } -> tensor<4x?xi32>
  return %0 : tensor<4x?xi32>
}
// CHECK-LABEL: func.func @scatter_update_slice_2D(
//  CHECK-SAME:   %[[ORIGINAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INDICES:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[UPDATE:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.scatter
//  CHECK-SAME:     dimension_map = [0]
//  CHECK-SAME:     unique_indices(true)
//  CHECK-SAME:     ins(%[[UPDATE]], %[[INDICES]]
//  CHECK-SAME:     outs(%[[ORIGINAL]]
//       CHECK:     iree_linalg_ext.yield %{{.+}} : i32
//       CHECK:   return %[[RESULT]]

// -----

func.func @gather_static(
    %source : tensor<10xf32>, %idx : tensor<1xi32>,
    %result : tensor<1xf32>) -> tensor<1xf32> {
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx : tensor<10xf32>, tensor<1xi32>)
    outs(%result : tensor<1xf32>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}
// CHECK-LABEL: func.func @gather_static(
// CHECK-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[IDX:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//      CHECK:   %[[VAL:.+]] = iree_linalg_ext.gather
// CHECK-SAME:     dimension_map = [0]
// CHECK-SAME:     ins(%[[SOURCE]], %[[IDX]]
// CHECK-SAME:     outs(%[[RESULT]]
//      CHECK:   return %[[VAL]]

// -----

func.func @gather_static_masked(
    %source : tensor<10xf32>, %idx : tensor<1xi32>,
    %mask : tensor<1xi1>, %result : tensor<1xf32>) -> tensor<1xf32> {
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx, %mask : tensor<10xf32>, tensor<1xi32>, tensor<1xi1>)
    outs(%result : tensor<1xf32>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}
// CHECK-LABEL: func.func @gather_static_masked(
// CHECK-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]: tensor<10xf32>
// CHECK-SAME:   %[[IDX:[a-zA-Z0-9_]+]]: tensor<1xi32>
// CHECK-SAME:   %[[MASK:[a-zA-Z0-9_]+]]: tensor<1xi1>
// CHECK-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]: tensor<1xf32>
//      CHECK:   %[[VAL:.+]] = iree_linalg_ext.gather
// CHECK-SAME:     dimension_map = [0]
// CHECK-SAME:     ins(%[[SOURCE]], %[[IDX]], %[[MASK]]
// CHECK-SAME:     outs(%[[RESULT]]
//      CHECK:   return %[[VAL]]

// -----

func.func @gather_static_2D_batch(
    %source : tensor<4x3xf32>, %idx : tensor<1x1xi32>,
    %result : tensor<1xf32>) -> tensor<1xf32> {
  %0 = iree_linalg_ext.gather
    dimension_map = [0, 1]
    ins(%source, %idx : tensor<4x3xf32>, tensor<1x1xi32>)
    outs(%result : tensor<1xf32>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}
// CHECK-LABEL: func.func @gather_static_2D_batch(
// CHECK-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[IDX:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//      CHECK:   %[[VAL:.+]] = iree_linalg_ext.gather
// CHECK-SAME:     dimension_map = [0, 1]
// CHECK-SAME:     ins(%[[SOURCE]], %[[IDX]]
// CHECK-SAME:     outs(%[[RESULT]]
//      CHECK:   return %[[VAL]]

// -----

func.func @gather_dynamic(
    %source : tensor<?x?xf32>, %idx : tensor<?x1xi32>,
    %result : tensor<?xf32>) -> tensor<?xf32> {
  %0 = iree_linalg_ext.gather
    dimension_map = [0, 1]
    ins(%source, %idx : tensor<?x?xf32>, tensor<?x1xi32>)
    outs(%result : tensor<?xf32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
// CHECK-LABEL: func.func @gather_dynamic(
// CHECK-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[IDX:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//      CHECK:   %[[VAL:.+]] = iree_linalg_ext.gather
// CHECK-SAME:     dimension_map = [0, 1]
// CHECK-SAME:     ins(%[[SOURCE]], %[[IDX]]
// CHECK-SAME:     outs(%[[RESULT]]
//      CHECK:   return %[[VAL]]

// -----

func.func @gather_static_memref(
    %source : memref<10xf32>, %idx : memref<1xi32>,
    %result : memref<1xf32>) {
  iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx : memref<10xf32>, memref<1xi32>)
    outs(%result : memref<1xf32>)
  return
}
// CHECK-LABEL: func.func @gather_static_memref(
// CHECK-SAME:   %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[IDX:[a-zA-Z0-9_]+]]
// CHECK-SAME:   %[[RESULT:[a-zA-Z0-9_]+]]
//      CHECK:   iree_linalg_ext.gather
// CHECK-SAME:     dimension_map = [0]
// CHECK-SAME:     ins(%[[SOURCE]], %[[IDX]]
// CHECK-SAME:     outs(%[[RESULT]]
//      CHECK:   return


// -----

func.func @map_store_tensor_static(
    %input: tensor<4x16x64xf32>, %output: tensor<4x16x64xf32>
) -> tensor<4x16x64xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index, %idx2: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %idx2, %mask : index, index, index, i1
  } : tensor<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
  return %0 : tensor<4x16x64xf32>
}
// CHECK-LABEL: func.func @map_store_tensor_static(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RES:.+]] = iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[IDX2]], %[[MASK]]
//       CHECK:   } : tensor<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
//       CHECK:   return %[[RES]] : tensor<4x16x64xf32>

// -----

func.func @map_store_tensor_dynamic(
    %input: tensor<?x?xf32>, %output: tensor<?x?xf32>
) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %mask : index, index, i1
  } : tensor<?x?xf32> into tensor<?x?xf32> -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @map_store_tensor_dynamic(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RES:.+]] = iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[MASK]]
//       CHECK:   } : tensor<?x?xf32> into tensor<?x?xf32> -> tensor<?x?xf32>
//       CHECK:   return %[[RES]] : tensor<?x?xf32>

// -----

func.func @map_store_input_sliced(
    %input: tensor<63xf32>, %output: tensor<64xf32>
) -> tensor<64xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<63xf32> into tensor<64xf32> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}
// CHECK-LABEL: func.func @map_store_input_sliced(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RES:.+]] = iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[MASK]]
//       CHECK:   } : tensor<63xf32> into tensor<64xf32> -> tensor<64xf32>
//       CHECK:   return %[[RES]] : tensor<64xf32>

// -----

func.func @map_store_output_sliced(
    %input: tensor<64xf32>, %output: tensor<63xf32>
) -> tensor<63xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %c63 = arith.constant 63 : index
      %mask = arith.cmpi uge, %idx0, %c63 : index
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<64xf32> into tensor<63xf32> -> tensor<63xf32>
  return %0 : tensor<63xf32>
}
// CHECK-LABEL: func.func @map_store_output_sliced(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RES:.+]] = iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index):
//       CHECK:       %[[BOUND:.+]] = arith.constant 63 : index
//       CHECK:       %[[MASK:.+]] = arith.cmpi uge, %[[IDX0]], %[[BOUND]] : index
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[MASK]]
//       CHECK:   } : tensor<64xf32> into tensor<63xf32> -> tensor<63xf32>
//       CHECK:   return %[[RES]] : tensor<63xf32>

// -----

func.func @map_store_different_rank(
    %input: tensor<64xf32>, %output: tensor<32x2xf32>
) -> tensor<32x2xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      %out_idx:2 = affine.delinearize_index %idx0 into (32, 2) : index, index
      iree_linalg_ext.yield %out_idx#0, %out_idx#1, %mask : index, index, i1
  } : tensor<64xf32> into tensor<32x2xf32> -> tensor<32x2xf32>
  return %0 : tensor<32x2xf32>
}
// CHECK-LABEL: func.func @map_store_different_rank(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RES:.+]] = iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       %[[OUT_IDX:.+]]:2 = affine.delinearize_index %[[IDX0]] into (32, 2) : index, index
//       CHECK:       iree_linalg_ext.yield %[[OUT_IDX]]#0, %[[OUT_IDX]]#1, %[[MASK]]
//       CHECK:   } : tensor<64xf32> into tensor<32x2xf32> -> tensor<32x2xf32>
//       CHECK:   return %[[RES]] : tensor<32x2xf32>

// -----

func.func @map_store_memref_dynamic(
    %input: memref<?x?xf32>, %output: memref<?x?xf32>) {
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %mask : index, index, i1
  } : memref<?x?xf32> into memref<?x?xf32>
  return
}
// CHECK-LABEL: func.func @map_store_memref_dynamic(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[MASK]]
//       CHECK:   } : memref<?x?xf32> into memref<?x?xf32>
//       CHECK:   return

// -----

func.func @map_store_memref_static(
    %input: memref<16xf32>, %output: memref<16xf32>) {
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : memref<16xf32> into memref<16xf32>
  return
}
// CHECK-LABEL: func.func @map_store_memref_static(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[MASK]]
//       CHECK:   } : memref<16xf32> into memref<16xf32>
//       CHECK:   return

// -----

func.func @map_store_vector(
    %input: vector<4x16x64xf32>, %output: tensor<4x16x64xf32>
) -> tensor<4x16x64xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index, %idx2: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %idx2, %mask : index, index, index, i1
  } : vector<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
  return %0 : tensor<4x16x64xf32>
}
// CHECK-LABEL: func.func @map_store_vector(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[RES:.+]] = iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[IDX2]], %[[MASK]]
//       CHECK:   } : vector<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
//       CHECK:   return %[[RES]] : tensor<4x16x64xf32>

// -----

func.func @map_store_mixed_tensor_memref(
    %input: tensor<16xf32>, %output: memref<16xf32>) {
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<16xf32> into memref<16xf32>
  return
}
// CHECK-LABEL: func.func @map_store_mixed_tensor_memref(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]: tensor<16xf32>
//  CHECK-SAME:   %[[OUTPUT:[a-zA-Z0-9_]+]]: memref<16xf32>
//       CHECK:   iree_linalg_ext.map_store %[[INPUT]] into %[[OUTPUT]] {
//       CHECK:     ^bb0(%[[IDX0:.+]]: index):
//       CHECK:       %[[MASK:.+]] = arith.constant true
//       CHECK:       iree_linalg_ext.yield %[[IDX0]], %[[MASK]]
//       CHECK:   } : tensor<16xf32> into memref<16xf32>
//       CHECK:   return

// -----

func.func @arg_compare_static(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>, %outi : tensor<2xindex>
) -> (tensor<2xf32>, tensor<2xindex>) {
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// CHECK-LABEL: func.func @arg_compare_static(
// CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]: tensor<2x6xf32>
// CHECK-SAME:   %[[OUTV:[a-zA-Z0-9_]+]]: tensor<2xf32>
// CHECK-SAME:   %[[OUTI:[a-zA-Z0-9_]+]]: tensor<2xindex>
// CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.arg_compare
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[INPUT]] : tensor<2x6xf32>)
// CHECK-SAME:     outs(%[[OUTV]], %[[OUTI]] : tensor<2xf32>, tensor<2xindex>)
// CHECK:   ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32):
// CHECK:     %[[CMP:.+]] = arith.cmpf ogt, %[[A]], %[[B]] : f32
// CHECK:     iree_linalg_ext.yield %[[CMP]] : i1
// CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1 : tensor<2xf32>, tensor<2xindex>

// -----

func.func @arg_compare_dynamic(
    %input : tensor<?x?xf32>,
    %outv : tensor<?xf32>, %outi : tensor<?xindex>
) -> (tensor<?xf32>, tensor<?xindex>) {
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<?x?xf32>)
    outs(%outv, %outi : tensor<?xf32>, tensor<?xindex>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<?xf32>, tensor<?xindex>
  return %0#0, %0#1 : tensor<?xf32>, tensor<?xindex>
}

// CHECK-LABEL: func.func @arg_compare_dynamic(
// CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CHECK-SAME:   %[[OUTV:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CHECK-SAME:   %[[OUTI:[a-zA-Z0-9_]+]]: tensor<?xindex>
// CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.arg_compare
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[INPUT]] : tensor<?x?xf32>)
// CHECK-SAME:     outs(%[[OUTV]], %[[OUTI]] : tensor<?xf32>, tensor<?xindex>)
// CHECK:   ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32):
// CHECK:     %[[CMP:.+]] = arith.cmpf ogt, %[[A]], %[[B]] : f32
// CHECK:     iree_linalg_ext.yield %[[CMP]] : i1
// CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1 : tensor<?xf32>, tensor<?xindex>

// -----

func.func @arg_compare_static_memref(
    %input : memref<2x6xf32>,
    %outv : memref<2xf32>, %outi : memref<2xindex>
) {
  iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : memref<2x6xf32>)
    outs(%outv, %outi : memref<2xf32>, memref<2xindex>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  }
  return
}

// CHECK-LABEL: func.func @arg_compare_static_memref(
// CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]: memref<2x6xf32>
// CHECK-SAME:   %[[OUTV:[a-zA-Z0-9_]+]]: memref<2xf32>
// CHECK-SAME:   %[[OUTI:[a-zA-Z0-9_]+]]: memref<2xindex>
// CHECK:   iree_linalg_ext.arg_compare
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[INPUT]] : memref<2x6xf32>)
// CHECK-SAME:     outs(%[[OUTV]], %[[OUTI]] : memref<2xf32>, memref<2xindex>)
// CHECK:   ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32):
// CHECK:     %[[CMP:.+]] = arith.cmpf ogt, %[[A]], %[[B]] : f32
// CHECK:     iree_linalg_ext.yield %[[CMP]] : i1

// -----

func.func @arg_compare_dynamic_memref(
    %input : memref<?x?xf32>,
    %outv : memref<?xf32>, %outi : memref<?xindex>
) {
  iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : memref<?x?xf32>)
    outs(%outv, %outi : memref<?xf32>, memref<?xindex>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  }
  return
}

// CHECK-LABEL: func.func @arg_compare_dynamic_memref(
// CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]: memref<?x?xf32>
// CHECK-SAME:   %[[OUTV:[a-zA-Z0-9_]+]]: memref<?xf32>
// CHECK-SAME:   %[[OUTI:[a-zA-Z0-9_]+]]: memref<?xindex>
// CHECK:   iree_linalg_ext.arg_compare
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[INPUT]] : memref<?x?xf32>)
// CHECK-SAME:     outs(%[[OUTV]], %[[OUTI]] : memref<?xf32>, memref<?xindex>)
// CHECK:   ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32):
// CHECK:     %[[CMP:.+]] = arith.cmpf ogt, %[[A]], %[[B]] : f32
// CHECK:     iree_linalg_ext.yield %[[CMP]] : i1

// -----

func.func @arg_compare_with_base(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>,
    %outi : tensor<2xindex>,
    %base : index
) -> (tensor<2xf32>, tensor<2xindex>) {
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>)
    index_base(%base : index) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// CHECK-LABEL: func.func @arg_compare_with_base(
// CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]: tensor<2x6xf32>
// CHECK-SAME:   %[[OUTV:[a-zA-Z0-9_]+]]: tensor<2xf32>
// CHECK-SAME:   %[[OUTI:[a-zA-Z0-9_]+]]: tensor<2xindex>
// CHECK-SAME:   %[[BASE:[a-zA-Z0-9_]+]]: index
// CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.arg_compare
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[INPUT]] : tensor<2x6xf32>)
// CHECK-SAME:     outs(%[[OUTV]], %[[OUTI]] : tensor<2xf32>, tensor<2xindex>)
// CHECK-SAME:     index_base(%[[BASE]] : index)
// CHECK:   ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32):
// CHECK:     %[[CMP:.+]] = arith.cmpf ogt, %[[A]], %[[B]] : f32
// CHECK:     iree_linalg_ext.yield %[[CMP]] : i1
// CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1 : tensor<2xf32>, tensor<2xindex>

// -----

func.func @arg_compare_explicit_index(
    %input_val : tensor<2x4xf32>,
    %input_idx : tensor<2x4xi32>,
    %outv : tensor<2xf32>,
    %outi : tensor<2xi32>
) -> (tensor<2xf32>, tensor<2xi32>) {
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val, %input_idx : tensor<2x4xf32>, tensor<2x4xi32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// CHECK-LABEL: func.func @arg_compare_explicit_index(
// CHECK-SAME:   %[[INPUT_VAL:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK-SAME:   %[[INPUT_IDX:[a-zA-Z0-9_]+]]: tensor<2x4xi32>
// CHECK-SAME:   %[[OUTV:[a-zA-Z0-9_]+]]: tensor<2xf32>
// CHECK-SAME:   %[[OUTI:[a-zA-Z0-9_]+]]: tensor<2xi32>
// CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.arg_compare
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[INPUT_VAL]], %[[INPUT_IDX]] : tensor<2x4xf32>, tensor<2x4xi32>)
// CHECK-SAME:     outs(%[[OUTV]], %[[OUTI]] : tensor<2xf32>, tensor<2xi32>)
// CHECK:   ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32):
// CHECK:     %[[CMP:.+]] = arith.cmpf ogt, %[[A]], %[[B]] : f32
// CHECK:     iree_linalg_ext.yield %[[CMP]] : i1
// CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1 : tensor<2xf32>, tensor<2xi32>

// -----

func.func @fft_tensor(%arg0: tensor<1024xf32>, %arg1: tensor<1024xf32>)
    -> (tensor<1024xf32>, tensor<1024xf32>) {
  %cst1 = arith.constant 1 : index
  %0:2 = iree_linalg_ext.fft
    ins(%cst1: index)
    outs(%arg0, %arg1: tensor<1024xf32>, tensor<1024xf32>)
  : tensor<1024xf32>, tensor<1024xf32>
  return %0#0, %0#1 : tensor<1024xf32>, tensor<1024xf32>
}
// CHECK-LABEL: func.func @fft_tensor(
//  CHECK-SAME:   %[[REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[IMAG:[a-zA-Z0-9_]+]]
//       CHECK:   %[[CST:.+]] = arith.constant 1 : index
//       CHECK:   %[[RES:.+]]:2 = iree_linalg_ext.fft
//  CHECK-SAME:     ins(%[[CST]] : index)
//  CHECK-SAME:    outs(%[[REAL]], %[[IMAG]] : tensor<1024xf32>, tensor<1024xf32>)
//  CHECK-SAME:   : tensor<1024xf32>, tensor<1024xf32>
//       CHECK:   return %[[RES]]#0, %[[RES]]#1

// -----

func.func @fft_memref(%arg0: memref<1024xf32>, %arg1: memref<1024xf32>) {
  %cst1 = arith.constant 1 : index
  iree_linalg_ext.fft
    ins(%cst1: index)
    outs(%arg0, %arg1: memref<1024xf32>, memref<1024xf32>)
  return
}
// CHECK-LABEL: func.func @fft_memref(
//  CHECK-SAME:   %[[REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[IMAG:[a-zA-Z0-9_]+]]
//       CHECK:   %[[CST:.+]] = arith.constant 1 : index
//       CHECK:   iree_linalg_ext.fft
//  CHECK-SAME:     ins(%[[CST]] : index)
//  CHECK-SAME:    outs(%[[REAL]], %[[IMAG]] : memref<1024xf32>, memref<1024xf32>)
//       CHECK:   return

// -----

func.func @fft_tensor_coef(%arg0: tensor<1024xf32>, %arg1: tensor<1024xf32>,
    %arg2: tensor<1xf32>, %arg3: tensor<1xf32>) -> (tensor<1024xf32>, tensor<1024xf32>) {
  %cst1 = arith.constant 1 : index
  %0:2 = iree_linalg_ext.fft
    ins(%cst1, %arg2, %arg3: index, tensor<1xf32>, tensor<1xf32>)
    outs(%arg0, %arg1: tensor<1024xf32>, tensor<1024xf32>)
  : tensor<1024xf32>, tensor<1024xf32>
  return %0#0, %0#1 : tensor<1024xf32>, tensor<1024xf32>
}
// CHECK-LABEL: func.func @fft_tensor_coef(
//  CHECK-SAME:   %[[REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[IMAG:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[COEF_REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[COEF_IMAG:[a-zA-Z0-9_]+]]
//       CHECK:   %[[CST:.+]] = arith.constant 1 : index
//       CHECK:   %[[RES:.+]]:2 = iree_linalg_ext.fft
//  CHECK-SAME:     ins(%[[CST]], %[[COEF_REAL]], %[[COEF_IMAG]] : index, tensor<1xf32>, tensor<1xf32>)
//  CHECK-SAME:    outs(%[[REAL]], %[[IMAG]] : tensor<1024xf32>, tensor<1024xf32>)
//  CHECK-SAME:   : tensor<1024xf32>, tensor<1024xf32>
//       CHECK:   return %[[RES]]#0, %[[RES]]#1

// -----

func.func @fft_memref_coef(%arg0: memref<1024xf32>, %arg1: memref<1024xf32>,
                 %arg2: memref<1xf32>, %arg3: memref<1xf32>) {
  %cst1 = arith.constant 1 : index
  iree_linalg_ext.fft
    ins(%cst1, %arg2, %arg3: index, memref<1xf32>, memref<1xf32>)
    outs(%arg0, %arg1: memref<1024xf32>, memref<1024xf32>)
  return
}
// CHECK-LABEL: func.func @fft_memref_coef(
//  CHECK-SAME:   %[[REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[IMAG:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[COEF_REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[COEF_IMAG:[a-zA-Z0-9_]+]]
//       CHECK:   %[[CST:.+]] = arith.constant 1 : index
//       CHECK:   iree_linalg_ext.fft
//  CHECK-SAME:     ins(%[[CST]], %[[COEF_REAL]], %[[COEF_IMAG]] : index, memref<1xf32>, memref<1xf32>)
//  CHECK-SAME:    outs(%[[REAL]], %[[IMAG]] : memref<1024xf32>, memref<1024xf32>)
//       CHECK:   return

// -----

// The size of coefficient tensor is 2^(stage-1).
func.func @fft_tensor_coef_stage_5(%arg0: tensor<1024xf32>, %arg1: tensor<1024xf32>,
    %arg2: tensor<16xf32>, %arg3: tensor<16xf32>) -> (tensor<1024xf32>, tensor<1024xf32>) {
  %cst1 = arith.constant 5 : index
  %0:2 = iree_linalg_ext.fft
    ins(%cst1, %arg2, %arg3: index, tensor<16xf32>, tensor<16xf32>)
    outs(%arg0, %arg1: tensor<1024xf32>, tensor<1024xf32>)
  : tensor<1024xf32>, tensor<1024xf32>
  return %0#0, %0#1 : tensor<1024xf32>, tensor<1024xf32>
}
// CHECK-LABEL: func.func @fft_tensor_coef_stage_5(
//  CHECK-SAME:   %[[REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[IMAG:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[COEF_REAL:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[COEF_IMAG:[a-zA-Z0-9_]+]]
//       CHECK:   %[[CST:.+]] = arith.constant 5 : index
//       CHECK:   %[[RES:.+]]:2 = iree_linalg_ext.fft
//  CHECK-SAME:     ins(%[[CST]], %[[COEF_REAL]], %[[COEF_IMAG]] : index, tensor<16xf32>, tensor<16xf32>)
//  CHECK-SAME:    outs(%[[REAL]], %[[IMAG]] : tensor<1024xf32>, tensor<1024xf32>)
//  CHECK-SAME:   : tensor<1024xf32>, tensor<1024xf32>
//       CHECK:   return %[[RES]]#0, %[[RES]]#1

// -----

func.func @topk_tensor(%input_values: tensor<20x10x8x4xf32>, %input_indices: tensor<20x10x8x4xi32>) -> (tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>) {
  %out_values = tensor.empty() : tensor<20x10x3x4xf32>
  %out_indices = tensor.empty() : tensor<20x10x3x4xi32>
  %0:2 = iree_linalg_ext.topk
        dimension(2)
        ins(%input_values, %input_indices : tensor<20x10x8x4xf32> , tensor<20x10x8x4xi32>)
        outs(%out_values, %out_indices : tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>
  return %0#0, %0#1 : tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>
}
// CHECK-LABEL: func.func @topk_tensor(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9_]+]]: tensor<20x10x8x4xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9_]+]]: tensor<20x10x8x4xi32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk
//  CHECK-SAME:      dimension(2)
//  CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_memref(%input_values: memref<4x10xf32>, %input_indices: memref<4x10xi32>, %out_values: memref<4x3xf32>, %out_indices: memref<4x3xi32>) {
  iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : memref<4x10xf32> , memref<4x10xi32>)
        outs(%out_values, %out_indices : memref<4x3xf32>, memref<4x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        }
  return
}
// CHECK-LABEL: func.func @topk_memref(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: memref<4x10xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9]+]]: memref<4x10xi32>
//  CHECK-SAME:   %[[ARG2:[a-zA-Z0-9]+]]: memref<4x3xf32>
//  CHECK-SAME:   %[[ARG3:[a-zA-Z0-9]+]]: memref<4x3xi32>
//       CHECK:   iree_linalg_ext.topk
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]]
//  CHECK-SAME:      outs(%[[ARG2]], %[[ARG3]]
//       CHECK:      iree_linalg_ext.yield

// -----

func.func @topk_dynamic_tensor(%input_values: tensor<?x?xf32>, %input_indices: tensor<?x?xi32>, %out_values: tensor<?x?xf32>, %out_indices: tensor<?x?xi32>) -> (tensor<?x?xf32>, tensor<?x?xi32>)  {
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : tensor<?x?xf32> , tensor<?x?xi32>)
        outs(%out_values, %out_indices : tensor<?x?xf32>, tensor<?x?xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<?x?xf32>, tensor<?x?xi32>
  return %0#0, %0#1 : tensor<?x?xf32>, tensor<?x?xi32>
}
// CHECK-LABEL: func.func @topk_dynamic_tensor(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9]+]]: tensor<?x?xi32>
//  CHECK-SAME:   %[[ARG2:[a-zA-Z0-9]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[ARG3:[a-zA-Z0-9]+]]: tensor<?x?xi32>
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]]
//  CHECK-SAME:      outs(%[[ARG2]], %[[ARG3]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_tensor_optional(%input_values: tensor<20x10x8x4xf32>) -> (tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>) {
  %out_values = tensor.empty() : tensor<20x10x3x4xf32>
  %out_indices = tensor.empty() : tensor<20x10x3x4xi32>
  %0:2 = iree_linalg_ext.topk
        dimension(2)
        ins(%input_values : tensor<20x10x8x4xf32>)
        outs(%out_values, %out_indices : tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>
  return %0#0, %0#1 : tensor<20x10x3x4xf32>, tensor<20x10x3x4xi32>
}

// CHECK-LABEL: func.func @topk_tensor_optional(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<20x10x8x4xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk
//  CHECK-SAME:      dimension(2)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_tensor(%arg0: tensor<4x1024xf32>) -> tensor<4x1024xf32> {
  %out = tensor.empty() : tensor<4x1024xf32>
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x1024xf32>)
      outs(%out : tensor<4x1024xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x1024xf32>
  return %0 : tensor<4x1024xf32>
}
// CHECK-LABEL: func.func @topk_v2_tensor(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//       CHECK:   %[[OUT:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]

// -----

func.func @topk_v2_tensor_with_indices(%arg0: tensor<4x1024xf32>) -> (tensor<4x1024xf32>, tensor<4x1024xi32>) {
  %out_values = tensor.empty() : tensor<4x1024xf32>
  %out_indices = tensor.empty() : tensor<4x1024xi32>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x1024xf32>)
      outs(%out_values, %out_indices : tensor<4x1024xf32>, tensor<4x1024xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x1024xf32>, tensor<4x1024xi32>
  return %0#0, %0#1 : tensor<4x1024xf32>, tensor<4x1024xi32>
}
// CHECK-LABEL: func.func @topk_v2_tensor_with_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_memref(%arg0: memref<4x1024xf32>, %arg1: memref<4x1024xf32>) {
  iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : memref<4x1024xf32>)
      outs(%arg1 : memref<4x1024xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      }
  return
}
// CHECK-LABEL: func.func @topk_v2_memref(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: memref<4x1024xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9]+]]: memref<4x1024xf32>
//       CHECK:   iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[ARG1]]
//       CHECK:      iree_linalg_ext.yield

// -----

func.func @topk_v2_topk_tensor(%arg0: tensor<4x1024xf32>) -> (tensor<4x8xf32>, tensor<4x8xi32>) {
  %out_values = tensor.empty() : tensor<4x8xf32>
  %out_indices = tensor.empty() : tensor<4x8xi32>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x1024xf32>)
      outs(%out_values, %out_indices : tensor<4x8xf32>, tensor<4x8xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x8xf32>, tensor<4x8xi32>
  return %0#0, %0#1 : tensor<4x8xf32>, tensor<4x8xi32>
}
// CHECK-LABEL: func.func @topk_v2_topk_tensor(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_topk_no_indices(%arg0: tensor<4x1024xf32>) -> tensor<4x8xf32> {
  %out_values = tensor.empty() : tensor<4x8xf32>
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x1024xf32>)
      outs(%out_values : tensor<4x8xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
// CHECK-LABEL: func.func @topk_v2_topk_no_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]

// -----

func.func @topk_v2_topk_memref(%arg0: memref<4x1024xf32>, %out_values: memref<4x8xf32>, %out_indices: memref<4x8xi32>) {
  iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : memref<4x1024xf32>)
      outs(%out_values, %out_indices : memref<4x8xf32>, memref<4x8xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      }
  return
}
// CHECK-LABEL: func.func @topk_v2_topk_memref(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: memref<4x1024xf32>
//  CHECK-SAME:   %[[OUT_VALUES:[a-zA-Z0-9]+]]: memref<4x8xf32>
//  CHECK-SAME:   %[[OUT_INDICES:[a-zA-Z0-9]+]]: memref<4x8xi32>
//       CHECK:   iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield

// -----

func.func @topk_v2_with_input_indices(%arg0: tensor<4x128xf32>, %arg1: tensor<4x128xi32>) -> (tensor<4x128xf32>, tensor<4x128xi32>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<4x128xi32>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0, %arg1 : tensor<4x128xf32>, tensor<4x128xi32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<4x128xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<4x128xi32>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<4x128xi32>
}
// CHECK-LABEL: func.func @topk_v2_with_input_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x128xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9]+]]: tensor<4x128xi32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_topk_with_input_indices(%arg0: tensor<4x1024xf32>, %arg1: tensor<4x1024xi32>) -> (tensor<4x8xf32>, tensor<4x8xi32>) {
  %out_values = tensor.empty() : tensor<4x8xf32>
  %out_indices = tensor.empty() : tensor<4x8xi32>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0, %arg1 : tensor<4x1024xf32>, tensor<4x1024xi32>)
      outs(%out_values, %out_indices : tensor<4x8xf32>, tensor<4x8xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x8xf32>, tensor<4x8xi32>
  return %0#0, %0#1 : tensor<4x8xf32>, tensor<4x8xi32>
}
// CHECK-LABEL: func.func @topk_v2_topk_with_input_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9]+]]: tensor<4x1024xi32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_i64_indices(%arg0: tensor<4x128xf32>) -> (tensor<4x128xf32>, tensor<4x128xi64>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<4x128xi64>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<4x128xi64>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<4x128xi64>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<4x128xi64>
}
// CHECK-LABEL: func.func @topk_v2_i64_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x128xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_integer_values(%arg0: tensor<4x128xi32>) -> tensor<4x128xi32> {
  %out = tensor.empty() : tensor<4x128xi32>
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xi32>)
      outs(%out : tensor<4x128xi32>) {
      ^bb0(%lhs: i32, %rhs: i32):
        %cmp = arith.cmpi sgt, %lhs, %rhs : i32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xi32>
  return %0 : tensor<4x128xi32>
}
// CHECK-LABEL: func.func @topk_v2_integer_values(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x128xi32>
//       CHECK:   %[[OUT:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]

// -----

func.func @topk_v2_dynamic(%arg0: tensor<?x?xf32>, %out_values: tensor<?x?xf32>, %out_indices: tensor<?x?xi32>) -> (tensor<?x?xf32>, tensor<?x?xi32>) {
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<?x?xf32>)
      outs(%out_values, %out_indices : tensor<?x?xf32>, tensor<?x?xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<?x?xf32>, tensor<?x?xi32>
  return %0#0, %0#1 : tensor<?x?xf32>, tensor<?x?xi32>
}
// CHECK-LABEL: func.func @topk_v2_dynamic(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[OUT_VALUES:[a-zA-Z0-9]+]]: tensor<?x?xf32>
//  CHECK-SAME:   %[[OUT_INDICES:[a-zA-Z0-9]+]]: tensor<?x?xi32>
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1)
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_sorted_tensor(%arg0: tensor<4x1024xf32>) -> (tensor<4x8xf32>, tensor<4x8xi32>) {
  %out_values = tensor.empty() : tensor<4x8xf32>
  %out_indices = tensor.empty() : tensor<4x8xi32>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1) is_sorted
      ins(%arg0 : tensor<4x1024xf32>)
      outs(%out_values, %out_indices : tensor<4x8xf32>, tensor<4x8xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x8xf32>, tensor<4x8xi32>
  return %0#0, %0#1 : tensor<4x8xf32>, tensor<4x8xi32>
}
// CHECK-LABEL: func.func @topk_v2_sorted_tensor(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1) is_sorted
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @topk_v2_sorted_no_indices(%arg0: tensor<4x1024xf32>) -> tensor<4x8xf32> {
  %out_values = tensor.empty() : tensor<4x8xf32>
  %0 = iree_linalg_ext.topk_v2 dimension(1) is_sorted
      ins(%arg0 : tensor<4x1024xf32>)
      outs(%out_values : tensor<4x8xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
// CHECK-LABEL: func.func @topk_v2_sorted_no_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1) is_sorted
//  CHECK-SAME:      ins(%[[ARG0]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]

// -----

func.func @topk_v2_sorted_with_input_indices(%arg0: tensor<4x1024xf32>, %arg1: tensor<4x1024xi32>) -> (tensor<4x8xf32>, tensor<4x8xi32>) {
  %out_values = tensor.empty() : tensor<4x8xf32>
  %out_indices = tensor.empty() : tensor<4x8xi32>
  %0:2 = iree_linalg_ext.topk_v2 dimension(1) is_sorted
      ins(%arg0, %arg1 : tensor<4x1024xf32>, tensor<4x1024xi32>)
      outs(%out_values, %out_indices : tensor<4x8xf32>, tensor<4x8xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x8xf32>, tensor<4x8xi32>
  return %0#0, %0#1 : tensor<4x8xf32>, tensor<4x8xi32>
}
// CHECK-LABEL: func.func @topk_v2_sorted_with_input_indices(
//  CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]: tensor<4x1024xf32>
//  CHECK-SAME:   %[[ARG1:[a-zA-Z0-9]+]]: tensor<4x1024xi32>
//       CHECK:   %[[OUT_VALUES:.+]] = tensor.empty()
//       CHECK:   %[[OUT_INDICES:.+]] = tensor.empty()
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.topk_v2
//  CHECK-SAME:      dimension(1) is_sorted
//  CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]]
//  CHECK-SAME:      outs(%[[OUT_VALUES]], %[[OUT_INDICES]]
//       CHECK:      iree_linalg_ext.yield
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @exp_reduction(%S: tensor<2x3xf32>) -> tensor<2xf32> {
  %M = tensor.empty() : tensor<2xf32>
  %out = tensor.empty() : tensor<2xf32>

  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)->(M,N)>,
      affine_map<(M,N)->(M)>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [1]
  } ins(%S: tensor<2x3xf32>)
    outs(%M, %out: tensor<2xf32>, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    iree_linalg_ext.yield %m, %add: f32, f32
  } -> tensor<2xf32>, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$MAP_M:.+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @exp_reduction(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x3xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2xf32>
// CHECK:         %[[D1:.+]] = tensor.empty() : tensor<2xf32>
// CHECK:         %[[D2:.+]]:2 = iree_linalg_ext.exp_reduction{
// CHECK-SAME:      indexing_maps = [#[[$MAP_S]],  #[[$MAP_M]], #[[$MAP_M]]
// CHECK-SAME:      iterator_types = [
// CHECK-SAME:          #iree_linalg_ext.iterator_type<parallel>
// CHECK-SAME:          #iree_linalg_ext.iterator_type<reduction>
// CHECK-SAME:      exp_reduced_operands = [1
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x3xf32>)
// CHECK-SAME:      outs(%[[D0]], %[[D1]] : tensor<2xf32>, tensor<2xf32>)
// CHECK:         return %[[D2]]#1 : tensor<2xf32>

// -----

func.func @im2col(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}
// CHECK-LABEL: func.func @im2col(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x34x34x640xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1024x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x34x34x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1024x5760xf32>

// -----

func.func @im2col_output_perm(%arg0: tensor<2x34x34x640xf32>) -> tensor<5760x2x1024xf32> {
  %0 = tensor.empty() : tensor<5760x2x1024xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [2, 0, 1]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<5760x2x1024xf32>) -> tensor<5760x2x1024xf32>
  return %1 : tensor<5760x2x1024xf32>
}
// CHECK-LABEL: func.func @im2col_output_perm(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x34x34x640xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<5760x2x1024xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [2, 0, 1]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x34x34x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<5760x2x1024xf32>) -> tensor<5760x2x1024xf32>
// CHECK:         return %[[D1]] : tensor<5760x2x1024xf32>

// -----

func.func @im2col_dynamic(%arg0: tensor<?x?x?x?xf32>, %s0: index, %s1: index, %s2: index,
                          %mOffset: index, %kOffset: index, %oh: index, %ow: index) -> tensor<?x?x?xf32> {
  %0 = tensor.empty(%s0, %s1, %s2) : tensor<?x?x?xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, %mOffset, %kOffset] output_sizes = [[2], [%oh, %ow], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<?x?x?x?xf32>)
           outs(%0 : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  return %1 : tensor<?x?x?xf32>
}
// CHECK-LABEL: func.func @im2col_dynamic(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?x?x?xf32>
// CHECK-SAME:    %{{.+}}: index, %{{.+}}: index, %{{.+}}: index, %[[MOFFSET:.+]]: index, %[[KOFFSET:.+]]: index, %[[OH:.+]]: index, %[[OW:.+]]: index
// CHECK:         %[[D0:.+]] = tensor.empty({{.+}}) : tensor<?x?x?xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, %[[MOFFSET]], %[[KOFFSET]]] output_sizes = {{\[}}[2], [%[[OH]], %[[OW]]], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<?x?x?x?xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
// CHECK:         return %[[D1]] : tensor<?x?x?xf32>

// -----

func.func @im2col_strided(%arg0: tensor<2x65x96x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [2, 3] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x65x96x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}
// CHECK-LABEL: func.func @im2col_strided(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x65x96x640xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1024x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [2, 3] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x65x96x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1024x5760xf32>

// -----

func.func @im2col_dilated(%arg0: tensor<2x44x46x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [6, 7] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x44x46x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}
// CHECK-LABEL: func.func @im2col_dilated(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x44x46x640xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1024x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [6, 7] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x44x46x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1024x5760xf32>

// -----

func.func @im2col_strided_dilated_mixed_kernel(%arg0: tensor<2x172x101x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [5, 3] dilations = [4, 7] kernel_size = [5, 2]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [5, 2, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x172x101x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}
// CHECK-LABEL: func.func @im2col_strided_dilated_mixed_kernel(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x172x101x640xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1024x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [5, 3] dilations = [4, 7] kernel_size = [5, 2]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [5, 2, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x172x101x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1024x5760xf32>

// -----

func.func @im2col_transposed_m_pos(%arg0: tensor<640x2x101x172xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [5, 3] dilations = [4, 7] kernel_size = [5, 2]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [5, 2, 640]]
           batch_pos = [1] m_pos = [3, 2] k_pos = [0]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<640x2x101x172xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}
// CHECK-LABEL: func.func @im2col_transposed_m_pos(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<640x2x101x172xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1024x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [5, 3] dilations = [4, 7] kernel_size = [5, 2]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [5, 2, 640]]
// CHECK-SAME:      batch_pos = [1] m_pos = [3, 2] k_pos = [0]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<640x2x101x172xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1024x5760xf32>

// -----

func.func @im2col_expanded(%arg0: tensor<2x3x34x34x640xf32>) -> tensor<2x3x32x32x9x640xf32> {
  %0 = tensor.empty() : tensor<2x3x32x32x9x640xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0, 0, 0, 0] output_sizes = [[2], [3], [32], [32], [3, 3], [640]]
           batch_pos = [0, 1] m_pos = [2, 3] k_pos = [4]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2, 3, 4, 5]
           ins(%arg0 : tensor<2x3x34x34x640xf32>)
           outs(%0 : tensor<2x3x32x32x9x640xf32>) -> tensor<2x3x32x32x9x640xf32>
  return %1 : tensor<2x3x32x32x9x640xf32>
}
// CHECK-LABEL: func.func @im2col_expanded(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x3x34x34x640xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x3x32x32x9x640xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0, 0, 0, 0] output_sizes = {{\[}}[2], [3], [32], [32], [3, 3], [640]]
// CHECK-SAME:      batch_pos = [0, 1] m_pos = [2, 3] k_pos = [4]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2, 3, 4, 5]
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x3x34x34x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x3x32x32x9x640xf32>) -> tensor<2x3x32x32x9x640xf32>
// CHECK:         return %[[D1]] : tensor<2x3x32x32x9x640xf32>

// -----

func.func @im2col_input_padding(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1296x5760xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = tensor.empty() : tensor<2x1296x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [36, 36], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           input_pad_low = [0, 1, 1, 0] input_pad_high = [0, 1, 1, 0] pad_value(%cst : f32)
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1296x5760xf32>) -> tensor<2x1296x5760xf32>
  return %1 : tensor<2x1296x5760xf32>
}
// CHECK-LABEL: func.func @im2col_input_padding(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x34x34x640xf32>
// CHECK-DAG:     %[[CST:.+]] = arith.constant 0.000000e+00 : f32
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1296x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [36, 36], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      input_pad_low = [0, 1, 1, 0] input_pad_high = [0, 1, 1, 0] pad_value(%[[CST]] : f32)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x34x34x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1296x5760xf32>) -> tensor<2x1296x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1296x5760xf32>

// -----

// Verify output_pad_low/output_pad_high roundtrip with input padding.
func.func @im2col_input_and_output_padding(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1040x5760xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = tensor.empty() : tensor<2x1040x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           input_pad_low = [0, 1, 1, 0] input_pad_high = [0, 1, 1, 0]
           output_pad_low = [0, 0, 0] output_pad_high = [0, 16, 0]
           pad_value(%cst : f32)
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1040x5760xf32>) -> tensor<2x1040x5760xf32>
  return %1 : tensor<2x1040x5760xf32>
}
// CHECK-LABEL: func.func @im2col_input_and_output_padding(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x34x34x640xf32>
// CHECK-DAG:     %[[CST:.+]] = arith.constant 0.000000e+00 : f32
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1040x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      input_pad_low = [0, 1, 1, 0] input_pad_high = [0, 1, 1, 0]
// CHECK-SAME:      output_pad_low = [0, 0, 0] output_pad_high = [0, 16, 0]
// CHECK-SAME:      pad_value(%[[CST]] : f32)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x34x34x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1040x5760xf32>) -> tensor<2x1040x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1040x5760xf32>

// -----

// Verify output_pad_low/output_pad_high without input padding.
func.func @im2col_output_padding(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1040x5760xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = tensor.empty() : tensor<2x1040x5760xf32>
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           output_pad_low = [0, 0, 0] output_pad_high = [0, 16, 0]
           pad_value(%cst : f32)
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1040x5760xf32>) -> tensor<2x1040x5760xf32>
  return %1 : tensor<2x1040x5760xf32>
}
// CHECK-LABEL: func.func @im2col_output_padding(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<2x34x34x640xf32>
// CHECK-DAG:     %[[CST:.+]] = arith.constant 0.000000e+00 : f32
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<2x1040x5760xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
// CHECK-SAME:      offsets = [0, 0, 0] output_sizes = {{\[}}[2], [32, 32], [3, 3, 640]]
// CHECK-SAME:      batch_pos = [0] m_pos = [1, 2] k_pos = [3]
// CHECK-SAME:      input_k_perm = [0, 1, 2]
// CHECK-SAME:      output_perm = [0, 1, 2]
// CHECK-SAME:      output_pad_low = [0, 0, 0] output_pad_high = [0, 16, 0]
// CHECK-SAME:      pad_value(%[[CST]] : f32)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<2x34x34x640xf32>)
// CHECK-SAME:      outs(%[[D0]] : tensor<2x1040x5760xf32>) -> tensor<2x1040x5760xf32>
// CHECK:         return %[[D1]] : tensor<2x1040x5760xf32>

// -----

func.func @winograd_filter_transform(%arg0: tensor<3x3x64x128xf32>) -> tensor<8x8x64x128xf32> {
  %0 = tensor.empty() : tensor<8x8x64x128xf32>
  %1 = iree_linalg_ext.winograd.filter_transform
    output_tile_size(6) kernel_size(3) kernel_dimensions([0, 1])
    ins(%arg0 : tensor<3x3x64x128xf32>) outs(%0 : tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
  return %1 : tensor<8x8x64x128xf32>
}
// CHECK-LABEL: func.func @winograd_filter_transform(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<3x3x64x128xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<8x8x64x128xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      kernel_dimensions([0, 1]) ins(%[[ARG0]] : tensor<3x3x64x128xf32>) outs(%[[D0]] :
// CHECK-SAME:      tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
// CHECK:         return %[[D1]] : tensor<8x8x64x128xf32>

// -----

func.func @winograd_filter_transform_dynamic(%arg0: tensor<3x3x?x?xf32>, %arg1: tensor<8x8x?x?xf32>) -> tensor<8x8x?x?xf32> {
  %1 = iree_linalg_ext.winograd.filter_transform
    output_tile_size(6) kernel_size(3) kernel_dimensions([0, 1])
    ins(%arg0 : tensor<3x3x?x?xf32>) outs(%arg1 : tensor<8x8x?x?xf32>) -> tensor<8x8x?x?xf32>
  return %1 : tensor<8x8x?x?xf32>
}
// CHECK-LABEL: func.func @winograd_filter_transform_dynamic(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<3x3x?x?xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<8x8x?x?xf32>
// CHECK:         %[[D0:.+]] = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      kernel_dimensions([0, 1]) ins(%[[ARG0]] : tensor<3x3x?x?xf32>) outs(%[[ARG1]] :
// CHECK-SAME:      tensor<8x8x?x?xf32>) -> tensor<8x8x?x?xf32>
// CHECK:         return %[[D0]] : tensor<8x8x?x?xf32>

// -----

func.func @winograd_filter_transform_fchw(%arg0: tensor<128x64x3x3xf32>) -> tensor<8x8x64x128xf32> {
  %0 = tensor.empty() : tensor<8x8x64x128xf32>
  %1 = iree_linalg_ext.winograd.filter_transform
    output_tile_size(6) kernel_size(3) kernel_dimensions([2, 3])
    ins(%arg0 : tensor<128x64x3x3xf32>) outs(%0 : tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
  return %1 : tensor<8x8x64x128xf32>
}
// CHECK-LABEL: func.func @winograd_filter_transform_fchw(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<128x64x3x3xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<8x8x64x128xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      kernel_dimensions([2, 3]) ins(%[[ARG0]] : tensor<128x64x3x3xf32>) outs(%[[D0]] :
// CHECK-SAME:      tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
// CHECK:         return %[[D1]] : tensor<8x8x64x128xf32>

// -----

func.func @winograd_input_transform(%arg0: tensor<1x10x10x1280xf32>) -> tensor<8x8x1x2x2x1280xf32> {
  %0 = tensor.empty() : tensor<8x8x1x2x2x1280xf32>
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<1x10x10x1280xf32>) outs(%0 : tensor<8x8x1x2x2x1280xf32>) -> tensor<8x8x1x2x2x1280xf32>
  return %1 : tensor<8x8x1x2x2x1280xf32>
}
// CHECK-LABEL: func.func @winograd_input_transform(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<1x10x10x1280xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<8x8x1x2x2x1280xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      image_dimensions([1, 2]) ins(%[[ARG0]] : tensor<1x10x10x1280xf32>) outs(%[[D0]] :
// CHECK-SAME:      tensor<8x8x1x2x2x1280xf32>) -> tensor<8x8x1x2x2x1280xf32>
// CHECK:         return %[[D1]] : tensor<8x8x1x2x2x1280xf32>

// -----

func.func @winograd_input_transform_dynamic(%arg0: tensor<?x?x?x?xf32>, %arg1: tensor<8x8x?x?x?x?xf32>) -> tensor<8x8x?x?x?x?xf32> {
  %1 = iree_linalg_ext.winograd.input_transform
    output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<?x?x?x?xf32>) outs(%arg1 : tensor<8x8x?x?x?x?xf32>) -> tensor<8x8x?x?x?x?xf32>
  return %1 : tensor<8x8x?x?x?x?xf32>
}
// CHECK-LABEL: func.func @winograd_input_transform_dynamic(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?x?x?xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<8x8x?x?x?x?xf32>
// CHECK:         %[[D0:.+]] = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      image_dimensions([1, 2]) ins(%[[ARG0]] : tensor<?x?x?x?xf32>) outs(%[[ARG1]] :
// CHECK-SAME:      tensor<8x8x?x?x?x?xf32>) -> tensor<8x8x?x?x?x?xf32>
// CHECK:         return %[[D0]] : tensor<8x8x?x?x?x?xf32>

// -----

func.func @winograd_input_transform_nchw(%arg0: tensor<1x1280x10x10xf32>) -> tensor<8x8x1x2x2x1280xf32> {
  %0 = tensor.empty() : tensor<8x8x1x2x2x1280xf32>
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([2, 3])
    ins(%arg0 : tensor<1x1280x10x10xf32>) outs(%0 : tensor<8x8x1x2x2x1280xf32>) -> tensor<8x8x1x2x2x1280xf32>
  return %1 : tensor<8x8x1x2x2x1280xf32>
}
// CHECK-LABEL: func.func @winograd_input_transform_nchw(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<1x1280x10x10xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<8x8x1x2x2x1280xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      image_dimensions([2, 3]) ins(%[[ARG0]] : tensor<1x1280x10x10xf32>) outs(%[[D0]] :
// CHECK-SAME:      tensor<8x8x1x2x2x1280xf32>) -> tensor<8x8x1x2x2x1280xf32>
// CHECK:         return %[[D1]] : tensor<8x8x1x2x2x1280xf32>

// -----

func.func @winograd_output_transform(%arg0: tensor<8x8x1x2x2x1280xf32>) -> tensor<1x12x12x1280xf32> {
  %0 = tensor.empty() : tensor<1x12x12x1280xf32>
  %1 = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<8x8x1x2x2x1280xf32>) outs(%0 : tensor<1x12x12x1280xf32>) -> tensor<1x12x12x1280xf32>
  return %1 : tensor<1x12x12x1280xf32>
}
// CHECK-LABEL: func.func @winograd_output_transform(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<8x8x1x2x2x1280xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<1x12x12x1280xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      image_dimensions([1, 2]) ins(%[[ARG0]] : tensor<8x8x1x2x2x1280xf32>) outs(%[[D0]] :
// CHECK-SAME:      tensor<1x12x12x1280xf32>) -> tensor<1x12x12x1280xf32>
// CHECK:         return %[[D1]] : tensor<1x12x12x1280xf32>

// -----

func.func @winograd_output_transform_dynamic(%arg0: tensor<8x8x?x?x?x?xf32>, %arg1: tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32> {
  %1 = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<8x8x?x?x?x?xf32>) outs(%arg1 : tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32>
  return %1 : tensor<?x?x?x?xf32>
}
// CHECK-LABEL: func.func @winograd_output_transform_dynamic(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<8x8x?x?x?x?xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?x?x?x?xf32>
// CHECK:         %[[D0:.+]] = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      image_dimensions([1, 2]) ins(%[[ARG0]] : tensor<8x8x?x?x?x?xf32>) outs(%[[ARG1]] :
// CHECK-SAME:      tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32>
// CHECK:         return %[[D0]] : tensor<?x?x?x?xf32>

// -----

func.func @winograd_output_transform_nchw(%arg0: tensor<8x8x1x2x2x1280xf32>) -> tensor<1x1280x12x12xf32> {
  %0 = tensor.empty() : tensor<1x1280x12x12xf32>
  %1 = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3) image_dimensions([2, 3])
    ins(%arg0 : tensor<8x8x1x2x2x1280xf32>) outs(%0 : tensor<1x1280x12x12xf32>) -> tensor<1x1280x12x12xf32>
  return %1 : tensor<1x1280x12x12xf32>
}
// CHECK-LABEL: func.func @winograd_output_transform_nchw(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<8x8x1x2x2x1280xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<1x1280x12x12xf32>
// CHECK:         %[[D1:.+]] = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3)
// CHECK-SAME:      image_dimensions([2, 3]) ins(%[[ARG0]] : tensor<8x8x1x2x2x1280xf32>) outs(%[[D0]] :
// CHECK-SAME:      tensor<1x1280x12x12xf32>) -> tensor<1x1280x12x12xf32>
// CHECK:         return %[[D1]] : tensor<1x1280x12x12xf32>

// -----

func.func @attention(%query: tensor<192x1024x64xf32>, %key: tensor<192x1024x64xf32>, %value: tensor<192x1024x64xf32>) -> tensor<192x1024x64xf32> {
  %0 = tensor.empty() : tensor<192x1024x64xf32>
  %scale = arith.constant 1.0 : f32
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]> {test.discardable}
                     ins(%query, %key, %value, %scale : tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, f32)
                     outs(%0 : tensor<192x1024x64xf32>) {
                        ^bb0(%arg0: f32):
                        iree_linalg_ext.yield %arg0 : f32
                     } -> tensor<192x1024x64xf32>
  return %1 : tensor<192x1024x64xf32>
}

// CHECK-DAG: #[[$MAP_Q:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-DAG: #[[$MAP_K:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>
// CHECK-DAG: #[[$MAP_V:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>
// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1, d2, d3, d4) -> ()>
// CHECK-DAG: #[[$MAP_O:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>

// CHECK-LABEL: func.func @attention(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<192x1024x64xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<192x1024x64xf32>
// CHECK-SAME:    %[[ARG2:[a-zA-Z0-9_]+]]: tensor<192x1024x64xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<192x1024x64xf32>
// CHECK:         %[[SCALE:.+]] = arith.constant 1.000000e+00 : f32
// CHECK:         %[[D1:.+]] = iree_linalg_ext.attention
// CHECK-SAME:                 <indexing_maps = [#[[$MAP_Q]], #[[$MAP_K]], #[[$MAP_V]], #[[$MAP_S]], #[[$MAP_O]]]> {test.discardable}
// CHECK-SAME:                 ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[SCALE]] :
// CHECK-SAME:      tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, f32) outs(%[[D0]] :
// CHECK-SAME:      tensor<192x1024x64xf32>) {
// CHECK:          ^[[BLOCK:.+]](%[[SCORE:.+]]: f32):
// CHECK:          iree_linalg_ext.yield %[[SCORE]] : f32
// CHECK:        } -> tensor<192x1024x64xf32>
// CHECK:         return %[[D1]] : tensor<192x1024x64xf32>

// -----

func.func @cross_attention(%query: tensor<192x1024x64xf32>, %key: tensor<192x2048x64xf32>, %value: tensor<192x2048x64xf32>) -> tensor<192x1024x64xf32> {
  %0 = tensor.empty() : tensor<192x1024x64xf32>
  %scale = arith.constant 1.0 : f32
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
                     ins(%query, %key, %value, %scale : tensor<192x1024x64xf32>, tensor<192x2048x64xf32>, tensor<192x2048x64xf32>, f32)
                     outs(%0 : tensor<192x1024x64xf32>) {
                        ^bb0(%arg0: f32):
                        iree_linalg_ext.yield %arg0 : f32
                     }
                      -> tensor<192x1024x64xf32>
  return %1 : tensor<192x1024x64xf32>
}
// CHECK-DAG: #[[$MAP_Q:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-DAG: #[[$MAP_K:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>
// CHECK-DAG: #[[$MAP_V:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>
// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1, d2, d3, d4) -> ()>
// CHECK-DAG: #[[$MAP_O:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>

// CHECK-LABEL: func.func @cross_attention(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<192x1024x64xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<192x2048x64xf32>
// CHECK-SAME:    %[[ARG2:[a-zA-Z0-9_]+]]: tensor<192x2048x64xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<192x1024x64xf32>
// CHECK:         %[[SCALE:.+]] = arith.constant 1.000000e+00 : f32
// CHECK:         %[[D1:.+]] = iree_linalg_ext.attention
// CHECK-SAME:                 <indexing_maps = [#[[$MAP_Q]], #[[$MAP_K]], #[[$MAP_V]], #[[$MAP_S]], #[[$MAP_O]]]>
// CHECK-SAME:                 ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[SCALE]] :
// CHECK-SAME:      tensor<192x1024x64xf32>, tensor<192x2048x64xf32>, tensor<192x2048x64xf32>, f32) outs(%[[D0]] :
// CHECK-SAME:      tensor<192x1024x64xf32>) {
// CHECK:          ^[[BLOCK:.+]](%[[SCORE:.+]]: f32):
// CHECK:          iree_linalg_ext.yield %[[SCORE]] : f32
// CHECK:        } -> tensor<192x1024x64xf32>
// CHECK:         return %[[D1]] : tensor<192x1024x64xf32>

// -----

// transpose_V is detected through indexingMap.

func.func @cross_attention_transposev(%query: tensor<192x1024x64xf32>, %key: tensor<192x2048x64xf32>, %value: tensor<192x64x2048xf32>) -> tensor<192x1024x64xf32> {
  %0 = tensor.empty() : tensor<192x1024x64xf32>
  %scale = arith.constant 1.0 : f32
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
                     ins(%query, %key, %value, %scale : tensor<192x1024x64xf32>, tensor<192x2048x64xf32>, tensor<192x64x2048xf32>, f32) outs(%0 : tensor<192x1024x64xf32>) {
                        ^bb0(%arg0: f32):
                        iree_linalg_ext.yield %arg0 : f32
                     } -> tensor<192x1024x64xf32>
  return %1 : tensor<192x1024x64xf32>
}
// CHECK-DAG: #[[$MAP_Q:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-DAG: #[[$MAP_K:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>
// CHECK-DAG: #[[$MAP_V:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>
// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1, d2, d3, d4) -> ()>
// CHECK-DAG: #[[$MAP_O:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>

// CHECK-LABEL: func.func @cross_attention_transposev(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<192x1024x64xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<192x2048x64xf32>
// CHECK-SAME:    %[[ARG2:[a-zA-Z0-9_]+]]: tensor<192x64x2048xf32>
// CHECK:         %[[D0:.+]] = tensor.empty() : tensor<192x1024x64xf32>
// CHECK:         %[[SCALE:.+]] = arith.constant 1.000000e+00 : f32
// CHECK:         %[[D1:.+]] = iree_linalg_ext.attention
// CHECK-SAME:                 <indexing_maps = [#[[$MAP_Q]], #[[$MAP_K]], #[[$MAP_V]], #[[$MAP_S]], #[[$MAP_O]]]>
// CHECK-SAME:                 ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[SCALE]] :
// CHECK-SAME:      tensor<192x1024x64xf32>, tensor<192x2048x64xf32>, tensor<192x64x2048xf32>, f32) outs(%[[D0]] :
// CHECK-SAME:      tensor<192x1024x64xf32>) {
// CHECK:          ^[[BLOCK:.+]](%[[SCORE:.+]]: f32):
// CHECK:          iree_linalg_ext.yield %[[SCORE]] : f32
// CHECK:        } -> tensor<192x1024x64xf32>
// CHECK:         return %[[D1]] : tensor<192x1024x64xf32>

// -----

func.func @cross_attention_transposev_dyn(%query: tensor<?x?x?xf32>, %key: tensor<?x?x?xf32>, %value: tensor<?x?x?xf32>, %init: tensor<?x?x?xf32>) -> tensor<?x?x?xf32> {
  %scale = arith.constant 1.0 : f32
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
                     ins(%query, %key, %value, %scale : tensor<?x?x?xf32>, tensor<?x?x?xf32>, tensor<?x?x?xf32>, f32) outs(%init : tensor<?x?x?xf32>) {
                        ^bb0(%arg0: f32):
                        iree_linalg_ext.yield %arg0 : f32
                     } -> tensor<?x?x?xf32>
  return %1 : tensor<?x?x?xf32>
}
// CHECK-DAG: #[[$MAP_Q:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-DAG: #[[$MAP_K:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>
// CHECK-DAG: #[[$MAP_V:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3)>
// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1, d2, d3, d4) -> ()>
// CHECK-DAG: #[[$MAP_O:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>

// CHECK-LABEL: func.func @cross_attention_transposev_dyn(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?x?xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?x?x?xf32>
// CHECK-SAME:    %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?x?x?xf32>
// CHECK-SAME:    %[[ARG3:[a-zA-Z0-9_]+]]: tensor<?x?x?xf32>
// CHECK:         %[[SCALE:.+]] = arith.constant 1.000000e+00 : f32
// CHECK:         %[[D1:.+]] = iree_linalg_ext.attention
// CHECK-SAME:                 <indexing_maps = [#[[$MAP_Q]], #[[$MAP_K]], #[[$MAP_V]], #[[$MAP_S]], #[[$MAP_O]]]>
// CHECK-SAME:                 ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[SCALE]] :
// CHECK-SAME:      tensor<?x?x?xf32>, tensor<?x?x?xf32>, tensor<?x?x?xf32>, f32) outs(%[[ARG3]] :
// CHECK-SAME:      tensor<?x?x?xf32>) {
// CHECK:          ^[[BLOCK:.+]](%[[SCORE:.+]]: f32):
// CHECK:          iree_linalg_ext.yield %[[SCORE]] : f32
// CHECK:        } -> tensor<?x?x?xf32>
// CHECK:         return %[[D1]] : tensor<?x?x?xf32>

// -----

module {
  func.func private @score_fn(%arg0: f32, %arg1: index, %arg2: index, %arg3: index, %arg4: index) -> f32 {
    %c = arith.constant 2.0 : f32
    %0 = arith.mulf %arg0, %c : f32
    return %0 : f32
  }
  func.func @flex_attn_with_indexing(%arg0: tensor<4x8x1024x64xf32>, %arg1: tensor<4x8x1024x64xf32>, %arg2: tensor<4x8x1024x64xf32>) -> tensor<4x8x1024x64xf32> {
    %cst = arith.constant dense<0.000000e+00> : tensor<4x8x1024x64xf32>
    %scale = arith.constant 1.000000e+00 : f32
    %0 = iree_linalg_ext.attention <indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d4)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d4)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d5)>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
      affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>
      ]
    > ins(%arg0, %arg1, %arg2, %scale : tensor<4x8x1024x64xf32>, tensor<4x8x1024x64xf32>, tensor<4x8x1024x64xf32>, f32) outs(%cst : tensor<4x8x1024x64xf32>) {
    ^bb0(%score: f32):
      %idx0 = iree_linalg_ext.index 0 : index
      %idx1 = iree_linalg_ext.index 1 : index
      %idx2 = iree_linalg_ext.index 2 : index
      %idx3 = iree_linalg_ext.index 3 : index
      %result = func.call @score_fn(%score, %idx0, %idx1, %idx2, %idx3) : (f32, index, index, index, index) -> f32
      iree_linalg_ext.yield %result : f32
    } -> tensor<4x8x1024x64xf32>
    return %0 : tensor<4x8x1024x64xf32>
  }
}

// CHECK-DAG: #[[$MAP_Q:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d4)>
// CHECK-DAG: #[[$MAP_K:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d4)>
// CHECK-DAG: #[[$MAP_V:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d5)>
// CHECK-DAG: #[[$MAP_S:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> ()>
// CHECK-DAG: #[[$MAP_O:.+]] = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>

// CHECK-LABEL: func.func private @score_fn(
// CHECK-SAME:    %[[SCORE_ARG0:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:    %[[SCORE_ARG1:[a-zA-Z0-9_]+]]: index
// CHECK-SAME:    %[[SCORE_ARG2:[a-zA-Z0-9_]+]]: index
// CHECK-SAME:    %[[SCORE_ARG3:[a-zA-Z0-9_]+]]: index
// CHECK-SAME:    %[[SCORE_ARG4:[a-zA-Z0-9_]+]]: index
// CHECK:         %[[C:.+]] = arith.constant 2.{{0+}}e+00 : f32
// CHECK:         %[[MUL:.+]] = arith.mulf %[[SCORE_ARG0]], %[[C]]
// CHECK:         return %[[MUL]]

// CHECK-LABEL: func.func @flex_attn_with_indexing(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9_]+]]: tensor<4x8x1024x64xf32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9_]+]]: tensor<4x8x1024x64xf32>
// CHECK-SAME:    %[[ARG2:[a-zA-Z0-9_]+]]: tensor<4x8x1024x64xf32>
// CHECK-DAG:     %[[INIT:.+]] = arith.constant dense<0.000000e+00> : tensor<4x8x1024x64xf32>
// CHECK-DAG:     %[[SCALE:.+]] = arith.constant 1.000000e+00 : f32
// CHECK:         %[[ATTN:.+]] = iree_linalg_ext.attention
// CHECK-SAME:                   <indexing_maps = [#[[$MAP_Q]], #[[$MAP_K]], #[[$MAP_V]], #[[$MAP_S]], #[[$MAP_O]]]>
// CHECK-SAME:                   ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[SCALE]] :
// CHECK-SAME:        tensor<4x8x1024x64xf32>, tensor<4x8x1024x64xf32>, tensor<4x8x1024x64xf32>, f32) outs(%[[INIT]] :
// CHECK-SAME:        tensor<4x8x1024x64xf32>) {
// CHECK:         ^bb0(%[[SCORE:.+]]: f32):
// CHECK:           %[[IDX0:.+]] = iree_linalg_ext.index 0 : index
// CHECK:           %[[IDX1:.+]] = iree_linalg_ext.index 1 : index
// CHECK:           %[[IDX2:.+]] = iree_linalg_ext.index 2 : index
// CHECK:           %[[IDX3:.+]] = iree_linalg_ext.index 3 : index
// CHECK:           %[[CALL:.+]] = func.call @score_fn(%[[SCORE]], %[[IDX0]], %[[IDX1]], %[[IDX2]], %[[IDX3]])
// CHECK:           iree_linalg_ext.yield %[[CALL]] : f32
// CHECK:         } -> tensor<4x8x1024x64xf32>
// CHECK:         return %[[ATTN]] : tensor<4x8x1024x64xf32>

// -----

func.func @custom_op_default(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
//       CHECK: #[[$MAP:.+]] = affine_map<(d0) -> (d0)>
// CHECK-LABEL: func @custom_op_default(
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<?xf32>
//       CHECK:   %[[RESULT:.+]] = iree_linalg_ext.custom_op
//  CHECK-SAME:       indexing_maps = [#[[$MAP]], #[[$MAP]]]
//  CHECK-SAME:       iterator_types = [#iree_linalg_ext.iterator_type<parallel>]
//  CHECK-SAME:       ins(%[[ARG0]] : tensor<?xf32>) outs(%[[ARG1]] : tensor<?xf32>)
//  CHECK-NEXT:     ^bb0(%[[B0:[a-zA-Z0-9]+]]: tensor<?xf32>, %[[B1:[a-zA-Z0-9]+]]: tensor<?xf32>)
//  CHECK-NEXT:       iree_linalg_ext.yield %[[B0]]
//       CHECK:   return %[[RESULT]]

// -----

func.func @custom_op_scalar_arg(%arg0 : tensor<?xf32>, %arg1 : f32, %arg2 : tensor<?xf32>, %arg3 : index) -> tensor<?xf32> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0, %arg1 : tensor<?xf32>, f32) outs(%arg2 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : f32, %b2 : tensor<?xf32>):
      %1 = tensor.insert %b1 into %b0[%arg3] : tensor<?xf32>
      iree_linalg_ext.yield %1 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
//       CHECK: #[[$MAP:.+]] = affine_map<(d0) -> ()>
// CHECK-LABEL: func @custom_op_scalar_arg(
//  CHECK-SAME:     %[[SCALAR_ARG:[a-zA-Z0-9]+]]: f32
//       CHECK:   iree_linalg_ext.custom_op
//  CHECK-SAME:       indexing_maps = [#{{.+}}, #[[$MAP]], #{{.+}}]
//  CHECK-SAME:       ins(%{{.+}}, %[[SCALAR_ARG]] : tensor<?xf32>, f32)
//  CHECK-NEXT:     %[[B1:.+]]: f32

// -----

func.func @custom_op_empty_affine_map(%arg0 : tensor<?xf32>, %arg1 : tensor<?x?xf32>, %arg2 : tensor<?xf32>, %arg3 : index) -> tensor<?xf32> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<() -> ()>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0, %arg1 : tensor<?xf32>, tensor<?x?xf32>) outs(%arg2 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?x?xf32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
//       CHECK: #[[$MAP:.+]] = affine_map<() -> ()>
// CHECK-LABEL: func @custom_op_empty_affine_map(
//       CHECK:   iree_linalg_ext.custom_op
//  CHECK-SAME:       indexing_maps = [#{{.+}}, #[[$MAP]], #{{.+}}]

// -----

func.func @custom_op_static_args(%arg0 : tensor<10xf32>, %arg1 : tensor<10xf32>) -> tensor<10xf32> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<10xf32>) outs(%arg1 : tensor<10xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<10xf32>
  return %0 : tensor<10xf32>
}
// CHECK-LABEL: func @custom_op_static_args(
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<10xf32>
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<10xf32>
//       CHECK:   iree_linalg_ext.custom_op
//  CHECK-SAME:     ins(%[[ARG0]] : tensor<10xf32>) outs(%[[ARG1]] : tensor<10xf32>)
//  CHECK-NEXT:     ^bb0(%[[B0:[a-zA-Z0-9]+]]: tensor<?xf32>, %[[B1:[a-zA-Z0-9]+]]: tensor<?xf32>)

// -----

func.func @custom_op_reduction(%arg0 : tensor<?x?xf32>, %arg1 : f32,
    %arg2 : tensor<?xf32>) -> tensor<?xf32> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> ()>,
                       affine_map<(d0, d1) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>,
                        #iree_linalg_ext.iterator_type<reduction>]}
      ins(%arg0, %arg1 : tensor<?x?xf32>, f32) outs(%arg2 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?x?xf32>, %b1 : f32, %b2 : tensor<?xf32>):
      %1 = linalg.generic {
          indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                           affine_map<(d0, d1) -> ()>,
                           affine_map<(d0, d1) -> (d0)>],
          iterator_types = ["parallel", "reduction"]}
          ins(%b0, %b1 : tensor<?x?xf32>, f32)
          outs(%b2 : tensor<?xf32>) {
        ^bb0(%b00 : f32, %b01 : f32, %b02 : f32):
          %2 = arith.addf %b00, %b01 : f32
          linalg.yield %2 : f32
      } -> tensor<?xf32>
      iree_linalg_ext.yield %1 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
// CHECK-LABEL: func @custom_op_reduction(
//       CHECK:   iree_linalg_ext.custom_op
//  CHECK-SAME:     iterator_types = [#iree_linalg_ext.iterator_type<parallel>, #iree_linalg_ext.iterator_type<reduction>]
//  CHECK-NEXT:   ^bb0
//       CHECK:     %[[GENERIC:.+]] = linalg.generic
//       CHECK:     iree_linalg_ext.yield %[[GENERIC]]

// -----

func.func @custom_op_multiple_results(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>)
    -> (tensor<?xf32>, tensor<?xf32>) {
  %0:2 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1, %arg1 : tensor<?xf32>, tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b0, %b0 : tensor<?xf32>, tensor<?xf32>
  } -> tensor<?xf32>, tensor<?xf32>
  return %0#0, %0#1 : tensor<?xf32>, tensor<?xf32>
}
// CHECK-LABEL: func @custom_op_multiple_results(
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<?xf32>
//       CHECK:   %[[RESULT:.+]]:2 = iree_linalg_ext.custom_op
//  CHECK-SAME:       outs(%[[ARG1]], %[[ARG1]] : tensor<?xf32>, tensor<?xf32>)
//  CHECK-NEXT:     ^bb0(%[[B0:[a-zA-Z0-9]+]]: tensor<?xf32>, %[[B1:[a-zA-Z0-9]+]]: tensor<?xf32>, %[[B2:[a-zA-Z0-9]+]]: tensor<?xf32>)
//  CHECK-NEXT:       iree_linalg_ext.yield %[[B0]], %[[B0]]
//       CHECK:   return %[[RESULT]]#0, %[[RESULT]]#1

// -----

func.func @custom_op_symbolic_dims(%lhs1 : tensor<1000000x?xf32>,
    %rhs1 : tensor<?x?xf32>, %rhs2 : tensor<?x?xf32>,
    %outs1 : tensor<1000000x?xf32>, %outs2 : tensor<1000000x?xf32>)
    -> (tensor<1000000x?xf32>, tensor<1000000x?xf32>) {
  %0:2 = iree_linalg_ext.custom_op {
        indexing_maps = [affine_map<(d0, d1)[s0, s1] -> (d0, s0)>,
                         affine_map<(d0, d1)[s0, s1] -> (s0, s1)>,
                         affine_map<(d0, d1)[s0, s1] -> (s1, d1)>,
                         affine_map<(d0, d1)[s0, s1] -> (d0, s1)>,
                         affine_map<(d0, d1)[s0, s1] -> (d0, d1)>],
        iterator_types = [#iree_linalg_ext.iterator_type<parallel>,
                          #iree_linalg_ext.iterator_type<parallel>]}
        ins(%lhs1, %rhs1, %rhs2
            : tensor<1000000x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>)
        outs(%outs1, %outs2 : tensor<1000000x?xf32>, tensor<1000000x?xf32>) {
      ^bb0(%t0 : tensor<?x?xf32>, %t1 : tensor<?x?xf32>, %t2 : tensor<?x?xf32>,
           %t3 : tensor<?x?xf32>, %t4 : tensor<?x?xf32>) :
        %0 = linalg.matmul ins(%t0, %t1 : tensor<?x?xf32>, tensor<?x?xf32>)
            outs(%t3 : tensor<?x?xf32>) -> tensor<?x?xf32>
        %1 = linalg.matmul ins(%0, %t2 : tensor<?x?xf32>, tensor<?x?xf32>)
            outs(%t4 : tensor<?x?xf32>) -> tensor<?x?xf32>
        iree_linalg_ext.yield %0, %1 : tensor<?x?xf32>, tensor<?x?xf32>
    } -> tensor<1000000x?xf32>, tensor<1000000x?xf32>
  return %0#0, %0#1 : tensor<1000000x?xf32>, tensor<1000000x?xf32>
}
//   CHECK-DAG: #[[$MAP:.+]] = affine_map<(d0, d1)[s0, s1] -> (d0, s0)>
//   CHECK-DAG: #[[$MAP1:.+]] = affine_map<(d0, d1)[s0, s1] -> (s0, s1)>
//   CHECK-DAG: #[[$MAP2:.+]] = affine_map<(d0, d1)[s0, s1] -> (s1, d1)>
//   CHECK-DAG: #[[$MAP3:.+]] = affine_map<(d0, d1)[s0, s1] -> (d0, s1)>
//   CHECK-DAG: #[[$MAP4:.+]] = affine_map<(d0, d1)[s0, s1] -> (d0, d1)>
// CHECK-LABEL: func @custom_op_symbolic_dims(
//       CHECK:   iree_linalg_ext.custom_op
//  CHECK-SAME:       indexing_maps = [#[[$MAP]], #[[$MAP1]], #[[$MAP2]], #[[$MAP3]], #[[$MAP4]]]

// -----

func.func @custom_op_index(%arg0 : tensor<?x?xindex>) -> tensor<?x?xindex> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>,
                        #iree_linalg_ext.iterator_type<parallel>]}
      outs(%arg0: tensor<?x?xindex>) {
    ^bb0(%b0 : tensor<?x?xindex>):
      %1 = iree_linalg_ext.index 0 : index
      %2 = iree_linalg_ext.index 1 : index
      %3 = linalg.generic {
          indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>],
          iterator_types = ["parallel", "parallel"]}
          outs(%b0 : tensor<?x?xindex>) {
        ^bb1(%bb0 : index):
          %4 = arith.addi %bb0, %1 : index
          %5 = arith.addi %4, %2 : index
          linalg.yield %5 : index
      } -> tensor<?x?xindex>
      iree_linalg_ext.yield %3 : tensor<?x?xindex>
  } -> tensor<?x?xindex>
  return %0 : tensor<?x?xindex>
}
// CHECK-LABEL: func @custom_op_index
//       CHECK:   iree_linalg_ext.custom_op
//       CHECK:     iree_linalg_ext.index 0
//       CHECK:     iree_linalg_ext.index 1
//       CHECK:     iree_linalg_ext.yield

// -----

func.func @split_reduction_mapping(%arg0 : index,
    %arg1 : index, %arg2 : index) {
  scf.forall (%iv0, %iv1, %iv2) in (%arg0, %arg1, %arg2) {

  } {mapping = [#iree_linalg_ext.split_reduction_mapping<1>,
                #iree_linalg_ext.split_reduction_mapping<0>,
                #iree_linalg_ext.split_reduction_mapping<2>]}
  return
}
// CHECK-LABEL: func @split_reduction_mapping
//       CHECK:   mapping = [
//  CHECK-SAME:       #iree_linalg_ext.split_reduction_mapping<1>,
//  CHECK-SAME:       #iree_linalg_ext.split_reduction_mapping<0>,
//  CHECK-SAME:       #iree_linalg_ext.split_reduction_mapping<2>]

// -----

func.func @map_load_tensor_static(
    %source: tensor<4x16x64xf32>, %output: tensor<4x16x64xf32>
) -> tensor<4x16x64xf32> {
  %0 = iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index, %idx1: index, %idx2: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %idx1, %idx2, %pad : index, index, index, f32
  } : tensor<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
  return %0 : tensor<4x16x64xf32>
}
// CHECK-LABEL: func.func @map_load_tensor_static(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: %[[RES:.+]] = iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[IDX2:.+]]: index):
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[IDX2]], %[[PAD]]
// CHECK: } : tensor<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
// CHECK: return %[[RES]] : tensor<4x16x64xf32>

// -----

func.func @map_load_tensor_dynamic(
    %source: tensor<?x?xf32>, %output: tensor<?x?xf32>
) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index, %idx1: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %idx1, %pad : index, index, f32
  } : tensor<?x?xf32> into tensor<?x?xf32> -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @map_load_tensor_dynamic(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: %[[RES:.+]] = iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[PAD]]
// CHECK: } : tensor<?x?xf32> into tensor<?x?xf32> -> tensor<?x?xf32>
// CHECK: return %[[RES]] : tensor<?x?xf32>

// -----

func.func @map_load_result_padded(
    %source: tensor<63xf32>, %output: tensor<64xf32>
) -> tensor<64xf32> {
  %0 = iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %pad : index, f32
  } : tensor<63xf32> into tensor<64xf32> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}
// CHECK-LABEL: func.func @map_load_result_padded(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: %[[RES:.+]] = iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index):
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[IDX0]], %[[PAD]]
// CHECK: } : tensor<63xf32> into tensor<64xf32> -> tensor<64xf32>
// CHECK: return %[[RES]] : tensor<64xf32>

// -----

func.func @map_load_source_sliced(
    %source: tensor<64xf32>, %output: tensor<63xf32>
) -> tensor<63xf32> {
  %0 = iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %pad : index, f32
  } : tensor<64xf32> into tensor<63xf32> -> tensor<63xf32>
  return %0 : tensor<63xf32>
}
// CHECK-LABEL: func.func @map_load_source_sliced(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: %[[RES:.+]] = iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index):
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[IDX0]], %[[PAD]]
// CHECK: } : tensor<64xf32> into tensor<63xf32> -> tensor<63xf32>
// CHECK: return %[[RES]] : tensor<63xf32>

// -----

func.func @map_load_different_rank(
    %source: tensor<32x2xf32>, %output: tensor<64xf32>
) -> tensor<64xf32> {
  %0 = iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %src_idx:2 = affine.delinearize_index %idx0 into (32, 2) : index, index
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %src_idx#0, %src_idx#1, %pad : index, index, f32
  } : tensor<32x2xf32> into tensor<64xf32> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}
// CHECK-LABEL: func.func @map_load_different_rank(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: %[[RES:.+]] = iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index):
// CHECK:   %[[SRC_IDX:.+]]:2 = affine.delinearize_index %[[IDX0]] into (32, 2) : index, index
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[SRC_IDX]]#0, %[[SRC_IDX]]#1, %[[PAD]]
// CHECK: } : tensor<32x2xf32> into tensor<64xf32> -> tensor<64xf32>
// CHECK: return %[[RES]] : tensor<64xf32>

// -----

func.func @map_load_memref_dynamic(
    %source: memref<?x?xf32>, %output: memref<?x?xf32>) {
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index, %idx1: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %idx1, %pad : index, index, f32
  } : memref<?x?xf32> into memref<?x?xf32>
  return
}
// CHECK-LABEL: func.func @map_load_memref_dynamic(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[IDX0]], %[[IDX1]], %[[PAD]]
// CHECK: } : memref<?x?xf32> into memref<?x?xf32>
// CHECK: return

// -----

func.func @map_load_memref_static(
    %source: memref<16xf32>, %output: memref<16xf32>) {
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %pad : index, f32
  } : memref<16xf32> into memref<16xf32>
  return
}
// CHECK-LABEL: func.func @map_load_memref_static(
// CHECK-SAME: %[[SOURCE:[a-zA-Z0-9_]+]]
// CHECK-SAME: %[[OUTPUT:[a-zA-Z0-9_]+]]
// CHECK: iree_linalg_ext.map_load %[[SOURCE]] into %[[OUTPUT]] {
// CHECK: ^bb0(%[[IDX0:.+]]: index):
// CHECK:   %[[PAD:.+]] = arith.constant 0.{{0+}}e+00 : f32
// CHECK:   iree_linalg_ext.yield %[[IDX0]], %[[PAD]]
// CHECK: } : memref<16xf32> into memref<16xf32>
// CHECK: return

// -----

func.func @quantize_affine_per_tensor(%input: tensor<128x64xf32>, %scale: tensor<f32>,
    %zp: tensor<i8>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @quantize_affine_per_tensor(
//  CHECK-SAME:   %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[SCALE:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[ZP:[a-zA-Z0-9_]+]]
//  CHECK-SAME:   %[[INIT:[a-zA-Z0-9_]+]]
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$QPARAM]], #[[$QPARAM]], #[[$IDENTITY]]]
//  CHECK-SAME:     quant_min = -128
//  CHECK-SAME:     quant_max = 127
//  CHECK-SAME:     ins(%[[INPUT]], %[[SCALE]], %[[ZP]] :
//  CHECK-SAME:     outs(%[[INIT]] :

// -----

func.func @quantize_affine_per_channel_unsigned(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %zp: tensor<128xi32>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = 0, quant_max = 255,
       storage_unsigned>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<128xf32>, tensor<128xi32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @quantize_affine_per_channel_unsigned(
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$QPARAM]], #[[$QPARAM]], #[[$IDENTITY]]]
//  CHECK-SAME:     storage_unsigned

// -----

// Narrow range symmetric weights: no zero point operand, and a range that is
// deliberately smaller than the range of the storage type.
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
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     quant_min = -127
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}} : tensor<128x64xf32>, tensor<128xf32>)

// -----

// An f32 scale over an f16 value, which is what PT2E emits for a half model.
func.func @quantize_affine_wider_scale(%input: tensor<128x64xf16>,
    %scale: tensor<128xf32>, %zp: tensor<128xi8>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf16>, tensor<128xf32>, tensor<128xi8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}
// CHECK-LABEL: func.func @quantize_affine_wider_scale(
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}}, %{{.+}} : tensor<128x64xf16>, tensor<128xf32>, tensor<128xi8>)
//  CHECK-SAME:     outs(%{{.+}} : tensor<128x64xi8>)

// -----

func.func @dequantize_affine_per_tensor(%input: tensor<128x64xi8>, %scale: tensor<f32>,
    %zp: tensor<i8>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>], input_unsigned, zp_unsigned>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<f32>, tensor<i8>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @dequantize_affine_per_tensor(
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$QPARAM]], #[[$QPARAM]], #[[$IDENTITY]]]
//  CHECK-SAME:     input_unsigned
//  CHECK-SAME:     zp_unsigned

// -----

func.func @dequantize_affine_independent_qparam_maps(
    %input: tensor<128x64xi8>, %scale: tensor<128xf32>, %zp: tensor<64xi8>,
    %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d1)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<64xi8>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// CHECK-LABEL: func.func @dequantize_affine_independent_qparam_maps(
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     indexing_maps = [

// -----

func.func @dequantize_affine_mixed_signedness(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %zp: tensor<128xi32>,
    %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>], input_unsigned,
       quant_min = 0, quant_max = 255>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xi32>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// CHECK-LABEL: func.func @dequantize_affine_mixed_signedness(
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     quant_min = 0
//  CHECK-SAME:     quant_max = 255
//  CHECK-SAME:     input_unsigned

// -----

// Blocked int4 weights, expressed on an expanded shape.
func.func @dequantize_affine_blocked(%input: tensor<128x2x32xi4>,
    %scale: tensor<128x2xf16>, %zp: tensor<128x2xi4>,
    %init: tensor<128x2x32xf16>) -> tensor<128x2x32xf16> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>,
                        affine_map<(d0, d1, d2) -> (d0, d1, d2)>]>
      ins(%input, %scale, %zp : tensor<128x2x32xi4>, tensor<128x2xf16>, tensor<128x2xi4>)
      outs(%init : tensor<128x2x32xf16>) -> tensor<128x2x32xf16>
  return %0 : tensor<128x2x32xf16>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @dequantize_affine_blocked(
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$QPARAM]], #[[$QPARAM]], #[[$IDENTITY]]]

// -----

func.func @dequantize_affine_dynamic(%input: tensor<?x?xi8>, %scale: tensor<?xf32>,
    %init: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d1)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale : tensor<?x?xi8>, tensor<?xf32>)
      outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
//   CHECK-DAG: #[[$IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//   CHECK-DAG: #[[$QPARAM:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK-LABEL: func.func @dequantize_affine_dynamic(
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$IDENTITY]], #[[$QPARAM]], #[[$IDENTITY]]]

// -----

func.func @dequantize_affine_memref(%input: memref<128x64xi8>, %scale: memref<128xf32>,
    %output: memref<128x64xf32>) {
  iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale : memref<128x64xi8>, memref<128xf32>)
      outs(%output : memref<128x64xf32>)
  return
}
// CHECK-LABEL: func.func @dequantize_affine_memref(
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     outs(%{{.+}} : memref<128x64xf32>)

// -----

// A transpose folded into the op: the output map is a non-identity permutation,
// so the dequantized value comes out with its dimensions swapped and the scale
// stays attached to the input dimension it was per-channel over.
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
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     indexing_maps = [#[[$INPUT]], #[[$QPARAM]], #[[$OUTPUT]]]

// -----

// The scale need not match the output: the multiply happens in f32 and the
// product is narrowed to f16 afterwards.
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
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}} : tensor<128x64xi8>, tensor<128xf32>)
//  CHECK-SAME:     outs(%{{.+}} : tensor<128x64xf16>)

// -----

func.func @group_matmul(%input: tensor<?x16xf32>,
                        %weights: tensor<4x16x32xf32>,
                        %counts: tensor<4xi32>,
                        %row_base: index,
                        %output: tensor<?x32xf32>) -> tensor<?x32xf32> {
  %result = iree_linalg_ext.group_matmul ins(
      %input, %weights, %counts, %row_base : tensor<?x16xf32>, tensor<4x16x32xf32>, tensor<4xi32>, index)
    outs(%output : tensor<?x32xf32>) -> tensor<?x32xf32>
  return %result : tensor<?x32xf32>
}
// CHECK-LABEL: func.func @group_matmul(
// CHECK-SAME: %[[INPUT:.+]]: tensor<?x16xf32>
// CHECK-SAME: %[[WEIGHTS:.+]]: tensor<4x16x32xf32>
// CHECK-SAME: %[[COUNTS:.+]]: tensor<4xi32>
// CHECK-SAME: %[[ROW_BASE:.+]]: index
// CHECK-SAME: %[[OUTPUT:.+]]: tensor<?x32xf32>
// CHECK: %[[RESULT:.+]] = iree_linalg_ext.group_matmul ins(%[[INPUT]], %[[WEIGHTS]], %[[COUNTS]], %[[ROW_BASE]] : tensor<?x16xf32>, tensor<4x16x32xf32>, tensor<4xi32>, index) outs(%[[OUTPUT]] : tensor<?x32xf32>) -> tensor<?x32xf32>
// CHECK: return %[[RESULT]] : tensor<?x32xf32>

func.func @group_mmt4d(%input: tensor<2x3x4x5xf32>,
                       %weights: tensor<4x6x3x7x5xf32>,
                       %offsets: tensor<4xi64>, %row_base: index,
                       %output: tensor<2x6x4x7xf32>) -> tensor<2x6x4x7xf32> {
  %row_stride_dim = arith.constant 2 : index
  %row_stride = tensor.dim %input, %row_stride_dim : tensor<2x3x4x5xf32>
  %result = iree_linalg_ext.group_mmt4d ins(%input, %weights, %offsets, %row_base, %row_stride : tensor<2x3x4x5xf32>,
      tensor<4x6x3x7x5xf32>, tensor<4xi64>, index, index)
    outs(%output : tensor<2x6x4x7xf32>) -> tensor<2x6x4x7xf32>
  return %result : tensor<2x6x4x7xf32>
}
// CHECK-LABEL: func.func @group_mmt4d(
// CHECK-SAME: %[[INPUT:.+]]: tensor<2x3x4x5xf32>
// CHECK-SAME: %[[WEIGHTS:.+]]: tensor<4x6x3x7x5xf32>
// CHECK-SAME: %[[OFFSETS:.+]]: tensor<4xi64>
// CHECK-SAME: %[[ROW_BASE:.+]]: index
// CHECK-SAME: %[[OUTPUT:.+]]: tensor<2x6x4x7xf32>
// CHECK: %[[ROW_STRIDE_DIM:.+]] = arith.constant 2 : index
// CHECK: %[[ROW_STRIDE:.+]] = tensor.dim %[[INPUT]], %[[ROW_STRIDE_DIM]] : tensor<2x3x4x5xf32>
// CHECK: %[[RESULT:.+]] = iree_linalg_ext.group_mmt4d ins(%[[INPUT]], %[[WEIGHTS]], %[[OFFSETS]], %[[ROW_BASE]], %[[ROW_STRIDE]] : tensor<2x3x4x5xf32>, tensor<4x6x3x7x5xf32>, tensor<4xi64>, index, index) outs(%[[OUTPUT]] : tensor<2x6x4x7xf32>) -> tensor<2x6x4x7xf32>
// CHECK: return %[[RESULT]] : tensor<2x6x4x7xf32>

func.func @group_mmt4d_transposed(%input: tensor<2x3x4x5xf32>,
                                  %weights: tensor<4x6x3x7x5xf32>,
                                  %offsets: tensor<4xi64>, %row_base: index,
                                  %output: tensor<6x2x7x4xf32>) -> tensor<6x2x7x4xf32> {
  %row_stride_dim = arith.constant 2 : index
  %row_stride = tensor.dim %input, %row_stride_dim : tensor<2x3x4x5xf32>
  %result = iree_linalg_ext.group_mmt4d <transposed = true> ins(%input, %weights, %offsets, %row_base, %row_stride : tensor<2x3x4x5xf32>,
      tensor<4x6x3x7x5xf32>, tensor<4xi64>, index, index)
    outs(%output : tensor<6x2x7x4xf32>) -> tensor<6x2x7x4xf32>
  return %result : tensor<6x2x7x4xf32>
}
// CHECK-LABEL: func.func @group_mmt4d_transposed(
// CHECK-SAME: %[[INPUT:.+]]: tensor<2x3x4x5xf32>
// CHECK-SAME: %[[WEIGHTS:.+]]: tensor<4x6x3x7x5xf32>
// CHECK-SAME: %[[OFFSETS:.+]]: tensor<4xi64>
// CHECK-SAME: %[[ROW_BASE:.+]]: index
// CHECK-SAME: %[[OUTPUT:.+]]: tensor<6x2x7x4xf32>
// CHECK: %[[ROW_STRIDE_DIM:.+]] = arith.constant 2 : index
// CHECK: %[[ROW_STRIDE:.+]] = tensor.dim %[[INPUT]], %[[ROW_STRIDE_DIM]] : tensor<2x3x4x5xf32>
// CHECK: %[[RESULT:.+]] = iree_linalg_ext.group_mmt4d <transposed = true> ins(%[[INPUT]], %[[WEIGHTS]], %[[OFFSETS]], %[[ROW_BASE]], %[[ROW_STRIDE]] : tensor<2x3x4x5xf32>, tensor<4x6x3x7x5xf32>, tensor<4xi64>, index, index) outs(%[[OUTPUT]] : tensor<6x2x7x4xf32>) -> tensor<6x2x7x4xf32>
// CHECK: return %[[RESULT]] : tensor<6x2x7x4xf32>

// -----

// CHECK-LABEL: @general_scatter_tensor
// CHECK: iree_linalg_ext.general_scatter
// CHECK-SAME: ins({{.*}} : tensor<2x2xi32>, tensor<2x2xi32>)
// CHECK-SAME: indices({{.*}} : tensor<2x1xi64>)
// CHECK-SAME: outs({{.*}} : tensor<4xi32>, tensor<4xi32>)
func.func @general_scatter_tensor(%updates0: tensor<2x2xi32>, %updates1: tensor<2x2xi32>, %indices: tensor<2x1xi64>, %original0: tensor<4xi32>, %original1: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
  %result:2 = iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [1], inserted_window_dims = [], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates0, %updates1 : tensor<2x2xi32>, tensor<2x2xi32>)
    indices(%indices : tensor<2x1xi64>)
    outs(%original0, %original1 : tensor<4xi32>, tensor<4xi32>) {
  ^bb0(%current0: i32, %current1: i32, %update0: i32, %update1: i32):
    iree_linalg_ext.yield %update0, %update1 : i32, i32
  } -> tensor<4xi32>, tensor<4xi32>
  return %result#0, %result#1 : tensor<4xi32>, tensor<4xi32>
}

// -----

// CHECK-LABEL: @general_scatter_tensor_2d
// CHECK: iree_linalg_ext.general_scatter
// CHECK-SAME: ins({{.*}} : tensor<3x2x4xi32>, tensor<3x2x4xi32>)
// CHECK-SAME: indices({{.*}} : tensor<3x1xi64>)
// CHECK-SAME: outs({{.*}} : tensor<5x7xi32>, tensor<5x7xi32>)
func.func @general_scatter_tensor_2d(%updates0: tensor<3x2x4xi32>, %updates1: tensor<3x2x4xi32>, %indices: tensor<3x1xi64>, %original0: tensor<5x7xi32>, %original1: tensor<5x7xi32>) -> (tensor<5x7xi32>, tensor<5x7xi32>) {
  %result:2 = iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [1, 2], inserted_window_dims = [], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates0, %updates1 : tensor<3x2x4xi32>, tensor<3x2x4xi32>)
    indices(%indices : tensor<3x1xi64>)
    outs(%original0, %original1 : tensor<5x7xi32>, tensor<5x7xi32>) {
  ^bb0(%current0: i32, %current1: i32, %update0: i32, %update1: i32):
    iree_linalg_ext.yield %update0, %update1 : i32, i32
  } -> tensor<5x7xi32>, tensor<5x7xi32>
  return %result#0, %result#1 : tensor<5x7xi32>, tensor<5x7xi32>
}

// -----

// CHECK-LABEL: @general_scatter_memref
// CHECK: iree_linalg_ext.general_scatter
// CHECK-SAME: ins({{.*}} : memref<2x2xi32>, memref<2x2xi32>)
// CHECK-SAME: indices({{.*}} : memref<2x1xi64>)
// CHECK-SAME: outs({{.*}} : memref<4xi32>, memref<4xi32>)
func.func @general_scatter_memref(%updates0: memref<2x2xi32>, %updates1: memref<2x2xi32>, %indices: memref<2x1xi64>, %original0: memref<4xi32>, %original1: memref<4xi32>) {
  iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [1], inserted_window_dims = [], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates0, %updates1 : memref<2x2xi32>, memref<2x2xi32>)
    indices(%indices : memref<2x1xi64>)
    outs(%original0, %original1 : memref<4xi32>, memref<4xi32>) {
  ^bb0(%current0: i32, %current1: i32, %update0: i32, %update1: i32):
    iree_linalg_ext.yield %update0, %update1 : i32, i32
  }
  return
}

// -----

func.func @sort_compatible_shapes(
    %arg0: tensor<?x7xi32>, %arg1: tensor<5x?xf32>)
    -> (tensor<?x7xi32>, tensor<5x?xf32>) {
  %0:2 = iree_linalg_ext.sort dimension(1)
      ins(%arg0, %arg1 : tensor<?x7xi32>, tensor<5x?xf32>)
      outs(%arg0, %arg1 : tensor<?x7xi32>, tensor<5x?xf32>) {
      ^bb0(%arg2: i32, %arg3: i32, %arg4: f32, %arg5: f32):
        %1 = arith.cmpf ogt, %arg4, %arg5 : f32
        iree_linalg_ext.yield %1 : i1
      } -> tensor<?x7xi32>, tensor<5x?xf32>
  return %0#0, %0#1 : tensor<?x7xi32>, tensor<5x?xf32>
}
// CHECK-LABEL: func.func @sort_compatible_shapes(
// CHECK:         iree_linalg_ext.sort
// CHECK-SAME:      outs({{.*}} : tensor<?x7xi32>, tensor<5x?xf32>)

// -----

func.func @scatter_indices_updates_dynamic_static(
    %original: tensor<8xf32>, %indices: tensor<?x1xi32>,
    %update: tensor<2xf32>) -> tensor<8xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<2xf32>, tensor<?x1xi32>)
    outs(%original: tensor<8xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
// CHECK-LABEL: func.func @scatter_indices_updates_dynamic_static(
//       CHECK:   iree_linalg_ext.scatter
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}} : tensor<2xf32>, tensor<?x1xi32>)

// -----

func.func @scatter_indices_static_updates_dynamic(
    %original: tensor<8xf32>, %indices: tensor<2x1xi32>,
    %update: tensor<?xf32>) -> tensor<8xf32> {
  %0 = iree_linalg_ext.scatter
    dimension_map = [0]
    unique_indices(true)
    ins(%update, %indices : tensor<?xf32>, tensor<2x1xi32>)
    outs(%original: tensor<8xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
// CHECK-LABEL: func.func @scatter_indices_static_updates_dynamic(
//       CHECK:   iree_linalg_ext.scatter
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}} : tensor<?xf32>, tensor<2x1xi32>)

// -----

func.func @gather_indices_static_output_dynamic(
    %source: tensor<8xf32>, %indices: tensor<2x1xi32>,
    %result: tensor<?xf32>) -> tensor<?xf32> {
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %indices : tensor<8xf32>, tensor<2x1xi32>)
    outs(%result : tensor<?xf32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
// CHECK-LABEL: func.func @gather_indices_static_output_dynamic(
//       CHECK:   iree_linalg_ext.gather
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}} : tensor<8xf32>, tensor<2x1xi32>)
//  CHECK-SAME:     outs(%{{.+}} : tensor<?xf32>)

// -----

// CHECK-LABEL: func.func @general_select_and_scatter_tensor
// CHECK: iree_linalg_ext.general_select_and_scatter
func.func @general_select_and_scatter_tensor(%operand: tensor<3xf32>, %source: tensor<2xf32>, %output: tensor<3xf32>) -> tensor<3xf32> {
 %result = iree_linalg_ext.general_select_and_scatter <padding_high = [0], padding_low = [0], window_dimensions = [2], window_strides = [1]>
 ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%output : tensor<3xf32>) {
  ^bb0(%lhs: f32, %rhs: f32):
    %keep = arith.cmpf oge, %lhs, %rhs : f32
    iree_linalg_ext.yield %keep : i1
} {
  ^bb0(%lhs: f32, %rhs: f32):
    %sum = arith.addf %lhs, %rhs : f32
    iree_linalg_ext.yield %sum : f32
} -> tensor<3xf32>
 return %result : tensor<3xf32>
}

// -----

// CHECK-LABEL: func.func @general_select_and_scatter_tensor_2d
// CHECK: iree_linalg_ext.general_select_and_scatter
// CHECK-SAME: tensor<5x4xf32>, tensor<5x3xf32>
func.func @general_select_and_scatter_tensor_2d(%operand: tensor<5x4xf32>, %source: tensor<5x3xf32>, %output: tensor<5x4xf32>) -> tensor<5x4xf32> {
 %result = iree_linalg_ext.general_select_and_scatter <padding_high = [1, 2], padding_low = [0, 1], window_dimensions = [2, 3], window_strides = [1, 2]>
 ins(%operand, %source : tensor<5x4xf32>, tensor<5x3xf32>) outs(%output : tensor<5x4xf32>) {
  ^bb0(%lhs: f32, %rhs: f32):
    %keep = arith.cmpf oge, %lhs, %rhs : f32
    iree_linalg_ext.yield %keep : i1
} {
  ^bb0(%lhs: f32, %rhs: f32):
    %sum = arith.addf %lhs, %rhs : f32
    iree_linalg_ext.yield %sum : f32
} -> tensor<5x4xf32>
 return %result : tensor<5x4xf32>
}

// -----

func.func @triangular_solve_tensor(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  %init = tensor.empty() : tensor<3x4x6xf32>
  %0 = iree_linalg_ext.triangular_solve
         left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x4x6xf32>)
         outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}
// CHECK-LABEL: func.func @triangular_solve_tensor(
//       CHECK:   iree_linalg_ext.triangular_solve
//  CHECK-SAME:     left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}} : tensor<3x4x4xf32>, tensor<3x4x6xf32>)
//  CHECK-SAME:     outs(%{{.+}} : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>

// -----

func.func @triangular_solve_memref_right_adjoint(%a: memref<2x5x5xcomplex<f32>>, %b: memref<2x3x5xcomplex<f32>>, %x: memref<2x3x5xcomplex<f32>>) {
  iree_linalg_ext.triangular_solve
    left_side(false) lower(false) unit_diagonal(true) transpose_a(adjoint)
    ins(%a, %b : memref<2x5x5xcomplex<f32>>, memref<2x3x5xcomplex<f32>>)
    outs(%x : memref<2x3x5xcomplex<f32>>)
  return
}
// CHECK-LABEL: func.func @triangular_solve_memref_right_adjoint(
//       CHECK:   iree_linalg_ext.triangular_solve
//  CHECK-SAME:     left_side(false) lower(false) unit_diagonal(true) transpose_a(adjoint)
//  CHECK-SAME:     outs(%{{.+}} : memref<2x3x5xcomplex<f32>>)
//   CHECK-NOT:     ->

// -----

func.func @triangular_solve_transpose_dynamic(%a: tensor<?x4x4xf64>, %b: tensor<?x6x4xf64>, %init: tensor<?x6x4xf64>) -> tensor<?x6x4xf64> {
  %0 = iree_linalg_ext.triangular_solve
         left_side(false) lower(true) unit_diagonal(false) transpose_a(transpose)
         ins(%a, %b : tensor<?x4x4xf64>, tensor<?x6x4xf64>)
         outs(%init : tensor<?x6x4xf64>) -> tensor<?x6x4xf64>
  return %0 : tensor<?x6x4xf64>
}
// CHECK-LABEL: func.func @triangular_solve_transpose_dynamic(
//       CHECK:   transpose_a(transpose)

// -----

func.func @cholesky_tensor(%a: tensor<3x5x5xf32>) -> tensor<3x5x5xf32> {
  %init = tensor.empty() : tensor<3x5x5xf32>
  %0 = iree_linalg_ext.cholesky lower(true)
         ins(%a : tensor<3x5x5xf32>) outs(%init : tensor<3x5x5xf32>) -> tensor<3x5x5xf32>
  return %0 : tensor<3x5x5xf32>
}
// CHECK-LABEL: func.func @cholesky_tensor(
//       CHECK:   iree_linalg_ext.cholesky lower(true)
//  CHECK-SAME:     ins(%{{.+}} : tensor<3x5x5xf32>) outs(%{{.+}} : tensor<3x5x5xf32>) -> tensor<3x5x5xf32>

// -----

func.func @cholesky_memref_upper_complex(%a: memref<2x4x4xcomplex<f64>>, %l: memref<2x4x4xcomplex<f64>>) {
  iree_linalg_ext.cholesky lower(false)
    ins(%a : memref<2x4x4xcomplex<f64>>) outs(%l : memref<2x4x4xcomplex<f64>>)
  return
}
// CHECK-LABEL: func.func @cholesky_memref_upper_complex(
//       CHECK:   iree_linalg_ext.cholesky lower(false)
//  CHECK-SAME:     outs(%{{.+}} : memref<2x4x4xcomplex<f64>>)
//   CHECK-NOT:     ->
//  CHECK-NEXT:    return

// -----

// A constant i64 zero point whose values are on the storage type's grid, which
// is what PT2E emits. The verifier checks constant zero points against the grid
// because the lowering narrows them, so this guards against a false positive.
func.func @dequantize_affine_constant_wide_zp(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %zp = arith.constant dense<-128> : tensor<128xi64>
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xi64>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// CHECK-LABEL: func.func @dequantize_affine_constant_wide_zp(
//       CHECK:   %[[ZP:.+]] = arith.constant dense<-128> : tensor<128xi64>
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}}, %[[ZP]] :

// -----

// Valid endpoints remain accepted even with wider zero-point storage.
// CHECK-LABEL: func.func @dequantize_affine_i128_signed_endpoint(
// CHECK: iree_linalg_ext.dequantize_affine
func.func @dequantize_affine_i128_signed_endpoint(%input: tensor<1xi8>, %init: tensor<1xf32>) -> tensor<1xf32> {
  %scale = arith.constant dense<1.0> : tensor<f32>
  %zp = arith.constant dense<-128> : tensor<i128>
  %r = iree_linalg_ext.dequantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>]>
    ins(%input, %scale, %zp : tensor<1xi8>, tensor<f32>, tensor<i128>)
    outs(%init : tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// Valid endpoints remain accepted even with wider zero-point storage.
// CHECK-LABEL: func.func @dequantize_affine_i128_unsigned_endpoint(
// CHECK: iree_linalg_ext.dequantize_affine
func.func @dequantize_affine_i128_unsigned_endpoint(%input: tensor<1xi8>, %init: tensor<1xf32>) -> tensor<1xf32> {
  %scale = arith.constant dense<1.0> : tensor<f32>
  %zp = arith.constant dense<255> : tensor<i128>
  %r = iree_linalg_ext.dequantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], input_unsigned, zp_unsigned>
    ins(%input, %scale, %zp : tensor<1xi8>, tensor<f32>, tensor<i128>)
    outs(%init : tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}
