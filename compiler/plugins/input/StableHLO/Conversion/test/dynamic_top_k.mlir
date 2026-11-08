// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-stablehlo-legalize-custom-calls))" %s | FileCheck %s

// The trusted input supplies a valid k, so no runtime check guards it.
// CHECK-LABEL: func.func @dynamic_top_k_f32
// CHECK: tensor.extract %arg1[]
// CHECK-NOT: util.status.check_ok
// CHECK-NOT: stablehlo.sort
// CHECK: iree_linalg_ext.topk dimension(0)
// CHECK-NOT: stablehlo.custom_call
func.func @dynamic_top_k_f32(%input: tensor<4xf32>, %k: tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf32>, tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>)
  return %values, %indices : tensor<?xf32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_ui32
// CHECK-NOT: stablehlo.custom_call
// CHECK-NOT: util.status.check_ok
// CHECK: %[[SIGNED_U:.+]] = stablehlo.bitcast_convert %{{.+}} : (tensor<?x4xui32>) -> tensor<?x4xi32>
// CHECK: %[[TOPK_U:.+]]:2 = iree_linalg_ext.topk dimension(1) ins(%[[SIGNED_U]] : tensor<?x4xi32>)
// CHECK:   arith.cmpi ugt
// CHECK: %[[CAST_U:.+]] = tensor.cast %[[TOPK_U]]#0 : tensor<?x?xi32> to tensor<2x?xi32>
// CHECK: stablehlo.bitcast_convert %[[CAST_U]] : (tensor<2x?xi32>) -> tensor<2x?xui32>
// CHECK-NOT: stablehlo.custom_call
func.func @dynamic_top_k_ui32(%input: tensor<?x4xui32>, %k: tensor<i64>) -> (tensor<2x?xui32>, tensor<2x?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<?x4xui32>, tensor<i64>) -> (tensor<2x?xui32>, tensor<2x?xi32>)
  return %values, %indices : tensor<2x?xui32>, tensor<2x?xi32>
}

// -----

// The fill is the least f32 in total order, the all-ones -NaN.
// CHECK-LABEL: func.func @dynamic_top_k_static_batch
// CHECK-DAG: %[[LEAST:.+]] = arith.constant 0xFFFFFFFF : f32
// CHECK-DAG: %[[LAST:.+]] = arith.constant 2147483647 : i32
// CHECK: %[[VALUES:.+]] = linalg.fill ins(%[[LEAST]] : f32) outs(%{{.+}} : tensor<3x?xf32>)
// CHECK: %[[INDICES:.+]] = linalg.fill ins(%[[LAST]] : i32) outs(%{{.+}} : tensor<3x?xi32>)
// CHECK: iree_linalg_ext.topk dimension(1) ins(%{{.+}} : tensor<3x5xf32>) outs(%[[VALUES]], %[[INDICES]] : tensor<3x?xf32>, tensor<3x?xi32>)
// CHECK:   arith.bitcast %{{.+}} : f32 to i32
// CHECK:   arith.cmpi sgt
func.func @dynamic_top_k_static_batch(%input: tensor<3x5xf32>, %k: tensor<i32>) -> (tensor<3x?xf32>, tensor<3x?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<3x5xf32>, tensor<i32>) -> (tensor<3x?xf32>, tensor<3x?xi32>)
  return %values, %indices : tensor<3x?xf32>, tensor<3x?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_backend_config
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k
// CHECK-NOT: util.status.check_ok
func.func @dynamic_top_k_backend_config(%input: tensor<4xf32>, %k: tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) {backend_config = "nonempty"} : (tensor<4xf32>, tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>)
  return %values, %indices : tensor<?xf32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_side_effect
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k
// CHECK-NOT: util.status.check_ok
func.func @dynamic_top_k_side_effect(%input: tensor<4xf32>, %k: tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) {has_side_effect = true} : (tensor<4xf32>, tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>)
  return %values, %indices : tensor<?xf32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_unknown_attribute
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k
// CHECK-NOT: util.status.check_ok
func.func @dynamic_top_k_unknown_attribute(%input: tensor<4xf32>, %k: tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) {test.semantic = 1 : i32} : (tensor<4xf32>, tensor<i64>) -> (tensor<?xf32>, tensor<?xi32>)
  return %values, %indices : tensor<?xf32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_vector_k
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k
// CHECK-NOT: util.status.check_ok
func.func @dynamic_top_k_vector_k(%input: tensor<4xf32>, %k: tensor<1xi32>) -> (tensor<?xf32>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf32>, tensor<1xi32>) -> (tensor<?xf32>, tensor<?xi32>)
  return %values, %indices : tensor<?xf32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_boolean
// CHECK: %[[WIDE:.+]] = stablehlo.convert %arg0 : (tensor<4xi1>) -> tensor<4xi32>
// CHECK: %[[TOP:.+]]:2 = iree_linalg_ext.topk dimension(0) ins(%[[WIDE]] : tensor<4xi32>)
// CHECK: ^bb0(%[[A:.+]]: i32, %[[B:.+]]: i32):
// CHECK: arith.cmpi ugt, %[[A]], %[[B]] : i32
// CHECK: stablehlo.convert %{{.+}} : (tensor<?xi32>) -> tensor<?xi1>
func.func @dynamic_top_k_boolean(%input: tensor<4xi1>, %k: tensor<i32>) -> (tensor<?xi1>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xi1>, tensor<i32>) -> (tensor<?xi1>, tensor<?xi32>)
  return %values, %indices : tensor<?xi1>, tensor<?xi32>
}

// -----

// No partial mutation for incompatible ranks or scalar k types.
// CHECK-LABEL: func.func @dynamic_top_k_bad_result_shape
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k
func.func @dynamic_top_k_bad_result_shape(%input: tensor<2x4xf32>, %k: tensor<i32>) -> (tensor<3x?xf32>, tensor<3x?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<2x4xf32>, tensor<i32>) -> (tensor<3x?xf32>, tensor<3x?xi32>)
  return %values, %indices : tensor<3x?xf32>, tensor<3x?xi32>
}

// -----

// CHECK-LABEL: func.func @dynamic_top_k_bad_k_type
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k
func.func @dynamic_top_k_bad_k_type(%input: tensor<4xf32>, %k: tensor<i16>) -> (tensor<?xf32>, tensor<?xi32>) {
  %values, %indices = stablehlo.custom_call @stablehlo.dynamic_top_k(%input, %k) : (tensor<4xf32>, tensor<i16>) -> (tensor<?xf32>, tensor<?xi32>)
  return %values, %indices : tensor<?xf32>, tensor<?xi32>
}
