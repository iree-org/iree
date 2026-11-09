// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-stablehlo-to-linalg-ext))" %s | FileCheck %s

// TODO(#12678): Also ensure that full lowering to linalg does not error.

// CHECK-LABEL: func.func @sort_1d(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_1d(%arg0: tensor<128xi32>) -> (tensor<128xi32>) {
  %0 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %1 = "stablehlo.compare"(%arg2, %arg3) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%1) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = false} : (tensor<128xi32>) -> (tensor<128xi32>)
  return %0 : tensor<128xi32>
}
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<128xi32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(0)
// CHECK-NOT:       is_stable
// CHECK-SAME:      ins(%[[ARG0]] : tensor<128xi32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<128xi32>)
// CHECK:           ^bb0(%[[ARG1:.+]]: i32, %[[ARG2:.+]]: i32)
// CHECK:             %[[CMP:.+]] = arith.cmpi sgt, %[[ARG1]], %[[ARG2]]
// CHECK:             iree_linalg_ext.yield %[[CMP]]
// CHECK:         return %[[SORT]]

// -----

// CHECK-LABEL: func.func @sort_1d_stable(
func.func @sort_1d_stable(%arg0: tensor<128xi32>) -> (tensor<128xi32>) {
  %0 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %1 = "stablehlo.compare"(%arg2, %arg3) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%1) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = true} : (tensor<128xi32>) -> (tensor<128xi32>)
  return %0 : tensor<128xi32>
}
// CHECK:         iree_linalg_ext.sort
// CHECK-SAME:      dimension(0) is_stable(true)

// -----

// CHECK-LABEL: func.func @sort_1d_ui(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_1d_ui(%arg0: tensor<128xui32>) -> (tensor<128xui32>) {
  %0 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg2: tensor<ui32>, %arg3: tensor<ui32>):
    %1 = "stablehlo.compare"(%arg2, %arg3) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
    "stablehlo.return"(%1) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = false} : (tensor<128xui32>) -> (tensor<128xui32>)
  return %0 : tensor<128xui32>
}
// CHECK:         %[[CAST:.+]] = builtin.unrealized_conversion_cast %[[ARG0]] : tensor<128xui32> to tensor<128xi32>
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<128xi32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(0)
// CHECK-SAME:      ins(%[[CAST]] : tensor<128xi32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<128xi32>)
// CHECK:           ^bb0(%[[ARG1:.+]]: i32, %[[ARG2:.+]]: i32)
// CHECK:             %[[CMP:.+]] = arith.cmpi ugt, %[[ARG1]], %[[ARG2]]
// CHECK:             iree_linalg_ext.yield %[[CMP]]
// CHECK:         %[[RESULT:.+]] = builtin.unrealized_conversion_cast %[[SORT]] : tensor<128xi32> to tensor<128xui32>
// CHECK:         return %[[RESULT]]

// -----

// CHECK-LABEL: func.func @sort_cst_capture(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_cst_capture(%arg0: tensor<1x10xi32>) -> tensor<1x10xi32> {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg1: tensor<i32>, %arg3: tensor<i32>):
    %2 = "stablehlo.compare"(%arg1, %0) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%2) : (tensor<i1>) -> ()
  }) {dimension = 1 : i64, is_stable = true} : (tensor<1x10xi32>) -> tensor<1x10xi32>
  return %1 : tensor<1x10xi32>
}

// CHECK:         %[[SCALAR:.+]] = arith.constant 0 : i32
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x10xi32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(1)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<1x10xi32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<1x10xi32>)
// CHECK:         ^bb0(%[[ARG1:.+]]: i32, %{{.*}}: i32)
// CHECK:           %[[RES:.+]] = arith.cmpi slt, %[[ARG1]], %[[SCALAR]] : i32
// CHECK:           iree_linalg_ext.yield %[[RES]] : i1
// CHECK:         } -> tensor<1x10xi32>
// CHECK:         return %[[SORT]]

// -----

// CHECK-LABEL: func.func @sort_argument_capture(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:      %[[ARG1:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_argument_capture(%arg0: tensor<1x10xi32>, %arg1 : tensor<i32>) -> tensor<1x10xi32> {
  %1 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %2 = "stablehlo.compare"(%arg2, %arg1) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%2) : (tensor<i1>) -> ()
  }) {dimension = 1 : i64, is_stable = true} : (tensor<1x10xi32>) -> tensor<1x10xi32>
  return %1 : tensor<1x10xi32>
}

// CHECK:         %[[SCALAR:.+]] = tensor.extract %[[ARG1]][] : tensor<i32>
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x10xi32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(1)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<1x10xi32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<1x10xi32>)
// CHECK:         ^bb0(%[[ARG2:.+]]: i32, %{{.*}}: i32)
// CHECK:           %[[RES:.+]] = arith.cmpi slt, %[[ARG2]], %[[SCALAR]] : i32
// CHECK:           iree_linalg_ext.yield %[[RES]] : i1
// CHECK:         } -> tensor<1x10xi32>
// CHECK:         return %[[SORT]]

// -----

// CHECK-LABEL: func.func @sort_2d(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_2d(%arg0: tensor<16x32xi32>) -> (tensor<16x32xi32>) {
  %0 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %1 = "stablehlo.compare"(%arg2, %arg3) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%1) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = false} : (tensor<16x32xi32>) -> (tensor<16x32xi32>)
  return %0 : tensor<16x32xi32>
}
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<16x32xi32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(0)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<16x32xi32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<16x32xi32>)
// CHECK:           ^bb0(%[[ARG1:.+]]: i32, %[[ARG2:.+]]: i32)
// CHECK:             %[[CMP:.+]] = arith.cmpi sgt, %[[ARG1]], %[[ARG2]]
// CHECK:             iree_linalg_ext.yield %[[CMP]]
// CHECK:         return %[[SORT]]

// -----

// CHECK-LABEL: func.func @sort_unsigned(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_unsigned(%arg0: tensor<1x5xf32>) -> tensor<1x5xf32> {
  %1 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %2 = "stablehlo.bitcast_convert"(%arg1) : (tensor<f32>) -> tensor<ui32>
    %3 = "stablehlo.bitcast_convert"(%arg2) : (tensor<f32>) -> tensor<ui32>
    %4 = "stablehlo.compare"(%2, %3) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
    "stablehlo.return"(%4) : (tensor<i1>) -> ()
  }) {dimension = 1 : i64, is_stable = true} : (tensor<1x5xf32>) -> tensor<1x5xf32>
  return %1 : tensor<1x5xf32>
}

// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x5xf32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(1)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<1x5xf32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<1x5xf32>)
// CHECK:           ^bb0(%[[ARG1:.+]]: f32, %[[ARG2:.+]]: f32)
// CHECK:             %[[CAST1:.+]] = arith.bitcast %[[ARG1]] : f32 to i32
// CHECK:             %[[CAST2:.+]] = arith.bitcast %[[ARG2]] : f32 to i32
// CHECK:             %[[CMP:.+]] = arith.cmpi ult, %[[CAST1]], %[[CAST2]] : i32
// CHECK:             iree_linalg_ext.yield %[[CMP]]
// CHECK:         return %[[SORT]]

// -----

// CHECK-LABEL: func.func @sort_unsigned_cst_capture(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_unsigned_cst_capture(%arg0: tensor<1x5xf32>) -> tensor<1x5xf32> {
  %ui32 = stablehlo.constant dense<2> : tensor<ui32>
  %1 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %2 = "stablehlo.bitcast_convert"(%arg1) : (tensor<f32>) -> tensor<ui32>
    %3 = "stablehlo.compare"(%2, %ui32) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
    "stablehlo.return"(%3) : (tensor<i1>) -> ()
  }) {dimension = 1 : i64, is_stable = true} : (tensor<1x5xf32>) -> tensor<1x5xf32>
  return %1 : tensor<1x5xf32>
}

// CHECK:         %[[UI32:.+]] = stablehlo.constant dense<2> : tensor<ui32>
// CHECK:         %[[CONVERSION_CAST_CST:.+]] = builtin.unrealized_conversion_cast %[[UI32]] : tensor<ui32> to tensor<i32>
// CHECK:         %[[EXTRACT_CST:.+]] = tensor.extract %[[CONVERSION_CAST_CST]][] : tensor<i32>
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x5xf32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:      dimension(1)
// CHECK-SAME:      ins(%[[ARG0]] : tensor<1x5xf32>)
// CHECK-SAME:      outs(%[[OUT]] : tensor<1x5xf32>)
// CHECK:           ^bb0(%[[ARG1:.+]]: f32, %[[ARG2:.+]]: f32)
// CHECK:             %[[CAST1:.+]] = arith.bitcast %[[ARG1]] : f32 to i32
// CHECK:             %[[CMP:.+]] = arith.cmpi ult, %[[CAST1]], %[[EXTRACT_CST]] : i32
// CHECK:             iree_linalg_ext.yield %[[CMP]]
// CHECK:         return %[[SORT]]

// -----

// For testing that complex within an iree_linalg_ext.op gets lowered
//
// CHECK-LABEL: func.func @sort_complex(
// CHECK-SAME:      %[[ARG0:[a-zA-Z0-9]+]]
// CHECK-SAME:      %[[ARG1:[a-zA-Z0-9]+]]
// CHECK-SAME:  )
func.func @sort_complex(%arg0: tensor<1x5xf32>, %arg1 : tensor<complex<f32>>) -> tensor<1x5xf32> {
  %ui32 = stablehlo.constant dense<2> : tensor<ui32>
  %1 = "stablehlo.sort"(%arg0) ( {
  ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
    %2 = "stablehlo.complex"(%arg2, %arg3) : (tensor<f32>, tensor<f32>) -> tensor<complex<f32>>
    %3 = stablehlo.add %2, %arg1 : tensor<complex<f32>>
    %4 = "stablehlo.real"(%3) : (tensor<complex<f32>>) -> tensor<f32>
    %5 = "stablehlo.imag"(%3) : (tensor<complex<f32>>) -> tensor<f32>
    %6 = "stablehlo.compare"(%4, %5) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<f32>, tensor<f32>) -> tensor<i1>
    "stablehlo.return"(%6) : (tensor<i1>) -> ()
  }) {dimension = 1 : i64, is_stable = true} : (tensor<1x5xf32>) -> tensor<1x5xf32>
  return %1 : tensor<1x5xf32>
}

// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x5xf32>
// CHECK:         %[[SORT:.+]] = iree_linalg_ext.sort
// CHECK-SAME:    dimension(1)
// CHECK-SAME:    ins(%[[ARG0]] : tensor<1x5xf32>)
// CHECK-SAME:    outs(%[[OUT]] : tensor<1x5xf32>)
// CHECK:         ^bb0(%[[ARG1:.+]]: f32, %[[ARG2:.+]]: f32)
// CHECK-NOT:       stablehlo.complex
// CHECK:           %[[CMP:.+]] = arith.cmpf olt, %{{.+}}, %{{.+}} : f32
// CHECK:           iree_linalg_ext.yield %[[CMP]]
// CHECK:       return %[[SORT]]

// -----

// CHECK-LABEL: func.func @topk(
// CHECK-SAME:    %[[ARG0:[a-zA-Z0-9]+]]: tensor<128xi32>
// CHECK-SAME:    %[[ARG1:[a-zA-Z0-9]+]]: tensor<128xi32>
func.func @topk(%arg0: tensor<128xi32>, %arg1: tensor<128xi32>) -> (tensor<128xi32>) {
  %0:2 = "stablehlo.sort"(%arg0, %arg1) ( {
  ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>, %arg5: tensor<i32>):
    %1 = "stablehlo.compare"(%arg2, %arg3) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%1) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = false} : (tensor<128xi32>, tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  return %0#0 : tensor<128xi32>
}
// CHECK:         %[[OUT0:.+]] = tensor.empty() : tensor<128xi32>
// CHECK:         %[[OUT1:.+]] = tensor.empty() : tensor<128xi32>
// CHECK:         %[[SORT:.+]]:2 = iree_linalg_ext.sort
// CHECK-SAME:      dimension(0)
// CHECK-SAME:      ins(%[[ARG0]], %[[ARG1]] : tensor<128xi32>, tensor<128xi32>)
// CHECK-SAME:      outs(%[[OUT0]], %[[OUT1]] : tensor<128xi32>, tensor<128xi32>)
// CHECK:           ^bb0(%[[ARG2:.+]]: i32, %[[ARG3:.+]]: i32, %{{.*}}: i32, %{{.*}}: i32)
// CHECK:             %[[CMP:.+]] = arith.cmpi sgt, %[[ARG2]], %[[ARG3]]
// CHECK:             iree_linalg_ext.yield %[[CMP]]
// CHECK:        return %[[SORT]]#0

// -----

// CHECK-LABEL: func.func @scatter_update_scalar_1D
func.func @scatter_update_scalar_1D(%arg0: tensor<8xi32>, %arg1: tensor<4x1xi32>,
    %arg2: tensor<4xi32>) -> tensor<8xi32> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ( {
  ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
    "stablehlo.return"(%arg4) : (tensor<i32>) -> ()
  }) {
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1,
    >,
    unique_indices = true
  } : (tensor<8xi32>, tensor<4x1xi32>, tensor<4xi32>) -> tensor<8xi32>
  return %0 : tensor<8xi32>
}
// CHECK:         %[[ARG0:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG1:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG2:[a-zA-Z0-9]+]]
// CHECK:         %[[SCATTER:.+]] = iree_linalg_ext.scatter
// CHECK-SAME:      unique_indices(true)
// CHECK-SAME:      ins(%[[ARG2]], %[[ARG1]] : tensor<4xi32>, tensor<4x1xi32>)
// CHECK-SAME:      outs(%[[ARG0]] : tensor<8xi32>)
// CHECK:           ^bb0(%[[V1:.+]]: i32, %[[V2:.+]]: i32):
// CHECK:             iree_linalg_ext.yield %[[V1]]
// CHECK:         return %[[SCATTER]]

// -----

// CHECK-LABEL: func.func @scatter_overlapping_window_dynamic
func.func @scatter_overlapping_window_dynamic(
    %input: tensor<?xi32>, %indices: tensor<?x1xi64>,
    %updates: tensor<?x?xi32>) -> tensor<?xi32> {
  %result = "stablehlo.scatter"(%input, %indices, %updates) ({
  ^bb0(%current: tensor<i32>, %update: tensor<i32>):
    %sum = stablehlo.add %current, %update : tensor<i32>
    "stablehlo.return"(%sum) : (tensor<i32>) -> ()
  }) {
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1,
    >,
    unique_indices = false
  } : (tensor<?xi32>, tensor<?x1xi64>, tensor<?x?xi32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK-SAME: update_window_dims = [1]
// CHECK-SAME: ins({{.*}} : tensor<?x?xi32>)
// CHECK-SAME: indices({{.*}} : tensor<?x1xi64>)
// CHECK-SAME: outs({{.*}} : tensor<?xi32>)
// CHECK: iree_linalg_ext.yield %{{.*}} : i32

// -----

// CHECK-LABEL: func.func @scatter_dynamic_vector_extent
func.func @scatter_dynamic_vector_extent(%input: tensor<?xi32>,
    %indices: tensor<?x?xi64>, %updates: tensor<?x?xi32>) -> tensor<?xi32> {
  %result = "stablehlo.scatter"(%input, %indices, %updates) ({
  ^bb0(%current: tensor<i32>, %new: tensor<i32>):
    %sum = stablehlo.add %current, %new : tensor<i32>
    "stablehlo.return"(%sum) : (tensor<i32>) -> ()
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1],
        scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<?xi32>, tensor<?x?xi64>, tensor<?x?xi32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK: iree_linalg_ext.yield

// -----

// CHECK-LABEL: func.func @scatter_coupled_variadic_dynamic
func.func @scatter_coupled_variadic_dynamic(
    %input0: tensor<?xi32>, %input1: tensor<?xi32>,
    %indices: tensor<?x1xi64>, %updates0: tensor<?x?xi32>,
    %updates1: tensor<?x?xi32>) -> (tensor<?xi32>, tensor<?xi32>) {
  %result:2 = "stablehlo.scatter"(
      %input0, %input1, %indices, %updates0, %updates1) ({
  ^bb0(%current0: tensor<i32>, %current1: tensor<i32>,
       %update0: tensor<i32>, %update1: tensor<i32>):
    %next0 = stablehlo.add %current0, %update1 : tensor<i32>
    %next1 = stablehlo.add %current1, %update0 : tensor<i32>
    "stablehlo.return"(%next0, %next1) : (tensor<i32>, tensor<i32>) -> ()
  }) {
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1,
    >,
    unique_indices = false
  } : (tensor<?xi32>, tensor<?xi32>, tensor<?x1xi64>, tensor<?x?xi32>,
       tensor<?x?xi32>) -> (tensor<?xi32>, tensor<?xi32>)
  return %result#0, %result#1 : tensor<?xi32>, tensor<?xi32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK-SAME: ins({{.*}}, {{.*}} : tensor<?x?xi32>, tensor<?x?xi32>)
// CHECK-SAME: indices({{.*}} : tensor<?x1xi64>)
// CHECK-SAME: outs({{.*}}, {{.*}} : tensor<?xi32>, tensor<?xi32>)
// CHECK: arith.addi
// CHECK: arith.addi
// CHECK: iree_linalg_ext.yield

// -----

// The preprocessing pass adds this unit update batch to a scalar scatter.
// CHECK-LABEL: func.func @scatter_scalar_preprocessed
func.func @scatter_scalar_preprocessed(%input: tensor<i32>,
    %indices: tensor<1x0xi64>, %update: tensor<1xi32>) -> tensor<i32> {
  %result = "stablehlo.scatter"(%input, %indices, %update) ({
  ^bb0(%current: tensor<i32>, %new: tensor<i32>):
    %sum = stablehlo.add %current, %new : tensor<i32>
    "stablehlo.return"(%sum) : (tensor<i32>) -> ()
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<index_vector_dim = 1>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<i32>, tensor<1x0xi64>, tensor<1xi32>) -> tensor<i32>
  return %result : tensor<i32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK: arith.addi
// CHECK: iree_linalg_ext.yield

// -----

// CHECK-LABEL: func.func @scatter_update_scalar_2D
func.func @scatter_update_scalar_2D(%arg0: tensor<4x3xi32>, %arg1: tensor<3x2xi32>,
    %arg2: tensor<3xi32>) -> tensor<4x3xi32> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ( {
  ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
    "stablehlo.return"(%arg4) : (tensor<i32>) -> ()
  }) {indices_are_sorted = false,
      scatter_dimension_numbers = #stablehlo.scatter<
        inserted_window_dims = [0, 1],
        scatter_dims_to_operand_dims = [0, 1],
        index_vector_dim = 1,
      >,
      unique_indices = true
  } : (tensor<4x3xi32>, tensor<3x2xi32>, tensor<3xi32>) -> tensor<4x3xi32>
  return %0 : tensor<4x3xi32>
}
// CHECK:         %[[ARG0:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG1:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG2:[a-zA-Z0-9]+]]
// CHECK:         %[[SCATTER:.+]] = iree_linalg_ext.scatter
// CHECK-SAME:      unique_indices(true)
// CHECK-SAME:      ins(%[[ARG2]], %[[ARG1]] : tensor<3xi32>, tensor<3x2xi32>)
// CHECK-SAME:      outs(%[[ARG0]] : tensor<4x3xi32>)
// CHECK:           ^bb0(%[[V1:.+]]: i32, %[[V2:.+]]: i32):
// CHECK:             iree_linalg_ext.yield %[[V1]]
// CHECK:         return %[[SCATTER]]

// -----

// CHECK-LABEL: func.func @scatter_update_slice_2D
func.func @scatter_update_slice_2D(%arg0: tensor<6x3xi32>, %arg1: tensor<2x1xi32>,
    %arg2: tensor<2x3xi32>) -> tensor<6x3xi32> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ( {
  ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
    "stablehlo.return"(%arg4) : (tensor<i32>) -> ()
  }) {
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1,
    >,
    unique_indices = true
  } : (tensor<6x3xi32>, tensor<2x1xi32>, tensor<2x3xi32>) -> tensor<6x3xi32>
  return %0 : tensor<6x3xi32>
}
// CHECK:         %[[ARG0:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG1:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG2:[a-zA-Z0-9]+]]
// CHECK:         %[[SCATTER:.+]] = iree_linalg_ext.scatter
// CHECK-SAME:      unique_indices(true)
// CHECK-SAME:      ins(%[[ARG2]], %[[ARG1]] : tensor<2x3xi32>, tensor<2x1xi32>)
// CHECK-SAME:      outs(%[[ARG0]] : tensor<6x3xi32>)
// CHECK:           ^bb0(%[[V1:.+]]: i32, %[[V2:.+]]: i32):
// CHECK:             iree_linalg_ext.yield %[[V1]]
// CHECK:         return %[[SCATTER]]

// -----

// CHECK-LABEL: func.func @scatter_add_slice_2D
func.func @scatter_add_slice_2D(%arg0: tensor<6x3xi32>, %arg1: tensor<2x1xi32>,
    %arg2: tensor<2x3xi32>) -> tensor<6x3xi32> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ( {
  ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<i32>
    "stablehlo.return"(%1) : (tensor<i32>) -> ()
  }) {
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1,
    >,
    unique_indices = false
  } : (tensor<6x3xi32>, tensor<2x1xi32>, tensor<2x3xi32>) -> tensor<6x3xi32>
  return %0 : tensor<6x3xi32>
}
// CHECK:         %[[ARG0:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG1:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG2:[a-zA-Z0-9]+]]
// CHECK:         %[[SCATTER:.+]] = iree_linalg_ext.scatter
// CHECK-SAME:      unique_indices(false)
// CHECK-SAME:      ins(%[[ARG2]], %[[ARG1]] : tensor<2x3xi32>, tensor<2x1xi32>)
// CHECK-SAME:      outs(%[[ARG0]] : tensor<6x3xi32>)
// CHECK:           ^bb0(%[[V1:.+]]: i32, %[[V2:.+]]: i32):
//
//                   The order is reverse.
// CHECK:              %[[V3:.+]] = arith.addi %[[V2]], %[[V1]]
// CHECK:              iree_linalg_ext.yield %[[V3]]
// CHECK:         return %[[SCATTER]]

// -----

// CHECK-LABEL: func.func @scatter_ui32
func.func @scatter_ui32(%arg0: tensor<1xui32>, %arg1: tensor<1x1xi32>, %arg2: tensor<1xui32>) -> tensor<1xui32> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<ui32>, %arg4: tensor<ui32>):
    stablehlo.return %arg4 : tensor<ui32>
  }) {indices_are_sorted = true, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true} : (tensor<1xui32>, tensor<1x1xi32>, tensor<1xui32>) -> tensor<1xui32>
  return %0 : tensor<1xui32>
}

// CHECK:         %[[ARG0:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG1:[a-zA-Z0-9]+]]
// CHECK:         %[[ARG2:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[BITCAST0:.+]] = builtin.unrealized_conversion_cast %[[ARG0]] : tensor<1xui32> to tensor<1xi32>
// CHECK-DAG:     %[[BITCAST2:.+]] = builtin.unrealized_conversion_cast %[[ARG2]] : tensor<1xui32> to tensor<1xi32>
// CHECK:         %[[SCATTER:.+]] = iree_linalg_ext.scatter
// CHECK-SAME:      unique_indices(true)
// CHECK-SAME:      ins(%[[BITCAST2]], %[[ARG1]] : tensor<1xi32>, tensor<1x1xi32>)
// CHECK-SAME:      outs(%[[BITCAST0]] : tensor<1xi32>)
// CHECK:           ^bb0(%[[ARG3:.+]]: i32, %[[ARG4:.+]]: i32):
// CHECK:              iree_linalg_ext.yield %[[ARG3]]
// CHECK:         %[[BITCAST_OUT:.+]] = builtin.unrealized_conversion_cast %[[SCATTER]] : tensor<1xi32> to tensor<1xui32>
// CHECK:         return %[[BITCAST_OUT]]

// -----

// CHECK-DAG:  #[[MAP:.+]] = affine_map<(d0) -> (d0)>
// CHECK:      func.func @rfft_1d
func.func @rfft_1d(%input: tensor<8xf32>) -> (tensor<5xf32>, tensor<5xf32>) {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type RFFT>
  } : (tensor<8xf32>) -> tensor<5xcomplex<f32>>
  %1 = "stablehlo.real"(%0) : (tensor<5xcomplex<f32>>) -> tensor<5xf32>
  %2 = "stablehlo.imag"(%0) : (tensor<5xcomplex<f32>>) -> tensor<5xf32>
  return %1, %2 : tensor<5xf32>, tensor<5xf32>
}
// CHECK-SAME:   %[[REAL:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP]], #[[MAP]], #[[MAP]]]
// CHECK-SAME:     iterator_types = ["parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[REAL]][%[[IDXVAL]]] : tensor<8xf32>
// CHECK:          linalg.yield %[[LOAD]], %[[ZERO]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        %[[RES_REAL:.+]] = tensor.extract_slice %[[R3]]#0[0] [5] [1] : tensor<8xf32> to tensor<5xf32>
// CHECK:        %[[RES_IMAG:.+]] = tensor.extract_slice %[[R3]]#1[0] [5] [1] : tensor<8xf32> to tensor<5xf32>
// CHECK:        %{{.+}} = stablehlo.complex %[[RES_REAL]], %[[RES_IMAG]] : tensor<5xcomplex<f32>>

// -----

// CHECK-DAG:  #[[MAP0:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK-DAG:  #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK:      func.func @rfft_2d
func.func @rfft_2d(%input: tensor<4x8xf32>) -> (tensor<4x5xf32>, tensor<4x5xf32>) {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type RFFT>
  } : (tensor<4x8xf32>) -> tensor<4x5xcomplex<f32>>
  %1 = "stablehlo.real"(%0) : (tensor<4x5xcomplex<f32>>) -> tensor<4x5xf32>
  %2 = "stablehlo.imag"(%0) : (tensor<4x5xcomplex<f32>>) -> tensor<4x5xf32>
  return %1, %2 : tensor<4x5xf32>, tensor<4x5xf32>
}
// CHECK-SAME:   %[[REAL:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP1]]]
// CHECK-SAME:     iterator_types = ["parallel", "parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[I:.+]] = linalg.index 0
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[REAL]][%[[I]], %[[IDXVAL]]] : tensor<4x8xf32>
// CHECK:          linalg.yield %[[LOAD]], %[[ZERO]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        %[[RES_REAL:.+]] = tensor.extract_slice %[[R3]]#0[0, 0] [4, 5] [1, 1] : tensor<4x8xf32> to tensor<4x5xf32>
// CHECK:        %[[RES_IMAG:.+]] = tensor.extract_slice %[[R3]]#1[0, 0] [4, 5] [1, 1] : tensor<4x8xf32> to tensor<4x5xf32>
// CHECK:        %{{.+}} = stablehlo.complex %[[RES_REAL]], %[[RES_IMAG]] : tensor<4x5xcomplex<f32>>

// -----

// CHECK-DAG:  #[[MAP:.+]] = affine_map<(d0) -> (d0)>
// CHECK:      func.func @irfft_1d
func.func @irfft_1d(%input: tensor<5xcomplex<f32>>) -> tensor<8xf32> {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type IRFFT>
  } : (tensor<5xcomplex<f32>>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
// CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY:.+]] = tensor.empty() : tensor<3xcomplex<f32>>
// CHECK:        %[[MIRRORED:.+]] = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP]]]
// CHECK-SAME:     iterator_types = ["parallel"]
// CHECK-SAME:     outs(%[[EMPTY]]
// CHECK:        ^bb0(%{{.+}}: complex<f32>):
// CHECK:          %[[IDX0:.+]] = linalg.index 0 : index
// CHECK:          %[[CST3:.+]] = arith.constant 3 : index
// CHECK:          %[[IDXVAL:.+]] = arith.subi %[[CST3]], %[[IDX0]] : index
// CHECK:          %[[EXTRACTED:.+]] = tensor.extract %[[ARG]][%[[IDXVAL]]] : tensor<5xcomplex<f32>>
// CHECK:          %[[CONJ:.+]] = complex.conj %[[EXTRACTED]] : complex<f32>
// CHECK:          linalg.yield %[[CONJ]] : complex<f32>
// CHECK-DAG:    %[[INPUT:.+]] = tensor.concat dim(0) %[[ARG]], %[[MIRRORED]] : (tensor<5xcomplex<f32>>, tensor<3xcomplex<f32>>) -> tensor<8xcomplex<f32>>
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK-DAG:    %[[SCALE:.+]] = arith.constant {{.+}} : f32
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP]], #[[MAP]], #[[MAP]]]
// CHECK-SAME:     iterator_types = ["parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[INPUT]][%[[IDXVAL]]] : tensor<8xcomplex<f32>>
// CHECK:          %[[REAL:.+]] = complex.re %[[LOAD]] : complex<f32>
// CHECK:          %[[IMAG:.+]] = complex.im %[[LOAD]] : complex<f32>
// CHECK:          %[[REAL_SCALED:.+]] = arith.mulf %[[REAL]], %[[SCALE]] : f32
// CHECK:          %[[IMAG_SCALED:.+]] = arith.mulf %[[IMAG]], %[[SCALE]] : f32
// CHECK:          linalg.yield %[[REAL_SCALED]], %[[IMAG_SCALED]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        return %[[R3]]#0

// -----

// CHECK-DAG:  #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG:  #[[MAP0:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK:      func.func @irfft_2d
func.func @irfft_2d(%input: tensor<4x5xcomplex<f32>>) -> tensor<4x8xf32> {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type IRFFT>
  } : (tensor<4x5xcomplex<f32>>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
// CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY:.+]] = tensor.empty() : tensor<4x3xcomplex<f32>>
// CHECK:        %[[MIRRORED:.+]] = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP1]]]
// CHECK-SAME:     iterator_types = ["parallel", "parallel"]
// CHECK-SAME:     outs(%[[EMPTY]]
// CHECK:        ^bb0(%{{.+}}: complex<f32>):
// CHECK:          %[[IDX1:.+]] = linalg.index 1 : index
// CHECK:          %[[CST3:.+]] = arith.constant 3 : index
// CHECK:          %[[IDXVAL:.+]] = arith.subi %[[CST3]], %[[IDX1]] : index
// CHECK:          %[[IDX0:.+]] = linalg.index 0 : index
// CHECK:          %[[EXTRACTED:.+]] = tensor.extract %[[ARG]][%[[IDX0]], %[[IDXVAL]]] : tensor<4x5xcomplex<f32>>
// CHECK:          %[[CONJ:.+]] = complex.conj %[[EXTRACTED]] : complex<f32>
// CHECK:          linalg.yield %[[CONJ]] : complex<f32>
// CHECK-DAG:    %[[INPUT:.+]] = tensor.concat dim(1) %[[ARG]], %[[MIRRORED]] : (tensor<4x5xcomplex<f32>>, tensor<4x3xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK-DAG:    %[[SCALE:.+]] = arith.constant {{.+}} : f32
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP1]]]
// CHECK-SAME:     iterator_types = ["parallel", "parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[I:.+]] = linalg.index 0
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[INPUT]][%[[I]], %[[IDXVAL]]] : tensor<4x8xcomplex<f32>>
// CHECK:          %[[REAL:.+]] = complex.re %[[LOAD]] : complex<f32>
// CHECK:          %[[IMAG:.+]] = complex.im %[[LOAD]] : complex<f32>
// CHECK:          %[[REAL_SCALED:.+]] = arith.mulf %[[REAL]], %[[SCALE]] : f32
// CHECK:          %[[IMAG_SCALED:.+]] = arith.mulf %[[IMAG]], %[[SCALE]] : f32
// CHECK:          linalg.yield %[[REAL_SCALED]], %[[IMAG_SCALED]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        return %[[R3]]#0

// -----

// CHECK-DAG:  #[[MAP:.+]] = affine_map<(d0) -> (d0)>
// CHECK:      func.func @fft_1d
func.func @fft_1d(%input: tensor<8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8xf32>) {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  %1 = "stablehlo.real"(%0) : (tensor<8xcomplex<f32>>) -> tensor<8xf32>
  %2 = "stablehlo.imag"(%0) : (tensor<8xcomplex<f32>>) -> tensor<8xf32>
  return %1, %2 : tensor<8xf32>, tensor<8xf32>
}
// CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP]], #[[MAP]], #[[MAP]]]
// CHECK-SAME:     iterator_types = ["parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[ARG]][%[[IDXVAL]]] : tensor<8xcomplex<f32>>
// CHECK:          %[[REAL:.+]] = complex.re %[[LOAD]] : complex<f32>
// CHECK:          %[[IMAG:.+]] = complex.im %[[LOAD]] : complex<f32>
// CHECK:          linalg.yield %[[REAL]], %[[IMAG]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        %{{.+}} = stablehlo.complex %[[R3]]#0, %[[R3]]#1 : tensor<8xcomplex<f32>>

// -----

// CHECK-DAG:  #[[MAP0:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK-DAG:  #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK:      func.func @fft_2d
func.func @fft_2d(%input: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = "stablehlo.real"(%0) : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xf32>
  %2 = "stablehlo.imag"(%0) : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xf32>
  return %1, %2 : tensor<4x8xf32>, tensor<4x8xf32>
}
// CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP1]]]
// CHECK-SAME:     iterator_types = ["parallel", "parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[I:.+]] = linalg.index 0
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[ARG]][%[[I]], %[[IDXVAL]]] : tensor<4x8xcomplex<f32>>
// CHECK:          %[[REAL:.+]] = complex.re %[[LOAD]] : complex<f32>
// CHECK:          %[[IMAG:.+]] = complex.im %[[LOAD]] : complex<f32>
// CHECK:          linalg.yield %[[REAL]], %[[IMAG]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        %{{.+}} = stablehlo.complex %[[R3]]#0, %[[R3]]#1 : tensor<4x8xcomplex<f32>>

// -----

// CHECK-DAG:  #[[MAP:.+]] = affine_map<(d0) -> (d0)>
// CHECK:      func.func @ifft_1d
func.func @ifft_1d(%input: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type IFFT>
  } : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
// CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<8xf32>
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK-DAG:    %[[SCALE:.+]] = arith.constant {{.+}} : f32
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP]], #[[MAP]], #[[MAP]]]
// CHECK-SAME:     iterator_types = ["parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[ARG]][%[[IDXVAL]]] : tensor<8xcomplex<f32>>
// CHECK:          %[[REAL:.+]] = complex.re %[[LOAD]] : complex<f32>
// CHECK:          %[[IMAG:.+]] = complex.im %[[LOAD]] : complex<f32>
// CHECK:          %[[REAL_SCALED:.+]] = arith.mulf %[[REAL]], %[[SCALE]] : f32
// CHECK:          %[[IMAG_SCALED:.+]] = arith.mulf %[[IMAG]], %[[SCALE]] : f32
// CHECK:          linalg.yield %[[REAL_SCALED]], %[[IMAG_SCALED]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        %{{.+}} = stablehlo.complex %[[R3]]#0, %[[R3]]#1 : tensor<8xcomplex<f32>>

// -----

// CHECK-DAG:  #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG:  #[[MAP0:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK:      func.func @ifft_2d
func.func @ifft_2d(%input: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type IFFT>
  } : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
// CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]
// CHECK-DAG:    %[[EMPTY_REAL:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[EMPTY_IMAG:.+]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG:    %[[INDICES:.+]] = arith.constant dense<[0, 4, 2, 6, 1, 5, 3, 7]> : tensor<8xi64>
// CHECK-DAG:    %[[SCALE:.+]] = arith.constant {{.+}} : f32
// CHECK:        %[[REORDERED:.+]]:2 = linalg.generic
// CHECK-SAME:     {indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP1]]]
// CHECK-SAME:     iterator_types = ["parallel", "parallel"]
// CHECK-SAME:     ins(%[[INDICES]]
// CHECK-SAME:     outs(%[[EMPTY_REAL]], %[[EMPTY_IMAG]]
// CHECK:        ^bb0(%[[IDX:.+]]: i64, %{{.+}}: f32, %{{.+}}: f32):
// CHECK:          %[[I:.+]] = linalg.index 0
// CHECK:          %[[IDXVAL:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:          %[[LOAD:.+]] = tensor.extract %[[ARG]][%[[I]], %[[IDXVAL]]] : tensor<4x8xcomplex<f32>>
// CHECK:          %[[REAL:.+]] = complex.re %[[LOAD]] : complex<f32>
// CHECK:          %[[IMAG:.+]] = complex.im %[[LOAD]] : complex<f32>
// CHECK:          %[[REAL_SCALED:.+]] = arith.mulf %[[REAL]], %[[SCALE]] : f32
// CHECK:          %[[IMAG_SCALED:.+]] = arith.mulf %[[IMAG]], %[[SCALE]] : f32
// CHECK:          linalg.yield %[[REAL_SCALED]], %[[IMAG_SCALED]] : f32, f32
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK:        %[[R1:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C1]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[REORDERED]]#0, %[[REORDERED]]#1
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK:        %[[R2:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C2]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R1]]#0, %[[R1]]#1
// CHECK-DAG:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:    %[[COEF_REAL:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK-DAG:    %[[COEF_IMAG:.+]] = arith.constant dense<{{.+}}> : tensor<4xf32>
// CHECK:        %[[R3:.+]]:2 = iree_linalg_ext.fft
// CHECK-SAME:     ins(%[[C3]], %[[COEF_REAL]], %[[COEF_IMAG]]
// CHECK-SAME:     outs(%[[R2]]#0, %[[R2]]#1
// CHECK:        %{{.+}} = stablehlo.complex %[[R3]]#0, %[[R3]]#1 : tensor<4x8xcomplex<f32>>
// -----

// CHECK-LABEL: func.func @reverse_dim1
// CHECK-SAME:   %[[IN:[a-zA-Z0-9]+]]
func.func @reverse_dim1(%arg0: tensor<3x5xi32>) -> tensor<3x5xi32> {
  %0 = "stablehlo.reverse"(%arg0) {
    dimensions = array<i64: 1>
  } : (tensor<3x5xi32>) -> tensor<3x5xi32>
  return %0 : tensor<3x5xi32>
}
// CHECK:        %[[INIT:.+]] = tensor.empty() : tensor<3x5xi32>
// CHECK:        %[[GEN:.+]] = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel", "parallel"]} outs(%[[INIT]] : tensor<3x5xi32>) {
// CHECK:        %[[SAME_DIM:.+]] = linalg.index 0 : index
// CHECK:        %[[REV_DIM:.+]] = linalg.index 1 : index
// CHECK:        %[[C1:.+]] = arith.constant 1 : index
// CHECK:        %[[C1_0:.+]] = arith.constant 1 : index
// CHECK:        %[[DIM:.+]] = tensor.dim %arg0, %[[C1_0]] : tensor<3x5xi32>
// CHECK:        %[[DIMSUB1:.+]] = arith.subi %[[DIM]], %[[C1]] : index
// CHECK:        %[[REV_IDX:.+]] = arith.subi %[[DIMSUB1]], %[[REV_DIM]] : index
// CHECK:        %[[EXTRACTED:.+]] = tensor.extract %arg0[%[[SAME_DIM]], %[[REV_IDX]]] : tensor<3x5xi32>
// CHECK:        linalg.yield %[[EXTRACTED]] : i32
// CHECK:        return %[[GEN]]
// -----

func.func @reverse_unsigned(%arg0: tensor<3x5xui32>) -> tensor<3x5xui32> {
  %0 = "stablehlo.reverse"(%arg0) {
    dimensions = array<i64: 1>
  } : (tensor<3x5xui32>) -> tensor<3x5xui32>
  return %0 : tensor<3x5xui32>
}
// CHECK-LABEL: func.func @reverse_unsigned
// CHECK-SAME:   %[[IN:[a-zA-Z0-9]+]]
// CHECK:        %[[INIT:.+]] = tensor.empty() : tensor<3x5xui32>
// CHECK:        %[[GEN:.+]] = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel", "parallel"]} outs(%[[INIT]] : tensor<3x5xui32>)
// CHECK:        %[[SAME_DIM:.+]] = linalg.index 0 : index
// CHECK:        %[[REV_DIM:.+]] = linalg.index 1 : index
// CHECK:        %[[C1:.+]] = arith.constant 1 : index
// CHECK:        %[[C1_0:.+]] = arith.constant 1 : index
// CHECK:        %[[DIM:.+]] = tensor.dim %arg0, %[[C1_0]] : tensor<3x5xui32>
// CHECK:        %[[DIMSUB1:.+]] = arith.subi %[[DIM]], %[[C1]] : index
// CHECK:        %[[REV_IDX:.+]] = arith.subi %[[DIMSUB1]], %[[REV_DIM]] : index
// CHECK:        %[[EXTRACTED:.+]] = tensor.extract %arg0[%[[SAME_DIM]], %[[REV_IDX]]] : tensor<3x5xui32>
// CHECK:        linalg.yield %[[EXTRACTED]] : ui32
// CHECK:        return %[[GEN]]

// -----

// CHECK-LABEL: func.func @reverse_multi_dim
// CHECK-SAME:   %[[IN:[a-zA-Z0-9]+]]
func.func @reverse_multi_dim(%arg0: tensor<?x?xi32>) -> tensor<?x?xi32> {
  %0 = "stablehlo.reverse"(%arg0) {
    dimensions = array<i64: 0, 1>
  } : (tensor<?x?xi32>) -> tensor<?x?xi32>
  return %0 : tensor<?x?xi32>
}
// CHECK:    %[[C0:.+]] = arith.constant 0 : index
// CHECK:    %[[D:.+]] = tensor.dim %[[IN]], %[[C0]] : tensor<?x?xi32>
// CHECK:    %[[C1:.+]] = arith.constant 1 : index
// CHECK:    %[[D0:.+]] = tensor.dim %[[IN]], %[[C1]] : tensor<?x?xi32>
// CHECK:    %[[INIT:.+]] = tensor.empty(%[[D]], %[[D0]]) : tensor<?x?xi32>
// CHECK:    %[[GEN:.+]] = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel", "parallel"]} outs(%[[INIT]] : tensor<?x?xi32>) {

// First reverse dimension
// CHECK:       %[[IDX0:.+]] = linalg.index 0 : index
// CHECK:       %[[C1_1:.+]] = arith.constant 1 : index
// CHECK:       %[[C0_2:.+]] = arith.constant 0 : index
// CHECK:       %[[DIM0:.+]] = tensor.dim %arg0, %[[C0_2]] : tensor<?x?xi32>
// CHECK:       %[[DIM0SUB1:.+]] = arith.subi %[[DIM0]], %[[C1_1]] : index
// CHECK:       %[[REV_IDX0:.+]] = arith.subi %[[DIM0SUB1]], %[[IDX0]] : index

// Second reverse dimension
// CHECK:       %[[IDX1:.+]] = linalg.index 1 : index
// CHECK:       %[[C1_4:.+]] = arith.constant 1 : index
// CHECK:       %[[C1_5:.+]] = arith.constant 1 : index
// CHECK:       %[[DIM1:.+]] = tensor.dim %arg0, %[[C1_5]] : tensor<?x?xi32>
// CHECK:       %[[DIM1SUB1:.+]] = arith.subi %[[DIM1]], %[[C1_4]] : index
// CHECK:       %[[REV_IDX1:.+]] = arith.subi %[[DIM1SUB1]], %[[IDX1]] : index

// CHECK:        %[[EXTRACTED:.+]] = tensor.extract %arg0[%[[REV_IDX0]], %[[REV_IDX1]]] : tensor<?x?xi32>
// CHECK:        linalg.yield %[[EXTRACTED]] : i32
// CHECK:        return %[[GEN]]

// -----

// CHECK:       func.func @chlo_top_k_int
// CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]
func.func @chlo_top_k_int(%arg : tensor<16x16xi32>) -> (tensor<16x8xi32>, tensor<16x8xi32>) {
  %1:2 = chlo.top_k(%arg, k=8) : tensor<16x16xi32> -> (tensor<16x8xi32>, tensor<16x8xi32>)
  return %1#0, %1#1 : tensor<16x8xi32>, tensor<16x8xi32>
}

// CHECK:        %[[D2:.+]] = tensor.empty() : tensor<16x8xi32>
// CHECK:        %[[D3:.+]] = tensor.empty() : tensor<16x8xi32>
// CHECK-DAG:    %[[CNEG:.+]] = arith.constant -2147483648 : i32
// CHECK-DAG:    %[[CPOS:.+]] = arith.constant 2147483647 : i32
// CHECK-DAG:    %[[D4:.+]] = linalg.fill ins(%[[CNEG]] : i32) outs(%[[D2]]
// CHECK-DAG:    %[[D5:.+]] = linalg.fill ins(%[[CPOS]] : i32) outs(%[[D3]]
// CHECK:        %[[D6:.+]]:2 = iree_linalg_ext.topk
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[ARG0]]
// CHECK-SAME:     outs(%[[D4]], %[[D5]]
// CHECK:        ^bb0(%[[ARG1:.+]]: i32, %[[ARG2:.+]]: i32)
// CHECK:        %[[D7:.+]] = arith.cmpi sge, %[[ARG1]], %[[ARG2]] : i32
// CHECK:        iree_linalg_ext.yield %[[D7]] : i1
// CHECK:        return %[[D6]]#0, %[[D6]]#1

// -----

// CHECK:       func.func @chlo_top_k_uint
// CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]
func.func @chlo_top_k_uint(%arg: tensor<2000xui32>) -> (tensor<3xui32>, tensor<3xi32>) {
  %values, %indices = chlo.top_k(%arg, k = 3) : tensor<2000xui32> -> (tensor<3xui32>, tensor<3xi32>)
  return %values, %indices : tensor<3xui32>, tensor<3xi32>
}

// CHECK:        %[[CONVERTED:.+]] = builtin.unrealized_conversion_cast %[[ARG0]] : tensor<2000xui32> to tensor<2000xi32>
// CHECK:        %[[D2:.+]] = tensor.empty() : tensor<3xi32>
// CHECK:        %[[D3:.+]] = tensor.empty() : tensor<3xi32>
// CHECK-DAG:    %[[CNEG:.+]] = arith.constant -2147483648 : i32
// CHECK-DAG:    %[[CPOS:.+]] = arith.constant 2147483647 : i32
// CHECK-DAG:    %[[D4:.+]] = linalg.fill ins(%[[CNEG]] : i32) outs(%[[D2]]
// CHECK-DAG:    %[[D5:.+]] = linalg.fill ins(%[[CPOS]] : i32) outs(%[[D3]]
// CHECK:        %[[D6:.+]]:2 = iree_linalg_ext.topk
// CHECK-SAME:     dimension(0)
// CHECK-SAME:     ins(%[[CONVERTED]]
// CHECK-SAME:     outs(%[[D4]], %[[D5]]
// CHECK:        ^bb0(%[[ARG1:.+]]: i32, %[[ARG2:.+]]: i32)
// CHECK:        %[[D7:.+]] = arith.cmpi sge, %[[ARG1]], %[[ARG2]] : i32
// CHECK:        iree_linalg_ext.yield %[[D7]] : i1
// CHECK:        %[[CONVERTED_OUT:.+]] = builtin.unrealized_conversion_cast %[[D6]]#0 : tensor<3xi32> to tensor<3xui32>
// CHECK:        return %[[CONVERTED_OUT]], %[[D6]]#1

// -----

// CHECK:       func.func @chlo_top_k_float
// CHECK-SAME:   %[[ARG0:[a-zA-Z0-9]+]]
func.func @chlo_top_k_float(%arg : tensor<16x16xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>) {
  %1:2 = chlo.top_k(%arg, k=8) : tensor<16x16xf32> -> (tensor<16x8xf32>, tensor<16x8xi32>)
  return %1#0, %1#1 : tensor<16x8xf32>, tensor<16x8xi32>
}

// CHECK:        %[[D2:.+]] = tensor.empty() : tensor<16x8xf32>
// CHECK:        %[[D3:.+]] = tensor.empty() : tensor<16x8xi32>
// CHECK-DAG:    %[[CNEG:.+]] = arith.constant 0xFF800000 : f32
// CHECK-DAG:    %[[CPOS:.+]] = arith.constant 2147483647 : i32
// CHECK-DAG:    %[[D4:.+]] = linalg.fill ins(%[[CNEG]] : f32) outs(%[[D2]]
// CHECK-DAG:    %[[D5:.+]] = linalg.fill ins(%[[CPOS]] : i32) outs(%[[D3]]
// CHECK:        %[[D6:.+]]:2 = iree_linalg_ext.topk
// CHECK-SAME:     dimension(1)
// CHECK-SAME:     ins(%[[ARG0]]
// CHECK-SAME:     outs(%[[D4]], %[[D5]]
// CHECK:        ^bb0(%[[ARG1:.+]]: f32, %[[ARG2:.+]]: f32)
// CHECK:        %[[D7:.+]] = arith.cmpf ogt, %[[ARG1]], %[[ARG2]] : f32
// CHECK:        iree_linalg_ext.yield %[[D7]] : i1
// CHECK:        return %[[D6]]#0, %[[D6]]#1

// -----

// CHECK-LABEL: @prefix
// CHECK-SAME: %[[ARG0:.+]]: tensor<7x5xi32>
func.func @prefix(%arg0: tensor<7x5xi32>) -> tensor<7x5xi32> {
  %arg1 = stablehlo.constant dense<0> : tensor<i32>
  %reduce = "stablehlo.reduce_window"(%arg0, %arg1) ({
    ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %787 = "stablehlo.add"(%arg2, %arg3) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%787) : (tensor<i32>) -> ()
  }) {base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [4, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 5>, window_strides = array<i64: 1, 1>} : (tensor<7x5xi32>, tensor<i32>) -> tensor<7x5xi32>
  return %reduce : tensor<7x5xi32>
}
// CHECK:       %[[OUT0:.+]] = tensor.empty() : tensor<7x5xi32>
// CHECK:       %[[OUT1:.+]] = tensor.empty() : tensor<7xi32>
// CHECK:       %[[FILL:.+]] = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel"]} ins(%{{.+}} : tensor<i32>) outs(%[[OUT1]] : tensor<7xi32>)
// CHECK:       ^bb0(%[[IN:.+]]: i32, %[[OUT:.+]]: i32):
// CHECK:         linalg.yield %[[IN]]
// CHECK:       %[[SCAN:.+]]:2 = iree_linalg_ext.scan dimension(1) inclusive(true) ins(%[[ARG0]] : tensor<7x5xi32>) outs(%[[OUT0]], %[[FILL]] : tensor<7x5xi32>, tensor<7xi32>)
// CHECK:       ^bb0(%[[ARG2:.+]]: i32, %[[ARG3:.+]]: i32):
// CHECK:         %[[ADD:.+]] = arith.addi %[[ARG2]], %[[ARG3]] : i32
// CHECK:         iree_linalg_ext.yield %[[ADD]]
// CHECK:       } -> tensor<7x5xi32>, tensor<7xi32>
// CHECK:       return %[[SCAN]]#0 : tensor<7x5xi32>

// -----

// A dynamic dimension other than the scanned one sizes the scan output.
// CHECK-LABEL: @prefix_dynamic_rows
// CHECK-SAME: %[[ARG0:.+]]: tensor<?x5xi32>
func.func @prefix_dynamic_rows(%arg0: tensor<?x5xi32>) -> tensor<?x5xi32> {
  %arg1 = stablehlo.constant dense<0> : tensor<i32>
  %reduce = "stablehlo.reduce_window"(%arg0, %arg1) ({
    ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %787 = "stablehlo.add"(%arg2, %arg3) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%787) : (tensor<i32>) -> ()
  }) {base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [4, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 5>, window_strides = array<i64: 1, 1>} : (tensor<?x5xi32>, tensor<i32>) -> tensor<?x5xi32>
  return %reduce : tensor<?x5xi32>
}
// CHECK:       %[[ROWS:.+]] = tensor.dim %[[ARG0]], %{{.+}} : tensor<?x5xi32>
// CHECK:       %[[ACC_ROWS:.+]] = tensor.dim %[[ARG0]], %{{.+}} : tensor<?x5xi32>
// CHECK:       %[[OUT0:.+]] = tensor.empty(%[[ROWS]]) : tensor<?x5xi32>
// CHECK:       %[[OUT1:.+]] = tensor.empty(%[[ACC_ROWS]]) : tensor<?xi32>
// CHECK:       iree_linalg_ext.scan dimension(1) inclusive(true) ins(%[[ARG0]] : tensor<?x5xi32>) outs(%[[OUT0]], %{{.+}} : tensor<?x5xi32>, tensor<?xi32>)

// -----

// A scan never combines the init, so one the reducer does not ignore keeps
// the window.
// CHECK-LABEL: @prefix_non_identity_init
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
func.func @prefix_non_identity_init(%arg0: tensor<7x5xi32>) -> tensor<7x5xi32> {
  %arg1 = stablehlo.constant dense<1> : tensor<i32>
  %reduce = "stablehlo.reduce_window"(%arg0, %arg1) ({
    ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %787 = "stablehlo.add"(%arg2, %arg3) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%787) : (tensor<i32>) -> ()
  }) {base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [4, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 5>, window_strides = array<i64: 1, 1>} : (tensor<7x5xi32>, tensor<i32>) -> tensor<7x5xi32>
  return %reduce : tensor<7x5xi32>
}

// -----

// CHECK-LABEL: @suffix
// CHECK-SAME: %[[ARG0:.+]]: tensor<7x5xi32>
func.func @suffix(%arg0: tensor<7x5xi32>) -> tensor<7x5xi32> {
  %arg1 = stablehlo.constant dense<0> : tensor<i32>
  %reduce = "stablehlo.reduce_window"(%arg0, %arg1) ({
    ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
    %787 = "stablehlo.add"(%arg2, %arg3) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%787) : (tensor<i32>) -> ()
  }) {base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [0, 4]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 5>, window_strides = array<i64: 1, 1>} : (tensor<7x5xi32>, tensor<i32>) -> tensor<7x5xi32>
  return %reduce : tensor<7x5xi32>
}
// CHECK:       %[[OUT0:.+]] = tensor.empty() : tensor<7x5xi32>
// CHECK:       %[[OUT1:.+]] = tensor.empty() : tensor<7xi32>
// CHECK:       %[[FILL:.+]] = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel"]} ins(%{{.+}} : tensor<i32>) outs(%[[OUT1]] : tensor<7xi32>)
// CHECK:       ^bb0(%[[IN:.+]]: i32, %[[OUT:.+]]: i32):
// CHECK:         linalg.yield %[[IN]]
// CHECK:       %[[REV_IN_INIT:.+]] = tensor.empty() : tensor<7x5xi32>
// CHECK:       %[[REV_IN:.+]] = linalg.generic {{.*}} outs(%[[REV_IN_INIT]] : tensor<7x5xi32>) {
// CHECK:         tensor.extract
// CHECK:         linalg.yield
// CHECK:       } -> tensor<7x5xi32>
// CHECK:       %[[SCAN:.+]]:2 = iree_linalg_ext.scan dimension(1) inclusive(true) ins(%[[REV_IN]] : tensor<7x5xi32>) outs(%[[OUT0]], %[[FILL]] : tensor<7x5xi32>, tensor<7xi32>)
// CHECK:       ^bb0(%[[ARG2:.+]]: i32, %[[ARG3:.+]]: i32):
// CHECK:         %[[ADD:.+]] = arith.addi %[[ARG2]], %[[ARG3]] : i32
// CHECK:         iree_linalg_ext.yield %[[ADD]]
// CHECK:       } -> tensor<7x5xi32>, tensor<7xi32>
// CHECK:       %[[REV_OUT_INIT:.+]] = tensor.empty() : tensor<7x5xi32>
// CHECK:       %[[REV_OUT:.+]] = linalg.generic {{.*}} outs(%[[REV_OUT_INIT]] : tensor<7x5xi32>) {
// CHECK:         tensor.extract
// CHECK:         linalg.yield
// CHECK:       } -> tensor<7x5xi32>
// CHECK:       return %[[REV_OUT]] : tensor<7x5xi32>

// -----

// Padding on the opposite edge changes the output extent and must keep
// the general window reduction.
// CHECK-LABEL: func.func @negative_scan_prefix_high_padding(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_prefix_high_padding(%input: tensor<5xi32>) -> tensor<6xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[4, 1]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<i32>) -> tensor<6xi32>
  return %result : tensor<6xi32>
}

// -----

// Padding on the opposite edge changes the output extent and must keep
// the general window reduction.
// CHECK-LABEL: func.func @negative_scan_prefix_high_crop(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_prefix_high_crop(%input: tensor<5xi32>) -> tensor<4xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[4, -1]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<i32>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// -----

// Padding on the opposite edge changes the output extent and must keep
// the general window reduction.
// CHECK-LABEL: func.func @negative_scan_suffix_low_padding(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_suffix_low_padding(%input: tensor<5xi32>) -> tensor<6xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[1, 4]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<i32>) -> tensor<6xi32>
  return %result : tensor<6xi32>
}

// -----

// Padding on the opposite edge changes the output extent and must keep
// the general window reduction.
// CHECK-LABEL: func.func @negative_scan_suffix_low_crop(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_suffix_low_crop(%input: tensor<5xi32>) -> tensor<4xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[-1, 4]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<i32>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// -----

// A shape-preserving scan still returns the declared tensor type.
// CHECK-LABEL: func.func @prefix_relaxed_result(
// CHECK: %[[SCAN:.+]]:2 = iree_linalg_ext.scan
// CHECK: %[[CAST:.+]] = tensor.cast %[[SCAN]]#0 : tensor<5xi32> to tensor<?xi32>
// CHECK: return %[[CAST]] : tensor<?xi32>
func.func @prefix_relaxed_result(%input: tensor<5xi32>) -> tensor<?xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[4, 0]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<i32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}

// -----

// A shape-preserving scan still returns the declared tensor type.
// CHECK-LABEL: func.func @suffix_relaxed_result(
// CHECK: %[[SCAN:.+]]:2 = iree_linalg_ext.scan
// CHECK: %[[REVERSED:.+]] = linalg.generic
// CHECK: tensor.extract %[[SCAN]]#0
// CHECK: %[[CAST:.+]] = tensor.cast %[[REVERSED]] : tensor<5xi32> to tensor<?xi32>
// CHECK: return %[[CAST]] : tensor<?xi32>
func.func @suffix_relaxed_result(%input: tensor<5xi32>) -> tensor<?xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[0, 4]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<i32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}

// -----

// The declared result may also refine a dynamic non-reduction dimension.
// CHECK-LABEL: func.func @prefix_refined_batch_result(
// CHECK: %[[SCAN:.+]]:2 = iree_linalg_ext.scan
// CHECK: %[[CAST:.+]] = tensor.cast %[[SCAN]]#0 : tensor<?x5xi32> to tensor<7x5xi32>
// CHECK: return %[[CAST]] : tensor<7x5xi32>
func.func @prefix_refined_batch_result(%input: tensor<?x5xi32>) -> tensor<7x5xi32> {
  %init = stablehlo.constant dense<0> : tensor<i32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 1, 5>, padding = dense<[[0, 0], [4, 0]]> : tensor<2x2xi64>} : (tensor<?x5xi32>, tensor<i32>) -> tensor<7x5xi32>
  return %result : tensor<7x5xi32>
}

// -----

// Scalar scan construction cannot represent this reducer/input type contract.
// Keep the window for the general lowering before mutating the reducer.
// CHECK-LABEL: func.func @negative_scan_promoted_input(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_promoted_input(%input: tensor<5xf16>) -> tensor<5xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[4, 0]]> : tensor<1x2xi64>} : (tensor<5xf16>, tensor<f32>) -> tensor<5xf32>
  return %result : tensor<5xf32>
}

// -----

// Scalar scan construction cannot represent this reducer/input type contract.
// Keep the window for the general lowering before mutating the reducer.
// CHECK-LABEL: func.func @negative_scan_promoted_init(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_promoted_init(%input: tensor<5xf32>) -> tensor<5xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<f16>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[4, 0]]> : tensor<1x2xi64>} : (tensor<5xf32>, tensor<f16>) -> tensor<5xf32>
  return %result : tensor<5xf32>
}

// -----

// Scalar scan construction cannot represent this reducer/input type contract.
// Keep the window for the general lowering before mutating the reducer.
// CHECK-LABEL: func.func @negative_scan_nonscalar_init(
// CHECK-NOT: iree_linalg_ext.scan
// CHECK: stablehlo.reduce_window
// CHECK-NOT: iree_linalg_ext.scan
func.func @negative_scan_nonscalar_init(%input: tensor<5xi32>) -> tensor<5xi32> {
  %init = stablehlo.constant dense<0> : tensor<5xi32>
  %result = "stablehlo.reduce_window"(%input, %init) ({
  ^bb0(%lhs: tensor<5xi32>, %rhs: tensor<5xi32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<5xi32>
    stablehlo.return %sum : tensor<5xi32>
  }) {window_dimensions = array<i64: 5>, padding = dense<[[4, 0]]> : tensor<1x2xi64>} : (tensor<5xi32>, tensor<5xi32>) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// -----

// CHECK-LABEL: func.func @scatter_rank_zero_indices
func.func @scatter_rank_zero_indices(%input: tensor<4xi32>,
    %index: tensor<i64>, %update: tensor<i32>) -> tensor<4xi32> {
  %result = "stablehlo.scatter"(%input, %index, %update) ({
  ^bb0(%current: tensor<i32>, %new: tensor<i32>):
    "stablehlo.return"(%new) : (tensor<i32>) -> ()
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0], scatter_dims_to_operand_dims = [0],
      index_vector_dim = 0>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<4xi32>, tensor<i64>, tensor<i32>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK: iree_linalg_ext.yield

// -----

// CHECK-LABEL: func.func @scatter_zero_index_depth
func.func @scatter_zero_index_depth(%input: tensor<i32>,
    %indices: tensor<0xi64>, %update: tensor<i32>) -> tensor<i32> {
  %result = "stablehlo.scatter"(%input, %indices, %update) ({
  ^bb0(%current: tensor<i32>, %new: tensor<i32>):
    %sum = stablehlo.add %current, %new : tensor<i32>
    "stablehlo.return"(%sum) : (tensor<i32>) -> ()
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<index_vector_dim = 0>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<i32>, tensor<0xi64>, tensor<i32>) -> tensor<i32>
  return %result : tensor<i32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK: arith.addi
// CHECK: iree_linalg_ext.yield

// -----

// CHECK-LABEL: func.func @scatter_coupled_current
func.func @scatter_coupled_current(%input0: tensor<?xi32>,
    %input1: tensor<?xi32>, %indices: tensor<?x1xi64>,
    %updates0: tensor<?xi32>, %updates1: tensor<?xi32>)
    -> (tensor<?xi32>, tensor<?xi32>) {
  %result:2 = "stablehlo.scatter"(
      %input0, %input1, %indices, %updates0, %updates1) ({
  ^bb0(%current0: tensor<i32>, %current1: tensor<i32>,
       %update0: tensor<i32>, %update1: tensor<i32>):
    %sum = stablehlo.add %current0, %current1 : tensor<i32>
    %next0 = stablehlo.add %sum, %update0 : tensor<i32>
    %next1 = stablehlo.add %sum, %update1 : tensor<i32>
    "stablehlo.return"(%next0, %next1) : (tensor<i32>, tensor<i32>) -> ()
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0],
        scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<?xi32>, tensor<?xi32>, tensor<?x1xi64>, tensor<?xi32>,
       tensor<?xi32>) -> (tensor<?xi32>, tensor<?xi32>)
  return %result#0, %result#1 : tensor<?xi32>, tensor<?xi32>
}
// CHECK: iree_linalg_ext.general_scatter
// CHECK: ^bb0(%[[CURRENT0:[a-zA-Z0-9]+]]: i32, %[[CURRENT1:[a-zA-Z0-9]+]]: i32, %[[UPDATE0:[a-zA-Z0-9]+]]: i32, %[[UPDATE1:[a-zA-Z0-9]+]]: i32):
// CHECK: %[[SUM:.*]] = arith.addi %[[CURRENT0]], %[[CURRENT1]] : i32
// CHECK: %[[NEXT0:.*]] = arith.addi %[[SUM]], %[[UPDATE0]] : i32
// CHECK: %[[NEXT1:.*]] = arith.addi %[[SUM]], %[[UPDATE1]] : i32
// CHECK: iree_linalg_ext.yield %[[NEXT0]], %[[NEXT1]]

// -----

// Batching dims keep every dim of the rank-3 operands.
// CHECK-LABEL: func.func @scatter_batching_rank3
// CHECK: iree_linalg_ext.general_scatter <update_window_dims = [2], inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>
// CHECK-SAME: ins(%{{.+}} : tensor<2x4x3xi32>) indices(%{{.+}} : tensor<2x4x1xi64>) outs(%{{.+}} : tensor<2x5x3xi32>)
// CHECK: arith.addi
func.func @scatter_batching_rank3(%input: tensor<2x5x3xi32>, %indices: tensor<2x4x1xi64>, %updates: tensor<2x4x3xi32>) -> tensor<2x5x3xi32> {
  %result = "stablehlo.scatter"(%input, %indices, %updates) ({
  ^bb0(%current: tensor<i32>, %update: tensor<i32>):
    %sum = stablehlo.add %current, %update : tensor<i32>
    "stablehlo.return"(%sum) : (tensor<i32>) -> ()
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2],
        inserted_window_dims = [1], input_batching_dims = [0],
        scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1],
        index_vector_dim = 2>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<2x5x3xi32>, tensor<2x4x1xi64>, tensor<2x4x3xi32>) -> tensor<2x5x3xi32>
  return %result : tensor<2x5x3xi32>
}

// -----

// A runtime window extent selects the whole-window scatter when it matches the
// operand and the general lowering otherwise.
// CHECK-LABEL: func.func @scatter_dynamic_window
// CHECK-SAME:    %[[INPUT:[a-zA-Z0-9]+]]: tensor<?x?x7xf32>
// CHECK-SAME:    %[[UPDATES:[a-zA-Z0-9]+]]: tensor<?x?x7xf32>
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:     %[[OPERAND_DIM:.+]] = tensor.dim %[[INPUT]], %[[C1]]
// CHECK-DAG:     %[[UPDATE_DIM:.+]] = tensor.dim %[[UPDATES]], %[[C1]]
// CHECK:         %[[WHOLE:.+]] = arith.cmpi eq, %[[UPDATE_DIM]], %[[OPERAND_DIM]]
// CHECK:         %[[RESULT:.+]] = scf.if %[[WHOLE]] -> (tensor<?x?x7xf32>)
// CHECK:           %[[SCATTER:.+]] = iree_linalg_ext.scatter
// CHECK-SAME:        ins(%[[UPDATES]], %{{.+}} : tensor<?x?x7xf32>, tensor<?x1xi32>)
// CHECK:           scf.yield %[[SCATTER]]
// CHECK:         } else {
// CHECK:           %[[GENERAL:.+]] = iree_linalg_ext.general_scatter
// CHECK:           scf.yield %[[GENERAL]]
// CHECK:         return %[[RESULT]]
func.func @scatter_dynamic_window(%input: tensor<?x?x7xf32>, %indices: tensor<?x1xi32>, %updates: tensor<?x?x7xf32>) -> tensor<?x?x7xf32> {
  %0 = "stablehlo.scatter"(%input, %indices, %updates) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<?x?x7xf32>, tensor<?x1xi32>, tensor<?x?x7xf32>) -> tensor<?x?x7xf32>
  return %0 : tensor<?x?x7xf32>
}

// -----

// CHECK-LABEL: func.func @select_and_scatter_overlap(
// CHECK: linalg.fill
// CHECK: iree_linalg_ext.general_select_and_scatter
// CHECK-SAME: window_dimensions = [3]
// CHECK-SAME: padding_low = [1]
// CHECK-SAME: stream.affinity = #hal.device.affinity<@device>
// CHECK: arith.cmpf oge
// CHECK: iree_linalg_ext.yield
// CHECK: arith.addf
// CHECK: iree_linalg_ext.yield
func.func @select_and_scatter_overlap(%operand: tensor<?xf32>, %source: tensor<?xf32>, %init: tensor<f32>) -> tensor<?xf32> {
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
  }, {
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {stream.affinity = #hal.device.affinity<@device>, window_dimensions = array<i64: 3>, window_strides = array<i64: 1>, padding = dense<[[1, 1]]> : tensor<1x2xi64>} : (tensor<?xf32>, tensor<?xf32>, tensor<f32>) -> tensor<?xf32>
  return %result : tensor<?xf32>
}

// -----

// Window extents read from the operand itself are equal without a runtime
// check.
// CHECK-LABEL: func.func @scatter_dynamic_window_proven
// CHECK-NOT:     scf.if
// CHECK-NOT:     iree_linalg_ext.general_scatter
// CHECK:         iree_linalg_ext.scatter
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<?x?xf32>, tensor<?x1xi32>)
func.func @scatter_dynamic_window_proven(%input: tensor<?x?xf32>, %indices: tensor<?x1xi32>) -> tensor<?x?xf32> {
  %0 = "stablehlo.scatter"(%input, %indices, %input) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      stablehlo.return %arg1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
    indices_are_sorted = false, unique_indices = false
  } : (tensor<?x?xf32>, tensor<?x1xi32>, tensor<?x?xf32>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

// NHWC with a non-square window and per-dim strides and padding.
// CHECK-LABEL: func.func @select_and_scatter_nhwc(
// CHECK: linalg.fill
// CHECK: iree_linalg_ext.general_select_and_scatter <window_dimensions = [1, 3, 2, 1], window_strides = [1, 2, 1, 1], padding_low = [0, 1, 0, 0], padding_high = [0, 0, 0, 0]>
// CHECK-SAME: ins(%{{.+}}, %{{.+}} : tensor<2x9x7x3xf32>, tensor<2x4x6x3xf32>)
// CHECK: arith.cmpf oge
// CHECK: arith.addf
// CHECK: -> tensor<2x9x7x3xf32>
func.func @select_and_scatter_nhwc(%operand: tensor<2x9x7x3xf32>, %source: tensor<2x4x6x3xf32>, %init: tensor<f32>) -> tensor<2x9x7x3xf32> {
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
  }, {
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: 1, 3, 2, 1>, window_strides = array<i64: 1, 2, 1, 1>, padding = dense<[[0, 0], [1, 0], [0, 0], [0, 0]]> : tensor<4x2xi64>} : (tensor<2x9x7x3xf32>, tensor<2x4x6x3xf32>, tensor<f32>) -> tensor<2x9x7x3xf32>
  return %result : tensor<2x9x7x3xf32>
}

// -----

// CHECK-LABEL: func.func @select_and_scatter_promoted(
// CHECK: linalg.generic
// CHECK: arith.extsi
// CHECK: arith.extsi
// CHECK: iree_linalg_ext.general_select_and_scatter
// CHECK: arith.cmpi sge
// CHECK: arith.addi
func.func @select_and_scatter_promoted(%operand: tensor<3xi8>, %source: tensor<2xi8>, %init: tensor<i8>) -> tensor<3xi32> {
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<i8>, %rhs: tensor<i8>):
      %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<i8>, tensor<i8>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
  }, {
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<i32>
      stablehlo.return %sum : tensor<i32>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<3xi8>, tensor<2xi8>, tensor<i8>) -> tensor<3xi32>
  return %result : tensor<3xi32>
}

// -----

// CHECK-LABEL: func.func @promoted_select_region
// CHECK: iree_linalg_ext.general_select_and_scatter
// CHECK: ^bb0(%[[A:.+]]: f16, %[[B:.+]]: f16):
// CHECK: arith.extf %[[A]] : f16 to f32
// CHECK: arith.extf %[[B]] : f16 to f32
// CHECK: arith.addf %{{.+}}, %{{.+}} : f32
func.func @promoted_select_region() {
  %operand = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf16>
  %source = util.unfoldable_constant dense<[5.0]> : tensor<1xf16>
  %init = stablehlo.constant dense<0.0> : tensor<f16>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %epsilon = stablehlo.constant dense<0.0001> : tensor<f32>
      %biased = stablehlo.add %a, %epsilon : tensor<f32>
      %keep = stablehlo.compare GT, %biased, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f16>, %b: tensor<f16>):
      %sum = stablehlo.add %a, %b : tensor<f16>
      stablehlo.return %sum : tensor<f16>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2xf16>, tensor<1xf16>, tensor<f16>) -> tensor<2xf16>
  return
}

// -----

// CHECK-LABEL: func.func @select_region_bf16_rounding
// CHECK: iree_linalg_ext.general_select_and_scatter
// CHECK: arith.extf %{{.+}} : f16 to f32
// CHECK: arith.truncf %{{.+}} : f32 to bf16
// CHECK: arith.addf %{{.+}}, %{{.+}} : bf16
func.func @select_region_bf16_rounding() {
  %operand = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf16>
  %source = util.unfoldable_constant dense<[5.0]> : tensor<1xf16>
  %init = stablehlo.constant dense<0.0> : tensor<f16>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %epsilon = stablehlo.constant dense<0.001> : tensor<bf16>
      %biased = stablehlo.add %a, %epsilon : tensor<bf16>
      %keep = stablehlo.compare GT, %biased, %b : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f16>, %b: tensor<f16>):
      %sum = stablehlo.add %a, %b : tensor<f16>
      stablehlo.return %sum : tensor<f16>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2xf16>, tensor<1xf16>, tensor<f16>) -> tensor<2xf16>
  return
}

// -----

// Negative dimensions are normalized against the input rank.
// CHECK-LABEL: func.func @sort_negative_axis
func.func @sort_negative_axis(%input: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %sorted = "stablehlo.sort"(%input) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %less = stablehlo.compare LT, %lhs, %rhs, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
  }) {dimension = -1 : i64, is_stable = false} : (tensor<2x3xi32>) -> tensor<2x3xi32>
  return %sorted : tensor<2x3xi32>
}
// CHECK: iree_linalg_ext.sort dimension(1)

// -----

// CHECK-LABEL: func.func @fft_uses_operand_length
// CHECK-NOT: stablehlo.fft
// CHECK: arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK: arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<1xf32>, tensor<1xf32>)
// CHECK: arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK: arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK-NOT: iree_linalg_ext.fft
// CHECK-NOT: stablehlo.fft
func.func @fft_uses_operand_length(%input: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %result = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %result : tensor<4xcomplex<f32>>
}

// -----

// CHECK-LABEL: func.func @ifft_uses_operand_length
// CHECK-NOT: stablehlo.fft
// CHECK: arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK: arith.constant dense<{{.+}}> : tensor<1xf32>
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<1xf32>, tensor<1xf32>)
// CHECK: arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK: arith.constant dense<{{.+}}> : tensor<2xf32>
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK-NOT: iree_linalg_ext.fft
// CHECK-NOT: stablehlo.fft
func.func @ifft_uses_operand_length(%input: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %result = "stablehlo.fft"(%input) {
    fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type IFFT>
  } : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %result : tensor<4xcomplex<f32>>
}

// -----

// Two axes: the innermost transform runs first, then the next axis moves
// innermost for its transform and back.
// CHECK-LABEL: func.func @fft_two_axes
// CHECK-NOT: stablehlo.fft
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<4xf32>, tensor<4xf32>)
// CHECK: linalg.transpose ins({{.*}} : tensor<3x4x8xcomplex<f32>>) outs({{.*}} : tensor<3x8x4xcomplex<f32>>) permutation = [0, 2, 1]
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK-NOT: iree_linalg_ext.fft
// CHECK: linalg.transpose ins({{.*}} : tensor<3x8x4xf32>) outs({{.*}} : tensor<3x4x8xf32>) permutation = [0, 2, 1]
// CHECK: stablehlo.complex {{.*}} : tensor<3x4x8xcomplex<f32>>
func.func @fft_two_axes(%input: tensor<3x4x8xcomplex<f32>>) -> tensor<3x4x8xcomplex<f32>> {
  %result = "stablehlo.fft"(%input) {
    fft_length = array<i64: 4, 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<3x4x8xcomplex<f32>>) -> tensor<3x4x8xcomplex<f32>>
  return %result : tensor<3x4x8xcomplex<f32>>
}

// -----

// RFFT: the real transform on the last axis, then a complex one on the other.
// CHECK-LABEL: func.func @rfft_two_axes
// CHECK-NOT: stablehlo.fft
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<4xf32>, tensor<4xf32>)
// CHECK: tensor.extract_slice {{.*}} : tensor<3x4x8xf32> to tensor<3x4x5xf32>
// CHECK: linalg.transpose ins({{.*}} : tensor<3x4x5xcomplex<f32>>) outs({{.*}} : tensor<3x5x4xcomplex<f32>>) permutation = [0, 2, 1]
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK-NOT: iree_linalg_ext.fft
// CHECK: stablehlo.complex {{.*}} : tensor<3x4x5xcomplex<f32>>
func.func @rfft_two_axes(%input: tensor<3x4x8xf32>) -> tensor<3x4x5xcomplex<f32>> {
  %result = "stablehlo.fft"(%input) {
    fft_length = array<i64: 4, 8>, fft_type = #stablehlo<fft_type RFFT>
  } : (tensor<3x4x8xf32>) -> tensor<3x4x5xcomplex<f32>>
  return %result : tensor<3x4x5xcomplex<f32>>
}

// -----

// IRFFT: the complex inverse on the other axis first, the real one last.
// CHECK-LABEL: func.func @irfft_two_axes
// CHECK-NOT: stablehlo.fft
// CHECK: linalg.transpose ins({{.*}} : tensor<3x4x5xcomplex<f32>>) outs({{.*}} : tensor<3x5x4xcomplex<f32>>) permutation = [0, 2, 1]
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<4xf32>, tensor<4xf32>)
// CHECK-NOT: iree_linalg_ext.fft
// CHECK: return {{.*}} : tensor<3x4x8xf32>
func.func @irfft_two_axes(%input: tensor<3x4x5xcomplex<f32>>) -> tensor<3x4x8xf32> {
  %result = "stablehlo.fft"(%input) {
    fft_length = array<i64: 4, 8>, fft_type = #stablehlo<fft_type IRFFT>
  } : (tensor<3x4x5xcomplex<f32>>) -> tensor<3x4x8xf32>
  return %result : tensor<3x4x8xf32>
}

// -----

// A zero transform extent gives an empty result.
// CHECK-LABEL: func.func @fft_zero_extent(
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<3x0x8xcomplex<f32>>
//   CHECK-NOT:   iree_linalg_ext.fft
//       CHECK:   return %[[EMPTY]]
func.func @fft_zero_extent(%input: tensor<3x0x8xcomplex<f32>>) -> tensor<3x0x8xcomplex<f32>> {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 0, 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<3x0x8xcomplex<f32>>) -> tensor<3x0x8xcomplex<f32>>
  return %0 : tensor<3x0x8xcomplex<f32>>
}

// -----

// CHECK-LABEL: func.func @rfft_zero_extent(
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<5x4x0xcomplex<f32>>
//   CHECK-NOT:   iree_linalg_ext.fft
//       CHECK:   return %[[EMPTY]]
func.func @rfft_zero_extent(%input: tensor<5x4x0xf32>) -> tensor<5x4x0xcomplex<f32>> {
  %0 = "stablehlo.fft"(%input) {
    fft_length = array<i64: 4, 0>, fft_type = #stablehlo<fft_type RFFT>
  } : (tensor<5x4x0xf32>) -> tensor<5x4x0xcomplex<f32>>
  return %0 : tensor<5x4x0xcomplex<f32>>
}

// -----

// The number of axes is the only role of fft_length for complex FFTs.
// CHECK-LABEL: func.func @fft_ignores_non_power_of_two_request
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK-NOT: stablehlo.fft
func.func @fft_ignores_non_power_of_two_request(%input: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %result = stablehlo.fft %input, type = FFT, length = [3] : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %result : tensor<4xcomplex<f32>>
}

// -----

// Coefficients must have the component type used by the butterfly arithmetic.
// CHECK-LABEL: func.func @fft_f64_coefficients
// CHECK-NOT: f32
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<1xf64>, tensor<1xf64>)
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf64>, tensor<2xf64>)
// CHECK-NOT: f32
func.func @fft_f64_coefficients(%input: tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>> {
  %result = stablehlo.fft %input, type = FFT, length = [4] : (tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>>
  return %result : tensor<4xcomplex<f64>>
}

// -----

// An empty real inverse result needs no conjugate expansion of its input.
// CHECK-LABEL: func.func @irfft_zero_result
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<0xf32>
// CHECK-NOT: iree_linalg_ext.fft
// CHECK: return %[[EMPTY]]
func.func @irfft_zero_result(%input: tensor<1xcomplex<f32>>) -> tensor<0xf32> {
  %result = stablehlo.fft %input, type = IRFFT, length = [0] : (tensor<1xcomplex<f32>>) -> tensor<0xf32>
  return %result : tensor<0xf32>
}

// -----

// CHECK-LABEL: func.func @triangular_solve_left_no_transpose(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<3x4x4xf32>, %[[B:[a-zA-Z0-9_]+]]: tensor<3x4x6xf32>
//       CHECK:   %[[INIT:.+]] = tensor.empty() : tensor<3x4x6xf32>
//       CHECK:   %[[X:.+]] = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
//  CHECK-SAME:     ins(%[[A]], %[[B]] : tensor<3x4x4xf32>, tensor<3x4x6xf32>) outs(%[[INIT]] : tensor<3x4x6xf32>)
//       CHECK:   return %[[X]]
func.func @triangular_solve_left_no_transpose(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  %0 = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<3x4x4xf32>, tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// -----

// A result type more static than b is restored with a cast.
// CHECK-LABEL: func.func @triangular_solve_refined_result(
//       CHECK:   %[[X:.+]] = iree_linalg_ext.triangular_solve
//  CHECK-SAME:     -> tensor<?x4x6xf32>
//       CHECK:   %[[CAST:.+]] = tensor.cast %[[X]] : tensor<?x4x6xf32> to tensor<3x4x6xf32>
//       CHECK:   return %[[CAST]]
func.func @triangular_solve_refined_result(%a: tensor<?x4x4xf32>, %b: tensor<?x4x6xf32>) -> tensor<3x4x6xf32> {
  %0 = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose NO_TRANSPOSE>
  } : (tensor<?x4x4xf32>, tensor<?x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// -----

// CHECK-LABEL: func.func @triangular_solve_right_transpose(
//       CHECK:   iree_linalg_ext.triangular_solve left_side(false) lower(false) unit_diagonal(true) transpose_a(transpose)
func.func @triangular_solve_right_transpose(%a: tensor<3x4x4xf32>, %b: tensor<3x6x4xf32>) -> tensor<3x6x4xf32> {
  %0 = "stablehlo.triangular_solve"(%a, %b) {
    left_side = false, lower = false, unit_diagonal = true,
    transpose_a = #stablehlo<transpose TRANSPOSE>
  } : (tensor<3x4x4xf32>, tensor<3x6x4xf32>) -> tensor<3x6x4xf32>
  return %0 : tensor<3x6x4xf32>
}

// -----

// CHECK-LABEL: func.func @triangular_solve_adjoint_dynamic_batch(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<?x5x5xcomplex<f32>>, %[[B:[a-zA-Z0-9_]+]]: tensor<?x5x2xcomplex<f32>>
//       CHECK:   %[[N:.+]] = tensor.dim %[[B]], %{{.+}} : tensor<?x5x2xcomplex<f32>>
//       CHECK:   %[[INIT:.+]] = tensor.empty(%[[N]]) : tensor<?x5x2xcomplex<f32>>
//       CHECK:   iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(adjoint)
//  CHECK-SAME:     outs(%[[INIT]] : tensor<?x5x2xcomplex<f32>>)
func.func @triangular_solve_adjoint_dynamic_batch(%a: tensor<?x5x5xcomplex<f32>>, %b: tensor<?x5x2xcomplex<f32>>) -> tensor<?x5x2xcomplex<f32>> {
  %0 = "stablehlo.triangular_solve"(%a, %b) {
    left_side = true, lower = true, unit_diagonal = false,
    transpose_a = #stablehlo<transpose ADJOINT>
  } : (tensor<?x5x5xcomplex<f32>>, tensor<?x5x2xcomplex<f32>>) -> tensor<?x5x2xcomplex<f32>>
  return %0 : tensor<?x5x2xcomplex<f32>>
}

// -----

// CHECK-LABEL: func.func @cholesky_lower(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<3x5x5xf32>
//       CHECK:   %[[INIT:.+]] = tensor.empty() : tensor<3x5x5xf32>
//       CHECK:   %[[L:.+]] = iree_linalg_ext.cholesky lower(true) ins(%[[A]] : tensor<3x5x5xf32>) outs(%[[INIT]] : tensor<3x5x5xf32>)
//       CHECK:   return %[[L]]
func.func @cholesky_lower(%a: tensor<3x5x5xf32>) -> tensor<3x5x5xf32> {
  %0 = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x5x5xf32>) -> tensor<3x5x5xf32>
  return %0 : tensor<3x5x5xf32>
}

// -----

// CHECK-LABEL: func.func @cholesky_upper_dynamic_batch(
//  CHECK-SAME:   %[[A:[a-zA-Z0-9_]+]]: tensor<?x4x4xcomplex<f32>>
//       CHECK:   %[[N:.+]] = tensor.dim %[[A]], %{{.+}} : tensor<?x4x4xcomplex<f32>>
//       CHECK:   %[[INIT:.+]] = tensor.empty(%[[N]]) : tensor<?x4x4xcomplex<f32>>
//       CHECK:   iree_linalg_ext.cholesky lower(false) ins(%[[A]] : tensor<?x4x4xcomplex<f32>>) outs(%[[INIT]] : tensor<?x4x4xcomplex<f32>>)
func.func @cholesky_upper_dynamic_batch(%a: tensor<?x4x4xcomplex<f32>>) -> tensor<?x4x4xcomplex<f32>> {
  %0 = "stablehlo.cholesky"(%a) {lower = false} : (tensor<?x4x4xcomplex<f32>>) -> tensor<?x4x4xcomplex<f32>>
  return %0 : tensor<?x4x4xcomplex<f32>>
}

// -----

// CHECK-LABEL: func.func @cholesky_refined_result(
//       CHECK:   %[[L:.+]] = iree_linalg_ext.cholesky
//  CHECK-SAME:     -> tensor<?x4x4xf32>
//       CHECK:   %[[CAST:.+]] = tensor.cast %[[L]] : tensor<?x4x4xf32> to tensor<3x4x4xf32>
//       CHECK:   return %[[CAST]]
func.func @cholesky_refined_result(%a: tensor<?x4x4xf32>) -> tensor<3x4x4xf32> {
  %0 = "stablehlo.cholesky"(%a) {lower = true} : (tensor<?x4x4xf32>) -> tensor<3x4x4xf32>
  return %0 : tensor<3x4x4xf32>
}

// -----

// FFT transforms the operand extents; fft_length = [3, 8] does not count.
// CHECK-LABEL: func.func @fft_two_axes_uses_operand_extents
// CHECK-NOT: stablehlo.fft
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<4xf32>, tensor<4xf32>)
// CHECK: iree_linalg_ext.fft ins({{.*}} : index, tensor<2xf32>, tensor<2xf32>)
// CHECK-NOT: iree_linalg_ext.fft
func.func @fft_two_axes_uses_operand_extents(%input: tensor<2x4x8xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>> {
  %result = "stablehlo.fft"(%input) {
    fft_length = array<i64: 3, 8>, fft_type = #stablehlo<fft_type FFT>
  } : (tensor<2x4x8xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>>
  return %result : tensor<2x4x8xcomplex<f32>>
}

// -----


// LinalgExt scatter writes whole windows, so a window narrower than the operand
// takes the general lowering.
// CHECK-LABEL: func.func @scatter_narrow_window
// CHECK-NOT:     iree_linalg_ext.scatter
// CHECK:         iree_linalg_ext.general_scatter
// CHECK-SAME:      update_window_dims = [1]
// CHECK-SAME:      ins(%{{.+}} : tensor<3x2xf32>)
func.func @scatter_narrow_window(%input: tensor<5x4xf32>, %indices: tensor<3x1xi32>, %updates: tensor<3x2xf32>) -> tensor<5x4xf32> {
  %0 = "stablehlo.scatter"(%input, %indices, %updates) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      stablehlo.return %arg1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
    indices_are_sorted = true, unique_indices = true
  } : (tensor<5x4xf32>, tensor<3x1xi32>, tensor<3x2xf32>) -> tensor<5x4xf32>
  return %0 : tensor<5x4xf32>
}
