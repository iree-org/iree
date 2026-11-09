// RUN: iree-opt --split-input-file --iree-stablehlo-to-iree-input %s | FileCheck %s

// CHECK:       func.func @concatenate
// CHECK-SAME:    %[[ARG0:[^:]+]]
// CHECK-SAME:    %[[ARG1:[^:]+]]
func.func @concatenate(%arg0: tensor<2x2xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x9xi32> {
  %cst = stablehlo.constant dense<514> : tensor<2x3xi32>
  %0 = "stablehlo.concatenate"(%arg0, %cst, %arg1) {dimension = 1} : (tensor<2x2xi32>, tensor<2x3xi32>, tensor<2x4xi32>) -> tensor<2x9xi32>
  return %0 : tensor<2x9xi32>
}
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[C5:.+]] = arith.constant 5 : index
// CHECK-DAG:     %[[CST:.+]] = arith.constant dense<514> : tensor<2x3xi32>
// CHECK:         %[[INIT:.+]] = tensor.empty() : tensor<2x9xi32>
// CHECK:         %[[T0:.+]] = tensor.insert_slice %[[ARG0]] into %[[INIT]][0, 0] [2, 2] [1, 1]
// CHECK:         %[[T1:.+]] = tensor.insert_slice %[[CST]] into %[[T0]][0, %[[C2]]] [2, 3] [1, 1]
// CHECK:         %[[T2:.+]] = tensor.insert_slice %[[ARG1]] into %[[T1]][0, %[[C5]]] [2, 4] [1, 1]
// CHECK:         return %[[T2]]

// -----

// CHECK: ml_program.global private mutable @variable(dense<0> : tensor<2xi32>) : tensor<2xi32>
ml_program.global private mutable @variable(dense<0> : tensor<2xui32>) : tensor<2xui32>
// CHECK: func.func @global_types() -> (tensor<2xi32> {iree.abi.encoding = tensor<2xui32>}
func.func @global_types() -> tensor<2xui32> {
  // CHECK-NEXT: %[[VALUE:.+]] = ml_program.global_load @variable : tensor<2xi32>
  %0 = ml_program.global_load @variable : tensor<2xui32>
  // CHECK: return %[[VALUE]] : tensor<2xi32>
  return %0 : tensor<2xui32>
}

// -----

// CHECK: func.func @optimization_barrier
// CHECK-SAME:    %[[ARG0:[^:]+]]
// CHECK-SAME:    %[[ARG1:[^:]+]]
func.func @optimization_barrier(%arg0: tensor<3x4xf32>, %arg1: tensor<4xi32>) -> (tensor<3x4xf32>, tensor<4xi32>) {
  %0, %1 = "stablehlo.optimization_barrier"(%arg0, %arg1) : (tensor<3x4xf32>, tensor<4xi32>) -> (tensor<3x4xf32>, tensor<4xi32>)
  return %0, %1 : tensor<3x4xf32>, tensor<4xi32>
}
// CHECK: %[[RESULT1:.+]] = util.optimization_barrier %[[ARG0]] : tensor<3x4xf32
// CHECK: %[[RESULT2:.+]] = util.optimization_barrier %[[ARG1]] : tensor<4xi32>
// CHECK: return %[[RESULT1]], %[[RESULT2]]

// -----

// CHECK: @unsigned_integer_input_output(%[[ARG0:.*]]: tensor<2x2xi32> {iree.abi.encoding = tensor<2x2xui32>}, %[[ARG1:.*]]: tensor<2x2xi32> {iree.abi.encoding = tensor<2x2xui32>}) -> (tensor<2x2xi32> {iree.abi.encoding = tensor<2x2xui32>})
func.func @unsigned_integer_input_output(%arg0: tensor<2x2xui32>, %arg1: tensor<2x2xui32>) -> tensor<2x2xui32> {
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x2xi32>
  // CHECK: %[[RESULT:.*]] = linalg.generic
  //  CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]] : tensor<2x2xi32>, tensor<2x2xi32>
  //  CHECK-SAME:       outs(%[[INIT]] : tensor<2x2xi32>)
  // CHECK: ^bb0(%[[IN0:.*]]: i32, %[[IN1:.*]]: i32, %out: i32):
  // CHECK: %[[ADD:.*]] = arith.addi %[[IN0]], %[[IN1]] : i32
  // CHECK: linalg.yield %[[ADD:.*]] : i32
  %0 = "stablehlo.add"(%arg0, %arg1) : (tensor<2x2xui32>, tensor<2x2xui32>) -> tensor<2x2xui32>
  // CHECK: return %[[RESULT]] : tensor<2x2xi32>
  return %0 : tensor<2x2xui32>
}

// -----

// CHECK: func.func @aliasing_output
// CHECK-SAME:    %[[ARG0:[^:]+]]: tensor<3x4xf32> {iree.abi.output = 1 : index}
// CHECK-SAME:    %[[ARG1:[^:]+]]: tensor<4xi32> {iree.abi.encoding = tensor<4xui32>}
func.func @aliasing_output(%arg0: tensor<3x4xf32> {tf.aliasing_output = 1 : i32}, %arg1: tensor<4xui32>) -> (tensor<4xui32>, tensor<3x4xf32>) {
  return %arg1, %arg0 : tensor<4xui32>, tensor<3x4xf32>
}

// -----

// Tests that frontend attributes are stripped from the module and functions.

// CHECK: module @jax_module
module @jax_module attributes {
  // CHECK-NOT: mhlo.num_partitions
  mhlo.num_partitions = 1 : i32,
  // CHECK-NOT: mhlo.num_replicas
  mhlo.num_replicas = 1 : i32
} {
  // CHECK: func.func public @main
  func.func public @main(
      // CHECK-NOT: jax.arg_info
      // CHECK-NOT: mhlo.sharding
      %arg0: tensor<5x6xcomplex<f32>> {jax.arg_info = "array", mhlo.sharding = "{replicated}"})
      // CHECK-NOT: jax.result_info
      -> (tensor<5x6xcomplex<f32>> {jax.result_info = ""}) {
    return %arg0 : tensor<5x6xcomplex<f32>>
  }
}

// -----

// CHECK-LABEL: @empty_zero_extent
func.func public @empty_zero_extent(%arg0: tensor<ui8>, %arg1: tensor<0x4xui32>) -> (tensor<0x4xui32>) {
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<0x4xi32>
  %0 = tensor.empty() : tensor<0x4xui32>
  // CHECK: return %[[EMPTY]]
  return %0 : tensor<0x4xui32>
}

// -----

// CHECK-LABEL: func.func @add_zero_ext
func.func @add_zero_ext(%arg0 : tensor<5x0xi32>, %arg1 : tensor<5x0xi32>) -> tensor<5x0xi32> {
  %0 = stablehlo.add %arg0, %arg1 : tensor<5x0xi32>
  func.return %0 : tensor<5x0xi32>
}
// CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<5x0xi32>
// CHECK:   return %[[EMPTY]]

// -----

// CHECK-LABEL: @convert_return
func.func @convert_return() -> tensor<i32> {
  // CHECK: %[[CST:.+]] = arith.constant dense<1>
  %cst = arith.constant dense<1> : tensor<i32>
  // CHECK: return %[[CST]]
  stablehlo.return %cst : tensor<i32>
}

// -----

// CHECK-LABEL: @while_unsigned
func.func @while_unsigned(%arg0: tensor<ui32>) -> tensor<ui32> {
  // CHECK: scf.while
  %0 = scf.while (%arg1 = %arg0) : (tensor<ui32>) -> tensor<ui32> {
    // CHECK: linalg.generic
    %1 = stablehlo.compare  LT, %arg1, %arg1 : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
    // CHECK: tensor.extract
    %extracted = tensor.extract %1[] : tensor<i1>
    // CHECK: scf.condition
    scf.condition(%extracted) %arg1 : tensor<ui32>
  } do {
  ^bb0(%arg1: tensor<ui32>):
    // CHECK: linalg.generic
    %1 = stablehlo.add %arg1, %arg1 : tensor<ui32>
    // CHECK: scf.yield
    scf.yield %1 : tensor<ui32>
  }
  return %0 : tensor<ui32>
}

// -----

// CHECK-LABEL: @select_conversion
func.func @select_conversion(%arg0: tensor<i1>, %arg1: tensor<?xui16>, %arg2: tensor<?xui16>) -> tensor<?xui16> {
  %extracted = tensor.extract %arg0[] : tensor<i1>
  // CHECK: arith.select
  %0 = arith.select %extracted, %arg1, %arg2 : tensor<?xui16>
  return %0 : tensor<?xui16>
}

// -----

// The verifier accepts a result refined differently from the operand. The
// elementwise op keeps the operand shape and casts to the declared result.
// CHECK-LABEL: func.func @reduce_precision_refined_result
// CHECK-SAME:    (%[[ARG:.+]]: tensor<?x?xf32>) -> tensor<4x?xf32>
// CHECK:         %[[EMPTY:.+]] = tensor.empty(%{{.+}}, %{{.+}}) : tensor<?x?xf32>
// CHECK:         %[[GENERIC:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[ARG]] : tensor<?x?xf32>) outs(%[[EMPTY]] : tensor<?x?xf32>)
// CHECK:         %[[CAST:.+]] = tensor.cast %[[GENERIC]] : tensor<?x?xf32> to tensor<4x?xf32>
// CHECK:         return %[[CAST]]
func.func @reduce_precision_refined_result(%arg0: tensor<?x?xf32>) -> tensor<4x?xf32> {
  %0 = stablehlo.reduce_precision %arg0, format = e5m10 : (tensor<?x?xf32>) -> tensor<4x?xf32>
  return %0 : tensor<4x?xf32>
}

// -----

// CHECK-LABEL: func.func @reduce_precision_dynamic
// CHECK:         %[[GENERIC:.+]] = linalg.generic
// CHECK:         } -> tensor<?xf32>
// CHECK-NOT:     tensor.cast
// CHECK:         return %[[GENERIC]]
func.func @reduce_precision_dynamic(%arg0: tensor<?xf32>) -> tensor<?xf32> {
  %0 = stablehlo.reduce_precision %arg0, format = e5m10 : (tensor<?xf32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @dot_bf16_accumulates_f32(
// CHECK-SAME: %[[LHS:[^:]+]]: tensor<2x3xbf16>, %[[RHS:[^:]+]]: tensor<3x4xbf16>
func.func @dot_bf16_accumulates_f32(%lhs: tensor<2x3xbf16>, %rhs: tensor<3x4xbf16>) -> tensor<2x4xbf16> {
  // CHECK: %[[DOT:.+]] = linalg.matmul ins(%[[LHS]], %[[RHS]] : tensor<2x3xbf16>, tensor<3x4xbf16>) outs({{.*}} : tensor<2x4xf32>) -> tensor<2x4xf32>
  // CHECK: arith.truncf {{.*}} : f32 to bf16
  %0 = stablehlo.dot %lhs, %rhs : (tensor<2x3xbf16>, tensor<3x4xbf16>) -> tensor<2x4xbf16>
  return %0 : tensor<2x4xbf16>
}

// -----

// CHECK-LABEL: func.func @dot_general_f16_accumulates_f32(
// CHECK-SAME: %[[LHS:[^:]+]]: tensor<?x3xf16>, %[[RHS:[^:]+]]: tensor<3x4xf16>
func.func @dot_general_f16_accumulates_f32(%lhs: tensor<?x3xf16>, %rhs: tensor<3x4xf16>) -> tensor<?x4xf16> {
  // CHECK: %[[DOT:.+]] = linalg.matmul ins(%[[LHS]], %[[RHS]] : tensor<?x3xf16>, tensor<3x4xf16>) outs({{.*}} : tensor<?x4xf32>) -> tensor<?x4xf32>
  // CHECK: arith.truncf {{.*}} : f32 to f16
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<?x3xf16>, tensor<3x4xf16>) -> tensor<?x4xf16>
  return %0 : tensor<?x4xf16>
}

// -----

// CHECK-LABEL: func.func @batched_dot_bf16_accumulates_f32(
// CHECK-SAME: %[[LHS:[^:]+]]: tensor<2x?x3xbf16>, %[[RHS:[^:]+]]: tensor<2x3x4xbf16>
func.func @batched_dot_bf16_accumulates_f32(%lhs: tensor<2x?x3xbf16>, %rhs: tensor<2x3x4xbf16>) -> tensor<2x?x4xbf16> {
  // CHECK: %[[DOT:.+]] = linalg.batch_matmul ins(%[[LHS]], %[[RHS]] : tensor<2x?x3xbf16>, tensor<2x3x4xbf16>) outs({{.*}} : tensor<2x?x4xf32>) -> tensor<2x?x4xf32>
  // CHECK: arith.truncf {{.*}} : f32 to bf16
  %0 = stablehlo.dot_general %lhs, %rhs, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x?x3xbf16>, tensor<2x3x4xbf16>) -> tensor<2x?x4xbf16>
  return %0 : tensor<2x?x4xbf16>
}

// -----

// Dynamic sizes concatenate by slices too: each operand lands at the sum of
// the sizes before it.
// CHECK-LABEL: func.func @concatenate_dynamic
// CHECK-SAME:    %[[ARG0:[^:]+]]: tensor<?x3x?xf32>
// CHECK-SAME:    %[[ARG1:[^:]+]]: tensor<?x3x5xf32>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[ROWS:.+]] = tensor.dim %[[ARG0]], %[[C0]]
// CHECK-DAG:     %[[COLS:.+]] = tensor.dim %[[ARG0]], %[[C2]]
// CHECK:         %[[TOTAL:.+]] = arith.addi %[[COLS]], %{{.+}} : index
// CHECK:         %[[INIT:.+]] = tensor.empty(%[[ROWS]], %[[TOTAL]]) : tensor<?x3x?xf32>
// CHECK:         %[[ROWS0:.+]] = tensor.dim %[[ARG0]], %[[C0]]
// CHECK:         %[[WIDTH:.+]] = tensor.dim %[[ARG0]], %[[C2]]
// CHECK:         %[[T0:.+]] = tensor.insert_slice %[[ARG0]] into %[[INIT]][0, 0, 0] [%[[ROWS0]], 3, %[[WIDTH]]] [1, 1, 1]
// CHECK:         %[[ROWS1:.+]] = tensor.dim %[[ARG1]], %[[C0]]
// CHECK:         %[[T1:.+]] = tensor.insert_slice %[[ARG1]] into %[[T0]][0, 0, %[[WIDTH]]] [%[[ROWS1]], 3, 5] [1, 1, 1]
// CHECK:         return %[[T1]]
func.func @concatenate_dynamic(%arg0: tensor<?x3x?xf32>, %arg1: tensor<?x3x5xf32>) -> tensor<?x3x?xf32> {
  %0 = "stablehlo.concatenate"(%arg0, %arg1) {dimension = 2} : (tensor<?x3x?xf32>, tensor<?x3x5xf32>) -> tensor<?x3x?xf32>
  return %0 : tensor<?x3x?xf32>
}

// -----

// Each operand is inserted with its own sizes: the static rows of the second
// operand stay static where the first operand's are dynamic.
// CHECK-LABEL: func.func @concatenate_mixed_static
// CHECK-SAME:    %[[ARG0:[^:]+]]: tensor<?x3x2xf32>
// CHECK-SAME:    %[[ARG1:[^:]+]]: tensor<4x3x5xf32>
// CHECK:         %[[ROWS:.+]] = tensor.dim %[[ARG0]], %{{.+}} : tensor<?x3x2xf32>
// CHECK:         %[[INIT:.+]] = tensor.empty(%[[ROWS]]) : tensor<?x3x7xf32>
// CHECK:         %[[T0:.+]] = tensor.insert_slice %[[ARG0]] into %[[INIT]][0, 0, 0] [%{{.+}}, 3, 2] [1, 1, 1]
// CHECK:         %[[T1:.+]] = tensor.insert_slice %[[ARG1]] into %[[T0]][0, 0, %{{.+}}] [4, 3, 5] [1, 1, 1] : tensor<4x3x5xf32> into tensor<?x3x7xf32>
// CHECK:         return %[[T1]]
func.func @concatenate_mixed_static(%arg0: tensor<?x3x2xf32>, %arg1: tensor<4x3x5xf32>) -> tensor<?x3x7xf32> {
  %0 = "stablehlo.concatenate"(%arg0, %arg1) {dimension = 2} : (tensor<?x3x2xf32>, tensor<4x3x5xf32>) -> tensor<?x3x7xf32>
  return %0 : tensor<?x3x7xf32>
}

// -----

// Dynamic output dimensions are carried to the F32 accumulator tensor.
// CHECK-LABEL: @dot_bf16_dynamic_f32_accumulation
// CHECK: %[[EMPTY:.+]] = tensor.empty(%{{.+}}, %{{.+}}) : tensor<?x?xf32>
// CHECK: %[[INIT:.+]] = linalg.fill ins(%{{.+}} : f32) outs(%[[EMPTY]] : tensor<?x?xf32>) -> tensor<?x?xf32>
// CHECK: linalg.matmul ins(%arg0, %arg1 : tensor<?x256xbf16>, tensor<256x?xbf16>) outs(%[[INIT]] : tensor<?x?xf32>) -> tensor<?x?xf32>
func.func @dot_bf16_dynamic_f32_accumulation(
    %lhs: tensor<?x256xbf16>, %rhs: tensor<256x?xbf16>)
    -> tensor<?x?xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      precision = [DEFAULT, DEFAULT],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
          accumulation_type = f32, lhs_component_count = 1,
          rhs_component_count = 1, num_primitive_operations = 1,
          allow_imprecise_accumulation = false>
      : (tensor<?x256xbf16>, tensor<256x?xbf16>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

// Generalized map construction handles a batch and two reordered contracting axes.
// CHECK-DAG: #[[$MULTI_LHS_MAP:map[0-9]*]] = affine_map<(d0, d1, d2, d3, d4) -> (d1, d0, d4, d3)>
// CHECK-DAG: #[[$MULTI_RHS_MAP:map[0-9]*]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d3, d4)>
// CHECK-DAG: #[[$MULTI_OUT_MAP:map[0-9]*]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-LABEL: @dot_f16_batched_multi_contract
// CHECK: linalg.generic {indexing_maps = [#[[$MULTI_LHS_MAP]], #[[$MULTI_RHS_MAP]], #[[$MULTI_OUT_MAP]]], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
// CHECK: tensor<7x2x4x5xf16>, tensor<2x6x5x4xf16>
// CHECK: tensor<2x7x6xf32>
func.func @dot_f16_batched_multi_contract(%lhs: tensor<7x2x4x5xf16>, %rhs: tensor<2x6x5x4xf16>) -> tensor<2x7x6xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs,
      batching_dims = [1] x [0], contracting_dims = [3, 2] x [2, 3],
      precision = [DEFAULT, DEFAULT],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
          accumulation_type = f32, lhs_component_count = 1,
          rhs_component_count = 1, num_primitive_operations = 1,
          allow_imprecise_accumulation = false>
      : (tensor<7x2x4x5xf16>, tensor<2x6x5x4xf16>) -> tensor<2x7x6xf32>
  return %0 : tensor<2x7x6xf32>
}

// -----

// No contracting dimensions means a fully parallel outer product.
// CHECK-LABEL: @dot_f16_outer
// CHECK: linalg.generic
// CHECK: tensor<2x3xf32>
func.func @dot_f16_outer(%lhs: tensor<2xf16>, %rhs: tensor<3xf16>) -> tensor<2x3xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [] x [],
      precision = [DEFAULT, DEFAULT],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
          accumulation_type = f32, lhs_component_count = 1,
          rhs_component_count = 1, num_primitive_operations = 1,
          allow_imprecise_accumulation = false>
      : (tensor<2xf16>, tensor<3xf16>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// -----

// The f32 accumulator preserves dynamic output extents.
// CHECK-LABEL: @dot_f16_dynamic
// CHECK: tensor.empty(%{{.+}}, %{{.+}}) : tensor<?x?xf32>
// CHECK: linalg.matmul ins(%arg0, %arg1 : tensor<?x3xf16>, tensor<3x?xf16>)
func.func @dot_f16_dynamic(%lhs: tensor<?x3xf16>, %rhs: tensor<3x?xf16>) -> tensor<?x?xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      precision = [DEFAULT, DEFAULT],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
          accumulation_type = f32, lhs_component_count = 1,
          rhs_component_count = 1, num_primitive_operations = 1,
          allow_imprecise_accumulation = false>
      : (tensor<?x3xf16>, tensor<3x?xf16>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

// HIGHEST keeps an F32 dot in F32: no operand or result conversion.
// CHECK-LABEL: @dot_f32_highest
// CHECK-NOT: arith.truncf
// CHECK: %[[ACCUM:.+]] = linalg.matmul ins(%arg0, %arg1 : tensor<3x7xf32>, tensor<7x5xf32>) outs(%{{.+}} : tensor<3x5xf32>) -> tensor<3x5xf32>
// CHECK-NOT: arith.truncf
// CHECK: return %[[ACCUM]] : tensor<3x5xf32>
func.func @dot_f32_highest(%lhs: tensor<3x7xf32>, %rhs: tensor<7x5xf32>)
    -> tensor<3x5xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      precision = [HIGHEST, HIGHEST]
      : (tensor<3x7xf32>, tensor<7x5xf32>) -> tensor<3x5xf32>
  return %0 : tensor<3x5xf32>
}

// -----

// A dynamic result takes its extent from the operand.
// CHECK-LABEL: @reduce_precision_dynamic
// CHECK: %[[EMPTY:.+]] = tensor.empty(%{{.+}}) : tensor<?x3xf32>
// CHECK: %[[RESULT:.+]] = linalg.generic
// CHECK-SAME: ins(%arg0 : tensor<?x3xf32>) outs(%[[EMPTY]] : tensor<?x3xf32>)
// CHECK: return %[[RESULT]] : tensor<?x3xf32>
func.func @reduce_precision_dynamic(%arg0: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %0 = stablehlo.reduce_precision %arg0, format = e8m7 : tensor<?x3xf32>
  return %0 : tensor<?x3xf32>
}

// -----

// Tokens become fences, which are themselves ABI types and need no encoding.
// CHECK-LABEL: func.func @token_after_all
// CHECK-SAME:    (%[[T0:.+]]: !hal.fence, %[[T1:.+]]: !hal.fence, %[[COUNT:.+]]: tensor<i32>) -> !hal.fence
// CHECK-NOT:   iree.abi.encoding
func.func @token_after_all(%t0: !stablehlo.token, %t1: !stablehlo.token, %count: tensor<i32>) -> !stablehlo.token {
  // CHECK: %[[NULL:.+]] = util.null : !hal.fence
  %created = stablehlo.create_token : !stablehlo.token
  // CHECK: %[[JOIN:.+]] = hal.fence.join at([%[[T0]], %[[T1]], %[[NULL]]]) flags("None") -> !hal.fence
  %joined = stablehlo.after_all %t0, %t1, %created : !stablehlo.token
  %empty = stablehlo.after_all : !stablehlo.token
  // CHECK: %[[LOOP:.+]]:2 = scf.while (%[[ARG0:.+]] = %[[JOIN]], %[[ARG1:.+]] = %{{.+}}) : (!hal.fence, i32) -> (!hal.fence, i32)
  %init = tensor.extract %count[] : tensor<i32>
  %loop:2 = scf.while (%token = %joined, %i = %init) : (!stablehlo.token, i32) -> (!stablehlo.token, i32) {
    %zero = arith.constant 0 : i32
    %continue = arith.cmpi sgt, %i, %zero : i32
    // CHECK: scf.condition(%{{.+}}) %{{.+}}, %{{.+}} : !hal.fence, i32
    scf.condition(%continue) %token, %i : !stablehlo.token, i32
  } do {
  ^bb0(%token: !stablehlo.token, %i: i32):
    %one = arith.constant 1 : i32
    %next = arith.subi %i, %one : i32
    // CHECK: hal.fence.join at([%{{.+}}, %[[NULL]]])
    %ordered = stablehlo.after_all %token, %empty : !stablehlo.token
    scf.yield %ordered, %next : !stablehlo.token, i32
  }
  // CHECK: %[[BARRIER:.+]] = util.optimization_barrier %[[LOOP]]#0 : !hal.fence
  %barrier = stablehlo.optimization_barrier %loop#0 : !stablehlo.token
  // CHECK: return %[[BARRIER]] : !hal.fence
  return %barrier : !stablehlo.token
}

// -----

// A widening convert after a single-use transpose lowers in place: the
// conversion does not reorder it ahead of the transpose.
// CHECK-LABEL: func.func @transpose_then_widen
//  CHECK-SAME:   %[[ARG0:.+]]: tensor<9x5xbf16>, %[[ARG1:.+]]: tensor<7x3xi8>
//   CHECK-NOT:   unrealized_conversion_cast
//       CHECK:   %[[T0:.+]] = linalg.generic {{.*}} ins(%[[ARG0]] : tensor<9x5xbf16>)
//       CHECK:   %[[W0:.+]] = linalg.generic {{.*}} ins(%[[T0]] : tensor<5x9xbf16>)
//       CHECK:     arith.extf {{.*}} : bf16 to f32
//       CHECK:   %[[T1:.+]] = linalg.generic {{.*}} ins(%[[ARG1]] : tensor<7x3xi8>)
//       CHECK:   %[[W1:.+]] = linalg.generic {{.*}} ins(%[[T1]] : tensor<3x7xi8>)
//       CHECK:     arith.extsi {{.*}} : i8 to i32
//       CHECK:   return %[[W0]], %[[W1]] : tensor<5x9xf32>, tensor<3x7xi32>
func.func @transpose_then_widen(%arg0: tensor<9x5xbf16>, %arg1: tensor<7x3xi8>) -> (tensor<5x9xf32>, tensor<3x7xi32>) {
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<9x5xbf16>) -> tensor<5x9xbf16>
  %1 = stablehlo.convert %0 : (tensor<5x9xbf16>) -> tensor<5x9xf32>
  %2 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<7x3xi8>) -> tensor<3x7xi8>
  %3 = stablehlo.convert %2 : (tensor<3x7xi8>) -> tensor<3x7xi32>
  return %1, %3 : tensor<5x9xf32>, tensor<3x7xi32>
}
