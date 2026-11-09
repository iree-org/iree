// RUN: iree-opt --split-input-file --iree-stablehlo-to-stablehlo-preprocessing %s | FileCheck %s --check-prefix=PREP
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-stablehlo-to-stablehlo-preprocessing,iree-stablehlo-to-stablehlo-preprocessing)' %s | FileCheck %s --check-prefix=PREP
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-stablehlo-to-stablehlo-preprocessing,func.func(chlo-legalize-to-stablehlo),iree-stablehlo-to-iree-input)' %s | FileCheck %s --check-prefix=LOWER

// PREP-LABEL: func.func @tf32_single(
// LOWER-LABEL: func.func @tf32_single(
// PREP: stablehlo.reduce_precision {{.+}}, format = e8m10
// PREP-COUNT-1: stablehlo.dot %
// PREP-NOT: algorithm
// LOWER-COUNT-1: linalg.matmul
// PREP: return
// LOWER-NOT: stablehlo.
// LOWER: return
func.func @tf32_single(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// -----

// PREP-LABEL: func.func @tf32_x3(
// LOWER-LABEL: func.func @tf32_x3(
// PREP: stablehlo.reduce_precision {{.+}}, format = e8m10
// PREP: stablehlo.bitcast_convert {{.+}} : (tensor<3x5xf32>) -> tensor<3x5xi32>
// PREP: stablehlo.and
// PREP: stablehlo.compare NE
// PREP-COUNT-3: stablehlo.dot %
// PREP-NOT: algorithm
// LOWER-COUNT-3: linalg.matmul
// PREP: return
// LOWER-NOT: stablehlo.
// LOWER: return
func.func @tf32_x3(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 3,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// -----

// PREP-LABEL: func.func @bf16_x6(
// LOWER-LABEL: func.func @bf16_x6(
// PREP: stablehlo.reduce_precision {{.+}}, format = e8m7
// PREP-COUNT-6: stablehlo.dot %
// PREP-NOT: algorithm
// LOWER-COUNT-6: linalg.matmul
// PREP: return
// LOWER-NOT: stablehlo.
// LOWER: return
func.func @bf16_x6(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 6,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// -----

// PREP-LABEL: func.func @bf16_x9(
// LOWER-LABEL: func.func @bf16_x9(
// PREP: stablehlo.reduce_precision {{.+}}, format = e8m7
// PREP-COUNT-9: stablehlo.dot %
// PREP-NOT: algorithm
// LOWER-COUNT-9: linalg.matmul
// PREP: return
// LOWER-NOT: stablehlo.
// LOWER: return
func.func @bf16_x9(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 9,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// -----

// PREP-LABEL: func.func @bf16_single(
// LOWER-LABEL: func.func @bf16_single(
// PREP: stablehlo.convert {{.+}} : (tensor<3x5xf32>) -> tensor<3x5xbf16>
// PREP: stablehlo.convert {{.+}} : (tensor<5x7xf32>) -> tensor<5x7xbf16>
// PREP: stablehlo.dot_general {{.+}}, algorithm = <
// LOWER: linalg.matmul ins({{.+}} : tensor<3x5xbf16>, tensor<5x7xbf16>) outs({{.+}} : tensor<3x7xf32>)
// PREP: return
// LOWER-NOT: stablehlo.
// LOWER: return
func.func @bf16_single(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// -----

// PREP-LABEL: func.func @f16_single(
// LOWER-LABEL: func.func @f16_single(
// PREP: stablehlo.convert {{.+}} : (tensor<3x5xf32>) -> tensor<3x5xf16>
// PREP: stablehlo.convert {{.+}} : (tensor<5x7xf32>) -> tensor<5x7xf16>
// PREP: stablehlo.dot_general {{.+}}, algorithm = <
// LOWER: linalg.matmul ins({{.+}} : tensor<3x5xf16>, tensor<5x7xf16>) outs({{.+}} : tensor<3x7xf32>)
// PREP: return
// LOWER-NOT: stablehlo.
// LOWER: return
func.func @f16_single(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// -----

// Dynamic batch sizes use the generic contraction with f32 block arguments.
// PREP-LABEL: func.func @bf16_dynamic_batch(
// PREP: stablehlo.dot_general {{.+}}, algorithm = <
// PREP: return
// LOWER-DAG: #[[$BATCH_LHS:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
// LOWER-DAG: #[[$BATCH_RHS:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
// LOWER-DAG: #[[$BATCH_OUT:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
// LOWER-LABEL: func.func @bf16_dynamic_batch(
// LOWER: tensor.empty({{.+}}) : tensor<?x3x7xf32>
// LOWER: linalg.generic {indexing_maps = [#[[$BATCH_LHS]], #[[$BATCH_RHS]], #[[$BATCH_OUT]]], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins({{.+}} : tensor<?x3x5xbf16>, tensor<?x5x7xbf16>) outs({{.+}} : tensor<?x3x7xf32>)
// LOWER: ^bb0({{.+}}: bf16, {{.+}}: bf16, {{.+}}: f32):
// LOWER: arith.extf {{.+}} : bf16 to f32
// LOWER: arith.extf {{.+}} : bf16 to f32
// LOWER: arith.mulf {{.+}} : f32
// LOWER: arith.addf {{.+}} : f32
// LOWER: return
func.func @bf16_dynamic_batch(%lhs: tensor<?x3x5xbf16>, %rhs: tensor<?x5x7xbf16>) -> tensor<?x3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, batching_dims = [0] x [0], contracting_dims = [2] x [1],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<?x3x5xbf16>, tensor<?x5x7xbf16>) -> tensor<?x3x7xf32>
  return %result : tensor<?x3x7xf32>
}

// -----

// The scalar result rounds once after the entire f32 reduction.
// PREP-LABEL: func.func @f16_scalar_result(
// PREP: stablehlo.dot_general {{.+}}, algorithm = <
// PREP: return
// LOWER-LABEL: func.func @f16_scalar_result(
// LOWER: %[[ACC:.+]] = linalg.generic
// LOWER: arith.addf {{.+}} : f32
// LOWER: %[[ROUNDED:.+]] = arith.truncf %[[ACC]] : tensor<f32> to tensor<f16>
// LOWER: return %[[ROUNDED]]
func.func @f16_scalar_result(%lhs: tensor<5xf16>, %rhs: tensor<5xf16>) -> tensor<f16> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [0] x [0],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<5xf16>, tensor<5xf16>) -> tensor<f16>
  return %result : tensor<f16>
}

// -----

// PREP-LABEL: func.func @bf16_narrow_result(
// PREP: stablehlo.dot_general {{.+}}, algorithm = <
// PREP: return
// LOWER-LABEL: func.func @bf16_narrow_result(
// LOWER: %[[ACC:.+]] = linalg.matmul {{.+}} outs({{.+}} : tensor<3x7xf32>)
// LOWER: %[[ROUNDED:.+]] = arith.truncf %[[ACC]] : tensor<3x7xf32> to tensor<3x7xbf16>
// LOWER: return %[[ROUNDED]]
func.func @bf16_narrow_result(%lhs: tensor<3x5xbf16>, %rhs: tensor<5x7xbf16>) -> tensor<3x7xbf16> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xbf16>, tensor<5x7xbf16>) -> tensor<3x7xbf16>
  return %result : tensor<3x7xbf16>
}

// -----

// Preserve the distinct FP8 input types and explicit F32 accumulation.
// PREP-LABEL: func.func @mixed_f8(
// PREP: stablehlo.dot_general {{.+}}, algorithm = <
// PREP: return
// LOWER-LABEL: func.func @mixed_f8(
// LOWER: linalg.matmul ins({{.+}} : tensor<2x3xf8E4M3FN>, tensor<3x4xf8E5M2>) outs({{.+}} : tensor<2x4xf32>)
// LOWER: return
func.func @mixed_f8(%lhs: tensor<2x3xf8E4M3FN>, %rhs: tensor<3x4xf8E5M2>) -> tensor<2x4xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E5M2,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = true>
      : (tensor<2x3xf8E4M3FN>, tensor<3x4xf8E5M2>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}

// -----

// BF16_X3 splits each f32 operand into two BF16-rounded components and sums
// c0*c1, c1*c0 and c0*c0 in that order. Cross products take the leading
// component with non-finite elements zeroed.
// LOWER-LABEL: func.func @dot_general_bf16_x3_algorithm
// LOWER-COUNT-3: linalg.matmul
// LOWER-NOT: stablehlo.
// LOWER: return
// PREP-LABEL: @dot_general_bf16_x3_algorithm
// PREP-SAME: (%[[LHS:.+]]: tensor<2x3xf32>, %[[RHS:.+]]: tensor<3x4xf32>)
// PREP-DAG: %[[LHS_HI:.+]] = stablehlo.reduce_precision %[[LHS]], format = e8m7 : tensor<2x3xf32>
// PREP-DAG: %[[LHS_BITS:.+]] = stablehlo.bitcast_convert %[[LHS_HI]]
// PREP-DAG: %[[LHS_EXP:.+]] = stablehlo.and %[[LHS_BITS]], %{{.+}}
// PREP-DAG: %[[LHS_FINITE:.+]] = stablehlo.compare NE, %[[LHS_EXP]], %{{.+}}
// PREP-DAG: %[[LHS_HI_FINITE:.+]] = stablehlo.select %[[LHS_FINITE]], %[[LHS_HI]], %{{.+}}
// PREP-DAG: %[[LHS_REST:.+]] = stablehlo.subtract %[[LHS]], %[[LHS_HI]]
// PREP-DAG: %[[LHS_LO_IN:.+]] = stablehlo.select %[[LHS_FINITE]], %[[LHS_REST]], %{{.+}}
// PREP-DAG: %[[LHS_LO:.+]] = stablehlo.reduce_precision %[[LHS_LO_IN]], format = e8m7 : tensor<2x3xf32>
// PREP-DAG: %[[RHS_HI:.+]] = stablehlo.reduce_precision %[[RHS]], format = e8m7 : tensor<3x4xf32>
// PREP-DAG: %[[RHS_BITS:.+]] = stablehlo.bitcast_convert %[[RHS_HI]]
// PREP-DAG: %[[RHS_EXP:.+]] = stablehlo.and %[[RHS_BITS]], %{{.+}}
// PREP-DAG: %[[RHS_FINITE:.+]] = stablehlo.compare NE, %[[RHS_EXP]], %{{.+}}
// PREP-DAG: %[[RHS_HI_FINITE:.+]] = stablehlo.select %[[RHS_FINITE]], %[[RHS_HI]], %{{.+}}
// PREP-DAG: %[[RHS_LO:.+]] = stablehlo.reduce_precision %{{.+}}, format = e8m7 : tensor<3x4xf32>
// PREP: %[[HI_LO:.+]] = stablehlo.dot %[[LHS_HI_FINITE]], %[[RHS_LO]]
// PREP: %[[LO_HI:.+]] = stablehlo.dot %[[LHS_LO]], %[[RHS_HI_FINITE]]
// PREP: %[[SMALL:.+]] = stablehlo.add %[[HI_LO]], %[[LO_HI]]
// PREP: %[[HI_HI:.+]] = stablehlo.dot %[[LHS_HI]], %[[RHS_HI]]
// PREP: %[[SUM:.+]] = stablehlo.add %[[SMALL]], %[[HI_HI]]
// PREP: return %[[SUM]]
// PREP-NOT: algorithm
func.func @dot_general_bf16_x3_algorithm(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>) -> tensor<2x4xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false> : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
