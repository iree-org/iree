// RUN: iree-opt --iree-stablehlo-to-stablehlo-preprocessing \
// RUN:   --split-input-file %s | FileCheck %s
// RUN: iree-opt --iree-stablehlo-to-stablehlo-preprocessing="demote-contraction-inputs-operations=conv" \
// RUN:   --split-input-file %s | FileCheck %s

// An exact f32 algorithm is the default f32 dot.
// CHECK-LABEL: @exact_f32
// CHECK: stablehlo.dot %{{.+}}, %{{.+}} : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
// CHECK-NOT: algorithm
func.func @exact_f32(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = f32, rhs_precision_type = f32,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %0 : tensor<3x7xf32>
}

// -----

// CHECK-LABEL: @exact_f64
// CHECK: stablehlo.dot_general %{{.+}}, %{{.+}}, batching_dims = [0] x [0], contracting_dims = [2] x [1]
// CHECK-NOT: algorithm
// CHECK-SAME: (tensor<2x3x5xf64>, tensor<2x5x7xf64>) -> tensor<2x3x7xf64>
func.func @exact_f64(%lhs: tensor<2x3x5xf64>, %rhs: tensor<2x5x7xf64>) -> tensor<2x3x7xf64> {
  %0 = stablehlo.dot_general %lhs, %rhs, batching_dims = [0] x [0],
      contracting_dims = [2] x [1],
      algorithm = <lhs_precision_type = f64, rhs_precision_type = f64,
                   accumulation_type = f64, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<2x3x5xf64>, tensor<2x5x7xf64>) -> tensor<2x3x7xf64>
  return %0 : tensor<2x3x7xf64>
}

// -----

// CHECK-LABEL: @ordinary_f32
// CHECK: stablehlo.dot %{{.+}}, %{{.+}} : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
func.func @ordinary_f32(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0]
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %0 : tensor<3x7xf32>
}
