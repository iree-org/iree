// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing="demote-f64-to-f32=true" \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=F64
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing="demote-f32-to-f16=true" \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=F32
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing="demote-contraction-inputs-operations=matmul" \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=MATMUL
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing="demote-contraction-inputs-operations=all" \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=MATMUL

// F64-NOT: exact f32
// F64: error: exact f64 dot algorithm conflicts with f64 to f32 input demotion; compile with --iree-input-demote-f64-to-f32=false
// F64-NOT: exact f32

// F32-NOT: exact f64
// F32: error: dot algorithm with f32 accumulation conflicts with f32 to f16 input demotion; compile without --iree-input-demote-f32-to-f16
// F32-NOT: exact f64

// MATMUL-NOT: exact f64
// MATMUL: error: dot algorithm conflicts with contraction input demotion; set --iree-global-opt-demote-contraction-inputs-operations to none or conv
// MATMUL-NOT: exact f64

func.func @exact_f32(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = f32, rhs_precision_type = f32,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %0 : tensor<3x7xf32>
}

func.func @exact_f64(%lhs: tensor<4x6xf64>, %rhs: tensor<6x2xf64>) -> tensor<4x2xf64> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = f64, rhs_precision_type = f64,
                   accumulation_type = f64, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<4x6xf64>, tensor<6x2xf64>) -> tensor<4x2xf64>
  return %0 : tensor<4x2xf64>
}
