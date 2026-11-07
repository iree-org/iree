// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing='demote-f32-to-f16=true' %s 2>&1 | FileCheck %s --check-prefix=ACCUM
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing='promote-f16-to-f32=true' %s 2>&1 | FileCheck %s --check-prefix=HALF
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing='promote-bf16-to-f32=true' %s 2>&1 | FileCheck %s --check-prefix=BFLOAT
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing='demote-contraction-inputs-operations=matmul' %s 2>&1 | FileCheck %s --check-prefix=CONTRACTION
// RUN: not iree-opt --iree-stablehlo-to-stablehlo-preprocessing='demote-contraction-inputs-operations=all' %s 2>&1 | FileCheck %s --check-prefix=CONTRACTION
// RUN: iree-opt --iree-stablehlo-to-stablehlo-preprocessing='demote-contraction-inputs-operations=conv' %s | FileCheck %s --check-prefix=CONV
// RUN: not iree-compile --compile-to=input --iree-input-type=stablehlo --iree-input-demote-f32-to-f16 %s 2>&1 | FileCheck %s --check-prefix=ACCUM
// RUN: not iree-compile --compile-to=input --iree-input-type=stablehlo --iree-input-promote-f16-to-f32 %s 2>&1 | FileCheck %s --check-prefix=HALF
// RUN: not iree-compile --compile-to=input --iree-input-promote-bf16-to-f32 %s 2>&1 | FileCheck %s --check-prefix=BFLOAT
// RUN: not iree-compile --compile-to=input --iree-global-opt-demote-contraction-inputs-operations=matmul %s 2>&1 | FileCheck %s --check-prefix=CONTRACTION

// ACCUM: error: dot algorithm with f32 accumulation conflicts with f32 to f16 input demotion
// HALF: error: f16 dot algorithm conflicts with f16 to f32 input promotion
// BFLOAT: error: bf16 dot algorithm conflicts with bf16 to f32 input promotion
// CONTRACTION: error: dot algorithm conflicts with contraction input demotion

// CONV-LABEL: func.func @split_tf32(
// CONV: return
func.func @split_tf32(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 3,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// CONV-LABEL: func.func @split_bf16(
// CONV: return
func.func @split_bf16(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 6,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// CONV-LABEL: func.func @single_f16(
// CONV: return
func.func @single_f16(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = f16, rhs_precision_type = f16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}

// CONV-LABEL: func.func @single_bf16(
// CONV: return
func.func @single_bf16(%lhs: tensor<3x5xf32>, %rhs: tensor<5x7xf32>) -> tensor<3x7xf32> {
  %result = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0],
      algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16,
                   accumulation_type = f32, lhs_component_count = 1,
                   rhs_component_count = 1, num_primitive_operations = 1,
                   allow_imprecise_accumulation = false>
      : (tensor<3x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %result : tensor<3x7xf32>
}
