// RUN: not iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-input-demote-f64-to-f32=false %s | FileCheck %s --check-prefix=EXACT
// RUN: not iree-compile --compile-to=input --iree-input-demote-f64-to-f32=false \
// RUN:   --iree-global-opt-demote-contraction-inputs-operations=matmul \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=MATMUL

// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input \
// RUN:   --iree-input-demote-f64-to-f32=false %s -o %t
// RUN: iree-compile --compile-from=input --compile-to=global-optimization \
// RUN:   --iree-hal-target-backends=llvm-cpu %t | FileCheck %s --check-prefix=RESUME
// RUN: not iree-compile --compile-from=input --compile-to=global-optimization \
// RUN:   --iree-hal-target-backends=llvm-cpu \
// RUN:   --iree-global-opt-demote-contraction-inputs-operations=matmul \
// RUN:   %t 2>&1 | FileCheck %s --check-prefix=RESUME-DEMOTION

// The input checkpoint retains the obligation after the algorithm is lowered.
// RESUME: util.preserve_f32_contraction_inputs
// RESUME-LABEL: util.func public @exact_f32
// RESUME: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<3x5xf32>, tensor<5x7xf32>)
// RESUME-DEMOTION: error: F32 contraction precision requirement conflicts with contraction input demotion

// DEFAULT: error: exact f64 dot algorithm conflicts with f64 to f32 input demotion; compile with --iree-input-demote-f64-to-f32=false

// MATMUL: error: dot algorithm conflicts with contraction input demotion

// EXACT-LABEL: util.func public @exact_f32
// EXACT: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<3x5xf32>, tensor<5x7xf32>)
// EXACT-LABEL: util.func public @exact_f64
// EXACT: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<4x6xf64>, tensor<6x2xf64>)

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
