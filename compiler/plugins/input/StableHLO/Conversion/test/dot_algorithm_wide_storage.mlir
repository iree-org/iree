// RUN: not iree-compile --iree-input-type=stablehlo --compile-to=input %s 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: not iree-compile --compile-to=input %s 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: iree-compile --iree-input-demote-f64-to-f32=false --compile-to=input %s | FileCheck %s

// A value just above an F16 halfway point, such as 1.0004882812500002,
// rounds up directly from F64 but rounds down after an intermediate F32 cast.
// ERROR: error: dot algorithm with f64 storage conflicts with f64 to f32 input demotion
// CHECK-LABEL: util.func public @wide_storage
// CHECK-SAME: tensor<1x1xf64>
// CHECK: arith.truncf {{.*}} : f64 to f16
// CHECK: arith.truncf {{.*}} : f64 to f16
// CHECK: linalg.matmul {{.*}}tensor<1x1xf16>, tensor<1x1xf16>

func.func @wide_storage(%lhs: tensor<1x1xf64>, %rhs: tensor<1x1xf64>) -> tensor<1x1xf32> {
 %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f16, rhs_precision_type = f16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<1x1xf64>, tensor<1x1xf64>) -> tensor<1x1xf32>
 return %0 : tensor<1x1xf32>
}
