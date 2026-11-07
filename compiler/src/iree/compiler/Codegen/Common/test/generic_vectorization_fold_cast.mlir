// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=false fold-cast-into-contract=true}))" --split-input-file %s | FileCheck %s

// Tests for the iree-codegen-generic-vectorization pass with
// fold-cast-into-contract enabled. Verifies that arith.extf operations are
// folded into vector.contract operands rather than kept separate.

func.func @matmul(%lhs: tensor<3x4xf16>, %rhs: tensor<4x5xf16>, %acc: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %result = linalg.matmul ins(%lhs, %rhs: tensor<3x4xf16>, tensor<4x5xf16>) outs(%acc: tensor<3x5xf32>) -> tensor<3x5xf32>
  return %result: tensor<3x5xf32>
}
// CHECK-LABEL: func.func @matmul
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[RHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[OUT:[a-zA-Z0-9]+]]
// CHECK:         %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]]
// CHECK:         %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS]]
// CHECK:         %[[OUT_VEC:.+]] = vector.transfer_read %[[OUT]]
// CHECK:         %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[OUT_VEC]]

// -----

// Unlike storage types must retain their explicit F32 extensions.
// CHECK-LABEL: func.func @mixed_f8(
// CHECK-DAG: %[[LHS:.+]] = vector.transfer_read {{.*}} : tensor<2x3xf8E4M3FN>, vector<2x3xf8E4M3FN>
// CHECK-DAG: %[[WIDE_LHS:.+]] = arith.extf %[[LHS]] : vector<2x3xf8E4M3FN> to vector<2x3xf32>
// CHECK-DAG: %[[RHS:.+]] = vector.transfer_read {{.*}} : tensor<3x4xf8E5M2>, vector<3x4xf8E5M2>
// CHECK-DAG: %[[WIDE_RHS:.+]] = arith.extf %[[RHS]] : vector<3x4xf8E5M2> to vector<3x4xf32>
// CHECK: vector.contract {{.*}} %[[WIDE_LHS]], %[[WIDE_RHS]], {{.*}} : vector<2x3xf32>, vector<3x4xf32> into vector<2x4xf32>
func.func @mixed_f8(%lhs: tensor<2x3xf8E4M3FN>, %rhs: tensor<3x4xf8E5M2>, %acc: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %result = linalg.matmul ins(%lhs, %rhs : tensor<2x3xf8E4M3FN>, tensor<3x4xf8E5M2>) outs(%acc : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}

// -----

// Unlike storage types must retain their explicit F32 extensions.
// CHECK-LABEL: func.func @mixed_f8_swapped(
// CHECK-DAG: %[[LHS:.+]] = vector.transfer_read {{.*}} : tensor<2x3xf8E5M2>, vector<2x3xf8E5M2>
// CHECK-DAG: %[[WIDE_LHS:.+]] = arith.extf %[[LHS]] : vector<2x3xf8E5M2> to vector<2x3xf32>
// CHECK-DAG: %[[RHS:.+]] = vector.transfer_read {{.*}} : tensor<3x4xf8E4M3FN>, vector<3x4xf8E4M3FN>
// CHECK-DAG: %[[WIDE_RHS:.+]] = arith.extf %[[RHS]] : vector<3x4xf8E4M3FN> to vector<3x4xf32>
// CHECK: vector.contract {{.*}} %[[WIDE_LHS]], %[[WIDE_RHS]], {{.*}} : vector<2x3xf32>, vector<3x4xf32> into vector<2x4xf32>
func.func @mixed_f8_swapped(%lhs: tensor<2x3xf8E5M2>, %rhs: tensor<3x4xf8E4M3FN>, %acc: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %result = linalg.matmul ins(%lhs, %rhs : tensor<2x3xf8E5M2>, tensor<3x4xf8E4M3FN>) outs(%acc : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}
