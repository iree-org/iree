// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=true use-configured-vector-sizes=true}, iree-llvmcpu-mmt4d-vector-lowering{vector-contract-custom-kernels=true}))" %s | FileCheck %s

// An i8 x i8 -> i32 linalg.mmt4d is vectorized to a vector.contract on the i8
// operands (vector.contract sign-extends them), without arith.extsi. The opt-in
// AArch64 dot-product custom kernel still matches it.

#target = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {
    cpu_features = "+dotprod",
    target_triple = "aarch64-none-elf"}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, 8, 0], vector_reduction = [0, 0, 1, 0, 0, 4]>
func.func @mmt4d_i8_dotprod_custom_kernel(%lhs: tensor<1x1x8x4xi8>, %rhs: tensor<1x1x8x4xi8>, %acc: tensor<1x1x8x8xi32>) -> tensor<1x1x8x8xi32>
    attributes {hal.executable.target = #target} {
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs : tensor<1x1x8x4xi8>, tensor<1x1x8x4xi8>) outs(%acc : tensor<1x1x8x8xi32>) -> tensor<1x1x8x8xi32>
  return %0 : tensor<1x1x8x8xi32>
}
// CHECK-LABEL: func.func @mmt4d_i8_dotprod_custom_kernel(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[RHS:[a-zA-Z0-9]+]]
// CHECK-NOT:     arith.extsi
// CHECK-NOT:     vector.contract
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]]{{.+}} : tensor<1x1x8x4xi8>, vector<8x4xi8>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS]]{{.+}} : tensor<1x1x8x4xi8>, vector<8x4xi8>
// CHECK-DAG:     %[[LHS_FLAT:.+]] = vector.shape_cast %[[LHS_VEC]] : vector<8x4xi8> to vector<32xi8>
// CHECK-DAG:     %[[RHS_FLAT:.+]] = vector.shape_cast %[[RHS_VEC]] : vector<8x4xi8> to vector<32xi8>
// CHECK-DAG:     %[[LHS_0:.+]] = vector.extract_strided_slice %[[LHS_FLAT]] offsets = [0], sizes = [16], strides = [1] : vector<32xi8> to vector<16xi8>
// CHECK-DAG:     %[[LHS_1:.+]] = vector.extract_strided_slice %[[LHS_FLAT]] offsets = [16], sizes = [16], strides = [1] : vector<32xi8> to vector<16xi8>
// CHECK-DAG:     %[[RHS_0:.+]] = vector.extract_strided_slice %[[RHS_FLAT]] offsets = [0], sizes = [16], strides = [1] : vector<32xi8> to vector<16xi8>
// CHECK-DAG:     %[[RHS_1:.+]] = vector.extract_strided_slice %[[RHS_FLAT]] offsets = [16], sizes = [16], strides = [1] : vector<32xi8> to vector<16xi8>
// CHECK:         llvm.inline_asm
// CHECK-SAME:      {{((.*sdot){16})}}
// CHECK-SAME:      %[[LHS_0]], %[[LHS_1]], %[[RHS_0]], %[[RHS_1]],
// CHECK-NOT:     arith.extsi
// CHECK-NOT:     vector.contract
