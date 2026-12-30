// RUN: iree-opt --mlir-print-local-scope --split-input-file --iree-gpu-test-target=sm_80 \
// RUN:   --pass-pipeline="builtin.module(iree-llvmgpu-select-lowering-strategy)" %s \
// RUN:   | FileCheck %s

// Dynamic K must fall back to TileAndFuse because the final cross-thread
// reduction is not distributed through the loop-carried accumulator.
func.func @dynamic_inner_reduction(%lhs: tensor<1x?x?xi32>, %rhs: tensor<1x?x?xi32>) -> tensor<?x?xi32> {
  %c0_i32 = arith.constant 0 : i32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %m = tensor.dim %lhs, %c1 : tensor<1x?x?xi32>
  %n = tensor.dim %rhs, %c2 : tensor<1x?x?xi32>
  %empty = tensor.empty(%m, %n) : tensor<?x?xi32>
  %fill = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<?x?xi32>) -> tensor<?x?xi32>
  %result = linalg.batch_reduce_matmul
      ins(%lhs, %rhs : tensor<1x?x?xi32>, tensor<1x?x?xi32>)
      outs(%fill : tensor<?x?xi32>) -> tensor<?x?xi32>
  return %result : tensor<?x?xi32>
}

// CHECK-LABEL: func.func @dynamic_inner_reduction(
// CHECK-SAME: translation_info = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse>
// CHECK: linalg.batch_reduce_matmul
// CHECK-SAME: lowering_config = #iree_gpu.lowering_config
