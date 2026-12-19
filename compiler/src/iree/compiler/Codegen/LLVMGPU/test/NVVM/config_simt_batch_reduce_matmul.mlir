// RUN: iree-opt --mlir-print-local-scope --split-input-file --iree-gpu-test-target=sm_80 \
// RUN:   --pass-pipeline="builtin.module(iree-llvmgpu-select-lowering-strategy)" %s | FileCheck %s
// RUN: iree-opt --mlir-print-local-scope --split-input-file --iree-gpu-test-target=sm_120 \
// RUN:   --pass-pipeline="builtin.module(iree-llvmgpu-select-lowering-strategy)" %s | FileCheck %s

// batch_reduce_matmul loops are (b, m, n, k) with b and k both reductions. The
// SIMT tile sizes must go on m and n, and b must not be distributed to threads
// (iree-org/iree#25154).

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
func.func @batch_reduce_matmul_i32() {
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x2x2xi32>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x2x2xi32>>
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x2xi32>>
  %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [2, 2, 2], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x2x2xi32>> -> tensor<2x2x2xi32>
  %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [2, 2, 2], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x2x2xi32>> -> tensor<2x2x2xi32>
  %5 = tensor.empty() : tensor<2x2xi32>
  %6 = linalg.fill ins(%c0_i32 : i32) outs(%5 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %7 = linalg.batch_reduce_matmul ins(%3, %4 : tensor<2x2x2xi32>, tensor<2x2x2xi32>) outs(%6 : tensor<2x2xi32>) -> tensor<2x2xi32>
  iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : tensor<2x2xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2x2xi32>>
  return
}

// CHECK-LABEL: func.func @batch_reduce_matmul_i32(
//  CHECK-SAME:   #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse>
//       CHECK:   linalg.batch_reduce_matmul {{.*}}lowering_config = #iree_gpu.lowering_config
//  CHECK-SAME:     reduction = [0, 0, 0, 1]
//  CHECK-SAME:     thread = [0, 1, 16, 0]
//  CHECK-SAME:     workgroup = [1, 32, 128, 1]
