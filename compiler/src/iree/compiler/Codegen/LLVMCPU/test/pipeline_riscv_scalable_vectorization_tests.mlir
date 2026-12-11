// RUN: iree-opt --iree-llvmcpu-enable-scalable-vectorization --iree-experimental-vscale-value=4 --iree-codegen-llvmcpu-configuration-pipeline --iree-codegen-llvmcpu-lowering-pipeline='include-llvm-lowering=false' --split-input-file %s | FileCheck %s

// `--iree-experimental-vscale-value` is needed because resolving the workgroup
// count of a scalable dispatch on the host asserts without it.

// A data-tiled f32 matmul with a scalable N0 inner tile (`8 * vscale`). The
// consumer unpack is fused into the workgroup loop and vectorized with the
// configured scalable vector sizes: each workgroup writes its 7x[8] tiles of
// the result with masked vector stores, with no scalar unpack loop and no
// stack buffer.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_riscv64 = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128", native_vector_size = 32 : index, target_abi = "lp64d", target_triple = "riscv64-unknown-unknown-eabi-elf", vscale_range = [4, 4]}>
module {
  func.func @scalable_mmt4d_unpack() attributes {hal.executable.target = #executable_target_riscv64} {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 0.000000e+00 : f32
    %vscale = vector.vscale
    %n0 = arith.muli %vscale, %c8 : index
    %n1 = affine.apply affine_map<()[s0] -> (300 ceildiv s0)>()[%n0]
    %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<29x150x7x1xf32>>
    %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x150x?x1xf32>>{%n1, %n0}
    %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<200x300xf32>>
    %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [29, 150, 7, 1], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<29x150x7x1xf32>> -> tensor<29x150x7x1xf32>
    %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0, 0], sizes = [%n1, 150, %n0, 1], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x150x?x1xf32>>{%n1, %n0} -> tensor<?x150x?x1xf32>
    %5 = tensor.empty(%n1, %n0) : tensor<29x?x7x?xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<29x?x7x?xf32>) -> tensor<29x?x7x?xf32>
    %7 = linalg.mmt4d ins(%3, %4 : tensor<29x150x7x1xf32>, tensor<?x150x?x1xf32>) outs(%6 : tensor<29x?x7x?xf32>) -> tensor<29x?x7x?xf32>
    %8 = tensor.empty() : tensor<200x300xf32>
    %unpack = linalg.unpack %7 outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [7, %n0] into %8 : tensor<29x?x7x?xf32> -> tensor<200x300xf32>
    iree_tensor_ext.dispatch.tensor.store %unpack, %2, offsets = [0, 0], sizes = [200, 300], strides = [1, 1] : tensor<200x300xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<200x300xf32>>
    return
  }
}
// CHECK-LABEL: func.func @scalable_mmt4d_unpack()
// CHECK-NOT:     linalg.unpack
// CHECK-NOT:     memref.store
// CHECK:         scf.for
// CHECK:           %[[MASK:.+]] = vector.create_mask %[[ROWS:.+]], %[[COLS:.+]] : vector<7x[8]xi1>
// CHECK:           %[[OUT:.+]] = memref.subview {{.*}} [%[[ROWS]], %[[COLS]]] [1, 1] : memref<200x?xf32, {{.*}}> to memref<?x?xf32, {{.*}}>
// CHECK:           scf.for
// CHECK-COUNT-7:     vector.fma {{.*}} : vector<[8]xf32>
// CHECK:             scf.yield {{.*}} : vector<7x[8]xf32>
// Each row store is guarded by its row of the mask over the active extents.
// CHECK:           %[[ROW0:.+]] = vector.extract %[[MASK]][0] : vector<[8]xi1> from vector<7x[8]xi1>
// CHECK:           vector.maskedstore %[[OUT]][%{{.+}}, %{{.+}}], %[[ROW0]], %{{.+}} : memref<?x?xf32, {{.*}}>, vector<[8]xi1>, vector<[8]xf32>
// CHECK-COUNT-5:   vector.maskedstore %[[OUT]]{{.*}} : memref<?x?xf32, {{.*}}>, vector<[8]xi1>, vector<[8]xf32>
// CHECK:           %[[ROW6:.+]] = vector.extract %[[MASK]][6] : vector<[8]xi1> from vector<7x[8]xi1>
// CHECK:           vector.maskedstore %[[OUT]][%{{.+}}, %{{.+}}], %[[ROW6]], %{{.+}} : memref<?x?xf32, {{.*}}>, vector<[8]xi1>, vector<[8]xf32>
// CHECK-NOT:     linalg.unpack
// CHECK-NOT:     memref.store
// CHECK:         return

// -----

// A fixed-width matmul under the scalable-vectorization flag: no lowering
// config is scalable, so RISC-V keeps the sizes inferred from the IR: each
// 60-wide N tile is written as a 7x32 tile plus an exact 7x28 remainder, not
// as two masked 7x32 tiles.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_riscv64 = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128", native_vector_size = 64 : index, target_abi = "lp64d", target_triple = "riscv64-unknown-unknown-eabi-elf", vscale_range = [4, 4]}>
module {
  func.func @fixed_width_matmul() attributes {hal.executable.target = #executable_target_riscv64} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<200x150xf32>>
    %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<150x300xf32>>
    %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<200x300xf32>>
    %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [200, 150], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<200x150xf32>> -> tensor<200x150xf32>
    %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [150, 300], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<150x300xf32>> -> tensor<150x300xf32>
    %5 = tensor.empty() : tensor<200x300xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<200x300xf32>) -> tensor<200x300xf32>
    %7 = linalg.matmul ins(%3, %4 : tensor<200x150xf32>, tensor<150x300xf32>) outs(%6 : tensor<200x300xf32>) -> tensor<200x300xf32>
    iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [200, 300], strides = [1, 1] : tensor<200x300xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<200x300xf32>>
    return
  }
}
// CHECK-LABEL: func.func @fixed_width_matmul()
// CHECK-COUNT-7: vector.store {{.*}} : memref<{{.*}}>, vector<32xf32>
// CHECK-COUNT-7: vector.store {{.*}} : memref<{{.*}}>, vector<28xf32>
