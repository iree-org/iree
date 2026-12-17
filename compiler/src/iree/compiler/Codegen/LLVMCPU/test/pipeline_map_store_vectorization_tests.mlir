// RUN: iree-opt --iree-codegen-llvmcpu-configuration-pipeline --iree-codegen-llvmcpu-lowering-pipeline='include-llvm-lowering=false' \
// RUN:   --iree-experimental-vscale-value=1 --iree-llvmcpu-enable-map-store-vectorization --split-input-file %s | FileCheck %s
// RUN: iree-opt --iree-codegen-llvmcpu-configuration-pipeline --iree-codegen-llvmcpu-lowering-pipeline='include-llvm-lowering=false' \
// RUN:   --iree-experimental-vscale-value=1 --split-input-file %s | FileCheck %s --check-prefix=NOFLAG

// An elementwise producer fused with a data-tiling relayout (a pack with a
// scalable inner tile) of the RHS. The relayout becomes a map_store with a
// fixed-width vector input into a dynamically strided output at a non-zero
// binding offset. The flattened output must be reinterpreted from a
// zero-offset binding subspan, so that the binding offset is applied once.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+v9a,+sve", data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, native_vector_size = 16 : i64, target_triple = "aarch64-none-elf", vscale_range = [1, 1]}>
#encoding = #iree_encoding.layout<[#iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {innerDimsPos = [1, 0], innerTileSizes = [8, 1], outerDimsPerm = [1, 0], scalableTiles = [true, false]}}>]>
#map = affine_map<(d0) -> (d0)>
func.func @elementwise_pack_scalable_rhs_with_offset() attributes {hal.executable.target = #executable_target} {
  %cst = arith.constant 5.000000e-01 : f32
  %c0 = arith.constant 0 : index
  %c16384 = arith.constant 16384 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c16384) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x256xf32, #encoding>>
  %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [16384], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>> -> tensor<16384xf32>
  %3 = tensor.empty() : tensor<16384xf32>
  %4 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%2 : tensor<16384xf32>) outs(%3 : tensor<16384xf32>) {
  ^bb0(%in: f32, %out: f32):
    %6 = arith.mulf %in, %cst : f32
    linalg.yield %6 : f32
  } -> tensor<16384xf32>
  %expanded = tensor.expand_shape %4 [[0, 1]] output_shape [64, 256] : tensor<16384xf32> into tensor<64x256xf32>
  %5 = iree_encoding.set_encoding %expanded : tensor<64x256xf32> -> tensor<64x256xf32, #iree_encoding.encoding<operand_index = 1 : index, op_type = matmul, element_types = [f32, f32, f32], user_indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iteration_sizes = [64, 256, 64]>>
  iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0, 0], sizes = [64, 256], strides = [1, 1] : tensor<64x256xf32, #iree_encoding.encoding<operand_index = 1 : index, op_type = matmul, element_types = [f32, f32, f32], user_indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iteration_sizes = [64, 256, 64]>> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x256xf32, #encoding>>
  return
}

// CHECK-LABEL: func.func @elementwise_pack_scalable_rhs_with_offset
//       CHECK:   %[[BASE:.+]] = hal.interface.binding.subspan layout({{.+}}) binding(1) alignment(64) offset(%c0{{(_[0-9]+)?}}) : memref<?xf32, #hal.descriptor_type<storage_buffer>>
//       CHECK:   scf.for
//       CHECK:     scf.for
//       CHECK:       %[[VAL:.+]] = arith.mulf %{{.+}}, %{{.+}} : vector<4xf32>
//       CHECK:       %[[FLAT:.+]] = memref.reinterpret_cast %[[BASE]] to offset: [4096]
//       CHECK:       %[[CAST:.+]] = memref.cast %[[FLAT]]
//       CHECK:       vector.scatter %[[CAST]][%{{.+}}] [%{{.+}}], %{{.+}}, %[[VAL]] : {{.+}}, vector<4xindex>, vector<4xi1>, vector<4xf32>
//   CHECK-NOT:   iree_linalg_ext.map_store

// NOFLAG-LABEL: func.func @elementwise_pack_scalable_rhs_with_offset
//   NOFLAG-NOT:   memref.reinterpret_cast
//   NOFLAG-NOT:   vector.scatter
//       NOFLAG:   iree_linalg_ext.map_store %{{.+}} into %{{.+}} {
//       NOFLAG:   } : memref<4xf32> into memref<?x64x?x1xf32, strided<[?, ?, 1, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
//   NOFLAG-NOT:   vector.scatter
