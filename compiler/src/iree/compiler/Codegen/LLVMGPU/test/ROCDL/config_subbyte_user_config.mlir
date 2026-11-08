// RUN: iree-opt --split-input-file --iree-gpu-test-target=gfx942 \
// RUN:   --pass-pipeline='builtin.module(iree-llvmgpu-select-lowering-strategy)' \
// RUN:   --verify-diagnostics %s | FileCheck %s

// One i4 element per thread splits every byte between two writers.

#map = affine_map<(d0, d1) -> (d0, d1)>
#config = #iree_gpu.lowering_config<{workgroup = [4, 8], thread = [1, 1]}>
#translation = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [32, 1, 1] subgroup_size = 64>
// expected-error @+1 {{lowering configuration may split a packed sub-byte byte between threads}}
func.func @user_config_splits_bytes(%lhs: tensor<4x8xi4>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>) attributes {translation_info = #translation} {
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs : tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) attrs = {lowering_config = #config} {
  ^bb0(%a: i4, %o: i4):
    %0 = arith.addi %a, %a : i4
    linalg.yield %0 : i4
  } -> tensor<4x8xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  return
}

// -----

// Two i4 elements per thread own whole bytes; the configuration stands.

#map = affine_map<(d0, d1) -> (d0, d1)>
#config = #iree_gpu.lowering_config<{workgroup = [4, 8], thread = [1, 2]}>
#translation = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [16, 1, 1] subgroup_size = 64>
func.func @user_config_owns_bytes(%lhs: tensor<4x8xi4>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>) attributes {translation_info = #translation} {
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs : tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) attrs = {lowering_config = #config} {
  ^bb0(%a: i4, %o: i4):
    %0 = arith.addi %a, %a : i4
    linalg.yield %0 : i4
  } -> tensor<4x8xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  return
}
// CHECK-LABEL: func.func @user_config_owns_bytes(
// CHECK-SAME: translation_info = #{{.+}}

// -----

// A configuration cannot name a third loop for a two-loop operation.

#map = affine_map<(d0, d1) -> (d0, d1)>
#config = #iree_gpu.lowering_config<{workgroup = [4, 8], thread = [1, 2, 2]}>
#translation = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [32, 1, 1] subgroup_size = 64>
// expected-error @+1 {{lowering configuration may split a packed sub-byte byte between threads}}
func.func @user_config_has_excess_tiles(%lhs: tensor<4x8xi4>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>) attributes {translation_info = #translation} {
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs : tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) attrs = {lowering_config = #config} {
  ^bb0(%a: i4, %o: i4):
    %0 = arith.addi %a, %a : i4
    linalg.yield %0 : i4
  } -> tensor<4x8xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  return
}
