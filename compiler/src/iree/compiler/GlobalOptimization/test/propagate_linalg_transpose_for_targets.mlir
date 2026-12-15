// RUN: iree-opt --pass-pipeline="builtin.module(iree-global-opt-propagate-linalg-transpose-for-targets)" --split-input-file %s | FileCheck %s

// LLVM CPU attention kernels read the value with the value head innermost, so
// the value keeps its layout.

#cpu = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {native_vector_size = 16 : index, target_triple = "aarch64-none-elf"}>
module attributes {stream.affinity.default = #hal.device.affinity<@device>} {
  util.global private @device = #hal.device.target<"local", [#cpu]> : !hal.device
  util.func public @cpu_attention_keeps_value_layout(%q: tensor<2x10x256x64xf32>, %k: tensor<2x10x256x64xf32>, %v: tensor<2x10x256x64xf32>, %scale: f32) -> tensor<2x10x256x64xf32> {
    %empty = tensor.empty() : tensor<2x10x256x64xf32>
    %negated_v = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%v : tensor<2x10x256x64xf32>) outs(%empty : tensor<2x10x256x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %neg = arith.negf %in : f32
      linalg.yield %neg : f32
    } -> tensor<2x10x256x64xf32>
    %attention = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> ()>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]> ins(%q, %k, %negated_v, %scale : tensor<2x10x256x64xf32>, tensor<2x10x256x64xf32>, tensor<2x10x256x64xf32>, f32) outs(%empty : tensor<2x10x256x64xf32>) {
    ^bb0(%score: f32):
      iree_linalg_ext.yield %score : f32
    } -> tensor<2x10x256x64xf32>
    util.return %attention : tensor<2x10x256x64xf32>
  }
}
// CHECK-LABEL: util.func public @cpu_attention_keeps_value_layout
//   CHECK-NOT:   linalg.transpose
//       CHECK:   %[[V:.+]] = linalg.generic
//  CHECK-SAME:     outs(%{{.+}} : tensor<2x10x256x64xf32>)
//   CHECK-NOT:   linalg.transpose
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}}, %[[V]],

// -----

// Other attention kernels take the value transposed.

#spirv = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb">
module attributes {stream.affinity.default = #hal.device.affinity<@device>} {
  util.global private @device = #hal.device.target<"vulkan", [#spirv]> : !hal.device
  util.func public @gpu_attention_transposes_value(%q: tensor<2x10x256x64xf32>, %k: tensor<2x10x256x64xf32>, %v: tensor<2x10x256x64xf32>, %scale: f32) -> tensor<2x10x256x64xf32> {
    %empty = tensor.empty() : tensor<2x10x256x64xf32>
    %negated_v = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%v : tensor<2x10x256x64xf32>) outs(%empty : tensor<2x10x256x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %neg = arith.negf %in : f32
      linalg.yield %neg : f32
    } -> tensor<2x10x256x64xf32>
    %attention = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> ()>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]> ins(%q, %k, %negated_v, %scale : tensor<2x10x256x64xf32>, tensor<2x10x256x64xf32>, tensor<2x10x256x64xf32>, f32) outs(%empty : tensor<2x10x256x64xf32>) {
    ^bb0(%score: f32):
      iree_linalg_ext.yield %score : f32
    } -> tensor<2x10x256x64xf32>
    util.return %attention : tensor<2x10x256x64xf32>
  }
}
// CHECK-LABEL: util.func public @gpu_attention_transposes_value
//       CHECK:   %[[V:.+]] = linalg.generic
//       CHECK:   %[[TRANSPOSED_V:.+]] = linalg.transpose ins(%[[V]] : tensor<2x10x256x64xf32>)
//  CHECK-SAME:     permutation = [0, 1, 3, 2]
//       CHECK:   iree_linalg_ext.attention
//  CHECK-SAME:     ins(%{{.+}}, %{{.+}}, %[[TRANSPOSED_V]],
