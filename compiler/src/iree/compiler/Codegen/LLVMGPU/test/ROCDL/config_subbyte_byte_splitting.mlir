// RUN: iree-opt --split-input-file --iree-gpu-test-target=gfx942 \
// RUN:   --pass-pipeline='builtin.module(iree-llvmgpu-select-lowering-strategy)' %s \
// RUN:   | FileCheck %s

// Rows of five i4 elements end inside a byte; one thread of one workgroup
// writes every byte.

#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @add_3x5xi4(%lhs: tensor<3x5xi4>, %rhs: tensor<3x5xi4>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x5xi4>>) {
  %empty = tensor.empty() : tensor<3x5xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<3x5xi4>, tensor<3x5xi4>) outs(%empty : tensor<3x5xi4>) {
  ^bb0(%a: i4, %b: i4, %o: i4):
    %0 = arith.addi %a, %b : i4
    linalg.yield %0 : i4
  } -> tensor<3x5xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [3, 5], strides = [1, 1] : tensor<3x5xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x5xi4>>
  return
}
// CHECK-DAG: #[[CONFIG:.+]] = #iree_codegen.lowering_config<tile_sizes = {{\[}}[]]>
// CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<Distribute> workgroup_size = [1, 1, 1]
// CHECK: func.func @add_3x5xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[CONFIG]]

// -----

// The update writes columns 3 to 5 of row 1, starting and ending inside bytes.

#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @update_2x8xi4_at_column_3(%update: tensor<1x3xi4>, %dest: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<2x8xi4>>) {
  %empty = tensor.empty() : tensor<1x3xi4>
  %doubled = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%update : tensor<1x3xi4>) outs(%empty : tensor<1x3xi4>) {
  ^bb0(%a: i4, %o: i4):
    %0 = arith.addi %a, %a : i4
    linalg.yield %0 : i4
  } -> tensor<1x3xi4>
  iree_tensor_ext.dispatch.tensor.store %doubled, %dest, offsets = [1, 3], sizes = [1, 3], strides = [1, 1] : tensor<1x3xi4> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<2x8xi4>>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<Distribute> workgroup_size = [1, 1, 1]
// CHECK: func.func @update_2x8xi4_at_column_3(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Whole-byte rows keep the usual pipeline.

#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @add_4x8xi4(%lhs: tensor<4x8xi4>, %rhs: tensor<4x8xi4>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>) {
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<4x8xi4>, tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) {
  ^bb0(%a: i4, %b: i4, %o: i4):
    %0 = arith.addi %a, %b : i4
    linalg.yield %0 : i4
  } -> tensor<4x8xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline =
// CHECK-NOT: workgroup_size = [1, 1, 1]
// CHECK: func.func @add_4x8xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Six reduced rows are three whole bytes, but one row per thread splits them.

#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
#map2 = affine_map<(d0) -> (d0)>
func.func @reduce_rows_to_6xi4(%in: tensor<6x4xf32>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6xi4>>) {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<6xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%empty : tensor<6xf32>) -> tensor<6xf32>
  %sum = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "reduction"]} ins(%in : tensor<6x4xf32>) outs(%fill : tensor<6xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %0 = arith.addf %x, %acc : f32
    linalg.yield %0 : f32
  } -> tensor<6xf32>
  %empty4 = tensor.empty() : tensor<6xi4>
  %narrow = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel"]} ins(%sum : tensor<6xf32>) outs(%empty4 : tensor<6xi4>) {
  ^bb0(%x: f32, %o: i4):
    %0 = arith.fptosi %x : f32 to i4
    linalg.yield %0 : i4
  } -> tensor<6xi4>
  iree_tensor_ext.dispatch.tensor.store %narrow, %out, offsets = [0], sizes = [6], strides = [1] : tensor<6xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6xi4>>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<Distribute> workgroup_size = [1, 1, 1]
// CHECK: func.func @reduce_rows_to_6xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Each lane of a matrix intrinsic writes elements whose layout no tile size
// describes; the packed result falls back.

#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @matmul_to_256x512xi4(%lhs: tensor<256x128xf16>, %rhs: tensor<128x512xf16>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x512xi4>>) {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<256x512xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%empty : tensor<256x512xf32>) -> tensor<256x512xf32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<256x128xf16>, tensor<128x512xf16>) outs(%fill : tensor<256x512xf32>) -> tensor<256x512xf32>
  %empty4 = tensor.empty() : tensor<256x512xi4>
  %narrow = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<256x512xf32>) outs(%empty4 : tensor<256x512xi4>) {
  ^bb0(%x: f32, %o: i4):
    %0 = arith.fptosi %x : f32 to i4
    linalg.yield %0 : i4
  } -> tensor<256x512xi4>
  iree_tensor_ext.dispatch.tensor.store %narrow, %out, offsets = [0, 0], sizes = [256, 512], strides = [1, 1] : tensor<256x512xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x512xi4>>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<Distribute> workgroup_size = [1, 1, 1]
// CHECK: func.func @matmul_to_256x512xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
