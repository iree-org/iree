// RUN: iree-opt --pass-pipeline='builtin.module(iree-llvmcpu-select-lowering-strategy)' --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline='builtin.module(iree-llvmcpu-select-lowering-strategy,func.func(iree-llvmcpu-lower-executable-target))' --split-input-file %s -o /dev/null

// The pack reads a function argument and shares its packed outer dimensions
// with the elementwise consumer.
#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu_features = "+avx512f", native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf", ukernels = "all"}>
#identity = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
func.func @batch_mmt4d_rotated_side_pack(%lhs: tensor<8x1x2048x16x1xf32>, %rhs: tensor<8x16x2048x16x1xf32>, %side: tensor<256x8x16xf32>, %acc: tensor<8x1x16x16x16xf32>) -> tensor<8x1x16x16x16xf32> attributes {hal.executable.target = #target} {
  %root = linalg.batch_mmt4d ins(%lhs, %rhs : tensor<8x1x2048x16x1xf32>, tensor<8x16x2048x16x1xf32>) outs(%acc : tensor<8x1x16x16x16xf32>) -> tensor<8x1x16x16x16xf32>
  %empty = tensor.empty() : tensor<8x1x16x16x16xf32>
  %pack = linalg.pack %side outer_dims_perm = [1, 2, 0] inner_dims_pos = [0, 2] inner_tiles = [16, 16] into %empty : tensor<256x8x16xf32> -> tensor<8x1x16x16x16xf32>
  %result = linalg.generic {indexing_maps = [#identity, #identity, #identity], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%root, %pack : tensor<8x1x16x16x16xf32>, tensor<8x1x16x16x16xf32>) outs(%empty : tensor<8x1x16x16x16xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %sum = arith.addf %a, %b : f32
    linalg.yield %sum : f32
  } -> tensor<8x1x16x16x16xf32>
  return %result : tensor<8x1x16x16x16xf32>
}

// -----

// The consumer tiles the packed outer axes by [1, 1, 16]. Undoing [1, 2, 0]
// moves the 16 to source axis 0. The inner tiles scale axes 1 and 2 by 16.
#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu_features = "+avx512f", native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf", ukernels = "all"}>
#source_identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#packed = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4, d2, d3)>
#identity = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
func.func @batch_mmt4d_rotated_produced_side_pack(%lhs: tensor<16x16x2048x16x1xf32>, %rhs: tensor<16x16x2048x16x1xf32>, %side: tensor<16x256x256xf32>, %acc: tensor<16x16x16x16x16xf32>) -> tensor<16x16x16x16x16xf32> attributes {hal.executable.target = #target} {
  %root = linalg.batch_mmt4d ins(%lhs, %rhs : tensor<16x16x2048x16x1xf32>, tensor<16x16x2048x16x1xf32>) outs(%acc : tensor<16x16x16x16x16xf32>) -> tensor<16x16x16x16x16xf32>
  %empty = tensor.empty() : tensor<16x16x16x16x16xf32>
  %side_empty = tensor.empty() : tensor<16x256x256xf32>
  %produced = linalg.generic {indexing_maps = [#source_identity, #source_identity], iterator_types = ["parallel", "parallel", "parallel"]} ins(%side : tensor<16x256x256xf32>) outs(%side_empty : tensor<16x256x256xf32>) {
  ^bb0(%value: f32, %out: f32):
    %abs = math.absf %value : f32
    linalg.yield %abs : f32
  } -> tensor<16x256x256xf32>
  %pack = linalg.pack %produced outer_dims_perm = [1, 2, 0] inner_dims_pos = [1, 2] inner_tiles = [16, 16] into %empty : tensor<16x256x256xf32> -> tensor<16x16x16x16x16xf32>
  %result = linalg.generic {indexing_maps = [#identity, #packed, #identity], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%root, %pack : tensor<16x16x16x16x16xf32>, tensor<16x16x16x16x16xf32>) outs(%empty : tensor<16x16x16x16x16xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %sum = arith.addf %a, %b : f32
    linalg.yield %sum : f32
  } -> tensor<16x16x16x16x16xf32>
  return %result : tensor<16x16x16x16x16xf32>
}

// CHECK: #[[PRODUCER:.+]] = #iree_cpu.lowering_config<vector_common_parallel = [16, 16, 16]>
// CHECK: func.func @batch_mmt4d_rotated_produced_side_pack(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #[[PRODUCER]]
