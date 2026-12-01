// RUN: iree-opt --pass-pipeline='builtin.module(iree-llvmcpu-select-lowering-strategy)' --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline='builtin.module(iree-llvmcpu-select-lowering-strategy,func.func(iree-llvmcpu-lower-executable-target))' --split-input-file %s | FileCheck %s --check-prefix=LOWER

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
    %exp = math.exp %sum : f32
    linalg.yield %exp : f32
  } -> tensor<8x1x16x16x16xf32>
  return %result : tensor<8x1x16x16x16xf32>
}

// CHECK-DAG: #[[ROOT:.+]] = #iree_cpu.lowering_config<distribution = [1, 1, 1, 0, 0, 0, 0], vector_common_parallel = [1, 1, 1, 0, 16, 16, 0], vector_reduction = [0, 0, 0, 1, 0, 0, 1]>
// CHECK-DAG: #[[PACK:.+]] = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 1]>
// CHECK: func.func @batch_mmt4d_rotated_side_pack(
// CHECK: linalg.batch_mmt4d
// CHECK-SAME: lowering_config = #[[ROOT]]
// CHECK: linalg.pack
// CHECK-SAME: lowering_config = #[[PACK]]
// LOWER-LABEL: func.func @batch_mmt4d_rotated_side_pack(
// LOWER: math.exp {{.*}} : vector<16x16xf32>

// -----

// The same pack now reads a compute result in source coordinates.
#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu_features = "+avx512f", native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf", ukernels = "all"}>
#source_identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#identity = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
func.func @batch_mmt4d_rotated_produced_side_pack(%lhs: tensor<8x1x2048x16x1xf32>, %rhs: tensor<8x16x2048x16x1xf32>, %side: tensor<256x8x16xf32>, %acc: tensor<8x1x16x16x16xf32>) -> tensor<8x1x16x16x16xf32> attributes {hal.executable.target = #target} {
  %root = linalg.batch_mmt4d ins(%lhs, %rhs : tensor<8x1x2048x16x1xf32>, tensor<8x16x2048x16x1xf32>) outs(%acc : tensor<8x1x16x16x16xf32>) -> tensor<8x1x16x16x16xf32>
  %empty = tensor.empty() : tensor<8x1x16x16x16xf32>
  %side_empty = tensor.empty() : tensor<256x8x16xf32>
  %produced = linalg.generic {indexing_maps = [#source_identity, #source_identity], iterator_types = ["parallel", "parallel", "parallel"]} ins(%side : tensor<256x8x16xf32>) outs(%side_empty : tensor<256x8x16xf32>) {
  ^bb0(%value: f32, %out: f32):
    %abs = math.absf %value : f32
    linalg.yield %abs : f32
  } -> tensor<256x8x16xf32>
  %pack = linalg.pack %produced outer_dims_perm = [1, 2, 0] inner_dims_pos = [0, 2] inner_tiles = [16, 16] into %empty : tensor<256x8x16xf32> -> tensor<8x1x16x16x16xf32>
  %result = linalg.generic {indexing_maps = [#identity, #identity, #identity], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%root, %pack : tensor<8x1x16x16x16xf32>, tensor<8x1x16x16x16xf32>) outs(%empty : tensor<8x1x16x16x16xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %sum = arith.addf %a, %b : f32
    %exp = math.exp %sum : f32
    linalg.yield %exp : f32
  } -> tensor<8x1x16x16x16xf32>
  return %result : tensor<8x1x16x16x16xf32>
}

// CHECK-DAG: #[[ROOT:.+]] = #iree_cpu.lowering_config<distribution = [1, 1, 1, 0, 0, 0, 0], vector_common_parallel = [1, 1, 1, 0, 16, 16, 0], vector_reduction = [0, 0, 0, 1, 0, 0, 1]>
// CHECK-DAG: #[[PRODUCER:.+]] = #iree_cpu.lowering_config<vector_common_parallel = [16, 1, 16]>
// CHECK-DAG: #[[PACK:.+]] = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 1]>
// CHECK: func.func @batch_mmt4d_rotated_produced_side_pack(
// CHECK: linalg.batch_mmt4d
// CHECK-SAME: lowering_config = #[[ROOT]]
// CHECK: %[[SIDE:.+]] = linalg.generic
// CHECK-SAME: lowering_config = #[[PRODUCER]]
// CHECK: linalg.pack %[[SIDE]]
// CHECK-SAME: lowering_config = #[[PACK]]
// LOWER-LABEL: func.func @batch_mmt4d_rotated_produced_side_pack(
// LOWER: math.exp {{.*}} : vector<16x16xf32>
