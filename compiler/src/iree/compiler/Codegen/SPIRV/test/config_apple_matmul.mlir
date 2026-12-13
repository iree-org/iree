// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(func.func(iree-codegen-gpu-generalize-named-ops),iree-spirv-select-lowering-strategy-pass)' %s | FileCheck %s

#executable_target_metal_msl_fb = #hal.executable.target<"metal-spirv", "metal-msl-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "apple", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|fp16|int64|int32|int16|int8, storage = b64|b32|b16|b8,
    subgroup = shuffle|arithmetic, dot = dp4xi8toi32,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 32768,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @matmul_1024x3072x768(%lhs: tensor<1024x768xf32>, %rhs: tensor<768x3072xf32>) -> tensor<1024x3072xf32> attributes {hal.executable.target = #executable_target_metal_msl_fb} {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<1024x3072xf32>
  %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<1024x3072xf32>) -> tensor<1024x3072xf32>
  %2 = linalg.matmul ins(%lhs, %rhs : tensor<1024x768xf32>, tensor<768x3072xf32>) outs(%1 : tensor<1024x3072xf32>) -> tensor<1024x3072xf32>
  return %2 : tensor<1024x3072xf32>
}

//  CHECK-DAG: #[[CONFIG:.+]] = #iree_codegen.lowering_config<tile_sizes = {{\[}}[64, 64, 16]{{\]}}>
//  CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.spirv_pipeline<MatmulPromoteVectorize> workgroup_size = [16, 8, 1], {pipeline_depth = 1 : i64, store_stage = 1 : i64}>
//      CHECK: func.func @matmul_1024x3072x768(
// CHECK-SAME:     translation_info = #[[TRANSLATION]]
//      CHECK:   linalg.generic
// CHECK-SAME:       lowering_config = #[[CONFIG]]

// -----

#executable_target_metal_msl_fb = #hal.executable.target<"metal-spirv", "metal-msl-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "apple", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|fp16|int64|int32|int16|int8, storage = b64|b32|b16|b8,
    subgroup = shuffle|arithmetic, dot = dp4xi8toi32,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 32768,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @matmul_1024x3072x768_f16(%lhs: tensor<1024x768xf16>, %rhs: tensor<768x3072xf16>) -> tensor<1024x3072xf16> attributes {hal.executable.target = #executable_target_metal_msl_fb} {
  %cst = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<1024x3072xf16>
  %1 = linalg.fill ins(%cst : f16) outs(%0 : tensor<1024x3072xf16>) -> tensor<1024x3072xf16>
  %2 = linalg.matmul ins(%lhs, %rhs : tensor<1024x768xf16>, tensor<768x3072xf16>) outs(%1 : tensor<1024x3072xf16>) -> tensor<1024x3072xf16>
  return %2 : tensor<1024x3072xf16>
}

//  CHECK-DAG: #[[CONFIG:.+]] = #iree_codegen.lowering_config<tile_sizes = {{\[}}[64, 128, 16]{{\]}}>
//  CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.spirv_pipeline<MatmulPromoteVectorize> workgroup_size = [16, 8, 1], {pipeline_depth = 1 : i64, store_stage = 1 : i64}>
//      CHECK: func.func @matmul_1024x3072x768_f16(
// CHECK-SAME:     translation_info = #[[TRANSLATION]]
//      CHECK:   linalg.generic
// CHECK-SAME:       lowering_config = #[[CONFIG]]

// -----

#executable_target_metal_msl_fb = #hal.executable.target<"metal-spirv", "metal-msl-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "apple", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|fp16|int64|int32|int16|int8, storage = b64|b32|b16|b8,
    subgroup = shuffle|arithmetic, dot = dp4xi8toi32,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 32768,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @batch_matmul_12x1024x1024x64(%lhs: tensor<12x1024x64xf32>, %rhs: tensor<12x64x1024xf32>) -> tensor<12x1024x1024xf32> attributes {hal.executable.target = #executable_target_metal_msl_fb} {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<12x1024x1024xf32>
  %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<12x1024x1024xf32>) -> tensor<12x1024x1024xf32>
  %2 = linalg.batch_matmul ins(%lhs, %rhs : tensor<12x1024x64xf32>, tensor<12x64x1024xf32>) outs(%1 : tensor<12x1024x1024xf32>) -> tensor<12x1024x1024xf32>
  return %2 : tensor<12x1024x1024xf32>
}

//  CHECK-DAG: #[[CONFIG:.+]] = #iree_codegen.lowering_config<tile_sizes = {{\[}}[1, 64, 64, 16]{{\]}}>
//  CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.spirv_pipeline<MatmulPromoteVectorize> workgroup_size = [16, 8, 1], {pipeline_depth = 1 : i64, store_stage = 1 : i64}>
//      CHECK: func.func @batch_matmul_12x1024x1024x64(
// CHECK-SAME:     translation_info = #[[TRANSLATION]]
//      CHECK:   linalg.generic
// CHECK-SAME:       lowering_config = #[[CONFIG]]
