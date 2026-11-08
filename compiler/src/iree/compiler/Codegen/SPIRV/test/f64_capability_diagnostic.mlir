// RUN: not iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-f64-storage))' %s 2>&1 | \
// RUN:   FileCheck %s

#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @composite_f64(%scale: f64, %value: vector<2x3xf64>) -> vector<2x3xf64> attributes {hal.executable.target = #executable_target_fp32} {
  %0 = vector.broadcast %scale : f64 to vector<2x3xf64> loc("composite torch.quantize_per_channel (fbgemm_scalar_f32_v1)"("model.mlir":12:5))
  %1 = arith.mulf %value, %0 : vector<2x3xf64> loc("composite torch.quantize_per_channel (fbgemm_scalar_f32_v1)"("model.mlir":12:5))
  return %1 : vector<2x3xf64>
}

// CHECK: model.mlir:12:5: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK: note: from composite torch.quantize_per_channel (fbgemm_scalar_f32_v1)

// -----

#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @plain_f64(%a: vector<3x5xf64>, %b: vector<3x5xf64>) -> vector<3x5xf64> attributes {hal.executable.target = #executable_target_fp32} {
  %0 = arith.divf %a, %b : vector<3x5xf64> loc("plain.mlir":3:7)
  return %0 : vector<3x5xf64>
}

// CHECK: plain.mlir:3:7: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK-NOT: note: from composite

// -----

// A constant cloned into the dispatch and its extract carry no composite
// location; the diagnostic reports at the multiply.

#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @constant_scales(%index: index, %value: f64) -> f64 attributes {hal.executable.target = #executable_target_fp32} {
  %scales = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf64> loc(unknown)
  %c1 = arith.constant 1 : index
  %scale = tensor.extract %scales[%c1, %index] : tensor<2x3xf64> loc("dispatch.mlir":8:3)
  %0 = arith.mulf %value, %scale : f64 loc("composite torch.dequantize (fbgemm_scalar_f32_v1)"("model.mlir":20:9))
  return %0 : f64
}

// CHECK: model.mlir:20:9: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK: note: from composite torch.dequantize (fbgemm_scalar_f32_v1)

// -----

// A stored f64 product reports at the multiply, which carries the composite.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @stored_product(%n: index, %i: index, %j: index, %a: f64, %b: f64) attributes {hal.executable.target = #executable_target_fp32} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?x7xf64, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = arith.mulf %a, %b : f64 loc("composite quantized_decomposed.dequantize_per_channel (pt2e_decomposed_v1)"("model.mlir":31:4))
  memref.store %1, %0[%i, %j] : memref<?x7xf64, #spirv.storage_class<StorageBuffer>> loc("dispatch.mlir":2:6)
  return
}

// CHECK: model.mlir:31:4: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK: note: from composite quantized_decomposed.dequantize_per_channel (pt2e_decomposed_v1)

// -----

// A loaded f64 that feeds arithmetic reports at the arithmetic.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @loaded_sum(%n: index, %i: index, %j: index) -> f64 attributes {hal.executable.target = #executable_target_fp32} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?x11xf64, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = memref.load %0[%i, %j] : memref<?x11xf64, #spirv.storage_class<StorageBuffer>> loc("sum.mlir":2:8)
  %2 = arith.addf %1, %1 : f64 loc("composite torch.dequantize (fbgemm_scalar_f32_v1)"("sum.mlir":3:8))
  return %2 : f64
}

// CHECK: sum.mlir:3:8: error: requires 64-bit float arithmetic, which target 'vp_android_baseline_2022' lacks (the Float64 capability)
// CHECK: note: from composite torch.dequantize (fbgemm_scalar_f32_v1)
