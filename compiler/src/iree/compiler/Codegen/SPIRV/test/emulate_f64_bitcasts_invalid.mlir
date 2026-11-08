// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-f64-bitcasts))' %s

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @unsupported_rounding(%value: f64) -> f32 attributes {hal.executable.target = #target} {
  // expected-error @+1 {{f64 cast emulation requires round-to-nearest-even}}
  %result = arith.truncf %value toward_zero : f64 to f32
  return %result : f32
}

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @tensor_cast(%value: tensor<2xf32>) -> tensor<2xf64> attributes {hal.executable.target = #target} {
  // expected-error @+1 {{f64 cast emulation requires scalar or vector values}}
  %result = arith.extf %value : tensor<2xf32> to tensor<2xf64>
  return %result : tensor<2xf64>
}
