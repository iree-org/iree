// RUN: iree-opt --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-i64))' %s

// Capability selection requires a declared target, including in standalone use.
// expected-error @+1 {{requires a GPU target for integer capability selection}}
func.func @negative_missing_target(%value: i64) -> i64 {
  return %value : i64
}

// -----

// Final tensor lowering handles constants. A nonconstant i64 tensor must be
// rejected instead of leaving an unresolved conversion to word storage.
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @negative_nonconstant_i64_tensor(%table: tensor<2xi64>, %index: index) -> index attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  // expected-error @+1 {{failed to legalize operation 'tensor.extract'}}
  %value = tensor.extract %table[%index] : tensor<2xi64>
  %result = arith.index_cast %value : i64 to index
  return %result : index
}
