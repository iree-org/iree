// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-f16-storage))' -verify-diagnostics %s

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_b32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @unsupported_odd(%n: index, %i: index) attributes {hal.executable.target = #executable_target_b32} {
  // expected-error @+1 {{requires a fixed one-dimensional vector of an even number of half elements}}
  %buffer = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?xvector<3xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  %value = memref.load %buffer[%i] : memref<?xvector<3xf16>, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %buffer[%i] : memref<?xvector<3xf16>, #spirv.storage_class<StorageBuffer>>
  return
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_b32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @unsupported_multidimensional(%n: index, %i: index) attributes {hal.executable.target = #executable_target_b32} {
  // expected-error @+1 {{requires a fixed one-dimensional vector of an even number of half elements}}
  %buffer = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?xvector<2x2xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  %value = memref.load %buffer[%i] : memref<?xvector<2x2xf16>, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %buffer[%i] : memref<?xvector<2x2xf16>, #spirv.storage_class<StorageBuffer>>
  return
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_b32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @unsupported_copy(%n: index) attributes {hal.executable.target = #executable_target_b32} {
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  // expected-error @+1 {{accesses a half-vector buffer that cannot be emulated in 32-bit words}}
  memref.copy %in, %out : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>> to memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
  return
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_b32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @unaligned_vector_binding(%n: index, %i: index) attributes {hal.executable.target = #executable_target_b32} {
  %two = arith.constant 2 : index
  // expected-error @+1 {{requires word-aligned binding offsets for 32-bit storage emulation}}
  %buffer = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) offset(%two) : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  %value = memref.load %buffer[%i] : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %buffer[%i] : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
  return
}
