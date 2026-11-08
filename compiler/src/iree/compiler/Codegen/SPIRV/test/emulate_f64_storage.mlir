// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-spirv-emulate-f64-storage))" %s | FileCheck %s

#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>

#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
// CHECK-LABEL: func.func @binding_storage
// CHECK: %[[IN:.+]] = hal.interface.binding.subspan {{.+}} binding(0){{.*}}: memref<?x5xi64, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[OUT:.+]] = hal.interface.binding.subspan {{.+}} binding(1){{.*}}: memref<?x5xi64, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[BITS:.+]] = memref.load %[[IN]]
// CHECK: memref.store %[[BITS]], %[[OUT]]
// CHECK-NOT: f64
func.func @binding_storage(%n: index, %i: index, %j: index) attributes {hal.executable.target = #executable_target_fp32} {
  %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>{%n}
  %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>{%n}
  %value = memref.load %in[%i, %j] : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>
  %bits = arith.bitcast %value : f64 to i64
  %copy = arith.bitcast %bits : i64 to f64
  memref.store %copy, %out[%j, %i] : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>
  return
}

// -----

#executable_target_fp64 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp64|fp32|int64|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>

// CHECK-LABEL: func.func @native_f64
// CHECK-SAME: memref<?xf64>
// CHECK: arith.addf
func.func @native_f64(%buffer: memref<?xf64>, %i: index) attributes {hal.executable.target = #executable_target_fp64} {
  %a = memref.load %buffer[%i] : memref<?xf64>
  %sum = arith.addf %a, %a : f64
  memref.store %sum, %buffer[%i] : memref<?xf64>
  return
}

// -----

// CHECK-LABEL: func.func @unknown_target
// CHECK-SAME: memref<?xf64>
// CHECK: arith.addf
func.func @unknown_target(%buffer: memref<?xf64>, %i: index) {
  %a = memref.load %buffer[%i] : memref<?xf64>
  %sum = arith.addf %a, %a : f64
  memref.store %sum, %buffer[%i] : memref<?xf64>
  return
}
