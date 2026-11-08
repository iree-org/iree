// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-f64-bitcasts))' %s | \
// RUN:   FileCheck %s

#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @widened_bits(%value: vector<2x3xf32>, %bits: vector<3x2xi64>) -> (vector<2x3xi64>, vector<3x2xf32>) attributes {hal.executable.target = #executable_target_fp32} {
  %wide = arith.extf %value : vector<2x3xf32> to vector<2x3xf64>
  %0 = arith.bitcast %wide : vector<2x3xf64> to vector<2x3xi64>
  %double = arith.bitcast %bits : vector<3x2xi64> to vector<3x2xf64>
  %1 = arith.truncf %double : vector<3x2xf64> to vector<3x2xf32>
  return %0, %1 : vector<2x3xi64>, vector<3x2xf32>
}

// CHECK-LABEL: func.func @widened_bits
//   CHECK-NOT:   f64
//       CHECK:   arith.bitcast %{{.+}} : vector<2x3xf32> to vector<2x3xi32>
//       CHECK:   math.ctlz
//       CHECK:   arith.bitcast %{{.+}} : vector<3x2xi32> to vector<3x2xf32>
//   CHECK-NOT:   f64
//       CHECK:   return

// -----

#executable_target_fp64 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp64|fp32|int64|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @native_f64(%value: f32) -> i64 attributes {hal.executable.target = #executable_target_fp64} {
  %wide = arith.extf %value : f32 to f64
  %0 = arith.bitcast %wide : f64 to i64
  return %0 : i64
}

// CHECK-LABEL: func.func @native_f64
//       CHECK:   arith.extf %{{.+}} : f32 to f64
//       CHECK:   arith.bitcast %{{.+}} : f64 to i64

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @f64_storage(%n: index, %i: index, %j: index) attributes {hal.executable.target = #executable_target_fp32} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>{%n}
  %2 = memref.load %0[%i, %j] : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>
  %3 = arith.truncf %2 : f64 to f32
  %4 = arith.addf %3, %3 : f32
  %5 = arith.extf %4 : f32 to f64
  memref.store %5, %1[%j, %i] : memref<?x5xf64, #spirv.storage_class<StorageBuffer>>
  return
}

// f64 buffers keep their eight-byte elements as i64 bit patterns.
//
// CHECK-LABEL: func.func @f64_storage
//       CHECK:   %[[IN:.+]] = hal.interface.binding.subspan {{.+}} binding(0) : memref<?x5xi64, #spirv.storage_class<StorageBuffer>>
//       CHECK:   %[[OUT:.+]] = hal.interface.binding.subspan {{.+}} binding(1) : memref<?x5xi64, #spirv.storage_class<StorageBuffer>>
//       CHECK:   %[[BITS:.+]] = memref.load %[[IN]]
//       CHECK:   arith.bitcast %{{.+}} : i32 to f32
//       CHECK:   arith.addf
//       CHECK:   math.ctlz
//       CHECK:   memref.store %{{.+}}, %[[OUT]]{{.+}} : memref<?x5xi64, #spirv.storage_class<StorageBuffer>>
//   CHECK-NOT:   f64

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @complex_f64_storage(%n: index, %i: index, %j: index) attributes {hal.executable.target = #executable_target_fp32} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?x3xcomplex<f64>, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<?x3xcomplex<f64>, #spirv.storage_class<StorageBuffer>>{%n}
  %2 = memref.load %0[%i, %j] : memref<?x3xcomplex<f64>, #spirv.storage_class<StorageBuffer>>
  %re = complex.re %2 : complex<f64>
  %im = complex.im %2 : complex<f64>
  %re32 = arith.truncf %re : f64 to f32
  %im32 = arith.truncf %im : f64 to f32
  %3 = arith.extf %im32 : f32 to f64
  %4 = arith.extf %re32 : f32 to f64
  %5 = complex.create %3, %4 : complex<f64>
  memref.store %5, %1[%j, %i] : memref<?x3xcomplex<f64>, #spirv.storage_class<StorageBuffer>>
  return
}

// A complex<f64> element is four 32-bit words: low and high of each part.
//
// CHECK-LABEL: func.func @complex_f64_storage
//       CHECK:   %[[IN:.+]] = hal.interface.binding.subspan {{.+}} binding(0) : memref<?x3xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   %[[OUT:.+]] = hal.interface.binding.subspan {{.+}} binding(1) : memref<?x3xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   memref.load %[[IN]]
//       CHECK:   memref.store %{{.+}}, %[[OUT]]{{.+}} : memref<?x3xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//   CHECK-NOT:   f64

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @complex_f64_equal_parts(%n: index, %i: index, %j: index, %a: f32) attributes {hal.executable.target = #executable_target_fp32} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?x7xcomplex<f64>, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = arith.extf %a : f32 to f64
  %2 = complex.create %1, %1 : complex<f64>
  memref.store %2, %0[%i, %j] : memref<?x7xcomplex<f64>, #spirv.storage_class<StorageBuffer>>
  %3 = arith.negf %a : f32
  %4 = arith.extf %3 : f32 to f64
  %5 = complex.create %4, %4 : complex<f64>
  memref.store %5, %0[%j, %i] : memref<?x7xcomplex<f64>, #spirv.storage_class<StorageBuffer>>
  return
}

// One widened value as both parts erases its producers once.
//
// CHECK-LABEL: func.func @complex_f64_equal_parts
//       CHECK:   %[[OUT:.+]] = hal.interface.binding.subspan {{.+}} binding(0) : memref<?x7xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   memref.store %{{.+}}, %[[OUT]]{{.+}} : memref<?x7xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   memref.store %{{.+}}, %[[OUT]]{{.+}} : memref<?x7xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//   CHECK-NOT:   f64
