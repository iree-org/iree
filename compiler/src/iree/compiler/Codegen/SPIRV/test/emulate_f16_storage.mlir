// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-f16-storage,canonicalize,cse))' %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-f16-storage,iree-spirv-emulate-f16-storage,canonicalize,cse))' %s | FileCheck %s

// The second RUN line runs the emulation twice: emulating already emulated
// IR must change nothing.

// Neither f16 arithmetic nor 16-bit storage: f16 is computed in f32 and
// stored in 32-bit words.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
func.func @half_storage_b32(%i: index, %j: index) attributes {hal.executable.target = #target} {
  %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %sum = arith.addf %value, %value : f16
  %signed = math.copysign %sum, %value : f16
  memref.store %signed, %out[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @half_storage_b32
// CHECK: hal.interface.binding.subspan {{.+}} binding(0) : memref<8xi32,
// CHECK: memref.load
// CHECK: arith.addf {{.+}} : f32
// CHECK: arith.bitcast {{.+}} : f32 to i32
// CHECK: arith.andi {{.+}} : i16
// CHECK: arith.ori {{.+}} : i16
// CHECK: memref.atomic_rmw andi {{.+}} : (i32, memref<8xi32,
// CHECK: memref.atomic_rmw ori {{.+}} : (i32, memref<8xi32,

// -----

// 16-bit storage without f16 arithmetic still needs f32 computation, and
// f16 storage is emulated in words with it.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
func.func @half_storage_b16(%i: index, %j: index) attributes {hal.executable.target = #target} {
  %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %sum = arith.addf %value, %value : f16
  %signed = math.copysign %sum, %value : f16
  memref.store %signed, %out[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @half_storage_b16
// CHECK: hal.interface.binding.subspan {{.+}} binding(0) : memref<8xi32,
// CHECK: memref.load
// CHECK: arith.addf {{.+}} : f32
// CHECK: arith.bitcast {{.+}} : f32 to i32
// CHECK: arith.andi {{.+}} : i16
// CHECK: arith.ori {{.+}} : i16
// CHECK: memref.atomic_rmw andi {{.+}} : (i32, memref<8xi32,
// CHECK: memref.atomic_rmw ori {{.+}} : (i32, memref<8xi32,

// -----

// f16 arithmetic without 16-bit storage: f16 is stored in 32-bit words.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32|int16, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
func.func @half_storage_fp16_b32(%i: index, %j: index) attributes {hal.executable.target = #target} {
  %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %sum = arith.addf %value, %value : f16
  %signed = math.copysign %sum, %value : f16
  memref.store %signed, %out[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @half_storage_fp16_b32
// CHECK: hal.interface.binding.subspan {{.+}} binding(0) : memref<8xi32,
// CHECK: memref.load
// CHECK: arith.addf {{.+}} : f32
// CHECK: arith.bitcast {{.+}} : f32 to i32
// CHECK: arith.andi {{.+}} : i16
// CHECK: arith.ori {{.+}} : i16
// CHECK: memref.atomic_rmw andi {{.+}} : (i32, memref<8xi32,
// CHECK: memref.atomic_rmw ori {{.+}} : (i32, memref<8xi32,

// -----

// f16 arithmetic and 16-bit storage: nothing is emulated.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32|int16, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
func.func @half_storage_native(%i: index, %j: index) attributes {hal.executable.target = #target} {
  %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %sum = arith.addf %value, %value : f16
  %signed = math.copysign %sum, %value : f16
  memref.store %signed, %out[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @half_storage_native
// CHECK: hal.interface.binding.subspan {{.+}} binding(0) : memref<3x5xf16,
// CHECK: memref.load
// CHECK: arith.addf {{.+}} : f16
// CHECK: math.copysign {{.+}} : f16
// CHECK: memref.store {{.+}} : memref<3x5xf16,

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
// A bitcast round trip must preserve every payload bit, including signalling
// NaNs. This path needs neither numeric conversion nor half-pack intrinsics.
// CHECK-LABEL: func.func @half_payload_bits(
// CHECK-SAME: %[[BITS:.+]]: i16)
// CHECK-NOT: arith.
// CHECK-NOT: spirv.GL.
// CHECK: return %[[BITS]] : i16
func.func @half_payload_bits(%bits: i16) -> i16 attributes {hal.executable.target = #target} {
  %half = arith.bitcast %bits : i16 to f16
  %result = arith.bitcast %half : f16 to i16
  return %result : i16
}

// -----

// CHECK-LABEL: func.func @no_target
// CHECK: arith.addf {{.+}} : f16
func.func @no_target(%a: f16, %b: f16) -> f16 {
  %result = arith.addf %a, %b : f16
  return %result : f16
}

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
// A function without half values needs no emulation pipeline. In particular,
// it must not acquire unrelated math restrictions from another float profile.
// CHECK-LABEL: func.func @no_half_values(
// CHECK: math.fma {{.+}} : f8E5M2
func.func @no_half_values(%a: f8E5M2, %b: f8E5M2, %c: f8E5M2) -> f8E5M2 attributes {hal.executable.target = #target} {
  %result = math.fma %a, %b, %c : f8E5M2
  return %result : f8E5M2
}

// -----

// Calls and function signatures must agree after half storage conversion.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
func.func private @helper(%a: f16) -> f16 attributes {hal.executable.target = #target} {
  %sum = arith.addf %a, %a : f16
  return %sum : f16
}
func.func @caller(%a: f16) -> f16 attributes {hal.executable.target = #target} {
  %r = func.call @helper(%a) : (f16) -> f16
  return %r : f16
}

// CHECK-LABEL: func.func private @helper(
// CHECK-SAME: %[[ARG:.+]]: i16) -> i16
// CHECK: arith.addf {{.+}} : f32
// CHECK: return {{.+}} : i16
// CHECK-LABEL: func.func @caller(
// CHECK-SAME: %[[ARG:.+]]: i16) -> i16
// CHECK: %[[RESULT:.+]] = call @helper(%[[ARG]]) : (i16) -> i16
// CHECK: return %[[RESULT]] : i16

// -----

// f16 arithmetic and 16-bit storage without 16-bit integers: f16 values
// still need no emulation.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
func.func @half_storage_native_without_int16(%i: index, %j: index) attributes {hal.executable.target = #target} {
  %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  %sum = arith.addf %value, %value : f16
  %signed = math.copysign %sum, %value : f16
  memref.store %signed, %out[%i, %j] : memref<3x5xf16, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @half_storage_native_without_int16
// CHECK: hal.interface.binding.subspan {{.+}} binding(0) : memref<3x5xf16,
// CHECK: memref.load
// CHECK: arith.addf {{.+}} : f16
// CHECK: math.copysign {{.+}} : f16
// CHECK: memref.store {{.+}} : memref<3x5xf16,

// -----

// Byte atomics produced by packed writes need words even with native byte storage.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b32|b16|b8, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
func.func @packed_storage_native_half(%i: index, %value: i8, %half: f16) -> f16 attributes {hal.executable.target = #target} {
  %out = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3xi8, #spirv.storage_class<StorageBuffer>>
  %old = memref.atomic_rmw ori %value, %out[%i] : (i8, memref<3xi8, #spirv.storage_class<StorageBuffer>>) -> i8
  %result = arith.addf %half, %half : f16
  return %result : f16
}
// CHECK-LABEL: func.func @packed_storage_native_half(
// CHECK: hal.interface.binding.subspan {{.+}} : memref<1xi32,
// CHECK: memref.atomic_rmw ori {{.+}} : (i32, memref<1xi32,
// CHECK: arith.addf {{.+}} : f16
// CHECK: return {{.+}} : f16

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
func.func @vector_f16_storage(%n: index, %i: index) attributes {hal.executable.target = #executable_target_b32} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = memref.load %0[%i] : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
  %2 = arith.addf %1, %1 : vector<4xf16>
  memref.store %2, %0[%i] : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @vector_f16_storage
// CHECK: %[[BUF:.+]] = hal.interface.binding.subspan {{.+}} : memref<?xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[WORDS:.+]] = memref.load %[[BUF]][{{.+}}] : memref<?xvector<2xi32>,
// CHECK: %[[BITS:.+]] = vector.bitcast %[[WORDS]] : vector<2xi32> to vector<4xi16>
// CHECK: arith.extui %[[BITS]] : vector<4xi16> to vector<4xi32>
// CHECK: arith.addf {{.+}} : vector<4xf32>
// CHECK: %[[RESULT:.+]] = arith.trunci {{.+}} : vector<4xi32> to vector<4xi16>
// CHECK: %[[PACKED:.+]] = vector.bitcast %[[RESULT]] : vector<4xi16> to vector<2xi32>
// CHECK: memref.store %[[PACKED]], %[[BUF]][{{.+}}] : memref<?xvector<2xi32>,

// -----

#executable_target_b16_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32|b16, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @register_bitcasts(%half: vector<2x3xf16>, %bits: i16, %words: vector<2x3xf32>) -> (vector<2x3xi16>, f16, vector<2x6xf16>) attributes {hal.executable.target = #executable_target_b16_fp32} {
  %0 = arith.bitcast %half : vector<2x3xf16> to vector<2x3xi16>
  %1 = arith.bitcast %bits : i16 to f16
  %2 = vector.bitcast %words : vector<2x3xf32> to vector<2x6xf16>
  return %0, %1, %2 : vector<2x3xi16>, f16, vector<2x6xf16>
}

// CHECK-LABEL: func.func @register_bitcasts(
// CHECK-SAME: %[[HALF:.+]]: vector<2x3xi16>, %[[BITS:.+]]: i16, %[[WORDS:.+]]: vector<2x3xf32>)
// CHECK-NOT: arith.
// CHECK-NOT: spirv.GL.
// CHECK: %[[RESULT:.+]] = vector.bitcast %[[WORDS]] : vector<2x3xf32> to vector<2x6xi16>
// CHECK-NEXT: return %[[HALF]], %[[BITS]], %[[RESULT]] : vector<2x3xi16>, i16, vector<2x6xi16>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_b32_fp16 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|fp16|int32|int16, storage = b32, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @native_half_bitcasts(%n: index, %i: index) -> (f16, vector<4xf16>) attributes {hal.executable.target = #executable_target_b32_fp16} {
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?x6xf16, #spirv.storage_class<StorageBuffer>>{%n}
  %1 = memref.load %0[%i, %i] : memref<?x6xf16, #spirv.storage_class<StorageBuffer>>
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>{%n}
  %3 = memref.load %2[%i] : memref<?xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
  return %1, %3 : f16, vector<4xf16>
}

// CHECK-LABEL: func.func @native_half_bitcasts
// CHECK: memref.load {{.+}} : memref<?xi32,
// CHECK: %[[HALF:.+]] = arith.trunci {{.+}} : i32 to i16
// CHECK: %[[BUF:.+]] = hal.interface.binding.subspan {{.+}} : memref<?xvector<2xi32>,
// CHECK: %[[WORDS:.+]] = memref.load %[[BUF]][{{.+}}] : memref<?xvector<2xi32>,
// CHECK: %[[BITS:.+]] = vector.bitcast %[[WORDS]] : vector<2xi32> to vector<4xi16>
// CHECK-NOT: spirv.GL.
// CHECK: return %[[HALF]], %[[BITS]] : i16, vector<4xi16>

// -----

#executable_target_b16_fp32 = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32|b16, subgroup = none,
    subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64],
    max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @emulated_copysign(%magnitude: vector<2x3xf16>, %sign: vector<2x3xf16>) -> vector<2x3xf16> attributes {hal.executable.target = #executable_target_b16_fp32} {
  %0 = math.copysign %magnitude, %sign : vector<2x3xf16>
  return %0 : vector<2x3xf16>
}

// CHECK-LABEL: func.func @emulated_copysign(
// CHECK-SAME: %[[MAG:.+]]: vector<2x3xi16>, %[[SIGN:.+]]: vector<2x3xi16>)
// CHECK-DAG: %[[SIGN_MASK:.+]] = arith.constant dense<-32768> : vector<2x3xi16>
// CHECK-DAG: %[[MAG_MASK:.+]] = arith.constant dense<32767> : vector<2x3xi16>
// CHECK: %[[MAG_BITS:.+]] = arith.andi %[[MAG]], %[[MAG_MASK]] : vector<2x3xi16>
// CHECK: %[[SIGN_BITS:.+]] = arith.andi %[[SIGN]], %[[SIGN_MASK]] : vector<2x3xi16>
// CHECK: %[[RESULT:.+]] = arith.ori %[[MAG_BITS]], %[[SIGN_BITS]] : vector<2x3xi16>
// CHECK-NEXT: return %[[RESULT]] : vector<2x3xi16>

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>

// The original half/i16 bitcast scope also applies when f16 is native and
// integer registers must be emulated. Keep payloads as raw bits in both ways.
func.func @native_half_register_bitcasts(%half: vector<2x3xf16>, %bits: i16) -> (vector<2x3xi16>, vector<2x3xi16>, f16) attributes {hal.executable.target = #target} {
  %0 = arith.bitcast %half : vector<2x3xf16> to vector<2x3xi16>
  %1 = arith.bitcast %bits : i16 to f16
  %2 = vector.bitcast %half : vector<2x3xf16> to vector<2x3xi16>
  return %0, %2, %1 : vector<2x3xi16>, vector<2x3xi16>, f16
}
// CHECK-LABEL: func.func @native_half_register_bitcasts(
// CHECK-SAME: %[[HALVES:[a-zA-Z0-9_]+]]: vector<2x3xf16>, %[[BITS:[a-zA-Z0-9_]+]]: i16
// CHECK: vector.extract %[[HALVES]][0, 0] : f16 from vector<2x3xf16>
// CHECK: vector.bitcast {{.+}} : vector<2xf16> to vector<1xi32>
// CHECK: arith.extui %[[BITS]] : i16 to i32
// CHECK: vector.bitcast {{.+}} : vector<1xi32> to vector<2xf16>
// CHECK: return {{.+}} : vector<2x3xi16>, vector<2x3xi16>, f16
