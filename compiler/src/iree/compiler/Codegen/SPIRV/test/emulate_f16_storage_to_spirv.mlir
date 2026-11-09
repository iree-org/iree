// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(hal.executable(hal.executable.variant(builtin.module(func.func(iree-spirv-vectorize-load-store),iree-codegen-flatten-memref-subspan,func.func(iree-spirv-emulate-f16-storage,iree-lower-affine,canonicalize,cse),iree-spirv-convert-gpu-target,iree-convert-to-spirv))))' %s | FileCheck %s

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_b32 {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero {in_bounds = [true]} : memref<16xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i] {in_bounds = [true]} : vector<4xf16>, memref<16xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_b16 {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero {in_bounds = [true]} : memref<16xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i] {in_bounds = [true]} : vector<4xf16>, memref<16xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32|int16, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_fp16_b32 {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero {in_bounds = [true]} : memref<16xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i] {in_bounds = [true]} : vector<4xf16>, memref<16xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32|int16, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_native {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero {in_bounds = [true]} : memref<16xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i] {in_bounds = [true]} : vector<4xf16>, memref<16xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_offset_two {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %offset = arith.constant 2 : index
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) offset(%offset) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero {in_bounds = [true]} : memref<16xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i] {in_bounds = [true]} : vector<4xf16>, memref<16xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// CHECK-LABEL: hal.executable private @half_storage_b32
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<8 x i32, stride=4>
// CHECK: spirv.FAdd
// CHECK-LABEL: hal.executable private @half_storage_b16
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<8 x i32, stride=4>
// CHECK: spirv.FAdd
// CHECK-LABEL: hal.executable private @half_storage_fp16_b32
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<8 x i32, stride=4>
// CHECK: spirv.FAdd
// CHECK-LABEL: hal.executable private @half_storage_native
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<4 x vector<4xf16>, stride=8>
// CHECK: spirv.FAdd
// CHECK-LABEL: hal.executable private @half_storage_offset_two
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<9 x i32, stride=4>
// CHECK: spirv.FAdd

// -----

// Three masked lanes occupy exactly two words; the fourth lane must not store.
#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_masked_tail {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %three = arith.constant 3 : index
        %mask = vector.create_mask %three : vector<4xi1>
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<3xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<3xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero, %mask {in_bounds = [true]} : memref<3xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i], %mask {in_bounds = [true]} : vector<4xf16>, memref<3xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}


// CHECK-LABEL: hal.executable private @half_storage_masked_tail
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<2 x i32, stride=4>
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<2 x i32, stride=4>
// CHECK-NOT: !spirv.ptr<vector<
// CHECK: spirv.AtomicAnd
// CHECK: spirv.AtomicOr
// CHECK: spirv.AtomicAnd
// CHECK: spirv.AtomicOr
// CHECK: spirv.AtomicAnd
// CHECK: spirv.AtomicOr
// CHECK-NOT: spirv.Atomic
// CHECK: spirv.Return

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_storage_native_without_int16 {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %zero = arith.constant 0.0 : f16
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %value = vector.transfer_read %in[%i], %zero {in_bounds = [true]} : memref<16xf16, #spirv.storage_class<StorageBuffer>>, vector<4xf16>
        %sum = arith.addf %value, %value : vector<4xf16>
        vector.transfer_write %sum, %out[%i] {in_bounds = [true]} : vector<4xf16>, memref<16xf16, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}


// CHECK-LABEL: hal.executable private @half_storage_native_without_int16
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<4 x vector<4xf16>, stride=8>
// CHECK: spirv.FAdd

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|int32, storage = b32, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @half_vector_storage_b32 {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<4xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<4xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
        %value = memref.load %in[%i] : memref<4xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
        %sum = arith.addf %value, %value : vector<4xf16>
        memref.store %sum, %out[%i] : memref<4xvector<4xf16>, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}


// CHECK-LABEL: hal.executable private @half_vector_storage_b32
// CHECK: spirv.GlobalVariable {{.+}}!spirv.array<4 x vector<2xi32>, stride=8>
// CHECK: spirv.Load {{.+}} : vector<2xi32>
// CHECK: spirv.FAdd
// CHECK: spirv.Store {{.+}} : vector<2xi32>

// -----

#target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [32], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
hal.executable private @native_half_register_bitcasts {
  hal.executable.variant @vulkan target(#target) {
    hal.executable.export public @kernel layout(#layout) <workgroup_size = [1: index, 1: index, 1: index]>
    builtin.module {
      func.func @kernel() attributes {hal.executable.target = #target} {
        %i = arith.constant 0 : index
        %in = hal.interface.binding.subspan layout(#layout) binding(0) : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %out = hal.interface.binding.subspan layout(#layout) binding(1) : memref<16xi32, #spirv.storage_class<StorageBuffer>>
        %value = memref.load %in[%i] : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        %bits = arith.bitcast %value : f16 to i16
        %wide = arith.extui %bits : i16 to i32
        %one = arith.constant 1 : i16
        %flipped = arith.xori %bits, %one : i16
        %half = arith.bitcast %flipped : i16 to f16
        memref.store %half, %in[%i] : memref<16xf16, #spirv.storage_class<StorageBuffer>>
        memref.store %wide, %out[%i] : memref<16xi32, #spirv.storage_class<StorageBuffer>>
        return
      }
    }
  }
}

// Bitcasts use complete words, with no f16/i32 width mismatch or floating
// conversion that could alter a NaN payload. Both native directions remain.
// CHECK-LABEL: hal.executable private @native_half_register_bitcasts
// CHECK: spirv.Bitcast {{.+}} : vector<2xf16> to i32
// CHECK: spirv.BitwiseXor
// CHECK: spirv.Bitcast {{.+}} : i32 to vector<2xf16>
// CHECK: spirv.Store
// CHECK: spirv.Return
