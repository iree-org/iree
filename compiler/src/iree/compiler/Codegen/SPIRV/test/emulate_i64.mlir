// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-i64))' %s | \
// RUN:   FileCheck %s

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @buffer_types() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %c1_i64 = arith.constant 1 : i64
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %3 = memref.load %0[%c0] : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %4 = memref.load %1[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %5 = arith.addi %4, %c1_i64 : i64
  memref.store %5, %2[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// Check that without the Int64 capability emulation produces expected i32 ops.
//
// CHECK-LABEL: func.func @buffer_types
//       CHECK:   [[REF_I64_0:%.+]] = hal.interface.binding.subspan layout({{.+}}) binding(1) : memref<8xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   [[REF_I64_1:%.+]] = hal.interface.binding.subspan layout({{.+}}) binding(2) : memref<8xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   [[VI64:%.+]]      = memref.load [[REF_I64_0]][{{%.+}}] : memref<8xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   {{%.+}}           = arith.addui_extended {{%.+}}, {{%.+}} : i32, i1
//       CHECK:   memref.store {{%.+}}, [[REF_I64_1]][{{%.+}}] : memref<8xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   return

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @splat_i64_with_assume() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
  %1 = arith.extui %0 : i32 to i64
  %2 = util.assume.int %1[<umin = 1, umax = 1>, <umin = 2, umax = 2, udiv = 2>, <umin = 1, umax = 1>, <umin = 2, umax = 2, udiv = 2>, <umin = 1, umax = 1>] : i64
  %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(Indirect) : memref<?xi64, #spirv.storage_class<StorageBuffer>>{%c1}
  memref.store %2, %3[%c0] : memref<?xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// Check that assume operations that annonatate i64 values which were really only
// 32 bits become assumptions on the underlying values
// CHECK-LABEL: func.func @splat_i64_with_assume
// CHECK: %[[PUSH_CONST:.+]] = hal.interface.constant.load
// CHECK: %[[ASSUME:.+]] = util.assume.int %[[PUSH_CONST]]
// CHECK: %[[ASSUME_EXT:.+]] = vector.insert %[[ASSUME]], %{{.*}}[0]
// CHECK: memref.store %[[ASSUME_EXT]]

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @emulate_1d_vector() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c95232 = arith.constant 95232 : index
  %c32 = arith.constant 32 : index
  %c0 = arith.constant 0 : index
  %c36864 = arith.constant 36864 : index
  %c1523712 = arith.constant 1523712 : index
  %c96 = arith.constant 96 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>{%c96}
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c1523712) : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>{%c36864}
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>{%c36864}
  %workgroup_id_x = hal.interface.workgroup.id[0] : index
  %workgroup_id_y = hal.interface.workgroup.id[1] : index
  %thread_id_x = gpu.thread_id x
  %3 = arith.muli %workgroup_id_x, %c32 : index
  %4 = arith.addi %thread_id_x, %3 : index
  %5 = memref.load %0[%4] : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
  %6 = arith.extsi %5 : vector<4xi32> to vector<4xi64>
  %7 = arith.extui %5 : vector<4xi32> to vector<4xi64>
  %8 = arith.muli %6, %7 : vector<4xi64>
  %9 = arith.addi %6, %8 : vector<4xi64>
  %10 = arith.trunci %9 : vector<4xi64> to vector<4xi32>
  %11 = arith.muli %workgroup_id_y, %c96 : index
  %12 = arith.addi %4, %11 : index
  %13 = arith.addi %12, %c95232 : index
  memref.store %10, %2[%13] : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
  return
}

// Check that i64 emulation handles 1-D vector ops and does not introduce
// 2-D vectors.
//
// CHECK-LABEL: func.func @emulate_1d_vector
//       CHECK:   [[LOAD:%.+]]     = memref.load {{%.+}}[{{%.+}}] : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   {{%.+}}, {{%.+}} = arith.mului_extended {{%.+}}, {{%.+}} : vector<4xi32>
//       CHECK:   {{%.+}}, {{%.+}} = arith.addui_extended {{%.+}}, {{%.+}} : vector<4xi32>, vector<4xi1>
//       CHECK:   memref.store {{%.+}}, {{%.+}}[{{%.+}}] : memref<?xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
//       CHECK:   return

// CHECK-LABEL: func.func @broadcast_i64_1
// CHECK: %[[PAIR1:.*]] = memref.load {{.*}} : memref<1xvector<2xi32>
// CHECK: %[[LOW1:.*]] = vector.extract_strided_slice %[[PAIR1]] offsets = [0], sizes = [1], strides = [1] : vector<2xi32> to vector<1xi32>
// CHECK: vector.store %[[LOW1]],
func.func @broadcast_i64_1() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<1xi32, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %broadcast = vector.broadcast %value : i64 to vector<1xi64>
  %low = arith.trunci %broadcast : vector<1xi64> to vector<1xi32>
  vector.store %low, %dst[%c0] : memref<1xi32, #spirv.storage_class<StorageBuffer>>, vector<1xi32>
  return
}

// CHECK-LABEL: func.func @broadcast_i64_2
// CHECK: %[[PAIR2:.*]] = memref.load {{.*}} : memref<1xvector<2xi32>
// CHECK: %[[LOW2:.*]] = vector.extract_strided_slice %[[PAIR2]] offsets = [0], sizes = [1], strides = [1] : vector<2xi32> to vector<1xi32>
// CHECK: %[[BROADCAST2:.*]] = vector.broadcast %[[LOW2]] : vector<1xi32> to vector<2xi32>
// CHECK: vector.store %[[BROADCAST2]],
func.func @broadcast_i64_2() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<2xi32, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %broadcast = vector.broadcast %value : i64 to vector<2xi64>
  %low = arith.trunci %broadcast : vector<2xi64> to vector<2xi32>
  vector.store %low, %dst[%c0] : memref<2xi32, #spirv.storage_class<StorageBuffer>>, vector<2xi32>
  return
}

// CHECK-LABEL: func.func @broadcast_i64_4
// CHECK: %[[PAIR4:.*]] = memref.load {{.*}} : memref<1xvector<2xi32>
// CHECK: %[[LOW4:.*]] = vector.extract_strided_slice %[[PAIR4]] offsets = [0], sizes = [1], strides = [1] : vector<2xi32> to vector<1xi32>
// CHECK: %[[BROADCAST4:.*]] = vector.broadcast %[[LOW4]] : vector<1xi32> to vector<4xi32>
// CHECK: vector.store %[[BROADCAST4]],
func.func @broadcast_i64_4() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<4xi32, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %broadcast = vector.broadcast %value : i64 to vector<4xi64>
  %low = arith.trunci %broadcast : vector<4xi64> to vector<4xi32>
  vector.store %low, %dst[%c0] : memref<4xi32, #spirv.storage_class<StorageBuffer>>, vector<4xi32>
  return
}

// CHECK-LABEL: func.func @broadcast_i64_2_3
// CHECK: %[[PAIR2_3:.*]] = memref.load {{.*}} : memref<1xvector<2xi32>
// CHECK: %[[LOW2_3:.*]] = vector.extract_strided_slice %[[PAIR2_3]] offsets = [0], sizes = [1], strides = [1] : vector<2xi32> to vector<1xi32>
// CHECK: %[[BROADCAST2_3:.*]] = vector.broadcast %[[LOW2_3]] : vector<1xi32> to vector<2x3xi32>
// CHECK: vector.store %[[BROADCAST2_3]],
func.func @broadcast_i64_2_3() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<2x3xi32, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %broadcast = vector.broadcast %value : i64 to vector<2x3xi64>
  %low = arith.trunci %broadcast : vector<2x3xi64> to vector<2x3xi32>
  vector.store %low, %dst[%c0, %c0] : memref<2x3xi32, #spirv.storage_class<StorageBuffer>>, vector<2x3xi32>
  return
}

// CHECK-LABEL: func.func @broadcast_vector_i64
// CHECK: %[[VALUE:.*]] = vector.load {{.*}}, vector<1xi32>
// CHECK: %[[BROADCAST:.*]] = vector.broadcast %[[VALUE]] : vector<1xi32> to vector<2xi32>
// CHECK: vector.store %[[BROADCAST]],
func.func @broadcast_vector_i64() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi32, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<2xi32, #spirv.storage_class<StorageBuffer>>
  %value = vector.load %src[%c0] : memref<1xi32, #spirv.storage_class<StorageBuffer>>, vector<1xi32>
  %wide = arith.extui %value : vector<1xi32> to vector<1xi64>
  %broadcast = vector.broadcast %wide : vector<1xi64> to vector<2xi64>
  %low = arith.trunci %broadcast : vector<2xi64> to vector<2xi32>
  vector.store %low, %dst[%c0] : memref<2xi32, #spirv.storage_class<StorageBuffer>>, vector<2xi32>
  return
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int64|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @no_emulation() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %c1_i64 = arith.constant 1 : i64
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %3 = memref.load %0[%c0] : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %4 = memref.load %1[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %5 = arith.addi %4, %c1_i64 : i64
  memref.store %5, %2[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// Check that with the Int64 capability we do not emulate i64 ops.
//
// CHECK-LABEL: func.func @no_emulation
//       CHECK:   [[CST1:%.+]]      = arith.constant 1 : i64
//       CHECK:   [[REF_I32:%.+]]   = hal.interface.binding.subspan layout({{.+}}) binding(0) : memref<8xi32, #spirv.storage_class<StorageBuffer>>
//       CHECK:   [[REF_I64_0:%.+]] = hal.interface.binding.subspan layout({{.+}}) binding(1) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
//       CHECK:   [[REF_I64_1:%.+]] = hal.interface.binding.subspan layout({{.+}}) binding(2) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
//       CHECK:   [[VI32:%.+]]      = memref.load [[REF_I32]][{{%.+}}] : memref<8xi32, #spirv.storage_class<StorageBuffer>>
//       CHECK:   [[VI64:%.+]]      = memref.load [[REF_I64_0]][{{%.+}}] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
//       CHECK:   {{%.+}}           = arith.addi {{%.+}} : i64
//       CHECK:   memref.store {{%.+}}, [[REF_I64_1]][{{%.+}}] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
//       CHECK:   return

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>

// CHECK-LABEL: func.func @packed_i64_single
// CHECK: %[[SRC_single:.*]] = hal.interface.binding.subspan {{.*}} binding(0) : memref<4xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[DST_single:.*]] = hal.interface.binding.subspan {{.*}} binding(1) : memref<4xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[VALUE_single:.*]] = memref.load %[[SRC_single]][{{.*}}] : memref<4xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: memref.store %[[VALUE_single]], %[[DST_single]][{{.*}}] : memref<4xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
func.func @packed_i64_single() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<4xvector<1xi64>, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<4xvector<1xi64>, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<4xvector<1xi64>, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %dst[%c0] : memref<4xvector<1xi64>, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @packed_i64_pair
// CHECK: %[[SRC_pair:.*]] = hal.interface.binding.subspan {{.*}} binding(0) : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[DST_pair:.*]] = hal.interface.binding.subspan {{.*}} binding(1) : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[VALUE_pair:.*]] = memref.load %[[SRC_pair]][{{.*}}] : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: memref.store %[[VALUE_pair]], %[[DST_pair]][{{.*}}] : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
func.func @packed_i64_pair() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<4xvector<2xi64>, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<4xvector<2xi64>, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<4xvector<2xi64>, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %dst[%c0] : memref<4xvector<2xi64>, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @packed_i64_multidimensional
// CHECK: %[[SRC_multidimensional:.*]] = hal.interface.binding.subspan {{.*}} binding(0) : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[DST_multidimensional:.*]] = hal.interface.binding.subspan {{.*}} binding(1) : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[VALUE_multidimensional:.*]] = memref.load %[[SRC_multidimensional]][{{.*}}] : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK: memref.store %[[VALUE_multidimensional]], %[[DST_multidimensional]][{{.*}}] : memref<4xvector<4xi32>, #spirv.storage_class<StorageBuffer>>
func.func @packed_i64_multidimensional() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<4xvector<2x1xi64>, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<4xvector<2x1xi64>, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %src[%c0] : memref<4xvector<2x1xi64>, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %dst[%c0] : memref<4xvector<2x1xi64>, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @packed_i64_access_properties
// CHECK: %[[SRC_access_properties:.*]] = hal.interface.binding.subspan {{.*}} binding(0) : memref<4xvector<4xi32>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[DST_access_properties:.*]] = hal.interface.binding.subspan {{.*}} binding(1) : memref<4xvector<4xi32>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>
// CHECK: %[[VALUE_access_properties:.*]] = memref.load %[[SRC_access_properties]][{{[^]]+}}]
// CHECK-SAME: alignment{{[^0-9]*}}16
// CHECK-SAME: {{(invariant.*true.*nontemporal.*true|nontemporal.*true.*invariant.*true)}}
// CHECK-SAME: : memref<4xvector<4xi32>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>
// CHECK: memref.store %[[VALUE_access_properties]], %[[DST_access_properties]][{{[^]]+}}]
// CHECK-SAME: alignment{{[^0-9]*}}16
// CHECK-SAME: nontemporal{{.*}}true
// CHECK-SAME: : memref<4xvector<4xi32>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>
func.func @packed_i64_access_properties() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %src = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<4xvector<2xi64>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>
  %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<4xvector<2xi64>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>
  %value = "memref.load"(%src, %c0)
      <{alignment = 16 : i64, nontemporal = true, invariant = true}>
      : (memref<4xvector<2xi64>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>, index) -> vector<2xi64>
  "memref.store"(%value, %dst, %c0)
      <{alignment = 16 : i64, nontemporal = true}>
      : (vector<2xi64>, memref<4xvector<2xi64>, strided<[2], offset: 1>, #spirv.storage_class<StorageBuffer>>, index) -> ()
  return
}
