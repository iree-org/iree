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

#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>
// Dispatch entry points carry i64 values through buffers, not their signatures.
// CHECK-LABEL: func.func @population_count_i64()
// CHECK: %[[INPUT:.+]] = memref.load {{.*}} : memref<1xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK-DAG: %[[LOW:.+]] = vector.extract %[[INPUT]][0]
// CHECK-DAG: %[[HIGH:.+]] = vector.extract %[[INPUT]][1]
// CHECK: %[[LOW_COUNT:.+]] = math.ctpop %[[LOW]] : i32
// CHECK: %[[HIGH_COUNT:.+]] = math.ctpop %[[HIGH]] : i32
// CHECK: arith.addi %[[LOW_COUNT]], %[[HIGH_COUNT]] : i32
// CHECK-NOT: math.ctpop {{.*}} : i64
func.func @population_count_i64() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %zero = arith.constant 0 : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %count = math.ctpop %value : i64
  memref.store %count, %out[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// Integer range narrowing can truncate the signed remainder before the
// comparison. Both positive and negative odd exponents still compare nonzero.
// CHECK-LABEL: func.func @power_exponent_parity_i64()
// CHECK: arith.andi
// CHECK-NOT: arith.remsi
// CHECK: arith.cmpi eq, {{.*}} : i32
// CHECK: memref.store
func.func @power_exponent_parity_i64() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %index = arith.constant 0 : index
  %two = arith.constant 2 : i64
  %zero = arith.constant 0 : i32
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<1xi32, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%index] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %remainder = arith.remsi %value, %two : i64
  %narrow = arith.trunci %remainder : i64 to i32
  %even = arith.cmpi eq, %narrow, %zero : i32
  %result = arith.extui %even : i1 to i32
  memref.store %result, %out[%index] : memref<1xi32, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @zero_shift_i64()
// CHECK: %[[INPUT:.+]] = memref.load {{.*}} : memref<1xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK-NOT: arith.shli
// CHECK: memref.store %[[INPUT]],
func.func @zero_shift_i64() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %index = arith.constant 0 : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%index] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %zero = arith.constant 0 : i64
  %result = arith.shli %value, %zero : i64
  memref.store %result, %out[%index] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @dynamic_shift_i64()
// CHECK: %[[INPUT:.+]] = memref.load
// CHECK: %[[AMOUNT:.+]] = memref.load
// CHECK-DAG: %[[AMOUNT_LOW:.+]] = vector.extract %[[AMOUNT]][0]
// CHECK-DAG: %[[AMOUNT_HIGH:.+]] = vector.extract %[[AMOUNT]][1]
// CHECK: %[[LOW_ZERO:.+]] = arith.cmpi eq, %[[AMOUNT_LOW]], %{{.+}} : i32
// CHECK: %[[HIGH_ZERO:.+]] = arith.cmpi eq, %[[AMOUNT_HIGH]], %{{.+}} : i32
// CHECK: %[[IS_ZERO:.+]] = arith.andi %[[LOW_ZERO]], %[[HIGH_ZERO]] : i1
// CHECK: arith.select %[[IS_ZERO]], %{{.+}}, %{{.+}} : i32
// CHECK: arith.ori
// CHECK-DAG: %[[INPUT_LOW:.+]] = vector.extract %[[INPUT]][0]
// CHECK-DAG: %[[INPUT_HIGH:.+]] = vector.extract %[[INPUT]][1]
// CHECK: %[[RESULT_LOW:.+]] = arith.select %[[IS_ZERO]], %[[INPUT_LOW]], %{{.+}} : i32
// CHECK: %[[RESULT_HIGH:.+]] = arith.select %[[IS_ZERO]], %[[INPUT_HIGH]], %{{.+}} : i32
// CHECK: %[[RESULT:.+]] = vector.from_elements %[[RESULT_LOW]], %[[RESULT_HIGH]] : vector<2xi32>
// CHECK: memref.store %[[RESULT]],
func.func @dynamic_shift_i64() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %zero = arith.constant 0 : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %value = memref.load %in[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %amount = memref.load %out[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  %result = arith.shrui %value, %amount : i64
  memref.store %result, %out[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// -----

#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int64|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
// A native target retains its math and integer operations.
// CHECK-LABEL: func.func @native_population_count_i64(
// CHECK-SAME: %[[INPUT:[^:]+]]: i64
// CHECK: math.ctpop %[[INPUT]] : i64
func.func @native_population_count_i64(%value: i64) -> i64 attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %count = math.ctpop %value : i64
  return %count : i64
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>

func.func @constant_i64_tensor_extract(%row: index, %column: index) attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %zero = arith.constant 0 : index
  %table = arith.constant dense<[[4294967298, -4294967297], [9223372036854775807, -9223372036854775808]]> : tensor<2x2xi64>
  %value = tensor.extract %table[%row, %column] : tensor<2x2xi64>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %out[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// Both words, including their sign bits, use the original multidimensional
// indices. Keeping only the low word would corrupt ordinary i64 tensor data.
// CHECK-LABEL: func.func @constant_i64_tensor_extract
// CHECK-SAME: %[[ROW:[a-zA-Z0-9_]+]]: index, %[[COL:[a-zA-Z0-9_]+]]: index
// CHECK-DAG: %[[LOW_TABLE:.+]] = arith.constant dense<{{\[\[2, -1\], \[-1, 0\]\]}}> : tensor<2x2xi32>
// CHECK-DAG: %[[HIGH_TABLE:.+]] = arith.constant dense<{{\[\[1, -2\], \[2147483647, -2147483648\]\]}}> : tensor<2x2xi32>
// CHECK-DAG: %[[LOW:.+]] = tensor.extract %[[LOW_TABLE]][%[[ROW]], %[[COL]]] : tensor<2x2xi32>
// CHECK-DAG: %[[HIGH:.+]] = tensor.extract %[[HIGH_TABLE]][%[[ROW]], %[[COL]]] : tensor<2x2xi32>
// CHECK: %[[WORDS:.+]] = vector.from_elements %[[LOW]], %[[HIGH]] : vector<2xi32>
// CHECK: memref.store %[[WORDS]], %{{.+}}[%{{.+}}] : memref<1xvector<2xi32>, #spirv.storage_class<StorageBuffer>>

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>

func.func @splat_i64_tensor_extract(%index: index) attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %zero = arith.constant 0 : index
  %table = arith.constant dense<-4294967297> : tensor<2xi64>
  %value = tensor.extract %table[%index] : tensor<2xi64>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %out[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: func.func @splat_i64_tensor_extract
// CHECK: %[[WORDS:.+]] = arith.constant dense<[-1, -2]> : vector<2xi32>
// CHECK: memref.store %[[WORDS]], %{{.+}}[%{{.+}}] : memref<1xvector<2xi32>, #spirv.storage_class<StorageBuffer>>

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
func.func @scf_if_i64(%cond: i1) attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %2 = scf.if %cond -> (i64) {
    %3 = memref.load %0[%c0] : memref<8xi32, #spirv.storage_class<StorageBuffer>>
    %4 = arith.extsi %3 : i32 to i64
    scf.yield %4 : i64
  } else {
    %5 = memref.load %1[%c1] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
    scf.yield %5 : i64
  }
  memref.store %2, %1[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// An scf.if yielding i64 yields the emulating vector<2xi32>.
//
// CHECK-LABEL: func.func @scf_if_i64
//       CHECK:   [[RES:%.+]] = scf.if {{%.+}} -> (vector<2xi32>)
//       CHECK:     scf.yield {{%.+}} : vector<2xi32>
//       CHECK:   } else {
//       CHECK:     scf.yield {{%.+}} : vector<2xi32>
//       CHECK:   memref.store [[RES]], {{%.+}}[{{%.+}}] : memref<8xvector<2xi32>, #spirv.storage_class<StorageBuffer>>

// -----

#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>
func.func @division_and_popcount(%a: i32, %b: i32) -> (i32, i32, i32, i32, i32) attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %wide_a = arith.extsi %a : i32 to i64
  %wide_b = arith.extsi %b : i32 to i64
  %0 = arith.remsi %wide_a, %wide_b : i64
  %1 = arith.divui %wide_a, %wide_b : i64
  %unsigned_remainder = arith.remui %wide_a, %wide_b : i64
  %signed_quotient = arith.divsi %wide_a, %wide_b : i64
  %2 = math.ctpop %wide_a : i64
  %3 = arith.trunci %0 : i64 to i32
  %4 = arith.trunci %1 : i64 to i32
  %5 = arith.trunci %2 : i64 to i32
  %unsigned_remainder_word = arith.trunci %unsigned_remainder : i64 to i32
  %signed_quotient_word = arith.trunci %signed_quotient : i64 to i32
  return %3, %4, %5, %unsigned_remainder_word, %signed_quotient_word : i32, i32, i32, i32, i32
}

// 64-bit division runs as shift-subtract steps on the emulated words, and a
// 64-bit population count adds the counts of both words.
//
// CHECK-LABEL: func.func @division_and_popcount
//   CHECK-NOT:   arith.remsi
//   CHECK-NOT:   arith.divui
// CHECK-COUNT-4:   scf.for
//       CHECK:   math.ctpop %{{.+}} : i32
//       CHECK:   math.ctpop %{{.+}} : i32
//   CHECK-NOT:   i64
//       CHECK:   return

// -----

// A shift by a run-time amount of 0 must not reach the emulation's cross-term
// shift by the word width: it shifts by 1 and selects the operand instead.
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
func.func @shift_left_i64_dynamic_amount() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %2 = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %lhs = memref.load %0[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %amount = memref.load %1[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  %shifted = arith.shli %lhs, %amount : i64
  memref.store %shifted, %2[%c0] : memref<8xi64, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @shift_left_i64_dynamic_amount
//       CHECK:   arith.cmpi eq, %{{.+}}, %c0_i32 : i32
//       CHECK:   arith.select %[[IS_ZERO:.+]], %c1_i32, %{{.+}} : i32
//       CHECK:   arith.shrui
//       CHECK:   arith.select %[[IS_ZERO]], %{{.+}}, %{{.+}} : i32
//       CHECK:   arith.select %[[IS_ZERO]], %{{.+}}, %{{.+}} : i32

// -----

// Index shifts are not 64-bit integer shifts and pass through.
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
func.func @shift_left_index() attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %1 = memref.load %0[%c0] : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  %amount = arith.index_cast %1 : i32 to index
  %shifted = arith.shli %amount, %amount : index
  %2 = arith.index_cast %shifted : index to i32
  memref.store %2, %0[%c0] : memref<8xi32, #spirv.storage_class<StorageBuffer>>
  return
}
// CHECK-LABEL: func.func @shift_left_index
//       CHECK:   arith.shli %{{.+}}, %{{.+}} : index

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
#executable_target_vulkan_spirv_fb = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {
  iree_codegen.target_info = #iree_gpu.target<arch = "", features = "spirv:v1.6,cap:Shader", wgp = <
    compute = fp32|int32, storage = b32, subgroup = none,
    subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024],
    max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536,
    max_workgroup_counts = [65535, 65535, 65535]>>
}>

func.func @signed_i32_constant_table(%row: index, %column: index) attributes {hal.executable.target = #executable_target_vulkan_spirv_fb} {
  %zero = arith.constant 0 : index
  %table = arith.constant dense<[[-2147483648, 2147483647], [-7, 9]]> : tensor<2x2xi64>
  %value = tensor.extract %table[%row, %column] : tensor<2x2xi64>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  memref.store %value, %out[%zero] : memref<1xi64, #spirv.storage_class<StorageBuffer>>
  return
}

// Keep the original single table read for signed-i32 values, including both
// endpoints. The upper word must sign-extend the value selected by the indices.
// CHECK-LABEL: func.func @signed_i32_constant_table(
// CHECK-SAME: %[[ROW:[a-zA-Z0-9_]+]]: index, %[[COL:[a-zA-Z0-9_]+]]: index
// CHECK-DAG: %[[SHIFT:.+]] = arith.constant 31 : i32
// CHECK-DAG: %[[TABLE:.+]] = arith.constant dense<{{\[\[-2147483648, 2147483647\], \[-7, 9\]\]}}> : tensor<2x2xi32>
// CHECK: %[[LOW:.+]] = tensor.extract %[[TABLE]][%[[ROW]], %[[COL]]] : tensor<2x2xi32>
// CHECK: %[[HIGH:.+]] = arith.shrsi %[[LOW]], %[[SHIFT]] : i32
// CHECK: %[[WORDS:.+]] = vector.from_elements %[[LOW]], %[[HIGH]] : vector<2xi32>
// CHECK-NOT: tensor.extract
// CHECK: memref.store %[[WORDS]], %{{.+}}[%{{.+}}] : memref<1xvector<2xi32>, #spirv.storage_class<StorageBuffer>>
// CHECK-NOT: tensor.extract
// CHECK: return
