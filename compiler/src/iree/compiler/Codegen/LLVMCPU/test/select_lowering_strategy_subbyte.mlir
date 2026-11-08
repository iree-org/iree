// RUN: iree-opt --verify-diagnostics --pass-pipeline='builtin.module(iree-llvmcpu-select-lowering-strategy)' --split-input-file %s | FileCheck %s

// Rows of five i4 elements end inside a byte, so the dispatch is emulated
// element by element.

#map = affine_map<(d0, d1) -> (d0, d1)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @add_3x5xi4(%lhs: tensor<3x5xi4>, %rhs: tensor<3x5xi4>) -> tensor<3x5xi4> attributes {hal.executable.target = #executable_target} {
  %empty = tensor.empty() : tensor<3x5xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<3x5xi4>, tensor<3x5xi4>) outs(%empty : tensor<3x5xi4>) {
  ^bb0(%a: i4, %b: i4, %out: i4):
    %0 = arith.addi %a, %b : i4
    linalg.yield %0 : i4
  } -> tensor<3x5xi4>
  return %sum : tensor<3x5xi4>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @add_3x5xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Whole-byte rows and slices keep the vectorizing pipeline.

#map = affine_map<(d0, d1) -> (d0, d1)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @add_4x8xi4(%lhs: tensor<4x8xi4>, %rhs: tensor<4x8xi4>) -> tensor<4x8xi4> attributes {hal.executable.target = #executable_target} {
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<4x8xi4>, tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) {
  ^bb0(%a: i4, %b: i4, %out: i4):
    %0 = arith.addi %a, %b : i4
    linalg.yield %0 : i4
  } -> tensor<4x8xi4>
  return %sum : tensor<4x8xi4>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @add_4x8xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// A slice starting at element 3 of an i4 row begins inside a byte.

#map = affine_map<(d0, d1) -> (d0, d1)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @slice_4x8xi4(%source: tensor<4x8xi4>) -> tensor<2x4xi4> attributes {hal.executable.target = #executable_target} {
  %slice = tensor.extract_slice %source[1, 3] [2, 4] [1, 1] : tensor<4x8xi4> to tensor<2x4xi4>
  %empty = tensor.empty() : tensor<2x4xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%slice : tensor<2x4xi4>) outs(%empty : tensor<2x4xi4>) {
  ^bb0(%a: i4, %out: i4):
    %0 = arith.addi %a, %a : i4
    linalg.yield %0 : i4
  } -> tensor<2x4xi4>
  return %sum : tensor<2x4xi4>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @slice_4x8xi4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// A run-time row length known to be even keeps whole-byte i4 rows.

#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @dynamic_rows_divisible() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %n = util.assume.int %1<umin = 2, umax = 1024, udiv = 2> : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xi4>>{%n}
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi4>>{%n}
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [4, %n], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xi4>>{%n} -> tensor<4x?xi4>
  %empty = tensor.empty(%n) : tensor<4x?xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<4x?xi4>) outs(%empty : tensor<4x?xi4>) {
  ^bb0(%a: i4, %b: i4):
    %2 = arith.addi %a, %a : i4
    linalg.yield %2 : i4
  } -> tensor<4x?xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, %n], strides = [1, 1] : tensor<4x?xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi4>>{%n}
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @dynamic_rows_divisible(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// A run-time row length with no divisibility fact may end inside a byte.

#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @dynamic_rows_unknown_divisibility() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %n = util.assume.int %1<umin = 1, umax = 1024> : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xi4>>{%n}
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi4>>{%n}
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [4, %n], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xi4>>{%n} -> tensor<4x?xi4>
  %empty = tensor.empty(%n) : tensor<4x?xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<4x?xi4>) outs(%empty : tensor<4x?xi4>) {
  ^bb0(%a: i4, %b: i4):
    %2 = arith.addi %a, %a : i4
    linalg.yield %2 : i4
  } -> tensor<4x?xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, %n], strides = [1, 1] : tensor<4x?xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi4>>{%n}
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @dynamic_rows_unknown_divisibility(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// An even run-time column offset starts the slice on a byte.

#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @dynamic_offset_even() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %n = util.assume.int %1<umin = 0, umax = 24, udiv = 2> : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x32xi4>>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, %n], sizes = [4, 8], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x32xi4>> -> tensor<4x8xi4>
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) {
  ^bb0(%a: i4, %b: i4):
    %2 = arith.addi %a, %a : i4
    linalg.yield %2 : i4
  } -> tensor<4x8xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @dynamic_offset_even(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// A run-time column offset with no divisibility fact may start inside a byte.

#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @dynamic_offset_odd() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %n = util.assume.int %1<umin = 0, umax = 24> : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x32xi4>>
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, %n], sizes = [4, 8], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x32xi4>> -> tensor<4x8xi4>
  %empty = tensor.empty() : tensor<4x8xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<4x8xi4>) outs(%empty : tensor<4x8xi4>) {
  ^bb0(%a: i4, %b: i4):
    %2 = arith.addi %a, %a : i4
    linalg.yield %2 : i4
  } -> tensor<4x8xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi4>>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @dynamic_offset_odd(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Four i2 elements share a byte, so an even row length is not enough.

#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @i2_rows_divisible_by_two_only() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %n = util.assume.int %1<umin = 2, umax = 1024, udiv = 2> : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xi2>>{%n}
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi2>>{%n}
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [4, %n], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x?xi2>>{%n} -> tensor<4x?xi2>
  %empty = tensor.empty(%n) : tensor<4x?xi2>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<4x?xi2>) outs(%empty : tensor<4x?xi2>) {
  ^bb0(%a: i2, %b: i2):
    %2 = arith.addi %a, %a : i2
    linalg.yield %2 : i2
  } -> tensor<4x?xi2>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [4, %n], strides = [1, 1] : tensor<4x?xi2> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x?xi2>>{%n}
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @i2_rows_divisible_by_two_only(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// One workgroup per reduced row would split each byte of the packed result
// between two workgroups; the row tile is aligned to whole bytes.

#in = affine_map<(d0, d1) -> (d0, d1)>
#red = affine_map<(d0, d1) -> (d0)>
#id = affine_map<(d0) -> (d0)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @reduce_rows_to_i4(%a: tensor<6x130xf32>) -> tensor<6xi4> attributes {hal.executable.target = #executable_target} {
  %cst = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<6xf32>
  %f = linalg.fill ins(%cst : f32) outs(%e : tensor<6xf32>) -> tensor<6xf32>
  %r = linalg.generic {indexing_maps = [#in, #red], iterator_types = ["parallel", "reduction"]} ins(%a : tensor<6x130xf32>) outs(%f : tensor<6xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  } -> tensor<6xf32>
  %e4 = tensor.empty() : tensor<6xi4>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%r : tensor<6xf32>) outs(%e4 : tensor<6xi4>) {
  ^bb0(%x: f32, %o: i4):
    %i = arith.fptosi %x : f32 to i4
    linalg.yield %i : i4
  } -> tensor<6xi4>
  return %q : tensor<6xi4>
}
// CHECK-DAG: #[[ROOT:.+]] = #iree_cpu.lowering_config<distribution = [2, 0], vector_common_parallel = [2, 0], vector_reduction = [0, 4]>
// CHECK-DAG: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @reduce_rows_to_i4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]
// CHECK: linalg.generic {{.*}}lowering_config = #[[ROOT]]

// -----

// The convolution tiles its filter dimension by 3, which splits bytes of the
// packed consumer; nothing realigns a convolution's tiles, so the dispatch
// falls back.

#id = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @conv_to_i4(%in: tensor<1x9x7x3xf32>, %w: tensor<3x2x3x6xf32>) -> tensor<1x7x6x6xi4> attributes {hal.executable.target = #executable_target} {
  %cst = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<1x7x6x6xf32>
  %f = linalg.fill ins(%cst : f32) outs(%e : tensor<1x7x6x6xf32>) -> tensor<1x7x6x6xf32>
  %c = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%in, %w : tensor<1x9x7x3xf32>, tensor<3x2x3x6xf32>) outs(%f : tensor<1x7x6x6xf32>) -> tensor<1x7x6x6xf32>
  %e4 = tensor.empty() : tensor<1x7x6x6xi4>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%c : tensor<1x7x6x6xf32>) outs(%e4 : tensor<1x7x6x6xi4>) {
  ^bb0(%x: f32, %o: i4):
    %i = arith.fptosi %x : f32 to i4
    linalg.yield %i : i4
  } -> tensor<1x7x6x6xi4>
  return %q : tensor<1x7x6x6xi4>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @conv_to_i4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Both packed results get whole-byte tiles along their innermost dimension,
// including the transposed one whose innermost dimension is the outer loop.

#tgt = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#id = affine_map<(d0, d1) -> (d0, d1)>
#tr = affine_map<(d0, d1) -> (d1, d0)>
func.func @two_outputs_transposed(%a: tensor<6x10xf32>) -> (tensor<6x10xi4>, tensor<10x6xi4>) attributes {hal.executable.target = #tgt} {
  %e0 = tensor.empty() : tensor<6x10xi4>
  %e1 = tensor.empty() : tensor<10x6xi4>
  %r:2 = linalg.generic {indexing_maps = [#id, #id, #tr], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<6x10xf32>) outs(%e0, %e1 : tensor<6x10xi4>, tensor<10x6xi4>) {
  ^bb0(%x: f32, %o0: i4, %o1: i4):
    %i = arith.fptosi %x : f32 to i4
    linalg.yield %i, %i : i4, i4
  } -> (tensor<6x10xi4>, tensor<10x6xi4>)
  return %r#0, %r#1 : tensor<6x10xi4>, tensor<10x6xi4>
}
// CHECK: #[[CONFIG:.+]] = #iree_cpu.lowering_config<distribution = [6, 10], vector_common_parallel = [2, 4]>
// CHECK: func.func @two_outputs_transposed(
// CHECK: linalg.generic {{.*}}lowering_config = #[[CONFIG]]

// -----

// Pack tiles cover outer dimensions only; the innermost dimension is a whole
// inner tile of one byte, so the pack keeps its data-tiling pipeline.

#tgt = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu_features = "+avx2", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 32 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @pack_i4(%src: tensor<16x32xi4>) -> tensor<2x16x8x2xi4> attributes {hal.executable.target = #tgt} {
  %e = tensor.empty() : tensor<2x16x8x2xi4>
  %p = linalg.pack %src inner_dims_pos = [0, 1] inner_tiles = [8, 2] into %e : tensor<16x32xi4> -> tensor<2x16x8x2xi4>
  return %p : tensor<2x16x8x2xi4>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DataTiling>>
// CHECK: func.func @pack_i4(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Slices of bound buffers carry their row length through memref.subview.

#pl = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>
#tgt = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @subview_dynamic_size() attributes {hal.executable.target = #tgt} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pl) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %2 = util.assume.int %1<umin = 2, umax = 8, udiv = 2> : index
  %3 = hal.interface.binding.subspan layout(#pl) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<2x8xi4>
  %4 = hal.interface.binding.subspan layout(#pl) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : memref<2x10xi4>
  %5 = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
  %6 = hal.interface.binding.subspan layout(#pl) binding(2) alignment(64) offset(%c0) : memref<2x?xi4>{%5}
  %7 = tensor.empty(%5) : tensor<2x?xi4>
  %sv = memref.subview %3[0, 0] [2, %5] [1, 1] : memref<2x8xi4> to memref<2x?xi4, strided<[8, 1]>>
  %8 = iree_codegen.load_from_buffer %sv : memref<2x?xi4, strided<[8, 1]>> -> tensor<2x?xi4>
  %sv0 = memref.subview %4[0, 2] [2, %5] [1, 1] : memref<2x10xi4> to memref<2x?xi4, strided<[10, 1], offset: 2>>
  %9 = iree_codegen.load_from_buffer %sv0 : memref<2x?xi4, strided<[10, 1], offset: 2>> -> tensor<2x?xi4>
  %10 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%9, %8 : tensor<2x?xi4>, tensor<2x?xi4>) outs(%7 : tensor<2x?xi4>) {
  ^bb0(%a: i4, %b: i4, %o: i4):
    %11 = arith.addi %a, %b : i4
    linalg.yield %11 : i4
  } -> tensor<2x?xi4>
  iree_codegen.store_to_buffer %10, %6 : tensor<2x?xi4> into memref<2x?xi4>
  return
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @subview_dynamic_size(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Without packed results the byte-ownership check leaves the configuration
// alone, including for ukernel ops that are not tileable.

#tgt = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu", ukernels = "all"}>
func.func @conv_and_ukernel(%in: tensor<1x9x7x3xf32>, %w: tensor<3x2x3x6xf32>, %a: tensor<64xf32>) -> (tensor<1x7x6x6xf32>, tensor<64xf32>) attributes {hal.executable.target = #tgt} {
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<1x7x6x6xf32>
  %f = linalg.fill ins(%cst : f32) outs(%e : tensor<1x7x6x6xf32>) -> tensor<1x7x6x6xf32>
  %c = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%in, %w : tensor<1x9x7x3xf32>, tensor<3x2x3x6xf32>) outs(%f : tensor<1x7x6x6xf32>) -> tensor<1x7x6x6xf32>
  %e2 = tensor.empty() : tensor<64xf32>
  %u = iree_codegen.ukernel.generic "simple_mul_workgroup" ins(%a, %a : tensor<64xf32>, tensor<64xf32>) outs(%e2 : tensor<64xf32>) (%c64 : index) -> tensor<64xf32>
  return %c, %u : tensor<1x7x6x6xf32>, tensor<64xf32>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<ConvTileAndDecomposeExpert>>
// CHECK: func.func @conv_and_ukernel(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Packed i1 holds eight elements a byte, so rows of five end inside one.

#map = affine_map<(d0, d1) -> (d0, d1)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @packed_i1_3x5(%lhs: tensor<3x5xi1, #iree_encoding.packed_storage>, %rhs: tensor<3x5xi1, #iree_encoding.packed_storage>) -> tensor<3x5xi1, #iree_encoding.packed_storage> attributes {hal.executable.target = #executable_target} {
  %empty = tensor.empty() : tensor<3x5xi1, #iree_encoding.packed_storage>
  %xor = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<3x5xi1, #iree_encoding.packed_storage>, tensor<3x5xi1, #iree_encoding.packed_storage>) outs(%empty : tensor<3x5xi1, #iree_encoding.packed_storage>) {
  ^bb0(%a: i1, %b: i1, %out: i1):
    %0 = arith.xori %a, %b : i1
    linalg.yield %0 : i1
  } -> tensor<3x5xi1, #iree_encoding.packed_storage>
  return %xor : tensor<3x5xi1, #iree_encoding.packed_storage>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
// CHECK: func.func @packed_i1_3x5(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Packed i1 rows of sixteen are whole bytes and keep the vectorizing pipeline.

#map = affine_map<(d0, d1) -> (d0, d1)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @packed_i1_4x16(%lhs: tensor<4x16xi1, #iree_encoding.packed_storage>, %rhs: tensor<4x16xi1, #iree_encoding.packed_storage>) -> tensor<4x16xi1, #iree_encoding.packed_storage> attributes {hal.executable.target = #executable_target} {
  %empty = tensor.empty() : tensor<4x16xi1, #iree_encoding.packed_storage>
  %xor = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<4x16xi1, #iree_encoding.packed_storage>, tensor<4x16xi1, #iree_encoding.packed_storage>) outs(%empty : tensor<4x16xi1, #iree_encoding.packed_storage>) {
  ^bb0(%a: i1, %b: i1, %out: i1):
    %0 = arith.xori %a, %b : i1
    linalg.yield %0 : i1
  } -> tensor<4x16xi1, #iree_encoding.packed_storage>
  return %xor : tensor<4x16xi1, #iree_encoding.packed_storage>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @packed_i1_4x16(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

// Without packed_storage an i1 takes a whole byte, so rows of five are fine.

#map = affine_map<(d0, d1) -> (d0, d1)>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
func.func @unpacked_i1_3x5(%lhs: tensor<3x5xi1>, %rhs: tensor<3x5xi1>) -> tensor<3x5xi1> attributes {hal.executable.target = #executable_target} {
  %empty = tensor.empty() : tensor<3x5xi1>
  %xor = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%lhs, %rhs : tensor<3x5xi1>, tensor<3x5xi1>) outs(%empty : tensor<3x5xi1>) {
  ^bb0(%a: i1, %b: i1, %out: i1):
    %0 = arith.xori %a, %b : i1
    linalg.yield %0 : i1
  } -> tensor<3x5xi1>
  return %xor : tensor<3x5xi1>
}
// CHECK: #[[TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// CHECK: func.func @unpacked_i1_3x5(
// CHECK-SAME: translation_info = #[[TRANSLATION]]

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>
#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#config = #iree_cpu.lowering_config<distribution = [1, 1]>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
// expected-error @+2 {{lowering configuration may split a packed sub-byte byte between tiles}}
// expected-error @+1 {{failed to set lowering configuration}}
func.func @preset_splits_bytes(%input: tensor<4x8xi4>, %output: tensor<4x8xi4>) -> tensor<4x8xi4> attributes {hal.executable.target = #target, translation_info = #translation} {
  %result = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%input : tensor<4x8xi4>) outs(%output : tensor<4x8xi4>) attrs = {lowering_config = #config} {
  ^bb0(%value: i4, %old: i4):
    linalg.yield %value : i4
  } -> tensor<4x8xi4>
  return %result : tensor<4x8xi4>
}

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>
#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#config = #iree_cpu.lowering_config<distribution = [1, 2]>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>
func.func @preset_owns_bytes(%input: tensor<4x8xi4>, %output: tensor<4x8xi4>) -> tensor<4x8xi4> attributes {hal.executable.target = #target, translation_info = #translation} {
  %result = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%input : tensor<4x8xi4>) outs(%output : tensor<4x8xi4>) attrs = {lowering_config = #config} {
  ^bb0(%value: i4, %old: i4):
    linalg.yield %value : i4
  } -> tensor<4x8xi4>
  return %result : tensor<4x8xi4>
}
// CHECK-LABEL: func.func @preset_owns_bytes(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #{{.+}}

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>
#target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#config = #iree_cpu.lowering_config<distribution = [1, 1]>
#translation = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<Default>>
func.func @preset_default_partial_bytes(%input: tensor<4x8xi4>, %output: tensor<4x8xi4>) -> tensor<4x8xi4> attributes {hal.executable.target = #target, translation_info = #translation} {
  %result = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%input : tensor<4x8xi4>) outs(%output : tensor<4x8xi4>) attrs = {lowering_config = #config} {
  ^bb0(%value: i4, %old: i4):
    linalg.yield %value : i4
  } -> tensor<4x8xi4>
  return %result : tensor<4x8xi4>
}
// CHECK-LABEL: func.func @preset_default_partial_bytes(
// CHECK: linalg.generic
// CHECK-SAME: lowering_config = #{{.+}}
