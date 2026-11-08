// RUN: iree-opt --iree-codegen-llvmcpu-configuration-pipeline --iree-codegen-llvmcpu-lowering-pipeline --split-input-file %s | FileCheck %s

// An i4 row of even run-time length is processed as masked whole-byte
// vectors; the tail mask covers whole bytes, so no atomic update is needed.

#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @dynamic_i4_add_masked_vector() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %assumed = util.assume.int %1<umin = 2, umax = 1024, udiv = 2> : index
  %n = iree_tensor_ext.dispatch.workload.ordinal %assumed, 0 : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x?xi4>>{%n}
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6x?xi4>>{%n}
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [6, %n], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x?xi4>>{%n} -> tensor<6x?xi4>
  %empty = tensor.empty(%n) : tensor<6x?xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<6x?xi4>) outs(%empty : tensor<6x?xi4>) {
  ^bb0(%a: i4, %b: i4):
    %2 = arith.addi %a, %a : i4
    linalg.yield %2 : i4
  } -> tensor<6x?xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [6, %n], strides = [1, 1] : tensor<6x?xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6x?xi4>>{%n}
  return
}
// CHECK-LABEL: llvm.func @dynamic_i4_add_masked_vector(
// CHECK:         llvm.intr.masked.load({{.*}}) : (!llvm.ptr, vector<2xi1>, vector<2xi8>) -> vector<2xi8>
// CHECK:         llvm.intr.masked.store({{.*}}) : vector<2xi8>, vector<2xi1> into !llvm.ptr
// CHECK-NOT:     llvm.atomicrmw

// -----

// Without a divisibility fact the row may end inside a byte, so the dispatch
// stays element-wise with atomic partial-byte writes.

#pipeline_layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#executable_target = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", native_vector_size = 16 : index, target_triple = "x86_64-unknown-linux-gnu"}>
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @unknown_extent_stays_scalar() attributes {hal.executable.target = #executable_target} {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %1 = arith.index_castui %0 : i32 to index
  %assumed = util.assume.int %1<umin = 1, umax = 1024> : index
  %n = iree_tensor_ext.dispatch.workload.ordinal %assumed, 0 : index
  %in = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x?xi4>>{%n}
  %out = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(64) offset(%c0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6x?xi4>>{%n}
  %src = iree_tensor_ext.dispatch.tensor.load %in, offsets = [0, 0], sizes = [6, %n], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<6x?xi4>>{%n} -> tensor<6x?xi4>
  %empty = tensor.empty(%n) : tensor<6x?xi4>
  %sum = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%src : tensor<6x?xi4>) outs(%empty : tensor<6x?xi4>) {
  ^bb0(%a: i4, %b: i4):
    %2 = arith.addi %a, %a : i4
    linalg.yield %2 : i4
  } -> tensor<6x?xi4>
  iree_tensor_ext.dispatch.tensor.store %sum, %out, offsets = [0, 0], sizes = [6, %n], strides = [1, 1] : tensor<6x?xi4> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6x?xi4>>{%n}
  return
}
// CHECK-LABEL: llvm.func @unknown_extent_stays_scalar(
// CHECK-NOT:     llvm.intr.masked.store
// CHECK:         llvm.atomicrmw
