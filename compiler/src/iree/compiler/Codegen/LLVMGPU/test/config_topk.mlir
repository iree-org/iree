// RUN: iree-opt --split-input-file --iree-gpu-test-target=gfx942 --pass-pipeline='builtin.module(iree-llvmgpu-select-lowering-strategy)' %s | \
// RUN: FileCheck %s

// Each thread selects within its own rows; no two threads share an output row.

func.func @topk_rows(%input: tensor<6x10xf32>, %values: tensor<6x3xf32>, %indices: tensor<6x3xi32>) -> (tensor<6x3xf32>, tensor<6x3xi32>) {
  %0:2 = iree_linalg_ext.topk dimension(1) ins(%input : tensor<6x10xf32>) outs(%values, %indices : tensor<6x3xf32>, tensor<6x3xi32>) {
  ^bb0(%a: f32, %b: f32):
    %c = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %c : i1
  } -> tensor<6x3xf32>, tensor<6x3xi32>
  return %0#0, %0#1 : tensor<6x3xf32>, tensor<6x3xi32>
}

//       CHECK: #[[$TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [128, 1, 1] subgroup_size = 64>
//       CHECK: func.func @topk_rows(
//       CHECK:     translation_info = #[[$TRANSLATION]]
//       CHECK:   iree_linalg_ext.topk
//  CHECK-SAME:       lowering_config = #iree_gpu.lowering_config<{thread = [1, 0], workgroup = [1, 0]}>

// -----

// A single row runs on one thread.

func.func @topk_single_row(%input: tensor<12xf32>, %values: tensor<4xf32>, %indices: tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>) {
  %0:2 = iree_linalg_ext.topk dimension(0) ins(%input : tensor<12xf32>) outs(%values, %indices : tensor<4xf32>, tensor<4xi32>) {
  ^bb0(%a: f32, %b: f32):
    %c = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %c : i1
  } -> tensor<4xf32>, tensor<4xi32>
  return %0#0, %0#1 : tensor<4xf32>, tensor<4xi32>
}

//       CHECK: #[[$TRANSLATION:.+]] = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [1, 1, 1] subgroup_size = 64>
//       CHECK: func.func @topk_single_row(
//       CHECK:     translation_info = #[[$TRANSLATION]]
//       CHECK:   iree_linalg_ext.topk
//  CHECK-SAME:       lowering_config = #iree_gpu.lowering_config<{thread = [0], workgroup = [0]}>

// -----

func.func @topk_empty_batch(%input: tensor<0x10xf32>, %values: tensor<0x3xf32>, %indices: tensor<0x3xi32>) -> (tensor<0x3xf32>, tensor<0x3xi32>) {
  %0:2 = iree_linalg_ext.topk dimension(1) ins(%input : tensor<0x10xf32>) outs(%values, %indices : tensor<0x3xf32>, tensor<0x3xi32>) {
  ^bb0(%a: f32, %b: f32):
    %c = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %c : i1
  } -> tensor<0x3xf32>, tensor<0x3xi32>
  return %0#0, %0#1 : tensor<0x3xf32>, tensor<0x3xi32>
}

// CHECK-LABEL: func.func @topk_empty_batch(
//       CHECK: iree_linalg_ext.topk
//  CHECK-SAME: lowering_config = #iree_gpu.lowering_config<{thread = [1, 0], workgroup = [1, 0]}>
