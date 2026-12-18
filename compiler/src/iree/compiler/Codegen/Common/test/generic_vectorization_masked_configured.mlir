// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=true use-configured-vector-sizes=true}))" --split-input-file %s | FileCheck %s

// Tests for masked vectorization with pre-configured vector sizes.
// The vector sizes are explicitly specified via lowering_config attributes
// (e.g., #iree_cpu.lowering_config<vector_common_parallel = [...]>).

#config = #iree_cpu.lowering_config<vector_common_parallel = [4, 8, 0], vector_reduction = [0, 0, 16]>
func.func @matmul_with_configured_vector(%lhs: tensor<?x?xf16>, %rhs: tensor<?x?xf16>, %acc: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %result = linalg.matmul {lowering_config = #config} ins(%lhs, %rhs: tensor<?x?xf16>, tensor<?x?xf16>) outs(%acc: tensor<?x?xf32>) -> tensor<?x?xf32>
  return %result: tensor<?x?xf32>
}
// CHECK-LABEL: func.func @matmul_with_configured_vector(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[RHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[OUT:[a-zA-Z0-9]+]]
// CHECK:         %[[LHS_MASK:.+]] = vector.create_mask {{.+}} : vector<4x16xi1>
// CHECK:         %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]]{{.+}}, %[[LHS_MASK]]
// CHECK:         %[[RHS_MASK:.+]] = vector.create_mask {{.+}} : vector<16x8xi1>
// CHECK:         %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS]]{{.+}}, %[[RHS_MASK]]
// CHECK:         %[[OUT_MASK:.+]] = vector.create_mask {{.+}} : vector<4x8xi1>
// CHECK:         %[[OUT_VEC:.+]] = vector.transfer_read %[[OUT]]{{.+}}, %[[OUT_MASK]]
// CHECK:         %[[EXT_LHS:.+]] = arith.extf %[[LHS_VEC]]
// CHECK:         %[[EXT_RHS:.+]] = arith.extf %[[RHS_VEC]]
// CHECK:         vector.contract {{.+}} %[[EXT_LHS]], %[[EXT_RHS]], %[[OUT_VEC]]

// -----

#config = #iree_cpu.lowering_config<vector_common_parallel = [2, 4]>
func.func @pack_with_configured_vector(%src: tensor<?x?xi8>, %dest: tensor<?x?x16x2xi8>) -> tensor<?x?x16x2xi8> {
  %c0_i8 = arith.constant 0 : i8
  %pack = linalg.pack %src padding_value(%c0_i8 : i8) outer_dims_perm = [1, 0] inner_dims_pos = [1, 0] inner_tiles = [16, 2] into %dest {lowering_config = #config} : tensor<?x?xi8> -> tensor<?x?x16x2xi8>
  return %pack : tensor<?x?x16x2xi8>
}
// CHECK-LABEL: func.func @pack_with_configured_vector(
// CHECK-SAME:    %[[SRC:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[DEST:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:     %[[C0_I8:.+]] = arith.constant 0 : i8
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index

// Compute mask for xfer_read:
// CHECK:         %[[DIM0:.+]] = tensor.dim %[[SRC]], %[[C0]] : tensor<?x?xi8>
// CHECK:         %[[DIM1:.+]] = tensor.dim %[[SRC]], %[[C1]] : tensor<?x?xi8>
// CHECK:         %[[READ_MASK:.+]] = vector.create_mask %[[DIM0]], %[[DIM1]] : vector<8x32xi1>

// --= read =---
// CHECK:         %[[READ_VEC:.+]] = vector.transfer_read %[[SRC]][%[[C0]], %[[C0]]], %[[C0_I8]], %[[READ_MASK]]

// --= shape_cast and transpose =---
// CHECK:         %[[CAST_VEC:.+]] = vector.shape_cast %[[READ_VEC]] : vector<8x32xi8> to vector<4x2x2x16xi8>
// CHECK:         %[[TRANSP_VEC:.+]] = vector.transpose %[[CAST_VEC]], [2, 0, 3, 1]

// Compute mask for xfer_write:
// CHECK:         %[[W_DIM0:.+]] = tensor.dim %[[DEST]], %[[C0]] : tensor<?x?x16x2xi8>
// CHECK:         %[[W_DIM1:.+]] = tensor.dim %[[DEST]], %[[C1]] : tensor<?x?x16x2xi8>
// CHECK:         %[[WRITE_MASK:.+]] = vector.create_mask %[[W_DIM0]], %[[W_DIM1]], %[[C16]], %[[C2]] : vector<2x4x16x2xi1>

// --= write =---
// CHECK:         vector.transfer_write %[[TRANSP_VEC]], %[[DEST]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[WRITE_MASK]]

// -----

#config = #iree_cpu.lowering_config<vector_common_parallel = [4, [16]], vector_reduction = [0, 0]>
func.func @vectorize_dynamic_shapes_pack_scalable_vec_and_tile_size(%src: tensor<?x?xf32>, %dest: tensor<?x?x?x2xf32>) -> tensor<?x?x?x2xf32> {
  %vs = vector.vscale
  %c16 = arith.constant 16 : index
  %tile_size = arith.muli %vs, %c16 : index
  %packed = linalg.pack %src inner_dims_pos = [1, 0] inner_tiles = [%tile_size, 2] into %dest {lowering_config = #config} : tensor<?x?xf32> -> tensor<?x?x?x2xf32>
  return %packed : tensor<?x?x?x2xf32>
}
// CHECK-LABEL: func.func @vectorize_dynamic_shapes_pack_scalable_vec_and_tile_size
// CHECK:         linalg.pack

// -----

// The pre-configured input vector size is not yet supported if there are
// scalable flags.

#config = #iree_cpu.lowering_config<vector_common_parallel = [4, [16]], vector_reduction = [0, 0]>
func.func @vectorize_dynamic_shapes_unpack_scalable_vec_and_tile_size(%dest: tensor<?x?xf32>, %src: tensor<?x?x?x2xf32>) -> tensor<?x?xf32> {
  %vs = vector.vscale
  %c16 = arith.constant 16 : index
  %tile_size = arith.muli %vs, %c16 : index
  %ret = linalg.unpack %src inner_dims_pos = [1, 0] inner_tiles = [%tile_size, 2] into %dest {lowering_config = #config} : tensor<?x?x?x2xf32> -> tensor<?x?xf32>
  return %ret : tensor<?x?xf32>
}
// CHECK-LABEL: func.func @vectorize_dynamic_shapes_unpack_scalable_vec_and_tile_size
// CHECK:         linalg.unpack

// -----

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf"}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 4, [4], 0], vector_reduction = [0, 0, 0, 3]>
#map = affine_map<()[s0] -> (-(96 mod s0) + 96)>
#map1 = affine_map<(d0) -> (d0 * 2)>

func.func @depthwise_conv_fold_away_masking(%arg0: tensor<1x68x120x96xf32>, %arg1: tensor<1x137x241x96xf32>, %arg2: tensor<3x3x96xf32>) -> tensor<1x68x120x96xf32>
  attributes {hal.executable.target = #aarch64_sve}
{
  %c3 = arith.constant 3 : index
  %c120 = arith.constant 120 : index
  %c68 = arith.constant 68 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %vscale = vector.vscale
  %c4_vscale = arith.muli %vscale, %c4 : index
  %0 = scf.for %arg3 = %c0 to %c68 step %c1 iter_args(%arg4 = %arg0) -> (tensor<1x68x120x96xf32>) {
    %1 = scf.for %arg5 = %c0 to %c120 step %c4 iter_args(%arg6 = %arg4) -> (tensor<1x68x120x96xf32>) {
      %2 = affine.apply #map()[%c4_vscale]
      %3 = scf.for %arg7 = %c0 to %2 step %c4_vscale iter_args(%arg8 = %arg6) -> (tensor<1x68x120x96xf32>) {
        %4 = affine.apply #map1(%arg3)
        %5 = affine.apply #map1(%arg5)
        %extracted_slice = tensor.extract_slice %arg1[0, %4, %5, %arg7] [1, 3, 9, %c4_vscale] [1, 1, 1, 1] : tensor<1x137x241x96xf32> to tensor<1x3x9x?xf32>
        %extracted_slice_0 = tensor.extract_slice %arg2[0, 0, %arg7] [3, 3, %c4_vscale] [1, 1, 1] : tensor<3x3x96xf32> to tensor<3x3x?xf32>
        %extracted_slice_1 = tensor.extract_slice %arg8[0, %arg3, %arg5, %arg7] [1, 1, 4, %c4_vscale] [1, 1, 1, 1] : tensor<1x68x120x96xf32> to tensor<1x1x4x?xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%extracted_slice_1 : tensor<1x1x4x?xf32>) -> tensor<1x1x4x?xf32>
        %7 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %6) -> (tensor<1x1x4x?xf32>) {
          %extracted_slice_2 = tensor.extract_slice %extracted_slice[0, %arg9, 0, 0] [1, 1, 9, %c4_vscale] [1, 1, 1, 1] : tensor<1x3x9x?xf32> to tensor<1x1x9x?xf32>
          %extracted_slice_3 = tensor.extract_slice %extracted_slice_0[%arg9, 0, 0] [1, 3, %c4_vscale] [1, 1, 1] : tensor<3x3x?xf32> to tensor<1x3x?xf32>
          %extracted_slice_4 = tensor.extract_slice %arg10[0, 0, 0, 0] [1, 1, 4, %c4_vscale] [1, 1, 1, 1] : tensor<1x1x4x?xf32> to tensor<1x1x4x?xf32>
          %extracted_slice_5 = tensor.extract_slice %extracted_slice_2[0, 0, 0, 0] [1, 1, 9, %c4_vscale] [1, 1, 1, 1] : tensor<1x1x9x?xf32> to tensor<1x9x?xf32>
          %extracted_slice_6 = tensor.extract_slice %extracted_slice_3[0, 0, 0] [1, 3, %c4_vscale] [1, 1, 1] : tensor<1x3x?xf32> to tensor<3x?xf32>
          %extracted_slice_7 = tensor.extract_slice %extracted_slice_4[0, 0, 0, 0] [1, 1, 4, %c4_vscale] [1, 1, 1, 1] : tensor<1x1x4x?xf32> to tensor<1x4x?xf32>
          %8 = linalg.depthwise_conv_1d_nwc_wc {dilations = dense<1> : vector<1xi64>, lowering_config = #config, strides = dense<2> : vector<1xi64>} ins(%extracted_slice_5, %extracted_slice_6 : tensor<1x9x?xf32>, tensor<3x?xf32>) outs(%extracted_slice_7 : tensor<1x4x?xf32>) -> tensor<1x4x?xf32>
          %inserted_slice_8 = tensor.insert_slice %8 into %extracted_slice_4[0, 0, 0, 0] [1, 1, 4, %c4_vscale] [1, 1, 1, 1] : tensor<1x4x?xf32> into tensor<1x1x4x?xf32>
          %inserted_slice_9 = tensor.insert_slice %inserted_slice_8 into %arg10[0, 0, 0, 0] [1, 1, 4, %c4_vscale] [1, 1, 1, 1] : tensor<1x1x4x?xf32> into tensor<1x1x4x?xf32>
          scf.yield %inserted_slice_9 : tensor<1x1x4x?xf32>
        }
        %inserted_slice = tensor.insert_slice %7 into %arg8[0, %arg3, %arg5, %arg7] [1, 1, 4, %c4_vscale] [1, 1, 1, 1] : tensor<1x1x4x?xf32> into tensor<1x68x120x96xf32>
        scf.yield %inserted_slice : tensor<1x68x120x96xf32>
      }
      scf.yield %3 : tensor<1x68x120x96xf32>
    }
    scf.yield %1 : tensor<1x68x120x96xf32>
  }
  return %0 : tensor<1x68x120x96xf32>
}

/// This checks that the masks (introduced by the vectorizer) are eliminated by
/// the end of the iree-codegen-generic-vectorization pass.

// CHECK-LABEL: func.func @depthwise_conv_fold_away_masking
// CHECK-NOT: vector.create_mask
// CHECK-NOT: vector.constant_mask
// CHECK:     vector.fma
// CHECK-NOT: vector.create_mask
// CHECK-NOT: vector.constant_mask

// -----

// When the lowering config has zero vector sizes, the vectorizer bails out
// to the IR inference path which derives correct sizes from tensor shapes.

#config = #iree_cpu.lowering_config<vector_common_parallel = [4, 0]>
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @configured_zero_vector_size_falls_back_to_inference(
    %arg0: tensor<4x1xf32>, %arg1: tensor<4x1xf32>) -> tensor<4x1xf32> {
  %result = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel", "parallel"]}
      {lowering_config = #config}
      ins(%arg0, %arg1 : tensor<4x1xf32>, tensor<4x1xf32>)
      outs(%arg1 : tensor<4x1xf32>) {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %add = arith.addf %in, %in_0 : f32
    linalg.yield %add : f32
  } -> tensor<4x1xf32>
  return %result : tensor<4x1xf32>
}
// CHECK-LABEL: func.func @configured_zero_vector_size_falls_back_to_inference(
// CHECK:         arith.addf {{.*}} : vector<4x1xf32>

// -----

#scan_masked_config = #iree_cpu.lowering_config<vector_common_parallel = [8, 16]>

func.func @vectorize_scan_masked_configured(
    %input: tensor<?x?xf32>,
    %output: tensor<?x?xf32>,
    %accum: tensor<?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>) {
  %0:2 = iree_linalg_ext.scan {lowering_config = #scan_masked_config}
      dimension(1) inclusive(true)
      ins(%input : tensor<?x?xf32>)
      outs(%output, %accum : tensor<?x?xf32>, tensor<?xf32>) {
    ^bb0(%arg0: f32, %arg1: f32):
      %sum = arith.addf %arg0, %arg1 : f32
      iree_linalg_ext.yield %sum : f32
  } -> tensor<?x?xf32>, tensor<?xf32>
  return %0#0, %0#1 : tensor<?x?xf32>, tensor<?xf32>
}
// CHECK-LABEL: func.func @vectorize_scan_masked_configured(
// CHECK:         vector.create_mask {{.*}} : vector<8x16xi1>
// CHECK:         vector.transfer_read {{.*}} : tensor<?x?xf32>, vector<8x16xf32>
// CHECK:         arith.select {{.*}} : vector<8x16xi1>, vector<8x16xf32>
// CHECK:         vector.create_mask {{.*}} : vector<8xi1>
// CHECK:         vector.transfer_read {{.*}} : tensor<?xf32>, vector<8xf32>
// CHECK:         arith.select {{.*}} : vector<8xi1>, vector<8xf32>
// CHECK:         vector.scan <add>, {{.*}} reduction_dim = 1, inclusive = true
// CHECK:         vector.transfer_write {{.*}} : vector<8x16xf32>, tensor<?x?xf32>
// CHECK:         vector.transfer_write {{.*}} : vector<8xf32>, tensor<?xf32>

// -----

// Data-tiled mmt4d is vectorized without masks when every dynamic dim provably
// equals its vector size: packing pads the inner dims to the inner tiles, so
// the dynamic inner dims equal the scalable vector sizes. The inner tile is
// tiled as in the LLVMCPU pipeline: a loop that runs once (from 0 to
// 8 * vscale in steps of 8 * vscale) and an affine.min size that equals
// 8 * vscale. The dynamic linalg.matmul at the top of this file is the control
// case that still gets masks.

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 1, 0, 0, 1]>
func.func @mmt4d_scalable_inner_tiles_unmasked(%lhs: tensor<1x1x8x1xf32>, %rhs: tensor<1x1x?x1xf32>, %acc: tensor<1x1x8x?xf32>) -> tensor<1x1x8x?xf32>
    attributes {hal.executable.target = #aarch64_sve} {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %0 = scf.for %iv = %c0 to %n0 step %n0 iter_args(%arg = %acc) -> (tensor<1x1x8x?xf32>) {
    %vscale_1 = vector.vscale
    %n0_1 = arith.muli %vscale_1, %c8 : index
    %size = affine.min affine_map<(d0)[s0, s1] -> (-d0 + s0, s1)>(%iv)[%n0, %n0_1]
    %rhs_tile = tensor.extract_slice %rhs[0, 0, %iv, 0] [1, 1, %size, 1] [1, 1, 1, 1] : tensor<1x1x?x1xf32> to tensor<1x1x?x1xf32>
    %acc_tile = tensor.extract_slice %arg[0, 0, 0, %iv] [1, 1, 8, %size] [1, 1, 1, 1] : tensor<1x1x8x?xf32> to tensor<1x1x8x?xf32>
    %1 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x8x1xf32>, tensor<1x1x?x1xf32>) outs(%acc_tile : tensor<1x1x8x?xf32>) -> tensor<1x1x8x?xf32>
    %2 = tensor.insert_slice %1 into %arg[0, 0, 0, %iv] [1, 1, 8, %size] [1, 1, 1, 1] : tensor<1x1x8x?xf32> into tensor<1x1x8x?xf32>
    scf.yield %2 : tensor<1x1x8x?xf32>
  }
  return %0 : tensor<1x1x8x?xf32>
}
// CHECK-LABEL: func.func @mmt4d_scalable_inner_tiles_unmasked(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[PAD:.+]] = ub.poison : f32
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask
// CHECK:         scf.for
// CHECK:           %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x?x1xf32> to tensor<1x1x?x1xf32>
// CHECK:           %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x8x?xf32> to tensor<1x1x8x?xf32>
// CHECK:           %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[PAD]] {in_bounds = [true, true, true, true]} : tensor<1x1x8x1xf32>, vector<1x1x8x1xf32>
// CHECK:           %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[PAD]] {in_bounds = [true, true, true, true]} : tensor<1x1x?x1xf32>, vector<1x1x[8]x1xf32>
// CHECK:           %[[ACC_VEC:.+]] = vector.transfer_read %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[PAD]] {in_bounds = [true, true, true, true]} : tensor<1x1x8x?xf32>, vector<1x1x8x[8]xf32>
// CHECK:           %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[ACC_VEC]] : vector<1x1x8x1xf32>, vector<1x1x[8]x1xf32> into vector<1x1x8x[8]xf32>
// CHECK:           vector.transfer_write %[[RES]], %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]] {in_bounds = [true, true, true, true]} : vector<1x1x8x[8]xf32>, tensor<1x1x8x?xf32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask

// -----

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 0, 1, 0, 0, 1]>
func.func @batch_mmt4d_scalable_inner_tiles_unmasked(%lhs: tensor<1x1x1x8x1xf32>, %rhs: tensor<1x1x1x?x1xf32>, %acc: tensor<1x1x1x8x?xf32>) -> tensor<1x1x1x8x?xf32>
    attributes {hal.executable.target = #aarch64_sve} {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %0 = scf.for %iv = %c0 to %n0 step %n0 iter_args(%arg = %acc) -> (tensor<1x1x1x8x?xf32>) {
    %vscale_1 = vector.vscale
    %n0_1 = arith.muli %vscale_1, %c8 : index
    %size = affine.min affine_map<(d0)[s0, s1] -> (-d0 + s0, s1)>(%iv)[%n0, %n0_1]
    %rhs_tile = tensor.extract_slice %rhs[0, 0, 0, %iv, 0] [1, 1, 1, %size, 1] [1, 1, 1, 1, 1] : tensor<1x1x1x?x1xf32> to tensor<1x1x1x?x1xf32>
    %acc_tile = tensor.extract_slice %arg[0, 0, 0, 0, %iv] [1, 1, 1, 8, %size] [1, 1, 1, 1, 1] : tensor<1x1x1x8x?xf32> to tensor<1x1x1x8x?xf32>
    %1 = linalg.batch_mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x1x8x1xf32>, tensor<1x1x1x?x1xf32>) outs(%acc_tile : tensor<1x1x1x8x?xf32>) -> tensor<1x1x1x8x?xf32>
    %2 = tensor.insert_slice %1 into %arg[0, 0, 0, 0, %iv] [1, 1, 1, 8, %size] [1, 1, 1, 1, 1] : tensor<1x1x1x8x?xf32> into tensor<1x1x1x8x?xf32>
    scf.yield %2 : tensor<1x1x1x8x?xf32>
  }
  return %0 : tensor<1x1x1x8x?xf32>
}
// CHECK-LABEL: func.func @batch_mmt4d_scalable_inner_tiles_unmasked(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[PAD:.+]] = ub.poison : f32
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask
// CHECK:         scf.for
// CHECK:           %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x1x?x1xf32> to tensor<1x1x1x?x1xf32>
// CHECK:           %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x1x8x?xf32> to tensor<1x1x1x8x?xf32>
// CHECK:           %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[PAD]] {in_bounds = [true, true, true, true, true]} : tensor<1x1x1x8x1xf32>, vector<1x1x1x8x1xf32>
// CHECK:           %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[PAD]] {in_bounds = [true, true, true, true, true]} : tensor<1x1x1x?x1xf32>, vector<1x1x1x[8]x1xf32>
// CHECK:           %[[ACC_VEC:.+]] = vector.transfer_read %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]], %[[PAD]] {in_bounds = [true, true, true, true, true]} : tensor<1x1x1x8x?xf32>, vector<1x1x1x8x[8]xf32>
// CHECK:           %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[ACC_VEC]] : vector<1x1x1x8x1xf32>, vector<1x1x1x[8]x1xf32> into vector<1x1x1x8x[8]xf32>
// CHECK:           vector.transfer_write %[[RES]], %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]] {in_bounds = [true, true, true, true, true]} : vector<1x1x1x8x[8]xf32>, tensor<1x1x1x8x?xf32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask

// -----

// A tuned config with an outer reduction (K1) tile of 4 for K1 = 129 leaves a
// partial last tile of one element, so the K1 size is only bounded by the
// vector size, not equal to it. The mmt4d keeps its masks.

#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, 8, 0], vector_reduction = [0, 0, 4, 0, 0, 1]>
func.func @mmt4d_partial_outer_reduction_tile_masked(%lhs: tensor<1x129x8x1xf32>, %rhs: tensor<1x129x8x1xf32>, %acc: tensor<1x1x8x8xf32>) -> tensor<1x1x8x8xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c129 = arith.constant 129 : index
  %0 = scf.for %iv = %c0 to %c129 step %c4 iter_args(%arg = %acc) -> (tensor<1x1x8x8xf32>) {
    %size = affine.min affine_map<(d0) -> (-d0 + 129, 4)>(%iv)
    %lhs_tile = tensor.extract_slice %lhs[0, %iv, 0, 0] [1, %size, 8, 1] [1, 1, 1, 1] : tensor<1x129x8x1xf32> to tensor<1x?x8x1xf32>
    %rhs_tile = tensor.extract_slice %rhs[0, %iv, 0, 0] [1, %size, 8, 1] [1, 1, 1, 1] : tensor<1x129x8x1xf32> to tensor<1x?x8x1xf32>
    %1 = linalg.mmt4d {lowering_config = #config} ins(%lhs_tile, %rhs_tile : tensor<1x?x8x1xf32>, tensor<1x?x8x1xf32>) outs(%arg : tensor<1x1x8x8xf32>) -> tensor<1x1x8x8xf32>
    scf.yield %1 : tensor<1x1x8x8xf32>
  }
  return %0 : tensor<1x1x8x8xf32>
}
// CHECK-LABEL: func.func @mmt4d_partial_outer_reduction_tile_masked(
// CHECK:         scf.for %[[IV:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args
// CHECK:           %[[SIZE:.+]] = affine.min #{{.+}}(%[[IV]])
// CHECK:           %[[LHS_MASK:.+]] = vector.create_mask %{{.+}}, %[[SIZE]], %{{.+}}, %{{.+}} : vector<1x4x8x1xi1>
// CHECK:           vector.transfer_read {{.+}}, %[[LHS_MASK]] {in_bounds = [true, true, true, true]} : tensor<1x?x8x1xf32>, vector<1x4x8x1xf32>
// CHECK:           %[[RHS_MASK:.+]] = vector.create_mask %{{.+}}, %[[SIZE]], %{{.+}}, %{{.+}} : vector<1x4x8x1xi1>
// CHECK:           vector.transfer_read {{.+}}, %[[RHS_MASK]] {in_bounds = [true, true, true, true]} : tensor<1x?x8x1xf32>, vector<1x4x8x1xf32>
// CHECK:           %[[MASK:.+]] = vector.create_mask %{{.+}}, %{{.+}}, %[[SIZE]], %{{.+}}, %{{.+}}, %{{.+}} : vector<1x1x4x8x8x1xi1>
// CHECK:           vector.mask %[[MASK]] { vector.contract

// -----

// The mask decision is per op: in a function with an unmasked mmt4d, a dynamic
// elementwise op still gets its mask.

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 1, 0, 0, 1]>
#config_ew = #iree_cpu.lowering_config<vector_common_parallel = [[8]]>
func.func @mmt4d_unmasked_with_masked_elementwise(%lhs: tensor<1x1x8x1xf32>, %rhs: tensor<1x1x?x1xf32>, %acc: tensor<1x1x8x?xf32>, %bias: tensor<?xf32>) -> (tensor<1x1x8x?xf32>, tensor<?xf32>)
    attributes {hal.executable.target = #aarch64_sve} {
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %rhs_tile = tensor.extract_slice %rhs[0, 0, 0, 0] [1, 1, %n0, 1] [1, 1, 1, 1] : tensor<1x1x?x1xf32> to tensor<1x1x?x1xf32>
  %acc_tile = tensor.extract_slice %acc[0, 0, 0, 0] [1, 1, 8, %n0] [1, 1, 1, 1] : tensor<1x1x8x?xf32> to tensor<1x1x8x?xf32>
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x8x1xf32>, tensor<1x1x?x1xf32>) outs(%acc_tile : tensor<1x1x8x?xf32>) -> tensor<1x1x8x?xf32>
  %1 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%bias : tensor<?xf32>) attrs = {lowering_config = #config_ew} {
  ^bb0(%out: f32):
    %2 = arith.maximumf %out, %out : f32
    linalg.yield %2 : f32
  } -> tensor<?xf32>
  return %0, %1 : tensor<1x1x8x?xf32>, tensor<?xf32>
}
// CHECK-LABEL: func.func @mmt4d_unmasked_with_masked_elementwise(
// CHECK-SAME:    %[[BIAS:[a-zA-Z0-9]+]]: tensor<?xf32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask
// CHECK:         vector.transfer_read %{{[^ ,]+}}[%{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x8x1xf32>, vector<1x1x8x1xf32>
// CHECK:         vector.transfer_read %{{[^ ,]+}}[%{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x?x1xf32>, vector<1x1x[8]x1xf32>
// CHECK:         vector.transfer_read %{{[^ ,]+}}[%{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x8x?xf32>, vector<1x1x8x[8]xf32>
// CHECK-NOT:     vector.mask
// CHECK:         vector.contract
// CHECK:         vector.transfer_write %{{[^ ,]+}}, %{{[^ ,]+}}[%{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}, %{{[^ ,]+}}] {in_bounds = [true, true, true, true]} : vector<1x1x8x[8]xf32>, tensor<1x1x8x?xf32>
// CHECK:         %[[EW_MASK:.+]] = vector.create_mask %{{.+}} : vector<[8]xi1>
// CHECK:         vector.transfer_read %[[BIAS]][%{{[^ ,]+}}], %{{[^ ,]+}}, %[[EW_MASK]] {in_bounds = [true]} : tensor<?xf32>, vector<[8]xf32>
// CHECK:         vector.transfer_write %{{[^ ,]+}}, %[[BIAS]][%{{[^ ,]+}}], %[[EW_MASK]] {in_bounds = [true]} : vector<[8]xf32>, tensor<?xf32>

// -----

// Data-tiled mmt4d whose body widens equal LHS and RHS element types to the
// accumulator type is vectorized to a vector.contract on the input types,
// without materializing operand extensions. (The f32 mmt4d cases above have no
// extensions to drop and keep the default path.)

#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, 8, 0], vector_reduction = [0, 0, 1, 0, 0, 1]>
func.func @mmt4d_bf16_static_inner_tiles(%lhs: tensor<1x1x8x1xbf16>, %rhs: tensor<1x1x8x1xbf16>, %acc: tensor<1x1x8x8xf32>) -> tensor<1x1x8x8xf32> {
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs : tensor<1x1x8x1xbf16>, tensor<1x1x8x1xbf16>) outs(%acc : tensor<1x1x8x8xf32>) -> tensor<1x1x8x8xf32>
  return %0 : tensor<1x1x8x8xf32>
}
// CHECK-LABEL: func.func @mmt4d_bf16_static_inner_tiles(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[RHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[ACC:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]]{{.+}} : tensor<1x1x8x1xbf16>, vector<1x1x8x1xbf16>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS]]{{.+}} : tensor<1x1x8x1xbf16>, vector<1x1x8x1xbf16>
// CHECK-DAG:     %[[ACC_VEC:.+]] = vector.transfer_read %[[ACC]]{{.+}} : tensor<1x1x8x8xf32>, vector<1x1x8x8xf32>
// CHECK-NOT:     arith.extf
// CHECK:         %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[ACC_VEC]] : vector<1x1x8x1xbf16>, vector<1x1x8x1xbf16> into vector<1x1x8x8xf32>
// CHECK:         vector.transfer_write %[[RES]], %[[ACC]]

// -----

// The scalable inner tile is a full tile of 8 * vscale; the masks of the
// transfers fold away.

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 1, 0, 0, 1]>
func.func @mmt4d_bf16_scalable_inner_tiles(%lhs: tensor<1x1x8x1xbf16>, %rhs: tensor<1x1x?x1xbf16>, %acc: tensor<1x1x8x?xf32>) -> tensor<1x1x8x?xf32>
    attributes {hal.executable.target = #aarch64_sve} {
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %rhs_tile = tensor.extract_slice %rhs[0, 0, 0, 0] [1, 1, %n0, 1] [1, 1, 1, 1] : tensor<1x1x?x1xbf16> to tensor<1x1x?x1xbf16>
  %acc_tile = tensor.extract_slice %acc[0, 0, 0, 0] [1, 1, 8, %n0] [1, 1, 1, 1] : tensor<1x1x8x?xf32> to tensor<1x1x8x?xf32>
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x8x1xbf16>, tensor<1x1x?x1xbf16>) outs(%acc_tile : tensor<1x1x8x?xf32>) -> tensor<1x1x8x?xf32>
  return %0 : tensor<1x1x8x?xf32>
}
// CHECK-LABEL: func.func @mmt4d_bf16_scalable_inner_tiles(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x?x1xbf16> to tensor<1x1x?x1xbf16>
// CHECK-DAG:     %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x8x?xf32> to tensor<1x1x8x?xf32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x8x1xbf16>, vector<1x1x8x1xbf16>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x?x1xbf16>, vector<1x1x[8]x1xbf16>
// CHECK-DAG:     %[[ACC_VEC:.+]] = vector.transfer_read %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x8x?xf32>, vector<1x1x8x[8]xf32>
// CHECK-NOT:     arith.extf
// CHECK-NOT:     vector.mask
// CHECK:         %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[ACC_VEC]] : vector<1x1x8x1xbf16>, vector<1x1x[8]x1xbf16> into vector<1x1x8x[8]xf32>
// CHECK:         vector.transfer_write %[[RES]], %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]] {in_bounds = [true, true, true, true]} : vector<1x1x8x[8]xf32>, tensor<1x1x8x?xf32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask

// -----

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 1, 0, 0, 8]>
func.func @mmt4d_i8_scalable_inner_tiles(%lhs: tensor<1x1x8x8xi8>, %rhs: tensor<1x1x?x8xi8>, %acc: tensor<1x1x8x?xi32>) -> tensor<1x1x8x?xi32>
    attributes {hal.executable.target = #aarch64_sve} {
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %rhs_tile = tensor.extract_slice %rhs[0, 0, 0, 0] [1, 1, %n0, 8] [1, 1, 1, 1] : tensor<1x1x?x8xi8> to tensor<1x1x?x8xi8>
  %acc_tile = tensor.extract_slice %acc[0, 0, 0, 0] [1, 1, 8, %n0] [1, 1, 1, 1] : tensor<1x1x8x?xi32> to tensor<1x1x8x?xi32>
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x8x8xi8>, tensor<1x1x?x8xi8>) outs(%acc_tile : tensor<1x1x8x?xi32>) -> tensor<1x1x8x?xi32>
  return %0 : tensor<1x1x8x?xi32>
}
// CHECK-LABEL: func.func @mmt4d_i8_scalable_inner_tiles(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x?x8xi8> to tensor<1x1x?x8xi8>
// CHECK-DAG:     %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x8x?xi32> to tensor<1x1x8x?xi32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x8x8xi8>, vector<1x1x8x8xi8>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x?x8xi8>, vector<1x1x[8]x8xi8>
// CHECK-DAG:     %[[ACC_VEC:.+]] = vector.transfer_read %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true]} : tensor<1x1x8x?xi32>, vector<1x1x8x[8]xi32>
// CHECK-NOT:     arith.extsi
// CHECK-NOT:     vector.mask
// CHECK:         %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[ACC_VEC]] : vector<1x1x8x8xi8>, vector<1x1x[8]x8xi8> into vector<1x1x8x[8]xi32>
// CHECK:         vector.transfer_write %[[RES]], %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]]] {in_bounds = [true, true, true, true]} : vector<1x1x8x[8]xi32>, tensor<1x1x8x?xi32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask

// -----

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 0, 1, 0, 0, 8]>
func.func @batch_mmt4d_i8_scalable_inner_tiles(%lhs: tensor<1x1x1x8x8xi8>, %rhs: tensor<1x1x1x?x8xi8>, %acc: tensor<1x1x1x8x?xi32>) -> tensor<1x1x1x8x?xi32>
    attributes {hal.executable.target = #aarch64_sve} {
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %rhs_tile = tensor.extract_slice %rhs[0, 0, 0, 0, 0] [1, 1, 1, %n0, 8] [1, 1, 1, 1, 1] : tensor<1x1x1x?x8xi8> to tensor<1x1x1x?x8xi8>
  %acc_tile = tensor.extract_slice %acc[0, 0, 0, 0, 0] [1, 1, 1, 8, %n0] [1, 1, 1, 1, 1] : tensor<1x1x1x8x?xi32> to tensor<1x1x1x8x?xi32>
  %0 = linalg.batch_mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x1x8x8xi8>, tensor<1x1x1x?x8xi8>) outs(%acc_tile : tensor<1x1x1x8x?xi32>) -> tensor<1x1x1x8x?xi32>
  return %0 : tensor<1x1x1x8x?xi32>
}
// CHECK-LABEL: func.func @batch_mmt4d_i8_scalable_inner_tiles(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[RHS_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x1x?x8xi8> to tensor<1x1x1x?x8xi8>
// CHECK-DAG:     %[[ACC_TILE:.+]] = tensor.extract_slice %{{.+}} : tensor<1x1x1x8x?xi32> to tensor<1x1x1x8x?xi32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true, true]} : tensor<1x1x1x8x8xi8>, vector<1x1x1x8x8xi8>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true, true]} : tensor<1x1x1x?x8xi8>, vector<1x1x1x[8]x8xi8>
// CHECK-DAG:     %[[ACC_VEC:.+]] = vector.transfer_read %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]], %{{[^ ,]+}} {in_bounds = [true, true, true, true, true]} : tensor<1x1x1x8x?xi32>, vector<1x1x1x8x[8]xi32>
// CHECK-NOT:     arith.extsi
// CHECK-NOT:     vector.mask
// CHECK:         %[[RES:.+]] = vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %[[ACC_VEC]] : vector<1x1x1x8x8xi8>, vector<1x1x1x[8]x8xi8> into vector<1x1x1x8x[8]xi32>
// CHECK:         vector.transfer_write %[[RES]], %[[ACC_TILE]][%[[C0]], %[[C0]], %[[C0]], %[[C0]], %[[C0]]] {in_bounds = [true, true, true, true, true]} : vector<1x1x1x8x[8]xi32>, tensor<1x1x1x8x?xi32>
// CHECK-NOT:     vector.create_mask
// CHECK-NOT:     vector.mask

// -----

// A clipped widening tile: an outer reduction (K1) tile of 4 for K1 = 53 leaves
// a partial last tile. The two K1-dependent input reads stay bounds-safe: they
// are masked and padded with zero.

#riscv = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+v", target_triple = "riscv64-none-elf", vscale_range = [4, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 7, [8], 0], vector_reduction = [0, 0, 4, 0, 0, 1]>
func.func @mmt4d_i8_partial_outer_reduction_tile(%lhs: tensor<1x53x7x1xi8>, %rhs: tensor<1x53x?x1xi8>, %acc: tensor<1x1x7x?xi32>) -> tensor<1x1x7x?xi32>
    attributes {hal.executable.target = #riscv} {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c53 = arith.constant 53 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %acc_tile = tensor.extract_slice %acc[0, 0, 0, 0] [1, 1, 7, %n0] [1, 1, 1, 1] : tensor<1x1x7x?xi32> to tensor<1x1x7x?xi32>
  %0 = scf.for %iv = %c0 to %c53 step %c4 iter_args(%arg = %acc_tile) -> (tensor<1x1x7x?xi32>) {
    %size = affine.min affine_map<(d0) -> (-d0 + 53, 4)>(%iv)
    %lhs_tile = tensor.extract_slice %lhs[0, %iv, 0, 0] [1, %size, 7, 1] [1, 1, 1, 1] : tensor<1x53x7x1xi8> to tensor<1x?x7x1xi8>
    %rhs_tile = tensor.extract_slice %rhs[0, %iv, 0, 0] [1, %size, %n0, 1] [1, 1, 1, 1] : tensor<1x53x?x1xi8> to tensor<1x?x?x1xi8>
    %1 = linalg.mmt4d {lowering_config = #config} ins(%lhs_tile, %rhs_tile : tensor<1x?x7x1xi8>, tensor<1x?x?x1xi8>) outs(%arg : tensor<1x1x7x?xi32>) -> tensor<1x1x7x?xi32>
    scf.yield %1 : tensor<1x1x7x?xi32>
  }
  return %0 : tensor<1x1x7x?xi32>
}
// CHECK-LABEL: func.func @mmt4d_i8_partial_outer_reduction_tile(
// CHECK-DAG:     %[[ZERO:.+]] = arith.constant 0 : i8
// CHECK:         scf.for %[[IV:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args
// CHECK:           %[[SIZE:.+]] = affine.min #{{.+}}(%[[IV]])
// CHECK:           %[[LHS_TILE:.+]] = tensor.extract_slice {{.+}} to tensor<1x?x7x1xi8>
// CHECK:           %[[RHS_TILE:.+]] = tensor.extract_slice {{.+}} to tensor<1x?x?x1xi8>
// CHECK:           %[[LHS_MASK:.+]] = vector.create_mask %{{.+}}, %[[SIZE]], %{{.+}}, %{{.+}} : vector<1x4x7x1xi1>
// CHECK:           %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS_TILE]]{{\[}}%{{.+}}], %[[ZERO]], %[[LHS_MASK]] {in_bounds = [true, true, true, true]} : tensor<1x?x7x1xi8>, vector<1x4x7x1xi8>
// CHECK:           %[[RHS_MASK:.+]] = vector.create_mask %{{.+}}, %[[SIZE]], %{{.+}}, %{{.+}} : vector<1x4x[8]x1xi1>
// CHECK:           %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS_TILE]]{{\[}}%{{.+}}], %[[ZERO]], %[[RHS_MASK]] {in_bounds = [true, true, true, true]} : tensor<1x?x?x1xi8>, vector<1x4x[8]x1xi8>
// CHECK-NOT:     arith.extsi
// CHECK:           vector.contract {{.+}} %[[LHS_VEC]], %[[RHS_VEC]], %{{.+}} : vector<1x4x7x1xi8>, vector<1x4x[8]x1xi8> into vector<1x1x7x[8]xi32>

// -----

// Negative test: the body truncates the inputs (f32 x f32 -> f16), which a
// vector.contract on the input types cannot express. The arith.truncf ops are
// kept.

#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, 8, 0], vector_reduction = [0, 0, 1, 0, 0, 1]>
func.func @mmt4d_f32_f16_acc_keeps_truncf(%lhs: tensor<1x1x8x1xf32>, %rhs: tensor<1x1x8x1xf32>, %acc: tensor<1x1x8x8xf16>) -> tensor<1x1x8x8xf16> {
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs : tensor<1x1x8x1xf32>, tensor<1x1x8x1xf32>) outs(%acc : tensor<1x1x8x8xf16>) -> tensor<1x1x8x8xf16>
  return %0 : tensor<1x1x8x8xf16>
}
// CHECK-LABEL: func.func @mmt4d_f32_f16_acc_keeps_truncf(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[RHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]]{{.+}} : tensor<1x1x8x1xf32>, vector<1x1x8x1xf32>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS]]{{.+}} : tensor<1x1x8x1xf32>, vector<1x1x8x1xf32>
// CHECK-DAG:     %[[LHS_TRUNC:.+]] = arith.truncf %[[LHS_VEC]] : vector<1x1x8x1xf32> to vector<1x1x8x1xf16>
// CHECK-DAG:     %[[RHS_TRUNC:.+]] = arith.truncf %[[RHS_VEC]] : vector<1x1x8x1xf32> to vector<1x1x8x1xf16>
// CHECK:         vector.contract {{.+}} %[[LHS_TRUNC]], %[[RHS_TRUNC]], %{{.+}} : vector<1x1x8x1xf16>, vector<1x1x8x1xf16> into vector<1x1x8x8xf16>

// -----

// Negative test: an outer reduction (K1) vector size of 3 and an inner (K0) one
// of 2 give two non-unit reduction dims, which the LLVMCPU lowering of a
// contraction with different input and accumulator types does not handle. The
// operands are extended explicitly.

#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, 8, 0], vector_reduction = [0, 0, 3, 0, 0, 2]>
func.func @mmt4d_i8_two_non_unit_reductions(%lhs: tensor<1x3x8x2xi8>, %rhs: tensor<1x3x8x2xi8>, %acc: tensor<1x1x8x8xi32>) -> tensor<1x1x8x8xi32> {
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs : tensor<1x3x8x2xi8>, tensor<1x3x8x2xi8>) outs(%acc : tensor<1x1x8x8xi32>) -> tensor<1x1x8x8xi32>
  return %0 : tensor<1x1x8x8xi32>
}
// CHECK-LABEL: func.func @mmt4d_i8_two_non_unit_reductions(
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]
// CHECK-SAME:    %[[RHS:[a-zA-Z0-9]+]]
// CHECK-DAG:     %[[LHS_VEC:.+]] = vector.transfer_read %[[LHS]]{{.+}} : tensor<1x3x8x2xi8>, vector<1x3x8x2xi8>
// CHECK-DAG:     %[[RHS_VEC:.+]] = vector.transfer_read %[[RHS]]{{.+}} : tensor<1x3x8x2xi8>, vector<1x3x8x2xi8>
// CHECK-DAG:     %[[LHS_EXT:.+]] = arith.extsi %[[LHS_VEC]] : vector<1x3x8x2xi8> to vector<1x3x8x2xi32>
// CHECK-DAG:     %[[RHS_EXT:.+]] = arith.extsi %[[RHS_VEC]] : vector<1x3x8x2xi8> to vector<1x3x8x2xi32>
// CHECK:         vector.contract {{.+}} %[[LHS_EXT]], %[[RHS_EXT]], %{{.+}} : vector<1x3x8x2xi32>, vector<1x3x8x2xi32> into vector<1x1x8x8xi32>

// -----

// Negative test: LHS and RHS element types differ (i8 x i4), so the operands
// are extended to the accumulator type before the contraction.

#aarch64_sve = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu_features = "+sve", target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
#config = #iree_cpu.lowering_config<vector_common_parallel = [1, 1, 0, 8, [8], 0], vector_reduction = [0, 0, 1, 0, 0, 8]>
func.func @mmt4d_i8_i4_scalable_inner_tiles(%lhs: tensor<1x1x8x8xi8>, %rhs: tensor<1x1x?x8xi4>, %acc: tensor<1x1x8x?xi32>) -> tensor<1x1x8x?xi32>
    attributes {hal.executable.target = #aarch64_sve} {
  %c8 = arith.constant 8 : index
  %vscale = vector.vscale
  %n0 = arith.muli %vscale, %c8 : index
  %rhs_tile = tensor.extract_slice %rhs[0, 0, 0, 0] [1, 1, %n0, 8] [1, 1, 1, 1] : tensor<1x1x?x8xi4> to tensor<1x1x?x8xi4>
  %acc_tile = tensor.extract_slice %acc[0, 0, 0, 0] [1, 1, 8, %n0] [1, 1, 1, 1] : tensor<1x1x8x?xi32> to tensor<1x1x8x?xi32>
  %0 = linalg.mmt4d {lowering_config = #config} ins(%lhs, %rhs_tile : tensor<1x1x8x8xi8>, tensor<1x1x?x8xi4>) outs(%acc_tile : tensor<1x1x8x?xi32>) -> tensor<1x1x8x?xi32>
  return %0 : tensor<1x1x8x?xi32>
}
// CHECK-LABEL: func.func @mmt4d_i8_i4_scalable_inner_tiles(
// CHECK:         %[[LHS_VEC:.+]] = vector.transfer_read {{.+}} : tensor<1x1x8x8xi8>, vector<1x1x8x8xi8>
// CHECK:         %[[RHS_VEC:.+]] = vector.transfer_read {{.+}} : tensor<1x1x?x8xi4>, vector<1x1x[8]x8xi4>
// CHECK:         %[[ACC_VEC:.+]] = vector.transfer_read {{.+}} : tensor<1x1x8x?xi32>, vector<1x1x8x[8]xi32>
// CHECK:         %[[LHS_EXT:.+]] = arith.extsi %[[LHS_VEC]] : vector<1x1x8x8xi8> to vector<1x1x8x8xi32>
// CHECK:         %[[RHS_EXT:.+]] = arith.extsi %[[RHS_VEC]] : vector<1x1x[8]x8xi4> to vector<1x1x[8]x8xi32>
// CHECK:         %[[RES:.+]] = vector.contract {{.+}} %[[LHS_EXT]], %[[RHS_EXT]], %[[ACC_VEC]] : vector<1x1x8x8xi32>, vector<1x1x[8]x8xi32> into vector<1x1x8x[8]xi32>
// CHECK:         vector.transfer_write %[[RES]]
