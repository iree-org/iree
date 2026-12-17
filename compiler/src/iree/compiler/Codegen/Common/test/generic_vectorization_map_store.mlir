// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=false vectorize-map-store=true}))" --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=true vectorize-map-store=true vectorize-dynamic-map-store=true}))" --split-input-file %s | FileCheck %s --check-prefix=MASK
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=true vectorize-map-store=true}))" --split-input-file %s | FileCheck %s --check-prefix=NODYN
// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=true vectorize-map-store=true vectorize-dynamic-map-store=true use-configured-vector-sizes=false}))" --split-input-file %s | FileCheck %s --check-prefix=NOCFG

func.func @map_store(
    %input: tensor<4x16x64xf32>, %output: tensor<4x16x64xf32>
) -> tensor<4x16x64xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index, %idx2: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %idx2, %mask : index, index, index, i1
  } : tensor<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
  return %0 : tensor<4x16x64xf32>
}
// CHECK-LABEL: @map_store
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:     %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[READ:.+]] = vector.transfer_read %[[INPUT]]
//       CHECK:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  CHECK-SAME:     %[[READ]] into %[[OUTPUT]]
//       CHECK:     : vector<4x16x64xf32> into tensor<4x16x64xf32> -> tensor<4x16x64xf32>
//       CHECK:   return %[[MAP_SCATTER]] : tensor<4x16x64xf32>

// -----

func.func @no_vectorize_map_store_dynamic(
    %input: tensor<?xf32>, %output: tensor<64xf32>
) -> tensor<64xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<?xf32> into tensor<64xf32> -> tensor<64xf32>
  return %0 : tensor<64xf32>
}
// CHECK-LABEL: @no_vectorize_map_store_dynamic
//   CHECK-NOT:   vector

// -----

func.func @map_store_f4_multiple_of_byte(
    %input: tensor<2x2xf4E2M1FN>, %output: tensor<2x2xf4E2M1FN>
) -> tensor<2x2xf4E2M1FN> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %mask : index, index, i1
  } : tensor<2x2xf4E2M1FN> into tensor<2x2xf4E2M1FN> -> tensor<2x2xf4E2M1FN>
  return %0 : tensor<2x2xf4E2M1FN>
}
// CHECK-LABEL: @map_store_f4_multiple_of_byte
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:     %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[READ:.+]] = vector.transfer_read %[[INPUT]]
//       CHECK:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  CHECK-SAME:     %[[READ]] into %[[OUTPUT]]
//       CHECK:     : vector<2x2xf4E2M1FN> into tensor<2x2xf4E2M1FN> -> tensor<2x2xf4E2M1FN>
//       CHECK:   return %[[MAP_SCATTER]] : tensor<2x2xf4E2M1FN>

// -----

func.func @map_store_f4_not_multiple_of_byte(
    %input: tensor<2x1xf4E2M1FN>, %output: tensor<2x2xf4E2M1FN>
) -> tensor<2x2xf4E2M1FN> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %idx1, %mask : index, index, i1
  } : tensor<2x1xf4E2M1FN> into tensor<2x2xf4E2M1FN> -> tensor<2x2xf4E2M1FN>
  return %0 : tensor<2x2xf4E2M1FN>
}
// CHECK-LABEL: @map_store_f4_not_multiple_of_byte
//   CHECK-NOT:   vector

// -----

func.func @map_store_f4_unit_stride(
    %input: tensor<2x2xf4E2M1FN>, %output: tensor<2x4xf4E2M1FN>
) -> tensor<2x4xf4E2M1FN> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0) -> (d0 + 2)>(%idx1)
      iree_linalg_ext.yield %idx0, %1, %mask : index, index, i1
  } : tensor<2x2xf4E2M1FN> into tensor<2x4xf4E2M1FN> -> tensor<2x4xf4E2M1FN>
  return %0 : tensor<2x4xf4E2M1FN>
}
// CHECK-LABEL: @map_store_f4_unit_stride
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:     %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[READ:.+]] = vector.transfer_read %[[INPUT]]
//       CHECK:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  CHECK-SAME:     %[[READ]] into %[[OUTPUT]]
//       CHECK:     : vector<2x2xf4E2M1FN> into tensor<2x4xf4E2M1FN> -> tensor<2x4xf4E2M1FN>
//       CHECK:   return %[[MAP_SCATTER]] : tensor<2x4xf4E2M1FN>

// -----

func.func @map_store_f4_not_unit_stride(
    %input: tensor<2x2xf4E2M1FN>, %output: tensor<2x4xf4E2M1FN>
) -> tensor<2x4xf4E2M1FN> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0) -> (d0 * 2)>(%idx1)
      iree_linalg_ext.yield %idx0, %1, %mask : index, index, i1
  } : tensor<2x2xf4E2M1FN> into tensor<2x4xf4E2M1FN> -> tensor<2x4xf4E2M1FN>
  return %0 : tensor<2x4xf4E2M1FN>
}
// CHECK-LABEL: @map_store_f4_not_unit_stride
//   CHECK-NOT:   vector

// -----

func.func @map_store_f4_not_index_applied_multiple_times(
    %input: tensor<2x2xf4E2M1FN>, %output: tensor<2x4xf4E2M1FN>
) -> tensor<2x4xf4E2M1FN> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0, d1) -> (d0 + d1)>(%idx1, %idx1)
      iree_linalg_ext.yield %idx0, %1, %mask : index, index, i1
  } : tensor<2x2xf4E2M1FN> into tensor<2x4xf4E2M1FN> -> tensor<2x4xf4E2M1FN>
  return %0 : tensor<2x4xf4E2M1FN>
}
// CHECK-LABEL: @map_store_f4_not_index_applied_multiple_times
//   CHECK-NOT:   vector

// -----

func.func @map_store_f4_mask_depends_on_inner_index(
    %input: tensor<2x2xf4E2M1FN>, %output: tensor<2x4xf4E2M1FN>
) -> tensor<2x4xf4E2M1FN> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %c1 = arith.constant 1 : index
      %mask = arith.cmpi uge, %idx1, %c1 : index
      iree_linalg_ext.yield %idx0, %idx1, %mask : index, index, i1
  } : tensor<2x2xf4E2M1FN> into tensor<2x4xf4E2M1FN> -> tensor<2x4xf4E2M1FN>
  return %0 : tensor<2x4xf4E2M1FN>
}
// CHECK-LABEL: @map_store_f4_mask_depends_on_inner_index
//   CHECK-NOT:   vector

// -----

// A `map_store` whose body uses the per-group `affine.linearize_index disjoint`
// form -- the IR shape `foldReshapeIntoMapStore` emits when folding a
// `collapse_shape` per reassociation group rather than via one global linearize
// + delinearize. Vectorization accepts it when the input is statically shaped
// (the relevant criterion is `inputType.hasStaticShape()`, the index
// transformation in the body is opaque to that check).
func.func @vectorize_map_store_per_group_linearize(
    %input: tensor<2x4x16xf32>, %output: tensor<8x16xf32>
) -> tensor<8x16xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index, %idx2: index):
      %lin = affine.linearize_index disjoint [%idx0, %idx1] by (2, 4) : index
      %mask = arith.constant true
      iree_linalg_ext.yield %lin, %idx2, %mask : index, index, i1
  } : tensor<2x4x16xf32> into tensor<8x16xf32> -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
// CHECK-LABEL: @vectorize_map_store_per_group_linearize
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:     %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[READ:.+]] = vector.transfer_read %[[INPUT]]
//       CHECK:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  CHECK-SAME:     %[[READ]] into %[[OUTPUT]]
//       CHECK:     : vector<2x4x16xf32> into tensor<8x16xf32> -> tensor<8x16xf32>

// -----

// Expand-direction companion of the above: per-group `affine.delinearize_index`
// in the body (the shape emitted when folding an `expand_shape` per
// reassociation group). Same story -- vectorization is gated on the input's
// static shape, not on what the index transformation looks like.
func.func @vectorize_map_store_per_group_delinearize(
    %input: tensor<8x16xf32>, %output: tensor<2x4x16xf32>
) -> tensor<2x4x16xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %delin:2 = affine.delinearize_index %idx0 into (2, 4) : index, index
      %mask = arith.constant true
      iree_linalg_ext.yield %delin#0, %delin#1, %idx1, %mask : index, index, index, i1
  } : tensor<8x16xf32> into tensor<2x4x16xf32> -> tensor<2x4x16xf32>
  return %0 : tensor<2x4x16xf32>
}
// CHECK-LABEL: @vectorize_map_store_per_group_delinearize
//  CHECK-SAME:     %[[INPUT:[a-zA-Z0-9_]+]]
//  CHECK-SAME:     %[[OUTPUT:[a-zA-Z0-9_]+]]
//       CHECK:   %[[READ:.+]] = vector.transfer_read %[[INPUT]]
//       CHECK:   %[[MAP_SCATTER:.+]] = iree_linalg_ext.map_store
//  CHECK-SAME:     %[[READ]] into %[[OUTPUT]]
//       CHECK:     : vector<8x16xf32> into tensor<2x4x16xf32> -> tensor<2x4x16xf32>

// -----

// Dynamic-input counterpart of @vectorize_map_store_per_group_delinearize:
// the per-group form is what reaches this point in practice for CPU-tiled
// encoding relayouts, but the vectorizer still skips it because the input is
// dynamically shaped -- consistent with @no_vectorize_map_store_dynamic above.
// The per-group fold's payoff is at the later scalarization stage (static
// shifts/masks instead of dynamic integer division per element), not at
// vectorization.
func.func @no_vectorize_map_store_per_group_delinearize_dynamic(
    %input: tensor<?xf32>, %output: tensor<?x4xf32>, %d0 : index
) -> tensor<?x4xf32> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %delin:2 = affine.delinearize_index %idx0 into (%d0, 4) : index, index
      %mask = arith.constant true
      iree_linalg_ext.yield %delin#0, %delin#1, %mask : index, index, i1
  } : tensor<?xf32> into tensor<?x4xf32> -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}
// CHECK-LABEL: @no_vectorize_map_store_per_group_delinearize_dynamic
//   CHECK-NOT:   vector

// -----

// A partial 1-D tile: the input size is bounded by 16, so the input is read
// with a mask into vector<16xi8>, and the lanes past the tile are masked off
// in the yielded mask.
func.func @map_store_partial_tile(
    %src: tensor<100xi8>, %output: tensor<100xi8>, %iv: index
) -> tensor<100xi8> {
  %size = affine.min affine_map<(d0) -> (-d0 + 100, 16)>(%iv)
  %input = tensor.extract_slice %src[%iv] [%size] [1] : tensor<100xi8> to tensor<?xi8>
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx0)[%iv]
      iree_linalg_ext.yield %1, %mask : index, i1
  } : tensor<?xi8> into tensor<100xi8> -> tensor<100xi8>
  return %0 : tensor<100xi8>
}
// The first RUN line (no masking) leaves it scalar.
// CHECK-LABEL: @map_store_partial_tile
//   CHECK-NOT:   vector.transfer_read

// Without vectorize-dynamic-map-store the dynamic input stays scalar.
// NODYN-LABEL: @map_store_partial_tile
//   NODYN-NOT:   vector.transfer_read
//       NODYN:   iree_linalg_ext.map_store
//       NODYN:   } : tensor<?xi8> into tensor<100xi8> -> tensor<100xi8>

// MASK-LABEL: @map_store_partial_tile
//  MASK-SAME:     %[[SRC:[a-zA-Z0-9_]+]]
//  MASK-SAME:     %[[OUTPUT:[a-zA-Z0-9_]+]]
//       MASK:   %[[SIZE:.+]] = affine.min
//       MASK:   %[[INPUT:.+]] = tensor.extract_slice %[[SRC]]
//       MASK:   %[[READ_MASK:.+]] = vector.create_mask %[[SIZE]] : vector<16xi1>
//       MASK:   %[[READ:.+]] = vector.transfer_read %[[INPUT]]{{.+}}, %[[READ_MASK]] {in_bounds = [true]} : tensor<?xi8>, vector<16xi8>
//       MASK:   iree_linalg_ext.map_store %[[READ]] into %[[OUTPUT]] {
//       MASK:   ^bb0(%[[IDX:.+]]: index):
//       MASK:     %[[OUT_IDX:.+]] = affine.apply
//       MASK:     %[[IN_BOUNDS:.+]] = arith.cmpi ult, %[[IDX]], %[[SIZE]] : index
//       MASK:     iree_linalg_ext.yield %[[OUT_IDX]], %[[IN_BOUNDS]] : index, i1
//       MASK:   } : vector<16xi8> into tensor<100xi8> -> tensor<100xi8>

// -----

// A partial tile whose original yielded mask is not constant: the bounds
// check is ANDed into it.
func.func @map_store_partial_tile_with_mask(
    %src: tensor<100xi8>, %output: tensor<100xi8>, %iv: index
) -> tensor<100xi8> {
  %c90 = arith.constant 90 : index
  %size = affine.min affine_map<(d0) -> (-d0 + 100, 16)>(%iv)
  %input = tensor.extract_slice %src[%iv] [%size] [1] : tensor<100xi8> to tensor<?xi8>
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %1 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx0)[%iv]
      %mask = arith.cmpi ult, %1, %c90 : index
      iree_linalg_ext.yield %1, %mask : index, i1
  } : tensor<?xi8> into tensor<100xi8> -> tensor<100xi8>
  return %0 : tensor<100xi8>
}
// The first RUN line (no masking) leaves it scalar.
// CHECK-LABEL: @map_store_partial_tile_with_mask
//   CHECK-NOT:   vector.transfer_read

// MASK-LABEL: @map_store_partial_tile_with_mask
//       MASK:   %[[SIZE:.+]] = affine.min
//       MASK:   %[[READ:.+]] = vector.transfer_read {{.+}} : tensor<?xi8>, vector<16xi8>
//       MASK:   iree_linalg_ext.map_store %[[READ]] into
//       MASK:   ^bb0(%[[IDX:.+]]: index):
//       MASK:     %[[OUT_IDX:.+]] = affine.apply
//       MASK:     %[[ORIG_MASK:.+]] = arith.cmpi ult, %[[OUT_IDX]], %{{.+}} : index
//       MASK:     %[[IN_BOUNDS:.+]] = arith.cmpi ult, %[[IDX]], %[[SIZE]] : index
//       MASK:     %[[YIELD_MASK:.+]] = arith.andi %[[ORIG_MASK]], %[[IN_BOUNDS]] : i1
//       MASK:     iree_linalg_ext.yield %[[OUT_IDX]], %[[YIELD_MASK]] : index, i1
//       MASK:   } : vector<16xi8> into tensor<100xi8> -> tensor<100xi8>

// -----

// The vector sizes come from the map_store's own lowering config (as for
// GPU-configured map_stores). The dynamic input is only vectorized with
// vectorize-dynamic-map-store.
#config = #iree_cpu.lowering_config<vector_common_parallel = [16]>
func.func @map_store_partial_tile_configured(
    %src: tensor<100xi8>, %output: tensor<100xi8>, %iv: index
) -> tensor<100xi8> {
  %size = affine.min affine_map<(d0) -> (-d0 + 100, 16)>(%iv)
  %input = tensor.extract_slice %src[%iv] [%size] [1] : tensor<100xi8> to tensor<?xi8>
  %0 = iree_linalg_ext.map_store {lowering_config = #config} %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx0)[%iv]
      iree_linalg_ext.yield %1, %mask : index, i1
  } : tensor<?xi8> into tensor<100xi8> -> tensor<100xi8>
  return %0 : tensor<100xi8>
}
// The first RUN line (no masking) leaves it scalar.
// CHECK-LABEL: @map_store_partial_tile_configured
//   CHECK-NOT:   vector.transfer_read

// MASK-LABEL: @map_store_partial_tile_configured
//       MASK:   vector.transfer_read {{.+}} : tensor<?xi8>, vector<16xi8>
//       MASK:   } : vector<16xi8> into tensor<100xi8> -> tensor<100xi8>

// NODYN-LABEL: @map_store_partial_tile_configured
//   NODYN-NOT:   vector.transfer_read
//       NODYN:   } : tensor<?xi8> into tensor<100xi8> -> tensor<100xi8>

// -----

// The input is carried by a reduction loop; the vector sizes come from the
// full-rank vector.transfer_write that produces the loop's init, a partial
// 4x8 tile.
func.func @map_store_reduction_loop_input(
    %init_vec: vector<4x8xf32>, %rhs: tensor<10x8xf32>, %output: tensor<10x8xf32>,
    %iv: index
) -> tensor<10x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %size = affine.min affine_map<(d0) -> (-d0 + 10, 4)>(%iv)
  %empty = tensor.empty(%size) : tensor<?x8xf32>
  %init = vector.transfer_write %init_vec, %empty[%c0, %c0] {in_bounds = [false, true]} : vector<4x8xf32>, tensor<?x8xf32>
  %add = tensor.extract_slice %rhs[%iv, 0] [%size, 8] [1, 1] : tensor<10x8xf32> to tensor<?x8xf32>
  %acc = scf.for %k = %c0 to %c16 step %c1 iter_args(%arg = %init) -> (tensor<?x8xf32>) {
    %sum = linalg.generic {
        indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel"]}
        ins(%add : tensor<?x8xf32>) outs(%arg : tensor<?x8xf32>) {
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      linalg.yield %s : f32
    } -> tensor<?x8xf32>
    scf.yield %sum : tensor<?x8xf32>
  }
  %0 = iree_linalg_ext.map_store %acc into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx0)[%iv]
      iree_linalg_ext.yield %1, %idx1, %mask : index, index, i1
  } : tensor<?x8xf32> into tensor<10x8xf32> -> tensor<10x8xf32>
  return %0 : tensor<10x8xf32>
}
// The first RUN line (no masking) leaves it scalar.
// CHECK-LABEL: @map_store_reduction_loop_input
//   CHECK-NOT:   vector.transfer_read

// MASK-LABEL: @map_store_reduction_loop_input
//       MASK:   %[[ACC:.+]] = scf.for
//       MASK:   %[[DIM:.+]] = tensor.dim %[[ACC]], %{{.+}} : tensor<?x8xf32>
//       MASK:   %[[READ_MASK:.+]] = vector.create_mask %[[DIM]], %{{.+}} : vector<4x8xi1>
//       MASK:   %[[READ:.+]] = vector.transfer_read %[[ACC]]{{.+}}, %[[READ_MASK]] {in_bounds = [true, true]} : tensor<?x8xf32>, vector<4x8xf32>
//       MASK:   iree_linalg_ext.map_store %[[READ]] into
//       MASK:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       MASK:     %[[IN_BOUNDS:.+]] = arith.cmpi ult, %[[IDX0]], %[[DIM]] : index
//       MASK:     iree_linalg_ext.yield %{{.+}}, %[[IDX1]], %[[IN_BOUNDS]] : index, index, i1
//       MASK:   } : vector<4x8xf32> into tensor<10x8xf32> -> tensor<10x8xf32>

// -----

// The input size has no constant upper bound, so the map_store is not
// vectorized.
func.func @map_store_unbounded_stays_scalar(
    %src: tensor<100xf32>, %output: tensor<100xf32>, %size: index
) -> tensor<100xf32> {
  %input = tensor.extract_slice %src[0] [%size] [1] : tensor<100xf32> to tensor<?xf32>
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>
  return %0 : tensor<100xf32>
}
// The first RUN line (no masking) leaves it scalar.
// CHECK-LABEL: @map_store_unbounded_stays_scalar
//   CHECK-NOT:   vector.transfer_read

// MASK-LABEL: @map_store_unbounded_stays_scalar
//   MASK-NOT:   vector
//       MASK:   iree_linalg_ext.map_store
//       MASK:   } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>

// -----

// The map_store's own config gives a vector width of 16, but the input size
// has no constant upper bound (dynamic source and size), so the map_store is
// not vectorized.
#config = #iree_cpu.lowering_config<vector_common_parallel = [16]>
func.func @map_store_unknown_bound_configured_stays_scalar(
    %src: tensor<?xf32>, %output: tensor<100xf32>, %size: index
) -> tensor<100xf32> {
  %input = tensor.extract_slice %src[0] [%size] [1] : tensor<?xf32> to tensor<?xf32>
  %0 = iree_linalg_ext.map_store {lowering_config = #config} %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>
  return %0 : tensor<100xf32>
}
// MASK-LABEL: @map_store_unknown_bound_configured_stays_scalar
//   MASK-NOT:   vector
//       MASK:   iree_linalg_ext.map_store
//       MASK:   } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>

// -----

// The map_store's own config gives a vector width of 16, but the input size
// is only bounded by 17, so the input does not fit and the map_store is not
// vectorized.
#config = #iree_cpu.lowering_config<vector_common_parallel = [16]>
func.func @map_store_bound_exceeds_vector_size_stays_scalar(
    %src: tensor<100xf32>, %output: tensor<100xf32>, %iv: index
) -> tensor<100xf32> {
  %size = affine.min affine_map<(d0) -> (-d0 + 100, 17)>(%iv)
  %input = tensor.extract_slice %src[%iv] [%size] [1] : tensor<100xf32> to tensor<?xf32>
  %0 = iree_linalg_ext.map_store {lowering_config = #config} %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>
  return %0 : tensor<100xf32>
}
// MASK-LABEL: @map_store_bound_exceeds_vector_size_stays_scalar
//   MASK-NOT:   vector
//       MASK:   iree_linalg_ext.map_store
//       MASK:   } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>

// -----

// Complex elements are not supported by the map_store vectorization: a static
// input stays scalar (CHECK), and so does a bounded dynamic input with a
// configured vector width (MASK).
func.func @map_store_complex_stays_scalar(
    %input: tensor<4xcomplex<f32>>, %output: tensor<4xcomplex<f32>>
) -> tensor<4xcomplex<f32>> {
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<4xcomplex<f32>> into tensor<4xcomplex<f32>> -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}
// CHECK-LABEL: @map_store_complex_stays_scalar
//   CHECK-NOT:   vector
//       CHECK:   } : tensor<4xcomplex<f32>> into tensor<4xcomplex<f32>> -> tensor<4xcomplex<f32>>

// -----

#config = #iree_cpu.lowering_config<vector_common_parallel = [16]>
func.func @map_store_complex_dynamic_stays_scalar(
    %src: tensor<100xcomplex<f32>>, %output: tensor<100xcomplex<f32>>, %iv: index
) -> tensor<100xcomplex<f32>> {
  %size = affine.min affine_map<(d0) -> (-d0 + 100, 16)>(%iv)
  %input = tensor.extract_slice %src[%iv] [%size] [1] : tensor<100xcomplex<f32>> to tensor<?xcomplex<f32>>
  %0 = iree_linalg_ext.map_store {lowering_config = #config} %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : tensor<?xcomplex<f32>> into tensor<100xcomplex<f32>> -> tensor<100xcomplex<f32>>
  return %0 : tensor<100xcomplex<f32>>
}
// MASK-LABEL: @map_store_complex_dynamic_stays_scalar
//   MASK-NOT:   vector
//       MASK:   } : tensor<?xcomplex<f32>> into tensor<100xcomplex<f32>> -> tensor<100xcomplex<f32>>

// -----

// The vector sizes come from the lowering config of a linalg producer with a
// transposed output map: the loop-space sizes [4, 8] give [8, 4] for the
// result dims. This also holds without use-configured-vector-sizes (NOCFG),
// which only controls the op's own config. Both input dims are dynamic, so
// both bounds checks are ANDed into the yielded mask.
#config = #iree_cpu.lowering_config<vector_common_parallel = [4, 8]>
func.func @map_store_transposed_producer_config(
    %src: tensor<10x20xf32>, %output: tensor<20x10xf32>, %iv0: index, %iv1: index
) -> tensor<20x10xf32> {
  %size0 = affine.min affine_map<(d0) -> (-d0 + 10, 4)>(%iv0)
  %size1 = affine.min affine_map<(d0) -> (-d0 + 20, 8)>(%iv1)
  %in = tensor.extract_slice %src[%iv0, %iv1] [%size0, %size1] [1, 1] : tensor<10x20xf32> to tensor<?x?xf32>
  %empty = tensor.empty(%size1, %size0) : tensor<?x?xf32>
  %input = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%in : tensor<?x?xf32>) outs(%empty : tensor<?x?xf32>)
      attrs = {lowering_config = #config} {
  ^bb0(%a: f32, %b: f32):
    %1 = arith.negf %a : f32
    linalg.yield %1 : f32
  } -> tensor<?x?xf32>
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx0)[%iv1]
      %2 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx1)[%iv0]
      iree_linalg_ext.yield %1, %2, %mask : index, index, i1
  } : tensor<?x?xf32> into tensor<20x10xf32> -> tensor<20x10xf32>
  return %0 : tensor<20x10xf32>
}
// MASK-LABEL: @map_store_transposed_producer_config
//       MASK:   %[[READ:.+]] = vector.transfer_read {{.+}} : tensor<?x?xf32>, vector<8x4xf32>
//       MASK:   iree_linalg_ext.map_store %[[READ]] into
//       MASK:   ^bb0(%[[IDX0:.+]]: index, %[[IDX1:.+]]: index):
//       MASK:     %[[IN_BOUNDS0:.+]] = arith.cmpi ult, %[[IDX0]], %{{.+}} : index
//       MASK:     %[[IN_BOUNDS1:.+]] = arith.cmpi ult, %[[IDX1]], %{{.+}} : index
//       MASK:     %[[YIELD_MASK:.+]] = arith.andi %[[IN_BOUNDS0]], %[[IN_BOUNDS1]] : i1
//       MASK:     iree_linalg_ext.yield %{{.+}}, %{{.+}}, %[[YIELD_MASK]] : index, index, i1
//       MASK:   } : vector<8x4xf32> into tensor<20x10xf32> -> tensor<20x10xf32>

// NOCFG-LABEL: @map_store_transposed_producer_config
//       NOCFG:   %[[READ:.+]] = vector.transfer_read {{.+}} : tensor<?x?xf32>, vector<8x4xf32>
//       NOCFG:   iree_linalg_ext.map_store %[[READ]] into
//       NOCFG:   } : vector<8x4xf32> into tensor<20x10xf32> -> tensor<20x10xf32>

// -----

// The producer's vector sizes are scalable, which is not supported yet: the
// map_store keeps its tensor input. The input is capped at 8 independently of
// vscale, so it would fit a fixed width of 8: only the scalable flag keeps it
// scalar.
#config = #iree_cpu.lowering_config<vector_common_parallel = [[8]]>
func.func @map_store_scalable_producer_stays_scalar(
    %src: tensor<100xf32>, %output: tensor<100xf32>, %iv: index
) -> tensor<100xf32> {
  %size = affine.min affine_map<(d0) -> (-d0 + 100, 8)>(%iv)
  %in = tensor.extract_slice %src[%iv] [%size] [1] : tensor<100xf32> to tensor<?xf32>
  %empty = tensor.empty(%size) : tensor<?xf32>
  %input = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%in : tensor<?xf32>) outs(%empty : tensor<?xf32>)
      attrs = {lowering_config = #config} {
  ^bb0(%a: f32, %b: f32):
    %1 = arith.negf %a : f32
    linalg.yield %1 : f32
  } -> tensor<?xf32>
  %0 = iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      %1 = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%idx0)[%iv]
      iree_linalg_ext.yield %1, %mask : index, i1
  } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>
  return %0 : tensor<100xf32>
}
// The first RUN line (no masking) leaves it scalar.
// CHECK-LABEL: @map_store_scalable_producer_stays_scalar
//   CHECK-NOT:   vector.transfer_read

// MASK-LABEL: @map_store_scalable_producer_stays_scalar
//       MASK:   %[[INPUT:.+]] = vector.transfer_write {{.+}} : vector<[8]xf32>, tensor<?xf32>
//       MASK:   iree_linalg_ext.map_store %[[INPUT]] into
//       MASK:   } : tensor<?xf32> into tensor<100xf32> -> tensor<100xf32>
