// RUN: iree-opt --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(iree-codegen-reconcile-translation-info)" %s | FileCheck %s
// RUN: iree-opt --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(iree-codegen-reconcile-translation-info{distribute-along=x})" %s | FileCheck %s --check-prefixes=CHECK,EMPTY

// Different from other files, this file is purely testing the
// `ReconcileTranslationInfoPass`. Ideally, each test file should test each pass
// individually, but the current setup does not allow it.

// Tests for the fallback stub `iree_codegen.dispatch_config` op that
// `ReconcileTranslationInfoPass` creates when no `dispatch_config` exists for
// an entry-point function (e.g. iree-opt pipeline tests that bypass
// `CreateDispatchConfigPass`).

// CHECK-LABEL: func.func @no_workload_ordinals
//       CHECK: iree_codegen.dispatch_config @no_workload_ordinals workgroup_size = [64, 1, 1]
//  CHECK-NEXT:   %[[X:.+]], %[[Y:.+]], %[[Z:.+]] = iree_tensor_ext.dispatch.workgroup_count_from_slice()
//  CHECK-NEXT:   iree_codegen.yield %[[X]], %[[Y]], %[[Z]]
func.func @no_workload_ordinals() attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline workgroup_size = [64]>
} {
  return
}

// -----

// When the function uses workload ordinals, the stub block argument list is
// sized to cover every referenced ordinal (max ordinal + 1), so that the
// later `ResolveWorkgroupCountHintsPass` can map each ordinal to a stub
// workload value.

#pipeline_layout = #hal.pipeline.layout<constants = 4, bindings = []>

// CHECK-LABEL: func.func @with_workload_ordinals
//       CHECK: iree_codegen.dispatch_config @with_workload_ordinals workgroup_size = [128, 1, 1]
//  CHECK-NEXT:   ^bb0(%[[A0:.+]]: index, %[[A1:.+]]: index, %[[A2:.+]]: index, %[[A3:.+]]: index):
//  CHECK-NEXT:   %[[X:.+]], %[[Y:.+]], %[[Z:.+]] = iree_tensor_ext.dispatch.workgroup_count_from_slice(%[[A0]], %[[A1]], %[[A2]], %[[A3]])
//  CHECK-NEXT:   iree_codegen.yield %[[X]], %[[Y]], %[[Z]]
func.func @with_workload_ordinals() attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline workgroup_size = [128]>
} {
  %p0 = hal.interface.constant.load layout(#pipeline_layout) ordinal(0) : i32
  %p1 = hal.interface.constant.load layout(#pipeline_layout) ordinal(1) : i32
  %p2 = hal.interface.constant.load layout(#pipeline_layout) ordinal(2) : i32
  %p3 = hal.interface.constant.load layout(#pipeline_layout) ordinal(3) : i32
  %x0 = arith.index_castui %p0 : i32 to index
  %x1 = arith.index_castui %p1 : i32 to index
  %x2 = arith.index_castui %p2 : i32 to index
  %x3 = arith.index_castui %p3 : i32 to index
  %a = iree_tensor_ext.dispatch.workload.ordinal %x0, 0 : index
  %b = iree_tensor_ext.dispatch.workload.ordinal %x1, 1 : index
  %c = iree_tensor_ext.dispatch.workload.ordinal %x2, 2 : index
  %d = iree_tensor_ext.dispatch.workload.ordinal %x3, 3 : index
  %ab = arith.addi %a, %b : index
  %cd = arith.addi %c, %d : index
  %abcd = arith.addi %ab, %cd : index
  iree_codegen.workgroup_count_hint(%abcd, 1, 1)
  return
}

// -----

// A public function with no `translation_info` and no callees with
// translation_info is treated as a non-entry-point helper. No stub
// `dispatch_config` is created for it.

// CHECK-LABEL: func.func @helper_without_translation_info
//   CHECK-NOT: iree_codegen.dispatch_config @helper_without_translation_info
func.func @helper_without_translation_info() {
  return
}

// -----

// A statically empty workgroup loop is removed, and the dispatch retains a
// zero workgroup count.
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
// CHECK-LABEL: func.func @empty_inner_tile
// EMPTY: iree_codegen.workgroup_count_hint(0)
func.func @empty_inner_tile() attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline workgroup_size = [1]>
} {
  %c0 = arith.constant 0 : index
  %value = arith.constant 42 : i32
  %buffer = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) : memref<1xi32>
  scf.forall (%i, %j) in (4, 0) {
    memref.store %value, %buffer[%c0] : memref<1xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// A statically empty workgroup loop is removed, and the dispatch retains a
// zero workgroup count.
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
// CHECK-LABEL: func.func @empty_outer_tile
// EMPTY: iree_codegen.workgroup_count_hint(0)
func.func @empty_outer_tile() attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline workgroup_size = [1]>
} {
  %c0 = arith.constant 0 : index
  %value = arith.constant 42 : i32
  %buffer = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) : memref<1xi32>
  scf.forall (%i, %j) in (0, 4) {
    memref.store %value, %buffer[%c0] : memref<1xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// A padding dimension can have identical dynamic bounds. The collapsed loop
// has no iterations, so it must not create a zero delinearization basis or
// retain the store. The dispatch still reports zero workgroups.
// CHECK-LABEL: func.func @empty_padding_inner
//   CHECK-NOT: scf.for
//   CHECK-NOT: affine.delinearize_index
//   CHECK-NOT: memref.store
//       CHECK: iree_codegen.workgroup_count_hint(0)
//       CHECK: return
func.func @empty_padding_inner(%m: index, %n: index, %out: memref<?x?xi32>) attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline>
} {
  %one = arith.constant 1 : i32
  scf.forall (%i, %j) = (0, %n) to (%m, %n) step (1, 64) {
    memref.store %one, %out[%i, %j] : memref<?x?xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// A zero outer extent also makes the whole iteration space empty, even when
// the inner extent remains dynamic.
// CHECK-LABEL: func.func @empty_padding_outer
//   CHECK-NOT: scf.for
//   CHECK-NOT: affine.delinearize_index
//   CHECK-NOT: memref.store
//       CHECK: iree_codegen.workgroup_count_hint(0)
//       CHECK: return
func.func @empty_padding_outer(%n: index, %out: memref<?x?xi32>) attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline>
} {
  %one = arith.constant 1 : i32
  scf.forall (%i, %j) in (0, %n) {
    memref.store %one, %out[%i, %j] : memref<?x?xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// Empty padding must not suppress a live loop sharing the same dispatch.
// CHECK-LABEL: func.func @live_loop_with_empty_padding
//       CHECK: %[[COUNT:.+]] = affine.apply affine_map<()[s0] -> (s0 ceildiv 8)>()
//       CHECK: scf.for
//       CHECK: memref.store
//   CHECK-NOT: affine.delinearize_index
//   CHECK-NOT: memref.store
//       CHECK: iree_codegen.workgroup_count_hint(%[[COUNT]])
//       CHECK: return
func.func @live_loop_with_empty_padding(%n: index, %out: memref<?xi32>) attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline>
} {
  %one = arith.constant 1 : i32
  scf.forall (%i) = (0) to (%n) step (8) {
    memref.store %one, %out[%i] : memref<?xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  scf.forall (%i, %j) = (0, %n) to (%n, %n) step (1, 64) {
    memref.store %one, %out[%i] : memref<?xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// A reversed bound interval is empty too. Its signed trip-count expression
// must not become a negative affine basis.
// CHECK-LABEL: func.func @empty_padding_reversed_bounds
//   CHECK-NOT: scf.for
//   CHECK-NOT: affine.delinearize_index
//   CHECK-NOT: memref.store
//       CHECK: iree_codegen.workgroup_count_hint(0)
//       CHECK: return
func.func @empty_padding_reversed_bounds(%n: index, %out: memref<?x?xi32>) attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline>
} {
  %one = arith.constant 1 : i32
  scf.forall (%i, %j) = (1, 0) to (0, %n) step (1, 64) {
    memref.store %one, %out[%i, %j] : memref<?x?xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// Prune the empty outer loop before collecting counts from its descendants.
// Otherwise, its erasure invalidates a previously collected inner count.
// CHECK-LABEL: func.func @empty_padding_with_nested_workgroup_loop
//   CHECK-NOT: scf.for
//   CHECK-NOT: affine.delinearize_index
//   CHECK-NOT: affine.apply
//   CHECK-NOT: memref.store
//       CHECK: iree_codegen.workgroup_count_hint(0)
//       CHECK: return
func.func @empty_padding_with_nested_workgroup_loop(%m: index, %n: index, %out: memref<?xi32>) attributes {translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline>} {
  %one = arith.constant 1 : i32
  scf.forall (%i, %j) = (0, %n) to (%m, %n) step (1, 64) {
    scf.forall (%k) = (0) to (%m) step (8) {
      memref.store %one, %out[%k] : memref<?xi32>
    } {mapping = [#iree_codegen.workgroup_mapping<x>]}
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}

// -----

// Distinct affine producers can describe the same dynamic bound. Detect this
// before collecting the nested loop, without adding proof operations to IR.
// CHECK-LABEL: func.func @equivalent_empty_bounds
//   CHECK-NOT: scf.for
//   CHECK-NOT: affine.delinearize_index
//   CHECK-NOT: memref.store
//       CHECK: iree_codegen.workgroup_count_hint(0)
//       CHECK: return
func.func @equivalent_empty_bounds(%n: index, %out: memref<?xi32>) attributes {
  translation_info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline>
} {
  %one = arith.constant 1 : i32
  %lower = affine.apply affine_map<()[s0] -> (s0 + 8)>()[%n]
  %upper = affine.apply affine_map<()[s0] -> (s0 + 8)>()[%n]
  scf.forall (%i, %j) = (0, %lower) to (%n, %upper) step (1, 64) {
    memref.store %one, %out[%i] : memref<?xi32>
  } {mapping = [#iree_codegen.workgroup_mapping<y>, #iree_codegen.workgroup_mapping<x>]}
  return
}
