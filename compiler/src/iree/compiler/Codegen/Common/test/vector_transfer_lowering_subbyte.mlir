// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-codegen-vector-transfer-lowering{preserve-sub-byte-masks=true},iree-codegen-emulate-narrow-type))' --split-input-file %s | FileCheck %s
// RUN: iree-opt --pass-pipeline='builtin.module(func.func(iree-codegen-vector-transfer-lowering))' --split-input-file %s | FileCheck %s --check-prefix=DEFAULT

// The bounds mask and the caller's prefix mask compose into one create_mask,
// which narrow-type emulation compresses to whole bytes.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_write_compresses(%v: vector<8xi4>, %i: index, %n: index) {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<32xi4>
  %m = vector.create_mask %n : vector<8xi1>
  vector.transfer_write %v, %buf[%i], %m : vector<8xi4>, memref<32xi4>
  return
}
// CHECK-LABEL: func.func @masked_i4_write_compresses(
// CHECK:         %[[MASK:.+]] = vector.create_mask %{{.+}} : vector<4xi1>
// CHECK:         vector.maskedload %{{.+}}[%{{.+}}], %[[MASK]], %{{.+}} : memref<16xi8>, vector<4xi1>, vector<4xi8> into vector<4xi8>
// CHECK:         vector.maskedstore %{{.+}}[%{{.+}}], %[[MASK]], %{{.+}} : memref<16xi8>, vector<4xi1>, vector<4xi8>
// CHECK-NOT:     arith.cmpi
// DEFAULT-LABEL: func.func @masked_i4_write_compresses(
// DEFAULT:         arith.cmpi
// DEFAULT-NOT:     vector.create_mask

// -----


// The same composition on a 2-D buffer: the row index folds into the byte
// offset when the buffer flattens.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_write_compresses_rows(%v: vector<8xi4>, %row: index, %i: index, %n: index) {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<5x24xi4>
  %m = vector.create_mask %n : vector<8xi1>
  vector.transfer_write %v, %buf[%row, %i], %m : vector<8xi4>, memref<5x24xi4>
  return
}
// CHECK-LABEL: func.func @masked_i4_write_compresses_rows(
// CHECK:         %[[MASK:.+]] = vector.create_mask %{{.+}} : vector<4xi1>
// CHECK:         vector.maskedload %{{.+}}[%{{.+}}], %[[MASK]], %{{.+}} : memref<60xi8>, vector<4xi1>, vector<4xi8> into vector<4xi8>
// CHECK:         vector.maskedstore %{{.+}}[%{{.+}}], %[[MASK]], %{{.+}} : memref<60xi8>, vector<4xi1>, vector<4xi8>
// CHECK-NOT:     arith.cmpi
// DEFAULT-LABEL: func.func @masked_i4_write_compresses_rows(
// DEFAULT:         arith.cmpi
// DEFAULT-NOT:     vector.create_mask

// -----

// Masked reads of a 2-D packed buffer flatten to rank 1 first.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_read_rows(%row: index, %i: index, %n: index) -> vector<8xi4> {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<6x16xi4>
  %c0_i4 = arith.constant 0 : i4
  %m = vector.create_mask %n : vector<8xi1>
  %r = vector.transfer_read %buf[%row, %i], %c0_i4, %m : memref<6x16xi4>, vector<8xi4>
  return %r : vector<8xi4>
}
// CHECK-LABEL: func.func @masked_i4_read_rows(
// CHECK:         %[[MASK:.+]] = vector.create_mask %{{.+}} : vector<4xi1>
// CHECK:         vector.maskedload %{{.+}}[%{{.+}}], %[[MASK]], %{{.+}} : memref<48xi8>, vector<4xi1>, vector<4xi8> into vector<4xi8>
// CHECK-NOT:     arith.cmpi

// -----

// Five active lanes end inside the third byte: the masked load brings that
// byte's other nibble back, and the select keeps the three inactive lanes from
// it, so only whole bytes holding active lanes are stored.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_write_keeps_inactive_lanes(%v: vector<8xi4>, %i: index) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<32xi4>
  %m = vector.create_mask %c5 : vector<8xi1>
  vector.transfer_write %v, %buf[%i], %m : vector<8xi4>, memref<32xi4>
  return
}
// CHECK-LABEL: func.func @masked_i4_write_keeps_inactive_lanes(
// CHECK-SAME:    %[[V:[a-zA-Z0-9_]+]]: vector<8xi4>
// CHECK:         %[[LANES:.+]] = vector.create_mask %{{.+}} : vector<8xi1>
// CHECK:         %[[BYTES:.+]] = vector.create_mask %{{.+}} : vector<4xi1>
// CHECK:         %[[OLD:.+]] = vector.maskedload %{{.+}}[%{{.+}}], %[[BYTES]], %{{.+}} : memref<16xi8>, vector<4xi1>, vector<4xi8> into vector<4xi8>
// CHECK:         %[[OLD4:.+]] = vector.bitcast %[[OLD]] : vector<4xi8> to vector<8xi4>
// CHECK:         %[[MERGED:.+]] = arith.select %[[LANES]], %[[V]], %[[OLD4]] : vector<8xi1>, vector<8xi4>
// CHECK:         %[[PACKED:.+]] = vector.bitcast %[[MERGED]] : vector<8xi4> to vector<4xi8>
// CHECK:         vector.maskedstore %{{.+}}[%{{.+}}], %[[BYTES]], %[[PACKED]] : memref<16xi8>, vector<4xi1>, vector<4xi8>

// -----


// The same on a 2-D buffer.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_write_keeps_inactive_lanes_rows(%v: vector<8xi4>, %row: index, %i: index) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<5x24xi4>
  %m = vector.create_mask %c5 : vector<8xi1>
  vector.transfer_write %v, %buf[%row, %i], %m : vector<8xi4>, memref<5x24xi4>
  return
}
// CHECK-LABEL: func.func @masked_i4_write_keeps_inactive_lanes_rows(
// CHECK-SAME:    %[[V:[a-zA-Z0-9_]+]]: vector<8xi4>
// CHECK:         %[[LANES:.+]] = vector.create_mask %{{.+}} : vector<8xi1>
// CHECK:         %[[BYTES:.+]] = vector.create_mask %{{.+}} : vector<4xi1>
// CHECK:         %[[OLD:.+]] = vector.maskedload %{{.+}}[%{{.+}}], %[[BYTES]], %{{.+}} : memref<60xi8>, vector<4xi1>, vector<4xi8> into vector<4xi8>
// CHECK:         %[[OLD4:.+]] = vector.bitcast %[[OLD]] : vector<4xi8> to vector<8xi4>
// CHECK:         %[[MERGED:.+]] = arith.select %[[LANES]], %[[V]], %[[OLD4]] : vector<8xi1>, vector<8xi4>
// CHECK:         %[[PACKED:.+]] = vector.bitcast %[[MERGED]] : vector<8xi4> to vector<4xi8>
// CHECK:         vector.maskedstore %{{.+}}[%{{.+}}], %[[BYTES]], %[[PACKED]] : memref<60xi8>, vector<4xi1>, vector<4xi8>

// -----

// A mask with holes cannot be compressed to whole bytes, so each active lane
// is stored on its own, with an atomic partial-byte update.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_write_with_holes(%v: vector<8xi4>, %i: index, %n: index) {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<32xi4>
  %a = vector.create_mask %n : vector<8xi1>
  %b = arith.constant dense<[true, false, true, true, false, true, true, true]> : vector<8xi1>
  %m = arith.andi %a, %b : vector<8xi1>
  vector.transfer_write %v, %buf[%i], %m : vector<8xi4>, memref<32xi4>
  return
}
// CHECK-LABEL: func.func @masked_i4_write_with_holes(
// CHECK-NOT:     vector.maskedstore
// CHECK-COUNT-8: scf.if
// CHECK:         memref.atomic_rmw
// CHECK-NOT:     vector.maskedstore

// -----


// The same on a 2-D buffer.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_write_with_holes_rows(%v: vector<8xi4>, %row: index, %i: index, %n: index) {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<5x24xi4>
  %a = vector.create_mask %n : vector<8xi1>
  %b = arith.constant dense<[true, false, true, true, false, true, true, true]> : vector<8xi1>
  %m = arith.andi %a, %b : vector<8xi1>
  vector.transfer_write %v, %buf[%row, %i], %m : vector<8xi4>, memref<5x24xi4>
  return
}
// CHECK-LABEL: func.func @masked_i4_write_with_holes_rows(
// CHECK-NOT:     vector.maskedstore
// CHECK-COUNT-8: scf.if
// CHECK:         memref.atomic_rmw
// CHECK-NOT:     vector.maskedstore

// -----

// The same holds for reads.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_read_with_holes(%i: index, %n: index) -> vector<8xi4> {
  %c0 = arith.constant 0 : index
  %c0_i4 = arith.constant 0 : i4
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<32xi4>
  %a = vector.create_mask %n : vector<8xi1>
  %b = arith.constant dense<[true, false, true, true, false, true, true, true]> : vector<8xi1>
  %m = arith.andi %a, %b : vector<8xi1>
  %r = vector.transfer_read %buf[%i], %c0_i4, %m : memref<32xi4>, vector<8xi4>
  return %r : vector<8xi4>
}
// CHECK-LABEL: func.func @masked_i4_read_with_holes(
// CHECK-NOT:     vector.maskedload
// CHECK-COUNT-8: scf.if
// CHECK-NOT:     vector.maskedload

// -----


// The same on a 2-D buffer.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @masked_i4_read_with_holes_rows(%row: index, %i: index, %n: index) -> vector<8xi4> {
  %c0 = arith.constant 0 : index
  %c0_i4 = arith.constant 0 : i4
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : memref<5x24xi4>
  %a = vector.create_mask %n : vector<8xi1>
  %b = arith.constant dense<[true, false, true, true, false, true, true, true]> : vector<8xi1>
  %m = arith.andi %a, %b : vector<8xi1>
  %r = vector.transfer_read %buf[%row, %i], %c0_i4, %m : memref<5x24xi4>, vector<8xi4>
  return %r : vector<8xi4>
}
// CHECK-LABEL: func.func @masked_i4_read_with_holes_rows(
// CHECK-NOT:     vector.maskedload
// CHECK-COUNT-8: scf.if
// CHECK-NOT:     vector.maskedload

// -----

// Functions without packed sub-byte memrefs keep today's comparison masks.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @f32_masks_still_lowered(%v: vector<8xf32>, %i: index, %n: index) {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<32xf32>
  %m = vector.create_mask %n : vector<8xi1>
  vector.transfer_write %v, %buf[%i], %m : vector<8xf32>, memref<32xf32>
  return
}
// CHECK-LABEL: func.func @f32_masks_still_lowered(
// CHECK:         arith.cmpi
// CHECK-NOT:     vector.create_mask
// CHECK:         vector.maskedstore

// -----


// The same on a 2-D f32 buffer.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @f32_masks_still_lowered_rows(%v: vector<8xf32>, %row: index, %i: index, %n: index) {
  %c0 = arith.constant 0 : index
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<5x24xf32>
  %m = vector.create_mask %n : vector<8xi1>
  vector.transfer_write %v, %buf[%row, %i], %m : vector<8xf32>, memref<5x24xf32>
  return
}
// CHECK-LABEL: func.func @f32_masks_still_lowered_rows(
// CHECK:         arith.cmpi
// CHECK-NOT:     vector.create_mask
// CHECK:         vector.maskedstore

// -----

// Unrolling a 2-D read leaves 1-D reads past the row end; they get masks too.

#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @unrolled_i4_read_rows_past_end(%i: index, %j: index) -> vector<3x8xi4> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i4
  %buf = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) : memref<6x10xi4>
  %v = vector.transfer_read %buf[%i, %j], %pad {in_bounds = [true, false]} : memref<6x10xi4>, vector<3x8xi4>
  return %v : vector<3x8xi4>
}
// CHECK-LABEL: func.func @unrolled_i4_read_rows_past_end(
// CHECK-NOT:     vector.transfer_read
// CHECK:         vector.create_mask
// CHECK-NOT:     vector.transfer_read
// CHECK:         return
