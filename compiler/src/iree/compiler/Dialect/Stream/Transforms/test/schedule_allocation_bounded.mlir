// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(iree-stream-schedule-allocation{bound-transients=true})" %s | FileCheck %s
// RUN: iree-opt --split-input-file --iree-stream-schedule-allocation %s | FileCheck %s --check-prefix=DEFAULT
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(iree-stream-schedule-allocation{bound-transients=true},util.func(iree-stream-layout-slices))" %s | FileCheck %s --check-prefix=LAYOUT

// A transient whose size has a proven upper bound packs at that bound, aligned
// to the 64-byte default range alignment; the fills keep the exact sizes.
// CHECK-LABEL: @bounded_transient
// CHECK-SAME: (%[[SIZE:.+]]: index, %[[OTHER:.+]]: index)
// CHECK: %[[EXACT:.+]] = util.assume.int %[[SIZE]]<umax = 256> : index
// CHECK: %[[OTHER_EXACT:.+]] = util.assume.int %[[OTHER]]<umin = 16, umax = 96> : index
// CHECK-DAG: %[[C256:.+]] = arith.constant 256 : index
// CHECK-DAG: %[[C128:.+]] = arith.constant 128 : index
// CHECK: %[[SLICES:.+]]:3 = stream.resource.pack slices({
// CHECK-NEXT:   [0, 0] = %[[C256]],
// CHECK-NEXT:   [1, 1] = %[[C128]]
// CHECK-NEXT: })
// CHECK: stream.cmd.fill %c254_i32, %{{.+}}[%[[SLICES]]#1 for %[[EXACT]]]
// CHECK: stream.cmd.fill %c255_i32, %{{.+}}[%[[SLICES]]#2 for %[[OTHER_EXACT]]]
// With every slice bounded the slab is static.
// LAYOUT-LABEL: @bounded_transient
// LAYOUT: stream.resource.alloca uninitialized : !stream.resource<transient>{%c256{{(_[0-9]+)?}}}
// DEFAULT-LABEL: @bounded_transient
// DEFAULT: stream.resource.pack slices({
// DEFAULT-NEXT:   [0, 0] = %{{.+}},
// DEFAULT-NOT: arith.constant 256
util.func public @bounded_transient(%size: index, %other: index) -> !stream.timepoint {
  %c254_i32 = arith.constant 254 : i32
  %c255_i32 = arith.constant 255 : i32
  %exact = util.assume.int %size<umax = 256> : index
  %other_exact = util.assume.int %other<umin = 16, umax = 96> : index
  %timepoint = stream.async.execute with() {
    %0 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%exact}
    %1 = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%other_exact}
    stream.yield
  } => !stream.timepoint
  util.return %timepoint : !stream.timepoint
}

// -----

// CHECK-LABEL: @unbounded_transient
// CHECK-SAME: (%[[SIZE:.+]]: index)
// CHECK: stream.resource.pack slices({
// CHECK-NEXT:   [0, 0] = %[[SIZE]]
// CHECK-NEXT: })
util.func public @unbounded_transient(%size: index) -> !stream.timepoint {
  %c254_i32 = arith.constant 254 : i32
  %timepoint = stream.async.execute with() {
    %0 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%size}
    stream.yield
  } => !stream.timepoint
  util.return %timepoint : !stream.timepoint
}

// -----

// Bounded and unbounded transients share one slab; the bounded one is constant.
// LAYOUT-LABEL: @mixed_transients
// LAYOUT: stream.resource.alloca uninitialized : !stream.resource<transient>{%{{[0-9]+}}}
// CHECK-LABEL: @mixed_transients
// CHECK-SAME: (%[[SIZE:.+]]: index, %[[OTHER:.+]]: index)
// CHECK: %[[C64:.+]] = arith.constant 64 : index
// CHECK: stream.resource.pack slices({
// CHECK-NEXT:   [0, 0] = %[[C64]],
// CHECK-NEXT:   [1, 1] = %[[OTHER]]
// CHECK-NEXT: })
util.func public @mixed_transients(%size: index, %other: index) -> !stream.timepoint {
  %c254_i32 = arith.constant 254 : i32
  %c255_i32 = arith.constant 255 : i32
  %exact = util.assume.int %size<umax = 64> : index
  %timepoint = stream.async.execute with() {
    %0 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%exact}
    %1 = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%other}
    stream.yield
  } => !stream.timepoint
  util.return %timepoint : !stream.timepoint
}

// -----

// Capacities beyond the largest allocation keep the exact sizes.
// CHECK-LABEL: @oversized_bound
// CHECK-SAME: (%[[SIZE:.+]]: index)
// CHECK: %[[EXACT:.+]] = util.assume.int
// CHECK: stream.resource.pack slices({
// CHECK-NEXT:   [0, 0] = %[[EXACT]]
// CHECK-NEXT: })
util.func public @oversized_bound(%size: index) -> !stream.timepoint {
  %c254_i32 = arith.constant 254 : i32
  %exact = util.assume.int %size<umax = 4611686018427387904> : index
  %timepoint = stream.async.execute with() {
    %0 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%exact}
    stream.yield
  } => !stream.timepoint
  util.return %timepoint : !stream.timepoint
}

// -----

// A transient that is always empty packs at 0.
// CHECK-LABEL: @zero_bound
// CHECK: %[[C0:.+]] = arith.constant 0 : index
// CHECK: stream.resource.pack slices({
// CHECK-NEXT:   [0, 0] = %[[C0]]
// CHECK-NEXT: })
util.func public @zero_bound(%size: index) -> !stream.timepoint {
  %c254_i32 = arith.constant 254 : i32
  %exact = util.assume.int %size<umax = 0> : index
  %timepoint = stream.async.execute with() {
    %0 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%exact}
    stream.yield
  } => !stream.timepoint
  util.return %timepoint : !stream.timepoint
}

// -----

// Bounded transients that together exceed the max allocation size go into
// slabs by their bounds: with 64-byte offset alignment, no two of the 96, 80
// and 16 byte slices fit within 128 bytes. Ranges keep the exact sizes.

#boundedSlabsConfig = #stream.resource_config<{
  max_allocation_size = 128,
  min_buffer_offset_alignment = 64,
  max_buffer_range = 1073741824,
  min_buffer_range_alignment = 16,
  index_bits = 32
}>

// CHECK-LABEL: @bounded_transients_split_into_slabs
// CHECK: %[[EXACT:.+]] = util.assume.int %{{.+}}<umax = 96> : index
// CHECK-DAG: %[[C96:.+]] = arith.constant 96 : index
// CHECK-DAG: %[[C80:.+]] = arith.constant 80 : index
// CHECK: %[[SLAB0:.+]]:2 = stream.resource.pack slices({
// CHECK-NEXT:   [0, 2] = %[[C96]]
// CHECK-NEXT: })
// CHECK: stream.resource.pack slices({
// CHECK-NEXT:   [1, 2] = %[[C80]]
// CHECK-NEXT: })
// CHECK: stream.resource.pack slices({
// CHECK-NEXT:   [2, 2] = %{{.+}}
// CHECK-NEXT: })
// CHECK: stream.cmd.fill %c254_i32, %{{.+}}[%[[SLAB0]]#1 for %[[EXACT]]]
// LAYOUT-LABEL: @bounded_transients_split_into_slabs
// LAYOUT: stream.resource.alloca uninitialized : !stream.resource<transient>{%c96{{(_[0-9]+)?}}}
// LAYOUT: stream.resource.alloca uninitialized : !stream.resource<transient>{%c80{{(_[0-9]+)?}}}
// LAYOUT: stream.resource.alloca uninitialized : !stream.resource<transient>{%c16{{(_[0-9]+)?}}}
// DEFAULT-LABEL: @bounded_transients_split_into_slabs
// DEFAULT: stream.resource.pack
// DEFAULT-NOT: stream.resource.pack
// DEFAULT: util.return
util.func public @bounded_transients_split_into_slabs(%size: index, %other: index) -> !stream.timepoint
    attributes {stream.resources = #boundedSlabsConfig} {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c254_i32 = arith.constant 254 : i32
  %c255_i32 = arith.constant 255 : i32
  %exact = util.assume.int %size<umax = 96> : index
  %other_exact = util.assume.int %other<umax = 80> : index
  %timepoint = stream.async.execute with() {
    %0 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%exact}
    %1 = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%other_exact}
    %2 = stream.async.dispatch @executable::@dispatch(%0[%c0 to %exact for %exact], %1[%c0 to %other_exact for %other_exact]) : (!stream.resource<transient>{%exact}, !stream.resource<transient>{%other_exact}) -> !stream.resource<transient>{%c16}
    stream.yield
  } => !stream.timepoint
  util.return %timepoint : !stream.timepoint
}
