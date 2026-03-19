// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-stream-schedule-allocation, util.func(iree-stream-layout-slices, canonicalize))' %s | FileCheck %s

// End-to-end tests checking that the allocation sizes predicted by
// --iree-stream-schedule-allocation match the layout produced by
// --iree-stream-layout-slices so that every allocation stays within the max
// allocation size of the resource config.

// Tests that local transients are split into slabs that each stay within the
// limit after layout including offset alignment padding. All three 40 byte
// transients and the 16 byte dispatch result are live at the same time. The
// first slab holds two transients at offsets 0 and 64 (112 bytes); the third
// transient and the dispatch result go into a second slab at offsets 0 and 64
// (80 bytes).

#transientsConfig = #stream.resource_config<{
  max_allocation_size = 128,
  min_buffer_offset_alignment = 64,
  max_buffer_range = 1073741824,
  min_buffer_range_alignment = 16,
  index_bits = 32
}>

// CHECK-LABEL: @transientsWithinMaxAllocationSize
util.func public @transientsWithinMaxAllocationSize(%await_timepoint: !stream.timepoint) -> !stream.timepoint
    attributes {stream.resources = #transientsConfig} {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c40 = arith.constant 40 : index
  %c253_i32 = arith.constant 253 : i32
  %c254_i32 = arith.constant 254 : i32
  %c255_i32 = arith.constant 255 : i32

  // CHECK-NOT: stream.resource.pack
  // CHECK: stream.resource.alloca uninitialized {{.+}} !stream.resource<transient>{%c112}
  // CHECK: stream.resource.alloca uninitialized {{.+}} !stream.resource<transient>{%c80}
  // CHECK-NOT: stream.resource.alloca
  // CHECK: stream.cmd.execute
  %result_timepoint = stream.async.execute await(%await_timepoint) => with() {
    %0 = stream.async.splat %c253_i32 : i32 -> !stream.resource<transient>{%c40}
    %1 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%c40}
    %2 = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%c40}
    %3 = stream.async.dispatch @executable::@dispatch(%0[%c0 to %c40 for %c40], %1[%c0 to %c40 for %c40], %2[%c0 to %c40 for %c40]) : (!stream.resource<transient>{%c40}, !stream.resource<transient>{%c40}, !stream.resource<transient>{%c40}) -> !stream.resource<transient>{%c16}
    stream.yield
  } => !stream.timepoint
  util.return %result_timepoint : !stream.timepoint
}

// -----

// Tests that result allocations are split into slabs that each stay within the
// limit after layout including offset alignment padding. The first allocation
// holds two 40 byte results at offsets 0 and 64 (112 bytes); the third result
// is allocated on its own.

#resultsConfig = #stream.resource_config<{
  max_allocation_size = 128,
  min_buffer_offset_alignment = 64,
  max_buffer_range = 1073741824,
  min_buffer_range_alignment = 16,
  index_bits = 32
}>

// CHECK-LABEL: @resultsWithinMaxAllocationSize
util.func public @resultsWithinMaxAllocationSize()
    attributes {stream.resources = #resultsConfig} {
  %c40 = arith.constant 40 : index
  %c253_i32 = arith.constant 253 : i32
  %c254_i32 = arith.constant 254 : i32
  %c255_i32 = arith.constant 255 : i32

  // CHECK-NOT: stream.resource.pack
  // CHECK: %[[ALLOCA0:.+]], %{{.+}} = stream.resource.alloca uninitialized : !stream.resource<transient>{%c112}
  // CHECK: stream.resource.subview %[[ALLOCA0]][%c0] : !stream.resource<transient>{%c112} -> !stream.resource<transient>{%c40}
  // CHECK: stream.resource.subview %[[ALLOCA0]][%c64] : !stream.resource<transient>{%c112} -> !stream.resource<transient>{%c40}
  // CHECK: stream.resource.alloca uninitialized : !stream.resource<transient>{%c40}
  // CHECK-NOT: stream.resource.alloca
  // CHECK: stream.cmd.execute
  %results:3, %result_timepoint = stream.async.execute with() -> (!stream.resource<transient>{%c40}, !stream.resource<transient>{%c40}, !stream.resource<transient>{%c40}) {
    %0 = stream.async.splat %c253_i32 : i32 -> !stream.resource<transient>{%c40}
    %1 = stream.async.splat %c254_i32 : i32 -> !stream.resource<transient>{%c40}
    %2 = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%c40}
    stream.yield %0, %1, %2 : !stream.resource<transient>{%c40}, !stream.resource<transient>{%c40}, !stream.resource<transient>{%c40}
  } => !stream.timepoint

  util.optimization_barrier %result_timepoint : !stream.timepoint
  util.optimization_barrier %results#0 : !stream.resource<transient>
  util.optimization_barrier %results#1 : !stream.resource<transient>
  util.optimization_barrier %results#2 : !stream.resource<transient>
  util.return
}
