// RUN: iree-opt --split-input-file --allow-unregistered-dialect --pass-pipeline="builtin.module(util.func(iree-stream-schedule-execution),util.initializer(iree-stream-schedule-execution))" %s | FileCheck %s

// Tests that work on each side of a host effect stays on that side when a
// splat feeds both.

// CHECK-LABEL: @cloneAcrossBoundary
util.func public @cloneAcrossBoundary(%arg0: !stream.resource<external>) -> (!stream.resource<transient>, !stream.resource<transient>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c40 = arith.constant 40 : index
  %c96 = arith.constant 96 : index
  %c255_i32 = arith.constant 255 : i32
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@before
  // CHECK: "test.effect"
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@after
  %splat = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%c96}
  %before = stream.async.dispatch @ex::@before[%c1, %c1, %c1](%splat[%c0 to %c96 for %c96], %arg0[%c0 to %c40 for %c40]) : (!stream.resource<transient>{%c96}, !stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  "test.effect"() : () -> ()
  %after = stream.async.dispatch @ex::@after[%c1, %c1, %c1](%splat[%c0 to %c96 for %c96], %arg0[%c0 to %c40 for %c40]) : (!stream.resource<transient>{%c96}, !stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  util.return %before, %after : !stream.resource<transient>, !stream.resource<transient>
}

// -----

// Tests that a barrier separated from its producer by a host effect is not
// pulled back into the producer's execution.

// CHECK-LABEL: @syncOpAcrossBoundary
util.func public @syncOpAcrossBoundary(%arg0: !stream.resource<external>) -> !stream.resource<transient> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c40 = arith.constant 40 : index
  %c96 = arith.constant 96 : index
  // CHECK: stream.async.execute
  // CHECK-NEXT: stream.async.dispatch @ex::@produce
  // CHECK-NEXT: stream.yield
  // CHECK: "test.effect"
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@consume
  %produced = stream.async.dispatch @ex::@produce[%c1, %c1, %c1](%arg0[%c0 to %c40 for %c40]) : (!stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  "test.effect"() : () -> ()
  %ready = stream.async.barrier %produced : !stream.resource<transient>{%c96}
  %consumed = stream.async.dispatch @ex::@consume[%c1, %c1, %c1](%ready[%c0 to %c96 for %c96]) : (!stream.resource<transient>{%c96}) -> !stream.resource<transient>{%c96}
  util.return %consumed : !stream.resource<transient>
}
// -----

// Tests that the execution chained to a fence stays before the host wait on
// that fence, with loads whose transfers are outlined before the wait.

// CHECK-LABEL: @chainBeforeHostWait
util.func public @chainBeforeHostWait(%arg0: !stream.resource<external>, %arg1: !stream.resource<external>, %arg2: !stream.resource<external>, %device: !hal.device) -> !stream.resource<external> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c80 = arith.constant 80 : index
  %c-1_i32 = arith.constant -1 : i32
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@update
  // CHECK: stream.timepoint.chain_external
  // CHECK: hal.fence.await
  %t0 = stream.async.transfer %arg0 : !stream.resource<external>{%c8} -> !stream.resource<staging>{%c8}
  %l0 = stream.async.load %t0[%c0] : !stream.resource<staging>{%c8} -> i64
  %i0 = arith.index_castui %l0 : i64 to index
  %t1 = stream.async.transfer %arg1 : !stream.resource<external>{%c8} -> !stream.resource<staging>{%c8}
  %l1 = stream.async.load %t1[%c0] : !stream.resource<staging>{%c8} -> i64
  %i1 = arith.index_castui %l1 : i64 to index
  %update = stream.async.dispatch @ex::@update[%i0, %i1](%arg2[%c0 to %c80 for %c80], %i0, %i1) : (!stream.resource<external>{%c80}, index, index) -> !stream.resource<external>{%c80}
  %fence = hal.fence.create device(%device : !hal.device) flags("None") : !hal.fence
  %result, %timepoint = stream.timepoint.barrier %update : !stream.resource<external>{%c80} => !stream.timepoint
  stream.timepoint.chain_external %timepoint => (%fence : !hal.fence)
  %status = hal.fence.await until([%fence]) timeout_millis(%c-1_i32) flags("None") : i32
  util.status.check_ok %status, "async_done failed"
  util.return %result : !stream.resource<external>
}

// -----

// Tests that two submissions precede the first wait, including a wait on a
// joined fence, without a completion dependency between them.

// CHECK-LABEL: @twoStartsBeforeFirstDone
util.func public @twoStartsBeforeFirstDone(%arg0: !stream.resource<external>, %arg1: !stream.resource<external>, %device: !hal.device) -> (!stream.resource<external>, !stream.resource<external>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c48 = arith.constant 48 : index
  %c80 = arith.constant 80 : index
  %c-1_i32 = arith.constant -1 : i32
  // CHECK: stream.async.dispatch @ex::@first
  // CHECK: stream.timepoint.chain_external
  // CHECK-NOT: stream.timepoint.await
  // CHECK-NOT: await(
  // CHECK: stream.async.dispatch @ex::@second
  // CHECK: stream.timepoint.chain_external
  // CHECK: hal.fence.await until([%{{.+}}])
  // CHECK: hal.fence.await until([%{{.+}}])
  %first = stream.async.dispatch @ex::@first[%c1, %c1, %c1](%arg0[%c0 to %c80 for %c80]) : (!stream.resource<external>{%c80}) -> !stream.resource<external>{%c80}
  %fence_a = hal.fence.create device(%device : !hal.device) flags("None") : !hal.fence
  %result_a, %timepoint_a = stream.timepoint.barrier %first : !stream.resource<external>{%c80} => !stream.timepoint
  stream.timepoint.chain_external %timepoint_a => (%fence_a : !hal.fence)
  %second = stream.async.dispatch @ex::@second[%c1, %c1, %c1](%arg1[%c0 to %c48 for %c48]) : (!stream.resource<external>{%c48}) -> !stream.resource<external>{%c48}
  %fence_b = hal.fence.create device(%device : !hal.device) flags("None") : !hal.fence
  %result_b, %timepoint_b = stream.timepoint.barrier %second : !stream.resource<external>{%c48} => !stream.timepoint
  stream.timepoint.chain_external %timepoint_b => (%fence_b : !hal.fence)
  %joined = hal.fence.join at([%fence_a, %fence_b]) flags("None") -> !hal.fence
  %status_a = hal.fence.await until([%fence_a]) timeout_millis(%c-1_i32) flags("None") : i32
  util.status.check_ok %status_a, "async_done failed"
  %status_b = hal.fence.await until([%joined]) timeout_millis(%c-1_i32) flags("None") : i32
  util.status.check_ok %status_b, "async_done failed"
  util.return %result_a, %result_b : !stream.resource<external>, !stream.resource<external>
}

// -----

// Tests that the producer stays before a control-flow op holding the wait.

// CHECK-LABEL: @nestedHostWait
util.func public @nestedHostWait(%arg0: !stream.resource<external>, %device: !hal.device, %cond: i1) -> !stream.resource<external> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c80 = arith.constant 80 : index
  %c-1_i32 = arith.constant -1 : i32
  // CHECK: stream.async.dispatch @ex::@produce
  // CHECK: stream.timepoint.chain_external
  // CHECK: scf.if
  // CHECK: hal.fence.await
  %produced = stream.async.dispatch @ex::@produce[%c1, %c1, %c1](%arg0[%c0 to %c80 for %c80]) : (!stream.resource<external>{%c80}) -> !stream.resource<external>{%c80}
  %fence = hal.fence.create device(%device : !hal.device) flags("None") : !hal.fence
  %result, %timepoint = stream.timepoint.barrier %produced : !stream.resource<external>{%c80} => !stream.timepoint
  stream.timepoint.chain_external %timepoint => (%fence : !hal.fence)
  scf.if %cond {
    %status = hal.fence.await until([%fence]) timeout_millis(%c-1_i32) flags("None") : i32
    util.status.check_ok %status, "async_done failed"
  }
  util.return %result : !stream.resource<external>
}

// -----

// Tests that each global store in an initializer is a host boundary: the
// splat stored second is submitted after the first store.

util.global private mutable @first : !stream.resource<variable>
util.global private mutable @second : !stream.resource<variable>
// CHECK-LABEL: util.initializer
util.initializer {
  %c40 = arith.constant 40 : index
  %c96 = arith.constant 96 : index
  %c7_i32 = arith.constant 7 : i32
  %c255_i32 = arith.constant 255 : i32
  // CHECK: stream.async.execute
  // CHECK: util.global.store %{{.+}}, @first
  // CHECK: stream.async.execute
  // CHECK: util.global.store %{{.+}}, @second
  %first = stream.async.splat %c255_i32 : i32 -> !stream.resource<variable>{%c96}
  util.global.store %first, @first : !stream.resource<variable>
  %second = stream.async.splat %c7_i32 : i32 -> !stream.resource<variable>{%c40}
  util.global.store %second, @second : !stream.resource<variable>
  util.return
}

// -----

// Tests that host arithmetic without memory effects does not split compatible
// work, even when it is not speculatable.

// CHECK-LABEL: @sizeDivDoesNotSplit
util.func public @sizeDivDoesNotSplit(%arg0: !stream.resource<external>, %lhs: index, %rhs: index) -> (!stream.resource<transient>, !stream.resource<transient>, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c40 = arith.constant 40 : index
  %c96 = arith.constant 96 : index
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@before
  // CHECK-NOT: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@after
  %before = stream.async.dispatch @ex::@before[%c1, %c1, %c1](%arg0[%c0 to %c40 for %c40]) : (!stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  %quotient = arith.divui %lhs, %rhs : index
  %after = stream.async.dispatch @ex::@after[%c1, %c1, %c1](%arg0[%c0 to %c40 for %c40]) : (!stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  util.return %before, %after, %quotient : !stream.resource<transient>, !stream.resource<transient>, index
}

// -----

// Tests that host control flow without memory effects does not split
// compatible work.

// CHECK-LABEL: @pureIfDoesNotSplit
util.func public @pureIfDoesNotSplit(%arg0: !stream.resource<external>, %lhs: index, %rhs: index, %cond: i1) -> (!stream.resource<transient>, !stream.resource<transient>, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c40 = arith.constant 40 : index
  %c96 = arith.constant 96 : index
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@before
  // CHECK-NOT: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@after
  %before = stream.async.dispatch @ex::@before[%c1, %c1, %c1](%arg0[%c0 to %c40 for %c40]) : (!stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  %size = scf.if %cond -> index {
    %quotient = arith.divui %lhs, %rhs : index
    scf.yield %quotient : index
  } else {
    scf.yield %lhs : index
  }
  %after = stream.async.dispatch @ex::@after[%c1, %c1, %c1](%arg0[%c0 to %c40 for %c40]) : (!stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  util.return %before, %after, %size : !stream.resource<transient>, !stream.resource<transient>, index
}

// -----

// Tests that a mutable global load is a read, not a boundary: the splat and
// its consumer share one execution and the load precedes it.

util.global private mutable @count : index
// CHECK-LABEL: @mutableLoadDoesNotSplit
util.func public @mutableLoadDoesNotSplit(%arg0: !stream.resource<external>) -> !stream.resource<transient> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c40 = arith.constant 40 : index
  %c96 = arith.constant 96 : index
  %c255_i32 = arith.constant 255 : i32
  // CHECK: %[[COUNT:.+]] = util.global.load @count
  // CHECK: stream.async.execute
  // CHECK: stream.async.splat
  // CHECK-NOT: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@consume[%[[COUNT]]
  %splat = stream.async.splat %c255_i32 : i32 -> !stream.resource<transient>{%c96}
  %count = util.global.load @count : index
  %consumed = stream.async.dispatch @ex::@consume[%count, %c1, %c1](%splat[%c0 to %c96 for %c96], %arg0[%c0 to %c40 for %c40]) : (!stream.resource<transient>{%c96}, !stream.resource<external>{%c40}) -> !stream.resource<transient>{%c96}
  util.return %consumed : !stream.resource<transient>
}

// -----

// Tests that creating a fence only allocates: compatible work around it stays
// in one execution, chained to the fence before the host wait.

// CHECK-LABEL: @allocationDoesNotSplit
util.func public @allocationDoesNotSplit(%arg0: !stream.resource<external>, %device: !hal.device) -> !stream.resource<external> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c80 = arith.constant 80 : index
  %c-1_i32 = arith.constant -1 : i32
  // CHECK: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@first
  // CHECK-NOT: stream.async.execute
  // CHECK: stream.async.dispatch @ex::@second
  // CHECK: stream.timepoint.chain_external
  // CHECK: hal.fence.await
  %first = stream.async.dispatch @ex::@first[%c1, %c1, %c1](%arg0[%c0 to %c80 for %c80]) : (!stream.resource<external>{%c80}) -> !stream.resource<external>{%c80}
  %fence = hal.fence.create device(%device : !hal.device) flags("None") : !hal.fence
  %second = stream.async.dispatch @ex::@second[%c1, %c1, %c1](%first[%c0 to %c80 for %c80]) : (!stream.resource<external>{%c80}) -> !stream.resource<external>{%c80}
  %result, %timepoint = stream.timepoint.barrier %second : !stream.resource<external>{%c80} => !stream.timepoint
  stream.timepoint.chain_external %timepoint => (%fence : !hal.fence)
  %status = hal.fence.await until([%fence]) timeout_millis(%c-1_i32) flags("None") : i32
  util.status.check_ok %status, "async_done failed"
  util.return %result : !stream.resource<external>
}

// -----

// Tests that a store stays a boundary: the stored value is produced before the
// store, and the load and its consumer follow it.

util.global private mutable @stored : !stream.resource<variable>
// CHECK-LABEL: @storeThenLoadOrdered
util.func public @storeThenLoadOrdered() -> !stream.resource<transient> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c96 = arith.constant 96 : index
  %c7_i32 = arith.constant 7 : i32
  // CHECK: stream.async.execute
  // CHECK: stream.async.splat
  // CHECK: util.global.store %{{.+}}, @stored
  // CHECK: %[[LOADED:.+]] = util.global.load @stored
  // CHECK: stream.async.execute with(%[[LOADED]]
  // CHECK: stream.async.dispatch @ex::@consume
  %value = stream.async.splat %c7_i32 : i32 -> !stream.resource<variable>{%c96}
  util.global.store %value, @stored : !stream.resource<variable>
  %loaded = util.global.load @stored : !stream.resource<variable>
  %consumed = stream.async.dispatch @ex::@consume[%c1, %c1, %c1](%loaded[%c0 to %c96 for %c96]) : (!stream.resource<variable>{%c96}) -> !stream.resource<transient>{%c96}
  util.return %consumed : !stream.resource<transient>
}
