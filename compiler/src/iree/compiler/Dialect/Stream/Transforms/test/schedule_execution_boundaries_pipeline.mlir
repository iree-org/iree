// RUN: iree-opt --pass-pipeline="builtin.module(util.func(iree-stream-schedule-execution),iree-stream-propagate-timepoints,util.func(canonicalize))" %s | FileCheck %s

// Tests that the submission chained to a fence stays before the host wait
// through timepoint propagation and canonicalization.

// CHECK-LABEL: @chainBeforeHostWait
// CHECK: stream.async.execute
// CHECK: stream.async.dispatch @ex::@update
// CHECK: stream.timepoint.chain_external
// CHECK: hal.fence.await
util.func public @chainBeforeHostWait(%arg0: !stream.resource<external>, %arg1: !stream.resource<external>, %arg2: !stream.resource<external>, %device: !hal.device) -> !stream.resource<external> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c80 = arith.constant 80 : index
  %c-1_i32 = arith.constant -1 : i32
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
