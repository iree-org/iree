// RUN: iree-opt --split-input-file --iree-stream-refine-usage %s | FileCheck %s

// Tests that the refinement of a caller propagates into its callees.
// Here because %result is returned from the caller it becomes external, and
// because callee operates in-place it must also be external, and then the splat
// passed in must be external.

// CHECK-LABEL: @propagateFuncCallee
// CHECK-SAME: (%[[ARG:.+]]: !stream.resource<external>, %[[SIZE:.+]]: index) -> !stream.resource<external>
util.func private @propagateFuncCallee(%arg: !stream.resource<*>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK: stream.async.fill {{.+}} !stream.resource<external>
  %fill = stream.async.fill %c123_i32, %arg[%c0 to %c128 for %c128] : i32 -> %0 as !stream.resource<*>{%size}
  // CHECK: util.return {{.+}} : !stream.resource<external>
  util.return %fill : !stream.resource<*>
}
// CHECK: @propagateFuncCaller
// CHECK-SAME: -> !stream.resource<external>
util.func public @propagateFuncCaller(%size: index) -> !stream.resource<*> {
  %c123_i32 = arith.constant 123 : i32
  // CHECK: stream.async.splat {{.+}} -> !stream.resource<external>
  %splat = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  // CHECK: call @propagateFuncCallee({{.+}}) : (!stream.resource<external>, index) -> !stream.resource<external>
  %result = util.call @propagateFuncCallee(%splat, %size) : (!stream.resource<*>, index) -> !stream.resource<*>
  // CHECK: util.return {{.+}} : !stream.resource<external>
  util.return %result : !stream.resource<*>
}

// -----

// Tests that if a tied op (in this case export) is traversed during analysis
// and the type changes we don't explode. The transfer from * to external is
// preserved by RefineUsagePass and will be elided by ElideAsyncCopiesPass since
// it's a same-type transfer (external->external after refinement).

// CHECK-LABEL: @transitionTypesAcrossTies
util.func public @transitionTypesAcrossTies() -> !util.buffer {
  %c4 = arith.constant 4 : index
  %c255_i32 = arith.constant 255 : i32
  // CHECK: %[[SPLAT:.+]] = stream.async.splat {{.+}} -> !stream.resource<external>
  %0 = stream.async.splat %c255_i32 : i32 -> !stream.resource<*>{%c4}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SPLAT]] : !stream.resource<external>{%c4} -> !stream.resource<external>{%c4}
  %1 = stream.async.transfer %0 : !stream.resource<*>{%c4} -> !stream.resource<external>{%c4}
  // CHECK: stream.tensor.export %[[TRANSFER]] : tensor<f32> in !stream.resource<external>{%c4} -> !util.buffer
  %2 = stream.tensor.export %1 : tensor<f32> in !stream.resource<external>{%c4} -> !util.buffer
  util.return %2 : !util.buffer
}

// -----

// Tests that resource usage and type updates are propagated around the CFG.
// This starts with one result being * and the other pinned to external,
// demonstrating how we can hint usage when required and that the refinement
// will integrate the initial knowledge into the solver. Since all results are
// created within the function we know that if the splats that initially define
// them have the proper type then the propagation has reached through the blocks
// (and select).

// CHECK-LABEL: @propagateBlocks
// CHECK-SAME: (%[[COND:.+]]: i1, {{.+}}) -> (!stream.resource<transient>, !stream.resource<external>)
util.func private @propagateBlocks(%cond: i1, %size: index) -> (!stream.resource<*>, !stream.resource<external>) {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  %c456_i32 = arith.constant 456 : i32
  // CHECK: %[[SPLAT0:.+]] = stream.async.splat %c123_i32 {{.+}} -> !stream.resource<transient>
  %splat0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  // CHECK: %[[SPLAT1:.+]] = stream.async.splat %c456_i32 {{.+}} -> !stream.resource<external>
  %splat1 = stream.async.splat %c456_i32 : i32 -> !stream.resource<*>{%size}
  // CHECK: cf.br ^bb1(%[[SPLAT0]], %[[SPLAT1]]
  cf.br ^bb1(%splat0, %splat1 : !stream.resource<*>, !stream.resource<*>)
// CHECK: ^bb1(%[[BB1_ARG0:.+]]: !stream.resource<transient>, %[[BB1_ARG1:.+]]: !stream.resource<external>)
^bb1(%bb1_0: !stream.resource<*>, %bb1_1: !stream.resource<*>):
  // CHECK: %[[CLONE0:.+]] = stream.async.clone %[[BB1_ARG0]] {{.+}} !stream.resource<transient>
  %clone0 = stream.async.clone %bb1_0 : !stream.resource<*>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[FILL0:.+]] = stream.async.fill %c123_i32, %[[CLONE0]]{{.+}} !stream.resource<transient>
  %fill0 = stream.async.fill %c123_i32, %clone0[%c0 to %c128 for %c128] : i32 -> !stream.resource<*>{%size}
  // CHECK: %[[CLONE1:.+]] = stream.async.clone %[[BB1_ARG1]] {{.+}} !stream.resource<external>
  %clone1 = stream.async.clone %bb1_1 : !stream.resource<*>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[FILL1:.+]] = stream.async.fill %c456_i32, %[[CLONE1]]{{.+}} !stream.resource<external>
  %fill1 = stream.async.fill %c456_i32, %clone1[%c0 to %c128 for %c128] : i32 -> !stream.resource<*>{%size}
  // CHECK: %[[SELECT:.+]] = arith.select %[[COND]], %[[SPLAT1]], %[[FILL1]] : !stream.resource<external>
  %bb1_1_new = arith.select %cond, %splat1, %fill1 : !stream.resource<*>
  // CHECK: cf.cond_br %[[COND]], ^bb1(%[[FILL0]], %[[SELECT]]
  // CHECK-SAME:               ^bb2
  cf.cond_br %cond, ^bb1(%fill0, %bb1_1_new : !stream.resource<*>, !stream.resource<*>),
                 ^bb2(%fill0, %bb1_1_new : !stream.resource<*>, !stream.resource<*>)
// CHECK: ^bb2
^bb2(%bb2_0: !stream.resource<*>, %bb2_1: !stream.resource<*>):
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SELECT]] : !stream.resource<external>{{.+}} -> !stream.resource<external>
  %external_transfer = stream.async.transfer %bb2_1 : !stream.resource<*>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[FILL0]], %[[TRANSFER]] : !stream.resource<transient>, !stream.resource<external>
  util.return %bb2_0, %external_transfer : !stream.resource<*>, !stream.resource<external>
}

// -----

// Tests conflict resolution.
// External is wider than transient so we expect the transient to be widened.

// CHECK-LABEL: @conflictResolution
// CHECK-SAME: (%[[COND:.+]]: i1, %[[ARG0:.+]]: !stream.resource<transient>, %[[ARG1:.+]]: !stream.resource<external>, %[[SIZE:.+]]: index)
// CHECK-SAME: -> !stream.resource<external>
util.func public @conflictResolution(%cond: i1, %arg0: !stream.resource<transient>, %arg1: !stream.resource<external>, %size: index) -> !stream.resource<*> {
  // CHECK: %[[ARG0_EXT:.+]] = stream.async.transfer %[[ARG0]] : !stream.resource<transient>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %arg0_any = stream.async.transfer %arg0 : !stream.resource<transient>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[ARG1_EXT:.+]] = stream.async.transfer %[[ARG1]] : !stream.resource<external>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %arg1_any = stream.async.transfer %arg1 : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[RET:.+]] = arith.select %[[COND]], %[[ARG0_EXT]], %[[ARG1_EXT]] : !stream.resource<external>
  %0 = arith.select %cond, %arg0_any, %arg1_any : !stream.resource<*>
  // CHECK: util.return %[[RET]] : !stream.resource<external>
  util.return %0 : !stream.resource<*>
}

// -----

// Tests invalid transfer conflict resolution.
// Constants cannot be mutated even though it is tied. This survives after
// copy-on-write materialization because of the transfer and we need to preserve
// it such that the copy is performed as expected.

// CHECK-LABEL: @transferResolution
// CHECK-SAME: (%[[ARG0:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
// CHECK-SAME: -> !stream.resource<external>
util.func public @transferResolution(%arg0: !stream.resource<constant>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: %[[ARG0_EXT:.+]] = stream.async.transfer %[[ARG0]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %arg0_any = stream.async.transfer %arg0 : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[RET0:.+]] = stream.async.dispatch @ex::@dispatch[%c1, %c1, %c1](%[[ARG0_EXT]][%c0 to %[[SIZE]] for %[[SIZE]]]) : (!stream.resource<external>{%[[SIZE]]}) -> %[[ARG0_EXT]]{%[[SIZE]]}
  %ret0_any = stream.async.dispatch @ex::@dispatch[%c1, %c1, %c1](%arg0_any[%c0 to %size for %size]) : (!stream.resource<*>{%size}) -> %arg0_any{%size}
  // return %[[RET0]] : !stream.resource<external>
  util.return %ret0_any : !stream.resource<*>
}

// -----

// Tests that transfer chains are preserved during refinement. The chain
// constant->*->external becomes constant->transient->external after refinement.
// Note: A redundant external->external transfer may appear but will be
// eliminated by ElideAsyncCopiesPass.

// CHECK-LABEL: @transferElision
// CHECK-SAME: (%[[SIZE:.+]]: index) -> !stream.resource<external>
util.func public @transferElision(%size: index) -> !stream.resource<external> {
  // CHECK: %[[ALLOCA:.+]] = stream.async.alloca : !stream.resource<constant>{%[[SIZE]]}
  %alloca = stream.async.alloca : !stream.resource<constant>{%size}
  // CHECK: %[[TRANSFER_TRANSIENT:.+]] = stream.async.transfer %[[ALLOCA]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<transient>{%[[SIZE]]}
  %transfer_any = stream.async.transfer %alloca : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[TRANSFER_EXTERNAL:.+]] = stream.async.transfer %[[TRANSFER_TRANSIENT]] : !stream.resource<transient>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %transfer_external = stream.async.transfer %transfer_any : !stream.resource<*>{%size} -> !stream.resource<external>{%size}
  // A redundant transfer may be inserted here but will be eliminated later.
  // CHECK: %[[TRANSFER_REDUNDANT:.+]] = stream.async.transfer %[[TRANSFER_EXTERNAL]] : !stream.resource<external>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  // CHECK: util.return %[[TRANSFER_REDUNDANT]] : !stream.resource<external>
  util.return %transfer_external : !stream.resource<external>
}

// -----

// Tests that global usage propagates through loads/stores. Same-type transfers
// (variable->variable) are preserved during refinement and will be elided by
// ElideAsyncCopiesPass.

util.global private mutable @variable : !stream.resource<variable>
util.global private mutable @variable__size : index

// CHECK-LABEL: @globalLoad()
// CHECK-SAME: -> !stream.resource<variable>
util.func private @globalLoad() -> !stream.resource<*> {
  // CHECK: %[[VALUE:.+]] = util.global.load @variable : !stream.resource<variable>
  %value = util.global.load @variable : !stream.resource<variable>
  %size = util.global.load @variable__size : index
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[VALUE]] : !stream.resource<variable>{%{{.+}}} -> !stream.resource<variable>{%{{.+}}}
  %0 = stream.async.transfer %value : !stream.resource<variable>{%size} -> !stream.resource<*>{%size}
  // CHECK: util.return %[[TRANSFER]] : !stream.resource<variable>
  util.return %0 : !stream.resource<*>
}

// CHECK-LABEL: @globalStore
// CHECK-SAME: (%[[VALUE:.+]]: !stream.resource<variable>, %[[SIZE:.+]]: index)
util.func private @globalStore(%value: !stream.resource<*>, %size: index) {
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[VALUE]] : !stream.resource<variable>{%[[SIZE]]} -> !stream.resource<variable>{%[[SIZE]]}
  %0 = stream.async.transfer %value : !stream.resource<*>{%size} -> !stream.resource<variable>{%size}
  // CHECK: util.global.store %[[TRANSFER]], @variable : !stream.resource<variable>
  util.global.store %0, @variable : !stream.resource<variable>
  util.global.store %size, @variable__size : index
  util.return
}

// -----

// Tests that explicit resource allocations are refined. Same-type transfer
// (external->external) is preserved during refinement.

// CHECK-LABEL: @explicitAlloc
util.func public @explicitAlloc() -> !util.buffer {
  %c0 = arith.constant 0 : index
  // CHECK: %[[ALLOC:.+]] = stream.resource.alloc : !stream.resource<external>{%c0}
  %0 = stream.resource.alloc : !stream.resource<*>{%c0}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[ALLOC]] : !stream.resource<external>{%c0} -> !stream.resource<external>{%c0}
  %1 = stream.async.transfer %0 : !stream.resource<*>{%c0} -> !stream.resource<external>{%c0}
  // CHECK: stream.tensor.export %[[TRANSFER]] : tensor<f32> in !stream.resource<external>{%c0} -> !util.buffer
  %2 = stream.tensor.export %1 : tensor<f32> in !stream.resource<external>{%c0} -> !util.buffer
  util.return %2 : !util.buffer
}

// -----

// Tests that async allocations that escape are turned into non-transient allocs.
// Same-type transfer (external->external) is preserved during refinement.

// CHECK-LABEL: @escapingAlloca
util.func public @escapingAlloca() -> !util.buffer {
  %c123 = arith.constant 123 : index
  // CHECK: %[[ALLOCA:.+]] = stream.async.alloca : !stream.resource<external>{%c123}
  %0 = stream.async.alloca : !stream.resource<*>{%c123}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[ALLOCA]] : !stream.resource<external>{%c123} -> !stream.resource<external>{%c123}
  %1 = stream.async.transfer %0 : !stream.resource<*>{%c123} -> !stream.resource<external>{%c123}
  // CHECK: stream.tensor.export %[[TRANSFER]] : tensor<f32> in !stream.resource<external>{%c123} -> !util.buffer
  %2 = stream.tensor.export %1 : tensor<f32> in !stream.resource<external>{%c123} -> !util.buffer
  util.return %2 : !util.buffer
}

// -----

// Tests scf.if with resources. Both branches must yield the same type, and
// function arguments are refined based on usage in both branches.

// CHECK-LABEL: @testIf
// CHECK-SAME: (%[[COND:.+]]: i1, %[[ARG1:.+]]: !stream.resource<external>, %[[ARG2:.+]]: !stream.resource<external>)
// CHECK-SAME: -> !stream.resource<external>
util.func public @testIf(%arg0: i1, %arg1: !stream.resource<*>, %arg2: !stream.resource<*>) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  // CHECK: %[[IF:.+]] = scf.if %[[COND]] -> (!stream.resource<external>)
  %if = scf.if %arg0 -> (!stream.resource<*>) {
    // CHECK: %[[DISPATCH:.+]] = stream.async.dispatch @disp(%[[ARG1]][%c0 to %c4 for %c4], %[[ARG2]][%c0 to %c4 for %c4]) : (!stream.resource<external>{%c4}, !stream.resource<external>{%c4}) -> !stream.resource<external>{%c4}
    %disp = stream.async.dispatch @disp(%arg1[%c0 to %c4 for %c4], %arg2[%c0 to %c4 for %c4]) : (!stream.resource<*>{%c4}, !stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}
    // CHECK: scf.yield %[[DISPATCH]] : !stream.resource<external>
    scf.yield %disp : !stream.resource<*>
  } else {
    // CHECK: scf.yield %[[ARG1]] : !stream.resource<external>
    scf.yield %arg1 : !stream.resource<*>
  }
  // CHECK: util.return %[[IF]] : !stream.resource<external>
  util.return %if : !stream.resource<*>
}

// -----

// Tests scf.while with resources. Loop arguments are refined based on usage
// across both before and after regions.

// CHECK-LABEL: @testWhile
// CHECK-SAME: (%[[ARG0:.+]]: i32, %[[ARG1:.+]]: !stream.resource<external>)
// CHECK-SAME: -> (i32, !stream.resource<external>)
util.func public @testWhile(%arg0: i32, %arg1: !stream.resource<*>) -> (i32, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : index
  %c10 = arith.constant 10 : i32
  // CHECK: %[[WHILE:.+]]:2 = scf.while (%[[ARG2:.+]] = %[[ARG0]], %[[ARG3:.+]] = %[[ARG1]]) : (i32, !stream.resource<external>) -> (i32, !stream.resource<external>)
  %while:2 = scf.while (%arg2 = %arg0, %arg3 = %arg1) : (i32, !stream.resource<*>) -> (i32, !stream.resource<*>) {
    %cmp = arith.cmpi slt, %arg2, %c10 : i32
    // CHECK: scf.condition(%{{.+}}) %[[ARG2]], %[[ARG3]] : i32, !stream.resource<external>
    scf.condition(%cmp) %arg2, %arg3 : i32, !stream.resource<*>
  } do {
  ^bb0(%arg2: i32, %arg3: !stream.resource<*>):
    %add = arith.addi %arg2, %c1 : i32
    // CHECK: %[[DISPATCH:.+]] = stream.async.dispatch @disp(%[[ARG3]][%c0 to %c4 for %c4], %[[ARG1]][%c0 to %c4 for %c4]) : (!stream.resource<external>{%c4}, !stream.resource<external>{%c4}) -> !stream.resource<external>{%c4}
    %disp = stream.async.dispatch @disp(%arg3[%c0 to %c4 for %c4], %arg1[%c0 to %c4 for %c4]) : (!stream.resource<*>{%c4}, !stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}
    // CHECK: scf.yield %{{.+}}, %[[DISPATCH]] : i32, !stream.resource<external>
    scf.yield %add, %disp : i32, !stream.resource<*>
  }
  // CHECK: util.return %[[WHILE]]#0, %[[WHILE]]#1 : i32, !stream.resource<external>
  util.return %while#0, %while#1 : i32, !stream.resource<*>
}

// -----

// Tests scf.while with type-changing dispatch in condition region. The dispatch
// produces transient which must transfer to staging for stream.async.load.
// Same-type transfer at end (external->external) is preserved.

// CHECK-LABEL: @testWhileRecurse
// CHECK-SAME: %[[ARG0:.+]]: !stream.resource<external>
// CHECK-SAME: -> !stream.resource<external>
util.func public @testWhileRecurse(%arg0 : !stream.resource<*>) -> !stream.resource<external> {
  // CHECK-DAG: %[[C0:.+]] = arith.constant 0
  // CHECK-DAG: %[[C1:.+]] = arith.constant 1
  // CHECK-DAG: %[[C4:.+]] = arith.constant 4
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index

  // CHECK: %[[SIZE:.+]] = stream.resource.size %[[ARG0]] : !stream.resource<external>
  %size = stream.resource.size %arg0 : !stream.resource<*>

  // CHECK: %[[WHILE:.+]]:2 = scf.while (%[[ARG1:.+]] = %[[ARG0]], %[[ARG2:.+]] = %[[SIZE]]) : (!stream.resource<external>, index) -> (!stream.resource<external>, index)
  %while:2 = scf.while (%arg1 = %arg0, %arg2 = %size) : (!stream.resource<*>, index) -> (!stream.resource<*>, index) {
    // CHECK: %[[DISPATCH:.+]] = stream.async.dispatch @dispatch(%[[ARG1]][%[[C0]] to %[[ARG2]] for %[[ARG2]]]) : (!stream.resource<external>{%[[ARG2]]}) -> !stream.resource<transient>{%[[C1]]}
    %dispatch = stream.async.dispatch @dispatch(%arg1[%c0 to %arg2 for %arg2]) : (!stream.resource<*>{%arg2}) -> !stream.resource<*>{%c1}

    // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[DISPATCH]] : !stream.resource<transient>{%[[C1]]} -> !stream.resource<staging>{%[[C1]]}
    %transfer = stream.async.transfer %dispatch : !stream.resource<*>{%c1} -> !stream.resource<staging>{%c1}

    // CHECK: %[[LOAD:.+]] = stream.async.load %[[TRANSFER]][%[[C0]]] : !stream.resource<staging>{%[[C1]]} -> i1
    %load = stream.async.load %transfer[%c0] : !stream.resource<staging>{%c1} -> i1

    // CHECK: scf.condition(%[[LOAD]]) %[[ARG1]], %[[ARG2]] : !stream.resource<external>, index
    scf.condition(%load) %arg1, %arg2 : !stream.resource<*>, index
  } do {
  // CHECK: ^bb0(%[[ARG1:.+]]: !stream.resource<external>, %[[ARG2:.+]]: index):
  ^bb0(%arg1: !stream.resource<*>, %arg2: index):
    // CHECK: %[[DISPATCH:.+]] = stream.async.dispatch @dispatch(%[[ARG1]][%[[C0]] to %[[ARG2]] for %[[ARG2]]]) : (!stream.resource<external>{%[[ARG2]]}) -> !stream.resource<external>{%[[C4]]}
    %dispatch = stream.async.dispatch @dispatch(%arg1[%c0 to %arg2 for %arg2]) : (!stream.resource<*>{%arg2}) -> !stream.resource<*>{%c4}

    // CHECK: scf.yield %[[DISPATCH]], %[[C4]] : !stream.resource<external>, index
    scf.yield %dispatch, %c4 : !stream.resource<*>, index
  }
  // CHECK: %[[RESULT_TRANSFER:.+]] = stream.async.transfer %[[WHILE]]#0 : !stream.resource<external>{%[[WHILE]]#1} -> !stream.resource<external>{%[[WHILE]]#1}
  %transfer = stream.async.transfer %while#0 : !stream.resource<*>{%while#1} -> !stream.resource<external>{%while#1}

  // CHECK: util.return %[[RESULT_TRANSFER]] : !stream.resource<external>
  util.return %transfer : !stream.resource<external>
}

// -----

// Tests scf.for with iter_args. The loop body uses transient resources for
// intermediate computation, with external input and output. Same-type transfer
// at end (external->external) is preserved.

// CHECK-LABEL: @testForOp
// CHECK-SAME: %[[ARG0:.+]]: index
// CHECK-SAME: %[[ARG1:.+]]: !stream.resource<external>
// CHECK-SAME: -> !stream.resource<external>
util.func public @testForOp(%arg0 : index, %arg1 : !stream.resource<*>) -> !stream.resource<external> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index

  // CHECK: %[[C0:.+]] = arith.constant 0 : index
  // CHECK: %[[C1:.+]] = arith.constant 1 : index
  // CHECK: %[[C4:.+]] = arith.constant 4 : index
  // CHECK: %[[DISP0:.+]] = stream.async.dispatch @dispatch0(%[[ARG1]][%[[C0]] to %[[ARG0]] for %[[ARG0]]]) : (!stream.resource<external>{%[[C4]]}) -> !stream.resource<transient>{%[[C4]]}
  %dispatch6 = stream.async.dispatch @dispatch0(%arg1[%c0 to %arg0 for %arg0]) : (!stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}

  // CHECK: %[[FOR:.+]] = scf.for %[[ARG2:.+]] = %[[C0]] to %[[ARG0]] step %[[C1]] iter_args(%[[ARG3:.+]] = %[[DISP0]]) -> (!stream.resource<transient>) {
  %for = scf.for %i = %c0 to %arg0 step %c1 iter_args(%arg3 = %dispatch6) -> (!stream.resource<*>) {
    // CHECK:   %[[DISP1:.+]] = stream.async.dispatch @dispatch1(%[[ARG3]][%[[C0]] to %[[ARG0]] for %[[ARG0]]]) : (!stream.resource<transient>{%[[C4]]}) -> !stream.resource<transient>{%[[C4]]}
    // CHECK:   %[[DISP2:.+]] = stream.async.dispatch @dispatch2(%[[DISP1]][%[[C0]] to %[[ARG0]] for %[[ARG0]]]) : (!stream.resource<transient>{%[[C4]]}) -> !stream.resource<transient>{%[[C4]]}
    // CHECK:   %[[DISP3:.+]] = stream.async.dispatch @dispatch3(%[[DISP2]][%[[C0]] to %[[ARG0]] for %[[ARG0]]]) : (!stream.resource<transient>{%[[C4]]}) -> !stream.resource<transient>{%[[C4]]}
    %dispatch1 = stream.async.dispatch @dispatch1(%arg3[%c0 to %arg0 for %arg0]) : (!stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}
    %dispatch2 = stream.async.dispatch @dispatch2(%dispatch1[%c0 to %arg0 for %arg0]) : (!stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}
    %dispatch3 = stream.async.dispatch @dispatch3(%dispatch2[%c0 to %arg0 for %arg0]) : (!stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}
    // CHECK:   scf.yield %[[DISP3]] : !stream.resource<transient>
    scf.yield %dispatch3 : !stream.resource<*>
  }

  // CHECK: %[[DISP4:.+]] = stream.async.dispatch @dispatch4(%[[FOR]][%[[C0]] to %[[ARG0]] for %[[ARG0]]]) : (!stream.resource<transient>{%[[C4]]}) -> !stream.resource<external>{%[[C4]]}
  %dispatch5 = stream.async.dispatch @dispatch4(%for[%c0 to %arg0 for %arg0]) : (!stream.resource<*>{%c4}) -> !stream.resource<*>{%c4}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[DISP4]] : !stream.resource<external>{%[[ARG0]]} -> !stream.resource<external>{%[[ARG0]]}
  %transfer = stream.async.transfer %dispatch5 : !stream.resource<*>{%arg0} -> !stream.resource<external>{%arg0}

  // CHECK: util.return %[[TRANSFER]] : !stream.resource<external>
  util.return %transfer : !stream.resource<external>
}

// -----

// Tests that constant resources stored to globals preserve their constant
// lifetime even when they have external usage (e.g., being returned).

util.global private mutable @constant_global : !stream.resource<constant>

// CHECK-LABEL: @constant_global_with_external_use
util.func public @constant_global_with_external_use() -> !stream.resource<*> {
  %c4 = arith.constant 4 : index
  // CHECK: %[[CONSTANT:.+]] = stream.async.constant : !stream.resource<constant>{%[[C4:.+]]}
  %constant = stream.async.constant : !stream.resource<*>{%c4} = dense<1.0> : tensor<f32>
  // Transfer to ensure the value can be used as both constant (for store) and external (for return).
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[CONSTANT]] : !stream.resource<constant>{%[[C4]]} -> !stream.resource<constant>{%[[C4]]}
  %0 = stream.async.transfer %constant : !stream.resource<*>{%c4} -> !stream.resource<constant>{%c4}
  // CHECK: util.global.store %[[TRANSFER]], @constant_global : !stream.resource<constant>
  util.global.store %0, @constant_global : !stream.resource<constant>
  // CHECK: util.return %[[CONSTANT]] : !stream.resource<constant>
  util.return %constant : !stream.resource<*>
}

// -----

// Tests that non-constant globals correctly become External when used
// externally, and the Global+Constant special case doesn't interfere.

util.global private mutable @variable_global : !stream.resource<variable>

// CHECK-LABEL: @variable_global_with_external_use
util.func public @variable_global_with_external_use() -> !stream.resource<*> {
  %c4 = arith.constant 4 : index
  // CHECK: %[[VAR:.+]] = stream.async.alloca : !stream.resource<external>{%[[C4:.+]]}
  %var = stream.async.alloca : !stream.resource<*>{%c4}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[VAR]] : !stream.resource<external>{%[[C4]]} -> !stream.resource<variable>{%[[C4]]}
  %0 = stream.async.transfer %var : !stream.resource<*>{%c4} -> !stream.resource<variable>{%c4}
  // CHECK: util.global.store %[[TRANSFER]], @variable_global : !stream.resource<variable>
  util.global.store %0, @variable_global : !stream.resource<variable>
  // CHECK: util.return %[[VAR]] : !stream.resource<external>
  util.return %var : !stream.resource<*>
}

// -----

// Tests that the Global+Constant special case ONLY applies when Global bit
// is set - constants used externally but NOT stored to globals should become
// External.

// CHECK-LABEL: @constant_external_without_global
util.func public @constant_external_without_global() -> !stream.resource<*> {
  %c4 = arith.constant 4 : index
  // CHECK: %[[CONST:.+]] = stream.async.constant : !stream.resource<external>{%[[C4:.+]]}
  %const = stream.async.constant : !stream.resource<*>{%c4} = dense<1.0> : tensor<f32>
  // CHECK: util.return %[[CONST]] : !stream.resource<external>
  util.return %const : !stream.resource<*>
}

// -----

// Tests that staging operations don't interfere with the Global+Constant
// priority.

util.global private mutable @constant_global_staging : !stream.resource<constant>

// CHECK-LABEL: @constant_global_with_staging
util.func public @constant_global_with_staging(%arg0: !stream.resource<staging>) -> !stream.resource<staging> {
  %c4 = arith.constant 4 : index
  %c0 = arith.constant 0 : index
  // CHECK: %[[CONST:.+]] = stream.async.constant : !stream.resource<constant>{%[[C4:.+]]}
  %const = stream.async.constant : !stream.resource<*>{%c4} = dense<2.0> : tensor<f32>
  // CHECK: %[[STAGING:.+]] = stream.async.transfer %[[CONST]] : !stream.resource<constant>{%[[C4]]} -> !stream.resource<staging>{%[[C4]]}
  %0 = stream.async.transfer %const : !stream.resource<*>{%c4} -> !stream.resource<staging>{%c4}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[CONST]] : !stream.resource<constant>{%[[C4]]} -> !stream.resource<constant>{%[[C4]]}
  %1 = stream.async.transfer %const : !stream.resource<*>{%c4} -> !stream.resource<constant>{%c4}
  // CHECK: util.global.store %[[TRANSFER]], @constant_global_staging : !stream.resource<constant>
  util.global.store %1, @constant_global_staging : !stream.resource<constant>
  // CHECK: util.return %[[STAGING]]
  util.return %0 : !stream.resource<staging>
}

// -----

// Tests that constant globals preserve Constant lifetime even when used
// externally (copy-on-write optimization).

util.global private @const_weights : !stream.resource<constant>

// CHECK-LABEL: @load_constant_global_external_use
util.func public @load_constant_global_external_use() -> !stream.resource<constant> {
  // CHECK: %[[LOADED:.+]] = util.global.load @const_weights : !stream.resource<constant>
  %loaded = util.global.load @const_weights : !stream.resource<constant>
  // Should stay constant despite external use.
  // CHECK: util.return %[[LOADED]] : !stream.resource<constant>
  util.return %loaded : !stream.resource<constant>
}

// -----

// Tests that constant globals preserve Constant lifetime when transferred
// to staging (should insert transfer, not change source lifetime).

util.global private @const_data : !stream.resource<constant>

// CHECK-LABEL: @load_constant_global_staging_use
util.func public @load_constant_global_staging_use() -> !stream.resource<staging> {
  %c4 = arith.constant 4 : index
  // CHECK: %[[LOADED:.+]] = util.global.load @const_data : !stream.resource<constant>
  %loaded = util.global.load @const_data : !stream.resource<constant>
  // CHECK: %[[STAGING:.+]] = stream.async.transfer %[[LOADED]] : !stream.resource<constant>{%c4} -> !stream.resource<staging>{%c4}
  %staging = stream.async.transfer %loaded : !stream.resource<constant>{%c4} -> !stream.resource<staging>{%c4}
  // CHECK: util.return %[[STAGING]] : !stream.resource<staging>
  util.return %staging : !stream.resource<staging>
}

// -----

// Tests that variable globals correctly become External when used externally
// (no GlobalStorage+Constant optimization should apply).

util.global private mutable @var_state : !stream.resource<variable>

// CHECK-LABEL: @load_variable_global_external_use
util.func public @load_variable_global_external_use() -> !stream.resource<external> {
  %c4 = arith.constant 4 : index
  // CHECK: %[[LOADED:.+]] = util.global.load @var_state : !stream.resource<variable>
  %loaded = util.global.load @var_state : !stream.resource<variable>
  // Should become External (mutable data used externally).
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[LOADED]] : !stream.resource<variable>{%c4} -> !stream.resource<external>{%c4}
  %result = stream.async.transfer %loaded : !stream.resource<variable>{%c4} -> !stream.resource<external>{%c4}
  // CHECK: util.return %[[TRANSFER]] : !stream.resource<external>
  util.return %result : !stream.resource<external>
}

// -----

// Tests that globals loaded into control flow preserve storage identity.

util.global private @const_model : !stream.resource<constant>

// CHECK-LABEL: @load_constant_global_control_flow
util.func public @load_constant_global_control_flow(%cond: i1) -> !stream.resource<constant> {
  // CHECK: %[[LOADED:.+]] = util.global.load @const_model : !stream.resource<constant>
  %loaded = util.global.load @const_model : !stream.resource<constant>
  %c4 = arith.constant 4 : index
  // CHECK: %[[RESULT:.+]] = scf.if %{{.+}} -> (!stream.resource<constant>)
  %result = scf.if %cond -> !stream.resource<constant> {
    // CHECK: scf.yield %[[LOADED]] : !stream.resource<constant>
    scf.yield %loaded : !stream.resource<constant>
  } else {
    // CHECK: %[[OTHER:.+]] = stream.async.constant : !stream.resource<constant>
    %other = stream.async.constant : !stream.resource<constant>{%c4} = dense<0.0> : tensor<f32>
    // CHECK: scf.yield %[[OTHER]] : !stream.resource<constant>
    scf.yield %other : !stream.resource<constant>
  }
  // CHECK: util.return %[[RESULT]] : !stream.resource<constant>
  util.return %result : !stream.resource<constant>
}

// -----

// Tests that stream.resource.transients correctly refines both input and output types.
// When the result is external, the input resource must also be refined to external
// to satisfy the AllTypesMatch constraint.

// CHECK-LABEL: @transients_external_result
util.func public @transients_external_result(%size: index, %storage_size: index) -> !stream.resource<*> {
  %c123_i32 = arith.constant 123 : i32
  // CHECK: stream.async.splat {{.+}} -> !stream.resource<external>
  %splat = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}

  // CHECK: stream.resource.alloc uninitialized : !stream.resource<transient>
  %storage = stream.resource.alloc uninitialized : !stream.resource<transient>{%storage_size}

  %immediate = stream.timepoint.immediate => !stream.timepoint

  // CHECK: stream.resource.transients {{.+}} !stream.resource<external>{{.+}} from {{.+}} !stream.resource<transient>
  %result, %result_tp = stream.resource.transients await(%immediate) => %splat : !stream.resource<*>{%size}
      from %storage : !stream.resource<transient>{%storage_size}
      => !stream.timepoint

  // CHECK: stream.timepoint.await {{.+}} !stream.resource<external>
  %awaited = stream.timepoint.await %result_tp => %result : !stream.resource<*>{%size}

  // CHECK: util.return {{.+}} !stream.resource<external>
  util.return %awaited : !stream.resource<*>
}

// -----

// Tests that a clone of an external resource whose result is never mutated
// (no tied uses) inherits the source's lifetime. ResourceUsageAnalysis
// propagates source usage through immutable clones, causing both sides to
// resolve to the same lifetime. The second ElideAsyncCopies pass then elides
// the now-same-type clone.

// CHECK-LABEL: @clone_external_immutable_inherits_source
util.func private @clone_external_immutable_inherits_source(%external: !stream.resource<external>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // Clone result inherits External from source (no tied uses → source
  // propagation). Both sides become external.
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // Dispatch reads from clone (not tied), produces a new transient allocation.
  // CHECK: stream.async.dispatch {{.*}}(%[[CLONE]]{{.*}}) : (!stream.resource<external>{{.*}}) -> !stream.resource<transient>
  %result = stream.async.dispatch on(#hal.device.affinity<@device>)
      @ex::@dispatch(%clone[%c0 to %size for %size])
      : (!stream.resource<*>{%size}) -> !stream.resource<*>{%size}
  // CHECK: util.return {{.*}} : !stream.resource<transient>
  util.return %result : !stream.resource<*>
}

stream.executable private @ex {
  stream.executable.export public @dispatch
  builtin.module {
    func.func @dispatch(%in: !stream.binding, %out: !stream.binding) {
      return
    }
  }
}

// -----

// Tests that async.cast is treated as a tied passthrough when deciding whether
// a clone result is mutated. The clone should still inherit the source's
// external lifetime through the cast before feeding a read-only dispatch.

// CHECK-LABEL: @clone_external_cast_inherits_source
util.func private @clone_external_cast_inherits_source(%external: !stream.resource<external>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK-NOT: stream.async.cast
  %cast = stream.async.cast on(#hal.device.affinity<@device>)
      %clone : !stream.resource<*>{%size} -> !stream.resource<*>{%size}
  // CHECK: stream.async.dispatch {{.*}}(%[[CLONE]]{{.*}}) : (!stream.resource<external>{{.*}}) -> !stream.resource<transient>
  %result = stream.async.dispatch on(#hal.device.affinity<@device>)
      @ex::@dispatch(%cast[%c0 to %size for %size])
      : (!stream.resource<*>{%size}) -> !stream.resource<*>{%size}
  util.return %result : !stream.resource<*>
}

// -----

// Tests that a clone of an external resource whose result IS mutated (tied
// use from dispatch) gets its own lifetime determined by the result's uses,
// not the source's lifetime. This is the data-isolation case where the clone
// genuinely allocates a fresh buffer.

// CHECK-LABEL: @clone_external_mutated_becomes_transient
util.func private @clone_external_mutated_becomes_transient(%external: !stream.resource<external>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // Clone result has a tied use (dispatch mutates in-place), so it gets its
  // own lifetime from backward propagation: transient (internal use only).
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<transient>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // Dispatch mutates clone in-place (tied result), producing transient.
  // CHECK: stream.async.dispatch {{.*}}(%[[CLONE]]{{.*}}) : (!stream.resource<transient>{{.*}}) -> %[[CLONE]]{%{{.*}}}
  %result = stream.async.dispatch on(#hal.device.affinity<@device>)
      @ex::@dispatch(%clone[%c0 to %size for %size])
      : (!stream.resource<*>{%size}) -> %clone{%size}
  // CHECK: util.return {{.*}} : !stream.resource<transient>
  util.return %result : !stream.resource<*>
}

stream.executable private @ex2 {
  stream.executable.export public @dispatch
  builtin.module {
    func.func @dispatch(%binding: !stream.binding) {
      return
    }
  }
}

// -----

// Tests that a clone of an external resource whose only tied use is a
// timepoint.barrier (a scheduling passthrough, not a mutation) inherits the
// source's external lifetime. This is the pattern produced by in-place update
// dispatch results that are exported through a timepoint barrier.

// CHECK-LABEL: @clone_external_timepoint_barrier_inherits_source
util.func private @clone_external_timepoint_barrier_inherits_source(%external: !stream.resource<external>, %size: index, %fence: !hal.fence) {
  // Clone result only flows to timepoint.barrier (passthrough, not mutation).
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: stream.timepoint.barrier {{.*}} %[[CLONE]] : !stream.resource<external>
  %result, %result_timepoint = stream.timepoint.barrier on(#hal.device.affinity<@device>)
      %clone : !stream.resource<*>{%size} => !stream.timepoint
  stream.timepoint.chain_external on(#hal.device.affinity<@device>) %result_timepoint => (%fence : !hal.fence)
  util.return
}

// -----

// Tests that a clone of an external resource whose only tied use is a
// timepoint.await (a scheduling passthrough, not a mutation) inherits the
// source's external lifetime.

// CHECK-LABEL: @clone_external_timepoint_await_inherits_source
util.func private @clone_external_timepoint_await_inherits_source(%external: !stream.resource<external>, %size: index, %timepoint: !stream.timepoint) -> !stream.resource<*> {
  // Clone result only flows to timepoint.await (passthrough, not mutation).
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: stream.timepoint.await %{{.+}} => %[[CLONE]] : !stream.resource<external>
  %awaited = stream.timepoint.await %timepoint => %clone : !stream.resource<*>{%size}
  util.return %awaited : !stream.resource<*>
}

// -----

// Tests that a clone of an external resource whose only tied use is an
// async.barrier (a scheduling passthrough via isMetadata) inherits the
// source's external lifetime.

// CHECK-LABEL: @clone_external_async_barrier_inherits_source
util.func private @clone_external_async_barrier_inherits_source(%external: !stream.resource<external>, %size: index) -> !stream.resource<*> {
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: stream.async.barrier {{.*}} %[[CLONE]] : !stream.resource<external>
  %barrier = stream.async.barrier on(#hal.device.affinity<@device>)
      %clone : !stream.resource<*>{%size}
  util.return %barrier : !stream.resource<*>
}

// -----

// Tests that a clone of an external resource whose only tied use is a
// resource.transients op (an annotation passthrough) inherits the source's
// external lifetime rather than becoming transient.

// CHECK-LABEL: @clone_external_resource_transients_inherits_source
util.func private @clone_external_resource_transients_inherits_source(%external: !stream.resource<external>, %size: index, %storage: !stream.resource<transient>, %storage_size: index) -> !stream.resource<*> {
  %immediate = stream.timepoint.immediate => !stream.timepoint
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: stream.resource.transients {{.*}} %[[CLONE]] : !stream.resource<external>
  %result, %result_tp = stream.resource.transients await(%immediate) => %clone : !stream.resource<*>{%size}
      from %storage : !stream.resource<transient>{%storage_size}
      => !stream.timepoint
  %awaited = stream.timepoint.await %result_tp => %result : !stream.resource<*>{%size}
  util.return %awaited : !stream.resource<*>
}

// -----

// Tests that a clone of an external resource whose only tied use is an
// async.parameter.write (read-only access via AsyncAccessOpInterface) inherits
// the source's external lifetime. The parameter.write reads the resource to
// write to a parameter archive but does not modify the resource data.

// CHECK-LABEL: @clone_external_parameter_write_inherits_source
util.func private @clone_external_parameter_write_inherits_source(%external: !stream.resource<external>, %size: index, %scope: !util.buffer, %key: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c0_i64 = arith.constant 0 : i64
  // CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<external>{{.*}} -> !stream.resource<external>
  %clone = stream.async.clone on(#hal.device.affinity<@device>)
      %external : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: stream.async.parameter.write {{.*}} !stream.resource<external>
  %result, %result_tp = stream.async.parameter.write
      %clone[%c0 to %c128 for %c128] -> %scope::%key[%c0_i64]
      : !stream.resource<*>{%size} => !stream.timepoint
  %awaited = stream.timepoint.await %result_tp => %result : !stream.resource<*>{%size}
  util.return %awaited : !stream.resource<*>
}

// -----

// Tests that async.parameter.load with unknown lifetime is refined to constant.
// Parameter loads produce freshly allocated constant resources.

// CHECK-LABEL: @parameter_load_refines_to_constant
util.func private @parameter_load_refines_to_constant(%scope: !util.buffer, %key: !util.buffer) -> !stream.resource<*> {
  %c0_i64 = arith.constant 0 : i64
  %c1024 = arith.constant 1024 : index
  // CHECK: stream.async.parameter.load {{.*}} : !stream.resource<constant>{%c1024}
  %loaded, %load_tp = stream.async.parameter.load %scope::%key[%c0_i64]
      : !stream.resource<*>{%c1024} => !stream.timepoint
  // CHECK: stream.timepoint.await {{.*}} !stream.resource<constant>
  %ready = stream.timepoint.await %load_tp => %loaded : !stream.resource<*>{%c1024}
  // CHECK: util.return {{.*}} : !stream.resource<constant>
  util.return %ready : !stream.resource<*>
}

// -----

// A concrete await result needs a transfer when its analyzed lifetime differs.
// Revisiting the await must reuse that transfer instead of extending the chain.

// CHECK-LABEL: @await_variable_parameter_load_refines_once
util.func public @await_variable_parameter_load_refines_once(%timepoint: !stream.timepoint) -> !stream.resource<transient> {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %c1024 = arith.constant 1024 : index
  %scope = util.buffer.constant : !util.buffer = "scope"
  %key = util.buffer.constant : !util.buffer = "key"
  %slab = stream.async.alloca : !stream.resource<transient>{%c1024}
  // CHECK: %[[LOADED:.+]], %[[TIMEPOINT:.+]] = stream.async.parameter.load
  %result, %result_timepoint = stream.async.parameter.load await(%timepoint) %scope::%key[%c0_i64] : !stream.resource<variable>{%c1024} => !stream.timepoint
  // CHECK: %[[LOAD_TRANSFER:.+]] = stream.async.transfer %[[LOADED]] : !stream.resource<variable>{%[[SIZE:.+]]} -> !stream.resource<transient>{%[[SIZE]]}
  // CHECK-NEXT: %[[READY:.+]] = stream.timepoint.await %[[TIMEPOINT]] => %[[LOAD_TRANSFER]] : !stream.resource<transient>{%[[SIZE]]}
  %ready = stream.timepoint.await %result_timepoint => %result : !stream.resource<variable>{%c1024}
  // CHECK-NEXT: %[[AWAIT_TRANSFER:.+]] = stream.async.transfer %[[READY]] : !stream.resource<variable>{%[[SIZE]]} -> !stream.resource<transient>{%[[SIZE]]}
  %updated = stream.async.update %ready, %slab[%c0 to %c1024] : !stream.resource<variable>{%c1024} -> %slab as !stream.resource<transient>{%c1024}
  // CHECK-NOT: stream.async.transfer
  // CHECK: util.return %[[AWAIT_TRANSFER]] : !stream.resource<transient>
  util.return %updated : !stream.resource<transient>
}

// -----

// An await result already consumed by a transfer to a concrete lifetime must
// not gain another transfer, even when analysis disagrees with its type.

// CHECK-LABEL: @await_variable_with_existing_transfer
// CHECK-SAME: (%[[TIMEPOINT:.+]]: !stream.timepoint, %[[RESOURCE:.+]]: !stream.resource<variable>, %[[SIZE:.+]]: index)
util.func private @await_variable_with_existing_transfer(%timepoint: !stream.timepoint, %resource: !stream.resource<variable>, %size: index) -> !stream.resource<transient> {
  // CHECK: %[[READY:.+]] = stream.timepoint.await %[[TIMEPOINT]] => %[[RESOURCE]] : !stream.resource<variable>{%[[SIZE]]}
  %ready = stream.timepoint.await %timepoint => %resource : !stream.resource<variable>{%size}
  // CHECK-NEXT: %[[TRANSFER:.+]] = stream.async.transfer %[[READY]] : !stream.resource<variable>{%[[SIZE]]} -> !stream.resource<transient>{%[[SIZE]]}
  %transferred = stream.async.transfer %ready : !stream.resource<variable>{%size} -> !stream.resource<transient>{%size}
  // CHECK-NEXT: util.return %[[TRANSFER]] : !stream.resource<transient>
  util.return %transferred : !stream.resource<transient>
}

// -----

// Tests that stream.async.cast propagates its constraint to the source value.
// The cast asserts the result must be external, so the source (splat) must also
// become external. After refinement, the cast folds away since types match.

// CHECK-LABEL: @asyncCastPropagation
util.func public @asyncCastPropagation(%size: index) -> !stream.resource<external> {
  %c123_i32 = arith.constant 123 : i32
  // The splat should be refined to external due to the cast constraint.
  // CHECK: %[[SPLAT:.+]] = stream.async.splat %c123_i32 {{.+}} -> !stream.resource<external>
  %splat = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  // The cast should fold away after the source type is refined to match.
  // CHECK-NOT: stream.async.cast
  %cast = stream.async.cast %splat : !stream.resource<*>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[SPLAT]] : !stream.resource<external>
  util.return %cast : !stream.resource<external>
}

// -----

// Tests that a cast between incompatible concrete lifetimes becomes a transfer.

// CHECK-LABEL: @asyncCastConcreteMismatchTransfers
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func public @asyncCastConcreteMismatchTransfers(%source: !stream.resource<constant>, %size: index) -> !stream.resource<external> {
  // CHECK-NOT: stream.async.cast
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %cast = stream.async.cast %source : !stream.resource<constant>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[TRANSFER]] : !stream.resource<external>
  util.return %cast : !stream.resource<external>
}

// -----

// A barrier must not hide a write when choosing a clone's lifetime.
// CHECK-LABEL: @clone_constant_barrier_mutation
// CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<constant>{{.*}} -> !stream.resource<transient>
// CHECK: %[[BARRIER:.+]] = util.optimization_barrier %[[CLONE]] : !stream.resource<transient>
// CHECK: stream.async.fill {{.*}} %[[BARRIER]]
util.func private @clone_constant_barrier_mutation(%constant: !stream.resource<constant>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c1_i32 = arith.constant 1 : i32
  %clone = stream.async.clone %constant : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  %barrier = util.optimization_barrier %clone : !stream.resource<*>
  %result = stream.async.fill %c1_i32, %barrier[%c0 to %size for %size] : i32 -> %barrier as !stream.resource<*>{%size}
  util.return %result : !stream.resource<*>
}

// -----

// A read-only barrier still permits a clone to inherit constant storage.
// CHECK-LABEL: @clone_constant_barrier_readonly
// CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} !stream.resource<constant>{{.*}} -> !stream.resource<constant>
// CHECK: util.optimization_barrier %[[CLONE]] : !stream.resource<constant>
util.func private @clone_constant_barrier_readonly() -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %size = arith.constant 4 : index
  %constant = stream.async.constant : !stream.resource<constant>{%size} = dense<0> : tensor<i32>
  %clone = stream.async.clone %constant : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  %barrier = util.optimization_barrier %clone : !stream.resource<*>
  %result = stream.async.dispatch @ex::@dispatch(%barrier[%c0 to %size for %size]) : (!stream.resource<*>{%size}) -> !stream.resource<*>{%size}
  util.return %result : !stream.resource<*>
}
stream.executable private @ex {
  stream.executable.export public @dispatch
  builtin.module {
    func.func @dispatch(%in: !stream.binding, %out: !stream.binding) {
      return
    }
  }
}

// -----

// A resource in slot one must traverse result one, not the scalar result zero.
// CHECK-LABEL: @clone_variadic_barrier_mutation
// CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} -> !stream.resource<transient>
// CHECK: %[[VALUES:.+]]:2 = util.optimization_barrier %{{.+}}, %[[CLONE]] : i32, !stream.resource<transient>
// CHECK: stream.async.fill {{.*}} %[[VALUES]]#1
util.func private @clone_variadic_barrier_mutation(%constant: !stream.resource<constant>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c1_i32 = arith.constant 1 : i32
  %clone = stream.async.clone %constant : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  %values:2 = util.optimization_barrier %c1_i32, %clone : i32, !stream.resource<*>
  %filled = stream.async.fill %c1_i32, %values#1[%c0 to %size for %size] : i32 -> %values#1 as !stream.resource<*>{%size}
  util.return %filled : !stream.resource<*>
}

// -----

// A variadic barrier with only nonmutating leaves preserves constant storage.
// CHECK-LABEL: @clone_variadic_barrier_readonly
// CHECK: %[[CLONE:.+]] = stream.async.clone {{.*}} -> !stream.resource<constant>
// CHECK: util.optimization_barrier %{{.+}}, %[[CLONE]] : i32, !stream.resource<constant>
util.func private @clone_variadic_barrier_readonly() -> !stream.resource<*> {
  %size = arith.constant 4 : index
  %c1_i32 = arith.constant 1 : i32
  %constant = stream.async.constant : !stream.resource<constant>{%size} = dense<0> : tensor<i32>
  %clone = stream.async.clone %constant : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  %values:2 = util.optimization_barrier %c1_i32, %clone : i32, !stream.resource<*>
  util.return %values#1 : !stream.resource<*>
}

// -----

// Independent resource slots retain independent mutation and lifetime facts.
// CHECK-LABEL: @clone_variadic_independent_resources
// CHECK: %[[WRITE:.+]] = stream.async.clone {{.*}} -> !stream.resource<transient>
// CHECK: %[[READ:.+]] = stream.async.clone {{.*}} -> !stream.resource<constant>
// CHECK: %[[VALUES:.+]]:2 = util.optimization_barrier %[[WRITE]], %[[READ]] : !stream.resource<transient>, !stream.resource<constant>
// CHECK: stream.async.fill {{.*}} %[[VALUES]]#0
// CHECK: util.return {{.*}}, %[[VALUES]]#1 : !stream.resource<transient>, !stream.resource<constant>
util.func private @clone_variadic_independent_resources(%constant: !stream.resource<constant>, %input_size: index) -> (!stream.resource<*>, !stream.resource<*>) {
  %size = arith.constant 4 : index
  %c0 = arith.constant 0 : index
  %c1_i32 = arith.constant 1 : i32
  %write = stream.async.clone %constant : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  %second = stream.async.constant : !stream.resource<constant>{%size} = dense<0> : tensor<i32>
  %read = stream.async.clone %second : !stream.resource<constant>{%size} -> !stream.resource<*>{%size}
  %values:2 = util.optimization_barrier %write, %read : !stream.resource<*>, !stream.resource<*>
  %filled = stream.async.fill %c1_i32, %values#0[%c0 to %size for %size] : i32 -> %values#0 as !stream.resource<*>{%size}
  util.return %filled, %values#1 : !stream.resource<*>, !stream.resource<*>
}
