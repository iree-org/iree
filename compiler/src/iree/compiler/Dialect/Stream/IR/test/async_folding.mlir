// RUN: iree-opt --split-input-file --iree-stream-elide-async-copies --canonicalize %s | FileCheck %s --check-prefix=PREPARE
// RUN: iree-opt --split-input-file --canonicalize=test-convergence=true %s | FileCheck %s

// Ensures that the splat moves to the first common dominator of bb2/bb3.
// We likely want to clone instead to reduce lifetime of the splats.

// CHECK-LABEL: @SinkSplatsToConsumers
util.func private @SinkSplatsToConsumers(
  %arg0: i1, %arg1: i1,
  %arg2: !stream.resource<*>,
  %arg3: !stream.resource<*>,
  %arg4: !stream.resource<*>
) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c100 = arith.constant 100 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK-NOT: stream.async.splat
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%c100}
  // CHECK: cf.cond_br %arg0, ^bb1, ^bb4
  cf.cond_br %arg0, ^bb1, ^bb4(%arg4 : !stream.resource<*>)
// CHECK: ^bb1:
^bb1:
  // CHECK: %[[SPLAT:.+]] = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%c100}
  // CHECK-NEXT: cf.cond_br %arg1, ^bb2, ^bb3
  cf.cond_br %arg1, ^bb2, ^bb3
// CHECK: ^bb2:
^bb2:
  // CHECK: = stream.async.dispatch @executable::@dispatch0[%c1, %c2, %c3](%[[SPLAT]][%c0 to %c100 for %c100])
  %2 = stream.async.dispatch @executable::@dispatch0[%c1, %c2, %c3](%0[%c0 to %c100 for %c100]) : (!stream.resource<*>{%c100}) -> !stream.resource<*>{%c100}
  cf.br ^bb4(%2 : !stream.resource<*>)
// CHECK: ^bb3:
^bb3:
  // CHECK: = stream.async.dispatch @executable::@dispatch1[%c1, %c2, %c3](%[[SPLAT]][%c0 to %c100 for %c100])
  %3 = stream.async.dispatch @executable::@dispatch1[%c1, %c2, %c3](%0[%c0 to %c100 for %c100]) : (!stream.resource<*>{%c100}) -> !stream.resource<*>{%c100}
  cf.br ^bb4(%3 : !stream.resource<*>)
// CHECK: ^bb4(
^bb4(%arg6: !stream.resource<*>):
  util.return %arg6 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @SinkSplatsToCommonAncestorOfConsumersInRegions
util.func public @SinkSplatsToCommonAncestorOfConsumersInRegions(%arg0: i1) -> (!stream.resource<*>, !stream.resource<*>) {
  // CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
  %c0 = arith.constant 0 : index
  // CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
  %c1 = arith.constant 1 : index
  // CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
  %c2 = arith.constant 2 : index
  // CHECK-DAG: %[[C3:.+]] = arith.constant 3 : index
  %c3 = arith.constant 3 : index
  // CHECK-DAG: %[[C100:.+]] = arith.constant 100 : index
  %c100 = arith.constant 100 : index
  // CHECK-DAG: %[[C123:.+]] = arith.constant 123 : i32
  %c123_i32 = arith.constant 123 : i32
  // CHECK-DAG: %[[C456:.+]] = arith.constant 456 : i32
  %c456_i32 = arith.constant 456 : i32
  // CHECK-DAG: %[[C789:.+]] = arith.constant 789 : i32
  %c789_i32 = arith.constant 789 : i32
  // CHECK-NOT: stream.async.splat %[[C123]]
  // CHECK-NOT: stream.async.splat %[[C456]]
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%c100}
  %1 = stream.async.splat %c456_i32 : i32 -> !stream.resource<*>{%c100}
  // CHECK: %[[SPLAT3:.+]] = stream.async.splat %[[C789]]
  %2 = stream.async.splat %c789_i32 : i32 -> !stream.resource<*>{%c100}
  // CHECK: stream.async.dispatch @executable::@dispatch2[%[[C1]], %[[C2]], %[[C3]]](%[[SPLAT3]][%[[C0]] to %[[C100]] for %[[C100]]])
  %3 = stream.async.dispatch @executable::@dispatch2[%c1, %c2, %c3](%2[%c0 to %c100 for %c100]) : (!stream.resource<*>{%c100}) -> !stream.resource<*>{%c100}
  // CHECK-DAG: %[[SPLAT1:.+]] = stream.async.splat %[[C123]]
  // CHECK-DAG: %[[SPLAT2:.+]] = stream.async.splat %[[C456]]
  // CHECK-NEXT: scf.if
  %4 = scf.if %arg0 -> (!stream.resource<*>) {
    // CHECK: stream.async.dispatch @executable::@dispatch0[%[[C1]], %[[C2]], %[[C3]]](%[[SPLAT1]][%[[C0]] to %[[C100]] for %[[C100]]], %[[SPLAT2]][%[[C0]] to %[[C100]] for %[[C100]]])
    %5 = stream.async.dispatch @executable::@dispatch0[%c1, %c2, %c3](%0[%c0 to %c100 for %c100], %1[%c0 to %c100 for %c100]) : (!stream.resource<*>{%c100}, !stream.resource<*>{%c100}) -> !stream.resource<*>{%c100}
    scf.yield %5 : !stream.resource<*>
  // CHECK: else
  } else {
    // CHECK: stream.async.dispatch @executable::@dispatch1[%[[C1]], %[[C2]], %[[C3]]](%[[SPLAT1]][%[[C0]] to %[[C100]] for %[[C100]]], %[[SPLAT2]][%[[C0]] to %[[C100]] for %[[C100]]])
    %6 = stream.async.dispatch @executable::@dispatch1[%c1, %c2, %c3](%0[%c0 to %c100 for %c100], %1[%c0 to %c100 for %c100]) : (!stream.resource<*>{%c100}, !stream.resource<*>{%c100}) -> !stream.resource<*>{%c100}
    scf.yield %6 : !stream.resource<*>
  }
  util.return %4, %3 : !stream.resource<*>, !stream.resource<*>
}

// -----

// CHECK-LABEL: @SplatAlreadyAtSinkLocation
util.func private @SplatAlreadyAtSinkLocation(
  %arg0: i1, %arg1: i1,
  %arg2: !stream.resource<*>,
  %arg3: !stream.resource<*>,
  %arg4: !stream.resource<*>
) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c100 = arith.constant 100 : index
  %c101 = arith.constant 101 : index
  %c121_i32 = arith.constant 121 : i32
  // The splat is already where we would sink it to -- this used to trigger
  // infinite pattern recursion.
  // CHECK: %[[SPLAT100:.+]] = stream.async.splat %c121_i32 : i32 -> !stream.resource<*>{%c100}
  // CHECK-NEXT: %[[SPLAT101:.+]] = stream.async.splat %c121_i32 : i32 -> !stream.resource<*>{%c101}
  // CHECK-NEXT: cf.cond_br %arg1, ^bb1, ^bb2
  %0 = stream.async.splat %c121_i32 : i32 -> !stream.resource<*>{%c100}
  %1 = stream.async.splat %c121_i32 : i32 -> !stream.resource<*>{%c101}
  cf.cond_br %arg1, ^bb1, ^bb2
// CHECK: ^bb1:
^bb1:
  // CHECK: stream.async.dispatch @executable::@dispatch0[%c1, %c2, %c3](%[[SPLAT100]][%c0 to %c100 for %c100], %[[SPLAT101]][%c0 to %c101 for %c101]) : (!stream.resource<*>{%c100}, !stream.resource<*>{%c101}) -> !stream.resource<*>{%c100}
  %2 = stream.async.dispatch @executable::@dispatch0[%c1, %c2, %c3](%0[%c0 to %c100 for %c100], %1[%c0 to %c101 for %c101]) : (!stream.resource<*>{%c100}, !stream.resource<*>{%c101}) -> !stream.resource<*>{%c100}
  cf.br ^bb3(%2 : !stream.resource<*>)
// CHECK: ^bb2:
^bb2:
  // CHECK: stream.async.dispatch @executable::@dispatch1[%c1, %c2, %c3](%[[SPLAT100]][%c0 to %c100 for %c100], %[[SPLAT101]][%c0 to %c101 for %c101]) : (!stream.resource<*>{%c100}, !stream.resource<*>{%c101}) -> !stream.resource<*>{%c100}
  %3 = stream.async.dispatch @executable::@dispatch1[%c1, %c2, %c3](%0[%c0 to %c100 for %c100], %1[%c0 to %c101 for %c101]) : (!stream.resource<*>{%c100}, !stream.resource<*>{%c101}) -> !stream.resource<*>{%c100}
  cf.br ^bb3(%3 : !stream.resource<*>)
// CHECK: ^bb3(
^bb3(%arg6: !stream.resource<*>):
  util.return %arg6 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @PropagateCloneableOps
util.func private @PropagateCloneableOps(%arg0: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK: %[[T:.+]] = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%arg0}
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%arg0}
  // CHECK-NOT: stream.async.clone
  %1 = stream.async.clone %0 : !stream.resource<*>{%arg0} -> !stream.resource<*>{%arg0}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @PropagateTypeChangeCloneableOps
util.func private @PropagateTypeChangeCloneableOps(%arg0: index) -> !stream.resource<variable> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK: %[[T:.+]] = stream.async.splat %c123_i32 : i32 -> !stream.resource<variable>{%arg0}
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<transient>{%arg0}
  // CHECK-NOT: stream.async.clone
  %1 = stream.async.clone %0 : !stream.resource<transient>{%arg0} -> !stream.resource<variable>{%arg0}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<variable>
}

// -----

// CHECK-LABEL: @ConvertSplatConstantsIntoSplats
util.func private @ConvertSplatConstantsIntoSplats(%arg0: index) -> (!stream.resource<transient>, !stream.resource<transient>) {
  // CHECK: %[[CST:.+]] = arith.constant 3 : i32
  // CHECK: = stream.async.constant : !stream.resource<transient>{%arg0} = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xi32>
  %0 = stream.async.constant : !stream.resource<transient>{%arg0} = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xi32>
  // CHECK-NOT: = stream.async.constant : !stream.resource<transient>{%arg0} = dense<[3]> : tensor<8xi32>
  // CHECK: = stream.async.splat %[[CST]] : i32 -> !stream.resource<transient>{%arg0}
  %1 = stream.async.constant : !stream.resource<transient>{%arg0} = dense<3> : tensor<8xi32>
  util.return %0, %1 : !stream.resource<transient>, !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldAsyncSliceOp
util.func private @FoldAsyncSliceOp(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK-NOT: stream.async.slice
  %0 = stream.async.slice %arg0[%c0 to %arg1] : !stream.resource<*>{%arg1} -> !stream.resource<*>{%arg1}
  // CHECK: util.return %arg0
  util.return %0 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @PropagateSplatsThroughSlices
util.func private @PropagateSplatsThroughSlices(%arg0: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK: %[[T:.+]] = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%c128}
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%arg0}
  // CHECK-NOT: stream.async.slice
  %1 = stream.async.slice %0[%c0 to %c128] : !stream.resource<*>{%arg0} -> !stream.resource<*>{%c128}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<*>
}

// -----

// Allow pattern because we can verify the target is safe to elide.

// CHECK-LABEL: @FlattenFullFillToSplat
util.func private @FlattenFullFillToSplat(%arg0: index, %arg1: i32) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c123_i32 = arith.constant 123 : i32
  %target = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%arg0}
  // CHECK: %[[T:.+]] = stream.async.splat %arg1 : i32 -> !stream.resource<*>{%arg0}
  %0 = stream.async.fill %arg1, %target[%c0 to %arg0 for %arg0] : i32 -> %target as !stream.resource<*>{%arg0}
  // CHECK: util.return %[[T]]
  util.return %0 : !stream.resource<*>
}

// -----

// The target is tied and we cannot avoid the fill.

// CHECK-LABEL: @FlattenFullFillToSplatUnsafe
util.func private @FlattenFullFillToSplatUnsafe(%arg0: index, %arg1: i32, %arg2: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: stream.tensor.import
  %target = stream.tensor.import %arg2 : !util.buffer -> tensor<8xi32> in !stream.resource<*>{%arg0}
  // CHECK: stream.async.fill
  %0 = stream.async.fill %arg1, %target[%c0 to %arg0 for %arg0] : i32 -> %target as !stream.resource<*>{%arg0}
  util.return %0 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @ElideRedundantFill
util.func private @ElideRedundantFill(%arg0: !stream.resource<*>, %arg1: index, %arg2: i32) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[T:.+]] = stream.async.splat %arg2 : i32 -> !stream.resource<*>{%arg1}
  %0 = stream.async.splat %arg2 : i32 -> !stream.resource<*>{%arg1}
  // CHECK-NOT: stream.async.fill
  %1 = stream.async.fill %arg2, %0[%c0 to %arg1 for %arg1] : i32 -> %0 as !stream.resource<*>{%arg1}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @ElideRedundantFillBitPatterns
util.func private @ElideRedundantFillBitPatterns(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[CD_I8:.+]] = arith.constant -51 : i8
  %cCDCD_i16 = arith.constant 0xCDCD : i16
  %cCDCDCDCD_i32 = arith.constant 0xCDCDCDCD : i32
  // CHECK: %[[T:.+]] = stream.async.splat %[[CD_I8]] : i8 -> !stream.resource<*>{%arg1}
  %0 = stream.async.splat %cCDCDCDCD_i32 : i32 -> !stream.resource<*>{%arg1}
  // CHECK-NOT: stream.async.fill
  %1 = stream.async.fill %cCDCD_i16, %0[%c0 to %arg1 for %arg1] : i16 -> %0 as !stream.resource<*>{%arg1}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @CoalesceAdjacentFills
util.func private @CoalesceAdjacentFills(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %c16 = arith.constant 16 : index
  %c20 = arith.constant 20 : index
  %c0_i8 = arith.constant 0 : i8
  %c1_i8 = arith.constant 1 : i8
  %c0_i32 = arith.constant 0 : i32
  // CHECK: %[[FILL_0:.+]] = stream.async.fill %c0_i8, %arg0[%c4 to %c16 for %c12] : i8 -> %arg0 as !stream.resource<*>{%arg1}
  %0 = stream.async.fill %c0_i8, %arg0[%c4 to %c8 for %c4] : i8 -> %arg0 as !stream.resource<*>{%arg1}
  %1 = stream.async.fill %c0_i32, %0[%c8 to %c12 for %c4] : i32 -> %0 as !stream.resource<*>{%arg1}
  %2 = stream.async.fill %c0_i8, %1[%c12 to %c16 for %c4] : i8 -> %1 as !stream.resource<*>{%arg1}
  // CHECK: %[[FILL_1:.+]] = stream.async.fill %c1_i8, %[[FILL_0]][%c16 to %c20 for %c4] : i8 -> %[[FILL_0]] as !stream.resource<*>{%arg1}
  %3 = stream.async.fill %c1_i8, %2[%c16 to %c20 for %c4] : i8 -> %2 as !stream.resource<*>{%arg1}
  // CHECK: util.return %[[FILL_1]]
  util.return %3 : !stream.resource<*>
}

// -----

// If we can't analyze the resources we can't fold as the update may be required
// to preserve an in-place update of an external resource.

// CHECK-LABEL: @DontFoldNonLocalAsyncUpdateOp
util.func private @DontFoldNonLocalAsyncUpdateOp(%arg0: !stream.resource<*>, %arg1: !stream.resource<*>, %arg2: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: stream.async.update
  %0 = stream.async.update %arg1, %arg0[%c0 to %arg2] : !stream.resource<*>{%arg2} -> %arg0 as !stream.resource<*>{%arg2}
  util.return %0 : !stream.resource<*>
}

// -----

// We can only fold when we prove that the target has value semantics.

// CHECK-LABEL: @FoldLocalAsyncUpdateOp
util.func private @FoldLocalAsyncUpdateOp(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK-NOT: stream.async.splat
  %splat = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%arg1}
  // CHECK-NOT: stream.async.update
  %update = stream.async.update %arg0, %splat[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %result as !stream.resource<*>{%arg1}
  // CHECK: util.return %arg0
  util.return %update : !stream.resource<*>
}

// -----

// Tests that updates of a value into itself are no-oped.

// CHECK-LABEL: @FoldNoOpAsyncUpdateOp
util.func private @FoldNoOpAsyncUpdateOp(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK-NOT: stream.async.update
  %0 = stream.async.update %arg0, %arg0[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %arg0 as !stream.resource<*>{%arg1}
  // CHECK: util.return %arg0
  util.return %0 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @ElideInPlaceUpdateUpdate
util.func private @ElideInPlaceUpdateUpdate(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.resource<*>, %arg3: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[RESULT:.+]] = stream.async.update %arg0, %arg2[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %arg2 as !stream.resource<*>{%arg3}
  %0 = stream.async.update %arg0, %arg2[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %arg2 as !stream.resource<*>{%arg3}
  // CHECK-NOT: stream.async.update
  %1 = stream.async.update %0, %arg2[%c0 to %arg3] : !stream.resource<*>{%arg3} -> %arg2 as !stream.resource<*>{%arg3}
  // CHECK: util.return %[[RESULT]]
  util.return %1 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @ElideInPlaceUpdateDispatch
util.func private @ElideInPlaceUpdateDispatch(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[RESULT:.+]] = stream.async.dispatch @ex::@fn(%arg0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg0{%arg1}
  %0 = stream.async.dispatch @ex::@fn(%arg0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg0{%arg1}
  // CHECK-NOT: stream.async.update
  %1 = stream.async.update %0, %arg0[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %arg0 as !stream.resource<*>{%arg1}
  // CHECK: util.return %[[RESULT]]
  util.return %1 : !stream.resource<*>
}

// -----

// Tests that multiple users of the produced value will still allow the update
// to be elided so long as they are reads.

// CHECK-LABEL: @ElideInPlaceUpdateDispatchMultiUse
util.func private @ElideInPlaceUpdateDispatchMultiUse(%arg0: !stream.resource<*>, %arg1: index) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  // CHECK: %[[RESULT0:.+]] = stream.async.dispatch @ex::@fn0(%arg0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg0{%arg1}
  %0 = stream.async.dispatch @ex::@fn0(%arg0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg0{%arg1}
  // CHECK-NOT: stream.async.update
  %1 = stream.async.update %0, %arg0[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %arg0 as !stream.resource<*>{%arg1}
  // CHECK: %[[RESULT1:.+]] = stream.async.dispatch @ex::@fn1(%[[RESULT0]][%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
  %2 = stream.async.dispatch @ex::@fn1(%0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
  // CHECK: util.return %[[RESULT0]], %[[RESULT1]]
  util.return %1, %2 : !stream.resource<*>, !stream.resource<*>
}

// -----

// Tests that writes on the update source will fail to elide the update.
// TODO(benvanik): support looking for writes only prior to the update that are
// known-safe.

// CHECK-LABEL: @ElideInPlaceUpdateDispatchMultiUseWrite
util.func private @ElideInPlaceUpdateDispatchMultiUseWrite(%arg0: !stream.resource<*>, %arg1: index) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  // CHECK: stream.async.dispatch @ex::@fn0
  %0 = stream.async.dispatch @ex::@fn0(%arg0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg0{%arg1}
  // CHECK: stream.async.update
  %1 = stream.async.update %0, %arg0[%c0 to %arg1] : !stream.resource<*>{%arg1} -> %arg0 as !stream.resource<*>{%arg1}
  // CHECK: stream.async.dispatch @ex::@fn1
  %2 = stream.async.dispatch @ex::@fn1(%0[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %0{%arg1}
  util.return %1, %2 : !stream.resource<*>, !stream.resource<*>
}

// -----

// CHECK-LABEL: @CombineSplatUpdateFromToFill
util.func private @CombineSplatUpdateFromToFill(%arg0: !stream.resource<*>, %arg1: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK-NOT: stream.async.splat
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%c128}
  // CHECK: %[[T:.+]] = stream.async.fill %c123_i32, %arg0[%c0 to %c128 for %c128] : i32 -> %arg0 as !stream.resource<*>{%arg1}
  %1 = stream.async.update %0, %arg0[%c0 to %c128] : !stream.resource<*>{%c128} -> %arg0 as !stream.resource<*>{%arg1}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @CombineSliceUpdateFromToCopy
util.func private @CombineSliceUpdateFromToCopy(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.resource<*>, %arg3: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  // CHECK-NOT: stream.async.slice
  %0 = stream.async.slice %arg0[%c0 to %c128] : !stream.resource<*>{%arg1} -> !stream.resource<*>{%c128}
  // CHECK: %[[T:.+]] = stream.async.copy %arg0[%c0 to %c128], %arg2[%c0 to %c128], %c128 : !stream.resource<*>{%arg1} -> %arg2 as !stream.resource<*>{%arg3}
  %1 = stream.async.update %0, %arg2[%c0 to %c128] : !stream.resource<*>{%c128} -> %arg2 as !stream.resource<*>{%arg3}
  // CHECK: util.return %[[T]]
  util.return %1 : !stream.resource<*>
}

// -----

// CHECK-LABEL: @AsyncCopyFullSourceToUpdate
util.func private @AsyncCopyFullSourceToUpdate(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.resource<*>, %arg3: index) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index

  // This copy is from the full source (0..%arg3) so it can be turned into an update.
  // CHECK: = stream.async.update %arg2, %arg0[%c0 to %arg3] : !stream.resource<*>{%arg3} -> %arg0 as !stream.resource<*>{%arg1}
  %0 = stream.async.copy %arg2[%c0 to %arg3], %arg0[%c0 to %arg3], %arg3 : !stream.resource<*>{%arg3} -> %arg0 as !stream.resource<*>{%arg1}

  // This copy is only a partial section of the source and needs to remain a copy.
  // CHECK: = stream.async.copy %arg2[%c16 to %arg3], %arg0[%c0 to %arg3], %c8 : !stream.resource<*>{%arg3} -> %arg0 as !stream.resource<*>{%arg1}
  %1 = stream.async.copy %arg2[%c16 to %arg3], %arg0[%c0 to %arg3], %c8 : !stream.resource<*>{%arg3} -> %arg0 as !stream.resource<*>{%arg1}

  util.return %0, %1 : !stream.resource<*>, !stream.resource<*>
}

// -----

// CHECK-LABEL: @FoldTransferRoundTrip_copy_copy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>,
util.func private @FoldTransferRoundTrip_copy_copy(%source: !stream.resource<transient>, %size: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %inner = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<staging>{%size} storage = copy
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<transient>{%size} storage = copy
  // CHECK: util.return %[[SOURCE]]
  util.return %outer : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldTransferRoundTrip_copy_reuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>,
util.func private @FoldTransferRoundTrip_copy_reuse(%source: !stream.resource<transient>, %size: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %inner = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<staging>{%size} storage = copy
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<transient>{%size} storage = reuse
  // CHECK: util.return %[[SOURCE]]
  util.return %outer : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldTransferRoundTrip_reuse_copy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>,
util.func private @FoldTransferRoundTrip_reuse_copy(%source: !stream.resource<transient>, %size: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %inner = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<staging>{%size} storage = reuse
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<transient>{%size} storage = copy
  // CHECK: util.return %[[SOURCE]]
  util.return %outer : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldTransferRoundTrip_reuse_reuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>,
util.func private @FoldTransferRoundTrip_reuse_reuse(%source: !stream.resource<transient>, %size: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %inner = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<staging>{%size} storage = reuse
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<transient>{%size} storage = reuse
  // CHECK: util.return %[[SOURCE]]
  util.return %outer : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldTransferRoundTrip_omitted_reuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>,
util.func private @FoldTransferRoundTrip_omitted_reuse(%source: !stream.resource<transient>, %size: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %inner = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<staging>{%size}
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<transient>{%size} storage = reuse
  // CHECK: util.return %[[SOURCE]]
  util.return %outer : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldTransferRoundTrip_reuse_omitted
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>,
util.func private @FoldTransferRoundTrip_reuse_omitted(%source: !stream.resource<transient>, %size: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %inner = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<staging>{%size} storage = reuse
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<transient>{%size}
  // CHECK: util.return %[[SOURCE]]
  util.return %outer : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @ElideTransfers_AllReuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func private @ElideTransfers_AllReuse(%source: !stream.resource<constant>, %size: index) -> !stream.resource<staging> {
  // CHECK-NOT: stream.async.transfer
  %inner = stream.async.transfer %source : !stream.resource<constant>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK: %[[RESULT:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<staging>{%[[SIZE]]} storage = reuse
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %outer : !stream.resource<staging>
}

// -----

// CHECK-LABEL: @ElideTransfers_InnerCopy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func private @ElideTransfers_InnerCopy(%source: !stream.resource<constant>, %size: index) -> !stream.resource<staging> {
  // CHECK-NOT: stream.async.transfer
  %inner = stream.async.transfer %source : !stream.resource<constant>{%size} -> !stream.resource<staging>{%size} storage = copy
  // CHECK: %[[RESULT:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<staging>{%[[SIZE]]} storage = copy
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %outer : !stream.resource<staging>
}

// -----

// CHECK-LABEL: @ElideTransfers_OuterCopy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func private @ElideTransfers_OuterCopy(%source: !stream.resource<constant>, %size: index) -> !stream.resource<staging> {
  // CHECK-NOT: stream.async.transfer
  %inner = stream.async.transfer %source : !stream.resource<constant>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK: %[[RESULT:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<staging>{%[[SIZE]]} storage = copy
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<staging>{%size} storage = copy
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %outer : !stream.resource<staging>
}

// -----

// CHECK-LABEL: @ElideTransfers_InnerOmitted
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func private @ElideTransfers_InnerOmitted(%source: !stream.resource<constant>, %size: index) -> !stream.resource<staging> {
  // CHECK-NOT: stream.async.transfer
  %inner = stream.async.transfer %source : !stream.resource<constant>{%size} -> !stream.resource<staging>{%size}
  // CHECK: %[[RESULT:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<staging>{%[[SIZE]]} storage = copy
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %outer : !stream.resource<staging>
}

// -----

// CHECK-LABEL: @ElideTransfers_OuterOmitted
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func private @ElideTransfers_OuterOmitted(%source: !stream.resource<constant>, %size: index) -> !stream.resource<staging> {
  // CHECK-NOT: stream.async.transfer
  %inner = stream.async.transfer %source : !stream.resource<constant>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK: %[[RESULT:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<staging>{%[[SIZE]]} storage = copy
  %outer = stream.async.transfer %inner : !stream.resource<staging>{%size} -> !stream.resource<staging>{%size}
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %outer : !stream.resource<staging>
}

// -----

// CHECK-LABEL: @SameAffinityTransfer_omitted
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>, %[[SIZE:.+]]: index)
util.func private @SameAffinityTransfer_omitted(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
  // CHECK-NOT: stream.async.transfer
  // CHECK: %[[RESULT:.+]] = stream.async.clone %[[SOURCE]] : !stream.resource<transient>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %result = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[RESULT]]
  util.return %result : !stream.resource<external>
}

// -----

// CHECK-LABEL: @SameAffinityTransfer_copy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>, %[[SIZE:.+]]: index)
util.func private @SameAffinityTransfer_copy(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
  // CHECK-NOT: stream.async.transfer
  // CHECK: %[[RESULT:.+]] = stream.async.clone %[[SOURCE]] : !stream.resource<transient>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %result = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<external>{%size} storage = copy
  // CHECK: util.return %[[RESULT]]
  util.return %result : !stream.resource<external>
}

// -----

// CHECK-LABEL: @SameAffinityTransfer_reuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>, %[[SIZE:.+]]: index)
util.func private @SameAffinityTransfer_reuse(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
  // CHECK-NOT: stream.async.clone
  // CHECK: %[[RESULT:.+]] = stream.async.transfer %[[SOURCE]] : !stream.resource<transient>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]} storage = reuse
  %result = stream.async.transfer %source : !stream.resource<transient>{%size} -> !stream.resource<external>{%size} storage = reuse
  // CHECK: util.return %[[RESULT]]
  util.return %result : !stream.resource<external>
}

// -----

util.global private @device_a : !hal.device
util.global private @device_b : !hal.device

// CHECK-LABEL: @PreserveTransferExecutionAffinity
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>, %[[SIZE:.+]]: index)
util.func private @PreserveTransferExecutionAffinity(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
  %transfer0 = stream.async.transfer %source : !stream.resource<transient>{%size} from(#hal.device.affinity<@device_b>) -> to(#hal.device.affinity<@device_a>) !stream.resource<staging>{%size}
  // CHECK: stream.async.transfer on(#hal.device.affinity<@device_a>) %[[SOURCE]]
  // CHECK-SAME: from(#hal.device.affinity<@device_b>)
  // CHECK-SAME: to(#hal.device.affinity<@device_a>)
  // CHECK-SAME: storage = copy
  %transfer1 = stream.async.transfer on(#hal.device.affinity<@device_a>) %transfer0 : !stream.resource<staging>{%size} from(#hal.device.affinity<@device_a>) -> to(#hal.device.affinity<@device_a>) !stream.resource<external>{%size}
  util.return %transfer1 : !stream.resource<external>
}

// -----

// CHECK-LABEL: @FoldAsyncCastSameType
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>, %[[SIZE:.+]]: index)
util.func private @FoldAsyncCastSameType(%source: !stream.resource<external>, %size: index) -> !stream.resource<external> {
  // A cast where source and result types match should fold away.
  // CHECK-NOT: stream.async.cast
  %cast = stream.async.cast %source : !stream.resource<external>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[SOURCE]]
  util.return %cast : !stream.resource<external>
}

// -----

// CHECK-LABEL: @FoldAsyncCastChain
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>, %[[SIZE:.+]]: index)
util.func private @FoldAsyncCastChain(%source: !stream.resource<external>, %size: index) -> !stream.resource<external> {
  // A chain of casts that returns to the original type should fold away.
  // CHECK-NOT: stream.async.cast
  %cast0 = stream.async.cast %source : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  %cast1 = stream.async.cast %cast0 : !stream.resource<*>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[SOURCE]]
  util.return %cast1 : !stream.resource<external>
}

// -----

// CHECK-LABEL: @CollapseAsyncCastChain
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>, %[[SIZE:.+]]: index)
util.func private @CollapseAsyncCastChain(%source: !stream.resource<external>, %size: index) -> !stream.resource<transient> {
  // A chain of casts with different types should collapse into one.
  %cast0 = stream.async.cast %source : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[SOURCE]] : !stream.resource<external>{%[[SIZE]]} -> !stream.resource<transient>{%[[SIZE]]}
  %cast1 = stream.async.cast %cast0 : !stream.resource<*>{%size} -> !stream.resource<transient>{%size}
  // CHECK: util.return %[[CAST]]
  util.return %cast1 : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @FoldAsyncLoadBitcast
util.func private @FoldAsyncLoadBitcast(%arg0: !stream.resource<staging>, %arg1: index) -> f32 {
  %c0 = arith.constant 0 : index
  // CHECK: %[[F32:.+]] = stream.async.load %arg0[%c0] : !stream.resource<staging>{%arg1} -> f32
  %0 = stream.async.load %arg0[%c0] : !stream.resource<staging>{%arg1} -> i32
  // CHECK-NOT: arith.bitcast
  %1 = arith.bitcast %0 : i32 to f32
  // CHECK: util.return %[[F32]]
  util.return %1 : f32
}

// -----

// CHECK-LABEL: @FoldTensorCloneIntoLoad_copy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>,
util.func private @FoldTensorCloneIntoLoad_copy(%source: !stream.resource<external>, %size: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK-NOT: stream.tensor.clone
  %clone = stream.tensor.clone %source : tensor<4x4xf32> in !stream.resource<external>{%size} -> tensor<4x4xf32> in !stream.resource<*>{%size}
  %transfer = stream.async.transfer on(#hal.device.affinity<@device_a>) %clone : !stream.resource<*>{%size} -> !stream.resource<staging>{%size} storage = copy
  // CHECK: stream.tensor.slice %[[SOURCE]]
  // CHECK: stream.async.transfer on(#hal.device.affinity<@device_a>)
  // CHECK-SAME: storage = copy
  // CHECK: stream.tensor.load
  %value = stream.tensor.load %transfer[%c0, %c1] : tensor<4x4xf32> in !stream.resource<staging>{%size} -> f32
  util.return %value : f32
}

// -----

// CHECK-LABEL: @FoldTensorCloneIntoLoad_reuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>,
util.func private @FoldTensorCloneIntoLoad_reuse(%source: !stream.resource<external>, %size: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK-NOT: stream.tensor.clone
  %clone = stream.tensor.clone %source : tensor<4x4xf32> in !stream.resource<external>{%size} -> tensor<4x4xf32> in !stream.resource<*>{%size}
  %transfer = stream.async.transfer on(#hal.device.affinity<@device_a>) %clone : !stream.resource<*>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK: stream.tensor.slice %[[SOURCE]]
  // CHECK: stream.async.transfer on(#hal.device.affinity<@device_a>)
  // CHECK-SAME: storage = reuse
  // CHECK: stream.tensor.load
  %value = stream.tensor.load %transfer[%c0, %c1] : tensor<4x4xf32> in !stream.resource<staging>{%size} -> f32
  util.return %value : f32
}

// -----

// CHECK-LABEL: @FoldAsyncCloneIntoLoad_copy
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>,
util.func private @FoldAsyncCloneIntoLoad_copy(%source: !stream.resource<external>, %size: index, %offset: index) -> f32 {
  // CHECK-NOT: stream.async.clone
  %clone = stream.async.clone %source : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  %transfer = stream.async.transfer on(#hal.device.affinity<@device_a>) %clone : !stream.resource<*>{%size} -> !stream.resource<staging>{%size} storage = copy
  // CHECK: stream.async.slice %[[SOURCE]]
  // CHECK: stream.async.transfer on(#hal.device.affinity<@device_a>)
  // CHECK-SAME: storage = copy
  // CHECK: stream.async.load
  %value = stream.async.load %transfer[%offset] : !stream.resource<staging>{%size} -> f32
  util.return %value : f32
}

// -----

// CHECK-LABEL: @FoldAsyncCloneIntoLoad_reuse
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>,
util.func private @FoldAsyncCloneIntoLoad_reuse(%source: !stream.resource<external>, %size: index, %offset: index) -> f32 {
  // CHECK-NOT: stream.async.clone
  %clone = stream.async.clone %source : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  %transfer = stream.async.transfer on(#hal.device.affinity<@device_a>) %clone : !stream.resource<*>{%size} -> !stream.resource<staging>{%size} storage = reuse
  // CHECK: stream.async.slice %[[SOURCE]]
  // CHECK: stream.async.transfer on(#hal.device.affinity<@device_a>)
  // CHECK-SAME: storage = reuse
  // CHECK: stream.async.load
  %value = stream.async.load %transfer[%offset] : !stream.resource<staging>{%size} -> f32
  util.return %value : f32
}

// -----

// CHECK-LABEL: @FoldAsyncCloneIntoLoad
util.func private @FoldAsyncCloneIntoLoad(%arg0: !stream.resource<external>, %arg1: index, %arg2: index) -> f32 {
  // CHECK-NOT: stream.async.clone
  %0 = stream.async.clone %arg0 : !stream.resource<external>{%arg1} -> !stream.resource<*>{%arg1}
  %1 = stream.async.transfer %0 : !stream.resource<*>{%arg1} -> !stream.resource<staging>{%arg1}
  // CHECK: %[[END:.+]] = arith.addi %arg2, %c4 : index
  // CHECK: %[[SLICE:.+]] = stream.async.slice %arg0[%arg2 to %[[END]]] : !stream.resource<external>{%arg1} -> !stream.resource<external>{%c4}
  // CHECK: %[[STAGED:.+]] = stream.async.transfer %[[SLICE]] : !stream.resource<external>{%c4} -> !stream.resource<staging>{%c4}
  // CHECK: %[[VALUE:.+]] = stream.async.load %[[STAGED]][%c0] : !stream.resource<staging>{%c4} -> f32
  %2 = stream.async.load %1[%arg2] : !stream.resource<staging>{%arg1} -> f32
  // CHECK: util.return %[[VALUE]]
  util.return %2 : f32
}

// -----

// CHECK-LABEL: @FoldAsyncStoreBitcast
util.func private @FoldAsyncStoreBitcast(%arg0: !stream.resource<staging>, %arg1: index, %arg2: f32) -> !stream.resource<staging> {
  %c0 = arith.constant 0 : index
  %0 = arith.bitcast %arg2 : f32 to i32
  // CHECK: = stream.async.store %arg2, %arg0[%c0] : f32 -> %arg0 as !stream.resource<staging>{%arg1}
  %1 = stream.async.store %0, %arg0[%c0] : i32 -> %arg0 as !stream.resource<staging>{%arg1}
  util.return %1 : !stream.resource<staging>
}

// -----

// CHECK-LABEL: @ElideImmediateAsyncExecuteWaits
util.func private @ElideImmediateAsyncExecuteWaits(%arg0: !stream.resource<*>, %arg1: index) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK-NOT: stream.timepoint.immediate
  %imm = stream.timepoint.immediate => !stream.timepoint
  // CHECK: stream.async.execute with
  %0:2 = stream.async.execute await(%imm) => with(%arg0 as %arg2: !stream.resource<*>{%arg1}) -> %arg0 as !stream.resource<*>{%arg1} {
    // CHECK: stream.async.dispatch
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg2[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
    // CHECK: stream.yield
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return %0#0, %0#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @ChainAsyncExecuteWaits
util.func private @ChainAsyncExecuteWaits(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.timepoint) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK-NOT: stream.timepoint.await
  %0 = stream.timepoint.await %arg2 => %arg0 : !stream.resource<*>{%arg1}
  // CHECK: stream.async.execute await(%arg2) => with
  %1:2 = stream.async.execute with(%0 as %arg3: !stream.resource<*>{%arg1}) -> %0 as !stream.resource<*>{%arg1} {
    // CHECK: stream.async.dispatch
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg3[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
    // CHECK: stream.yield
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return %1#0, %1#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @CloneCapturedAsyncExecuteSubviewOps
util.func private @CloneCapturedAsyncExecuteSubviewOps(%arg0: !stream.resource<*>, %arg1: index) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  // CHECK-NOT: stream.resource.subview
  %0 = stream.resource.subview %arg0[%c0] : !stream.resource<*>{%arg1} -> !stream.resource<*>{%c128}
  // CHECK: = stream.async.execute with(%arg0 as %arg2: !stream.resource<*>{%arg1}) -> %arg0{%c128}
  %1:2 = stream.async.execute with(%0 as %arg3: !stream.resource<*>{%c128}) -> %0{%c128} {
    // CHECK: %[[T:.+]] = stream.resource.subview %arg2[%c0] : !stream.resource<*>{%arg1} -> !stream.resource<*>{%c128}
    // CHECK: stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%[[T]]
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg3[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
    // CHECK: stream.yield
    stream.yield %1 : !stream.resource<*>{%c128}
  } => !stream.timepoint
  util.return %1#0, %1#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @ElideNoOpAsyncExecuteOp
util.func private @ElideNoOpAsyncExecuteOp(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.timepoint) -> (!stream.resource<*>, !stream.timepoint) {
  // CHECK-NOT: stream.async.execute
  %1:2 = stream.async.execute await(%arg2) => with(%arg0 as %arg3: !stream.resource<*>{%arg1}) -> %arg0{%arg1} {
    stream.yield %arg3 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  // CHECK: %[[IMM:.+]] = stream.timepoint.immediate
  // CHECK: util.return %arg0, %[[IMM]]
  util.return %1#0, %1#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @TieRegionResultsAsyncExecuteOp
util.func private @TieRegionResultsAsyncExecuteOp(%arg0: !stream.resource<*>, %arg1: index) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: = stream.async.execute with(%arg0 as %arg2: !stream.resource<*>{%arg1}) -> %arg0{%arg1}
  %0:2 = stream.async.execute with(%arg0 as %arg2: !stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1} {
    // CHECK: %[[T:.+]] = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg2
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg2[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg2{%arg1}
    // CHECK: stream.yield %[[T]]
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return %0#0, %0#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @ElideUnusedAsyncExecuteOp
util.func private @ElideUnusedAsyncExecuteOp(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK-NOT: stream.async.execute
  %0:2 = stream.async.execute await(%arg2) => with(%arg0 as %arg3: !stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1} {
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg3[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return
}


// -----

// CHECK-LABEL: @FoldAsyncExecuteDuplicateResults
// CHECK-SAME: (%[[SPLAT_A_SIZE:.+]]: index, %[[SPLAT_A_VALUE:.+]]: i32, %[[SPLAT_B_SIZE:.+]]: index, %[[SPLAT_B_VALUE:.+]]: i32)
util.func private @FoldAsyncExecuteDuplicateResults(%splat_a_size: index, %splat_a_value: i32, %splat_b_size: index, %splat_b_value: i32) -> (!stream.resource<*>, !stream.resource<*>, !stream.resource<*>, !stream.timepoint) {
  // CHECK: %[[RESULTS:.+]]:2, %[[TIMEPOINT:.+]] = stream.async.execute with() -> (!stream.resource<*>{%[[SPLAT_A_SIZE]]}, !stream.resource<*>{%[[SPLAT_B_SIZE]]}) {
  %results:3, %timepoint = stream.async.execute with() -> (!stream.resource<*>{%splat_a_size}, !stream.resource<*>{%splat_b_size}, !stream.resource<*>{%splat_a_size}) {
    // CHECK: %[[SPLAT_A:.+]] = stream.async.splat %[[SPLAT_A_VALUE]]
    %splat_a = stream.async.splat %splat_a_value : i32 -> !stream.resource<*>{%splat_a_size}
    // CHECK: %[[SPLAT_B:.+]] = stream.async.splat %[[SPLAT_B_VALUE]]
    %splat_b = stream.async.splat %splat_b_value : i32 -> !stream.resource<*>{%splat_b_size}
    // CHECK: stream.yield %[[SPLAT_A]], %[[SPLAT_B]] : !stream.resource<*>{%[[SPLAT_A_SIZE]]}, !stream.resource<*>{%[[SPLAT_B_SIZE]]}
    stream.yield %splat_a, %splat_b, %splat_a : !stream.resource<*>{%splat_a_size}, !stream.resource<*>{%splat_b_size}, !stream.resource<*>{%splat_a_size}
  } => !stream.timepoint
  // CHECK: util.return %[[RESULTS]]#0, %[[RESULTS]]#1, %[[RESULTS]]#0, %[[TIMEPOINT]]
  util.return %results#0, %results#1, %results#2, %timepoint : !stream.resource<*>, !stream.resource<*>, !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @FoldAsyncExecuteTiedDuplicateResults
// CHECK-SAME: (%[[TARGET:.+]]: !stream.resource<*>, %[[TARGET_SIZE:.+]]: index, %[[SPLAT_SIZE:.+]]: index, %[[SPLAT_VALUE:.+]]: i32)
util.func private @FoldAsyncExecuteTiedDuplicateResults(%target: !stream.resource<*>, %target_size: index, %splat_size: index, %splat_value: i32) -> (!stream.resource<*>, !stream.resource<*>, !stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  // CHECK: %[[RESULTS:.+]]:2, %[[TIMEPOINT:.+]] = stream.async.execute with({{.+}}) -> (%[[TARGET]]{%[[TARGET_SIZE]]}, !stream.resource<*>{%[[SPLAT_SIZE]]}) {
  %results:3, %timepoint = stream.async.execute with(%target as %target_capture: !stream.resource<*>{%target_size}) -> (%target as !stream.resource<*>{%target_size}, !stream.resource<*>{%splat_size}, %target as !stream.resource<*>{%target_size}) {
    // CHECK: %[[TARGET_FILL:.+]] = stream.async.fill
    %target_fill = stream.async.fill %splat_value, %target_capture[%c0 to %c128 for %c128] : i32 -> %target_capture as !stream.resource<*>{%target_size}
    // CHECK: %[[SPLAT:.+]] = stream.async.splat %[[SPLAT_VALUE]]
    %splat = stream.async.splat %splat_value : i32 -> !stream.resource<*>{%splat_size}
    // CHECK: stream.yield %[[TARGET_FILL]], %[[SPLAT]] : !stream.resource<*>{%[[TARGET_SIZE]]}, !stream.resource<*>{%[[SPLAT_SIZE]]}
    stream.yield %target_fill, %splat, %target_fill : !stream.resource<*>{%target_size}, !stream.resource<*>{%splat_size}, !stream.resource<*>{%target_size}
  } => !stream.timepoint
  // CHECK: util.return %[[RESULTS]]#0, %[[RESULTS]]#1, %[[RESULTS]]#0, %[[TIMEPOINT]]
  util.return %results#0, %results#1, %results#2, %timepoint : !stream.resource<*>, !stream.resource<*>, !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @TieRegionResultsAsyncConcurrentOp
util.func private @TieRegionResultsAsyncConcurrentOp(%arg0: !stream.resource<*>, %arg1: index) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: = stream.async.execute with(%arg0 as %arg2: !stream.resource<*>{%arg1}) -> %arg0{%arg1}
  %0:2 = stream.async.execute with(%arg0 as %arg2: !stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1} {
    // CHECK: %[[EXEC_T:.+]] = stream.async.concurrent with(%arg2 as %arg3: !stream.resource<*>{%arg1}) -> %arg2{%arg1}
    %1 = stream.async.concurrent with(%arg2 as %arg3: !stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1} {
      // CHECK: %[[WAVE_T:.+]] = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg3[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg3{%arg1}
      %2 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg3[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> %arg3{%arg1}
      // CHECK: stream.yield %[[WAVE_T]]
      stream.yield %2 : !stream.resource<*>{%arg1}
    }
    // CHECK: stream.yield %[[EXEC_T]]
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return %0#0, %0#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// CHECK-LABEL: @ElideUnusedAsyncConcurrentOp
util.func private @ElideUnusedAsyncConcurrentOp(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.timepoint) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: stream.async.execute
  %0:2 = stream.async.execute await(%arg2) => with(%arg0 as %arg3: !stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1} {
    // CHECK: stream.async.dispatch @executable::@dispatch0
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg3[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
    // CHECK-NOT: stream.async.concurrent
    %2 = stream.async.concurrent with(%arg3 as %arg4: !stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1} {
      // CHECK-NOT: stream.async.dispatch @executable::@dispatch1
      %3 = stream.async.dispatch @executable::@dispatch1[%c1, %c1, %c1](%arg4[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
      stream.yield %3 : !stream.resource<*>{%arg1}
    }
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return %0#0, %0#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// Verifies that splat constants with await timepoints are converted to
// stream.async.splat ops.

// CHECK-LABEL: @ConvertSplatConstantToSplatWithAwait
util.func private @ConvertSplatConstantToSplatWithAwait(%await: !stream.timepoint, %size: index) -> !stream.resource<transient> {
  // CHECK-DAG: %[[SPLAT_VALUE:.+]] = arith.constant 5 : i32
  // CHECK: %[[SPLAT:.+]] = stream.async.splat await(%arg0) %[[SPLAT_VALUE]] : i32 -> !stream.resource<transient>{%arg1}
  %0 = stream.async.constant await(%await) : !stream.resource<transient>{%size} = dense<5> : tensor<8xi32>
  // CHECK-NEXT: util.return %[[SPLAT]]
  util.return %0 : !stream.resource<transient>
}

// -----

// Verifies that slicing a splat propagates the await and folds the slice away.

// CHECK-LABEL: @PropagateSplatAwaitThroughSlice
util.func private @PropagateSplatAwaitThroughSlice(%await: !stream.timepoint) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK-DAG: %[[SLICE_SIZE:.+]] = arith.constant 64 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  // CHECK-DAG: %[[SPLAT_VALUE:.+]] = arith.constant 123 : i32
  %c123_i32 = arith.constant 123 : i32
  // CHECK: %[[RESULT:.+]] = stream.async.splat await(%arg0) %[[SPLAT_VALUE]] : i32 -> !stream.resource<*>{%[[SLICE_SIZE]]}
  %0 = stream.async.splat await(%await) %c123_i32 : i32 -> !stream.resource<*>{%c128}
  // CHECK-NOT: stream.async.slice
  %1 = stream.async.slice %0[%c0 to %c64] : !stream.resource<*>{%c128} -> !stream.resource<*>{%c64}
  // CHECK: util.return %[[RESULT]]
  util.return %1 : !stream.resource<*>
}

// -----

// Since dense_resource is not a true DenseElementsAttr splat, the pattern under test must leave it unchanged.

// CHECK-LABEL: @NoConvertSplatConstantsIntoSplats_dense_resource
util.func private @NoConvertSplatConstantsIntoSplats_dense_resource(%arg0: index) -> !stream.resource<transient> {
  // CHECK: = stream.async.constant : !stream.resource<transient>{%arg0} = dense_resource<resource_i64> : tensor<1xi64>
  %0 = stream.async.constant : !stream.resource<transient>{%arg0} = dense_resource<resource_i64> : tensor<1xi64>
  util.return %0 : !stream.resource<transient>
}
{-#
  dialect_resources: {
    builtin: {
      resource_i64: "0x080000000100000000000000"
    }
  }
#-}
// -----

// A chained operand wait joins the region's own await.
// CHECK-LABEL: @ChainAsyncExecuteWaitsJoinsAwait
// CHECK-SAME: (%{{.+}}: !stream.resource<*>, %{{.+}}: index, %[[OPERAND_READY:.+]]: !stream.timepoint, %[[ORDER:.+]]: !stream.timepoint)
util.func private @ChainAsyncExecuteWaitsJoinsAwait(%arg0: !stream.resource<*>, %arg1: index, %arg2: !stream.timepoint, %arg3: !stream.timepoint) -> (!stream.resource<*>, !stream.timepoint) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK-NOT: stream.timepoint.await
  %0 = stream.timepoint.await %arg2 => %arg0 : !stream.resource<*>{%arg1}
  // CHECK: %[[JOIN:.+]] = stream.timepoint.join max(%[[ORDER]], %[[OPERAND_READY]]) => !stream.timepoint
  // CHECK: stream.async.execute await(%[[JOIN]]) => with
  %1:2 = stream.async.execute await(%arg3) => with(%0 as %arg4: !stream.resource<*>{%arg1}) -> %0 as !stream.resource<*>{%arg1} {
    %1 = stream.async.dispatch @executable::@dispatch0[%c1, %c1, %c1](%arg4[%c0 to %arg1 for %arg1]) : (!stream.resource<*>{%arg1}) -> !stream.resource<*>{%arg1}
    stream.yield %1 : !stream.resource<*>{%arg1}
  } => !stream.timepoint
  util.return %1#0, %1#1 : !stream.resource<*>, !stream.timepoint
}

// -----

// A peer transfer is one half of an exchange, so it stays without users.
// CHECK-LABEL: @KeepUnusedAsyncPeerTransfers
util.func private @KeepUnusedAsyncPeerTransfers(%target: !stream.resource<*>, %source: !stream.resource<*>, %size: index, %channel: !stream.channel, %peers: i32) {
  %c0 = arith.constant 0 : index
  %c6 = arith.constant 6 : index
  // CHECK: stream.async.collective<send_recv : f32>
  %0 = stream.async.collective<send_recv : f32>[%c6] channel(%channel) source_target_pair(%peers) %source[%c0 to %size for %size], %target[%c0 to %size for %size] : !stream.resource<*>{%size} -> %target as !stream.resource<*>{%size}
  // CHECK: stream.async.execute
  // CHECK-NEXT: stream.async.collective<send_recv : f32>
  %1:2 = stream.async.execute with(%target as %t: !stream.resource<*>{%size}, %source as %s: !stream.resource<*>{%size}) -> %target{%size} {
    %2 = stream.async.collective<send_recv : f32>[%c6] channel(%channel) source_target_pair(%peers) %s[%c0 to %size for %size], %t[%c0 to %size for %size] : !stream.resource<*>{%size} -> %t as !stream.resource<*>{%size}
    stream.yield %2 : !stream.resource<*>{%size}
  } => !stream.timepoint
  util.return
}

// -----

// The clone selects source result 1. Keep the original producer's result 0
// live as well, and preserve result 1's size and requested lifetime.
// CHECK-LABEL: @PropagateNonzeroResultCloneableOps
util.func private @PropagateNonzeroResultCloneableOps()
    -> (!stream.resource<external>, !stream.resource<variable>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  // CHECK: %[[ORIGINAL:.*]]:2 = stream.async.dispatch @executable::@multi_result{{.*}} -> (!stream.resource<external>{%c4}, !stream.resource<transient>{%c8})
  %multi:2 = stream.async.dispatch @executable::@multi_result[%c1, %c2, %c3]() : () -> (!stream.resource<external>{%c4}, !stream.resource<transient>{%c8})
  %clone = stream.async.clone %multi#1 : !stream.resource<transient>{%c8} -> !stream.resource<variable>{%c8}
  // CHECK: %[[CLONED:.*]]:2 = stream.async.dispatch @executable::@multi_result{{.*}} -> (!stream.resource<external>{%c4}, !stream.resource<variable>{%c8})
  // CHECK-NOT: !stream.resource<variable>{%c4}
  // CHECK: util.return %[[ORIGINAL]]#0, %[[CLONED]]#1 : !stream.resource<external>, !stream.resource<variable>
  util.return %multi#0, %clone : !stream.resource<external>, !stream.resource<variable>
}

// -----

// CHECK-LABEL: @prepareWritePreservesPrivateStorage
// PREPARE-LABEL: @prepareWritePreservesPrivateStorage
util.func public @prepareWritePreservesPrivateStorage(%source: !stream.resource<external>, %size: index) -> !stream.resource<external> {
  // CHECK: stream.async.prepare_write
  // PREPARE: stream.async.prepare_write
  %prepared = stream.async.prepare_write %source : !stream.resource<external>{%size} -> !stream.resource<external>{%size}
  util.return %prepared : !stream.resource<external>
}

// -----

// CHECK-LABEL: @FoldAsyncTransferOp
util.func private @FoldAsyncTransferOp(%arg0: !stream.resource<transient>, %arg1: index) -> !stream.resource<transient> {
  // CHECK-NOT: stream.async.transfer
  // CHECK-NOT: stream.async.clone
  %0 = stream.async.transfer %arg0 : !stream.resource<transient>{%arg1} -> !stream.resource<staging>{%arg1}
  %1 = stream.async.transfer %0 : !stream.resource<staging>{%arg1} -> !stream.resource<transient>{%arg1}
  util.return %1 : !stream.resource<transient>
}

// -----

// CHECK-LABEL: @IntermediateTransferElision
// CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<constant>, %[[SIZE:.+]]: index)
util.func private @IntermediateTransferElision(%source: !stream.resource<constant>, %size: index) -> !stream.resource<external> {
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]] : !stream.resource<constant>{%[[SIZE]]} -> !stream.resource<external>{%[[SIZE]]}
  %transfer0 = stream.async.transfer %source : !stream.resource<constant>{%size} -> !stream.resource<staging>{%size}
  // CHECK-NOT: stream.async.transfer
  %transfer1 = stream.async.transfer %transfer0 : !stream.resource<staging>{%size} -> !stream.resource<external>{%size}
  // CHECK-NEXT: util.return %[[CLONE]]
  util.return %transfer1 : !stream.resource<external>
}
