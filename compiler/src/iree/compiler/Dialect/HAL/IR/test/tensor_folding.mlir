// RUN: iree-opt --split-input-file --canonicalize -cse %s | FileCheck %s

// CHECK-LABEL: @foldTensorImportExport
util.func public @foldTensorImportExport(%arg0: !hal.buffer_view) -> !hal.buffer_view {
  // CHECK-NOT: hal.tensor.import
  %0 = hal.tensor.import %arg0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK-NOT: hal.tensor.export
  %1 = hal.tensor.export %0 : tensor<5xi32> -> !hal.buffer_view
  // CHECK: util.return %arg0 : !hal.buffer_view
  util.return %1 : !hal.buffer_view
}

// -----

// Import wait fences must not be folded away.

// CHECK-LABEL: @noFoldTensorImportExportWithWait
// CHECK-SAME: (%[[ARG0:.+]]: !hal.buffer_view, %[[WAIT:.+]]: !hal.fence)
util.func public @noFoldTensorImportExportWithWait(%arg0: !hal.buffer_view, %wait: !hal.fence) -> !hal.buffer_view {
  // CHECK: %[[IMPORT:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] : !hal.buffer_view -> tensor<5xi32>
  %0 = hal.tensor.import wait(%wait) => %arg0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK: %[[EXPORT:.+]] = hal.tensor.export %[[IMPORT]] : tensor<5xi32> -> !hal.buffer_view
  %1 = hal.tensor.export %0 : tensor<5xi32> -> !hal.buffer_view
  // CHECK: util.return %[[EXPORT]] : !hal.buffer_view
  util.return %1 : !hal.buffer_view
}

// -----

// Import consumes must not be folded away.

// CHECK-LABEL: @noFoldTensorImportExportWithConsume
// CHECK-SAME: (%[[ARG0:.+]]: !hal.buffer_view)
util.func public @noFoldTensorImportExportWithConsume(%arg0: !hal.buffer_view) -> !hal.buffer_view {
  // CHECK: %[[IMPORT:.+]] = hal.tensor.import consume %[[ARG0]] : !hal.buffer_view -> tensor<5xi32>
  %0 = hal.tensor.import consume %arg0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK: %[[EXPORT:.+]] = hal.tensor.export %[[IMPORT]] : tensor<5xi32> -> !hal.buffer_view
  %1 = hal.tensor.export %0 : tensor<5xi32> -> !hal.buffer_view
  // CHECK: util.return %[[EXPORT]] : !hal.buffer_view
  util.return %1 : !hal.buffer_view
}

// -----

// Import wait fences must not be folded away from export/import pairs.

// CHECK-LABEL: @noFoldTensorExportImportWithWait
// CHECK-SAME: (%[[ARG0:.+]]: tensor<5xi32>, %[[WAIT:.+]]: !hal.fence)
util.func public @noFoldTensorExportImportWithWait(%arg0: tensor<5xi32>, %wait: !hal.fence) -> tensor<5xi32> {
  // CHECK: %[[EXPORT:.+]] = hal.tensor.export %[[ARG0]] : tensor<5xi32> -> !hal.buffer_view
  %0 = hal.tensor.export %arg0 : tensor<5xi32> -> !hal.buffer_view
  // CHECK: %[[IMPORT:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[EXPORT]] : !hal.buffer_view -> tensor<5xi32>
  %1 = hal.tensor.import wait(%wait) => %0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK: util.return %[[IMPORT]] : tensor<5xi32>
  util.return %1 : tensor<5xi32>
}

// -----

// Import consumes must not be folded away from export/import pairs.

// CHECK-LABEL: @noFoldTensorExportImportWithConsume
// CHECK-SAME: (%[[ARG0:.+]]: tensor<5xi32>)
util.func public @noFoldTensorExportImportWithConsume(%arg0: tensor<5xi32>) -> tensor<5xi32> {
  // CHECK: %[[EXPORT:.+]] = hal.tensor.export %[[ARG0]] : tensor<5xi32> -> !hal.buffer_view
  %0 = hal.tensor.export %arg0 : tensor<5xi32> -> !hal.buffer_view
  // CHECK: %[[IMPORT:.+]] = hal.tensor.import consume %[[EXPORT]] : !hal.buffer_view -> tensor<5xi32>
  %1 = hal.tensor.import consume %0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK: util.return %[[IMPORT]] : tensor<5xi32>
  util.return %1 : tensor<5xi32>
}

// -----

// Import with byte_offset must not fold — the import is a subview.

// CHECK-LABEL: @noFoldTensorImportExportWithOffset
util.func public @noFoldTensorImportExportWithOffset(%arg0: !hal.buffer_view, %arg1: index) -> !hal.buffer_view {
  // CHECK: hal.tensor.import
  %0 = hal.tensor.import %arg0 offset(%arg1) : !hal.buffer_view -> tensor<5xi32>
  // CHECK: hal.tensor.export
  %1 = hal.tensor.export %0 : tensor<5xi32> -> !hal.buffer_view
  util.return %1 : !hal.buffer_view
}

// -----

// TODO(benvanik): add a canonicalizer to take buffer_view -> buffer and turn
// it into a hal.buffer_view.buffer op and buffer -> buffer_view into a
// hal.buffer_view.create.
// For now we just don't fold.

// CHECK-LABEL: @foldTensorImportExportTypeMismatch
util.func public @foldTensorImportExportTypeMismatch(%arg0: !hal.buffer_view) -> !hal.buffer {
  // CHECK: hal.tensor.import
  %0 = hal.tensor.import %arg0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK: hal.tensor.export
  %1 = hal.tensor.export %0 : tensor<5xi32> -> !hal.buffer
  util.return %1 : !hal.buffer
}

// -----

// CHECK-LABEL: @foldTensorExportImport
util.func public @foldTensorExportImport(%arg0: tensor<5xi32>) -> tensor<5xi32> {
  // CHECK-NOT: hal.tensor.export
  %0 = hal.tensor.export %arg0 : tensor<5xi32> -> !hal.buffer_view
  // CHECK-NOT: hal.tensor.import
  %1 = hal.tensor.import %0 : !hal.buffer_view -> tensor<5xi32>
  // CHECK: util.return %arg0 : tensor<5xi32>
  util.return %1 : tensor<5xi32>
}

// -----

// CHECK-LABEL: @propagateImportDimsFromConsumers
// CHECK-SAME: (%[[BV:.+]]: !hal.buffer_view, %[[BUF:.+]]: !hal.buffer)
util.func public @propagateImportDimsFromConsumers(%bv: !hal.buffer_view, %buf: !hal.buffer) -> tensor<?x?xf32> {
  %d0 = hal.buffer_view.dim<%bv : !hal.buffer_view>[0] : index
  %d1 = hal.buffer_view.dim<%bv : !hal.buffer_view>[1] : index
  // CHECK-DAG: %[[C4:.+]] = arith.constant 4 : index
  // CHECK-DAG: %[[C8:.+]] = arith.constant 8 : index
  // CHECK: hal.tensor.import %[[BV]] : !hal.buffer_view -> tensor<?x?xf32>{%[[C4]], %[[C8]]}
  %t = hal.tensor.import %bv : !hal.buffer_view -> tensor<?x?xf32>{%d0, %d1}
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %aliased = hal.tensor.alias %t : tensor<?x?xf32>{%c4, %c8} to %buf : !hal.buffer
  util.return %aliased : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @propagateImportDimsPartial
// CHECK-SAME: (%[[BV:.+]]: !hal.buffer_view, %[[BUF:.+]]: !hal.buffer)
util.func public @propagateImportDimsPartial(%bv: !hal.buffer_view, %buf: !hal.buffer) -> tensor<?x?xf32> {
  // CHECK-DAG: %[[D0:.+]] = hal.buffer_view.dim<%[[BV]] : !hal.buffer_view>[0] : index
  // CHECK-DAG: %[[C8:.+]] = arith.constant 8 : index
  %d0 = hal.buffer_view.dim<%bv : !hal.buffer_view>[0] : index
  %d1 = hal.buffer_view.dim<%bv : !hal.buffer_view>[1] : index
  // CHECK: hal.tensor.import %[[BV]] : !hal.buffer_view -> tensor<?x?xf32>{%[[D0]], %[[C8]]}
  %t = hal.tensor.import %bv : !hal.buffer_view -> tensor<?x?xf32>{%d0, %d1}
  %c8 = arith.constant 8 : index
  %aliased = hal.tensor.alias %t : tensor<?x?xf32>{%d0, %c8} to %buf : !hal.buffer
  util.return %aliased : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @propagateImportDimsConflictingConsumers
// CHECK-SAME: (%[[BV:.+]]: !hal.buffer_view, %[[BUF0:.+]]: !hal.buffer, %[[BUF1:.+]]: !hal.buffer)
util.func public @propagateImportDimsConflictingConsumers(%bv: !hal.buffer_view, %buf0: !hal.buffer, %buf1: !hal.buffer) -> (tensor<?x?xf32>, tensor<?x?xf32>) {
  // CHECK-DAG: %[[D0:.+]] = hal.buffer_view.dim<%[[BV]] : !hal.buffer_view>[0] : index
  // CHECK-DAG: %[[C8:.+]] = arith.constant 8 : index
  %d0 = hal.buffer_view.dim<%bv : !hal.buffer_view>[0] : index
  %d1 = hal.buffer_view.dim<%bv : !hal.buffer_view>[1] : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %c8 = arith.constant 8 : index
  // CHECK: hal.tensor.import %[[BV]] : !hal.buffer_view -> tensor<?x?xf32>{%[[D0]], %[[C8]]}
  %t = hal.tensor.import %bv : !hal.buffer_view -> tensor<?x?xf32>{%d0, %d1}
  %aliased0 = hal.tensor.alias %t : tensor<?x?xf32>{%c4, %c8} to %buf0 : !hal.buffer
  %aliased1 = hal.tensor.alias %t : tensor<?x?xf32>{%c5, %c8} to %buf1 : !hal.buffer
  util.return %aliased0, %aliased1 : tensor<?x?xf32>, tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @doNotPropagateImportDimsFromNestedConsumer
// CHECK-SAME: (%[[BV:.+]]: !hal.buffer_view, %[[BUF:.+]]: !hal.buffer, %[[COND:.+]]: i1)
util.func public @doNotPropagateImportDimsFromNestedConsumer(%bv: !hal.buffer_view, %buf: !hal.buffer, %cond: i1) -> tensor<?xf32> {
  // CHECK-DAG: %[[D0:.+]] = hal.buffer_view.dim<%[[BV]] : !hal.buffer_view>[0] : index
  %d0 = hal.buffer_view.dim<%bv : !hal.buffer_view>[0] : index
  // CHECK: hal.tensor.import %[[BV]] : !hal.buffer_view -> tensor<?xf32>{%[[D0]]}
  %t = hal.tensor.import %bv : !hal.buffer_view -> tensor<?xf32>{%d0}
  %r = scf.if %cond -> tensor<?xf32> {
    %c4 = arith.constant 4 : index
    %aliased = hal.tensor.alias %t : tensor<?xf32>{%c4} to %buf : !hal.buffer
    scf.yield %aliased : tensor<?xf32>
  } else {
    scf.yield %t : tensor<?xf32>
  }
  util.return %r : tensor<?xf32>
}

// -----

// CHECK-LABEL: @FoldConsecutiveTransientsSameStorage
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4xf32>, %[[STORAGE:.+]]: !hal.buffer)
util.func public @FoldConsecutiveTransientsSameStorage(%arg0: tensor<4xf32>, %storage: !hal.buffer) -> tensor<4xf32> {
  // CHECK-NOT: hal.tensor.transients
  %0 = hal.tensor.transients %arg0 : tensor<4xf32> from %storage : !hal.buffer
  // CHECK: %[[RESULT:.+]] = hal.tensor.transients %[[ARG0]] : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
  %1 = hal.tensor.transients %0 : tensor<4xf32> from %storage : !hal.buffer
  // CHECK: util.return %[[RESULT]] : tensor<4xf32>
  util.return %1 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @FoldConsecutiveTransientsDifferentStorage
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4xf32>, %[[STORAGE1:.+]]: !hal.buffer, %[[STORAGE2:.+]]: !hal.buffer)
util.func public @FoldConsecutiveTransientsDifferentStorage(%arg0: tensor<4xf32>, %storage1: !hal.buffer, %storage2: !hal.buffer) -> tensor<4xf32> {
  // CHECK-NOT: hal.tensor.transients %[[ARG0]] : tensor<4xf32> from %[[STORAGE1]]
  %0 = hal.tensor.transients %arg0 : tensor<4xf32> from %storage1 : !hal.buffer
  // CHECK: %[[RESULT:.+]] = hal.tensor.transients %[[ARG0]] : tensor<4xf32> from %[[STORAGE2]] : !hal.buffer
  %1 = hal.tensor.transients %0 : tensor<4xf32> from %storage2 : !hal.buffer
  // CHECK: util.return %[[RESULT]] : tensor<4xf32>
  util.return %1 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @FoldConsecutiveTransientsDynamic
// CHECK-SAME: (%[[ARG0:.+]]: tensor<?x4xf32>, %[[DIM:.+]]: index, %[[STORAGE1:.+]]: !hal.buffer, %[[STORAGE2:.+]]: !hal.buffer)
util.func public @FoldConsecutiveTransientsDynamic(%arg0: tensor<?x4xf32>, %dim: index, %storage1: !hal.buffer, %storage2: !hal.buffer) -> tensor<?x4xf32> {
  // CHECK-NOT: hal.tensor.transients %[[ARG0]] : tensor<?x4xf32>{%[[DIM]]} from %[[STORAGE1]]
  %0 = hal.tensor.transients %arg0 : tensor<?x4xf32>{%dim} from %storage1 : !hal.buffer
  // CHECK: %[[RESULT:.+]] = hal.tensor.transients %[[ARG0]] : tensor<?x4xf32>{%[[DIM]]} from %[[STORAGE2]] : !hal.buffer
  %1 = hal.tensor.transients %0 : tensor<?x4xf32>{%dim} from %storage2 : !hal.buffer
  // CHECK: util.return %[[RESULT]] : tensor<?x4xf32>
  util.return %1 : tensor<?x4xf32>
}

// -----

// CHECK-LABEL: @DeduplicateTensorBarrierSources
// CHECK-SAME: (%[[ARG0:.+]]: tensor<5xi32>, %[[ARG1:.+]]: tensor<6xi32>, %[[FENCE:.+]]: !hal.fence)
util.func public @DeduplicateTensorBarrierSources(%arg0: tensor<5xi32>, %arg1: tensor<6xi32>, %fence: !hal.fence) -> (tensor<5xi32>, tensor<6xi32>, tensor<5xi32>) {
  // CHECK: %[[RESULTS:.+]]:2 = hal.tensor.barrier join(%[[ARG0]], %[[ARG1]] : tensor<5xi32>, tensor<6xi32>) => %[[FENCE]] : !hal.fence
  %0:3 = hal.tensor.barrier join(%arg0, %arg1, %arg0 : tensor<5xi32>, tensor<6xi32>, tensor<5xi32>) => %fence : !hal.fence
  // CHECK: util.return %[[RESULTS]]#0, %[[RESULTS]]#1, %[[RESULTS]]#0 : tensor<5xi32>, tensor<6xi32>, tensor<5xi32>
  util.return %0#0, %0#1, %0#2 : tensor<5xi32>, tensor<6xi32>, tensor<5xi32>
}

// -----

// An alias of an scf.if result moves into both branches, so a branch that
// updates the storage in place produces directly into it.
// CHECK-LABEL: @sinkTensorAliasIntoIf
// CHECK-SAME: (%[[COND:.+]]: i1, %[[A:.+]]: tensor<3x5xf32>, %[[B:.+]]: tensor<3x5xf32>, %[[VALUE:.+]]: f32, %[[STORAGE:.+]]: !hal.buffer_view)
util.func public @sinkTensorAliasIntoIf(%cond: i1, %a: tensor<3x5xf32>, %b: tensor<3x5xf32>, %value: f32, %storage: !hal.buffer_view) -> tensor<3x5xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  // CHECK: %[[IF:.+]] = scf.if %[[COND]] -> (tensor<3x5xf32>) {
  %0 = scf.if %cond -> (tensor<3x5xf32>) {
    // CHECK: %[[THEN:.+]] = tensor.insert %[[VALUE]] into %[[A]]
    // CHECK: %[[THEN_ALIAS:.+]] = hal.tensor.alias %[[THEN]] : tensor<3x5xf32> to %[[STORAGE]] : !hal.buffer_view
    // CHECK: scf.yield %[[THEN_ALIAS]]
    %1 = tensor.insert %value into %a[%c0, %c4] : tensor<3x5xf32>
    scf.yield %1 : tensor<3x5xf32>
  } else {
    // CHECK: %[[ELSE:.+]] = tensor.insert %[[VALUE]] into %[[B]]
    // CHECK: %[[ELSE_ALIAS:.+]] = hal.tensor.alias %[[ELSE]] : tensor<3x5xf32> to %[[STORAGE]] : !hal.buffer_view
    // CHECK: scf.yield %[[ELSE_ALIAS]]
    %2 = tensor.insert %value into %b[%c0, %c0] : tensor<3x5xf32>
    scf.yield %2 : tensor<3x5xf32>
  }
  // CHECK-NOT: hal.tensor.alias
  // CHECK: util.return %[[IF]]
  %3 = hal.tensor.alias %0 : tensor<3x5xf32> to %storage : !hal.buffer_view
  util.return %3 : tensor<3x5xf32>
}

// -----

// Dims computed after the scf.if do not dominate its branches, so the alias
// stays.
// CHECK-LABEL: @keepTensorAliasWithLaterDims
util.func public @keepTensorAliasWithLaterDims(%cond: i1, %a: tensor<?x5xf32>, %b: tensor<?x5xf32>, %value: f32, %storage: !hal.buffer_view) -> tensor<?x5xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %0 = scf.if %cond -> (tensor<?x5xf32>) {
    %1 = tensor.insert %value into %a[%c0, %c4] : tensor<?x5xf32>
    scf.yield %1 : tensor<?x5xf32>
  } else {
    %2 = tensor.insert %value into %b[%c0, %c0] : tensor<?x5xf32>
    scf.yield %2 : tensor<?x5xf32>
  }
  // CHECK: %[[IF:.+]] = scf.if
  // CHECK: %[[ROWS:.+]] = tensor.dim %[[IF]]
  // CHECK: hal.tensor.alias %[[IF]] : tensor<?x5xf32>{%[[ROWS]]}
  %rows = tensor.dim %0, %c0 : tensor<?x5xf32>
  %3 = hal.tensor.alias %0 : tensor<?x5xf32>{%rows} to %storage : !hal.buffer_view
  util.return %3 : tensor<?x5xf32>
}

// -----

// The storage is a block argument of a block after the scf.if, so the alias
// stays after the merge.
// CHECK-LABEL: @keepTensorAliasWithLaterBlockStorage
util.func public @keepTensorAliasWithLaterBlockStorage(%cond: i1, %c2: i1, %a: tensor<3x5xf32>, %b: tensor<3x5xf32>, %value: f32, %s0: !hal.buffer_view, %s1: !hal.buffer_view) -> tensor<3x5xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  // CHECK: %[[IF:.+]] = scf.if
  // CHECK-NOT: hal.tensor.alias
  // CHECK: } else {
  // CHECK-NOT: hal.tensor.alias
  // CHECK: }
  %0 = scf.if %cond -> (tensor<3x5xf32>) {
    %1 = tensor.insert %value into %a[%c0, %c4] : tensor<3x5xf32>
    scf.yield %1 : tensor<3x5xf32>
  } else {
    %2 = tensor.insert %value into %b[%c0, %c0] : tensor<3x5xf32>
    scf.yield %2 : tensor<3x5xf32>
  }
  cf.cond_br %c2, ^bb1, ^bb2
^bb1:
  %x = util.optimization_barrier %s0 : !hal.buffer_view
  cf.br ^bb3(%x : !hal.buffer_view)
^bb2:
  %y = util.optimization_barrier %s1 : !hal.buffer_view
  cf.br ^bb3(%y : !hal.buffer_view)
// CHECK: ^bb3(%[[STORAGE:.+]]: !hal.buffer_view):
// CHECK: hal.tensor.alias %[[IF]] : tensor<3x5xf32> to %[[STORAGE]]
^bb3(%storage: !hal.buffer_view):
  %3 = hal.tensor.alias %0 : tensor<3x5xf32> to %storage : !hal.buffer_view
  util.return %3 : tensor<3x5xf32>
}

// -----

// Clone the wait fence, dimensions and affinity into each branch, and select
// the second result without changing the first result's yield.
// CHECK-LABEL: @sinkSecondTensorAliasWithWait
// CHECK-SAME: %[[WAIT:[^:]+]]: !hal.fence, %[[ROWS:[^:]+]]: index
util.func public @sinkSecondTensorAliasWithWait(%cond: i1, %a: tensor<?xf32>, %b: tensor<?xf32>, %value: f32, %storage: !hal.buffer_view, %wait: !hal.fence, %rows: index) -> (tensor<?xf32>, tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  // CHECK: %[[RESULT:.+]]:2 = scf.if
  %first, %second = scf.if %cond -> (tensor<?xf32>, tensor<?xf32>) {
    %updated = tensor.insert %value into %a[%c0] : tensor<?xf32>
    // CHECK: %[[THEN_ALIAS:.+]] = hal.tensor.alias on(#hal.device.affinity<@device, [0]>) wait(%[[WAIT]]) => {{.*}} : tensor<?xf32>{%[[ROWS]]}
    // CHECK: scf.yield {{.*}}, %[[THEN_ALIAS]]
    %first = tensor.insert %value into %b[%c0] : tensor<?xf32>
    scf.yield %first, %updated : tensor<?xf32>, tensor<?xf32>
  } else {
    %updated = tensor.insert %value into %b[%c0] : tensor<?xf32>
    // CHECK: %[[ELSE_ALIAS:.+]] = hal.tensor.alias on(#hal.device.affinity<@device, [0]>) wait(%[[WAIT]]) => {{.*}} : tensor<?xf32>{%[[ROWS]]}
    // CHECK: scf.yield {{.*}}, %[[ELSE_ALIAS]]
    %first = tensor.insert %value into %a[%c0] : tensor<?xf32>
    scf.yield %first, %updated : tensor<?xf32>, tensor<?xf32>
  }
  // CHECK-NOT: hal.tensor.alias
  // CHECK: util.return %[[RESULT]]#0, %[[RESULT]]#1
  %aliased = hal.tensor.alias on(#hal.device.affinity<@device, [0]>) wait(%wait) => %second : tensor<?xf32>{%rows} to %storage : !hal.buffer_view
  util.return %first, %aliased : tensor<?xf32>, tensor<?xf32>
}

// -----

// A wait fence defined after the branches cannot be moved into them.
// CHECK-LABEL: @keepTensorAliasWithLaterWait
util.func public @keepTensorAliasWithLaterWait(%cond: i1, %a: tensor<4xf32>, %b: tensor<4xf32>, %value: f32, %storage: !hal.buffer_view, %wait: !hal.fence) -> tensor<4xf32> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[IF:.+]] = scf.if
  // CHECK-NOT: hal.tensor.alias
  %result = scf.if %cond -> tensor<4xf32> {
    %updated = tensor.insert %value into %a[%c0] : tensor<4xf32>
    scf.yield %updated : tensor<4xf32>
  } else {
    %updated = tensor.insert %value into %b[%c0] : tensor<4xf32>
    scf.yield %updated : tensor<4xf32>
  }
  // CHECK: %[[WAIT:.+]] = util.optimization_barrier
  // CHECK: hal.tensor.alias wait(%[[WAIT]]) => %[[IF]]
  %later = util.optimization_barrier %wait : !hal.fence
  %aliased = hal.tensor.alias wait(%later) => %result : tensor<4xf32> to %storage : !hal.buffer_view
  util.return %aliased : tensor<4xf32>
}
