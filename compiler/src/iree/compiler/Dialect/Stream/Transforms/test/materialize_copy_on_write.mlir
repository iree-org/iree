// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(util.func(iree-stream-materialize-copy-on-write))' %s | FileCheck %s

// Tests that block arguments (including function arguments) are always cloned.
// Until a whole-program analysis runs we don't know their semantics.

// CHECK-LABEL: @blockArgsNeedCopies
//  CHECK-SAME: (%[[SRC:.+]]: !stream.resource<*>, %[[SIZE:.+]]: index)
util.func public @blockArgsNeedCopies(%src: !stream.resource<*>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SRC]] : !stream.resource<*>{%[[SIZE]]} -> !stream.resource<*>{%[[SIZE]]}
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %0 = stream.async.fill %c123_i32, %src[%c0 to %c128 for %c128] : i32 -> %src as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %0 : !stream.resource<*>
}

// -----

// Tests that copies are not inserted where they are trivially not needed.

// CHECK-LABEL: @singleUseTiedOperand
//  CHECK-SAME: (%[[SIZE:.+]]: index)
util.func public @singleUseTiedOperand(%size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c123_i32 = arith.constant 123 : i32
  %c456_i32 = arith.constant 456 : i32
  %c789_i32 = arith.constant 789 : i32
  // CHECK: stream.async.splat
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  // CHECK-NOT: stream.async.clone
  // CHECK: stream.async.fill
  %1 = stream.async.fill %c456_i32, %0[%c0 to %c128 for %c128] : i32 -> %0 as !stream.resource<*>{%size}
  // CHECK-NOT: stream.async.clone
  // CHECK: stream.async.fill
  %2 = stream.async.fill %c789_i32, %1[%c128 to %c256 for %c128] : i32 -> %0 as !stream.resource<*>{%size}
  util.return %2 : !stream.resource<*>
}

// -----

// Tests that copies are not inserted for operand with multiple uses by the same
// user.

// CHECK-LABEL: @multipleUsesOneUser
util.func private @multipleUsesOneUser(%size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c123_i32 = arith.constant 123 : i32
  // CHECK: stream.async.splat
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  // CHECK-NOT: stream.async.clone
  // CHECK: stream.async.dispatch
  %1 = stream.async.dispatch @ex::@dispatch(%0[%c0 to %c128 for %c128], %0[%c128 to %c256 for %c128]) : (!stream.resource<*>{%size}, !stream.resource<*>{%size}) -> %0{%size}
  util.return %1 : !stream.resource<*>
}

// -----

// Tests that if copy is required (because of a block argument), we will create
// just one copy and pass it to all operands.

// CHECK-LABEL: @oneCopyPerOperation
//  CHECK-SAME: (%[[SRC:.+]]: !stream.resource<*>, %[[SIZE:.+]]: index)
util.func public @oneCopyPerOperation(%src: !stream.resource<*>, %size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 128 : index
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SRC]] : !stream.resource<*>{%[[SIZE]]} -> !stream.resource<*>{%[[SIZE]]}
  // CHECK-NOT: stream.async.clone
  // CHECK: %[[RESULT:.+]] = stream.async.dispatch @ex::@dispatch(%[[CLONE]]{{.*}}, %[[CLONE]]{{.*}}) {{.*}} -> %[[CLONE]]{%[[SIZE]]}
  %0 = stream.async.dispatch @ex::@dispatch(%src[%c0 to %c128 for %c128], %src[%c128 to %c256 for %c128]) : (!stream.resource<*>{%size}, !stream.resource<*>{%size}) -> %src{%size}
  // CHECK: util.return %[[RESULT]]
  util.return %0 : !stream.resource<*>
}

// -----

// Tests that copies are inserted when there are multiple uses of a mutated
// value (in this case, the splat acting as an initializer). The additional
// copy will be elided with the --iree-stream-elide-async-copies pass.

// CHECK-LABEL: @multiUseTiedOperand
//  CHECK-SAME: (%[[SIZE:.+]]: index)
util.func public @multiUseTiedOperand(%size: index) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c123_i32 = arith.constant 123 : i32
  %c456_i32 = arith.constant 456 : i32
  %c789_i32 = arith.constant 789 : i32
  // CHECK: %[[SPLAT:.+]] = stream.async.splat
  %0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  // CHECK: %[[CLONE0:.+]] = stream.async.clone %[[SPLAT]]
  // CHECK: %[[FILL0:.+]] = stream.async.fill %c456_i32, %[[CLONE0]]
  %1 = stream.async.fill %c456_i32, %0[%c0 to %c128 for %c128] : i32 -> %0 as !stream.resource<*>{%size}
  // CHECK: %[[CLONE1:.+]] = stream.async.clone %[[SPLAT]]
  // CHECK: %[[FILL1:.+]] = stream.async.fill %c789_i32, %[[CLONE1]]
  %2 = stream.async.fill %c789_i32, %0[%c128 to %c256 for %c128] : i32 -> %0 as !stream.resource<*>{%size}
  util.return %1, %2 : !stream.resource<*>, !stream.resource<*>
}

// -----

// Tests collectives with naturally tied results.
// TODO(#11249): support in-place collectives - when supported this will become
// a negative test as we'd expect %send_recv to be used for both operands.

util.global private @device : !hal.device

// CHECK-LABEL: @tiedCollectivesTODO
//  CHECK-SAME: (%[[CHANNEL:.+]]: !stream.channel, %[[SEND_RECV:.+]]: !stream.resource<*>, %[[SEND_SIZE:.+]]: index, %[[RECV_SIZE:.+]]: index, %[[COUNT:.+]]: index)
util.func private @tiedCollectivesTODO(%channel: !stream.channel, %send_recv: !stream.resource<*>, %send_size: index, %recv_size: index, %count: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  // CHECK: %[[RECV_CLONE:.+]] = stream.async.clone on(#hal.device.affinity<@device>) %[[SEND_RECV]]
  // CHECK: %[[ALL_GATHER:.+]] = stream.async.collective<all_gather : f32>[%[[COUNT]]]
  %0 = stream.async.collective<all_gather : f32>[%count] on(#hal.device.affinity<@device>) channel(%channel)
      // CHECK-SAME: %[[SEND_RECV]][%c0 to %[[SEND_SIZE]] for %[[SEND_SIZE]]],
      %send_recv[%c0 to %send_size for %send_size],
      // CHECK-SAME: %[[RECV_CLONE]][%c0 to %[[RECV_SIZE]] for %[[RECV_SIZE]]] :
      %send_recv[%c0 to %recv_size for %recv_size] :
      // CHECK-SAME: !stream.resource<*>{%[[SEND_SIZE]]} -> %[[RECV_CLONE]] as !stream.resource<*>{%[[RECV_SIZE]]}
      !stream.resource<*>{%send_size} -> %recv as !stream.resource<*>{%recv_size}
  // CHECK: util.return %[[ALL_GATHER]]
  util.return %0 : !stream.resource<*>
}

// -----

// Tests tied dispatches with a data dependency.
// %splat0 is mutated by @dispatch0 and a clone gets inserted to preserve its
// original contents for use by @dispatch1.

// CHECK-LABEL: @tiedDispatches
util.func private @tiedDispatches() {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c40 = arith.constant 40 : index

  // CHECK: %[[SPLAT0:.+]] = stream.async.splat %c0_i32
  %splat0 = stream.async.splat %c0_i32 : i32 -> !stream.resource<*>{%c40}
  // CHECK: %[[SPLAT1:.+]] = stream.async.splat %c1_i32
  %splat1 = stream.async.splat %c1_i32 : i32 -> !stream.resource<*>{%c16}

  // CHECK: %[[CLONE0:.+]] = stream.async.clone %[[SPLAT0]]
  // CHECK: %[[DISPATCH0:.+]] = stream.async.dispatch @ex::@dispatch0[%c1, %c1, %c1](%[[CLONE0]][%c0 to %c40 for %c40], %[[SPLAT1]][%c0 to %c16 for %c16])
  // CHECK-SAME: (!stream.resource<*>{%c40}, !stream.resource<*>{%c16}) -> %[[CLONE0]]{%c40}
  %dispatch0 = stream.async.dispatch @ex::@dispatch0[%c1, %c1, %c1](%splat0[%c0 to %c40 for %c40], %splat1[%c0 to %c16 for %c16]) : (!stream.resource<*>{%c40}, !stream.resource<*>{%c16}) -> %splat0{%c40}

  // CHECK: %[[DISPATCH1:.+]] = stream.async.dispatch @ex::@dispatch1[%c1, %c1, %c1](%[[DISPATCH0]][%c0 to %c40 for %c40], %[[SPLAT0]][%c0 to %c40 for %c40])
  // CHECK-SAME: (!stream.resource<*>{%c40}, !stream.resource<*>{%c40}) -> %[[DISPATCH0]]{%c40}
  %dispatch1 = stream.async.dispatch @ex::@dispatch1[%c1, %c1, %c1](%dispatch0[%c0 to %c40 for %c40], %splat0[%c0 to %c40 for %c40]) : (!stream.resource<*>{%c40}, !stream.resource<*>{%c40}) -> %dispatch0{%c40}

  util.return
}

// -----

// Tests that block args (like function args) are copied until copy elision can
// take care of them later.

// CHECK-LABEL: @blockArgMove
util.func public @blockArgMove(%cond: i1, %size: index) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  %c456_i32 = arith.constant 456 : i32
  %splat0 = stream.async.splat %c123_i32 : i32 -> !stream.resource<*>{%size}
  %splat1 = stream.async.splat %c456_i32 : i32 -> !stream.resource<*>{%size}
  cf.br ^bb1(%splat0, %splat1 : !stream.resource<*>, !stream.resource<*>)
// CHECK: ^bb1(%[[ARG0:.+]]: !stream.resource<*>, %[[ARG1:.+]]: !stream.resource<*>)
^bb1(%bb1_0: !stream.resource<*>, %bb1_1: !stream.resource<*>):
  // CHECK: %[[CLONE0:.+]] = stream.async.clone %[[ARG0]]
  // CHECK: stream.async.fill %c123_i32, %[[CLONE0]]
  %fill0 = stream.async.fill %c123_i32, %bb1_0[%c0 to %c128 for %c128] : i32 -> !stream.resource<*>{%size}
  // CHECK: %[[CLONE1:.+]] = stream.async.clone %[[ARG1]]
  // CHECK: stream.async.fill %c456_i32, %[[CLONE1]]
  %fill1 = stream.async.fill %c456_i32, %bb1_1[%c0 to %c128 for %c128] : i32 -> !stream.resource<*>{%size}
  %bb1_1_new = arith.select %cond, %splat1, %fill1 : !stream.resource<*>
  cf.cond_br %cond, ^bb1(%fill0, %bb1_1_new : !stream.resource<*>, !stream.resource<*>),
                 ^bb2(%fill0, %bb1_1_new : !stream.resource<*>, !stream.resource<*>)
^bb2(%bb2_0: !stream.resource<*>, %bb2_1: !stream.resource<*>):
  util.return %bb2_0, %bb2_1 : !stream.resource<*>, !stream.resource<*>
}

// -----

// Tests that a resource stored into more than one mutable global is copied for
// each store: mutable globals are updated in place, so each must own its
// storage. Stores of a single-use value and stores into immutable globals are
// left alone.

util.global private mutable @mutableA : !stream.resource<variable>
util.global private mutable @mutableB : !stream.resource<variable>
util.global private mutable @mutableC : !stream.resource<variable>
util.global private @immutable : !stream.resource<variable>

// CHECK-LABEL: @storeSharedValueToGlobals
util.func public @storeSharedValueToGlobals(%size: index) {
  %c0_i32 = arith.constant 0 : i32
  // CHECK: %[[SHARED:.+]] = stream.async.splat %c0_i32
  %shared = stream.async.splat %c0_i32 : i32 -> !stream.resource<variable>{%size}
  // CHECK: %[[CLONE_A:.+]] = stream.async.clone %[[SHARED]]
  // CHECK: util.global.store %[[CLONE_A]], @mutableA
  util.global.store %shared, @mutableA : !stream.resource<variable>
  // CHECK: %[[CLONE_B:.+]] = stream.async.clone %[[SHARED]]
  // CHECK: util.global.store %[[CLONE_B]], @mutableB
  util.global.store %shared, @mutableB : !stream.resource<variable>
  // CHECK-NOT: stream.async.clone
  // CHECK: util.global.store %[[SHARED]], @immutable
  util.global.store %shared, @immutable : !stream.resource<variable>
  // CHECK: %[[UNIQUE:.+]] = stream.async.splat %c0_i32
  %unique = stream.async.splat %c0_i32 : i32 -> !stream.resource<variable>{%size}
  // CHECK-NOT: stream.async.clone
  // CHECK: util.global.store %[[UNIQUE]], @mutableC
  util.global.store %unique, @mutableC : !stream.resource<variable>
  util.return
}

// -----

// Tests that a resource imported without `consume` is copied before it is
// stored into a mutable global: the global is updated in place on later calls,
// so it must not keep referencing caller-owned storage.

util.global private mutable @borrowedState : !stream.resource<variable>

// CHECK-LABEL: @storeBorrowedImportToMutableGlobal
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer)
util.func public @storeBorrowedImportToMutableGlobal(%view: !util.buffer) {
  %size = stream.tensor.sizeof tensor<256xf32> : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[IMPORT]]
  %cast = stream.async.cast %import : !stream.resource<external>{%size} -> !stream.resource<variable>{%size}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[CAST]]
  // CHECK: util.global.store %[[CLONE]], @borrowedState
  util.global.store %cast, @borrowedState : !stream.resource<variable>
  util.return
}

// -----

// Tests that a mutated resource imported without `consume` is cloned. The
// import borrows caller-owned storage that the caller may still read after the
// call, so a single use in this function does not make in-place mutation safe.

// CHECK-LABEL: @borrowedImportNeedsCopy
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer)
util.func public @borrowedImportNeedsCopy(%view: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[IMPORT]]
  %cast = stream.async.cast %import : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[CAST]]
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %fill = stream.async.fill %c123_i32, %cast[%c0 to %c64 for %c64] : i32 -> %cast as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %fill : !stream.resource<*>
}

// -----

// Tests that a mutated resource imported without `consume` is cloned when the
// import is awaited first (as with an async wait fence). The await yields the
// same caller-owned storage.

// CHECK-LABEL: @borrowedAwaitedImportNeedsCopy
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer, %[[TIMEPOINT:.+]]: !stream.timepoint)
util.func public @borrowedAwaitedImportNeedsCopy(%view: !util.buffer, %timepoint: !stream.timepoint) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[AWAIT:.+]] = stream.timepoint.await %[[TIMEPOINT]] => %[[IMPORT]]
  %await = stream.timepoint.await %timepoint => %import : !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[AWAIT]]
  %cast = stream.async.cast %await : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[CAST]]
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %fill = stream.async.fill %c123_i32, %cast[%c0 to %c64 for %c64] : i32 -> %cast as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %fill : !stream.resource<*>
}

// -----

// Tests that a mutated resource imported without `consume` is cloned when only
// a subview of the import is used (as with an import at a byte offset). The
// subview aliases the same caller-owned storage.

// CHECK-LABEL: @borrowedSubviewImportNeedsCopy
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer)
util.func public @borrowedSubviewImportNeedsCopy(%view: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  %total_size = arith.addi %size, %c128 : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%total_size}
  // CHECK: %[[SUBVIEW:.+]] = stream.resource.subview %[[IMPORT]][%c128]
  %subview = stream.resource.subview %import[%c128] : !stream.resource<external>{%total_size} -> !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[SUBVIEW]]
  %cast = stream.async.cast %subview : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[CAST]]
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %fill = stream.async.fill %c123_i32, %cast[%c0 to %c64 for %c64] : i32 -> %cast as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %fill : !stream.resource<*>
}

// -----

// Tests that a mutated resource imported without `consume` is cloned when it
// passes through an affinity barrier. The barrier yields the same caller-owned
// storage.

// CHECK-LABEL: @borrowedAsyncBarrierImportNeedsCopy
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer)
util.func public @borrowedAsyncBarrierImportNeedsCopy(%view: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[IMPORT]]
  %cast = stream.async.cast %import : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[BARRIER:.+]] = stream.async.barrier %[[CAST]]
  %barrier = stream.async.barrier %cast : !stream.resource<*>{%size}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[BARRIER]]
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %fill = stream.async.fill %c123_i32, %barrier[%c0 to %c64 for %c64] : i32 -> %barrier as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %fill : !stream.resource<*>
}

// -----

// Tests that a mutated resource imported without `consume` is cloned when it
// passes through a timepoint barrier. The resource result (not the timepoint
// result) is tied to the caller-owned storage.

// CHECK-LABEL: @borrowedTimepointBarrierImportNeedsCopy
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer)
util.func public @borrowedTimepointBarrierImportNeedsCopy(%view: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[IMPORT]]
  %cast = stream.async.cast %import : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[BARRIER:[^,]+]], %{{.+}} = stream.timepoint.barrier %[[CAST]]
  %barrier, %barrier_timepoint = stream.timepoint.barrier %cast : !stream.resource<*>{%size} => !stream.timepoint
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[BARRIER]]
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %fill = stream.async.fill %c123_i32, %barrier[%c0 to %c64 for %c64] : i32 -> %barrier as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %fill : !stream.resource<*>
}

// -----

// Tests that a mutated resource imported without `consume` is cloned when it
// passes through a transients annotation. The result is tied to the annotated
// resource (caller-owned storage), not to the transient storage operand.

// CHECK-LABEL: @borrowedTransientsImportNeedsCopy
//  CHECK-SAME: (%[[VIEW:.+]]: !util.buffer, %[[STORAGE:.+]]: !stream.resource<transient>, %[[STORAGE_SIZE:.+]]: index)
util.func public @borrowedTransientsImportNeedsCopy(%view: !util.buffer, %storage: !stream.resource<transient>, %storage_size: index) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  // CHECK: %[[IMPORT:.+]] = stream.tensor.import %[[VIEW]]
  %import = stream.tensor.import %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[IMPORT]]
  %cast = stream.async.cast %import : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK: %[[TRANSIENTS:[^,]+]], %{{.+}} = stream.resource.transients %[[CAST]]
  %transients, %transients_timepoint = stream.resource.transients %cast : !stream.resource<*>{%size}
      from %storage : !stream.resource<transient>{%storage_size}
      => !stream.timepoint
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[TRANSIENTS]]
  // CHECK: %[[FILL:.+]] = stream.async.fill %c123_i32, %[[CLONE]]{{.+}} -> %[[CLONE]]
  %fill = stream.async.fill %c123_i32, %transients[%c0 to %c64 for %c64] : i32 -> %transients as !stream.resource<*>{%size}
  // CHECK: util.return %[[FILL]]
  util.return %fill : !stream.resource<*>
}

// -----

// Tests that a resource imported with `consume` is mutated in place: ownership
// was transferred to the program, so no copy is needed for a single use.

// CHECK-LABEL: @consumedImportNoCopy
util.func public @consumedImportNoCopy(%view: !util.buffer) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c123_i32 = arith.constant 123 : i32
  %size = stream.tensor.sizeof tensor<256xf32> : index
  %import = stream.tensor.import consume %view : !util.buffer -> tensor<256xf32> in !stream.resource<external>{%size}
  // CHECK: %[[CAST:.+]] = stream.async.cast
  %cast = stream.async.cast %import : !stream.resource<external>{%size} -> !stream.resource<*>{%size}
  // CHECK-NOT: stream.async.clone
  // CHECK: stream.async.fill %c123_i32, %[[CAST]]{{.+}} -> %[[CAST]]
  %fill = stream.async.fill %c123_i32, %cast[%c0 to %c64 for %c64] : i32 -> %cast as !stream.resource<*>{%size}
  util.return %fill : !stream.resource<*>
}
