// RUN: iree-opt --split-input-file --iree-stream-elide-async-copies %s | FileCheck %s

// An unannotated cross-device transfer follows the existing elision path.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_a = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @elide_unannotated_unified_transfer
// CHECK-SAME: (%[[RESOURCE:.+]]: !stream.resource<*>)
util.func public @elide_unannotated_unified_transfer(%resource: !stream.resource<*>) -> !stream.resource<*> {
  %size = arith.constant 4 : index
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %resource : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%size}
  // CHECK: util.return %[[RESOURCE]]
  util.return %transfer : !stream.resource<*>
}

} // module

// -----

// An explicit copy with a real consumer on another device follows the existing
// elision path: the consumer is rewired to the producer's resource.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true})
  ]>
} {

stream.executable private @ex_cross_device_copy {
  stream.executable.export public @produce workgroups() -> (index, index, index) {
    %c1 = arith.constant 1 : index
    stream.return %c1, %c1, %c1 : index, index, index
  }
  stream.executable.export public @consume workgroups() -> (index, index, index) {
    %c1 = arith.constant 1 : index
    stream.return %c1, %c1, %c1 : index, index, index
  }
}

// CHECK-LABEL: @elide_explicit_copy_with_b_consumer
util.func public @elide_explicit_copy_with_b_consumer() -> !stream.resource<transient> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  // CHECK: %[[PRODUCED:.+]] = stream.async.dispatch on(#hal.device.promise<@dev_a>) @ex_cross_device_copy::@produce
  %produced = stream.async.dispatch on(#hal.device.promise<@dev_a>)
      @ex_cross_device_copy::@produce() : () -> !stream.resource<transient>{%c4}
  // CHECK-NOT: stream.async.transfer
  %transferred = stream.async.transfer %produced : !stream.resource<transient>{%c4}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<transient>{%c4} storage = copy
  // CHECK: %[[CONSUMED:.+]] = stream.async.dispatch on(#hal.device.promise<@dev_b>) @ex_cross_device_copy::@consume(%[[PRODUCED]][
  %consumed = stream.async.dispatch on(#hal.device.promise<@dev_b>)
      @ex_cross_device_copy::@consume(%transferred[%c0 to %c4 for %c4])
      : (!stream.resource<transient>{%c4}) -> !stream.resource<transient>{%c4}
  // CHECK: util.return %[[CONSUMED]]
  util.return %consumed : !stream.resource<transient>
}

// CHECK-LABEL: @preserve_explicit_reuse_with_b_consumer
util.func public @preserve_explicit_reuse_with_b_consumer() -> !stream.resource<transient> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %produced = stream.async.dispatch on(#hal.device.promise<@dev_a>)
      @ex_cross_device_copy::@produce() : () -> !stream.resource<transient>{%c4}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer
  // CHECK-SAME: from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>)
  // CHECK-SAME: storage = reuse
  %transferred = stream.async.transfer %produced : !stream.resource<transient>{%c4}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<transient>{%c4} storage = reuse
  // CHECK: stream.async.dispatch on(#hal.device.promise<@dev_b>) @ex_cross_device_copy::@consume(%[[TRANSFER]][
  %consumed = stream.async.dispatch on(#hal.device.promise<@dev_b>)
      @ex_cross_device_copy::@consume(%transferred[%c0 to %c4 for %c4])
      : (!stream.resource<transient>{%c4}) -> !stream.resource<transient>{%c4}
  util.return %consumed : !stream.resource<transient>
}

} // module

// -----

// Transparent access retains the existing elision behavior for omitted storage.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {transparent_access = true})
  ]>
} {

// CHECK-LABEL: @elide_transparent_access_transfer
// CHECK-SAME: (%[[RESOURCE:.+]]: !stream.resource<*>)
util.func public @elide_transparent_access_transfer(%resource: !stream.resource<*>) -> !stream.resource<*> {
  %size = arith.constant 4 : index
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %resource : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%size}
  // CHECK: util.return %[[RESOURCE]]
  util.return %transfer : !stream.resource<*>
}

} // module

// -----

// An inferred source affinity also permits the existing topology elision.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_a = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @elide_implicit_source_transfer
// CHECK-SAME: (%{{.+}}: !util.buffer)
util.func public @elide_implicit_source_transfer(%buffer_view: !util.buffer) -> !stream.resource<external> {
  %size = arith.constant 4 : index
  // CHECK: %[[IMPORTED:.+]] = stream.tensor.import
  %imported = stream.tensor.import on(#hal.device.promise<@dev_a>) %buffer_view : !util.buffer -> tensor<1xi32> in !stream.resource<external>{%size}
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %imported : !stream.resource<external>{%size} ->
      to(#hal.device.promise<@dev_b>) !stream.resource<external>{%size}
  // CHECK: util.return %[[IMPORTED]]
  util.return %transfer : !stream.resource<external>
}

} // module

// -----

// Under the same topology, omitted storage and explicit copy elide; explicit
// reuse keeps the transfer that carries the required device handoff.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @elide_omitted_storage_transfer
// CHECK-SAME: (%[[RESOURCE:[^:]+]]: !stream.resource<*>)
util.func public @elide_omitted_storage_transfer(%resource: !stream.resource<*>) -> !stream.resource<*> {
  %size = arith.constant 4 : index
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %resource : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%size}
  // CHECK: util.return %[[RESOURCE]]
  util.return %transfer : !stream.resource<*>
}

// CHECK-LABEL: @elide_explicit_copy_transfer
// CHECK-SAME: (%[[RESOURCE:[^:]+]]: !stream.resource<*>)
util.func public @elide_explicit_copy_transfer(%resource: !stream.resource<*>) -> !stream.resource<*> {
  %size = arith.constant 4 : index
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %resource : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%size} storage = copy
  // CHECK: util.return %[[RESOURCE]]
  util.return %transfer : !stream.resource<*>
}

// CHECK-LABEL: @preserve_explicit_reuse_transfer
util.func public @preserve_explicit_reuse_transfer(%resource: !stream.resource<*>) -> !stream.resource<*> {
  %size = arith.constant 4 : index
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer
  // CHECK-SAME: from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>)
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %resource : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%size} storage = reuse
  // CHECK: util.return %[[TRANSFER]]
  util.return %transfer : !stream.resource<*>
}

} // module

// -----

// Explicit copy and the default copy policy retain same-device elision.

// CHECK-LABEL: @elide_same_device_copy_policies
// CHECK-SAME: (%[[SOURCE:[^:]+]]: !stream.resource<*>)
util.func public @elide_same_device_copy_policies(%source: !stream.resource<*>) -> (!stream.resource<*>, !stream.resource<*>) {
  %size = arith.constant 4 : index
  // CHECK-NOT: stream.async.transfer
  %default = stream.async.transfer %source : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_a>) !stream.resource<*>{%size}
  %copy = stream.async.transfer %source : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_a>) !stream.resource<*>{%size} storage = copy
  // CHECK: util.return %[[SOURCE]], %[[SOURCE]]
  util.return %default, %copy : !stream.resource<*>, !stream.resource<*>
}

// -----

// A retained reusable transfer has a separate SSA result but may share source
// storage. The clone protects the original from the partial write.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @clone_after_unannotated_transfer
// CHECK-SAME: (%[[SOURCE:[^:]+]]: !stream.resource<*>)
util.func public @clone_after_unannotated_transfer(%source: !stream.resource<*>) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %value = arith.constant 123 : i32
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c4}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c4}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %transfer : !stream.resource<*>{%c4} -> !stream.resource<*>{%c4}
  // CHECK: stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %value, %clone[%c0 to %c2 for %c2] : i32 -> %clone as !stream.resource<*>{%c4}
  // CHECK: util.return %[[SOURCE]], %{{.+}}
  util.return %source, %changed : !stream.resource<*>, !stream.resource<*>
}

// CHECK-LABEL: @clone_after_explicit_reuse
util.func public @clone_after_explicit_reuse(%source: !stream.resource<*>) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %value = arith.constant 123 : i32
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c4}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c4} storage = reuse
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[TRANSFER]]
  %clone = stream.async.clone %transfer : !stream.resource<*>{%c4} -> !stream.resource<*>{%c4}
  // CHECK: stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %value, %clone[%c0 to %c2 for %c2] : i32 -> %clone as !stream.resource<*>{%c4}
  util.return %source, %changed : !stream.resource<*>, !stream.resource<*>
}

// CHECK-LABEL: @clone_after_tied_cast
util.func public @clone_after_tied_cast(%source: !stream.resource<*>) -> (!stream.resource<*>, !stream.resource<external>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %value = arith.constant 123 : i32
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c4}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c4} storage = reuse
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[TRANSFER]]
  %cast = stream.async.cast %transfer : !stream.resource<*>{%c4} -> !stream.resource<external>{%c4}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[CAST]]
  %clone = stream.async.clone %cast : !stream.resource<external>{%c4} -> !stream.resource<external>{%c4}
  // CHECK: stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %value, %clone[%c0 to %c2 for %c2] : i32 -> %clone as !stream.resource<external>{%c4}
  util.return %source, %changed : !stream.resource<*>, !stream.resource<external>
}

util.func private @forward_reused_resource(%resource: !stream.resource<*>) -> !stream.resource<*> {
  util.return %resource : !stream.resource<*>
}

// CHECK-LABEL: @clone_after_private_forwarding
util.func public @clone_after_private_forwarding(%source: !stream.resource<*>) -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %value = arith.constant 123 : i32
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c4}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c4} storage = reuse
  // CHECK: %[[FORWARDED:.+]] = util.call @forward_reused_resource(%[[TRANSFER]])
  %forwarded = util.call @forward_reused_resource(%transfer) : (!stream.resource<*>) -> !stream.resource<*>
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[FORWARDED]]
  %clone = stream.async.clone %forwarded : !stream.resource<*>{%c4} -> !stream.resource<*>{%c4}
  // CHECK: stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %value, %clone[%c0 to %c2 for %c2] : i32 -> %clone as !stream.resource<*>{%c4}
  util.return %source, %changed : !stream.resource<*>, !stream.resource<*>
}

// Starting with [1, 2], the changed source must be [1, 7] while the reusable
// transfer result remains [1, 2]. The clone protects that snapshot even though
// the transfer is a sibling use, rather than a definition, of the clone source.
// TODO(#25304): Add an end-to-end value test for both returned resources once
// allocation reuse and copy-on-write materialization honor storage = reuse.
// CHECK-LABEL: @clone_before_source_mutation_with_live_reuse
util.func public @clone_before_source_mutation_with_live_reuse() -> (!stream.resource<*>, !stream.resource<*>) {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %seven = arith.constant 7 : i32
  %initial = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  // CHECK: %[[SOURCE:.+]] = stream.async.fill
  %source = stream.async.fill %two, %initial[%c4 to %c8 for %c4] : i32 -> %initial as !stream.resource<*>{%c8}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SOURCE]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c8} storage = reuse
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: %[[CHANGED:.+]] = stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %seven, %clone[%c4 to %c8 for %c4] : i32 -> %clone as !stream.resource<*>{%c8}
  // CHECK: util.return %[[CHANGED]], %[[TRANSFER]]
  util.return %changed, %transfer : !stream.resource<*>, !stream.resource<*>
}

// A tied cast on the transfer path still exposes the original storage.
// CHECK-LABEL: @clone_before_source_mutation_with_tied_cast
util.func public @clone_before_source_mutation_with_tied_cast() -> (!stream.resource<*>, !stream.resource<external>) {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  %seven = arith.constant 7 : i32
  // CHECK: %[[SOURCE:.+]] = stream.async.splat
  %source = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  // CHECK: %[[CAST:.+]] = stream.async.cast %[[SOURCE]]
  %cast = stream.async.cast %source : !stream.resource<*>{%c8} -> !stream.resource<external>{%c8}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[CAST]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %cast : !stream.resource<external>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<external>{%c8} storage = reuse
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: %[[CHANGED:.+]] = stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %seven, %clone[%c4 to %c8 for %c4] : i32 -> %clone as !stream.resource<*>{%c8}
  // CHECK: util.return %[[CHANGED]], %[[TRANSFER]]
  util.return %changed, %transfer : !stream.resource<*>, !stream.resource<external>
}

// A private call can forward the same storage to the reusable transfer.
// CHECK-LABEL: @clone_before_source_mutation_with_forwarding
util.func public @clone_before_source_mutation_with_forwarding() -> (!stream.resource<*>, !stream.resource<*>) {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  %seven = arith.constant 7 : i32
  // CHECK: %[[SOURCE:.+]] = stream.async.splat
  %source = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  // CHECK: %[[FORWARDED:.+]] = util.call @forward_reused_resource(%[[SOURCE]])
  %forwarded = util.call @forward_reused_resource(%source) : (!stream.resource<*>) -> !stream.resource<*>
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[FORWARDED]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %forwarded : !stream.resource<*>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c8} storage = reuse
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: %[[CHANGED:.+]] = stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %seven, %clone[%c4 to %c8 for %c4] : i32 -> %clone as !stream.resource<*>{%c8}
  // CHECK: util.return %[[CHANGED]], %[[TRANSFER]]
  util.return %changed, %transfer : !stream.resource<*>, !stream.resource<*>
}

} // module

// -----

// A clone read only after a sibling reuse result is mutated still protects the
// snapshot taken before that mutation.

module {

// CHECK-LABEL: @preserve_read_only_clone_before_reuse_mutation
util.func public @preserve_read_only_clone_before_reuse_mutation() -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  %seven = arith.constant 7 : i32
  // CHECK: %[[SOURCE:.+]] = stream.async.splat
  %source = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SOURCE]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c8} storage = reuse
  // CHECK: %[[CHANGED:.+]] = stream.async.fill {{.*}}, %[[TRANSFER]]
  %changed = stream.async.fill %seven, %transfer[%c4 to %c8 for %c4] : i32 -> %transfer as !stream.resource<*>{%c8}
  %output_storage = stream.async.alloca : !stream.resource<*>{%c8}
  // CHECK: stream.async.copy %[[CLONE]]
  %output = stream.async.copy %clone[%c0 to %c8], %output_storage[%c0 to %c8], %c8
      : !stream.resource<*>{%c8} -> %output_storage as !stream.resource<*>{%c8}
  // CHECK: util.return %{{.+}}, %[[CHANGED]]
  util.return %output, %changed : !stream.resource<*>, !stream.resource<*>
}

} // module

// -----

// When both branches only read, the clone can still be elided despite the
// explicit reuse transfer.

module {

// CHECK-LABEL: @elide_read_only_clone_with_read_only_reuse
util.func public @elide_read_only_clone_with_read_only_reuse() -> (!stream.resource<*>, !stream.resource<*>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  // CHECK: %[[SOURCE:.+]] = stream.async.splat
  %source = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  // CHECK-NOT: stream.async.clone
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SOURCE]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c8} storage = reuse
  %first_storage = stream.async.alloca : !stream.resource<*>{%c8}
  // CHECK: stream.async.copy %[[SOURCE]]
  %first = stream.async.copy %clone[%c0 to %c8], %first_storage[%c0 to %c8], %c8
      : !stream.resource<*>{%c8} -> %first_storage as !stream.resource<*>{%c8}
  %second_storage = stream.async.alloca : !stream.resource<*>{%c8}
  // CHECK: stream.async.copy %[[TRANSFER]]
  %second = stream.async.copy %transfer[%c0 to %c8], %second_storage[%c0 to %c8], %c8
      : !stream.resource<*>{%c8} -> %second_storage as !stream.resource<*>{%c8}
  util.return %first, %second : !stream.resource<*>, !stream.resource<*>
}

} // module

// -----

// The forward walk from the queried value must include a block argument.

module {

// CHECK-LABEL: @preserve_clone_of_forwarded_block_argument
util.func private @preserve_clone_of_forwarded_block_argument(%source: !stream.resource<*>) -> (!stream.resource<*>, !stream.resource<*>) {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %seven = arith.constant 7 : i32
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[SOURCE:[^ :]+]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %source : !stream.resource<*>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c8} storage = reuse
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: %[[CHANGED:.+]] = stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %seven, %clone[%c4 to %c8 for %c4] : i32 -> %clone as !stream.resource<*>{%c8}
  // CHECK: util.return %[[CHANGED]], %[[TRANSFER]]
  util.return %changed, %transfer : !stream.resource<*>, !stream.resource<*>
}

util.func public @call_with_forwarded_block_argument() -> (!stream.resource<*>, !stream.resource<*>) {
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  %source = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  %changed, %transfer = util.call @preserve_clone_of_forwarded_block_argument(%source)
      : (!stream.resource<*>) -> (!stream.resource<*>, !stream.resource<*>)
  util.return %changed, %transfer : !stream.resource<*>, !stream.resource<*>
}

} // module

// -----

// The opaque call prevents a complete forward walk to the reuse transfer.
// Keep the clone because its storage relationship to the transfer is unknown.

module {

util.func private @opaque_forward(%resource: !stream.resource<*>) -> !stream.resource<*>

// CHECK-LABEL: @preserve_clone_with_incomplete_reuse_path
util.func public @preserve_clone_with_incomplete_reuse_path() -> (!stream.resource<*>, !stream.resource<*>) {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1 : i32
  %seven = arith.constant 7 : i32
  // CHECK: %[[SOURCE:.+]] = stream.async.splat
  %source = stream.async.splat %one : i32 -> !stream.resource<*>{%c8}
  // CHECK: %[[FORWARDED:.+]] = util.call @opaque_forward(%[[SOURCE]])
  %forwarded = util.call @opaque_forward(%source) : (!stream.resource<*>) -> !stream.resource<*>
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[FORWARDED]]
  // CHECK-SAME: storage = reuse
  %transfer = stream.async.transfer %forwarded : !stream.resource<*>{%c8}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c8} storage = reuse
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[SOURCE]]
  %clone = stream.async.clone %source : !stream.resource<*>{%c8} -> !stream.resource<*>{%c8}
  // CHECK: stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %seven, %clone[%c4 to %c8 for %c4] : i32 -> %clone as !stream.resource<*>{%c8}
  // CHECK: util.return %{{.+}}, %[[TRANSFER]]
  util.return %changed, %transfer : !stream.resource<*>, !stream.resource<*>
}

} // module

// -----

// A public argument has unknown defining provenance after private forwarding.
// The incomplete walk must conservatively keep a mutating clone.

util.func private @forward_unknown_resource(%resource: !stream.resource<*>) -> !stream.resource<*> {
  util.return %resource : !stream.resource<*>
}

// CHECK-LABEL: @clone_after_incomplete_provenance
util.func public @clone_after_incomplete_provenance(%source: !stream.resource<*>) -> !stream.resource<*> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %value = arith.constant 123 : i32
  // CHECK: %[[FORWARDED:.+]] = util.call @forward_unknown_resource
  %forwarded = util.call @forward_unknown_resource(%source) : (!stream.resource<*>) -> !stream.resource<*>
  // CHECK: %[[CLONE:.+]] = stream.async.clone %[[FORWARDED]]
  %clone = stream.async.clone %forwarded : !stream.resource<*>{%c4} -> !stream.resource<*>{%c4}
  // CHECK: stream.async.fill {{.*}}, %[[CLONE]]
  %changed = stream.async.fill %value, %clone[%c0 to %c2 for %c2] : i32 -> %clone as !stream.resource<*>{%c4}
  util.return %changed : !stream.resource<*>
}

// -----

// Tests that transfers between non-unified links are not elided.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_c = {})
  ]>
} {

// CHECK-LABEL: @preserve_non_unified_transfer
// CHECK-SAME: (%[[RESOURCE:.+]]: !stream.resource<*>)
util.func public @preserve_non_unified_transfer(%resource: !stream.resource<*>) -> !stream.resource<*> {
  %size = arith.constant 4 : index
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[RESOURCE]]
  %transfer = stream.async.transfer %resource : !stream.resource<*>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_c>) !stream.resource<*>{%size}
  // CHECK: util.return %[[TRANSFER]]
  util.return %transfer : !stream.resource<*>
}

} // module

// -----

// Tests that transfers that change lifetime are not elided even with unified
// memory. Even though @dev_a and @dev_b have unified memory, the lifetime
// change from transient to external requires the transfer to be preserved.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_a = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @preserve_lifetime_changing_transfer
// CHECK-SAME: (%[[RESOURCE:.+]]: !stream.resource<transient>)
util.func public @preserve_lifetime_changing_transfer(%resource: !stream.resource<transient>) -> !stream.resource<external> {
  %size = arith.constant 4 : index
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[RESOURCE]]
  // CHECK-SAME: from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>)
  %transfer = stream.async.transfer %resource : !stream.resource<transient>{%size}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<external>{%size}
  // CHECK: util.return %[[TRANSFER]]
  util.return %transfer : !stream.resource<external>
}

} // module

// -----

// Tests that same-type transfers without topology info are elided
// (same-affinity optimization).

// An inferred source affinity matching the target also permits elision.

// CHECK-LABEL: @inferred_same_affinity_elided
util.func public @inferred_same_affinity_elided(%buffer: !util.buffer) -> !stream.resource<external> {
  %size = arith.constant 4 : index
  // CHECK: %[[IMPORTED:.+]] = stream.tensor.import
  %imported = stream.tensor.import on(#hal.device.promise<@dev_b>) %buffer : !util.buffer -> tensor<1xi32> in !stream.resource<external>{%size}
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %imported : !stream.resource<external>{%size} ->
      to(#hal.device.promise<@dev_b>) !stream.resource<external>{%size}
  // CHECK: util.return %[[IMPORTED]]
  util.return %transfer : !stream.resource<external>
}

// -----

// CHECK-LABEL: @no_topology_same_type_elided
// CHECK-SAME: (%{{.+}}: !util.buffer)
util.func public @no_topology_same_type_elided(%buffer_view: !util.buffer) -> !stream.resource<external> {
  %size = arith.constant 4 : index
  // CHECK: %[[IMPORTED:.+]] = stream.tensor.import
  %imported = stream.tensor.import on(#hal.device.promise<@dev_a>) %buffer_view : !util.buffer -> tensor<1xi32> in !stream.resource<external>{%size}
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %imported : !stream.resource<external>{%size} -> !stream.resource<external>{%size}
  // CHECK: util.return %[[IMPORTED]]
  util.return %transfer : !stream.resource<external>
}

// -----

// Both unified-memory links in an unannotated chain follow copy elision.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_c = {unified_memory = true}),
    (@dev_a -> @dev_c = {})
  ]>
} {

// CHECK-LABEL: @elide_transfer_chain
// CHECK-SAME: (%[[RESOURCE:[^:]+]]: !stream.resource<*>)
util.func public @elide_transfer_chain(%arg0: !stream.resource<*>) -> !stream.resource<*> {
  %c1024 = arith.constant 1024 : index
  // CHECK-NOT: stream.async.transfer
  %transfer_ab = stream.async.transfer %arg0 : !stream.resource<*>{%c1024}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c1024}
  %transfer_bc = stream.async.transfer %transfer_ab : !stream.resource<*>{%c1024}
      from(#hal.device.promise<@dev_b>) -> to(#hal.device.promise<@dev_c>) !stream.resource<*>{%c1024}
  // CHECK: util.return %[[RESOURCE]]
  util.return %transfer_bc : !stream.resource<*>
}

} // module

// -----

// Mixed topology elides the unified link and retains the other transfer.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_c = {})
  ]>
} {

// CHECK-LABEL: @mixed_topology_transfer_chain
// CHECK-SAME: (%[[RESOURCE:[^:]+]]: !stream.resource<*>)
util.func public @mixed_topology_transfer_chain(%arg0: !stream.resource<*>) -> !stream.resource<*> {
  %c1024 = arith.constant 1024 : index
  // CHECK-NOT: storage = reuse
  %transfer_ab = stream.async.transfer %arg0 : !stream.resource<*>{%c1024}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_b>) !stream.resource<*>{%c1024}
  // CHECK: %[[TRANSFER:.+]] = stream.async.transfer %[[RESOURCE]]
  // CHECK-SAME: from(#hal.device.promise<@dev_b>) -> to(#hal.device.promise<@dev_c>)
  %transfer_bc = stream.async.transfer %transfer_ab : !stream.resource<*>{%c1024}
      from(#hal.device.promise<@dev_b>) -> to(#hal.device.promise<@dev_c>) !stream.resource<*>{%c1024}
  // CHECK: util.return %[[TRANSFER]]
  util.return %transfer_bc : !stream.resource<*>
}

} // module

// -----

// Tests same-device transfers with unified topology are elided.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_a = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @elide_same_device_transfer
// CHECK-SAME: (%[[RESOURCE:[^:]+]]: !stream.resource<*>)
util.func public @elide_same_device_transfer(%arg0: !stream.resource<*>) -> !stream.resource<*> {
  %c1024 = arith.constant 1024 : index
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %arg0 : !stream.resource<*>{%c1024}
      from(#hal.device.promise<@dev_a>) -> to(#hal.device.promise<@dev_a>) !stream.resource<*>{%c1024}
  // CHECK: util.return %[[RESOURCE]]
  util.return %transfer : !stream.resource<*>
}

} // module

// -----

// Tests that transfers elide when source affinity must be inferred
// through control flow operations that don't implement AffinityOpInterface.

module @test attributes {
  stream.topology = #hal.device.topology<links = [
    (@dev_a -> @dev_b = {unified_memory = true}),
    (@dev_b -> @dev_a = {unified_memory = true})
  ]>
} {

// CHECK-LABEL: @elide_transfer_through_scf_if
// CHECK-SAME: (%[[COND:.+]]: i1, %{{.+}}: !util.buffer)
util.func public @elide_transfer_through_scf_if(%cond: i1, %buffer: !util.buffer) -> !stream.resource<external> {
  %size = arith.constant 4 : index
  // Import on device A.
  // CHECK: %[[IMPORTED:.+]] = stream.tensor.import
  %imported = stream.tensor.import on(#hal.device.promise<@dev_a>) %buffer : !util.buffer -> tensor<1xi32> in !stream.resource<external>{%size}

  // Pass through scf.if which doesn't implement AffinityOpInterface.
  // The scf.if result's affinity must be inferred by walking to stream.tensor.import.
  // CHECK: %[[RESULT:.+]] = scf.if %[[COND]]
  %result = scf.if %cond -> !stream.resource<external> {
    // CHECK: scf.yield %[[IMPORTED]]
    scf.yield %imported : !stream.resource<external>
  } else {
    // CHECK: scf.yield %[[IMPORTED]]
    scf.yield %imported : !stream.resource<external>
  }

  // Transfer to device B without explicit source affinity.
  // tryInferValueAffinity should walk through the scf.if to find the affinity.
  // CHECK-NOT: stream.async.transfer
  %transfer = stream.async.transfer %result : !stream.resource<external>{%size} ->
      to(#hal.device.promise<@dev_b>) !stream.resource<external>{%size}

  // CHECK: util.return %[[RESULT]]
  util.return %transfer : !stream.resource<external>
}

} // module
