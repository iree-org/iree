// RUN: iree-opt --split-input-file --iree-stream-stage-transfers %s | FileCheck %s

// A local CPU device and a device that stages host transfers cannot reach each
// other's memory: data moves through host-visible staging the latter owns, one
// leg on each device.

module {
  util.global private @cpu = #hal.device.target<"local"> : !hal.device
  util.global private @gpu = #hal.device.target<"gpu", {stream.stages_host_transfers}> : !hal.device

  // CHECK-LABEL: util.func public @download
  //  CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<transient>, %[[SIZE:.+]]: index)
  //       CHECK: %[[STAGING:.+]] = stream.async.transfer on(#hal.device.affinity<@gpu>) %[[SOURCE]]
  //  CHECK-SAME:   from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@gpu>) !stream.resource<staging>{%[[SIZE]]}
  //       CHECK: %[[RESULT:.+]] = stream.async.transfer on(#hal.device.affinity<@cpu>) %[[STAGING]]
  //  CHECK-SAME:   from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@cpu>) !stream.resource<external>{%[[SIZE]]}
  //       CHECK: util.return %[[RESULT]]
  util.func public @download(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
    %result = stream.async.transfer %source : !stream.resource<transient>{%size} from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@cpu>) !stream.resource<external>{%size}
    util.return %result : !stream.resource<external>
  }

  // CHECK-LABEL: util.func public @upload
  //  CHECK-SAME: (%[[SOURCE:.+]]: !stream.resource<external>, %[[SIZE:.+]]: index)
  //       CHECK: %[[STAGING:.+]] = stream.async.transfer on(#hal.device.affinity<@cpu>) %[[SOURCE]]
  //  CHECK-SAME:   from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@gpu>) !stream.resource<staging>{%[[SIZE]]}
  //       CHECK: %[[RESULT:.+]] = stream.async.transfer on(#hal.device.affinity<@gpu>) %[[STAGING]]
  //  CHECK-SAME:   from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@gpu>) !stream.resource<transient>{%[[SIZE]]}
  //       CHECK: util.return %[[RESULT]]
  util.func public @upload(%source: !stream.resource<external>, %size: index) -> !stream.resource<transient> {
    %result = stream.async.transfer %source : !stream.resource<external>{%size} from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@gpu>) !stream.resource<transient>{%size}
    util.return %result : !stream.resource<transient>
  }

  // A transfer within one device is not staged.
  // CHECK-LABEL: util.func public @same_device
  //       CHECK: stream.async.transfer
  //   CHECK-NOT: stream.async.transfer
  util.func public @same_device(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
    %result = stream.async.transfer %source : !stream.resource<transient>{%size} from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@gpu>) !stream.resource<external>{%size}
    util.return %result : !stream.resource<external>
  }
}

// -----

// Two local devices share host memory.

module {
  util.global private @cpu = #hal.device.target<"local"> : !hal.device
  util.global private @npu = #hal.device.target<"local"> : !hal.device

  // CHECK-LABEL: util.func public @local_to_local
  //       CHECK: stream.async.transfer %{{.+}} from(#hal.device.affinity<@npu>) -> to(#hal.device.affinity<@cpu>)
  //   CHECK-NOT: stream.async.transfer
  util.func public @local_to_local(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
    %result = stream.async.transfer %source : !stream.resource<transient>{%size} from(#hal.device.affinity<@npu>) -> to(#hal.device.affinity<@cpu>) !stream.resource<external>{%size}
    util.return %result : !stream.resource<external>
  }
}

// -----

// A topology link granting transparent access keeps the direct transfer.

module attributes {stream.topology = #hal.device.topology<links = [
  (@cpu -> @gpu = {transparent_access = true, unified_memory = true}),
  (@gpu -> @cpu = {transparent_access = true, unified_memory = true})
]>} {
  util.global private @cpu = #hal.device.target<"local"> : !hal.device
  util.global private @gpu = #hal.device.target<"gpu", {stream.stages_host_transfers}> : !hal.device

  // CHECK-LABEL: util.func public @transparent
  //       CHECK: stream.async.transfer %{{.+}} from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@cpu>)
  //   CHECK-NOT: stream.async.transfer
  util.func public @transparent(%source: !stream.resource<transient>, %size: index) -> !stream.resource<external> {
    %result = stream.async.transfer %source : !stream.resource<transient>{%size} from(#hal.device.affinity<@gpu>) -> to(#hal.device.affinity<@cpu>) !stream.resource<external>{%size}
    util.return %result : !stream.resource<external>
  }
}

// -----

// A device that does not record host staging, and a device of unknown
// targets, keep the direct transfer.

module {
  util.global private @cpu = #hal.device.target<"local"> : !hal.device
  util.global private @cuda = #hal.device.target<"cuda"> : !hal.device
  util.global private @opaque : !hal.device

  // CHECK-LABEL: util.func public @cuda_upload
  //       CHECK: stream.async.transfer
  //   CHECK-NOT: stream.async.transfer
  util.func public @cuda_upload(%source: !stream.resource<external>, %size: index) -> !stream.resource<transient> {
    %result = stream.async.transfer %source : !stream.resource<external>{%size} from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@cuda>) !stream.resource<transient>{%size}
    util.return %result : !stream.resource<transient>
  }

  // CHECK-LABEL: util.func public @unknown_targets
  //       CHECK: stream.async.transfer
  //   CHECK-NOT: stream.async.transfer
  util.func public @unknown_targets(%source: !stream.resource<external>, %size: index) -> !stream.resource<transient> {
    %result = stream.async.transfer %source : !stream.resource<external>{%size} from(#hal.device.affinity<@cpu>) -> to(#hal.device.affinity<@opaque>) !stream.resource<transient>{%size}
    util.return %result : !stream.resource<transient>
  }
}
