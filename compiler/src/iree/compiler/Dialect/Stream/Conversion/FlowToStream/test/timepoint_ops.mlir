// RUN: iree-opt --split-input-file --iree-stream-conversion %s | FileCheck %s

// CHECK-LABEL: @timepoint_bridges
// CHECK-SAME: (%[[FENCE:.+]]: !hal.fence)
util.func public @timepoint_bridges(%fence: !hal.fence) -> !hal.fence {
  // CHECK: %[[TIMEPOINT:.+]] = stream.timepoint.import %[[FENCE]] : (!hal.fence) => !stream.timepoint
  %timepoint = flow.timepoint.import %fence : (!hal.fence) => !flow.timepoint
  // CHECK: %[[OUT:.+]] = stream.timepoint.export %[[TIMEPOINT]] => (!hal.fence)
  %out = flow.timepoint.export %timepoint => (!hal.fence)
  // CHECK: util.return %[[OUT]]
  util.return %out : !hal.fence
}
