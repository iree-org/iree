// RUN: iree-opt --split-input-file %s | iree-opt --split-input-file | FileCheck %s

// CHECK-LABEL: @timepoint_round_trip
// CHECK-SAME: (%[[FENCE:.+]]: !hal.fence)
util.func public @timepoint_round_trip(%fence: !hal.fence) -> !hal.fence {
  // CHECK: %[[TIMEPOINT:.+]] = flow.timepoint.import %[[FENCE]] : (!hal.fence) => !flow.timepoint
  %timepoint = flow.timepoint.import %fence : (!hal.fence) => !flow.timepoint
  // CHECK: %[[OUT:.+]] = flow.timepoint.export %[[TIMEPOINT]] => (!hal.fence)
  %out = flow.timepoint.export %timepoint => (!hal.fence)
  // CHECK: util.return %[[OUT]]
  util.return %out : !hal.fence
}
