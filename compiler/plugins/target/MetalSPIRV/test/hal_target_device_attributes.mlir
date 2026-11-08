// Metal devices own the host-visible staging for transfers with local devices.
// RUN: iree-compile --compile-to=preprocessing --iree-hal-target-device=metal %s \
// RUN: | FileCheck %s
//
// CHECK: #hal.device.target<"metal", {stream.stages_host_transfers}

module {
  util.func public @foo(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    util.return %arg0 : tensor<2x3xf32>
  }
}
