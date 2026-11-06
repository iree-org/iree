// RUN: iree-opt --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=32 cooperative-channel-split=true},canonicalize)' %s | FileCheck %s
// RUN: iree-opt --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=32},canonicalize)' %s | FileCheck %s --check-prefix=LEGACY
// RUN: iree-opt --iree-hal-cooperative-channel-split --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=32 cooperative-channel-split=false},canonicalize)' %s | FileCheck %s --check-prefix=LEGACY


// The cooperative profile splits through the yieldable import, which the VM
// calls with vm.call.yieldable.

// CHECK: vm.import private @hal.channel.split.yieldable(%channel : !vm.ref<!hal.channel>, %color : i32, %key : i32, %flags : i64) -> !vm.ref<!hal.channel> attributes {vm.yield, minimum_version = 8 : i32}
// LEGACY-LABEL: @channel_split
// LEGACY: vm.call @hal.channel.split(
// LEGACY-NOT: vm.call @hal.channel.split.yieldable(
// CHECK-LABEL: @channel_split
//  CHECK-SAME: (%[[BASE_CHANNEL:.+]]: !vm.ref<!hal.channel>, %[[COLOR:.+]]: i32, %[[KEY:.+]]: i32)
util.func public @channel_split(%base_channel: !hal.channel, %color: i32, %key: i32) -> !hal.channel {
  // CHECK: %[[FLAGS:.+]] = vm.const.i64.zero
  // CHECK: vm.call @hal.channel.split.yieldable(%[[BASE_CHANNEL]], %[[COLOR]], %[[KEY]], %[[FLAGS]])
  %split_channel = hal.channel.split<%base_channel : !hal.channel>
                               color(%color)
                                 key(%key)
                               flags("None") : !hal.channel
  util.return %split_channel : !hal.channel
}
