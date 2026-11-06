// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(vm.module(iree-vm-ordinal-allocation),vm.module(iree-convert-vm-to-emitc))" --verify-diagnostics %s

// A synchronous call of the cooperative split would block a rank's thread on
// its peers, so EmitC rejects it.
vm.module @my_module {
  vm.import private @hal.channel.split.yieldable(%channel : !vm.ref<!hal.channel>, %color : i32, %key : i32, %flags : i64) -> !vm.ref<!hal.channel> attributes {vm.yield}
  vm.func @split(%channel : !vm.ref<!hal.channel>, %color : i32, %key : i32) -> !vm.ref<!hal.channel> attributes {vm.yield} {
    %flags = vm.const.i64.zero
    // expected-error@+1 {{the cooperative channel split needs a resumable VM}}
    vm.call.yieldable @hal.channel.split.yieldable(%channel, %color, %key, %flags) : (!vm.ref<!hal.channel>, i32, i32, i64) -> ^resume(!vm.ref<!hal.channel>)
  ^resume(%split : !vm.ref<!hal.channel>):
    vm.return %split : !vm.ref<!hal.channel>
  }
}
