// Calls each asynchronous stablehlo_io import from generated C.
vm.module @async_imports {
  vm.import private @stablehlo_io.outfeed_async(%config : !vm.buffer, %values : !vm.list<?>, %wait : !vm.ref<?>, %signal : !vm.ref<?>)
  vm.import private @stablehlo_io.recv_async(%channel : i64, %type : i64, %wait : !vm.ref<?>, %signal : !vm.ref<?>) -> !vm.list<?>
  vm.import private @stablehlo_io.send_async(%channel : i64, %type : i64, %values : !vm.list<?>, %wait : !vm.ref<?>, %signal : !vm.ref<?>)

  vm.func @outfeed(%config : !vm.buffer, %values : !vm.list<?>, %wait : !vm.ref<?>, %signal : !vm.ref<?>) {
    vm.call @stablehlo_io.outfeed_async(%config, %values, %wait, %signal) : (!vm.buffer, !vm.list<?>, !vm.ref<?>, !vm.ref<?>) -> ()
    vm.return
  }
  vm.export @outfeed

  vm.func @recv(%channel : i64, %type : i64, %wait : !vm.ref<?>, %signal : !vm.ref<?>) -> !vm.list<?> {
    %values = vm.call @stablehlo_io.recv_async(%channel, %type, %wait, %signal) : (i64, i64, !vm.ref<?>, !vm.ref<?>) -> !vm.list<?>
    vm.return %values : !vm.list<?>
  }
  vm.export @recv

  vm.func @send(%channel : i64, %type : i64, %values : !vm.list<?>, %wait : !vm.ref<?>, %signal : !vm.ref<?>) {
    vm.call @stablehlo_io.send_async(%channel, %type, %values, %wait, %signal) : (i64, i64, !vm.list<?>, !vm.ref<?>, !vm.ref<?>) -> ()
    vm.return
  }
  vm.export @send
}
