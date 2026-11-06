// RUN: iree-compile --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=vmvx --compile-to=vm %s | \
// RUN:   FileCheck %s --check-prefix=SYNC
// RUN: iree-compile --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=vmvx \
// RUN:   --iree-execution-model=async-external --compile-to=vm %s | \
// RUN:   FileCheck %s --check-prefix=ASYNC
// RUN: iree-compile --iree-input-type=stablehlo \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=vmvx --compile-to=stream %s | \
// RUN:   FileCheck %s --check-prefix=STREAM

// Two independent outfeeds are both submitted before anything waits. The
// synchronous entry awaits their joined completion once; the asynchronous
// entry chains it into the caller's signal fence.

// SYNC-LABEL: vm.func private @two(
// SYNC:         vm.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %{{.+}}, %[[FIRST:.+]]) :
// SYNC-NOT:     @hal.fence.await
// SYNC:         vm.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %{{.+}}, %[[SECOND:.+]]) :
// SYNC-NOT:     @hal.fence.await
// SYNC:         %[[DONE:.+]] = vm.call.variadic @hal.fence.join(%{{.+}}, [%[[FIRST]], %[[SECOND]]])
// SYNC:         @hal.fence.await(%{{.+}}, %{{.+}}, %[[DONE]])

// ASYNC-LABEL: vm.func private @two(
// ASYNC-SAME:    %{{[^:]+}}: !vm.ref<!hal.buffer_view>, %{{[^:]+}}: !vm.ref<!hal.buffer_view>, %[[WAIT:[^:]+]]: !vm.ref<!hal.fence>, %[[SIGNAL:[^:]+]]: !vm.ref<!hal.fence>)
// Borrowed input clones also complete before the provider reads their views.
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         vm.call @hal.device.queue.copy(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[READY0:[^,]+]],
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         vm.call @hal.device.queue.copy(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[READY1:[^,]+]],
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         %[[WAIT0:.+]] = vm.call.variadic @hal.fence.join(%{{.+}}, [%[[WAIT]], %[[READY0]]])
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         vm.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[WAIT0]], %[[FIRST:.+]]) :
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         %[[WAIT1:.+]] = vm.call.variadic @hal.fence.join(%{{.+}}, [%[[WAIT]], %[[READY1]]])
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         vm.call @stablehlo_io.outfeed_async(%{{.+}}, %{{.+}}, %[[WAIT1]], %[[SECOND:.+]]) :
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         %[[DONE:.+]] = vm.call.variadic @hal.fence.join(%{{.+}}, [%[[FIRST]], %[[SECOND]]])
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         vm.call @hal.device.queue.barrier(%{{.+}}, %{{.+}}, %[[DONE]], %[[SIGNAL]], %{{.+}})
// ASYNC-NOT:     @hal.fence.await
// ASYNC:         vm.return
func.func public @two(%x: tensor<2x3xf32>, %y: tensor<4x5xf32>) {
  %t = stablehlo.create_token : !stablehlo.token
  %a = "stablehlo.outfeed"(%x, %t) {outfeed_config = "a"}
      : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
  %b = "stablehlo.outfeed"(%y, %t) {outfeed_config = "b"}
      : (tensor<4x5xf32>, !stablehlo.token) -> !stablehlo.token
  return
}

// A later update of an outfed tensor writes new storage: the imported buffer
// the provider reads is only a copy source.

// STREAM-LABEL: util.func public @update(
// STREAM:         %[[X:.+]] = stream.tensor.import {{.+}} %arg0 : !hal.buffer_view -> tensor<4x5xf32>
// STREAM:         util.call @stablehlo_io.outfeed_async
// STREAM:         %[[NEW:.+]], %{{.+}} = stream.resource.alloca
// STREAM:         stream.cmd.execute {{.+}} with(%[[X]] as %[[SOURCE:[^:]+]]: {{.+}}, %[[NEW]] as %[[TARGET:[^:]+]]:
// STREAM:           stream.cmd.copy %[[SOURCE]][%{{.+}}], %[[TARGET]][%{{.+}}]
// STREAM-NOT:       stream.cmd.copy {{.+}}, %[[SOURCE]][
func.func public @update(%x: tensor<4x5xf32>, %u: tensor<1x5xf32>) -> tensor<4x5xf32> {
  %t = stablehlo.create_token : !stablehlo.token
  %a = "stablehlo.outfeed"(%x, %t) {outfeed_config = "before"}
      : (tensor<4x5xf32>, !stablehlo.token) -> !stablehlo.token
  %i = stablehlo.constant dense<1> : tensor<i32>
  %j = stablehlo.constant dense<0> : tensor<i32>
  %y = stablehlo.dynamic_update_slice %x, %u, %i, %j
      : (tensor<4x5xf32>, tensor<1x5xf32>, tensor<i32>, tensor<i32>) -> tensor<4x5xf32>
  return %y : tensor<4x5xf32>
}
