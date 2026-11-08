// RUN: iree-compile \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=vmvx \
// RUN:   --compile-to=hal %s | FileCheck %s

// A dispatch result passed to a coarse-fences import chains its signal fence
// into the import's wait fence. The output copy carries the import's completion
// to the host wait without an intervening host wait.

func.func private @consume(tensor<4x3xf32>) -> tensor<4x3xf32>
    attributes {iree.abi.model = "coarse-fences", nosideeffects}

// CHECK-LABEL: util.func public @caller
// CHECK:         hal.device.queue.execute{{.*}} signal(%[[READY:[a-z0-9_]+]])
// CHECK-NOT:     hal.fence.await
// CHECK:         util.call @consume(%{{.+}}, %[[READY]], %[[DONE:[a-z0-9_]+]])
// CHECK-NOT:     hal.fence.await
// CHECK:         hal.device.queue.alloca{{.*}} wait(%[[DONE]]) signal(%[[ALLOCATED:[a-z0-9_]+]])
// CHECK-NOT:     hal.fence.await
// CHECK:         hal.device.queue.copy{{.*}} wait(%[[ALLOCATED]]) signal(%[[COPIED:[a-z0-9_]+]])
// CHECK:         hal.fence.await until([%[[COPIED]]])
func.func @caller(%a: tensor<4x3xf32>, %b: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %sum = arith.addf %a, %b : tensor<4x3xf32>
  %r = call @consume(%sum) : (tensor<4x3xf32>) -> tensor<4x3xf32>
  return %r : tensor<4x3xf32>
}
