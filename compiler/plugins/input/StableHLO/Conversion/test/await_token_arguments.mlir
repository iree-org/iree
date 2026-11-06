// RUN: iree-opt --split-input-file --iree-stablehlo-to-iree-input %s | FileCheck %s

// Without a token argument there is nothing to wait on.
// CHECK-LABEL: func.func @no_token_arguments
// CHECK-NOT: hal.fence
// CHECK-NOT: util.status.check_ok
func.func @no_token_arguments(%x: tensor<2x3xf32>) -> tensor<2x3xf32> attributes {iree.stablehlo.await_token_arguments = array<i64>} {
  return %x : tensor<2x3xf32>
}

// -----

// One token argument is awaited directly.
// CHECK-LABEL: func.func @one_token
// CHECK-SAME: (%[[FENCE:.+]]: !hal.fence,
// CHECK-NOT: hal.fence.join
// CHECK: %[[STATUS:.+]] = hal.fence.await until([%[[FENCE]]])
// CHECK: util.status.check_ok %[[STATUS]], "failed to wait on token arguments"
func.func @one_token(%token: !stablehlo.token, %x: tensor<2x3xf32>) -> tensor<2x3xf32> attributes {iree.stablehlo.await_token_arguments = array<i64: 0>} {
  return %x : tensor<2x3xf32>
}

// -----

// Several token arguments are joined and awaited once.
// CHECK-LABEL: func.func @two_tokens
// CHECK-SAME: (%[[A:.+]]: !hal.fence, %{{.+}}: tensor<2x3xf32>, %[[B:.+]]: !hal.fence)
// CHECK: %[[JOINED:.+]] = hal.fence.join at([%[[A]], %[[B]]])
// CHECK: %[[STATUS:.+]] = hal.fence.await until([%[[JOINED]]])
// CHECK: util.status.check_ok %[[STATUS]], "failed to wait on token arguments"
func.func @two_tokens(%a: !stablehlo.token, %x: tensor<2x3xf32>, %b: !stablehlo.token) -> tensor<2x3xf32> attributes {iree.stablehlo.await_token_arguments = array<i64: 0, 2>} {
  return %x : tensor<2x3xf32>
}

// -----

// A fence used as data is not a token dependency of the invocation.
// CHECK-LABEL: func.func @fence_data
// CHECK-SAME: (%[[TOKEN:.+]]: !hal.fence, %[[DATA:.+]]: !hal.fence)
// CHECK-NOT: hal.fence.join
// CHECK: hal.fence.await until([%[[TOKEN]]])
// CHECK: return %[[DATA]] : !hal.fence
func.func @fence_data(%token: !stablehlo.token, %data: !hal.fence)
    -> !hal.fence attributes {
      iree.stablehlo.await_token_arguments = array<i64: 0>} {
  return %data : !hal.fence
}
