// RUN: iree-compile --iree-input-type=stablehlo --compile-to=input %s | FileCheck %s

// A token passes through a private helper and a loop; each transfer waits on the
// previous one and the loop carries the last completion.
// CHECK-LABEL: util.func public @main
// CHECK: %[[NONE:.+]] = util.null : !hal.fence
// CHECK: scf.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[TOKEN:.+]] = %[[NONE]], %[[ACC:.+]] = %{{.+}}) -> (!hal.fence, tensor<2x3xf32>)
// CHECK: %[[SEND_WAIT:.+]] = flow.timepoint.import %[[TOKEN]] : (!hal.fence) => !flow.timepoint
// CHECK: %{{.+}}, %[[SENT:.+]] = flow.collective.send_recv f32, %{{.+}}, %[[ACC]], %{{.+}}, %{{.+}}, %c-1 await(%[[SEND_WAIT]])
// CHECK: %[[SENT_FENCE:.+]] = flow.timepoint.export %[[SENT]] => (!hal.fence)
// CHECK: %[[RECV_WAIT:.+]] = flow.timepoint.import %[[SENT_FENCE]] : (!hal.fence) => !flow.timepoint
// CHECK: %[[VALUE:.+]], %[[RECEIVED:.+]] = flow.collective.send_recv f32, %{{.+}}, %{{.+}}, %{{.+}}, %c-1, %{{.+}} await(%[[RECV_WAIT]])
// CHECK: %[[RECEIVED_FENCE:.+]] = flow.timepoint.export %[[RECEIVED]] => (!hal.fence)
// CHECK: scf.yield %[[RECEIVED_FENCE]], %[[VALUE]] : !hal.fence, tensor<2x3xf32>
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
  func.func private @send_helper(%a: tensor<2x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
  func.func @main(%a: tensor<2x3xf32>, %n: tensor<i32>) -> tensor<2x3xf32> {
    %t0 = stablehlo.create_token : !stablehlo.token
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %w:3 = stablehlo.while(%i = %zero, %t = %t0, %acc = %a) : tensor<i32>, !stablehlo.token, tensor<2x3xf32>
    cond {
      %c = stablehlo.compare LT, %i, %n : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %t1 = func.call @send_helper(%acc, %t) : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
      %r:2 = "stablehlo.recv"(%t1) {
        channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
        is_host_transfer = false,
        source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
      } : (!stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token)
      %next = stablehlo.add %i, %one : tensor<i32>
      stablehlo.return %next, %r#1, %r#0 : tensor<i32>, !stablehlo.token, tensor<2x3xf32>
    }
    return %w#2 : tensor<2x3xf32>
  }
}
