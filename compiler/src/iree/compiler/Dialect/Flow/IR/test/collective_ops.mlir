// RUN: iree-opt --split-input-file %s | iree-opt --split-input-file | FileCheck %s

// CHECK-LABEL: @send_recv
util.func public @send_recv(%target: tensor<2x3xf32>, %source: tensor<2x3xf32>, %channel: !flow.channel, %send: index, %recv: index) -> tensor<2x3xf32> {
  // CHECK: %[[RESULT:.+]] = flow.collective.send_recv f32, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %{{.+}} as tensor<2x3xf32>
  %0 = flow.collective.send_recv f32, %target, %source, %channel, %send, %recv : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %target as tensor<2x3xf32>
  util.return %0 : tensor<2x3xf32>
}

// -----

// A timed transfer waits on a timepoint and reports its completion.
// CHECK-LABEL: @timed_send_recv
util.func public @timed_send_recv(%target: tensor<2x3xf32>, %source: tensor<2x3xf32>, %channel: !flow.channel, %send: index, %recv: index, %wait: !flow.timepoint) -> (tensor<2x3xf32>, !flow.timepoint) {
  // CHECK: %[[RESULT:.+]], %[[DONE:.+]] = flow.collective.send_recv f32, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} await(%{{.+}}) : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %{{.+}} as tensor<2x3xf32>, !flow.timepoint
  %0, %done = flow.collective.send_recv f32, %target, %source, %channel, %send, %recv await(%wait) : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %target as tensor<2x3xf32>, !flow.timepoint
  // CHECK: util.return %[[RESULT]], %[[DONE]]
  util.return %0, %done : tensor<2x3xf32>, !flow.timepoint
}
