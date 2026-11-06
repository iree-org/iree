// RUN: iree-opt --split-input-file --verify-diagnostics %s

util.func public @await_without_completion(%target: tensor<2x3xf32>, %source: tensor<2x3xf32>, %channel: !flow.channel, %send: index, %recv: index, %wait: !flow.timepoint) -> tensor<2x3xf32> {
  // expected-error @+1 {{requires an await timepoint exactly when it has a completion timepoint}}
  %0 = flow.collective.send_recv f32, %target, %source, %channel, %send, %recv await(%wait) : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %target as tensor<2x3xf32>
  util.return %0 : tensor<2x3xf32>
}

// -----

util.func public @completion_without_await(%target: tensor<2x3xf32>, %source: tensor<2x3xf32>, %channel: !flow.channel, %send: index, %recv: index) -> (tensor<2x3xf32>, !flow.timepoint) {
  // expected-error @+1 {{requires an await timepoint exactly when it has a completion timepoint}}
  %0, %done = flow.collective.send_recv f32, %target, %source, %channel, %send, %recv : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %target as tensor<2x3xf32>, !flow.timepoint
  util.return %0, %done : tensor<2x3xf32>, !flow.timepoint
}
