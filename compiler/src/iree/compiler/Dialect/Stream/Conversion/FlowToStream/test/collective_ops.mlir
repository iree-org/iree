// RUN: iree-opt --split-input-file --iree-stream-conversion %s | FileCheck %s

// CHECK-LABEL: @channel_split
//  CHECK-SAME: (%[[BASE_CHANNEL:.+]]: !stream.channel)
util.func public @channel_split(%base_channel: !flow.channel) -> !flow.channel {
  // CHECK-DAG: %[[COLOR:.+]] = arith.constant 100 : index
  %color = arith.constant 100 : index
  // CHECK-DAG: %[[KEY:.+]] = arith.constant 101 : index
  %key = arith.constant 101 : index
  // CHECK: %[[SPLIT_CHANNEL:.+]] = stream.channel.split %[[BASE_CHANNEL]], %[[COLOR]], %[[KEY]] : !stream.channel -> !stream.channel
  %split_channel = flow.channel.split %base_channel, %color, %key : !flow.channel -> !flow.channel
  // CHECK: util.return %[[SPLIT_CHANNEL]]
  util.return %split_channel : !flow.channel
}

// -----

// CHECK-LABEL: @channel_rank
//  CHECK-SAME: (%[[CHANNEL:.+]]: !stream.channel)
util.func public @channel_rank(%channel: !flow.channel) -> index {
  // CHECK: %[[RANK:.+]] = stream.channel.rank %[[CHANNEL]] : index
  // CHECK: util.return %[[RANK]] : index
  %rank = flow.channel.rank %channel : index
  util.return %rank : index
}

// -----

// CHECK-LABEL: @channel_count
//  CHECK-SAME: (%[[CHANNEL:.+]]: !stream.channel)
util.func public @channel_count(%channel: !flow.channel) -> index {
  // CHECK: %[[COUNT:.+]] = stream.channel.count %[[CHANNEL]] : index
  // CHECK: util.return %[[COUNT]] : index
  %count = flow.channel.count %channel : index
  util.return %count : index
}

// -----

// CHECK-LABEL: @all_reduce_sum
util.func public @all_reduce_sum(%channel: !flow.channel, %arg0: tensor<2304xf32>) -> tensor<2304xf32> {
  // CHECK: stream.tensor.empty : tensor<2304xf32>
  // CHECK: stream.async.collective<all_reduce with sum : f32>
  %0 = flow.tensor.empty : tensor<2304xf32>
  %1 = flow.collective.all_reduce sum, f32, %0, %arg0, %channel : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> tensor<2304xf32>
  util.return %1 : tensor<2304xf32>
}

// -----

// CHECK-LABEL: @all_gather
util.func public @all_gather(%channel: !flow.channel, %arg0: tensor<512xf32>) -> tensor<1024xf32> {
  // CHECK: stream.tensor.empty : tensor<1024xf32>
  // CHECK: stream.async.collective<all_gather : f32>
  %0 = flow.tensor.empty : tensor<1024xf32>
  %1 = flow.collective.all_gather f32, %0, %arg0, %channel : (tensor<1024xf32>, tensor<512xf32>, !flow.channel) -> tensor<1024xf32>
  util.return %1 : tensor<1024xf32>
}

// -----

// The HAL all-gather count is the per-rank send count, not the gathered total.
// CHECK-LABEL: @all_gather_per_rank_count
util.func public @all_gather_per_rank_count(%channel: !flow.channel, %source: tensor<2x5xf32>) -> tensor<4x5xf32> {
  // CHECK-DAG: %[[COUNT:.+]] = arith.constant 10 : index
  // CHECK: stream.async.collective<all_gather : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<4x5xf32>
  %result = flow.collective.all_gather f32, %target, %source, %channel : (tensor<4x5xf32>, tensor<2x5xf32>, !flow.channel) -> tensor<4x5xf32>
  util.return %result : tensor<4x5xf32>
}

// -----

// A dynamic gather target keeps the static per-rank send count.
// CHECK-LABEL: @all_gather_dynamic_target
util.func public @all_gather_dynamic_target(%channel: !flow.channel, %rows: index, %source: tensor<2x3xf32>) -> tensor<?x3xf32> {
  // CHECK-DAG: %[[COUNT:.+]] = arith.constant 6 : index
  // CHECK: stream.async.collective<all_gather : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<?x3xf32>{%rows}
  %result = flow.collective.all_gather f32, %target, %source, %channel : (tensor<?x3xf32>, tensor<2x3xf32>, !flow.channel) -> %target as tensor<?x3xf32>{%rows}
  util.return %result : tensor<?x3xf32>
}

// -----

// A dynamic gather source sends the gathered count divided by the ranks.
// CHECK-LABEL: @all_gather_dynamic_source
util.func public @all_gather_dynamic_source(%channel: !flow.channel, %ranks: index, %rows: index, %source: tensor<1x?x3xf32>) -> tensor<?x?x3xf32> {
  // CHECK: %[[RANKS:.+]] = stream.channel.count %{{.+}} : index
  // CHECK: %[[COUNT:.+]] = arith.divui %{{.+}}, %[[RANKS]] : index
  // CHECK: stream.async.collective<all_gather : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<?x?x3xf32>{%ranks, %rows}
  %result = flow.collective.all_gather f32, %target, %source, %channel : (tensor<?x?x3xf32>, tensor<1x?x3xf32>, !flow.channel) -> %target as tensor<?x?x3xf32>{%ranks, %rows}
  util.return %result : tensor<?x?x3xf32>
}

// -----

// CHECK-LABEL: @all_to_all
util.func public @all_to_all(%channel: !flow.channel, %arg0: tensor<1024xf32>) -> tensor<1024xf32> {
  // CHECK: stream.tensor.empty : tensor<1024xf32>
  // CHECK: stream.async.collective<all_to_all : f32>
  %0 = flow.tensor.empty : tensor<1024xf32>
  %1 = flow.collective.all_to_all f32, %0, %arg0, %channel : (tensor<1024xf32>, tensor<1024xf32>, !flow.channel) -> tensor<1024xf32>
  util.return %1 : tensor<1024xf32>
}

// -----

// CHECK-LABEL: @reduce_scatter
util.func public @reduce_scatter(%channel: !flow.channel, %arg0: tensor<4x2xf32>) -> tensor<2x2xf32> {
  // CHECK: stream.tensor.empty : tensor<2x2xf32>
  // CHECK: stream.async.collective<reduce_scatter with sum : f32>
  %0 = flow.tensor.empty : tensor<2x2xf32>
  %1 = flow.collective.reduce_scatter sum, f32, %0, %arg0, %channel : (tensor<2x2xf32>, tensor<4x2xf32>, !flow.channel) -> tensor<2x2xf32>
  util.return %1 : tensor<2x2xf32>
}

// -----

// CHECK-LABEL: @send_recv
// CHECK-SAME: index, %[[SEND:.+]]: index, %[[RECV:.+]]: index)
util.func public @send_recv(%channel: !flow.channel, %arg0: tensor<1024xf32>, %send: index, %recv: index) -> tensor<1024xf32> {
  // CHECK: stream.tensor.empty : tensor<1024xf32>
  // CHECK-DAG: %[[CST_LO_MASK:.+]] = arith.constant 65535 : i32
  // CHECK-DAG: %[[CST_SHIFT16:.+]] = arith.constant 16 : i32
  // CHECK-DAG: %[[SEND_I32:.+]]  = arith.index_cast %[[SEND]] : index to i32
  // CHECK-DAG: %[[RECV_I32:.+]]  = arith.index_cast %[[RECV]] : index to i32
  // CHECK-DAG: %[[LO:.+]] = arith.andi %[[SEND_I32]], %[[CST_LO_MASK]] : i32
  // CHECK-DAG: %[[HI:.+]] = arith.shli %[[RECV_I32]], %[[CST_SHIFT16]] : i32
  // CHECK-DAG: %[[PARAM:.+]] = arith.ori %[[HI]], %[[LO]] : i32
  // CHECK: stream.async.collective<send_recv : f32>
  // CHECK-SAME: source_target_pair(%[[PARAM]])
  %0 = flow.tensor.empty : tensor<1024xf32>
  %1 = flow.collective.send_recv f32, %0, %arg0, %channel, %send, %recv : (tensor<1024xf32>, tensor<1024xf32>, !flow.channel, index, index) -> tensor<1024xf32>
  util.return %1 : tensor<1024xf32>
}

// -----

// CHECK-LABEL: @all_reduce_dynamic_target
util.func public @all_reduce_dynamic_target(%channel: !flow.channel, %size: index, %source: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // CHECK: %[[COUNT:.+]] = arith.muli %c4, %arg1 : index
  // CHECK: stream.async.collective<all_reduce with sum : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<?x4xf32>{%size}
  %result = flow.collective.all_reduce sum, f32, %target, %source, %channel : (tensor<?x4xf32>, tensor<?x4xf32>, !flow.channel) -> %target as tensor<?x4xf32>{%size}
  util.return %result : tensor<?x4xf32>
}

// -----

// CHECK-LABEL: @all_to_all_dynamic_target
util.func public @all_to_all_dynamic_target(%channel: !flow.channel, %size: index, %source: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // CHECK: %[[COUNT:.+]] = arith.muli %c4, %arg1 : index
  // CHECK: stream.async.collective<all_to_all : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<?x4xf32>{%size}
  %result = flow.collective.all_to_all f32, %target, %source, %channel : (tensor<?x4xf32>, tensor<?x4xf32>, !flow.channel) -> %target as tensor<?x4xf32>{%size}
  util.return %result : tensor<?x4xf32>
}

// -----

// CHECK-LABEL: @reduce_scatter_dynamic_target
util.func public @reduce_scatter_dynamic_target(%channel: !flow.channel, %size: index, %source: tensor<4x?x2xf32>) -> tensor<2x?x2xf32> {
  // CHECK: %[[COUNT:.+]] = arith.muli %c4, %arg1 : index
  // CHECK: stream.async.collective<reduce_scatter with sum : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<2x?x2xf32>{%size}
  %result = flow.collective.reduce_scatter sum, f32, %target, %source, %channel : (tensor<2x?x2xf32>, tensor<4x?x2xf32>, !flow.channel) -> %target as tensor<2x?x2xf32>{%size}
  util.return %result : tensor<2x?x2xf32>
}

// -----

// CHECK-LABEL: @send_recv_dynamic_target
util.func public @send_recv_dynamic_target(%channel: !flow.channel, %size: index, %source: tensor<?x4xf32>, %send: index, %recv: index) -> tensor<?x4xf32> {
  // CHECK: %[[COUNT:.+]] = arith.muli %c4, %arg1 : index
  // CHECK: stream.async.collective<send_recv : f32>[%[[COUNT]]]
  %target = flow.tensor.empty : tensor<?x4xf32>{%size}
  %result = flow.collective.send_recv f32, %target, %source, %channel, %send, %recv : (tensor<?x4xf32>, tensor<?x4xf32>, !flow.channel, index, index) -> %target as tensor<?x4xf32>{%size}
  util.return %result : tensor<?x4xf32>
}

// -----

// A timed transfer runs in its own execution region awaiting the timepoint; the
// region's completion is the transfer's and guards its result.
// CHECK-LABEL: @timed_send_recv
// CHECK-SAME: (%[[CHANNEL:[^:]+]]: !stream.channel, %[[TARGET:[^:]+]]: !stream.resource<*>, %[[TARGET_SIZE:[^:]+]]: index, %[[SOURCE:[^:]+]]: !stream.resource<*>, %[[SOURCE_SIZE:[^:]+]]: index, %{{.+}}: index, %{{.+}}: index, %[[FENCE:[^:]+]]: !hal.fence)
util.func public @timed_send_recv(%channel: !flow.channel, %target: tensor<2x3xf32>, %source: tensor<2x3xf32>, %send: index, %recv: index, %fence: !hal.fence) -> (tensor<2x3xf32>, !hal.fence) {
  // CHECK: %[[WAIT:.+]] = stream.timepoint.import %[[FENCE]] : (!hal.fence) => !stream.timepoint
  %wait = flow.timepoint.import %fence : (!hal.fence) => !flow.timepoint
  // CHECK: %[[READY:.+]]:2 = stream.timepoint.await %[[WAIT]] => %[[TARGET]], %[[SOURCE]] : !stream.resource<*>{%[[TARGET_SIZE]]}, !stream.resource<*>{%[[SOURCE_SIZE]]}
  // CHECK: %[[RESULT:.+]], %[[DONE:.+]] = stream.async.execute await(%[[WAIT]]) => with(%[[READY]]#0 as %[[T:[^:]+]]: !stream.resource<*>{%[[TARGET_SIZE]]}, %[[READY]]#1 as %[[S:[^:]+]]: !stream.resource<*>{%[[SOURCE_SIZE]]}) -> %[[READY]]#0{%[[TARGET_SIZE]]} {
  // CHECK-NEXT: %[[COLLECTIVE:.+]] = stream.async.collective<send_recv : f32>[%{{.+}}] channel(%[[CHANNEL]]) source_target_pair(%{{.+}}) %[[S]][%{{.+}} to %[[SOURCE_SIZE]] for %[[SOURCE_SIZE]]], %[[T]][%{{.+}} to %[[TARGET_SIZE]] for %[[TARGET_SIZE]]] : !stream.resource<*>{%[[SOURCE_SIZE]]} -> %[[T]] as !stream.resource<*>{%[[TARGET_SIZE]]}
  // CHECK-NEXT: stream.yield %[[COLLECTIVE]] : !stream.resource<*>{%[[TARGET_SIZE]]}
  // CHECK-NEXT: } => !stream.timepoint
  // CHECK: %[[READY_RESULT:.+]] = stream.timepoint.await %[[DONE]] => %[[RESULT]] : !stream.resource<*>{%[[TARGET_SIZE]]}
  %result, %done = flow.collective.send_recv f32, %target, %source, %channel, %send, %recv await(%wait) : (tensor<2x3xf32>, tensor<2x3xf32>, !flow.channel, index, index) -> %target as tensor<2x3xf32>, !flow.timepoint
  // CHECK: %[[OUT:.+]] = stream.timepoint.export %[[DONE]] => (!hal.fence)
  %out = flow.timepoint.export %done => (!hal.fence)
  // CHECK: util.return %[[READY_RESULT]], %[[TARGET_SIZE]], %[[OUT]]
  util.return %result, %out : tensor<2x3xf32>, !hal.fence
}
