// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(iree-stablehlo-to-iree-input)' %s | FileCheck %s

// Partitions 0 and 1 swap a 2x3 tensor on channel 5; the recv waits on the send.
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
// One channel per handle lives for the module, so a group outlasts its calls.
// CHECK: util.global private @__stablehlo_channel_5 : !flow.channel
// CHECK: util.initializer {
// CHECK-NEXT: %[[DEFAULT:.+]] = flow.channel.default "stablehlo.channel.5" : !flow.channel
// CHECK-NEXT: util.global.store %[[DEFAULT]], @__stablehlo_channel_5 : !flow.channel
// CHECK-NOT: util.global
// CHECK-LABEL: func.func @send_then_recv
// CHECK-SAME: (%[[A:[^:]+]]: tensor<2x3xf32>, %[[FENCE:[^:]+]]: !hal.fence)
// CHECK: %[[SEND_CHANNEL:.+]] = util.global.load @__stablehlo_channel_5 : !flow.channel
// CHECK: %[[SEND_RANK:.+]] = flow.channel.rank %[[SEND_CHANNEL]]
// CHECK: %[[SEND_ID:.+]] = arith.remui %[[SEND_RANK]], %c2
// CHECK: util.switch index from [%c1, %c0] at %[[SEND_ID]] else %c-1
// CHECK: %[[SEND_PEER:.+]] = arith.select %{{.+}}, %c-1, %{{.+}} : index
// CHECK: %[[WAIT:.+]] = flow.timepoint.import %[[FENCE]] : (!hal.fence) => !flow.timepoint
// CHECK: %{{.+}}, %[[SENT:.+]] = flow.collective.send_recv f32, %{{.+}}, %[[A]], %[[SEND_CHANNEL]], %[[SEND_PEER]], %c-1 await(%[[WAIT]])
// CHECK: %[[SENT_FENCE:.+]] = flow.timepoint.export %[[SENT]] => (!hal.fence)
// CHECK: %[[RECV_CHANNEL:.+]] = util.global.load @__stablehlo_channel_5 : !flow.channel
// CHECK: util.switch index from [%c1, %c0] at %{{.+}} else %c-1
// CHECK: %[[RECV_PEER:.+]] = arith.select %{{.+}}, %c-1, %{{.+}} : index
// CHECK: %[[RECV_WAIT:.+]] = flow.timepoint.import %[[SENT_FENCE]] : (!hal.fence) => !flow.timepoint
// CHECK: %[[RESULT:.+]], %[[RECEIVED:.+]] = flow.collective.send_recv f32, %{{.+}}, %{{.+}}, %[[RECV_CHANNEL]], %c-1, %[[RECV_PEER]] await(%[[RECV_WAIT]])
// CHECK: %[[OUT:.+]] = flow.timepoint.export %[[RECEIVED]] => (!hal.fence)
// CHECK: return %[[RESULT]], %[[OUT]]
  func.func @send_then_recv(%a: tensor<2x3xf32>, %t: !stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token) {
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %r:2 = "stablehlo.recv"(%t1) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
    } : (!stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token)
    return %r#0, %r#1 : tensor<2x3xf32>, !stablehlo.token
  }
}

// -----

// Partition 2 sends to 0 and 0 to 1 on channel 7, two payloads in order.
module attributes {mhlo.num_partitions = 3 : i32, mhlo.num_replicas = 2 : i32} {
// CHECK-LABEL: func.func @recv_variadic_partitions
// CHECK-SAME: (%[[FENCE:[^:]+]]: !hal.fence)
// CHECK: %[[CHANNEL:.+]] = util.global.load @__stablehlo_channel_7 : !flow.channel
// CHECK: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]]
// CHECK: %[[PARTITION:.+]] = arith.remui %[[RANK]], %c3
// CHECK: %[[SOURCE:.+]] = util.switch index from [%c2, %c0, %c-1] at %[[PARTITION]] else %c-1
// CHECK: %[[REPLICA_BASE:.+]] = arith.subi %[[RANK]], %[[PARTITION]]
// CHECK: %[[WORLD:.+]] = arith.addi %[[REPLICA_BASE]], %[[SOURCE]]
// CHECK: %[[NONE:.+]] = arith.cmpi eq, %[[SOURCE]], %c-1
// CHECK: %[[PEER:.+]] = arith.select %[[NONE]], %c-1, %[[WORLD]]
// CHECK: %[[WAIT:.+]] = flow.timepoint.import %[[FENCE]]
// CHECK: %[[FIRST:.+]], %[[FIRST_DONE:.+]] = flow.collective.send_recv si32, %{{.+}}, %{{.+}}, %[[CHANNEL]], %c-1, %[[PEER]] await(%[[WAIT]]) : (tensor<4x2xi32>, tensor<4x2xi32>, !flow.channel, index, index)
// CHECK: %[[SECOND:.+]], %[[SECOND_DONE:.+]] = flow.collective.send_recv bf16, %{{.+}}, %{{.+}}, %[[CHANNEL]], %c-1, %[[PEER]] await(%[[FIRST_DONE]]) : (tensor<3x5xbf16>, tensor<3x5xbf16>, !flow.channel, index, index)
// CHECK: %[[OUT:.+]] = flow.timepoint.export %[[SECOND_DONE]] => (!hal.fence)
// CHECK: return %[[FIRST]], %[[SECOND]], %[[OUT]]
  func.func @recv_variadic_partitions(%t: !stablehlo.token) -> (tensor<4x2xi32>, tensor<3x5xbf16>, !stablehlo.token) {
    %r:3 = "stablehlo.recv"(%t) {
      channel_handle = #stablehlo.channel_handle<handle = 7, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[2, 0], [0, 1]]> : tensor<2x2xi64>
    } : (!stablehlo.token) -> (tensor<4x2xi32>, tensor<3x5xbf16>, !stablehlo.token)
    return %r#0, %r#1, %r#2 : tensor<4x2xi32>, tensor<3x5xbf16>, !stablehlo.token
  }
}

// -----

// A cross-replica handle with two partitions keeps each rank's partition.
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 3 : i32} {
// CHECK-LABEL: func.func @send_cross_replica
// CHECK: %[[CHANNEL:.+]] = util.global.load @__stablehlo_channel_0 : !flow.channel
// CHECK: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]]
// CHECK: %[[PARTITION:.+]] = arith.remui %[[RANK]], %c2
// CHECK: %[[REPLICA:.+]] = arith.divui %[[RANK]], %c2
// CHECK: %[[TARGET:.+]] = util.switch index from [%c2, %c-1, %c-1] at %[[REPLICA]] else %c-1
// CHECK: %[[SCALED:.+]] = arith.muli %[[TARGET]], %c2
// CHECK: %[[WORLD:.+]] = arith.addi %[[SCALED]], %[[PARTITION]]
// CHECK: %[[PEER:.+]] = arith.select %{{.+}}, %c-1, %[[WORLD]]
// CHECK: flow.collective.send_recv si8, %{{.+}}, %{{.+}}, %[[CHANNEL]], %[[PEER]], %c-1 await
  func.func @send_cross_replica(%a: tensor<2x5xi8>, %t: !stablehlo.token) -> !stablehlo.token {
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 2]]> : tensor<1x2xi64>
    } : (tensor<2x5xi8>, !stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
}

// -----

// A transfer without payload still exchanges one empty message.
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
// CHECK-LABEL: func.func @empty_send
// CHECK: %[[CHANNEL:.+]] = util.global.load @__stablehlo_channel_3 : !flow.channel
// CHECK: %[[WAIT:.+]] = flow.timepoint.import
// CHECK: %{{.+}}, %[[DONE:.+]] = flow.collective.send_recv ui8, %{{.+}}, %{{.+}}, %[[CHANNEL]], %{{.+}}, %c-1 await(%[[WAIT]]) : (tensor<0xi8>, tensor<0xi8>, !flow.channel, index, index)
// CHECK: %[[OUT:.+]] = flow.timepoint.export %[[DONE]] => (!hal.fence)
// CHECK: return %[[OUT]]
  func.func @empty_send(%t: !stablehlo.token) -> !stablehlo.token {
    %t1 = "stablehlo.send"(%t) {
      channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (!stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
}

// -----

// Distinct handles stay distinct channels.
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
// CHECK-DAG: util.global private @__stablehlo_channel_5 : !flow.channel
// CHECK-DAG: util.global private @__stablehlo_channel_6 : !flow.channel
// CHECK-LABEL: func.func @distinct_handles
// CHECK: %[[FIVE:.+]] = util.global.load @__stablehlo_channel_5 : !flow.channel
// CHECK: flow.collective.send_recv f32, %{{.+}}, %{{.+}}, %[[FIVE]], %{{.+}}, %c-1 await({{.+}}) : (tensor<2x3xf32>
// CHECK: %[[SIX:.+]] = util.global.load @__stablehlo_channel_6 : !flow.channel
// CHECK: flow.collective.send_recv f32, %{{.+}}, %{{.+}}, %[[SIX]], %{{.+}}, %c-1 await({{.+}}) : (tensor<4x2xf32>
  func.func @distinct_handles(%a: tensor<2x3xf32>, %b: tensor<4x2xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %t2 = "stablehlo.send"(%b, %t1) {
      channel_handle = #stablehlo.channel_handle<handle = 6, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<4x2xf32>, !stablehlo.token) -> !stablehlo.token
    return %t2 : !stablehlo.token
  }
}

// -----

// A send whose token is dropped still completes before the function returns.
// CHECK-LABEL: func.func @dropped_send
// CHECK: %{{.+}}, %[[SENT:.+]] = flow.collective.send_recv
// CHECK: %[[SENT_FENCE:.+]] = flow.timepoint.export %[[SENT]] => (!hal.fence)
// CHECK: %[[STATUS:.+]] = hal.fence.await until([%[[SENT_FENCE]]])
// CHECK-NEXT: util.status.check_ok %[[STATUS]], "peer transfer failed"
// CHECK-NEXT: return
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @dropped_send(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %t0 = stablehlo.create_token : !stablehlo.token
    %t1 = "stablehlo.send"(%a, %t0) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %b = stablehlo.add %a, %a : tensor<2x3xf32>
    return %b : tensor<2x3xf32>
  }
}

// -----

// A function already named for channel 9 keeps its name; the channel global
// takes the next free one.
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
// CHECK: util.global private @__stablehlo_channel_9_0 : !flow.channel
// CHECK: func.func private @__stablehlo_channel_9()
// CHECK-LABEL: func.func @send_named_channel
// CHECK: util.global.load @__stablehlo_channel_9_0 : !flow.channel
  func.func private @__stablehlo_channel_9()
  func.func @send_named_channel(%x: tensor<3x5xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    %r = "stablehlo.send"(%x, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 9, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<3x5xf32>, !stablehlo.token) -> !stablehlo.token
    return %r : !stablehlo.token
  }
}

// -----

// The smallest signed handle remains distinct without signed negation overflow.
// CHECK-LABEL: util.global private @__stablehlo_channel_m9223372036854775808
// CHECK: flow.channel.default "stablehlo.channel.-9223372036854775808"
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @minimum_channel_handle(%value: tensor<1xi32>, %token: !stablehlo.token) -> !stablehlo.token {
    %sent = "stablehlo.send"(%value, %token) {
      channel_handle = #stablehlo.channel_handle<handle = -9223372036854775808, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<1xi32>, !stablehlo.token) -> !stablehlo.token
    return %sent : !stablehlo.token
  }
}
