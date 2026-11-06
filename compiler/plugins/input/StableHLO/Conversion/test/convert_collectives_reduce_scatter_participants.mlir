// RUN: iree-opt --split-input-file --iree-stablehlo-to-iree-input --cse %s | FileCheck %s
// RUN: iree-compile --split-input-file --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --compile-to=stream %s | FileCheck %s --check-prefix=STREAM

// With a channel handle and replica ids, each replica brings all its
// partitions: two replicas of two partitions make four participants.
// CHECK-LABEL: func.func @replicas_and_partitions(
// CHECK-SAME: %[[INPUT:.+]]: tensor<?x4xf32>
// CHECK: util.switch index from [%c0, %c0, %c0, %c0]
// CHECK: %[[CHANNEL:.+]] = flow.channel.split
// CHECK: %[[SIZE:.+]] = tensor.dim %[[INPUT]], %c0 : tensor<?x4xf32>
// CHECK: %[[COUNT:.+]] = flow.channel.count %[[CHANNEL]] : index
// CHECK: %[[SHARE:.+]] = arith.divui %[[SIZE]], %[[COUNT]] : index
// CHECK: %[[TARGET:.+]] = tensor.empty(%[[SHARE]]) : tensor<?x4xf32>
// CHECK: flow.collective.reduce_scatter sum, f32, %[[TARGET]], %[[INPUT]], %[[CHANNEL]]
// The transport receives a quarter of the four-column rows.
// STREAM-LABEL: util.func public @replicas_and_partitions(
// STREAM: %[[COUNT:.+]] = stream.channel.count
// STREAM: %[[SHARE:.+]] = arith.divui %{{.+}}, %[[COUNT]] : index
// STREAM: %[[ELEMENTS:.+]] = arith.muli %[[SHARE]], %c4 : index
// STREAM: stream.cmd.collective<reduce_scatter with sum : f32>[%[[ELEMENTS]]]
module @replicas_and_partitions_module attributes {mhlo.num_partitions = 2 : i64, mhlo.num_replicas = 2 : i64} {
  func.func @replicas_and_partitions(%input: tensor<?x4xf32>) -> tensor<?x4xf32> {
    %result = "stablehlo.reduce_scatter"(%input) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x4xf32>) -> tensor<?x4xf32>
    return %result : tensor<?x4xf32>
  }
}

// -----

// A scatter dimension other than 0 is divided after the transpose to front.
// CHECK-LABEL: func.func @replicas_and_partitions_transposed(
// CHECK: %[[CHANNEL:.+]] = flow.channel.split
// CHECK: %[[MOVED:.+]] = linalg.generic
// CHECK-SAME: ins(%{{.+}} : tensor<3x?xf32>)
// CHECK: %[[SIZE:.+]] = tensor.dim %[[MOVED]], %c0 : tensor<?x3xf32>
// CHECK: %[[COUNT:.+]] = flow.channel.count %[[CHANNEL]] : index
// CHECK: %[[SHARE:.+]] = arith.divui %[[SIZE]], %[[COUNT]] : index
// CHECK: tensor.empty(%[[SHARE]]) : tensor<?x3xf32>
module @replicas_and_partitions_transposed_module attributes {mhlo.num_partitions = 2 : i64, mhlo.num_replicas = 2 : i64} {
  func.func @replicas_and_partitions_transposed(%input: tensor<3x?xf32>) -> tensor<3x?xf32> {
    %result = "stablehlo.reduce_scatter"(%input) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      scatter_dimension = 1 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<3x?xf32>) -> tensor<3x?xf32>
    return %result : tensor<3x?xf32>
  }
}

// -----

// Without a channel handle the groups hold replicas only.
// CHECK-LABEL: func.func @cross_replica(
// CHECK: %[[CHANNEL:.+]] = flow.channel.split
// CHECK: %[[COUNT:.+]] = flow.channel.count %[[CHANNEL]] : index
// CHECK: arith.divui %{{.+}}, %[[COUNT]] : index
module @cross_replica_module attributes {mhlo.num_partitions = 2 : i64, mhlo.num_replicas = 2 : i64} {
  func.func @cross_replica(%input: tensor<?x5xf32>) -> tensor<?x5xf32> {
    %result = "stablehlo.reduce_scatter"(%input) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {
      scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x5xf32>) -> tensor<?x5xf32>
    return %result : tensor<?x5xf32>
  }
}

// -----

// Flattened ids name the participants directly.
// CHECK-LABEL: func.func @flattened_ids(
// CHECK: %[[CHANNEL:.+]] = flow.channel.split
// CHECK: %[[COUNT:.+]] = flow.channel.count %[[CHANNEL]] : index
// CHECK: arith.divui %{{.+}}, %[[COUNT]] : index
module @flattened_ids_module attributes {mhlo.num_partitions = 2 : i64, mhlo.num_replicas = 2 : i64} {
  func.func @flattened_ids(%input: tensor<?x6xf32>) -> tensor<?x6xf32> {
    %result = "stablehlo.reduce_scatter"(%input) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
      use_global_device_ids
    } : (tensor<?x6xf32>) -> tensor<?x6xf32>
    return %result : tensor<?x6xf32>
  }
}
