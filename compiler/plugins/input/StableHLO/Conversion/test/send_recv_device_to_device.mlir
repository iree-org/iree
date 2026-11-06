// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(iree-stablehlo-to-iree-input)' %s

// A positive handle selects partitions (C4); one partition has no peer 1.
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @peer_outside_group(%a: tensor<2x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    // expected-error @+1 {{source_target_pairs id 1 is outside the group of 1}}
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
}

// -----

// Without source_target_pairs a peer transfer is undefined.
module attributes {mhlo.num_partitions = 3 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @peer_recv_without_pairs(%t: !stablehlo.token) -> (tensor<4x2xi32>, !stablehlo.token) {
    // expected-error @+1 {{peer transfers need source_target_pairs}}
    %r:2 = "stablehlo.recv"(%t) {
      channel_handle = #stablehlo.channel_handle<handle = 7, type = 1>,
      is_host_transfer = false
    } : (!stablehlo.token) -> (tensor<4x2xi32>, !stablehlo.token)
    return %r#0, %r#1 : tensor<4x2xi32>, !stablehlo.token
  }
}

// -----

// The host flag on a peer channel violates (C5); the verifier rejects it.
func.func @host_flag_on_peer_channel(%a: tensor<2x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
  // expected-error @+2 {{channel_type should be DEVICE_TO_HOST when is_host_transfer is true}}
  // expected-error @+1 {{failed to infer returned types}}
  %t1 = "stablehlo.send"(%a, %t) {
    channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
    is_host_transfer = true,
    source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
  return %t1 : !stablehlo.token
}

// -----

// Duplicate sources violate (C2), which the pinned verifier does not check.
module attributes {mhlo.num_partitions = 3 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @duplicate_source(%a: tensor<2x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    // expected-error @+1 {{source_target_pairs repeats source 0}}
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1], [0, 2]]> : tensor<2x2xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
}

// -----

// The receiver cannot size a payload of unknown shape.
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @dynamic_payload(%a: tensor<?x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    // expected-error @+1 {{peer transfer payloads need static shapes}}
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x3xf32>, !stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
}

// -----

// Pairs are rows of two (C1); a row of three has no target to read.
module attributes {mhlo.num_partitions = 3 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @pairs_of_three(%a: tensor<2x3xf32>, %t: !stablehlo.token) -> !stablehlo.token {
    // expected-error @+1 {{source_target_pairs must have shape Nx2}}
    %t1 = "stablehlo.send"(%a, %t) {
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[[0, 1, 2]]> : tensor<1x3xi64>
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    return %t1 : !stablehlo.token
  }
}

// -----

// A flat list of ids is not a list of pairs (C1).
module attributes {mhlo.num_partitions = 3 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @flat_pairs(%t: !stablehlo.token) -> (tensor<4x2xi32>, !stablehlo.token) {
    // expected-error @+1 {{source_target_pairs must have shape Nx2}}
    %r:2 = "stablehlo.recv"(%t) {
      channel_handle = #stablehlo.channel_handle<handle = 7, type = 1>,
      is_host_transfer = false,
      source_target_pairs = dense<[0, 1]> : tensor<2xi64>
    } : (!stablehlo.token) -> (tensor<4x2xi32>, !stablehlo.token)
    return %r#0, %r#1 : tensor<4x2xi32>, !stablehlo.token
  }
}
