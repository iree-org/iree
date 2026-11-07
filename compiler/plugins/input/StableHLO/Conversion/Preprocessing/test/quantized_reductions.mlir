// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: iree-opt %s --iree-stablehlo-quantized-reduction-to-storage --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @reduce_matching_parameters
// CHECK: stablehlo.bitcast_convert
// CHECK: stablehlo.reduce
// CHECK: tensor<i8>
// CHECK: stablehlo.add
func.func @reduce_matching_parameters(%a: tensor<4x8x!quant.uniform<i8:f32, 0.1:2>>, %i: tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<4x!quant.uniform<i8:f32, 0.1:2>> {
  %r = "stablehlo.reduce"(%a, %i) ({
  ^bb0(%x: tensor<!quant.uniform<i8:f32, 0.1:2>>, %y: tensor<!quant.uniform<i8:f32, 0.1:2>>):
    %s = stablehlo.add %x, %y : tensor<!quant.uniform<i8:f32, 0.1:2>>
    "stablehlo.return"(%s) : (tensor<!quant.uniform<i8:f32, 0.1:2>>) -> ()
  }) {dimensions = array<i64: 1>} : (tensor<4x8x!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<4x!quant.uniform<i8:f32, 0.1:2>>
  return %r : tensor<4x!quant.uniform<i8:f32, 0.1:2>>
}

// -----

// CHECK-LABEL: func.func @scatter_quant
// CHECK: stablehlo.scatter
// CHECK: tensor<i8>
// CHECK: stablehlo.return
func.func @scatter_quant(%operand: tensor<4x!quant.uniform<i8:f32, 1.0>>, %indices: tensor<2x1xi64>, %updates: tensor<2x!quant.uniform<i8:f32, 1.0>>) -> tensor<4x!quant.uniform<i8:f32, 1.0>> {
  %result = "stablehlo.scatter"(%operand, %indices, %updates) ({
  ^bb0(%current: tensor<!quant.uniform<i8:f32, 1.0>>, %update: tensor<!quant.uniform<i8:f32, 1.0>>):
    stablehlo.return %update : tensor<!quant.uniform<i8:f32, 1.0>>
  }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<4x!quant.uniform<i8:f32, 1.0>>, tensor<2x1xi64>, tensor<2x!quant.uniform<i8:f32, 1.0>>) -> tensor<4x!quant.uniform<i8:f32, 1.0>>
  return %result : tensor<4x!quant.uniform<i8:f32, 1.0>>
}

// -----

// CHECK-LABEL: func.func @scatter_quant_rank2
// CHECK-DAG: stablehlo.bitcast_convert %{{.+}} : (tensor<5x3x!quant.uniform<i8:f32, 1.000000e+00>>) -> tensor<5x3xi8>
// CHECK-DAG: stablehlo.bitcast_convert %{{.+}} : (tensor<2x3x!quant.uniform<i8:f32, 1.000000e+00>>) -> tensor<2x3xi8>
// CHECK: "stablehlo.scatter"
// CHECK: ^bb0(%{{.+}}: tensor<i8>, %{{.+}}: tensor<i8>):
// CHECK: }) : (tensor<5x3xi8>, tensor<2x1xi64>, tensor<2x3xi8>) -> tensor<5x3xi8>
func.func @scatter_quant_rank2(%operand: tensor<5x3x!quant.uniform<i8:f32, 1.0>>, %indices: tensor<2x1xi64>, %updates: tensor<2x3x!quant.uniform<i8:f32, 1.0>>) -> tensor<5x3x!quant.uniform<i8:f32, 1.0>> {
  %result = "stablehlo.scatter"(%operand, %indices, %updates) ({
  ^bb0(%current: tensor<!quant.uniform<i8:f32, 1.0>>, %update: tensor<!quant.uniform<i8:f32, 1.0>>):
    stablehlo.return %update : tensor<!quant.uniform<i8:f32, 1.0>>
  }) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<5x3x!quant.uniform<i8:f32, 1.0>>, tensor<2x1xi64>, tensor<2x3x!quant.uniform<i8:f32, 1.0>>) -> tensor<5x3x!quant.uniform<i8:f32, 1.0>>
  return %result : tensor<5x3x!quant.uniform<i8:f32, 1.0>>
}

// -----

// CHECK-LABEL: func.func @main
// CHECK: stablehlo.convert
// CHECK: stablehlo.subtract
// CHECK: stablehlo.multiply
// CHECK: stablehlo.divide
// CHECK: stablehlo.round_nearest_even
// CHECK: stablehlo.select
// CHECK: stablehlo.bitcast_convert
func.func @main(%x: tensor<1x!quant.uniform<i8:f32, 0.1>>) -> tensor<1x!quant.uniform<i8:f32, 0.2>> {
  %r = stablehlo.uniform_quantize %x : (tensor<1x!quant.uniform<i8:f32, 0.1>>) -> tensor<1x!quant.uniform<i8:f32, 0.2>>
  return %r : tensor<1x!quant.uniform<i8:f32, 0.2>>
}

// -----

// CHECK-LABEL: func.func @requantize_rank2
// CHECK: stablehlo.bitcast_convert %{{.+}} : (tensor<3x5x!quant.uniform<i8:f32, 1.000000e-01>>) -> tensor<3x5xi8>
// CHECK: stablehlo.divide %{{.+}}, %{{.+}} : tensor<3x5xf32>
// CHECK: stablehlo.round_nearest_even %{{.+}} : tensor<3x5xf32>
// CHECK: stablehlo.convert %{{.+}} : (tensor<3x5xi64>) -> tensor<3x5xi8>
// CHECK: stablehlo.bitcast_convert %{{.+}} : (tensor<3x5xi8>) -> tensor<3x5x!quant.uniform<i8:f32, 2.000000e-01>>
func.func @requantize_rank2(%x: tensor<3x5x!quant.uniform<i8:f32, 0.1>>) -> tensor<3x5x!quant.uniform<i8:f32, 0.2>> {
  %r = stablehlo.uniform_quantize %x : (tensor<3x5x!quant.uniform<i8:f32, 0.1>>) -> tensor<3x5x!quant.uniform<i8:f32, 0.2>>
  return %r : tensor<3x5x!quant.uniform<i8:f32, 0.2>>
}

// -----

// CHECK-LABEL: func.func @quantized_select_and_scatter_promoted
// CHECK: iree_linalg_ext.general_select_and_scatter
// CHECK-SAME: tensor<3xi8>, tensor<2xi32>
// CHECK: stablehlo.compare GE
// CHECK: iree_linalg_ext.yield
// CHECK: iree_linalg_ext.yield
func.func @quantized_select_and_scatter_promoted(%operand: tensor<3x!quant.uniform<i8:f32, 0.1:2>>, %source: tensor<2x!quant.uniform<i8:f32, 0.1:2>>, %init: tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<3x!quant.uniform<i32:f32, 0.2>> {
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 0.1:2>>, %rhs: tensor<!quant.uniform<i8:f32, 0.1:2>>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<!quant.uniform<i32:f32, 0.2>>, %rhs: tensor<!quant.uniform<i32:f32, 0.2>>):
        %sum = stablehlo.add %lhs, %rhs : tensor<!quant.uniform<i32:f32, 0.2>>
        stablehlo.return %sum : tensor<!quant.uniform<i32:f32, 0.2>>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<3x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<3x!quant.uniform<i32:f32, 0.2>>
    return %result : tensor<3x!quant.uniform<i32:f32, 0.2>>
}

// -----

// CHECK-LABEL: func.func @quantized_select_and_scatter_rank2
// CHECK: iree_linalg_ext.general_select_and_scatter <window_dimensions = [3, 2], window_strides = [2, 1], padding_low = [1, 0], padding_high = [0, 0]>
// CHECK-SAME: ins(%{{.+}}, %{{.+}} : tensor<5x4xi8>, tensor<2x3xi32>) outs(%{{.+}} : tensor<5x4xi32>)
// CHECK: stablehlo.compare GE
// CHECK: iree_linalg_ext.yield %{{.+}} : i1
// CHECK: iree_linalg_ext.yield %{{.+}} : i32
func.func @quantized_select_and_scatter_rank2(%operand: tensor<5x4x!quant.uniform<i8:f32, 0.1:2>>, %source: tensor<2x3x!quant.uniform<i8:f32, 0.1:2>>, %init: tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<5x4x!quant.uniform<i32:f32, 0.2>> {
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 0.1:2>>, %rhs: tensor<!quant.uniform<i8:f32, 0.1:2>>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<!quant.uniform<i32:f32, 0.2>>, %rhs: tensor<!quant.uniform<i32:f32, 0.2>>):
        %sum = stablehlo.add %lhs, %rhs : tensor<!quant.uniform<i32:f32, 0.2>>
        stablehlo.return %sum : tensor<!quant.uniform<i32:f32, 0.2>>
    }) {window_dimensions = array<i64: 3, 2>, window_strides = array<i64: 2, 1>, padding = dense<[[1, 0], [0, 0]]> : tensor<2x2xi64>} : (tensor<5x4x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x3x!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<5x4x!quant.uniform<i32:f32, 0.2>>
    return %result : tensor<5x4x!quant.uniform<i32:f32, 0.2>>
}

// -----

// Equal parameters retain raw i32 values beyond f32's exact integer range.
// CHECK-LABEL: @quantized_storage_identity
// CHECK-NOT: stablehlo.convert
// CHECK: "stablehlo.all_reduce"
// CHECK: ^bb0(%{{.*}}: tensor<i32>, %{{.*}}: tensor<i32>):
// CHECK: stablehlo.return %{{.*}} : tensor<i32>
// CHECK-NOT: stablehlo.convert
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @quantized_storage_identity(%input: tensor<2x!quant.uniform<i32:f32, 1.0>>) -> tensor<2x!quant.uniform<i32:f32, 1.0>> {
  %out = "stablehlo.all_reduce"(%input) ({
  ^bb0(%x: tensor<!quant.uniform<i32:f32, 1.0>>, %y: tensor<!quant.uniform<i32:f32, 1.0>>):
    stablehlo.return %x : tensor<!quant.uniform<i32:f32, 1.0>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x!quant.uniform<i32:f32, 1.0>>) -> tensor<2x!quant.uniform<i32:f32, 1.0>>
  return %out : tensor<2x!quant.uniform<i32:f32, 1.0>>
}}

// -----

// Changed parameters follow the explicit expressed-float DQ/Q sequence.
// CHECK-LABEL: @quantized_promoted
// CHECK: stablehlo.convert
// CHECK: stablehlo.subtract
// CHECK: stablehlo.divide
// CHECK: stablehlo.round_nearest_even
// CHECK: "stablehlo.all_reduce"
// CHECK: tensor<i8>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @quantized_promoted(%input: tensor<2x!quant.uniform<i8:f32, 0.2:1>>) -> tensor<2x!quant.uniform<i8:f32, 0.1:2>> {
  %out = "stablehlo.all_reduce"(%input) ({
  ^bb0(%x: tensor<!quant.uniform<i8:f32, 0.1:2>>, %y: tensor<!quant.uniform<i8:f32, 0.1:2>>):
    %v = stablehlo.add %x, %y : tensor<!quant.uniform<i8:f32, 0.1:2>>
    stablehlo.return %v : tensor<!quant.uniform<i8:f32, 0.1:2>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x!quant.uniform<i8:f32, 0.2:1>>) -> tensor<2x!quant.uniform<i8:f32, 0.1:2>>
  return %out : tensor<2x!quant.uniform<i8:f32, 0.1:2>>
}}

// -----

// Variadic lanes share two reducer arguments and one yielded value.
// CHECK-LABEL: @quantized_variadic
// CHECK: stablehlo.convert
// CHECK: stablehlo.round_nearest_even
// CHECK: %{{.*}}:2 = "stablehlo.all_reduce"
// CHECK: ^bb0(%{{.*}}: tensor<i32>, %{{.*}}: tensor<i32>):
// CHECK: stablehlo.return %{{.*}} : tensor<i32>
// CHECK: -> (tensor<2xi32>, tensor<2xi32>)
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @quantized_variadic(%a: tensor<2x!quant.uniform<i8:f32, 0.1:2>>, %b: tensor<2x!quant.uniform<i8:f32, 0.2:1>>) -> (tensor<2x!quant.uniform<i32:f32, 0.5>>, tensor<2x!quant.uniform<i32:f32, 0.5>>) {
  %out:2 = "stablehlo.all_reduce"(%a, %b) ({
  ^bb0(%x: tensor<!quant.uniform<i32:f32, 0.5>>, %y: tensor<!quant.uniform<i32:f32, 0.5>>):
    stablehlo.return %x : tensor<!quant.uniform<i32:f32, 0.5>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x!quant.uniform<i8:f32, 0.2:1>>) -> (tensor<2x!quant.uniform<i32:f32, 0.5>>, tensor<2x!quant.uniform<i32:f32, 0.5>>)
  return %out#0, %out#1 : tensor<2x!quant.uniform<i32:f32, 0.5>>, tensor<2x!quant.uniform<i32:f32, 0.5>>
}}

// -----

// CHECK-LABEL: @quantized_variadic_rank2
// CHECK: stablehlo.convert %{{.+}} : (tensor<3x5xi64>) -> tensor<3x5xi32>
// CHECK: stablehlo.convert %{{.+}} : (tensor<2x7xi64>) -> tensor<2x7xi32>
// CHECK: %{{.*}}:2 = "stablehlo.all_reduce"
// CHECK: ^bb0(%{{.*}}: tensor<i32>, %{{.*}}: tensor<i32>):
// CHECK: -> (tensor<3x5xi32>, tensor<2x7xi32>)
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @quantized_variadic_rank2(%a: tensor<3x5x!quant.uniform<i8:f32, 0.1:2>>, %b: tensor<2x7x!quant.uniform<i8:f32, 0.2:1>>) -> (tensor<3x5x!quant.uniform<i32:f32, 0.5>>, tensor<2x7x!quant.uniform<i32:f32, 0.5>>) {
  %out:2 = "stablehlo.all_reduce"(%a, %b) ({
  ^bb0(%x: tensor<!quant.uniform<i32:f32, 0.5>>, %y: tensor<!quant.uniform<i32:f32, 0.5>>):
    stablehlo.return %x : tensor<!quant.uniform<i32:f32, 0.5>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<3x5x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x7x!quant.uniform<i8:f32, 0.2:1>>) -> (tensor<3x5x!quant.uniform<i32:f32, 0.5>>, tensor<2x7x!quant.uniform<i32:f32, 0.5>>)
  return %out#0, %out#1 : tensor<3x5x!quant.uniform<i32:f32, 0.5>>, tensor<2x7x!quant.uniform<i32:f32, 0.5>>
}}

// -----

// A reduce_scatter operand moves to the reducer's parameters before storage.
// CHECK-LABEL: @reduce_scatter_promoted
// CHECK: stablehlo.subtract
// CHECK: stablehlo.divide
// CHECK: stablehlo.round_nearest_even
// CHECK: "stablehlo.reduce_scatter"
// CHECK: ^bb0(%{{.*}}: tensor<i32>, %{{.*}}: tensor<i32>):
// CHECK: (tensor<4x3xi32>) -> tensor<2x3xi32>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_promoted(%input: tensor<4x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i32:f32, 0.5:0>> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<!quant.uniform<i32:f32, 0.5:0>>, %y: tensor<!quant.uniform<i32:f32, 0.5:0>>):
    %v = stablehlo.add %x, %y : tensor<!quant.uniform<i32:f32, 0.5:0>>
    stablehlo.return %v : tensor<!quant.uniform<i32:f32, 0.5:0>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, scatter_dimension = 0 : i64} : (tensor<4x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i32:f32, 0.5:0>>
  return %out : tensor<2x3x!quant.uniform<i32:f32, 0.5:0>>
}}

// -----

// Peer transfers move quantized payloads as their storage values.
// CHECK-LABEL: @send_quantized
// CHECK-SAME: %[[A:[^:]+]]: tensor<2x3x!quant.uniform<i8:f32, 5.000000e-01:-3>>
// CHECK: %[[STORAGE:.+]] = stablehlo.bitcast_convert %[[A]] : (tensor<2x3x!quant.uniform<i8:f32, 5.000000e-01:-3>>) -> tensor<2x3xi8>
// CHECK: "stablehlo.send"(%[[STORAGE]], %{{.+}}) {{.+}} : (tensor<2x3xi8>, !stablehlo.token) -> !stablehlo.token
module attributes {mhlo.num_replicas = 1 : i32, mhlo.num_partitions = 2 : i32} {
func.func @send_quantized(%a: tensor<2x3x!quant.uniform<i8:f32, 0.5:-3>>, %t: !stablehlo.token) -> !stablehlo.token {
  %t1 = "stablehlo.send"(%a, %t) {
    channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
    is_host_transfer = false,
    source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:-3>>, !stablehlo.token) -> !stablehlo.token
  return %t1 : !stablehlo.token
}}

// -----

// CHECK-LABEL: @recv_quantized
// CHECK: %[[RECV:.+]]:3 = "stablehlo.recv"(%{{.+}}) {{.+}} : (!stablehlo.token) -> (tensor<4x2xi8>, tensor<3x5xf32>, !stablehlo.token)
// CHECK: %[[VALUE:.+]] = stablehlo.bitcast_convert %[[RECV]]#0 : (tensor<4x2xi8>) -> tensor<4x2x!quant.uniform<i8:f32, 2.500000e-01:7>>
// CHECK: return %[[VALUE]], %[[RECV]]#1, %[[RECV]]#2
module attributes {mhlo.num_replicas = 1 : i32, mhlo.num_partitions = 2 : i32} {
func.func @recv_quantized(%t: !stablehlo.token) -> (tensor<4x2x!quant.uniform<i8:f32, 0.25:7>>, tensor<3x5xf32>, !stablehlo.token) {
  %r:3 = "stablehlo.recv"(%t) {
    channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
    is_host_transfer = false,
    source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (!stablehlo.token) -> (tensor<4x2x!quant.uniform<i8:f32, 0.25:7>>, tensor<3x5xf32>, !stablehlo.token)
  return %r#0, %r#1, %r#2 : tensor<4x2x!quant.uniform<i8:f32, 0.25:7>>, tensor<3x5xf32>, !stablehlo.token
}}

// -----

// A quantized permute moves storage offset by the zero point, so a process
// that receives nothing holds the zero point.
// CHECK-LABEL: @collective_permute_quantized
// CHECK: %[[ZP:.+]] = chlo.constant dense<7> : tensor<2x3xi8>
// CHECK: %[[STORAGE:.+]] = stablehlo.bitcast_convert %{{.+}} : (tensor<2x3x!quant.uniform<i8:f32, 5.000000e-01:7>>) -> tensor<2x3xi8>
// CHECK: %[[SENT:.+]] = stablehlo.subtract %[[STORAGE]], %[[ZP]]
// CHECK: %[[MOVED:.+]] = "stablehlo.collective_permute"(%[[SENT]])
// CHECK: %[[RECEIVED:.+]] = stablehlo.add %[[MOVED]], %[[ZP]]
// CHECK: stablehlo.bitcast_convert %[[RECEIVED]] : (tensor<2x3xi8>) -> tensor<2x3x!quant.uniform<i8:f32, 5.000000e-01:7>>
func.func @collective_permute_quantized(%a: tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:7>> {
  %0 = "stablehlo.collective_permute"(%a) {
    source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>
  return %0 : tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>
}

// -----

// A quantized all_to_all moves storage; every process receives.
// CHECK-LABEL: @all_to_all_quantized
// CHECK: %[[STORAGE:.+]] = stablehlo.bitcast_convert %{{.+}} : (tensor<4x6x!quant.uniform<i8:f32, 5.000000e-01:7>>) -> tensor<4x6xi8>
// CHECK-NOT: stablehlo.subtract
// CHECK: %[[MOVED:.+]] = "stablehlo.all_to_all"(%[[STORAGE]])
// CHECK: stablehlo.bitcast_convert %[[MOVED]] : (tensor<8x3xi8>) -> tensor<8x3x!quant.uniform<i8:f32, 5.000000e-01:7>>
func.func @all_to_all_quantized(%a: tensor<4x6x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<8x3x!quant.uniform<i8:f32, 0.5:7>> {
  %0 = "stablehlo.all_to_all"(%a) {
    split_dimension = 1 : i64, concat_dimension = 0 : i64, split_count = 2 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<4x6x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<8x3x!quant.uniform<i8:f32, 0.5:7>>
  return %0 : tensor<8x3x!quant.uniform<i8:f32, 0.5:7>>
}
