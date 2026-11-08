// RUN: iree-compile --compile-to=input --split-input-file %s | FileCheck %s

// A quantized broadcast moves storage values; a rank outside every group holds
// the zero point.
// CHECK-LABEL: util.func public @broadcast_quantized
// CHECK: arith.subi %{{.+}}, %c7_i8 : i8
// CHECK: flow.collective.all_reduce sum, ui8, {{.+}} : (tensor<2x3xi8>, tensor<2x3xi8>, !flow.channel)
// CHECK: arith.addi %{{.+}}, %c7_i8 : i8
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {
func.func @broadcast_quantized(%a: tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:7>> {
  %0 = "stablehlo.collective_broadcast"(%a) {
    replica_groups = dense<[[1, 2]]> : tensor<1x2xi64>
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>
  return %0 : tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>
}
}

// -----

// A quantized gather moves storage values.
// CHECK-LABEL: util.func public @all_gather_quantized
// CHECK: flow.collective.all_gather si8, {{.+}} : (tensor<4x3xi8>, tensor<2x3xi8>, !flow.channel)
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
func.func @all_gather_quantized(%a: tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<4x3x!quant.uniform<i8:f32, 0.5:7>> {
  %0 = "stablehlo.all_gather"(%a) {all_gather_dim = 0 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>) -> tensor<4x3x!quant.uniform<i8:f32, 0.5:7>>
  return %0 : tensor<4x3x!quant.uniform<i8:f32, 0.5:7>>
}
}

// -----

// A variadic broadcast with run-time roots moves its quantized operand as
// storage; the float operand moves as it is.
// CHECK-LABEL: util.func public @variadic_dynamic_root_quantized
// CHECK: flow.collective.all_reduce sum, ui8, {{.+}} : (tensor<2x3xi8>, tensor<2x3xi8>, !flow.channel)
// CHECK: flow.collective.all_reduce sum, ui32, {{.+}} : (tensor<4xi32>, tensor<4xi32>, !flow.channel)
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {
func.func @variadic_dynamic_root_quantized(%a: tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>, %b: tensor<4xf32>, %roots: tensor<2xi32>) -> (tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>, tensor<4xf32>) {
  %0:2 = "stablehlo.collective_broadcast"(%a, %b, %roots) {
    replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
    has_dynamic_root
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>, tensor<4xf32>, tensor<2xi32>) -> (tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>, tensor<4xf32>)
  return %0#0, %0#1 : tensor<2x3x!quant.uniform<i8:f32, 0.5:7>>, tensor<4xf32>
}
}

// -----

// A quantized all_reduce gathers storage values and folds them with the
// requantizing reducer.
// CHECK-LABEL: util.func public @all_reduce_add
// CHECK: flow.collective.all_gather si8, {{.+}} : (tensor<?x2x3xi8>, tensor<1x2x3xi8>, !flow.channel)
// CHECK-NOT: flow.collective.all_reduce
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
func.func @all_reduce_add(%a: tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:17>> {
  %0 = "stablehlo.all_reduce"(%a) ({
  ^bb0(%x: tensor<!quant.uniform<i8:f32, 1.0:17>>, %y: tensor<!quant.uniform<i8:f32, 1.0:17>>):
    %1 = stablehlo.add %x, %y : tensor<!quant.uniform<i8:f32, 1.0:17>>
    stablehlo.return %1 : tensor<!quant.uniform<i8:f32, 1.0:17>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>
  return %0 : tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>
}
}

// -----

// A quantized reduce_scatter reduces through the same gather and fold.
// CHECK-LABEL: util.func public @reduce_scatter_add
// CHECK: flow.collective.all_gather si8, {{.+}} : (tensor<?x4x3xi8>, tensor<1x4x3xi8>, !flow.channel)
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
func.func @reduce_scatter_add(%a: tensor<4x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:17>> {
  %0 = "stablehlo.reduce_scatter"(%a) ({
  ^bb0(%x: tensor<!quant.uniform<i8:f32, 1.0:17>>, %y: tensor<!quant.uniform<i8:f32, 1.0:17>>):
    %1 = stablehlo.add %x, %y : tensor<!quant.uniform<i8:f32, 1.0:17>>
    stablehlo.return %1 : tensor<!quant.uniform<i8:f32, 1.0:17>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, scatter_dimension = 0 : i64} : (tensor<4x3x!quant.uniform<i8:f32, 1.0:17>>) -> tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>
  return %0 : tensor<2x3x!quant.uniform<i8:f32, 1.0:17>>
}
}
