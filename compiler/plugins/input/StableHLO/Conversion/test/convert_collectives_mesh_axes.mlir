// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-stablehlo-legalize-custom-calls),iree-stablehlo-to-iree-input,cse)' \
// RUN:   %s | FileCheck %s

// Mesh axes name the same process groups as their dense form: the x axis of a
// 2x3 mesh with permuted device ids groups [[3, 0], [4, 1], [5, 2]].
// CHECK-LABEL: @all_reduce_inline_mesh
// CHECK: %[[RANK:.+]] = flow.channel.rank
// CHECK: %[[COLOR:.+]] = util.switch index from [%c0, %c1, %c2, %c0, %c1, %c2] at %[[RANK]] else %c-1
// CHECK: %[[KEY:.+]] = util.switch index from [%c1, %c1, %c1, %c0, %c0, %c0] at %[[RANK]] else %c-1
// CHECK: %[[CHANNEL:.+]] = flow.channel.split %{{.+}}, %[[COLOR]], %[[KEY]]
// CHECK: flow.collective.all_reduce sum, si32, %{{.+}}, %{{.+}}, %[[CHANNEL]]
func.func @all_reduce_inline_mesh(%input: tensor<2x4xi32>) -> tensor<2x4xi32> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        use_global_device_ids,
        replica_groups = #stablehlo.replica_group_mesh_axes<
          mesh = #stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = "x", size = 2>,
                                         #stablehlo.mesh_axis<name = "y", size = 3>],
                                 device_ids = dense<[3, 4, 5, 0, 1, 2]> : tensor<6xi64>>,
          axes = [#stablehlo.axis_ref<name = "x">]>}
      : (tensor<2x4xi32>) -> tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}

// -----

// The y axis of a 2x3 mesh groups [[0, 1, 2], [3, 4, 5]].
// CHECK-LABEL: @all_gather_inline_mesh
// CHECK: %[[RANK:.+]] = flow.channel.rank
// CHECK: %[[COLOR:.+]] = util.switch index from [%c0, %c0, %c0, %c1, %c1, %c1] at %[[RANK]] else %c-1
// CHECK: %[[KEY:.+]] = util.switch index from [%c0, %c1, %c2, %c0, %c1, %c2] at %[[RANK]] else %c-1
// CHECK: %[[CHANNEL:.+]] = flow.channel.split %{{.+}}, %[[COLOR]], %[[KEY]]
// CHECK: flow.collective.all_gather f32, %{{.+}}, %{{.+}}, %[[CHANNEL]]
func.func @all_gather_inline_mesh(%input: tensor<2x4xf32>) -> tensor<2x12xf32> {
  %out = "stablehlo.all_gather"(%input) {
      all_gather_dim = 1 : i64,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      use_global_device_ids,
      replica_groups = #stablehlo.replica_group_mesh_axes<
        mesh = #stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = "x", size = 2>,
                                       #stablehlo.mesh_axis<name = "y", size = 3>]>,
        axes = [#stablehlo.axis_ref<name = "y">]>}
      : (tensor<2x4xf32>) -> tensor<2x12xf32>
  return %out : tensor<2x12xf32>
}

// -----

// A symbol carrying stablehlo.mesh, as StableHLO's interpreter and
// compatibility expander resolve it.
// CHECK-LABEL: @all_reduce_symbolic_mesh
// CHECK: util.switch index from [%c0, %c1, %c2, %c0, %c1, %c2]
func.func private @mesh() attributes {stablehlo.mesh = #stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = "x", size = 2>, #stablehlo.mesh_axis<name = "y", size = 3>], device_ids = dense<[3, 4, 5, 0, 1, 2]> : tensor<6xi64>>}
func.func @all_reduce_symbolic_mesh(%input: tensor<2x4xi32>) -> tensor<2x4xi32> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        use_global_device_ids,
        replica_groups = #stablehlo.replica_group_mesh_axes<
          mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>}
      : (tensor<2x4xi32>) -> tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}

// -----

func.func private @not_a_mesh()
func.func @all_reduce_symbol_without_mesh(%input: tensor<2x4xi32>) -> tensor<2x4xi32> {
  // expected-error @+1 {{replica_groups mesh @not_a_mesh carries no mesh or stablehlo.mesh}}
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        use_global_device_ids,
        replica_groups = #stablehlo.replica_group_mesh_axes<
          mesh = @not_a_mesh, axes = [#stablehlo.axis_ref<name = "x">]>}
      : (tensor<2x4xi32>) -> tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}

// -----

func.func private @mesh() attributes {stablehlo.mesh = #stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = "x", size = 2>, #stablehlo.mesh_axis<name = "y", size = 3>]>}
func.func @all_reduce_symbolic_unknown_axis(%input: tensor<2x4xi32>) -> tensor<2x4xi32> {
  // expected-error @+1 {{axis 'z' not found in mesh}}
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        use_global_device_ids,
        replica_groups = #stablehlo.replica_group_mesh_axes<
          mesh = @mesh, axes = [#stablehlo.axis_ref<name = "z">]>}
      : (tensor<2x4xi32>) -> tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}
