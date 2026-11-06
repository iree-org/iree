// RUN: not iree-opt --iree-stablehlo-to-iree-input --mlir-print-ir-after-failure %s 2>&1 | FileCheck %s

// One bad reference rewrites no collective, including the valid one before it.
// CHECK: error: 'stablehlo.all_reduce' op replica_groups mesh @not_a_mesh carries no mesh or stablehlo.mesh attribute
// CHECK: IR Dump After
// CHECK: replica_group_mesh_axes<mesh = @mesh
// CHECK: replica_group_mesh_axes<mesh = @not_a_mesh
func.func private @mesh() attributes {stablehlo.mesh = #stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = "x", size = 2>, #stablehlo.mesh_axis<name = "y", size = 3>]>}
func.func private @not_a_mesh()
func.func @mixed_valid_invalid(%input: tensor<2x4xi32>) -> (tensor<2x4xi32>, tensor<2x4xi32>) {
  %valid = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        use_global_device_ids,
        replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh,
          axes = [#stablehlo.axis_ref<name = "x">]>}
      : (tensor<2x4xi32>) -> tensor<2x4xi32>
  %invalid = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
        use_global_device_ids,
        replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @not_a_mesh,
          axes = [#stablehlo.axis_ref<name = "x">]>}
      : (tensor<2x4xi32>) -> tensor<2x4xi32>
  return %valid, %invalid : tensor<2x4xi32>, tensor<2x4xi32>
}
