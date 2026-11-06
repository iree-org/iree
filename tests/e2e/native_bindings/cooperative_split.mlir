// Built with --iree-hal-cooperative-channel-split: the reversed replica group
// splits the default channel with the yieldable import, so both ranks can run
// on one host loop. Rank 1 is first in the group, so the gather puts its rows
// first on both ranks. Coarse fences keep the call from blocking on its own
// result while the peer has not gathered.
module @cooperative attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  func.func @run(%x: tensor<2x3xi32>) -> tensor<4x3xi32> attributes {iree.abi.model = "coarse-fences"} {
    %gathered = "stablehlo.all_gather"(%x) {all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>} : (tensor<2x3xi32>) -> tensor<4x3xi32>
    return %gathered : tensor<4x3xi32>
  }
}
