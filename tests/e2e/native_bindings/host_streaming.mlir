// Runs StableHLO infeed, outfeed and host send/recv against the reference
// `stablehlo_io` module. The token-only transfers carry empty lists.
module {
  func.func public @step(%x: tensor<2x3xf32>, %offsets: tensor<3x4xi32>)
      -> (tensor<2x3xf32>, tensor<3x4xi32>) {
    %token = stablehlo.after_all : !stablehlo.token
    %in:3 = "stablehlo.infeed"(%token) {infeed_config = "inputs"}
        : (!stablehlo.token) -> (tensor<2x3xf32>, tensor<3x4xi32>, !stablehlo.token)
    %t0 = "stablehlo.infeed"(%in#2) {infeed_config = "tick"}
        : (!stablehlo.token) -> !stablehlo.token
    %sum = stablehlo.add %x, %in#0 : tensor<2x3xf32>
    %shifted = stablehlo.add %offsets, %in#1 : tensor<3x4xi32>
    %t1 = "stablehlo.outfeed"(%sum, %shifted, %t0) {outfeed_config = "sums"}
        : (tensor<2x3xf32>, tensor<3x4xi32>, !stablehlo.token) -> !stablehlo.token
    %t2 = "stablehlo.outfeed"(%t1) {outfeed_config = "tock"}
        : (!stablehlo.token) -> !stablehlo.token
    %t3 = "stablehlo.send"(%sum, %t2) {
      channel_handle = #stablehlo.channel_handle<handle = 7, type = 2>,
      is_host_transfer = true
    } : (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
    %scale:2 = "stablehlo.recv"(%t3) {
      channel_handle = #stablehlo.channel_handle<handle = 8, type = 3>,
      is_host_transfer = true
    } : (!stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token)
    %scaled = stablehlo.multiply %sum, %scale#0 : tensor<2x3xf32>
    return %scaled, %shifted : tensor<2x3xf32>, tensor<3x4xi32>
  }

  // A public token is a fence in the ABI; the entry waits on it before the
  // ordered outfeed.
  func.func public @ordered_tock(%token: !stablehlo.token) -> !stablehlo.token {
    %done = "stablehlo.outfeed"(%token) {outfeed_config = "ordered"}
        : (!stablehlo.token) -> !stablehlo.token
    return %done : !stablehlo.token
  }

  // Four token-only outfeeds, each after the previous; with coarse fences the
  // call returns once they are admitted.
  func.func public @loop_four() attributes {iree.abi.model = "coarse-fences"} {
    %token = stablehlo.create_token : !stablehlo.token
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %c4 = stablehlo.constant dense<4> : tensor<i32>
    %r:2 = stablehlo.while(%i = %c0, %t = %token) : tensor<i32>, !stablehlo.token
    cond {
      %lt = stablehlo.compare LT, %i, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %lt : tensor<i1>
    } do {
      %done = "stablehlo.outfeed"(%t) {outfeed_config = "loop"}
          : (!stablehlo.token) -> !stablehlo.token
      %next = stablehlo.add %i, %c1 : tensor<i32>
      stablehlo.return %next, %done : tensor<i32>, !stablehlo.token
    }
    return
  }

  // Six independent receives; the loop token joins each into the last, so two
  // summaries carry the oldest receive until it is reached.
  func.func public @receive_loop() attributes {iree.abi.model = "coarse-fences"} {
    %token = stablehlo.create_token : !stablehlo.token
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %c6 = stablehlo.constant dense<6> : tensor<i32>
    %r:2 = stablehlo.while(%i = %c0, %t = %token) : tensor<i32>, !stablehlo.token
    cond {
      %lt = stablehlo.compare LT, %i, %c6 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %lt : tensor<i1>
    } do {
      %fresh = stablehlo.create_token : !stablehlo.token
      %in = "stablehlo.infeed"(%fresh) {infeed_config = "rx"}
          : (!stablehlo.token) -> !stablehlo.token
      %joined = stablehlo.after_all %t, %in : !stablehlo.token
      %next = stablehlo.add %i, %c1 : tensor<i32>
      stablehlo.return %next, %joined : tensor<i32>, !stablehlo.token
    }
    return
  }

  // As @loop_four for |n| iterations. Reading |n| waits on the call's wait
  // fence on the host.
  func.func public @loop_outfeeds(%n: tensor<i32>)
      attributes {iree.abi.model = "coarse-fences"} {
    %token = stablehlo.create_token : !stablehlo.token
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %r:2 = stablehlo.while(%i = %c0, %t = %token) : tensor<i32>, !stablehlo.token
    cond {
      %lt = stablehlo.compare LT, %i, %n : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %lt : tensor<i1>
    } do {
      %done = "stablehlo.outfeed"(%t) {outfeed_config = "loop"}
          : (!stablehlo.token) -> !stablehlo.token
      %next = stablehlo.add %i, %c1 : tensor<i32>
      stablehlo.return %next, %done : tensor<i32>, !stablehlo.token
    }
    return
  }
}
