module {
  func.func private @effects.complete(tensor<4xi32>) -> tensor<4xi32> attributes {
    iree.abi.model = "coarse-fences", iree.abi.await_completion
  }
  func.func private @effects.complete_fail(tensor<4xi32>) -> tensor<4xi32> attributes {
    iree.abi.model = "coarse-fences", iree.abi.await_completion
  }
  func.func private @effects.mark(i32) attributes {iree.abi.model = "coarse-fences"}

  func.func public @dead_result_then_effect(%input: tensor<4xi32>) -> tensor<4xi32> {
    %unused = func.call @effects.complete(%input) : (tensor<4xi32>) -> tensor<4xi32>
    %tag = arith.constant 9 : i32
    func.call @effects.mark(%tag) : (i32) -> ()
    return %input : tensor<4xi32>
  }
  func.func public @fail_then_effect(%input: tensor<4xi32>) -> tensor<4xi32> {
    %unused = func.call @effects.complete_fail(%input) : (tensor<4xi32>) -> tensor<4xi32>
    %tag = arith.constant 11 : i32
    func.call @effects.mark(%tag) : (i32) -> ()
    return %input : tensor<4xi32>
  }
  func.func public @void_fail_then_effect(%input: tensor<4xi32>) -> tensor<4xi32> {
    %failure = arith.constant -2 : i32
    func.call @effects.mark(%failure) : (i32) -> ()
    %later = arith.constant 12 : i32
    func.call @effects.mark(%later) : (i32) -> ()
    return %input : tensor<4xi32>
  }
}
