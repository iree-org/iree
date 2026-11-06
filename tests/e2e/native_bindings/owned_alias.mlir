module {
  func.func private @native_alias.produce(%arg0: tensor<4xi32>) -> (tensor<4xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  func.func private @native_alias.mutate(%arg0: tensor<4xi32>) -> (tensor<4xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  func.func private @native_alias.mutate_fail(%arg0: tensor<4xi32>) -> (tensor<4xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  func.func private @native_alias.mark(%arg0: i32) attributes {iree.abi.model = "coarse-fences"}
  func.func private @native_alias.repeat(%input: tensor<4xi32>) -> (tensor<4xi32> {iree.abi.tied = 0 : i64}, tensor<4xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  func.func private @native_alias.multi(%prefix: i32, %input: tensor<4xi32>, %sibling: tensor<2xi32>) -> (tensor<4xi32> {iree.abi.tied = 1 : i64}, tensor<2xi32>, i32) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  func.func private @native_alias.reshape_repeat(%input: tensor<?x?xi32>) -> (tensor<?x?xi32> {iree.abi.tied = 0 : i64}, tensor<?x?xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  func.func private @native_alias.reshape_mutate(%input: tensor<?x?xi32>) -> (tensor<?x?xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

  func.func public @run_delayed(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %snapshot = func.call @native_alias.produce(%input) : (tensor<4xi32>) -> tensor<4xi32>
    %result = func.call @native_alias.mutate(%snapshot) : (tensor<4xi32>) -> tensor<4xi32>
    %tag = arith.constant 9 : i32
    func.call @native_alias.mark(%tag) : (i32) -> ()
    return %input, %snapshot, %result : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }

  func.func public @run_fail(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %snapshot = func.call @native_alias.produce(%input) : (tensor<4xi32>) -> tensor<4xi32>
    %result = func.call @native_alias.mutate_fail(%snapshot) : (tensor<4xi32>) -> tensor<4xi32>
    %tag = arith.constant 11 : i32
    func.call @native_alias.mark(%tag) : (i32) -> ()
    return %input, %snapshot, %result : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }

  func.func public @run_repeat(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %outputs:2 = func.call @native_alias.repeat(%input) : (tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    return %input, %outputs#0, %outputs#1 : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }

  // Updating one returned value must preserve the other aliased result.
  func.func public @run_repeat_update(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %outputs:2 = func.call @native_alias.repeat(%input) : (tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    %patch = stablehlo.constant dense<99> : tensor<1xi32>
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %updated = stablehlo.dynamic_update_slice %outputs#0, %patch, %zero : (tensor<4xi32>, tensor<1xi32>, tensor<i32>) -> tensor<4xi32>
    return %input, %updated, %outputs#1 : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }

  func.func public @run_multi(%input: tensor<4xi32>, %sibling: tensor<2xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<2xi32>, i32) {
    %prefix = arith.constant 7 : i32
    %outputs:3 = func.call @native_alias.multi(%prefix, %input, %sibling) : (i32, tensor<4xi32>, tensor<2xi32>) -> (tensor<4xi32>, tensor<2xi32>, i32)
    return %input, %outputs#0, %outputs#1, %outputs#2 : tensor<4xi32>, tensor<4xi32>, tensor<2xi32>, i32
  }

  // Both native results share storage, with shapes 2x3 and 3x2. A tensor
  // update of the first result must preserve the second result's snapshot.
  func.func public @run_dynamic_repeat(%input: tensor<?x?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>) {
    %outputs:2 = func.call @native_alias.reshape_repeat(%input) : (tensor<?x?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>)
    %patch = stablehlo.constant dense<99> : tensor<1x1xi32>
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %updated = stablehlo.dynamic_update_slice %outputs#0, %patch, %zero, %zero : (tensor<?x?xi32>, tensor<1x1xi32>, tensor<i32>, tensor<i32>) -> tensor<?x?xi32>
    return %input, %updated, %outputs#1 : tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>
  }

  func.func public @run_dynamic(%input: tensor<?x?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %result = func.call @native_alias.reshape_mutate(%input) : (tensor<?x?xi32>) -> tensor<?x?xi32>
    return %input, %result : tensor<?x?xi32>, tensor<?x?xi32>
  }
}
