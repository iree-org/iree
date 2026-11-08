// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-util-test-conversion{structural-conversion=false})' %s | FileCheck %s

// CHECK-LABEL: util.func private @private_func
// CHECK: util.return
func.func private @private_func() -> () {
  return
}

// -----
// CHECK-LABEL: util.func public @noinline_func
// CHECK: inlining_policy = #util.inline.never
func.func @noinline_func() -> () attributes {noinline} {
  return
}

// -----
// CHECK-LABEL: util.func public @nosideeffects_func
// CHECK: nosideeffects
func.func @nosideeffects_func() -> () attributes {nosideeffects} {
  return
}

// -----
// CHECK-LABEL: util.func public @source_declaration
// CHECK-SAME: iree.abi.declaration = "sync func @source_declaration(%input0: tuple<tensor<2x3xf32>>) -> ()"
func.func @source_declaration(%arg0: tensor<2x3xf32>) -> () attributes {iree.abi.declaration = "sync func @source_declaration(%input0: tuple<tensor<2x3xf32>>) -> ()"} {
  return
}

// -----
// CHECK-LABEL: util.func public @native_abi_completion
// CHECK-SAME: iree.abi.await_completion
// CHECK-SAME: iree.abi.model = "coarse-fences"
func.func @native_abi_completion() -> () attributes {
  iree.abi.model = "coarse-fences",
  iree.abi.await_completion
} {
  return
}

// -----
// An import already in native ABI form keeps the marker that stops the ABI
// wrapping it again.
// CHECK-LABEL: util.func private @native.submit
// CHECK-SAME: iree.abi.stub
func.func private @native.submit(!util.buffer, !hal.fence, !hal.fence) -> !util.list<?> attributes {iree.abi.stub}
