// RUN: iree-opt --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline="builtin.module(iree-stablehlo-preprocessing-specialize-composite-affinities)" \
// RUN:   %s | FileCheck %s

// Each placement gets its own copy of a shared helper; the unplaced caller
// keeps the original.
// CHECK-LABEL: func.func @main
// CHECK: call @on_cpu({{.+}}) <no_inline>
// CHECK: call @on_npu({{.+}}) <no_inline>
// CHECK: call @helper({{.+}}) :
// CHECK-NOT: no_inline
// CHECK: func.func private @on_cpu
// CHECK-SAME: stream.affinity = #hal.device.affinity<@cpu>
// CHECK: call @[[CPU_HELPER:[a-z0-9_]+]]({{.+}}) <no_inline>
// CHECK: func.func private @on_npu
// CHECK-SAME: stream.affinity = #hal.device.affinity<@npu>
// CHECK: call @[[NPU_HELPER:[a-z0-9_]+]]({{.+}}) <no_inline>
// CHECK: func.func private @helper(
// CHECK-NOT: stream.affinity
// CHECK-DAG: func.func private @[[CPU_HELPER]]({{.+}}) -> tensor<2x3xf32> attributes {stream.affinity = #hal.device.affinity<@cpu>}
// CHECK-DAG: func.func private @[[NPU_HELPER]]({{.+}}) -> tensor<2x3xf32> attributes {stream.affinity = #hal.device.affinity<@npu>}
func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = call @on_cpu(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %1 = call @on_npu(%0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %2 = call @helper(%1) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %2 : tensor<2x3xf32>
}
func.func private @on_cpu(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  %0 = call @helper(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @on_npu(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@npu>} {
  %0 = call @helper(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @helper(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.negate %arg0 : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// -----

// An explicitly placed callee keeps its own placement, and its helpers follow
// it.
// CHECK-LABEL: func.func private @outer
// CHECK: call @inner({{.+}}) <no_inline>
// CHECK: func.func private @inner
// CHECK-SAME: stream.affinity = #hal.device.affinity<@cpu>
// CHECK: call @[[CPU_HELPER:[a-z0-9_]+]]({{.+}}) <no_inline>
// CHECK: func.func private @[[CPU_HELPER]]({{.+}}) -> tensor<2x3xf32> attributes {stream.affinity = #hal.device.affinity<@cpu>}
// CHECK-NOT: #hal.device.affinity<@npu>}
func.func private @outer(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@npu>} {
  %0 = call @inner(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @inner(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  %0 = call @helper(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @helper(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.negate %arg0 : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// -----

// A recursive helper gets one copy, which calls itself.
// CHECK-LABEL: func.func private @recursive
// CHECK: call @[[CPU_HELPER:[a-z0-9_]+]]({{.+}}) <no_inline>
// CHECK: func.func private @[[CPU_HELPER]](
// CHECK-SAME: stream.affinity = #hal.device.affinity<@cpu>
// CHECK: call @[[CPU_HELPER]]({{.+}}) <no_inline>
func.func private @recursive(%arg0: tensor<2x3xf32>, %arg1: i1) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  %0 = call @helper(%arg0, %arg1) : (tensor<2x3xf32>, i1) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @helper(%arg0: tensor<2x3xf32>, %arg1: i1) -> tensor<2x3xf32> {
  %0 = scf.if %arg1 -> tensor<2x3xf32> {
    %1 = func.call @helper(%arg0, %arg1) : (tensor<2x3xf32>, i1) -> tensor<2x3xf32>
    scf.yield %1 : tensor<2x3xf32>
  } else {
    scf.yield %arg0 : tensor<2x3xf32>
  }
  return %0 : tensor<2x3xf32>
}

// -----

// Scalar imports do not carry device-resident values.
// CHECK-LABEL: func.func private @imports
// CHECK: call @scalar({{.+}}) :
// CHECK: func.func private @scalar(i32) -> i32{{$}}
func.func private @imports(%arg0: i32) -> i32
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  %0 = call @scalar(%arg0) : (i32) -> i32
  return %0 : i32
}
func.func private @scalar(i32) -> i32

// -----

// Tensor native imports need a streamable ABI contract as well as placement.
func.func private @native_tensor(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  // expected-error @+1 {{opaque tensor call in placed computation}}
  %0 = call @streamable(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @streamable(tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {iree.abi.streamable}

// -----

// Tuples are flattened at placed boundaries, which the inliner keeps.
// CHECK-LABEL: func.func @tuples
// CHECK-SAME: (%[[A:.+]]: tensor<2x3xf32>, %[[B:.+]]: tensor<4x5xi32>)
// CHECK: call @carrier(%[[A]], %[[B]]) <no_inline> : (tensor<2x3xf32>, tensor<4x5xi32>) -> tensor<2x3xf32>
// CHECK: func.func private @carrier(%[[CA:.+]]: tensor<2x3xf32>, %[[CB:.+]]: tensor<4x5xi32>) -> tensor<2x3xf32>
// CHECK-SAME: stream.affinity = #hal.device.affinity<@cpu>
// CHECK: call @[[CPU_HELPER:[a-z0-9_]+]](%[[CA]], %[[CB]]) <no_inline>
// CHECK: func.func private @[[CPU_HELPER]](%{{.+}}: tensor<2x3xf32>, %{{.+}}: tensor<4x5xi32>) -> tensor<2x3xf32>
// CHECK-SAME: stream.affinity = #hal.device.affinity<@cpu>
func.func @tuples(%arg0: tensor<2x3xf32>, %arg1: tensor<4x5xi32>) -> tensor<2x3xf32> {
  %0 = stablehlo.tuple %arg0, %arg1 : tuple<tensor<2x3xf32>, tensor<4x5xi32>>
  %1 = call @carrier(%0) : (tuple<tensor<2x3xf32>, tensor<4x5xi32>>) -> tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}
func.func private @carrier(%arg0: tuple<tensor<2x3xf32>, tensor<4x5xi32>>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  %0 = call @helper(%arg0) : (tuple<tensor<2x3xf32>, tensor<4x5xi32>>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @helper(%arg0: tuple<tensor<2x3xf32>, tensor<4x5xi32>>) -> tensor<2x3xf32> {
  %0 = stablehlo.get_tuple_element %arg0[0] : (tuple<tensor<2x3xf32>, tensor<4x5xi32>>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// -----

func.func private @on_cpu(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  // expected-error @+1 {{opaque tensor call in placed computation}}
  %0 = call @opaque(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @opaque(tensor<2x3xf32>) -> tensor<2x3xf32>

// -----

func.func private @on_cpu(%arg0: tensor<2x3xf32>,
                          %arg1: (tensor<2x3xf32>) -> tensor<2x3xf32>)
    -> tensor<2x3xf32>
    attributes {stream.affinity = #hal.device.affinity<@cpu>} {
  // expected-error @+1 {{indirect call in placed computation}}
  %0 = call_indirect %arg1(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
