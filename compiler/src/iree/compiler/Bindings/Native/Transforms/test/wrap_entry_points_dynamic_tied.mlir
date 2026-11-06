// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-abi-wrap-entry-points{invocation-model=coarse-fences})' %s | FileCheck %s

module {
  util.func private @mutate(%input: tensor<?x?xi32>) -> (%input {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
  util.func public @caller(%input: tensor<?x?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %result = util.call @mutate(%input) : (tensor<?x?xi32>) -> %input
    util.return %input, %result : tensor<?x?xi32>, tensor<?x?xi32>
  }
}

// The private import wrapper prepares dynamic input storage using the source
// shape, while the imported result dimensions come from the returned view.
// CHECK-LABEL: util.func private @_mutate(
// CHECK: %[[D0:.+]] = tensor.dim %arg0, %{{.+}} : tensor<?x?xi32>
// CHECK: %[[D1:.+]] = tensor.dim %arg0, %{{.+}} : tensor<?x?xi32>
// CHECK: %[[PREPARED:.+]] = hal.tensor.prepare_write %arg0 : tensor<?x?xi32>{%[[D0]], %[[D1]]} to tensor<?x?xi32>
// CHECK: %[[BARRIER:.+]] = hal.tensor.barrier join(%[[PREPARED]] : tensor<?x?xi32>)
// CHECK: %[[VIEW:.+]] = hal.tensor.export %[[BARRIER]] : tensor<?x?xi32>{%[[D0]], %[[D1]]} -> !hal.buffer_view
// CHECK: %[[CALL:.+]] = util.call @mutate(%[[VIEW]], %{{.+}}, %{{.+}}) : (!hal.buffer_view, !hal.fence, !hal.fence) -> %[[VIEW]]
// CHECK: %[[R0:.+]] = hal.buffer_view.dim<%[[CALL]] : !hal.buffer_view>[0] : index
// CHECK: %[[R1:.+]] = hal.buffer_view.dim<%[[CALL]] : !hal.buffer_view>[1] : index
// CHECK: hal.tensor.import wait(%{{.+}}) => consume %[[CALL]] : !hal.buffer_view -> tensor<?x?xi32>{%[[R0]], %[[R1]]}

// -----

module {
  util.func private @repeat(%input: tensor<?x?xi32>) -> (%input {iree.abi.affinity = #hal.device.affinity<@dev_a>}, %input {iree.abi.affinity = #hal.device.affinity<@dev_b>}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
}

// Each result has its own dimensions and placement, but only one import owns
// the allocation. The second view remains tied to that common tensor source.
// CHECK-LABEL: util.func private @_repeat(
// CHECK: %[[RESULTS:.+]]:2 = util.call @repeat
// CHECK: %[[IMPORTED:.+]] = hal.tensor.import on(#hal.device.affinity<@dev_a>) wait(%{{.+}}) => consume %[[RESULTS]]#0
// CHECK: %[[D0:.+]] = hal.buffer_view.dim<%[[RESULTS]]#1 : !hal.buffer_view>[0]
// CHECK: %[[D1:.+]] = hal.buffer_view.dim<%[[RESULTS]]#1 : !hal.buffer_view>[1]
// CHECK: %[[VIEW:.+]] = flow.tensor.reshape %[[IMPORTED]]
// CHECK-SAME: tensor<?x?xi32>{%[[D0]], %[[D1]]}
// CHECK: %[[PLACED:.+]] = flow.tensor.transfer %[[VIEW]]
// CHECK-SAME: #hal.device.affinity<@dev_b>
// CHECK-NOT: hal.tensor.import
// CHECK: util.return %[[IMPORTED]], %[[PLACED]]
