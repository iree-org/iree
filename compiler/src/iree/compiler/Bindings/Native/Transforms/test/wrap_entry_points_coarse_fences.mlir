// RUN: iree-opt --pass-pipeline='builtin.module(iree-abi-wrap-entry-points{invocation-model=coarse-fences})' --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: not iree-opt --pass-pipeline='builtin.module(iree-abi-wrap-entry-points{invocation-model=coarse-fences})' --split-input-file --mlir-print-ir-after-failure %s 2>&1 | FileCheck %s --check-prefix=ATOMIC

// ATOMIC: util.func private @importValidBeforeMalformed
// ATOMIC-NOT: util.func private @_importValidBeforeMalformed
// ATOMIC: util.func private @importMalformedAfterValid
// ATOMIC-NOT: util.func private @_importMalformedAfterValid

// CHECK-LABEL: util.func public @asyncEntry(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[ARG1:.+]]: !hal.buffer_view, %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence
//  CHECK-SAME: -> (
//  CHECK-SAME:   !hal.buffer_view, !hal.buffer_view
//  CHECK-SAME: ) attributes {
//  CHECK-SAME:   iree.abi.stub
//  CHECK-SAME:   iree.reflection =
//  CHECK-SAME:       iree.abi.model = "coarse-fences"
//  CHECK-SAME: } {
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[ARG1_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG1]] "input1" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[RESULT_TENSORS:.+]]:2 = util.call @_asyncEntry(%[[ARG0_TENSOR]], %[[ARG1_TENSOR]])
//  CHECK-NEXT:   %[[READY_TENSORS:.+]]:2 = hal.tensor.barrier join(%[[RESULT_TENSORS]]#0, %[[RESULT_TENSORS]]#1 : tensor<4xf32>, tensor<4xf32>) => %[[SIGNAL]] : !hal.fence
//  CHECK-NEXT:   %[[RET0_VIEW:.+]] = hal.tensor.export %[[READY_TENSORS]]#0 "output0" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   %[[RET1_VIEW:.+]] = hal.tensor.export %[[READY_TENSORS]]#1 "output1" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET0_VIEW]], %[[RET1_VIEW]] : !hal.buffer_view, !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_asyncEntry(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @asyncEntry(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %0 = arith.addf %arg0, %arg1 : tensor<4xf32>
  %1 = arith.addf %0, %arg0 : tensor<4xf32>
  util.return %0, %1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// CHECK-LABEL: util.func public @bareFunc
//  CHECK-SAME: (%[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence)
//       CHECK:   util.call @_bareFunc()
//  CHECK-NEXT:   hal.fence.signal<%[[SIGNAL]] : !hal.fence>
//  CHECK-NEXT:   util.return

// CHECK-LABEL: util.func private @_bareFunc(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @bareFunc() {
  util.return
}

// -----

// CHECK-LABEL: util.func public @primitiveArgOnly
//  CHECK-SAME: (%[[ARG0:.+]]: i32, %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence)
//  CHECK-NEXT:   util.call @_primitiveArgOnly(%[[ARG0]])
//  CHECK-NEXT:   hal.fence.signal<%[[SIGNAL]] : !hal.fence>
//  CHECK-NEXT:   util.return

// CHECK-LABEL: util.func private @_primitiveArgOnly(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @primitiveArgOnly(%arg0: i32) {
  %0 = arith.addi %arg0, %arg0 : i32
  util.optimization_barrier %0 : i32
  util.return
}

// -----

// CHECK-LABEL: util.func public @tensorArgOnly
//  CHECK-SAME: (%[[ARG0:.+]]: !hal.buffer_view, %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence)
//       CHECK:   %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   util.call @_tensorArgOnly(%[[ARG0_TENSOR]])
//  CHECK-NEXT:   hal.fence.signal<%[[SIGNAL]] : !hal.fence>
//  CHECK-NEXT:   util.return

// CHECK-LABEL: util.func private @_tensorArgOnly(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @tensorArgOnly(%arg0: tensor<4xf32>) {
  %0 = arith.addf %arg0, %arg0 : tensor<4xf32>
  util.optimization_barrier %0 : tensor<4xf32>
  util.return
}

// -----

// CHECK-LABEL: util.func public @primitiveResultOnly
//  CHECK-SAME: (%[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence) -> i32
//  CHECK-NEXT:   %[[RESULT:.+]] = util.call @_primitiveResultOnly()
//  CHECK-NEXT:   hal.fence.signal<%[[SIGNAL]] : !hal.fence>
//  CHECK-NEXT:   util.return %[[RESULT]]

// CHECK-LABEL: util.func private @_primitiveResultOnly(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @primitiveResultOnly() -> i32 {
  %0 = arith.constant 8 : i32
  %1 = util.optimization_barrier %0 : i32
  util.return %1 : i32
}

// -----

// CHECK-LABEL: util.func public @tensorResultOnly
//  CHECK-SAME: (%[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence) -> !hal.buffer_view
//  CHECK-NEXT:   %[[RESULT_TENSOR:.+]] = util.call @_tensorResultOnly()
//  CHECK-NEXT:   %[[READY_TENSOR:.+]] = hal.tensor.barrier join(%[[RESULT_TENSOR]] : tensor<4xf32>) => %[[SIGNAL]] : !hal.fence
//  CHECK-NEXT:   %[[RESULT_VIEW:.+]] = hal.tensor.export %[[READY_TENSOR]]
//  CHECK-NEXT:   util.return %[[RESULT_VIEW]]

// CHECK-LABEL: util.func private @_tensorResultOnly(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @tensorResultOnly() -> tensor<4xf32> {
  %0 = arith.constant dense<[0.0, 1.0, 2.0, 3.0]> : tensor<4xf32>
  %1 = util.optimization_barrier %0 : tensor<4xf32>
  util.return %1 : tensor<4xf32>
}

// -----

// CHECK-LABEL: util.func public @outputStorage
//  CHECK-SAME: (%[[ARG0:.+]]: !hal.buffer_view, %[[ARG1:.+]]: !hal.buffer_view, %[[RET0:.+]]: !hal.buffer, %[[RET1:.+]]: !hal.buffer,
//  CHECK-SAME:  %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence)
//       CHECK: %[[RESULT_TENSORS:.+]]:2 = util.call @_outputStorage
//   CHECK-DAG: %[[RESULT_ALIAS0:.+]] = hal.tensor.alias wait(%[[WAIT]]) => %[[RESULT_TENSORS]]#0 : tensor<4xf32> to %[[RET0]] : !hal.buffer
//   CHECK-DAG: %[[RESULT_ALIAS1:.+]] = hal.tensor.alias wait(%[[WAIT]]) => %[[RESULT_TENSORS]]#1 : tensor<4xf32> to %[[RET1]] : !hal.buffer
//   CHECK-DAG: %[[READY_RESULTS:.+]]:2 = hal.tensor.barrier join(%[[RESULT_ALIAS0]], %[[RESULT_ALIAS1]] : tensor<4xf32>, tensor<4xf32>) => %[[SIGNAL]] : !hal.fence
//   CHECK-DAG: %[[EXPORT0:.+]] = hal.tensor.export %[[READY_RESULTS]]#0 "output0"
//   CHECK-DAG: %[[EXPORT1:.+]] = hal.tensor.export %[[READY_RESULTS]]#1 "output1"
//  CHECK-NEXT: util.return %[[EXPORT0]], %[[EXPORT1]]

// CHECK-LABEL: util.func private @_outputStorage(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @outputStorage(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %ret0: !hal.buffer {iree.abi.output = 0 : index}, %ret1: !hal.buffer {iree.abi.output = 1 : index}) -> (tensor<4xf32>, tensor<4xf32>) {
  %0 = arith.addf %arg0, %arg1 : tensor<4xf32>
  %1 = arith.addf %0, %arg0 : tensor<4xf32>
  util.return %0, %1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// Tests that imported functions with the coarse-fences execution model
// specified get wrapped with fences. Note that unlike exports controlled by
// compiler flags imports only get the fences when explicitly specified so as
// that is part of their ABI. Users can always manually specify the fences too
// though that's much more verbose.

// CHECK-LABEL: util.func private @import(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.fence, %arg3: !hal.fence) -> (!hal.buffer_view, !hal.buffer_view)
util.func private @import(tensor<?x2xi32>, tensor<?x3xi32>) -> (tensor<2x?xi32>, tensor<3x?xi32>) attributes {
  iree.abi.model = "coarse-fences",
  nosideeffects
}

// CHECK: util.func private @_import(%[[ARG0_TENSOR:.+]]: tensor<?x2xi32>, %[[ARG1_TENSOR:.+]]: tensor<?x3xi32>) -> (tensor<2x?xi32>, tensor<3x?xi32>)
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>

// Prepare fences and put a barrier on input arguments:
// CHECK:   %[[DEVICE:.+]] = hal.devices.get %{{.+}}
// CHECK:   %[[WAIT_FENCE:.+]] = hal.fence.create device(%[[DEVICE]]
// CHECK:   %[[ARG_BARRIER:.+]]:2 = hal.tensor.barrier join(%[[ARG0_TENSOR]], %[[ARG1_TENSOR]] : tensor<?x2xi32>, tensor<?x3xi32>) => %[[WAIT_FENCE]] : !hal.fence
// CHECK:   %[[SIGNAL_FENCE:.+]] = hal.fence.create device(%[[DEVICE]]

// Export input arguments to buffer views:
// CHECK:   %[[ARG0_DIM:.+]] = tensor.dim %[[ARG_BARRIER]]#0, %c0
// CHECK:   %[[ARG0_VIEW:.+]] = hal.tensor.export %[[ARG_BARRIER]]#0 : tensor<?x2xi32>{%[[ARG0_DIM]]} -> !hal.buffer_view
// CHECK:   %[[ARG1_DIM:.+]] = tensor.dim %[[ARG_BARRIER]]#1, %c0
// CHECK:   %[[ARG1_VIEW:.+]] = hal.tensor.export %[[ARG_BARRIER]]#1 : tensor<?x3xi32>{%[[ARG1_DIM]]} -> !hal.buffer_view

// Call the import:
// CHECK:   %[[RET_VIEWS:.+]]:2 = util.call @import(%[[ARG0_VIEW]], %[[ARG1_VIEW]], %[[WAIT_FENCE]], %[[SIGNAL_FENCE]]) : (!hal.buffer_view, !hal.buffer_view, !hal.fence, !hal.fence) -> (!hal.buffer_view, !hal.buffer_view)

// Import output results from buffer views:
// CHECK:   %[[RET0_DIM:.+]] = hal.buffer_view.dim<%[[RET_VIEWS]]#0 : !hal.buffer_view>[1]
// CHECK:   %[[RET0_TENSOR:.+]] = hal.tensor.import wait(%[[SIGNAL_FENCE]]) => %[[RET_VIEWS]]#0 : !hal.buffer_view -> tensor<2x?xi32>{%[[RET0_DIM]]}
// CHECK:   %[[RET1_DIM:.+]] = hal.buffer_view.dim<%[[RET_VIEWS]]#1 : !hal.buffer_view>[1]
// CHECK:   %[[RET1_TENSOR:.+]] = hal.tensor.import wait(%[[SIGNAL_FENCE]]) => %[[RET_VIEWS]]#1 : !hal.buffer_view -> tensor<3x?xi32>{%[[RET1_DIM]]}

// CHECK:   util.return %[[RET0_TENSOR]], %[[RET1_TENSOR]] : tensor<2x?xi32>, tensor<3x?xi32>
// CHECK: }

// CHECK: util.func private @caller(%[[ARG0_CALLER:.+]]: tensor<?x2xi32>, %[[ARG1_CALLER:.+]]: tensor<?x3xi32>)
util.func private @caller(%arg0: tensor<?x2xi32>, %arg1: tensor<?x3xi32>) -> (tensor<2x?xi32>, tensor<3x?xi32>) {
  // CHECK: %[[RESULTS:.+]]:2 = util.call @_import(%[[ARG0_CALLER]], %[[ARG1_CALLER]]) : (tensor<?x2xi32>, tensor<?x3xi32>) -> (tensor<2x?xi32>, tensor<3x?xi32>)
  %results:2 = util.call @import(%arg0, %arg1) : (tensor<?x2xi32>, tensor<?x3xi32>) -> (tensor<2x?xi32>, tensor<3x?xi32>)
  // CHECK-NEXT: util.return %[[RESULTS]]#0, %[[RESULTS]]#1
  util.return %results#0, %results#1 : tensor<2x?xi32>, tensor<3x?xi32>
}

// -----

// Tests that explicit import affinity specification is carried through to
// the marshaling ops.

util.global private @dev_a : !hal.device
util.global private @dev_b : !hal.device
util.global private @dev_c : !hal.device

// CHECK-LABEL: util.func private @pinnedImport(%arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence) -> !hal.buffer_view
util.func private @pinnedImport(tensor<2xi32> {iree.abi.affinity = #hal.device.affinity<@dev_a>}) -> (tensor<2xi32> {iree.abi.affinity = #hal.device.affinity<@dev_b>}) attributes {
  iree.abi.affinity = #hal.device.affinity<@dev_c>,
  iree.abi.model = "coarse-fences",
  nosideeffects
}

// CHECK: util.func private @_pinnedImport(%[[ARG_TENSOR:.+]]: tensor<2xi32>) -> tensor<2xi32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
// CHECK-DAG:   %[[DEVICE_C:.+]] = hal.device.resolve on(#hal.device.affinity<@dev_c>) : !hal.device
// CHECK-DAG:   %[[ARG_FENCE:.+]] = hal.fence.create device(%[[DEVICE_C]] : !hal.device) flags("None") : !hal.fence
// CHECK-DAG:   %[[ARG_READY:.+]] = hal.tensor.barrier join(%[[ARG_TENSOR]] : tensor<2xi32>) => %[[ARG_FENCE]] : !hal.fence
// CHECK-DAG:   %[[ARG_VIEW:.+]] = hal.tensor.export on(#hal.device.affinity<@dev_a>) %[[ARG_READY]] : tensor<2xi32> -> !hal.buffer_view
// CHECK-DAG:   %[[RESULT_FENCE:.+]] = hal.fence.create device(%[[DEVICE_C]] : !hal.device) flags("None") : !hal.fence
//     CHECK:   %[[RET_VIEW:.+]] = util.call @pinnedImport(%[[ARG_VIEW]], %[[ARG_FENCE]], %[[RESULT_FENCE]]) : (!hal.buffer_view, !hal.fence, !hal.fence) -> !hal.buffer_view
//     CHECK:   %[[RET_TENSOR:.+]] = hal.tensor.import on(#hal.device.affinity<@dev_b>) wait(%[[RESULT_FENCE]]) => %[[RET_VIEW]] : !hal.buffer_view -> tensor<2xi32>
//     CHECK:   util.return %[[RET_TENSOR]]
//     CHECK: }

// CHECK: util.func private @pinnedCaller(%arg0: tensor
util.func private @pinnedCaller(%arg0: tensor<2xi32>) -> tensor<2xi32> {
  // CHECK: util.call @_pinnedImport(%arg0) : (tensor<2xi32>) -> tensor<2xi32>
  %0 = util.call @pinnedImport(%arg0) : (tensor<2xi32>) -> tensor<2xi32>
  util.return %0 : tensor<2xi32>
}

// -----

// Tests a side-effect-free import that doesn't take/return reference types.

// CHECK-LABEL: util.func private @importI32(%arg0: i32, %arg1: !hal.fence, %arg2: !hal.fence) -> i32
util.func private @importI32(i32) -> i32 attributes {
  iree.abi.model = "coarse-fences",
  nosideeffects
}

// No fences required as the call has no side-effects and no async resources.
// CHECK: util.func private @_importI32(%[[ARG0:.+]]: i32) -> i32
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
// CHECK:   %[[WAIT_FENCE:.+]] = util.null : !hal.fence
// CHECK:   %[[SIGNAL_FENCE:.+]] = util.null : !hal.fence
// CHECK:   %[[RET0:.+]] = util.call @importI32(%[[ARG0]], %[[WAIT_FENCE]], %[[SIGNAL_FENCE]]) : (i32, !hal.fence, !hal.fence) -> i32
// CHECK:   util.return %[[RET0]] : i32
// CHECK: }

// CHECK: util.func private @callerI32(%[[ARG0_CALLER:.+]]: i32)
util.func private @callerI32(%arg0: i32) -> i32 {
  // CHECK: %[[RESULT:.+]] = util.call @_importI32(%[[ARG0_CALLER]]) : (i32) -> i32
  %result = util.call @importI32(%arg0) : (i32) -> i32
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %result : i32
}

// -----

// Tests a side-effecting import that requires a host-side wait.

// CHECK-LABEL: util.func private @importI32Effects(%arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence) -> i32
util.func private @importI32Effects(tensor<4xf32>) -> i32 attributes {
  iree.abi.model = "coarse-fences"
}

// CHECK: util.func private @_importI32Effects(%[[ARG0_TENSOR:.+]]: tensor<4xf32>) -> i32
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>

// Wait for the inputs to be ready and create the signal fence to wait on.
// CHECK:   %[[DEVICE:.+]] = hal.devices.get %{{.+}}
// CHECK:   %[[WAIT_FENCE:.+]] = hal.fence.create device(%[[DEVICE]]
// CHECK:   %[[ARG0_BARRIER:.+]] = hal.tensor.barrier join(%[[ARG0_TENSOR]] : tensor<4xf32>) => %[[WAIT_FENCE]] : !hal.fence
// CHECK:   %[[SIGNAL_FENCE:.+]] = hal.fence.create device(%[[DEVICE]]

// Marshal inputs:
// CHECK:   %[[ARG0_VIEW:.+]] = hal.tensor.export %[[ARG0_BARRIER]] : tensor<4xf32> -> !hal.buffer_view

// Make the import call:
// CHECK:   %[[RET0:.+]] = util.call @importI32Effects(%[[ARG0_VIEW]], %[[WAIT_FENCE]], %[[SIGNAL_FENCE]]) : (!hal.buffer_view, !hal.fence, !hal.fence) -> i32

// Perform host-side wait.
// CHECK:   hal.fence.await until([%[[SIGNAL_FENCE]]])
// CHECK-NEXT:   util.status.check_ok %{{.+}}, "failed to await native import"

// CHECK:   util.return %[[RET0]] : i32
// CHECK: }

// CHECK: util.func private @callerI32Effects(%[[ARG0_CALLER:.+]]: tensor<4xf32>)
util.func private @callerI32Effects(%arg0: tensor<4xf32>) -> i32 {
  // CHECK: %[[RESULT:.+]] = util.call @_importI32Effects(%[[ARG0_CALLER]]) : (tensor<4xf32>) -> i32
  %result = util.call @importI32Effects(%arg0) : (tensor<4xf32>) -> i32
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %result : i32
}

// -----

// Tests a side-effecting import that returns tensors.
// The fence propagates through the tensor results so no await is needed.

// CHECK-LABEL: util.func private @importTensorEffects(%arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence) -> !hal.buffer_view
util.func private @importTensorEffects(tensor<4xf32>) -> tensor<4xf32> attributes {
  iree.abi.model = "coarse-fences"
}

// CHECK: util.func private @_importTensorEffects(%[[ARG0_TENSOR:.+]]: tensor<4xf32>) -> tensor<4xf32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>

// Wait for the inputs to be ready and create the signal fence.
// CHECK:   %[[DEVICE:.+]] = hal.devices.get %{{.+}}
// CHECK:   %[[WAIT_FENCE:.+]] = hal.fence.create device(%[[DEVICE]]
// CHECK:   %[[ARG0_BARRIER:.+]] = hal.tensor.barrier join(%[[ARG0_TENSOR]] : tensor<4xf32>) => %[[WAIT_FENCE]] : !hal.fence
// CHECK:   %[[SIGNAL_FENCE:.+]] = hal.fence.create device(%[[DEVICE]]

// Marshal inputs:
// CHECK:   %[[ARG0_VIEW:.+]] = hal.tensor.export %[[ARG0_BARRIER]] : tensor<4xf32> -> !hal.buffer_view

// Make the import call:
// CHECK:   %[[RET0_VIEW:.+]] = util.call @importTensorEffects(%[[ARG0_VIEW]], %[[WAIT_FENCE]], %[[SIGNAL_FENCE]]) : (!hal.buffer_view, !hal.fence, !hal.fence) -> !hal.buffer_view

// No host-side wait - the fence propagates through the tensor result.
// CHECK-NOT:   hal.fence.await

// Import the result with the signal fence:
// CHECK:   %[[RET0_TENSOR:.+]] = hal.tensor.import wait(%[[SIGNAL_FENCE]]) => %[[RET0_VIEW]] : !hal.buffer_view -> tensor<4xf32>
// CHECK:   util.return %[[RET0_TENSOR]] : tensor<4xf32>
// CHECK: }

// CHECK: util.func private @callerTensorEffects(%[[ARG0_CALLER:.+]]: tensor<4xf32>)
util.func private @callerTensorEffects(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: %[[RESULT:.+]] = util.call @_importTensorEffects(%[[ARG0_CALLER]]) : (tensor<4xf32>) -> tensor<4xf32>
  %result = util.call @importTensorEffects(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NEXT: util.return %[[RESULT]]
  util.return %result : tensor<4xf32>
}

// -----

// An explicit completion contract forces a checked host wait even when the
// imported tensor result is unused and the import is otherwise side-effect
// free.

// CHECK-LABEL: util.func private @importTensorAwait(%arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence) -> !hal.buffer_view
util.func private @importTensorAwait(tensor<4xf32>) -> tensor<4xf32> attributes {
  iree.abi.model = "coarse-fences",
  iree.abi.await_completion,
  nosideeffects
}

// CHECK-LABEL: util.func private @_importTensorAwait(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK: hal.tensor.barrier join({{.+}}) => %[[AWAIT_WAIT:.+]]
// CHECK: %[[AWAIT_SIGNAL:.+]] = hal.fence.create
// CHECK: %[[AWAIT_VIEW:.+]] = util.call @importTensorAwait({{.+}}%[[AWAIT_SIGNAL]])
// CHECK: hal.fence.await until([%[[AWAIT_SIGNAL]]])
// CHECK-NEXT: util.status.check_ok %{{.+}}, "failed to await native import"
// CHECK: %[[AWAIT_RESULT:.+]] = hal.tensor.import wait(%[[AWAIT_SIGNAL]]) => %[[AWAIT_VIEW]]
// CHECK: util.return %[[AWAIT_RESULT]] : tensor<4xf32>
// CHECK: }

// CHECK-LABEL: util.func private @callerTensorAwait(%arg0: tensor<4xf32>)
util.func private @callerTensorAwait(%arg0: tensor<4xf32>) {
  %unused = util.call @importTensorAwait(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
  util.return
}

// -----

// A tied import result may alias a nonzero tensor operand. Its wrapper prepares
// that operand once before establishing the import wait fence, while retaining
// untied tensor and scalar sibling results.
// CHECK-LABEL: util.func private @importTiedNonzero(
// CHECK-SAME: -> (%arg1, !hal.buffer_view, i32)
// CHECK-LABEL: util.func private @_importTiedNonzero(
// CHECK-SAME: -> (%arg1, tensor<2xi32>, i32)
// CHECK: %[[TIED_PREPARED:.+]] = hal.tensor.prepare_write %arg1 : tensor<4xi32> to tensor<4xi32>
// CHECK: %[[TIED_WAIT:.+]] = hal.fence.create
// CHECK: %[[TIED_BARRIER:.+]] = hal.tensor.barrier join(%[[TIED_PREPARED]] : tensor<4xi32>) => %[[TIED_WAIT]]
// CHECK: %[[TIED_SIGNAL:.+]] = hal.fence.create
// CHECK: %[[TIED_VIEW:.+]] = hal.tensor.export %[[TIED_BARRIER]] : tensor<4xi32> -> !hal.buffer_view
// CHECK: %[[TIED_RESULTS:.+]]:3 = util.call @importTiedNonzero(%arg0, %[[TIED_VIEW]], %[[TIED_WAIT]], %[[TIED_SIGNAL]])
// CHECK: hal.fence.await until([%[[TIED_SIGNAL]]])
// CHECK-NEXT: util.status.check_ok %{{.+}}, "failed to await native import"
// CHECK: hal.tensor.import wait(%[[TIED_SIGNAL]]) => consume %[[TIED_RESULTS]]#0 : !hal.buffer_view -> tensor<4xi32>
// CHECK: hal.tensor.import wait(%[[TIED_SIGNAL]]) => %[[TIED_RESULTS]]#1 : !hal.buffer_view -> tensor<2xi32>
util.func private @importTiedNonzero(%prefix: i32, %input: tensor<4xi32>)
    -> (%input, tensor<2xi32>, i32)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// Repeated result ties to one input share a single prepared copy.
// CHECK-LABEL: util.func private @importTiedRepeated(
// CHECK-SAME: -> (%arg0, %arg0)
// CHECK-LABEL: util.func private @_importTiedRepeated(
// CHECK-SAME: -> (%arg0, %arg0)
// CHECK-COUNT-1: hal.tensor.prepare_write %arg0 : tensor<4xi32> to tensor<4xi32>
// CHECK: hal.tensor.barrier join({{.+}} : tensor<4xi32>)
// CHECK: util.call @importTiedRepeated
// CHECK: hal.fence.await until([{{.+}}])
util.func private @importTiedRepeated(%input: tensor<4xi32>)
    -> (%input, %input)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// Untied read-only imports keep their existing path without write preparation.
// CHECK-LABEL: util.func private @_importTensorReadonly(%arg0: tensor<4xi32>)
// CHECK-NOT: hal.tensor.prepare_write
// CHECK: hal.tensor.barrier join(%arg0 : tensor<4xi32>)
// CHECK-NOT: hal.tensor.prepare_write
util.func private @importTensorReadonly(tensor<4xi32>) -> tensor<4xi32>
    attributes {iree.abi.model = "coarse-fences", nosideeffects}

// -----

// Tied results require exact ranked tensor types and private native imports
// with no explicit encoding override.

// expected-error@below {{prepare_write requires tied ranked unencoded tensors with the exact input type}}
util.func private @importTiedMismatched(%input: tensor<4xi32>)
    -> (%input as tensor<2xi32>)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// -----

// expected-error@below {{prepare_write requires tied ranked unencoded tensors with the exact input type}}
util.func private @importTiedScalar(%input: tensor<4xi32>)
    -> (%input as i32)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// -----

// expected-error@below {{prepare_write requires private imports with unencoded tied tensors}}
util.func private @importTiedEncoding(%input: tensor<4xi32> {iree.abi.encoding = tensor<4xi32>})
    -> (%input)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// -----

// expected-error@below {{tied result metadata must match tied_operands before native wrapping}}
util.func private @importTiedMalformed(%input: tensor<4xi32>)
    -> (tensor<4xi32> {iree.abi.tied = "bad"})
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// -----

// A valid import before an invalid tie remains unwrapped if pass-wide
// preflight fails.
util.func private @importValidBeforeMalformed(tensor<4xi32>)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
// expected-error@below {{prepare_write requires tied ranked unencoded tensors with the exact input type}}
util.func private @importMalformedAfterValid(%input: tensor<4xi32>)
    -> (%input as tensor<2xi32>)
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

// -----

// Tests that iree.abi.transients attribute wraps results with hal.tensor.transients in coarse-fences mode.

// CHECK-LABEL: util.func public @transients(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer, %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence
//  CHECK-SAME: ) -> !hal.buffer_view
//       CHECK:   %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[RET_TENSOR:.+]] = util.call @_transients(%[[ARG0_TENSOR]], %[[STORAGE]])
//       CHECK:   %[[ANNOTATED:.+]] = hal.tensor.transients %[[RET_TENSOR]] : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
//       CHECK:   %[[READY:.+]] = hal.tensor.barrier join(%[[ANNOTATED]] : tensor<4xf32>) => %[[SIGNAL]] : !hal.fence
//       CHECK:   %[[RET_VIEW:.+]] = hal.tensor.export %[[READY]] "output0" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET_VIEW]] : !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transients
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @transients(%arg0: tensor<4xf32>, %storage: !hal.buffer {iree.abi.transients}) -> tensor<4xf32> {
  %0 = arith.addf %arg0, %arg0 : tensor<4xf32>
  util.return %0 : tensor<4xf32>
}

// -----

// Tests that iree.abi.transients works with dynamic shapes in coarse-fences mode.

// CHECK-LABEL: util.func public @transientsDynamic(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer, %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence
//  CHECK-SAME: ) -> !hal.buffer_view
//       CHECK:   %[[ARG0_DIM:.+]] = hal.buffer_view.dim<%[[ARG0]] : !hal.buffer_view>[0]
//       CHECK:   %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] "input0" : !hal.buffer_view -> tensor<?xf32>{%[[ARG0_DIM]]}
//  CHECK-NEXT:   %[[RET_TENSOR:.+]] = util.call @_transientsDynamic(%[[ARG0_TENSOR]], %[[STORAGE]])
//       CHECK:   %[[RET_DIM:.+]] = tensor.dim %[[RET_TENSOR]]
//       CHECK:   %[[ANNOTATED:.+]] = hal.tensor.transients %[[RET_TENSOR]] : tensor<?xf32>{%[[RET_DIM]]} from %[[STORAGE]] : !hal.buffer
//       CHECK:   %[[READY:.+]] = hal.tensor.barrier join(%[[ANNOTATED]] : tensor<?xf32>) => %[[SIGNAL]] : !hal.fence
//       CHECK:   %[[RET_VIEW:.+]] = hal.tensor.export %[[READY]] "output0" : tensor<?xf32>{%[[RET_DIM]]} -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET_VIEW]] : !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transientsDynamic
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @transientsDynamic(%arg0: tensor<?xf32>, %storage: !hal.buffer {iree.abi.transients}) -> tensor<?xf32> {
  %0 = arith.addf %arg0, %arg0 : tensor<?xf32>
  util.return %0 : tensor<?xf32>
}

// -----

// Tests combining iree.abi.output (hal.tensor.alias) with iree.abi.transients.
// This is the common flow where users provide both result storage and transient storage.

// CHECK-LABEL: util.func public @outputStorageAndTransients(
//  CHECK-SAME:   %[[ARG0:[^:]+]]: !hal.buffer_view, %[[ARG1:[^:]+]]: !hal.buffer_view,
//  CHECK-SAME:   %[[RET0:[^:]+]]: !hal.buffer, %[[RET1:[^:]+]]: !hal.buffer,
//  CHECK-SAME:   %[[STORAGE:[^:]+]]: !hal.buffer,
//  CHECK-SAME:   %[[WAIT:[^:]+]]: !hal.fence, %[[SIGNAL:[^:]+]]: !hal.fence
//  CHECK-SAME: ) -> (!hal.buffer_view, !hal.buffer_view)
//       CHECK:   %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//       CHECK:   %[[ARG1_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG1]] "input1" : !hal.buffer_view -> tensor<4xf32>
//       CHECK:   %[[RESULT_TENSORS:.+]]:2 = util.call @_outputStorageAndTransients(%[[ARG0_TENSOR]], %[[ARG1_TENSOR]], %[[RET0]], %[[RET1]], %[[STORAGE]])
//   CHECK-DAG:   %[[ALIAS0:.+]] = hal.tensor.alias wait(%[[WAIT]]) => %[[RESULT_TENSORS]]#0 : tensor<4xf32> to %[[RET0]] : !hal.buffer
//   CHECK-DAG:   %[[ALIAS1:.+]] = hal.tensor.alias wait(%[[WAIT]]) => %[[RESULT_TENSORS]]#1 : tensor<4xf32> to %[[RET1]] : !hal.buffer
//   CHECK-DAG:   %[[TRANS0:.+]] = hal.tensor.transients %[[ALIAS0]] : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
//   CHECK-DAG:   %[[TRANS1:.+]] = hal.tensor.transients %[[ALIAS1]] : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
//   CHECK-DAG:   %[[READY:.+]]:2 = hal.tensor.barrier join(%[[TRANS0]], %[[TRANS1]] : tensor<4xf32>, tensor<4xf32>) => %[[SIGNAL]] : !hal.fence
//   CHECK-DAG:   %[[EXPORT0:.+]] = hal.tensor.export %[[READY]]#0 "output0" : tensor<4xf32> -> !hal.buffer_view
//   CHECK-DAG:   %[[EXPORT1:.+]] = hal.tensor.export %[[READY]]#1 "output1" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[EXPORT0]], %[[EXPORT1]]

// CHECK-LABEL: util.func private @_outputStorageAndTransients
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @outputStorageAndTransients(
    %arg0: tensor<4xf32>,
    %arg1: tensor<4xf32>,
    %ret0: !hal.buffer {iree.abi.output = 0 : index},
    %ret1: !hal.buffer {iree.abi.output = 1 : index},
    %storage: !hal.buffer {iree.abi.transients}) -> (tensor<4xf32>, tensor<4xf32>) {
  %0 = arith.addf %arg0, %arg1 : tensor<4xf32>
  %1 = arith.addf %0, %arg0 : tensor<4xf32>
  util.return %0, %1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// Tests that iree.abi.transients works with multiple tensor results in coarse-fences mode.

// CHECK-LABEL: util.func public @transientsMultipleResults(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer, %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence
//  CHECK-SAME: ) -> (!hal.buffer_view, !hal.buffer_view)
//       CHECK:   %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[RET_TENSORS:.+]]:2 = util.call @_transientsMultipleResults(%[[ARG0_TENSOR]], %[[STORAGE]])
//       CHECK:   %[[ANNOTATED0:.+]] = hal.tensor.transients %[[RET_TENSORS]]#0 : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
//       CHECK:   %[[ANNOTATED1:.+]] = hal.tensor.transients %[[RET_TENSORS]]#1 : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
//       CHECK:   %[[READY:.+]]:2 = hal.tensor.barrier join(%[[ANNOTATED0]], %[[ANNOTATED1]] : tensor<4xf32>, tensor<4xf32>) => %[[SIGNAL]] : !hal.fence
//       CHECK:   %[[RET0_VIEW:.+]] = hal.tensor.export %[[READY]]#0 "output0" : tensor<4xf32> -> !hal.buffer_view
//       CHECK:   %[[RET1_VIEW:.+]] = hal.tensor.export %[[READY]]#1 "output1" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET0_VIEW]], %[[RET1_VIEW]] : !hal.buffer_view, !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transientsMultipleResults
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<coarse_fences>
util.func public @transientsMultipleResults(%arg0: tensor<4xf32>, %storage: !hal.buffer {iree.abi.transients}) -> (tensor<4xf32>, tensor<4xf32>) {
  %0 = arith.addf %arg0, %arg0 : tensor<4xf32>
  %1 = arith.mulf %arg0, %arg0 : tensor<4xf32>
  util.return %0, %1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// An import already in native form keeps its signature and its callers.

// CHECK-LABEL: util.func private @native.submit
// CHECK-SAME:    (%{{.+}}: !util.buffer, %{{.+}}: !hal.fence, %{{.+}}: !hal.fence) -> !util.list<?>
// CHECK-NOT:   util.func private @_native.submit
// CHECK-LABEL: util.func private @caller
// CHECK:         util.call @native.submit(%{{.+}}, %{{.+}}, %{{.+}}) : (!util.buffer, !hal.fence, !hal.fence) -> !util.list<?>
util.func private @native.submit(!util.buffer, !hal.fence, !hal.fence) -> !util.list<?> attributes {iree.abi.stub}
util.func private @caller(%config: !util.buffer, %wait: !hal.fence, %signal: !hal.fence) -> !util.list<?> {
  %0 = util.call @native.submit(%config, %wait, %signal) : (!util.buffer, !hal.fence, !hal.fence) -> !util.list<?>
  util.return %0 : !util.list<?>
}

// -----

// An effect-only entry passes the caller's wait fence to its body and signals
// the caller only once the body's effects complete, without a host wait.

// CHECK-LABEL: util.func public @effectOnlyAsync(
// CHECK-SAME:    %[[WAIT:.+]]: !hal.fence, %[[SIGNAL:.+]]: !hal.fence)
// CHECK-NOT:     hal.fence.await
// CHECK:         %[[COMPLETION:.+]] = util.call @_effectOnlyAsync(%[[WAIT]])
// CHECK:         hal.device.queue.barrier<%{{.+}} : !hal.device> affinity(%{{.+}}) wait(%[[COMPLETION]]) signal(%[[SIGNAL]])
// CHECK-NOT:     hal.fence.signal
// CHECK-NOT:     hal.fence.await
// CHECK:         util.return
util.func public @effectOnlyAsync(%wait: !hal.fence {iree.abi.invocation_wait}) -> (!hal.fence {iree.abi.completion}) {
  util.return %wait : !hal.fence
}

// -----

// Tensor results and effects both complete before the caller's signal; the
// scalar and token results stay public.

// CHECK-LABEL: util.func public @mixedResults(
// CHECK-SAME:    %[[ARG0:[a-z0-9]+]]: !hal.buffer_view, %[[TOKEN:[a-z0-9]+]]: !hal.fence, %[[WAIT:[a-z0-9]+]]: !hal.fence, %[[SIGNAL:[a-z0-9]+]]: !hal.fence) -> (!hal.buffer_view, i32, !hal.fence)
// CHECK-SAME:    iree.abi.declaration = "async func @mixedResults(%input0: tensor<4x3xf32>, %input1: !hal.fence) -> (%output0: tensor<4x3xf32>, %output1: i32, %output2: !hal.fence)"
// CHECK:         %[[ARG0_TENSOR:.+]] = hal.tensor.import wait(%[[WAIT]]) => %[[ARG0]]
// CHECK:         %[[RESULTS:.+]]:4 = util.call @_mixedResults(%[[ARG0_TENSOR]], %[[TOKEN]], %[[WAIT]])
// CHECK:         %[[READY:.+]] = hal.fence.create
// CHECK:         %[[BARRIER:.+]] = hal.tensor.barrier join(%[[RESULTS]]#0 : tensor<4x3xf32>) => %[[READY]] : !hal.fence
// CHECK:         %[[JOINED:.+]] = hal.fence.join at([%[[READY]], %[[RESULTS]]#3])
// CHECK:         hal.device.queue.barrier<%{{.+}} : !hal.device> affinity(%{{.+}}) wait(%[[JOINED]]) signal(%[[SIGNAL]])
// CHECK:         %[[VIEW:.+]] = hal.tensor.export %[[BARRIER]]
// CHECK:         util.return %[[VIEW]], %[[RESULTS]]#1, %[[RESULTS]]#2 : !hal.buffer_view, i32, !hal.fence
util.func public @mixedResults(%arg0: tensor<4x3xf32>, %token: !hal.fence, %wait: !hal.fence {iree.abi.invocation_wait}) -> (tensor<4x3xf32>, i32, !hal.fence, !hal.fence {iree.abi.completion}) {
  %c1 = arith.constant 1 : i32
  util.return %arg0, %c1, %token, %wait : tensor<4x3xf32>, i32, !hal.fence, !hal.fence
}

// -----

// A fence argument marked iree.abi.wait joins the wait fence the import is
// called with, together with the readiness of its tensor arguments; the import
// itself does not take it. The completion is still awaited after the call.

// CHECK-LABEL: util.func private @importWaitWithTensor(%arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence)
util.func private @importWaitWithTensor(!hal.fence {iree.abi.wait}, tensor<4xf32>) attributes {
  iree.abi.model = "coarse-fences",
  iree.abi.await_completion
}

// CHECK-LABEL: util.func private @_importWaitWithTensor(
// CHECK-SAME:    %[[DEPENDENCY:[^:]+]]: !hal.fence, %[[TENSOR:[^:]+]]: tensor<4xf32>)
// CHECK-NOT:     hal.fence.await
// CHECK:         %[[READY:.+]] = hal.fence.create
// CHECK:         %[[BARRIER:.+]] = hal.tensor.barrier join(%[[TENSOR]] : tensor<4xf32>) => %[[READY]]
// CHECK:         %[[WAIT:.+]] = hal.fence.join at([%[[DEPENDENCY]], %[[READY]]])
// CHECK:         %[[SIGNAL:.+]] = hal.fence.create
// CHECK-NOT:     hal.fence.await
// CHECK:         util.call @importWaitWithTensor(%{{.+}}, %[[WAIT]], %[[SIGNAL]]) : (!hal.buffer_view, !hal.fence, !hal.fence) -> ()
// CHECK:         hal.fence.await until([%[[SIGNAL]]])

util.func private @callerWaitWithTensor(%fence: !hal.fence, %arg0: tensor<4xf32>) {
  util.call @importWaitWithTensor(%fence, %arg0) : (!hal.fence, tensor<4xf32>) -> ()
  util.return
}

// -----

// Without tensor arguments the marked fence is the wait fence.

// CHECK-LABEL: util.func private @importWaitOnly(%arg0: !hal.fence, %arg1: !hal.fence)
util.func private @importWaitOnly(!hal.fence {iree.abi.wait}) attributes {
  iree.abi.model = "coarse-fences",
  iree.abi.await_completion
}

// CHECK-LABEL: util.func private @_importWaitOnly(
// CHECK-SAME:    %[[DEPENDENCY:[^:]+]]: !hal.fence)
// CHECK-NOT:     hal.fence.await
// CHECK:         %[[SIGNAL:.+]] = hal.fence.create
// CHECK:         util.call @importWaitOnly(%[[DEPENDENCY]], %[[SIGNAL]]) : (!hal.fence, !hal.fence) -> ()
// CHECK:         hal.fence.await until([%[[SIGNAL]]])

util.func private @callerWaitOnly(%fence: !hal.fence) {
  util.call @importWaitOnly(%fence) : (!hal.fence) -> ()
  util.return
}

// -----

// A tie past a marked fence counts only the arguments the native import takes.

// CHECK-LABEL: util.func private @importWaitTied(
// CHECK-SAME:    %arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence) -> %arg0
util.func private @importWaitTied(%dependency: !hal.fence {iree.abi.wait}, %input: tensor<4xf32>)
    -> %input
    attributes {iree.abi.model = "coarse-fences"}
// CHECK-LABEL: util.func private @_importWaitTied(
// CHECK:         util.call @importWaitTied(%{{.+}}, %{{.+}}, %{{.+}}) : (!hal.buffer_view, !hal.fence, !hal.fence) -> %{{.+}}

util.func private @callerWaitTied(%fence: !hal.fence, %arg0: tensor<4xf32>) -> tensor<4xf32> {
  %0 = util.call @importWaitTied(%fence, %arg0) : (!hal.fence, tensor<4xf32>) -> %arg0
  util.return %0 : tensor<4xf32>
}

// -----

// expected-error@below {{iree.abi.wait is only valid on !hal.fence arguments}}
util.func private @importWaitOnTensor(tensor<4xf32> {iree.abi.wait}) attributes {
  iree.abi.model = "coarse-fences"
}

// -----

// expected-error@below {{iree.abi.wait requires a coarse-fences import}}
util.func private @importWaitSync(!hal.fence {iree.abi.wait}) attributes {
  iree.abi.model = "sync"
}

// -----

// expected-error@below {{iree.abi.wait is only valid on imports}}
util.func public @exportWait(%fence: !hal.fence {iree.abi.wait}) {
  util.return
}

// -----

// Removing a wait argument before a tied tensor shifts the native tie while
// the private result still returns the prepared allocation without copying.
// CHECK-LABEL: util.func private @wait_before_tied(
// CHECK-SAME: -> (%arg0 {iree.abi.tied = 0 : i64})
// CHECK-LABEL: util.func private @_wait_before_tied(%arg0: !hal.fence, %arg1: tensor<4xi32>)
// CHECK: hal.tensor.prepare_write %arg1
// CHECK: hal.tensor.import wait({{.+}}) => consume
util.func private @wait_before_tied(
    %wait: !hal.fence {iree.abi.wait}, %input: tensor<4xi32>)
    -> (%input {iree.abi.tied = 1 : i64})
    attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}
