// RUN: iree-opt --pass-pipeline='builtin.module(iree-abi-wrap-entry-points{invocation-model=sync})' --split-input-file --verify-diagnostics %s | FileCheck %s

// Tests basic dynamic tensor I/O marshaling.

// CHECK-LABEL: util.func public @dynamicEntry(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[ARG1:.+]]: !hal.buffer_view
//  CHECK-SAME: -> (
//  CHECK-SAME:   !hal.buffer_view, !hal.buffer_view
//  CHECK-SAME: ) attributes {
//  CHECK-SAME:   iree.abi.stub
//  CHECK-SAME:   iree.reflection =
//  CHECK-SAME:       iree.abi.declaration = "sync func @dynamicEntry(%input0: tensor<?x8x8x3xf32>, %input1: tensor<?x8x8x3xf32>) -> (%output0: tensor<?x8x8x3xf32>, %output1: tensor<?x8x8x3xf32>)"
//  CHECK-SAME: } {
//  CHECK-NEXT:   %[[ARG0_DIM0:.+]] = hal.buffer_view.dim<%[[ARG0]] : !hal.buffer_view>[0] : index
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<?x8x8x3xf32>{%[[ARG0_DIM0]]}
//  CHECK-NEXT:   %[[ARG1_DIM0:.+]] = hal.buffer_view.dim<%[[ARG1]] : !hal.buffer_view>[0] : index
//  CHECK-NEXT:   %[[ARG1_TENSOR:.+]] = hal.tensor.import %[[ARG1]] "input1" : !hal.buffer_view -> tensor<?x8x8x3xf32>{%[[ARG1_DIM0]]}
//  CHECK-NEXT:   %[[RET_TENSORS:.+]]:2 = util.call @_dynamicEntry(%[[ARG0_TENSOR]], %[[ARG1_TENSOR]])
//       CHECK:   %[[RET0_DIM0:.+]] = tensor.dim %[[RET_TENSORS]]#0, %c0{{.*}} : tensor<?x8x8x3xf32>
//  CHECK-NEXT:   %[[RET0_VIEW:.+]] = hal.tensor.export %[[RET_TENSORS]]#0 "output0" : tensor<?x8x8x3xf32>{%[[RET0_DIM0]]} -> !hal.buffer_view
//       CHECK:   %[[RET1_DIM0:.+]] = tensor.dim %[[RET_TENSORS]]#1, %c0{{.*}} : tensor<?x8x8x3xf32>
//  CHECK-NEXT:   %[[RET1_VIEW:.+]] = hal.tensor.export %[[RET_TENSORS]]#1 "output1" : tensor<?x8x8x3xf32>{%[[RET1_DIM0]]} -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET0_VIEW]], %[[RET1_VIEW]] : !hal.buffer_view, !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_dynamicEntry(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
util.func public @dynamicEntry(%arg0: tensor<?x8x8x3xf32>, %arg1: tensor<?x8x8x3xf32>) ->
    (tensor<?x8x8x3xf32>, tensor<?x8x8x3xf32>) {
  %0 = arith.addf %arg0, %arg1 : tensor<?x8x8x3xf32>
  %1 = arith.addf %0, %arg0 : tensor<?x8x8x3xf32>
  util.return %0, %1 : tensor<?x8x8x3xf32>, tensor<?x8x8x3xf32>
}

// -----

// Tests that an existing iree.reflection dictionary is merged with the new
// reflection information.

// CHECK-LABEL: util.func public @existingReflection
// CHECK-SAME: iree.reflection =
// CHECK-SAME:     iree.abi.declaration = "sync func @existingReflection
// CHECK-SAME:     some.attr = 4 : index
// CHECK: util.func private @_existingReflection
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK-NOT: iree.reflection = {some.attr = 4 : index}
util.func public @existingReflection() attributes {
  iree.reflection = {
    some.attr = 4 : index
  }
} {
  util.return
}

// -----

// Tests that iree.abi.declaration is added when needed and otherwise the user
// provided value is passed through.

// CHECK-LABEL: util.func public @existingDeclaration
// CHECK-SAME: iree.reflection =
// CHECK-SAME:     iree.abi.declaration = "some.python.thing(types_are_overrated)"
util.func public @existingDeclaration(%arg0: tensor<i32>) attributes {
  iree.abi.declaration = "some.python.thing(types_are_overrated)"
} {
  util.return
}

// -----

// Tests that name overrides propagate into both metadata and assertion IR.

// CHECK-LABEL: util.func public @namedEntry
// CHECK-SAME: iree.reflection =
// CHECK-SAME:     iree.abi.declaration = "sync func @namedEntry(%my_input_0: tensor<3xf32>, %input1: tensor<3xf32>) -> (%my_output_0: tensor<3xf32>, %output1: tensor<3xf32>)"
util.func public @namedEntry(%arg0: tensor<3xf32> {iree.abi.name = "my_input_0"}, %arg1: tensor<3xf32>) ->
    (tensor<3xf32> {iree.abi.name = "my_output_0"}, tensor<3xf32>) {
  %0 = arith.addf %arg0, %arg1 : tensor<3xf32>
  util.return %0, %0 : tensor<3xf32>, tensor<3xf32>
}

// -----

// Tests that exports with encodings specified are propagated to the HAL ops.

// CHECK-LABEL: util.func public @exportEncodings
//  CHECK-SAME:   iree.abi.declaration = "sync func @exportEncodings(%input0: tensor<?x8x8x3xf32> {iree.abi.encoding = tensor<?x8x8x3xi32>}) -> (%output0: tensor<?x8x8x3xf32> {iree.abi.encoding = tensor<?x8x8x3xi32>})"
// CHECK: hal.tensor.import {{.+}} : !hal.buffer_view -> tensor<?x8x8x3xi32> as tensor<?x8x8x3xf32>{{.+}}
// CHECK: hal.tensor.export {{.+}} : tensor<?x8x8x3xi32> as tensor<?x8x8x3xf32>{{.+}} -> !hal.buffer_view

// CHECK-LABEL: util.func private @_exportEncodings
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
util.func public @exportEncodings(%arg0: tensor<?x8x8x3xf32> {iree.abi.encoding = tensor<?x8x8x3xi32>}) -> (tensor<?x8x8x3xf32> {iree.abi.encoding = tensor<?x8x8x3xi32>}) {
  util.return %arg0 : tensor<?x8x8x3xf32>
}

// -----

// Tests specifying explicit storage for specific function results.

// CHECK-LABEL: util.func public @outputStorage
//  CHECK-SAME:   (%[[ARG0:[a-z0-9]+]]: !hal.buffer_view, %[[RET1_STORAGE:[a-z0-9]+]]: !hal.buffer)
//  CHECK-SAME: -> (!hal.buffer_view, !hal.buffer_view) attributes {
//  CHECK-SAME:   iree.abi.stub
//  CHECK-SAME:   iree.reflection =
//  CHECK-SAME:       iree.abi.declaration = "sync func @outputStorage(%input0: tensor<?x8x8x3xf32>, %input1: !hal.buffer {iree.abi.output = 1 : index}) -> (%output0: tensor<?x8x8x3xf32>, %output1: tensor<?x8x8x3xf32>)"
//  CHECK-SAME: } {
//  CHECK-NEXT:   %[[ARG0_DIM0:.+]] = hal.buffer_view.dim<%[[ARG0]] : !hal.buffer_view>[0] : index
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<?x8x8x3xf32>{%[[ARG0_DIM0]]}
//  CHECK-NEXT:   %[[RET_TENSORS:.+]]:2 = util.call @_outputStorage(%[[ARG0_TENSOR]], %[[RET1_STORAGE]])
//   CHECK-DAG:   %[[RET1_DIM0:.+]] = tensor.dim %[[RET_TENSORS]]#1, %c0{{.*}} : tensor<?x8x8x3xf32>
//   CHECK-DAG:   %[[RET1_ALIAS:.+]] = hal.tensor.alias %[[RET_TENSORS]]#1 : tensor<?x8x8x3xf32>{%[[RET1_DIM0]]} to %[[RET1_STORAGE]] : !hal.buffer
//   CHECK-DAG:   %[[RET0_DIM0:.+]] = tensor.dim %[[RET_TENSORS]]#0, %c0{{.*}} : tensor<?x8x8x3xf32>
//  CHECK-NEXT:   %[[RET0_VIEW:.+]] = hal.tensor.export %[[RET_TENSORS]]#0 "output0" : tensor<?x8x8x3xf32>{%[[RET0_DIM0]]} -> !hal.buffer_view
//  CHECK-NEXT:   %[[RET1_VIEW:.+]] = hal.tensor.export %[[RET1_ALIAS]] "output1" : tensor<?x8x8x3xf32>{%[[RET1_DIM0]]} -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET0_VIEW]], %[[RET1_VIEW]] : !hal.buffer_view, !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_outputStorage(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
util.func public @outputStorage(%arg0: tensor<?x8x8x3xf32>, %ret1: !hal.buffer {iree.abi.output = 1 : index}) ->
    (tensor<?x8x8x3xf32>, tensor<?x8x8x3xf32>) {
  %0 = arith.addf %arg0, %arg0 : tensor<?x8x8x3xf32>
  %1 = arith.addf %0, %arg0 : tensor<?x8x8x3xf32>
  util.return %0, %1 : tensor<?x8x8x3xf32>, tensor<?x8x8x3xf32>
}

// -----

// Tests that tensor-typed output storage arguments are imported as consumed.
// The caller is explicitly providing storage to overwrite and return, so the
// stream program may update that storage in-place.

// CHECK-LABEL: util.func public @outputTensorStorage
//  CHECK-SAME: (%[[ARG0:[a-z0-9]+]]: !hal.buffer_view, %[[STORAGE:[a-z0-9]+]]: !hal.buffer_view) -> !hal.buffer_view
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[STORAGE_TENSOR:.+]] = hal.tensor.import consume %[[STORAGE]] "input1" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[RET_TENSOR:.+]] = util.call @_outputTensorStorage(%[[ARG0_TENSOR]], %[[STORAGE_TENSOR]])
//  CHECK-NEXT:   %[[RET_ALIAS:.+]] = hal.tensor.alias %[[RET_TENSOR]] : tensor<4xf32> to %[[STORAGE]] : !hal.buffer_view
//  CHECK-NEXT:   %[[RET_VIEW:.+]] = hal.tensor.export %[[RET_ALIAS]] "output0" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET_VIEW]]
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_outputTensorStorage(
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
util.func public @outputTensorStorage(%arg0: tensor<4xf32>, %storage: tensor<4xf32> {iree.abi.output = 0 : index}) -> tensor<4xf32> {
  %0 = arith.addf %arg0, %arg0 : tensor<4xf32>
  util.return %0 : tensor<4xf32>
}

// -----

// Tests that functions already wrapped (iree.abi.stub present) are ignored.

// CHECK-LABEL: util.func public @wrappedAlready
//  CHECK-SAME: (%arg0: !hal.buffer_view) -> !hal.buffer_view
//  CHECK-SAME: attributes {iree.abi.stub}
util.func public @wrappedAlready(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub} {
  util.return %arg0 : !hal.buffer_view
}
// CHECK-NOT: util.func public @_wrappedAlready

// -----

// Tests that a function calling an exported function is redirected to the
// original unwrapped call.

// CHECK-LABEL: util.func public @exportA(%arg0: !hal.buffer_view) -> !hal.buffer_view
// CHECK:   call @_exportA
// CHECK: util.func private @_exportA(%arg0: tensor<?x?xi32>) -> tensor<?x?xi32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK:   util.return %arg0
util.func public @exportA(%arg0: tensor<?x?xi32>) -> tensor<?x?xi32> {
  util.return %arg0 : tensor<?x?xi32>
}

// CHECK: util.func public @exportB(%arg0: !hal.buffer_view) -> !hal.buffer_view
// CHECK:   util.call @_exportB
// CHECK: util.func private @_exportB(%arg0: tensor<?x?xi32>) -> tensor<?x?xi32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK:   util.call @_exportA
util.func public @exportB(%arg0: tensor<?x?xi32>) -> tensor<?x?xi32> {
  %0 = util.call @exportA(%arg0) : (tensor<?x?xi32>) -> tensor<?x?xi32>
  util.return %0 : tensor<?x?xi32>
}

// -----

// Tests that imported functions get converted to canonical ABI types and
// wrapper functions are built to preserve internal behavior.

// CHECK-LABEL: util.func private @import(%arg0: !hal.buffer_view) -> !hal.buffer_view
util.func private @import(tensor<?x2xi32>) -> tensor<2x?xi32>

// CHECK: util.func private @_import(%[[ARG_TENSOR:.+]]: tensor<?x2xi32>) -> tensor<2x?xi32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK:   %[[ARG_DIM:.+]] = tensor.dim %[[ARG_TENSOR]], %c0
// CHECK:   %[[ARG_VIEW:.+]] = hal.tensor.export %[[ARG_TENSOR]] : tensor<?x2xi32>{%[[ARG_DIM]]} -> !hal.buffer_view
// CHECK:   %[[RET_VIEW:.+]] = util.call @import(%[[ARG_VIEW]]) : (!hal.buffer_view) -> !hal.buffer_view
// CHECK:   %[[RET_DIM:.+]] = hal.buffer_view.dim<%[[RET_VIEW]] : !hal.buffer_view>[1]
// CHECK:   %[[RET_TENSOR:.+]] = hal.tensor.import %[[RET_VIEW]] : !hal.buffer_view -> tensor<2x?xi32>{%[[RET_DIM]]}
// CHECK:   util.return %[[RET_TENSOR]]

// CHECK: util.func private @caller(%arg0: tensor
util.func private @caller(%arg0: tensor<?x2xi32>) -> tensor<2x?xi32> {
  // CHECK: util.call @_import(%arg0) : (tensor<?x2xi32>) -> tensor<2x?xi32>
  %0 = util.call @import(%arg0) : (tensor<?x2xi32>) -> tensor<2x?xi32>
  util.return %0 : tensor<2x?xi32>
}

// -----

// Tests that explicit import affinity specification is carried through to
// the marshaling ops.

// CHECK-LABEL: util.func private @pinnedImport(%arg0: !hal.buffer_view) -> !hal.buffer_view
util.func private @pinnedImport(tensor<2xi32> {iree.abi.affinity = #hal.device.promise<@dev_a>}) -> (tensor<2xi32> {iree.abi.affinity = #hal.device.promise<@dev_b>})

// CHECK: util.func private @_pinnedImport(%[[ARG_TENSOR:.+]]: tensor<2xi32>) -> tensor<2xi32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK:   %[[ARG_VIEW:.+]] = hal.tensor.export on(#hal.device.promise<@dev_a>) %[[ARG_TENSOR]] : tensor<2xi32> -> !hal.buffer_view
// CHECK:   %[[RET_VIEW:.+]] = util.call @pinnedImport(%[[ARG_VIEW]]) : (!hal.buffer_view) -> !hal.buffer_view
// CHECK:   %[[RET_TENSOR:.+]] = hal.tensor.import on(#hal.device.promise<@dev_b>) %[[RET_VIEW]] : !hal.buffer_view -> tensor<2xi32>
// CHECK:   util.return %[[RET_TENSOR]]

// CHECK: util.func private @pinnedCaller(%arg0: tensor
util.func private @pinnedCaller(%arg0: tensor<2xi32>) -> tensor<2xi32> {
  // CHECK: util.call @_pinnedImport(%arg0) : (tensor<2xi32>) -> tensor<2xi32>
  %0 = util.call @pinnedImport(%arg0) : (tensor<2xi32>) -> tensor<2xi32>
  util.return %0 : tensor<2xi32>
}

// -----

// Tests that imports with encodings specified are propagated to the HAL ops.

// CHECK-LABEL: util.func private @importEncodings(%arg0: !hal.buffer_view) -> !hal.buffer_view
util.func private @importEncodings(tensor<?x2xi32> {iree.abi.encoding = tensor<?x2xf32>}) -> (tensor<2x?xi32> {iree.abi.encoding = tensor<2x?xf32>})

// CHECK: util.func private @_importEncodings(%[[ARG_TENSOR:.+]]: tensor<?x2xi32>) -> tensor<2x?xi32>
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
// CHECK:   %[[ARG_DIM:.+]] = tensor.dim %[[ARG_TENSOR]], %c0
// CHECK:   %[[ARG_VIEW:.+]] = hal.tensor.export %[[ARG_TENSOR]] : tensor<?x2xf32> as tensor<?x2xi32>{%[[ARG_DIM]]} -> !hal.buffer_view
// CHECK:   %[[RET_VIEW:.+]] = util.call @importEncodings(%[[ARG_VIEW]]) : (!hal.buffer_view) -> !hal.buffer_view
// CHECK:   %[[RET_DIM:.+]] = hal.buffer_view.dim<%[[RET_VIEW]] : !hal.buffer_view>[1]
// CHECK:   %[[RET_TENSOR:.+]] = hal.tensor.import %[[RET_VIEW]] : !hal.buffer_view -> tensor<2x?xf32> as tensor<2x?xi32>{%[[RET_DIM]]}
// CHECK:   util.return %[[RET_TENSOR]]

// CHECK: util.func private @importEncodingsCaller(%arg0: tensor
util.func private @importEncodingsCaller(%arg0: tensor<?x2xi32>) -> tensor<2x?xi32> {
  // CHECK: call @_importEncodings(%arg0) : (tensor<?x2xi32>) -> tensor<2x?xi32>
  %0 = util.call @importEncodings(%arg0) : (tensor<?x2xi32>) -> tensor<2x?xi32>
  util.return %0 : tensor<2x?xi32>
}

// -----

// Tests that iree.abi.transients attribute wraps results with hal.tensor.transients.

// CHECK-LABEL: util.func public @transientsEntry(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer) -> !hal.buffer_view
//  CHECK-NEXT:   %[[ARG0_DIM:.+]] = hal.buffer_view.dim<%[[ARG0]] : !hal.buffer_view>[0]
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<?xf32>{%[[ARG0_DIM]]}
//  CHECK-NEXT:   %[[RET_TENSOR:.+]] = util.call @_transientsEntry(%[[ARG0_TENSOR]], %[[STORAGE]])
//       CHECK:   %[[RET_DIM:.+]] = tensor.dim %[[RET_TENSOR]]
//       CHECK:   %[[ANNOTATED:.+]] = hal.tensor.transients %[[RET_TENSOR]] : tensor<?xf32>{%[[RET_DIM]]} from %[[STORAGE]] : !hal.buffer
//  CHECK-NEXT:   %[[RET_VIEW:.+]] = hal.tensor.export %[[ANNOTATED]] "output0" : tensor<?xf32>{%[[RET_DIM]]} -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET_VIEW]] : !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transientsEntry
// CHECK-SAME: hal.abi.convention = #hal.abi.convention<synchronous>
util.func public @transientsEntry(%arg0: tensor<?xf32>, %storage: !hal.buffer {iree.abi.transients}) -> tensor<?xf32> {
  %0 = arith.addf %arg0, %arg0 : tensor<?xf32>
  util.return %0 : tensor<?xf32>
}

// -----

// Tests that iree.abi.transients works with multiple tensor results.

// CHECK-LABEL: util.func public @transientsMultipleResults(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer) -> (!hal.buffer_view, !hal.buffer_view)
//  CHECK-NEXT:   %[[ARG0_DIM:.+]] = hal.buffer_view.dim<%[[ARG0]] : !hal.buffer_view>[0]
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<?xf32>{%[[ARG0_DIM]]}
//  CHECK-NEXT:   %[[RET_TENSORS:.+]]:2 = util.call @_transientsMultipleResults(%[[ARG0_TENSOR]], %[[STORAGE]])
//       CHECK:   %[[RET0_DIM:.+]] = tensor.dim %[[RET_TENSORS]]#0
//       CHECK:   %[[ANNOTATED0:.+]] = hal.tensor.transients %[[RET_TENSORS]]#0 : tensor<?xf32>{%[[RET0_DIM]]} from %[[STORAGE]] : !hal.buffer
//       CHECK:   %[[RET1_DIM:.+]] = tensor.dim %[[RET_TENSORS]]#1
//       CHECK:   %[[ANNOTATED1:.+]] = hal.tensor.transients %[[RET_TENSORS]]#1 : tensor<?xf32>{%[[RET1_DIM]]} from %[[STORAGE]] : !hal.buffer
//       CHECK:   %[[RET0_VIEW:.+]] = hal.tensor.export %[[ANNOTATED0]] "output0" : tensor<?xf32>{%[[RET0_DIM]]} -> !hal.buffer_view
//       CHECK:   %[[RET1_VIEW:.+]] = hal.tensor.export %[[ANNOTATED1]] "output1" : tensor<?xf32>{%[[RET1_DIM]]} -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET0_VIEW]], %[[RET1_VIEW]] : !hal.buffer_view, !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transientsMultipleResults
util.func public @transientsMultipleResults(%arg0: tensor<?xf32>, %storage: !hal.buffer {iree.abi.transients}) -> (tensor<?xf32>, tensor<?xf32>) {
  %0 = arith.addf %arg0, %arg0 : tensor<?xf32>
  %1 = arith.mulf %arg0, %arg0 : tensor<?xf32>
  util.return %0, %1 : tensor<?xf32>, tensor<?xf32>
}

// -----

// Tests that iree.abi.transients works with static shapes.

// CHECK-LABEL: util.func public @transientsStaticShapes(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer) -> !hal.buffer_view
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[RET_TENSOR:.+]] = util.call @_transientsStaticShapes(%[[ARG0_TENSOR]], %[[STORAGE]])
//  CHECK-NEXT:   %[[ANNOTATED:.+]] = hal.tensor.transients %[[RET_TENSOR]] : tensor<4xf32> from %[[STORAGE]] : !hal.buffer
//  CHECK-NEXT:   %[[RET_VIEW:.+]] = hal.tensor.export %[[ANNOTATED]] "output0" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET_VIEW]] : !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transientsStaticShapes
util.func public @transientsStaticShapes(%arg0: tensor<4xf32>, %storage: !hal.buffer {iree.abi.transients}) -> tensor<4xf32> {
  %0 = arith.addf %arg0, %arg0 : tensor<4xf32>
  util.return %0 : tensor<4xf32>
}

// -----

// Tests that iree.abi.transients works with buffer_view storage type.

// CHECK-LABEL: util.func public @transientsBufferView(
//  CHECK-SAME:   %[[ARG0:.+]]: !hal.buffer_view, %[[STORAGE:.+]]: !hal.buffer_view) -> !hal.buffer_view
//  CHECK-NEXT:   %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]] "input0" : !hal.buffer_view -> tensor<4xf32>
//  CHECK-NEXT:   %[[RET_TENSOR:.+]] = util.call @_transientsBufferView(%[[ARG0_TENSOR]], %[[STORAGE]])
//  CHECK-NEXT:   %[[ANNOTATED:.+]] = hal.tensor.transients %[[RET_TENSOR]] : tensor<4xf32> from %[[STORAGE]] : !hal.buffer_view
//  CHECK-NEXT:   %[[RET_VIEW:.+]] = hal.tensor.export %[[ANNOTATED]] "output0" : tensor<4xf32> -> !hal.buffer_view
//  CHECK-NEXT:   util.return %[[RET_VIEW]] : !hal.buffer_view
//  CHECK-NEXT: }

// CHECK-LABEL: util.func private @_transientsBufferView
util.func public @transientsBufferView(%arg0: tensor<4xf32>, %storage: !hal.buffer_view {iree.abi.transients}) -> tensor<4xf32> {
  %0 = arith.addf %arg0, %arg0 : tensor<4xf32>
  util.return %0 : tensor<4xf32>
}

// -----

// Tests that unranked tensor arguments in native ABI signatures are rejected.

// expected-error@below {{unranked tensor types are not supported in native ABI function signatures}}
util.func public @unrankedTensorArgument(%arg0: tensor<*xf32>) {
  util.return
}

// -----

// Tests that unranked tensor results in native ABI signatures are rejected.

// expected-error@below {{unranked tensor types are not supported in native ABI function signatures}}
util.func public @unrankedTensorResult(%arg0: tensor<1xf32>) -> tensor<*xf32> {
  %0 = tensor.cast %arg0 : tensor<1xf32> to tensor<*xf32>
  util.return %0 : tensor<*xf32>
}

// -----

// Tests that unranked tensor arguments in external native ABI signatures are
// rejected.

// expected-error@below {{unranked tensor types are not supported in native ABI function signatures}}
util.func private @externalUnrankedTensorArgument(tensor<*xf32>)

// -----

// Tests that unranked tensor results in external native ABI signatures are
// rejected.

// expected-error@below {{unranked tensor types are not supported in native ABI function signatures}}
util.func private @externalUnrankedTensorResult(tensor<1xf32>) -> tensor<*xf32>

// -----

// Completion opt-in must be a unit attr and is valid only for imports under
// the effective coarse-fences invocation model.

// expected-error@below {{iree.abi.await_completion must be a unit attribute}}
util.func private @awaitWrongType(tensor<4xf32>) -> tensor<4xf32> attributes {
  iree.abi.model = "coarse-fences",
  iree.abi.await_completion = "yes"
}

// -----

// expected-error@below {{iree.abi.await_completion requires coarse-fences invocation model}}
util.func private @awaitWrongModel(tensor<4xf32>) -> tensor<4xf32> attributes {
  iree.abi.model = "sync",
  iree.abi.await_completion
}

// -----

// expected-error@below {{iree.abi.model must be a string attribute}}
util.func private @awaitWrongModelType(tensor<4xf32>) -> tensor<4xf32> attributes {
  iree.abi.model = 1 : i32,
  iree.abi.await_completion
}

// -----

// expected-error@below {{iree.abi.await_completion is only valid on imports}}
util.func public @awaitOnExport() attributes {
  iree.abi.model = "coarse-fences",
  iree.abi.await_completion
} {
  util.return
}

// -----

// Validate every import before rewriting any of them.
util.func private @validBeforeInvalid(tensor<4xf32>) -> tensor<4xf32>
// expected-error@below {{iree.abi.await_completion requires coarse-fences invocation model}}
util.func private @invalidModel(tensor<4xf32>) -> tensor<4xf32> attributes {
  iree.abi.model = "sync",
  iree.abi.await_completion
}

// -----

// Unknown models keep the legacy default-to-sync behavior without the new
// explicit completion contract.
// CHECK-LABEL: util.func private @_legacyUnknownModel
util.func private @legacyUnknownModel() attributes {iree.abi.model = "async"}

// -----

// An internal completion result is awaited before a synchronous entry returns
// and is not part of the public signature.

// CHECK-LABEL: util.func public @completionOnly(
// CHECK-SAME:    %[[ARG0:.+]]: !hal.buffer_view) -> !hal.buffer_view
// CHECK-SAME:    iree.abi.declaration = "sync func @completionOnly(%input0: tensor<4x3xf32>) -> (%output0: tensor<4x3xf32>)"
// CHECK:         %[[ARG0_TENSOR:.+]] = hal.tensor.import %[[ARG0]]
// CHECK:         %[[RESULTS:.+]]:2 = util.call @_completionOnly(%[[ARG0_TENSOR]])
// CHECK:         %[[STATUS:.+]] = hal.fence.await until([%[[RESULTS]]#1])
// CHECK:         util.status.check_ok %[[STATUS]]
// CHECK:         %[[RESULT_VIEW:.+]] = hal.tensor.export %[[RESULTS]]#0
// CHECK:         util.return %[[RESULT_VIEW]] : !hal.buffer_view
util.func public @completionOnly(%arg0: tensor<4x3xf32>) -> (tensor<4x3xf32>, !hal.fence {iree.abi.completion}) {
  %fence = util.null : !hal.fence
  util.return %arg0, %fence : tensor<4x3xf32>, !hal.fence
}

// -----

// A synchronous entry has no incoming dependency, so its internal invocation
// wait is null.

// CHECK-LABEL: util.func public @effectOnly() attributes
// CHECK:         %[[NULL:.+]] = util.null : !hal.fence
// CHECK:         %[[COMPLETION:.+]] = util.call @_effectOnly(%[[NULL]])
// CHECK:         hal.fence.await until([%[[COMPLETION]]])
// CHECK:         util.return
util.func public @effectOnly(%wait: !hal.fence {iree.abi.invocation_wait}) -> (!hal.fence {iree.abi.completion}) {
  util.return %wait : !hal.fence
}

// -----

// expected-error@below {{only one result may carry iree.abi.completion}}
util.func public @twoCompletions(%a: !hal.fence, %b: !hal.fence) -> (!hal.fence {iree.abi.completion}, !hal.fence {iree.abi.completion}) {
  util.return %a, %b : !hal.fence, !hal.fence
}

// -----

// expected-error@below {{iree.abi.completion requires a !hal.fence result}}
util.func public @completionNotFence(%a: i32) -> (i32 {iree.abi.completion}) {
  util.return %a : i32
}

// -----

// expected-error@below {{iree.abi.completion and iree.abi.invocation_wait are only valid on exports}}
util.func private @completionOnImport() -> (!hal.fence {iree.abi.completion})

// -----

// expected-error@below {{iree.abi.completion and iree.abi.invocation_wait are only valid on exports}}
util.func private @waitOnPrivate(%wait: !hal.fence {iree.abi.invocation_wait}) {
  util.return
}

// -----

// expected-error@below {{iree.abi.invocation_wait requires a !hal.fence argument}}
util.func public @waitNotFence(%wait: i32 {iree.abi.invocation_wait}) {
  util.return
}

// -----

// expected-error@below {{iree.abi.invocation_wait must be a unit attribute}}
util.func public @waitNotUnit(%wait: !hal.fence {iree.abi.invocation_wait = 1 : i32}) {
  util.return
}

// -----

// expected-error@below {{iree.abi.completion must be a unit attribute}}
util.func public @completionNotUnit(%a: !hal.fence) -> (!hal.fence {iree.abi.completion = "done"}) {
  util.return %a : !hal.fence
}

// -----

// expected-error@below {{iree.abi.invocation_wait must mark the last argument}}
util.func public @waitNotTrailing(%wait: !hal.fence {iree.abi.invocation_wait}, %arg0: tensor<4x3xf32>) -> tensor<4x3xf32> {
  util.return %arg0 : tensor<4x3xf32>
}

// -----

// expected-error@below {{iree.abi.completion must mark the last result}}
util.func public @completionNotTrailing(%arg0: tensor<5x2xf32>, %a: !hal.fence) -> (!hal.fence {iree.abi.completion}, tensor<5x2xf32>) {
  util.return %a, %arg0 : !hal.fence, tensor<5x2xf32>
}

// -----

// expected-error@below {{the iree.abi.invocation_wait argument cannot carry iree.abi.output}}
util.func public @waitWithOutput(%arg0: tensor<4x3xf32>, %wait: !hal.fence {iree.abi.invocation_wait, iree.abi.output = 0 : index}) -> tensor<4x3xf32> {
  util.return %arg0 : tensor<4x3xf32>
}

// -----

// expected-error@below {{the iree.abi.invocation_wait argument cannot carry iree.abi.transients}}
util.func public @waitWithTransients(%arg0: tensor<4x3xf32>, %wait: !hal.fence {iree.abi.invocation_wait, iree.abi.transients}) -> tensor<4x3xf32> {
  util.return %arg0 : tensor<4x3xf32>
}

// -----

// expected-error@below {{the iree.abi.invocation_wait argument cannot carry iree.abi.encoding}}
util.func public @waitWithEncoding(%arg0: tensor<4x3xf32>, %wait: !hal.fence {iree.abi.invocation_wait, iree.abi.encoding = tensor<4x3xf32>}) -> tensor<4x3xf32> {
  util.return %arg0 : tensor<4x3xf32>
}

// -----

// expected-error@below {{the iree.abi.completion result cannot carry iree.abi.encoding}}
util.func public @completionWithEncoding(%arg0: tensor<4x3xf32>, %a: !hal.fence) -> (tensor<4x3xf32>, !hal.fence {iree.abi.completion, iree.abi.encoding = tensor<4x3xf32>}) {
  util.return %arg0, %a : tensor<4x3xf32>, !hal.fence
}

// -----

// expected-error@below {{iree.abi.output of argument 1 names the iree.abi.completion result}}
util.func public @outputIntoCompletion(%arg0: tensor<4x3xf32>, %storage: !hal.buffer {iree.abi.output = 1 : index}, %a: !hal.fence) -> (tensor<4x3xf32>, !hal.fence {iree.abi.completion}) {
  util.return %arg0, %a : tensor<4x3xf32>, !hal.fence
}

// -----

// expected-error @+1 {{iree.abi.wait must be a unit attribute}}
util.func private @malformed_wait(%fence: !hal.fence {iree.abi.wait = "yes"}) attributes {iree.abi.model = "coarse-fences"}
