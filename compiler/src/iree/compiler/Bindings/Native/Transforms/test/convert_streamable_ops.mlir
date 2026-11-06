// RUN: iree-opt --iree-abi-convert-streamable-ops --cse --split-input-file %s | FileCheck %s
// RUN: sed -n '/^\/\/ BEGIN-RESULT-DIMS-EXTERNAL-TEST$/,/^\/\/ END-RESULT-DIMS-EXTERNAL-TEST$/p' %s | sed '1d;$d;s#^// ##' | not iree-opt --iree-abi-convert-streamable-ops --verify-each --mlir-print-ir-after-failure 2>&1 | FileCheck %s --check-prefix=EXTERNAL-DEP-ERROR

// Tests using a shape computation function for computing result dimensions.

// CHECK: util.func private @calculateResultDims
util.func private @calculateResultDims(%arg0: tensor<1x?xi32>, %arg1: i32, %arg2: tensor<?xf32>) -> (index, index) {
  // Could do math here, call other imported host functions, etc. Note that
  // doing anything but tensor.dim on the tensor arguments will cause massive
  // performance penalties and should always be avoided.
  //
  // Note that only dynamic dimensions need to be returned.
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %arg0_dim1 = tensor.dim %arg0, %c1 : tensor<1x?xi32>
  %arg2_dim0 = tensor.dim %arg2, %c0 : tensor<?xf32>
  util.return %arg0_dim1, %arg2_dim0 : index, index
}

// CHECK: flow.func private @importCustomResultDims(%arg0: tensor<1x?xi32>, %arg1: i32, %arg2: tensor<?xf32>) -> (tensor<2x?xf32>, tensor<?xi8>)
util.func private @importCustomResultDims(%arg0: tensor<1x?xi32>, %arg1: i32, %arg2: tensor<?xf32>) -> (tensor<2x?xf32>, tensor<?xi8>) attributes {
  iree.abi.streamable,
  iree.abi.result_dims = @calculateResultDims
}

// CHECK: util.func private @callerCustomResultDims
util.func private @callerCustomResultDims(%arg0: tensor<1x?xi32>, %arg1: i32, %arg2: tensor<?xf32>) -> (tensor<2x?xf32>, tensor<?xi8>) {
  // CHECK-DAG: %[[ARG0_DIM1:.+]] = tensor.dim %arg0, %c1
  // CHECK-DAG: %[[ARG2_DIM0:.+]] = tensor.dim %arg2, %c0
  // CHECK: %[[RET_DIMS:.+]]:2 = util.call @calculateResultDims(%arg0, %arg1, %arg2) : (tensor<1x?xi32>, i32, tensor<?xf32>) -> (index, index)
  // CHECK: %[[RETS:.+]]:2 = flow.call @importCustomResultDims(%arg0, %arg1, %arg2) : (tensor<1x?xi32>{%[[ARG0_DIM1]]}, i32, tensor<?xf32>{%[[ARG2_DIM0]]}) -> (tensor<2x?xf32>{%[[RET_DIMS]]#0}, tensor<?xi8>{%[[RET_DIMS]]#1})
  %0:2 = util.call @importCustomResultDims(%arg0, %arg1, %arg2) : (tensor<1x?xi32>, i32, tensor<?xf32>) -> (tensor<2x?xf32>, tensor<?xi8>)
  // CHECK: util.return %[[RETS]]#0, %[[RETS]]#1
  util.return %0#0, %0#1 : tensor<2x?xf32>, tensor<?xi8>
}

// -----

// A tied dynamic result may infer its dimensions from any matching operand,
// even when the declaration has no result attribute dictionary.
// CHECK-LABEL: flow.func private @tiedToSecondOperand
// CHECK-SAME: -> %arg1
util.func private @tiedToSecondOperand(%arg0: i32, %arg1: tensor<?xf32>)
    -> (%arg1) attributes {iree.abi.streamable}

// CHECK-LABEL: util.func private @callerTiedToSecondOperand
util.func private @callerTiedToSecondOperand(%arg0: i32, %arg1: tensor<?xf32>)
    -> tensor<?xf32> {
  // CHECK: %[[DIM:.+]] = tensor.dim %arg1, %c0 : tensor<?xf32>
  // CHECK: %[[RESULT:.+]] = flow.call @tiedToSecondOperand(%arg0, %arg1) : (i32, tensor<?xf32>{%[[DIM]]}) -> %arg1
  %result = util.call @tiedToSecondOperand(%arg0, %arg1) : (i32, tensor<?xf32>) -> (%arg1)
  util.return %result : tensor<?xf32>
}

// -----

util.func private @calculateTiedResultDim(%arg0: i32, %arg1: tensor<?xf32>)
    -> index {
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %arg1, %c0 : tensor<?xf32>
  util.return %dim : index
}

// An explicit result-dimension function takes precedence over tied-dimension
// inference.
// CHECK-LABEL: flow.func private @tiedWithResultDims
util.func private @tiedWithResultDims(%arg0: i32, %arg1: tensor<?xf32>)
    -> (%arg1) attributes {iree.abi.streamable,
                           iree.abi.result_dims = @calculateTiedResultDim}

// CHECK-LABEL: util.func private @callerTiedWithResultDims
util.func private @callerTiedWithResultDims(%arg0: i32, %arg1: tensor<?xf32>)
    -> tensor<?xf32> {
  // CHECK: %[[DIMS:.+]] = util.call @calculateTiedResultDim(%arg0, %arg1) : (i32, tensor<?xf32>) -> index
  // CHECK: %[[RESULT:.+]] = flow.call @tiedWithResultDims(%arg0, %arg1) : (i32, tensor<?xf32>{%[[ARGDIM:.+]]}) -> %arg1{%[[DIMS]]}
  %result = util.call @tiedWithResultDims(%arg0, %arg1) : (i32, tensor<?xf32>) -> (%arg1)
  util.return %result : tensor<?xf32>
}

// -----

// Nested result-dimension helpers are lifted to a flat private symbol so that
// calls preserve the referenced symbol instead of resolving a same-named decoy.
// CHECK-LABEL: flow.func private @nativeTarget
// CHECK-SAME: iree.abi.tied = 1 : i64
// CHECK-SAME: iree.abi.tied = 2 : i64
// CHECK-SAME: iree.abi.tied = 3 : i64
// CHECK-LABEL: util.func public @calculateDims
// CHECK: arith.constant 0 : index
// CHECK: module @shape_scope
// CHECK: util.func nested @calculateDims
// CHECK: util.call @privateDims
// CHECK: util.func private @stillUsesOriginal
// CHECK: util.call @calculateDims
// CHECK-LABEL: util.func private @callerNestedResultDims
// CHECK: %[[CALCULATED_DIMS:.+]]:2 = util.call @__iree_result_dims_calculateDims_1
// CHECK: flow.call @nativeTarget
// CHECK-SAME: -> (tensor<?xf32>{%[[CALCULATED_DIMS]]#0}, tensor<2x?xf32>{%[[CALCULATED_DIMS]]#1}, tensor<4xi8>)
// CHECK-LABEL: util.func private @__iree_result_dims_calculateDims_1
// CHECK: util.call @__iree_result_dims_privateDims_0
// CHECK-LABEL: util.func private @__iree_result_dims_privateDims_0
// CHECK: %[[DIM_A:.+]] = tensor.dim %arg1, %c0
// CHECK: %[[DIM_B:.+]] = tensor.dim %arg2, %c1
// CHECK: util.return %[[DIM_A]], %[[DIM_B]]
util.func private @__iree_result_dims_calculateDims_0(
    %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
    %c: tensor<4xi8>) -> (index, index) {
  %zero = arith.constant 0 : index
  util.return %zero, %zero : index, index
}
util.func private @nativeTarget(
    %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
    %c: tensor<4xi8>)
    -> (tensor<?xf32> {iree.abi.tied = 1 : i64},
        tensor<2x?xf32> {iree.abi.tied = 2 : i64},
        tensor<4xi8> {iree.abi.tied = 3 : i64})
    attributes {iree.abi.streamable,
                iree.abi.result_dims = @shape_scope::@calculateDims}
util.func @calculateDims(
    %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
    %c: tensor<4xi8>) -> (index, index) {
  %zero = arith.constant 0 : index
  util.return %zero, %zero : index, index
}
module @shape_scope {
  util.func nested @calculateDims(
      %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
      %c: tensor<4xi8>) -> (index, index) {
    %0:2 = util.call @privateDims(%prefix, %a, %b, %c)
        : (tensor<2xi32>, tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>)
        -> (index, index)
  util.return %0#0, %0#1 : index, index
  }
  util.func private @privateDims(
      %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
      %c: tensor<4xi8>) -> (index, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %dimA = tensor.dim %a, %c0 : tensor<?xf32>
    %dimB = tensor.dim %b, %c1 : tensor<2x?xf32>
    util.return %dimA, %dimB : index, index
  }
  util.func private @stillUsesOriginal(
      %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
      %c: tensor<4xi8>) -> (index, index) {
    %0:2 = util.call @calculateDims(%prefix, %a, %b, %c)
        : (tensor<2xi32>, tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>)
        -> (index, index)
    util.return %0#0, %0#1 : index, index
  }
}
util.func private @callerNestedResultDims(
    %prefix: tensor<2xi32>, %a: tensor<?xf32>, %b: tensor<2x?xf32>,
    %c: tensor<4xi8>)
    -> (tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>) {
  %0:3 = util.call @nativeTarget(%prefix, %a, %b, %c)
      : (tensor<2xi32>, tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>)
      -> (tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>)
  util.return %0#0, %0#1, %0#2
      : tensor<?xf32>, tensor<2x?xf32>, tensor<4xi8>
}

// -----

// Nested func helpers are converted to Util in an isolated closure before the
// native call uses the lifted symbol.
// CHECK-LABEL: flow.func private @nativeTarget
// CHECK: module @shape_scope
// CHECK: func.func nested @calculateDims
// CHECK-LABEL: util.func private @callerNestedFuncResultDims
// CHECK: util.call @__iree_result_dims_calculateDims_0
// CHECK-LABEL: util.func private @__iree_result_dims_calculateDims_0
// CHECK: tensor.dim %arg1
util.func private @nativeTarget(%prefix: tensor<1xi32>, %a: tensor<?xf32>)
    -> (tensor<?xf32>)
    attributes {iree.abi.streamable,
                iree.abi.result_dims = @shape_scope::@calculateDims}
module @shape_scope {
  func.func nested @calculateDims(%prefix: tensor<1xi32>, %a: tensor<?xf32>)
      -> index {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %a, %c0 : tensor<?xf32>
    return %dim : index
  }
}
util.func private @callerNestedFuncResultDims(
    %prefix: tensor<1xi32>, %a: tensor<?xf32>) -> tensor<?xf32> {
  %result = util.call @nativeTarget(%prefix, %a)
      : (tensor<1xi32>, tensor<?xf32>) -> tensor<?xf32>
  util.return %result : tensor<?xf32>
}

// EXTERNAL-DEP-ERROR: cross-scope result-dimension helpers must use nested visibility
// EXTERNAL-DEP-ERROR: util.func private @valid_first
// EXTERNAL-DEP-ERROR-NOT: flow.func private @valid_first
// EXTERNAL-DEP-ERROR-NOT: __iree_result_dims_
// BEGIN-RESULT-DIMS-EXTERNAL-TEST
// module {
//   util.func private @valid_first(%arg0: tensor<?xf32>) -> (%arg0)
//       attributes {iree.abi.streamable}
//   util.func private @nested_ref(%prefix: tensor<2xi32>, %arg0: tensor<?xf32>)
//       -> tensor<?xf32>
//       attributes {iree.abi.streamable,
//                   iree.abi.result_dims = @shape_scope::@calculate_dims}
//   module @shape_scope {
//     util.func @calculate_dims(
//         %prefix: tensor<2xi32>, %arg0: tensor<?xf32>) -> index {
//       %0 = util.call @external_dims(%prefix, %arg0)
//           : (tensor<2xi32>, tensor<?xf32>) -> index
//       util.return %0 : index
//     }
//     util.func private @external_dims(
//         %prefix: tensor<2xi32>, %arg0: tensor<?xf32>) -> index
//   }
// }
// END-RESULT-DIMS-EXTERNAL-TEST

// -----

// Native call slot metadata belongs to the payload slots. A dimension helper
// has a different result count and must not inherit payload result attributes.
util.func private @metadataTarget(%x: tensor<?x?xf32>)
    -> (%x, tensor<4xi32>, i32)
    attributes {iree.abi.streamable, iree.abi.result_dims = @metadataDims}
util.func private @metadataDims(%x: tensor<?x?xf32>) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %x, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %x, %c1 : tensor<?x?xf32>
  util.return %d0, %d1 : index, index
}
// CHECK-LABEL: util.func public @callerMetadata
util.func @callerMetadata(%x: tensor<?x?xf32>)
    -> (tensor<?x?xf32>, tensor<4xi32>, i32) {
  // CHECK: %[[DIMS:.+]]:2 = util.call @metadataDims(%arg0) : (tensor<?x?xf32>) -> (index, index)
  // CHECK: flow.call @metadataTarget(%arg0) <arg_attrs = [{test.arg}], res_attrs = [{test.dynamic}, {test.static}, {test.scalar}]> {test.call}
  // CHECK-SAME: -> (%arg0{{.*}}{%[[DIMS]]#0, %[[DIMS]]#1}, tensor<4xi32>, i32)
  %a, %b, %c = util.call @metadataTarget(%x)
      <arg_attrs = [{test.arg}],
       res_attrs = [{test.dynamic}, {test.static}, {test.scalar}]>
      {test.call} : (tensor<?x?xf32>) -> (%x, tensor<4xi32>, i32)
  util.return %a, %b, %c : tensor<?x?xf32>, tensor<4xi32>, i32
}
