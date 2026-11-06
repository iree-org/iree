// RUN: iree-opt --pass-pipeline='builtin.module(iree-util-test-conversion{structural-conversion=false},iree-abi-wrap-entry-points{invocation-model=coarse-fences})' %s | FileCheck %s

module {
  func.func private @mutate(%input: tensor<4xi32>) -> (tensor<4xi32> {iree.abi.tied = 0 : i64}) attributes {iree.abi.model = "coarse-fences", iree.abi.await_completion}

  func.func public @caller(%input: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %result = func.call @mutate(%input) : (tensor<4xi32>) -> tensor<4xi32>
    return %input, %result : tensor<4xi32>, tensor<4xi32>
  }
}

// CHECK-LABEL: util.func private @mutate(
// CHECK-SAME: -> (%arg0 {iree.abi.tied = 0 : i64})
// CHECK-LABEL: util.func private @_mutate(%arg0: tensor<4xi32>) -> (%arg0 {iree.abi.tied = 0 : i64})
// CHECK: %[[PREPARED:.+]] = hal.tensor.prepare_write
// CHECK: %[[WAIT:.+]] = hal.fence.create
// CHECK: %[[BARRIER:.+]] = hal.tensor.barrier join(%[[PREPARED]] : tensor<4xi32>) => %[[WAIT]]
// CHECK: %[[SIGNAL:.+]] = hal.fence.create
// CHECK: %[[VIEW:.+]] = hal.tensor.export %[[BARRIER]] : tensor<4xi32> -> !hal.buffer_view
// CHECK: %[[CALL_RESULT:.+]] = util.call @mutate(%[[VIEW]], %[[WAIT]], %[[SIGNAL]]) : (!hal.buffer_view, !hal.fence, !hal.fence) -> %[[VIEW]]
// CHECK-NEXT: %c-1_i32 = arith.constant -1 : i32
// CHECK: hal.fence.await until([%[[SIGNAL]]])
// CHECK-NEXT: util.status.check_ok
// CHECK: hal.tensor.import wait(%[[SIGNAL]]) => consume %[[CALL_RESULT]] : !hal.buffer_view -> tensor<4xi32>
// CHECK: util.return %{{.+}} : tensor<4xi32>
