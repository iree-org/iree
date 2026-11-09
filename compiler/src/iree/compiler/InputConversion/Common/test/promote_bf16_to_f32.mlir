// RUN: iree-opt --split-input-file --iree-input-conversion-promote-bf16-to-f32 %s | FileCheck %s

// CHECK: util.global {{.*}} : tensor<4xf32>
// CHECK-LABEL: util.func public @simple_bf16() -> tensor<4xf32>
// CHECK-NEXT: %{{.*}} = util.global.address @__global : !util.ptr<tensor<4xf32>>
// CHECK-NEXT: %{{.*}} = util.global.load.indirect %{{.*}} : !util.ptr<tensor<4xf32>> -> tensor<4xf32>
// CHECK-NEXT: util.return %{{.*}} : tensor<4xf32>
util.global private @"__global" = dense<[1.000000e+01, 5.000000e+00, 1.000000e+01, 5.000000e+00]> : tensor<4xbf16>
util.func public @simple_bf16() -> (tensor<4xbf16>) {
  %0 = util.global.address @"__global" : !util.ptr<tensor<4xbf16>>
  %1 = util.global.load.indirect %0 : !util.ptr<tensor<4xbf16>> -> tensor<4xbf16>
  util.return %1 : tensor<4xbf16>
}

// -----

// CHECK: util.global
// CHECK-NOT: bf16
// CHECK-LABEL: util.func public @nested_region_bf16()
// CHECK-NOT: bf16
// CHECK: util.return %{{.*}} : tensor<?xf32>
util.global private @"__global" = dense<[1.000000e+01, 5.000000e+00, 1.000000e+01, 5.000000e+00]> : tensor<4xbf16>
util.func public @nested_region_bf16() -> (tensor<?xbf16>) {
  %0 = util.global.address @"__global" : !util.ptr<tensor<4xbf16>>
  %1 = util.global.load.indirect %0 : !util.ptr<tensor<4xbf16>> -> tensor<4xbf16>
  %c4 = arith.constant 4 : index
  %2 = tensor.generate %c4 {
  ^bb0(%arg0: index) :
    %element = tensor.extract %1[%arg0] : tensor<4xbf16>
    tensor.yield %element : bf16
  } : tensor<?xbf16>
  util.return %2 : tensor<?xbf16>
}

// -----

// Bitcasts observe the original storage width, even when logical values use f32.
// CHECK-LABEL: func.func private @to_storage(
// CHECK-SAME: %[[VALUE:[a-zA-Z0-9_]+]]: tensor<4xf32>
// CHECK: %[[PHYSICAL:.+]] = arith.truncf %[[VALUE]] : tensor<4xf32> to tensor<4xbf16>
// CHECK: %[[BITS:.+]] = arith.bitcast %[[PHYSICAL]] : tensor<4xbf16> to tensor<4xi16>
// CHECK: return %[[BITS]] : tensor<4xi16>
func.func private @to_storage(%value: tensor<4xbf16>) -> tensor<4xi16> {
  %bits = arith.bitcast %value : tensor<4xbf16> to tensor<4xi16>
  return %bits : tensor<4xi16>
}

// -----

// CHECK-LABEL: func.func private @from_storage(
// CHECK-SAME: %[[BITS:[a-zA-Z0-9_]+]]: tensor<4xi16>
// CHECK: %[[PHYSICAL:.+]] = arith.bitcast %[[BITS]] : tensor<4xi16> to tensor<4xbf16>
// CHECK: %[[VALUE:.+]] = arith.extf %[[PHYSICAL]] : tensor<4xbf16> to tensor<4xf32>
// CHECK: return %[[VALUE]] : tensor<4xf32>
func.func private @from_storage(%bits: tensor<4xi16>) -> tensor<4xbf16> {
  %value = arith.bitcast %bits : tensor<4xi16> to tensor<4xbf16>
  return %value : tensor<4xbf16>
}

// -----

// The physical BF16 value must be ready before its transfer fence signals.
// CHECK-LABEL: func.func private @transfersKeepBf16Storage(
// CHECK-SAME: %[[INPUT:[a-zA-Z0-9_]+]]: tensor<4x3xf32>
// CHECK: %[[PHYSICAL:.+]] = arith.truncf %[[INPUT]] : tensor<4x3xf32> to tensor<4x3xbf16>
// CHECK: %[[READY:.+]] = hal.tensor.barrier join(%[[PHYSICAL]] : tensor<4x3xbf16>) => %arg1
// CHECK: %[[VIEW:.+]] = hal.tensor.export %[[READY]] : tensor<4x3xbf16> -> !hal.buffer_view
// CHECK: %[[IMPORTED:.+]] = hal.tensor.import %arg2 : !hal.buffer_view -> tensor<4x3xbf16>
// CHECK: %[[RESULT:.+]] = arith.extf %[[IMPORTED]] : tensor<4x3xbf16> to tensor<4x3xf32>
// CHECK: return %[[VIEW]], %[[RESULT]] : !hal.buffer_view, tensor<4x3xf32>
func.func private @transfersKeepBf16Storage(%input: tensor<4x3xbf16>, %fence: !hal.fence, %buffer: !hal.buffer_view) -> (!hal.buffer_view, tensor<4x3xbf16>) {
  %ready = hal.tensor.barrier join(%input : tensor<4x3xbf16>) => %fence : !hal.fence
  %view = hal.tensor.export %ready : tensor<4x3xbf16> -> !hal.buffer_view
  %imported = hal.tensor.import %buffer : !hal.buffer_view -> tensor<4x3xbf16>
  return %view, %imported : !hal.buffer_view, tensor<4x3xbf16>
}

// -----

// BF16 promotion must not run the separate f64 materialization cleanup.
// CHECK-LABEL: func.func private @unrelated_f64(
// CHECK-SAME: %[[VALUE:[a-zA-Z0-9_]+]]: tensor<4xf32>
// CHECK-NEXT: %[[WIDE:.+]] = arith.extf %[[VALUE]] : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT: %[[BITS:.+]] = arith.bitcast %[[WIDE]] : tensor<4xf64> to tensor<4xi64>
// CHECK-NEXT: return %[[BITS]] : tensor<4xi64>
func.func private @unrelated_f64(%value: tensor<4xf32>) -> tensor<4xi64> {
  %wide = arith.extf %value : tensor<4xf32> to tensor<4xf64>
  %bits = arith.bitcast %wide : tensor<4xf64> to tensor<4xi64>
  return %bits : tensor<4xi64>
}
