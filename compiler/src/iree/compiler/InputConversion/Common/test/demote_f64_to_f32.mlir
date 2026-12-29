// RUN: iree-opt --split-input-file --iree-input-conversion-demote-f64-to-f32 --verify-diagnostics %s | FileCheck %s

// NOTE: for more comprehensive tests see demote_i64_to_i32.mlir.

// CHECK-LABEL: util.func public @constantF64
// CHECK-SAME: () -> f32
util.func public @constantF64() -> f64 {
  // CHECK-NEXT: constant 123.{{.+}} : f32
  %c1234 = arith.constant 123.4 : f64
  util.return %c1234 : f64
}

// -----

// CHECK-LABEL: util.func public @tensorTypesF64
// CHECK-SAME: (%arg0: tensor<4x4xf32>) -> tensor<4x4xf32>
util.func public @tensorTypesF64(%arg0 : tensor<4x4xf64>) -> tensor<4x4xf64> {
  // CHECK-NEXT: return %arg0 : tensor<4x4xf32>
  util.return %arg0 : tensor<4x4xf64>
}

// -----

//       CHECK: util.global {{.*}} : tensor<4xf32>
// CHECK-LABEL: util.func public @simple_f64() -> tensor<4xf32>
//  CHECK-NEXT: %{{.*}} = util.global.address @__global : !util.ptr<tensor<4xf32>>
//  CHECK-NEXT: %{{.*}} = util.global.load.indirect %{{.*}} : !util.ptr<tensor<4xf32>> -> tensor<4xf32>
//  CHECK-NEXT: util.return %{{.*}} : tensor<4xf32>
util.global private @"__global" = dense<[1.000000e+01, 5.000000e+00, 1.000000e+01, 5.000000e+00]> : tensor<4xf64>
util.func public @simple_f64() -> (tensor<4xf64>) {
  %0 = util.global.address @"__global" : !util.ptr<tensor<4xf64>>
  %1 = util.global.load.indirect %0 : !util.ptr<tensor<4xf64>> -> tensor<4xf64>
  util.return %1 : tensor<4xf64>
}

// -----

// CHECK: util.global
// CHECK-NOT: f64
// CHECK-LABEL: util.func public @nested_region_f64()
// CHECK-NOT: f64
// CHECK: util.return %{{.*}} : tensor<?xf32>
util.global private @"__global" = dense<[1.000000e+01, 5.000000e+00, 1.000000e+01, 5.000000e+00]> : tensor<4xf64>
util.func public @nested_region_f64() -> (tensor<?xf64>) {
  %0 = util.global.address @"__global" : !util.ptr<tensor<4xf64>>
  %1 = util.global.load.indirect %0 : !util.ptr<tensor<4xf64>> -> tensor<4xf64>
  %c4 = arith.constant 4 : index
  %2 = tensor.generate %c4 {
  ^bb0(%arg0: index) :
    %element = tensor.extract %1[%arg0] : tensor<4xf64>
    tensor.yield %element : f64
  } : tensor<?xf64>
  util.return %2 : tensor<?xf64>
}

// -----

// External functions with converted types are unsupported. Don't use the
// pass if you have them.

// expected-error @+1 {{not allowed}}
util.func private @extern_func(f64) -> f64
util.func public @caller(%arg: f64) -> f64 {
  %result = util.call @extern_func(%arg) : (f64) -> f64
  util.return %result : f64
}

// -----

// Check handling of width-sensitive arith casts.

// CHECK-LABEL: util.func public @arith.truncf(
// CHECK-SAME:      %[[ARG0:.*]]: f32) -> f32 {
// CHECK:         util.return %[[ARG0]] : f32
util.func public @arith.truncf(%arg0: f64) -> f32 {
  %0 = arith.truncf %arg0 : f64 to f32
  util.return %0 : f32
}

// -----

// CHECK-LABEL: util.func public @arith.extf(
// CHECK-SAME:      %[[ARG0:.*]]: f32) -> f32 {
// CHECK:         util.return %[[ARG0]] : f32
util.func public @arith.extf(%arg0: f32) -> f64 {
  %0 = arith.extf %arg0 : f32 to f64
  util.return %0 : f64
}

// -----

// CHECK-LABEL: util.func public @complexTypesF64
// CHECK-SAME: (%arg0: complex<f32>) -> complex<f32>
util.func public @complexTypesF64(%arg0 : complex<f64>) -> complex<f64> {
  // CHECK-NEXT: util.return %arg0 : complex<f32>
  util.return %arg0 : complex<f64>
}

// -----

// LLVM dialect functions are not supported.

// expected-error @+1 {{cannot determine function type of function}}
llvm.func @unsupported_llvm_func() -> f32 {
  %0 = llvm.mlir.constant(3.000000e+00 : f32) : f32
  llvm.return %0 : f32
}

// -----

// Encodings equal to the tensor type are converted with it.

// CHECK-LABEL: util.func public @halTensorImportExport
//       CHECK:   %[[IMPORT:.+]] = hal.tensor.import wait(%{{.+}}) => %{{.+}} "input0" : !hal.buffer_view -> tensor<4xf32>{{$}}
//       CHECK:   %[[ABS:.+]] = math.absf %[[IMPORT]] : tensor<4xf32>
//       CHECK:   %[[BARRIER:.+]] = hal.tensor.barrier join(%[[ABS]] : tensor<4xf32>)
//       CHECK:   hal.tensor.export %[[BARRIER]] "output0" : tensor<4xf32> -> !hal.buffer_view
util.func public @halTensorImportExport(%arg0: !hal.buffer_view, %arg1: !hal.fence, %arg2: !hal.fence) -> !hal.buffer_view {
  %0 = hal.tensor.import wait(%arg1) => %arg0 "input0" : !hal.buffer_view -> tensor<4xf64>
  %1 = math.absf %0 : tensor<4xf64>
  %2 = hal.tensor.barrier join(%1 : tensor<4xf64>) => %arg2 : !hal.fence
  %3 = hal.tensor.export %2 "output0" : tensor<4xf64> -> !hal.buffer_view
  util.return %3 : !hal.buffer_view
}

// -----

// CHECK-LABEL: util.func public @halTensorImportExportDynamic
//  CHECK-SAME:   (%[[ARG0:.+]]: !hal.buffer_view, %[[DIM:.+]]: index)
//       CHECK:   %[[IMPORT:.+]] = hal.tensor.import %[[ARG0]] : !hal.buffer_view -> tensor<?x4xf32>{%[[DIM]]}
//       CHECK:   %[[NEG:.+]] = arith.negf %[[IMPORT]] : tensor<?x4xf32>
//       CHECK:   hal.tensor.export %[[NEG]] : tensor<?x4xf32>{%[[DIM]]} -> !hal.buffer_view
util.func public @halTensorImportExportDynamic(%arg0: !hal.buffer_view, %dim: index) -> !hal.buffer_view {
  %0 = hal.tensor.import %arg0 : !hal.buffer_view -> tensor<?x4xf64>{%dim}
  %1 = arith.negf %0 : tensor<?x4xf64>
  %2 = hal.tensor.export %1 : tensor<?x4xf64>{%dim} -> !hal.buffer_view
  util.return %2 : !hal.buffer_view
}

// -----

// Encodings that differ from the tensor type are kept as explicit bitcasts.

// CHECK-LABEL: util.func public @halTensorExplicitEncoding
//       CHECK:   %[[IMPORT:.+]] = hal.tensor.import %{{.+}} : !hal.buffer_view -> tensor<4xf64> as tensor<4xi64>
//       CHECK:   %[[ADD:.+]] = arith.addi %[[IMPORT]], %[[IMPORT]] : tensor<4xi64>
//       CHECK:   hal.tensor.export %[[ADD]] : tensor<4xf64> as tensor<4xi64> -> !hal.buffer_view
util.func public @halTensorExplicitEncoding(%arg0: !hal.buffer_view) -> !hal.buffer_view {
  %0 = hal.tensor.import %arg0 : !hal.buffer_view -> tensor<4xf64> as tensor<4xi64>
  %1 = arith.addi %0, %0 : tensor<4xi64>
  %2 = hal.tensor.export %1 : tensor<4xf64> as tensor<4xi64> -> !hal.buffer_view
  util.return %2 : !hal.buffer_view
}
