// RUN: iree-opt --split-input-file --iree-input-conversion-demote-f64-to-f32 --verify-diagnostics %s | FileCheck %s

// NOTE: for more comprehensive tests see demote_i64_to_i32.mlir.

// CHECK-LABEL: util.func public @constantF64
// CHECK-SAME: () -> f32
util.func public @constantF64() -> f64 {
  // CHECK-NEXT: constant 1.234000e+02 : f32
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

// A bitcast observes the f64 representation of the demoted f32 value. Integer
// arithmetic preserves that representation even when native conversion flushes
// subnormals; no f64 computation remains in these demoted boundaries.

// CHECK-LABEL: util.func public @bitcastF64ToBits
//  CHECK-SAME:     %[[INPUT:.+]]: tensor<2x3xf32>
//       CHECK:   linalg.generic
//  CHECK-SAME:     ins(%[[INPUT]] : tensor<2x3xf32>)
//       CHECK:   ^bb0(%[[IN:.+]]: f32, %{{.+}}: i64):
//   CHECK-NOT:     f64
//       CHECK:     arith.bitcast %[[IN]] : f32 to i32
//       CHECK:     math.ctlz
//       CHECK:     linalg.yield %{{.+}} : i64
util.func public @bitcastF64ToBits(%input: tensor<2x3xf64>) -> tensor<2x3xi64> {
  %empty = tensor.empty() : tensor<2x3xi64>
  %bits = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%input : tensor<2x3xf64>) outs(%empty : tensor<2x3xi64>) {
  ^bb0(%in: f64, %out: i64):
    %cast = arith.bitcast %in : f64 to i64
    linalg.yield %cast : i64
  } -> tensor<2x3xi64>
  util.return %bits : tensor<2x3xi64>
}

// -----

// CHECK-LABEL: util.func public @bitcastBitsToF64
//       CHECK:   linalg.generic
//       CHECK:   ^bb0(%[[IN:.+]]: i64, %{{.+}}: f32):
//   CHECK-NOT:     f64
//       CHECK:     arith.minsi
//       CHECK:     arith.maxsi
//       CHECK:     %[[NARROW:.+]] = arith.bitcast %{{.+}} : i32 to f32
//       CHECK:     linalg.yield %[[NARROW]] : f32
//       CHECK:   -> tensor<3x2xf32>
util.func public @bitcastBitsToF64(%bits: tensor<3x2xi64>) -> tensor<3x2xf64> {
  %empty = tensor.empty() : tensor<3x2xf64>
  %value = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%bits : tensor<3x2xi64>) outs(%empty : tensor<3x2xf64>) {
  ^bb0(%in: i64, %out: f64):
    %cast = arith.bitcast %in : i64 to f64
    linalg.yield %cast : f64
  } -> tensor<3x2xf64>
  util.return %value : tensor<3x2xf64>
}

// -----

// Dynamic tensors require elementwise construction, not scalar constants with
// a dynamic tensor type.
// CHECK-LABEL: util.func public @tensorBitcasts
// CHECK-SAME: tensor<?x3xf32>
// CHECK: tensor.empty
// CHECK: linalg.map
// CHECK: math.ctlz
// CHECK: linalg.map
// CHECK: arith.minsi
// CHECK: arith.maxsi
// CHECK: util.return
util.func public @tensorBitcasts(%input: tensor<?x3xf64>) -> (tensor<?x3xi64>, tensor<?x3xf64>) {
  %bits = arith.bitcast %input : tensor<?x3xf64> to tensor<?x3xi64>
  %value = arith.bitcast %bits : tensor<?x3xi64> to tensor<?x3xf64>
  util.return %bits, %value : tensor<?x3xi64>, tensor<?x3xf64>
}

// -----

// CHECK-LABEL: util.func public @vectorBitcasts
// CHECK-SAME: vector<2x3xf32>
// CHECK: arith.bitcast %{{.+}} : vector<2x3xf32> to vector<2x3xi32>
// CHECK: math.ctlz
// CHECK: arith.bitcast %{{.+}} : vector<2x3xi32> to vector<2x3xf32>
// CHECK: util.return
util.func public @vectorBitcasts(%input: vector<2x3xf64>) -> (vector<2x3xi64>, vector<2x3xf64>) {
  %bits = arith.bitcast %input : vector<2x3xf64> to vector<2x3xi64>
  %value = arith.bitcast %bits : vector<2x3xi64> to vector<2x3xf64>
  util.return %bits, %value : vector<2x3xi64>, vector<2x3xf64>
}


// -----

// The physical f64 representation is ready before the completion fence is
// signalled, even though the function's logical input has been demoted.
// CHECK-LABEL: util.func public @transfersKeepF64Storage
// CHECK-SAME: %[[INPUT:.+]]: tensor<4x3xf32>
// CHECK: %[[WIDE:.+]] = linalg.map ins(%[[INPUT]] : tensor<4x3xf32>)
// CHECK: arith.bitcast %{{.+}} : i64 to f64
// CHECK: %[[READY:.+]] = hal.tensor.barrier join(%[[WIDE]] : tensor<4x3xf64>) => %arg1
// CHECK: %[[VIEW:.+]] = hal.tensor.export %[[READY]] : tensor<4x3xf64> -> !hal.buffer_view
// CHECK: %[[IMPORTED:.+]] = hal.tensor.import %arg2 : !hal.buffer_view -> tensor<4x3xf64>
// CHECK: linalg.map ins(%[[IMPORTED]] : tensor<4x3xf64>)
// CHECK: arith.bitcast %{{.+}} : f64 to i64
// CHECK: util.return
util.func public @transfersKeepF64Storage(%input: tensor<4x3xf64>, %fence: !hal.fence, %buffer: !hal.buffer_view) -> (!hal.buffer_view, tensor<4x3xf64>) {
  %ready = hal.tensor.barrier join(%input : tensor<4x3xf64>) => %fence : !hal.fence
  %view = hal.tensor.export %ready : tensor<4x3xf64> -> !hal.buffer_view
  %imported = hal.tensor.import %buffer : !hal.buffer_view -> tensor<4x3xf64>
  util.return %view, %imported : !hal.buffer_view, tensor<4x3xf64>
}

// -----

// CHECK-LABEL: util.func public @complexTransfersKeepF64Storage
// CHECK-SAME: %[[INPUT:.+]]: tensor<?x5xcomplex<f32>>
// CHECK: tensor.dim %[[INPUT]]
// CHECK: %[[WIDE:.+]] = linalg.map ins(%[[INPUT]] : tensor<?x5xcomplex<f32>>)
// CHECK: complex.re
// CHECK: complex.im
// CHECK: arith.bitcast %{{.+}} : i64 to f64
// CHECK: complex.create
// CHECK: hal.tensor.export %[[WIDE]] : tensor<?x5xcomplex<f64>>{{.*}} -> !hal.buffer_view
util.func public @complexTransfersKeepF64Storage(%input: tensor<?x5xcomplex<f64>>) -> !hal.buffer_view {
  %zero = arith.constant 0 : index
  %n = tensor.dim %input, %zero : tensor<?x5xcomplex<f64>>
  %view = hal.tensor.export %input : tensor<?x5xcomplex<f64>>{%n} -> !hal.buffer_view
  util.return %view : !hal.buffer_view
}

// -----

// Explicit view layout, byte offset, ownership, affinity and wait fence remain
// part of the import contract while its logical consumer uses f32.
// CHECK-LABEL: util.func public @importMetadata
// CHECK: hal.tensor.import on({{.+}}) wait(%arg1) => consume %arg0 offset(%arg2) "payload" : !hal.buffer -> tensor<2x3xf64>
// CHECK: linalg.map
// CHECK: util.return %{{.+}} : tensor<2x3xf32>
util.func public @importMetadata(%buffer: !hal.buffer, %fence: !hal.fence, %offset: index) -> tensor<2x3xf64> {
  %input = hal.tensor.import on(#hal.device.affinity<@device>) wait(%fence) => consume %buffer offset(%offset) "payload" : !hal.buffer -> tensor<2x3xf64>
  util.return %input : tensor<2x3xf64>
}

// -----

// A halfway value rounds to the even f32 mantissa, including when that means
// increasing its magnitude. Truncating the mantissa would choose the lower one.
// CHECK-LABEL: util.func public @round_scalar_to_even
// CHECK: arith.constant 1.00000024 : f32
util.func public @round_scalar_to_even() -> f64 {
  %value = arith.constant 1.000000178813934326171875 : f64
  util.return %value : f64
}

// -----

// Both possible even neighbours and both signs use the same rounding policy.
// CHECK-LABEL: util.func public @round_dense_to_even
// CHECK: arith.constant dense<[1.000000e+00, 1.00000024, -1.000000e+00, -1.00000024]> : tensor<4xf32>
util.func public @round_dense_to_even() -> tensor<4xf64> {
  %value = arith.constant dense<[1.000000059604644775390625, 1.000000178813934326171875, -1.000000059604644775390625, -1.000000178813934326171875]> : tensor<4xf64>
  util.return %value : tensor<4xf64>
}

// -----

// Splat conversion uses the scalar attribute path while retaining its shape.
// CHECK-LABEL: util.func public @round_splat_to_even
// CHECK: arith.constant dense<1.00000024> : tensor<2xf32>
util.func public @round_splat_to_even() -> tensor<2xf64> {
  %value = arith.constant dense<1.000000178813934326171875> : tensor<2xf64>
  util.return %value : tensor<2xf64>
}

// -----

// Convert both components, including halfway values with different even
// neighbours. The complex element type and its payload must change together.
// CHECK-LABEL: util.func public @round_complex_dense_to_even
// CHECK: arith.constant dense<[(1.000000e+00,-1.00000024), (-1.00000024,1.000000e+00)]> : tensor<2xcomplex<f32>>
util.func public @round_complex_dense_to_even() -> tensor<2xcomplex<f64>> {
  %value = arith.constant dense<[(1.000000059604644775390625, -1.000000178813934326171875), (-1.000000178813934326171875, 1.000000059604644775390625)]> : tensor<2xcomplex<f64>>
  util.return %value : tensor<2xcomplex<f64>>
}

// -----

// A complex splat retains its shape and the imaginary component's signed zero.
// CHECK-LABEL: util.func public @round_complex_splat_to_even
// CHECK: arith.constant dense<(1.00000024,-0.000000e+00)> : tensor<2x3xcomplex<f32>>
util.func public @round_complex_splat_to_even() -> tensor<2x3xcomplex<f64>> {
  %value = arith.constant dense<(1.000000178813934326171875, -0.0)> : tensor<2x3xcomplex<f64>>
  util.return %value : tensor<2x3xcomplex<f64>>
}

// -----

// CHECK-LABEL: util.func public @empty_complex_constant
// CHECK: arith.constant dense<> : tensor<0xcomplex<f32>>
util.func public @empty_complex_constant() -> tensor<0xcomplex<f64>> {
  %value = arith.constant dense<> : tensor<0xcomplex<f64>>
  util.return %value : tensor<0xcomplex<f64>>
}

// -----

// Special values use the component conversion, with no real/imaginary swap.
// CHECK-LABEL: util.func public @complex_special_values
// CHECK: arith.constant dense<[(0x7F800000,0x7FC00000), (0.000000e+00,-0.000000e+00)]> : tensor<2xcomplex<f32>>
util.func public @complex_special_values() -> tensor<2xcomplex<f64>> {
  %value = arith.constant dense<[(0x7FF0000000000000, 0x7FF8000000000000), (0.0, -0.0)]> : tensor<2xcomplex<f64>>
  util.return %value : tensor<2xcomplex<f64>>
}

// -----

// Affine quantization arithmetic runs in the scale's element type, so f64
// scales keep their type; other users see a demoted copy.

// CHECK-LABEL: util.func public @keepsDequantizeScale
//  CHECK-SAME:     %[[PAYLOAD:[A-Za-z0-9]+]]: tensor<4x5x3xi8>, %[[OTHER:[A-Za-z0-9]+]]: tensor<3xf32>
//  CHECK-SAME:     -> (tensor<4x5x3xf32>, tensor<3xf32>)
//       CHECK:   %[[SCALE:.+]] = arith.constant dense<[1.000000e-01, 2.000000e-01, 3.000000e-01]> : tensor<3xf64>
//       CHECK:   %[[NARROW:.+]] = linalg.map ins(%[[SCALE]] : tensor<3xf64>)
//  CHECK-SAME:     outs(%{{.+}} : tensor<3xf32>)
//       CHECK:     arith.bitcast %{{.+}} : f64 to i64
//       CHECK:     arith.minsi
//       CHECK:     arith.maxsi
//       CHECK:     linalg.yield %{{.+}} : f32
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%[[PAYLOAD]], %[[SCALE]], %{{.+}} : tensor<4x5x3xi8>, tensor<3xf64>, tensor<3xi64>)
//       CHECK:   arith.addf %[[OTHER]], %[[NARROW]] : tensor<3xf32>
util.func public @keepsDequantizeScale(%payload: tensor<4x5x3xi8>, %other: tensor<3xf64>) -> (tensor<4x5x3xf32>, tensor<3xf64>) {
  %scale = arith.constant dense<[1.000000e-01, 2.000000e-01, 3.000000e-01]> : tensor<3xf64>
  %zero_point = arith.constant dense<[0, 5, -9]> : tensor<3xi64>
  %init = tensor.empty() : tensor<4x5x3xf32>
  %result = iree_linalg_ext.dequantize_affine <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>]> ins(%payload, %scale, %zero_point : tensor<4x5x3xi8>, tensor<3xf64>, tensor<3xi64>) outs(%init : tensor<4x5x3xf32>) -> tensor<4x5x3xf32>
  %sum = arith.addf %scale, %other : tensor<3xf64>
  util.return %result, %sum : tensor<4x5x3xf32>, tensor<3xf64>
}

// -----

// The f64 computation of a narrowed scale and zero point keeps its type; an
// unrelated f64 computation is demoted.

// CHECK-LABEL: util.func public @keepsQuantizeParameterComputation
//  CHECK-SAME:     %[[INPUT:[A-Za-z0-9]+]]: tensor<4x5x3xf32>, %[[LO:[A-Za-z0-9]+]]: f32, %[[HI:[A-Za-z0-9]+]]: f32, %[[DATA:[A-Za-z0-9]+]]: tensor<2x7xf32>
//   CHECK-DAG:   %[[RANGE:.+]] = arith.constant 2.550000e+02 : f64
//   CHECK-DAG:   %[[LO64:.+]] = arith.extf %[[LO]] : f32 to f64
//   CHECK-DAG:   %[[HI64:.+]] = arith.extf %[[HI]] : f32 to f64
//       CHECK:   %[[WIDTH:.+]] = arith.subf %[[HI64]], %[[LO64]] : f64
//       CHECK:   %[[SCALE64:.+]] = arith.divf %[[WIDTH]], %[[RANGE]] : f64
//       CHECK:   %[[SCALE32:.+]] = arith.truncf %[[SCALE64]] : f64 to f32
//       CHECK:   %[[SCALE:.+]] = tensor.from_elements %[[SCALE32]] : tensor<f32>
//       CHECK:   %[[SHIFT:.+]] = arith.divf %[[LO64]], %[[SCALE64]] : f64
//       CHECK:   %[[ZP64:.+]] = arith.fptosi %[[SHIFT]] : f64 to i64
//       CHECK:   %[[ZP:.+]] = tensor.from_elements %[[ZP64]] : tensor<i64>
//       CHECK:   iree_linalg_ext.quantize_affine
//  CHECK-SAME:     ins(%[[INPUT]], %[[SCALE]], %[[ZP]] : tensor<4x5x3xf32>, tensor<f32>, tensor<i64>)
//       CHECK:   arith.addf %[[DATA]], %[[DATA]] : tensor<2x7xf32>
util.func public @keepsQuantizeParameterComputation(%input: tensor<4x5x3xf32>, %lo: f32, %hi: f32, %data: tensor<2x7xf64>) -> (tensor<4x5x3xi8>, tensor<2x7xf64>) {
  %range = arith.constant 2.550000e+02 : f64
  %lo64 = arith.extf %lo : f32 to f64
  %hi64 = arith.extf %hi : f32 to f64
  %width = arith.subf %hi64, %lo64 : f64
  %scale64 = arith.divf %width, %range : f64
  %scale32 = arith.truncf %scale64 : f64 to f32
  %scale = tensor.from_elements %scale32 : tensor<f32>
  %shift = arith.divf %lo64, %scale64 : f64
  %zero_point64 = arith.fptosi %shift : f64 to i64
  %zero_point = tensor.from_elements %zero_point64 : tensor<i64>
  %init = tensor.empty() : tensor<4x5x3xi8>
  %result = iree_linalg_ext.quantize_affine <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> ()>, affine_map<(d0, d1, d2) -> ()>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], quant_max = 127, quant_min = -128, reciprocal_scale> ins(%input, %scale, %zero_point : tensor<4x5x3xf32>, tensor<f32>, tensor<i64>) outs(%init : tensor<4x5x3xi8>) -> tensor<4x5x3xi8>
  %doubled = arith.addf %data, %data : tensor<2x7xf64>
  util.return %result, %doubled : tensor<4x5x3xi8>, tensor<2x7xf64>
}

// -----

// A scale narrowed inside a region keeps the f64 value it reads from above.

// CHECK-LABEL: util.func public @keepsScaleNarrowedInRegion
//       CHECK:   %[[SCALE64:.+]] = arith.constant 3.000000e-01 : f64
//       CHECK:   %[[SCALE:.+]] = linalg.generic
//       CHECK:     arith.truncf %[[SCALE64]] : f64 to f32
//       CHECK:   iree_linalg_ext.dequantize_affine
//  CHECK-SAME:     ins(%{{.+}}, %[[SCALE]], %{{.+}} : tensor<6x2xi8>, tensor<f32>, tensor<i64>)
util.func public @keepsScaleNarrowedInRegion(%payload: tensor<6x2xi8>) -> tensor<6x2xf32> {
  %scale64 = arith.constant 3.000000e-01 : f64
  %zero_point = arith.constant dense<3> : tensor<i64>
  %empty = tensor.empty() : tensor<f32>
  %scale = linalg.generic {indexing_maps = [affine_map<() -> ()>], iterator_types = []} outs(%empty : tensor<f32>) {
  ^bb0(%out: f32):
    %narrow = arith.truncf %scale64 : f64 to f32
    linalg.yield %narrow : f32
  } -> tensor<f32>
  %init = tensor.empty() : tensor<6x2xf32>
  %result = iree_linalg_ext.dequantize_affine <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>]> ins(%payload, %scale, %zero_point : tensor<6x2xi8>, tensor<f32>, tensor<i64>) outs(%init : tensor<6x2xf32>) -> tensor<6x2xf32>
  util.return %result : tensor<6x2xf32>
}
