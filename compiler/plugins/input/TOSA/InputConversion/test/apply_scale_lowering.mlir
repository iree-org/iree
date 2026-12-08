// RUN: iree-compile --compile-to=input --split-input-file %s | FileCheck %s

// tosa.apply_scale operations generated during TOSA to linalg lowering are
// left for the backends, which pick a 32-bit or 64-bit lowering for their
// target.

// tosa.mul with a non-zero integer shift lowers through tosa.apply_scale
//
// CHECK-LABEL: util.func public @shifted_mul
// CHECK:         linalg.generic
// CHECK:           tosa.apply_scale {{.+}} rounding_mode<SINGLE_ROUND> : (i32, i32, i8) -> i32
// CHECK:         return
func.func @shifted_mul(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4xi32> {
  %shift = "tosa.const"() {values = dense<1> : tensor<1xi8>} : () -> tensor<1xi8>
  %0 = tosa.mul %arg0, %arg1, %shift : (tensor<4xi32>, tensor<4xi32>, tensor<1xi8>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

// Quantized tosa.avg_pool2d also lowers through tosa.apply_scale
//
// CHECK-LABEL: util.func public @quantized_avg_pool
// CHECK:         linalg.generic
// CHECK:           tosa.apply_scale {{.+}} : (i32, i32, i8) -> i32
// CHECK:         return
func.func @quantized_avg_pool(%arg0: tensor<1x2x4x1xi8>) -> tensor<1x1x3x1xi8> {
  %input_zp = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
  %output_zp = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
  %0 = tosa.avg_pool2d %arg0, %input_zp, %output_zp kernel([2, 2]) stride([1, 1]) pad([0, 0, 0, 0]) acc_type(i32) : (tensor<1x2x4x1xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x3x1xi8>
  return %0 : tensor<1x1x3x1xi8>
}
