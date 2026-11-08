// RUN: iree-compile --compile-to=input %s | FileCheck %s
// RUN: not iree-opt --pass-pipeline="builtin.module(func.func(iree-stablehlo-to-linalg-ext))" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=STANDALONE

// The quantized preprocessing dequantizes, factors in the expressed type and
// requantizes to the declared result type.
// CHECK-LABEL: util.func public @cholesky_quantized(
//  CHECK-SAME:   %{{.+}}: tensor<3x4x4xi8>) -> tensor<3x4x4xi8>
//       CHECK:   arith.sitofp
//       CHECK:   %[[L:.+]] = iree_linalg_ext.cholesky lower(true) ins(%{{.+}} : tensor<3x4x4xf32>) outs(%{{.+}} : tensor<3x4x4xf32>)
//       CHECK:   arith.fptosi %{{.+}} : f32 to i8

// Without that preprocessing the LinalgExt conversion names the precondition.
// STANDALONE: error: cholesky with quantized types requires quantized preprocessing
func.func @cholesky_quantized(%a: tensor<3x4x4x!quant.uniform<i8:f32, 0.5:2>>) -> tensor<3x4x4x!quant.uniform<i8:f32, 0.125:3>> {
  %0 = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x4x4x!quant.uniform<i8:f32, 0.5:2>>) -> tensor<3x4x4x!quant.uniform<i8:f32, 0.125:3>>
  return %0 : tensor<3x4x4x!quant.uniform<i8:f32, 0.125:3>>
}
