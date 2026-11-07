// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Polynomial range reduction can overflow its integer quadrant or lose the
// remainder at large finite arguments. Metal's precise functions reduce the
// full f32 range. Expected values below are rounded high-precision results.
func.func @large_finite_arguments() {
  %x = util.unfoldable_constant dense<[0xFF7FFFFF, -1.0e10, -10000.0, 0.0, 1.0, 10000.0, 1.0e10, 0x7F7FFFFF]> : tensor<8xf32>
  %sin = stablehlo.sine %x : tensor<8xf32>
  %cos = stablehlo.cosine %x : tensor<8xf32>
  check.expect_almost_eq_const(%sin, dense<[0x3F0599B3, 0x3EF99A64, 0x3E9C797D, 0.0, 0x3F576AA4, 0xBE9C797D, 0xBEF99A64, 0xBF0599B3]> : tensor<8xf32>, atol 2.0e-6) : tensor<8xf32>
  check.expect_almost_eq_const(%cos, dense<[0x3F5A5F96, 0x3F5F84C5, 0xBF73C074, 1.0, 0x3F0A5140, 0xBF73C074, 0x3F5F84C5, 0x3F5A5F96]> : tensor<8xf32>, atol 2.0e-6) : tensor<8xf32>
  return
}

func.func @negative_zero() {
  %x = util.unfoldable_constant dense<[0.0, -0.0]> : tensor<2xf32>
  %sin = stablehlo.sine %x : tensor<2xf32>
  %cos = stablehlo.cosine %x : tensor<2xf32>
  %sin_bits = stablehlo.bitcast_convert %sin : (tensor<2xf32>) -> tensor<2xi32>
  check.expect_eq_const(%sin_bits, dense<[0, -2147483648]> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%cos, dense<1.0> : tensor<2xf32>) : tensor<2xf32>
  return
}

func.func @nonfinite_arguments() {
  %x = util.unfoldable_constant dense<[0x7F800000, 0xFF800000, 0x7FC00000]> : tensor<3xf32>
  %sin = stablehlo.sine %x : tensor<3xf32>
  %cos = stablehlo.cosine %x : tensor<3xf32>
  %sin_nan = stablehlo.compare NE, %sin, %sin, FLOAT : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
  %cos_nan = stablehlo.compare NE, %cos, %cos, FLOAT : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
  check.expect_eq_const(%sin_nan, dense<true> : tensor<3xi1>) : tensor<3xi1>
  check.expect_eq_const(%cos_nan, dense<true> : tensor<3xi1>) : tensor<3xi1>
  return
}

func.func @half_arguments() {
  %x = util.unfoldable_constant dense<[-10000.0, -0.0, 1.0, 10000.0]> : tensor<4xf16>
  %sin = stablehlo.sine %x : tensor<4xf16>
  %cos = stablehlo.cosine %x : tensor<4xf16>
  check.expect_almost_eq_const(%sin, dense<[0.3056640625, -0.0, 0.84130859375, -0.3056640625]> : tensor<4xf16>, atol 1.0e-3) : tensor<4xf16>
  check.expect_almost_eq_const(%cos, dense<[-0.9521484375, 1.0, 0.54052734375, -0.9521484375]> : tensor<4xf16>, atol 1.0e-3) : tensor<4xf16>
  return
}
