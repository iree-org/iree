// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


func.func @signed_integer_to_f64() {
  %input = util.unfoldable_constant dense<[16777217, -16777217]> : tensor<2xi32>
  %result = stablehlo.convert %input : (tensor<2xi32>) -> tensor<2xf64>
  check.expect_eq_const(%result, dense<[16777217.0, -16777217.0]> : tensor<2xf64>) : tensor<2xf64>
  return
}

func.func @unsigned_integer_to_f64() {
  %input = util.unfoldable_constant dense<-1> : tensor<1xi32>
  %unsigned = stablehlo.bitcast_convert %input : (tensor<1xi32>) -> tensor<1xui32>
  %result = stablehlo.convert %unsigned : (tensor<1xui32>) -> tensor<1xf64>
  check.expect_eq_const(%result, dense<4294967295.0> : tensor<1xf64>) : tensor<1xf64>
  return
}

func.func @f64_to_signed_truncation() {
  %input = util.unfoldable_constant dense<[16777217.9, -16777217.9, 0.9, -0.9]> : tensor<4xf64>
  %result = stablehlo.convert %input : (tensor<4xf64>) -> tensor<4xi64>
  check.expect_eq_const(%result, dense<[16777217, -16777217, 0, 0]> : tensor<4xi64>) : tensor<4xi64>
  return
}

func.func @f64_to_unsigned_high_half() {
  %input = util.unfoldable_constant dense<[9223372036854777856.0, 18446744073709549568.0]> : tensor<2xf64>
  %unsigned = stablehlo.convert %input : (tensor<2xf64>) -> tensor<2xui64>
  %result = stablehlo.bitcast_convert %unsigned : (tensor<2xui64>) -> tensor<2xi64>
  check.expect_eq_const(%result, dense<[-9223372036854773760, -2048]> : tensor<2xi64>) : tensor<2xi64>
  return
}

func.func @narrow_integer_signedness_to_f64() {
  %input = util.unfoldable_constant dense<[-128, -1]> : tensor<2xi8>
  %signed = stablehlo.convert %input : (tensor<2xi8>) -> tensor<2xf64>
  %unsigned_input = stablehlo.bitcast_convert %input : (tensor<2xi8>) -> tensor<2xui8>
  %unsigned = stablehlo.convert %unsigned_input : (tensor<2xui8>) -> tensor<2xf64>
  check.expect_eq_const(%signed, dense<[-128.0, -1.0]> : tensor<2xf64>) : tensor<2xf64>
  check.expect_eq_const(%unsigned, dense<[128.0, 255.0]> : tensor<2xf64>) : tensor<2xf64>
  return
}
