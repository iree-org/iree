// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Cases that need f64 bits f32 cannot hold; targets that demote f64 to
// f32 cannot run them.

func.func @quantized_select_f64_precision() {
  %operand_raw = util.unfoldable_constant dense<[16777216, 16777217]> : tensor<2xi32>
  %source_raw = util.unfoldable_constant dense<[7]> : tensor<1xi32>
  %init_raw = util.unfoldable_constant dense<0> : tensor<i32>
  %operand = stablehlo.bitcast_convert %operand_raw : (tensor<2xi32>) -> tensor<2x!quant.uniform<i32:f64, 1.0>>
  %source = stablehlo.bitcast_convert %source_raw : (tensor<1xi32>) -> tensor<1x!quant.uniform<i32:f64, 1.0>>
  %init = stablehlo.bitcast_convert %init_raw : (tensor<i32>) -> tensor<!quant.uniform<i32:f64, 1.0>>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<!quant.uniform<i32:f64, 1.0>>, %rhs: tensor<!quant.uniform<i32:f64, 1.0>>):
      %keep = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<i32:f64, 1.0>>, tensor<!quant.uniform<i32:f64, 1.0>>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%lhs: tensor<!quant.uniform<i32:f64, 1.0>>, %rhs: tensor<!quant.uniform<i32:f64, 1.0>>):
      stablehlo.return %rhs : tensor<!quant.uniform<i32:f64, 1.0>>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2x!quant.uniform<i32:f64, 1.0>>, tensor<1x!quant.uniform<i32:f64, 1.0>>, tensor<!quant.uniform<i32:f64, 1.0>>) -> tensor<2x!quant.uniform<i32:f64, 1.0>>
  %raw = stablehlo.bitcast_convert %result : (tensor<2x!quant.uniform<i32:f64, 1.0>>) -> tensor<2xi32>
  check.expect_eq_const(%raw, dense<[0, 7]> : tensor<2xi32>) : tensor<2xi32>
  return
}
