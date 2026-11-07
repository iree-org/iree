// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

module {
func.func @overlapping_windows() {
    %operand = util.unfoldable_constant dense<[1.0, 3.0, 2.0]> : tensor<3xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<3xf32>, tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
    check.expect_eq_const(%result, dense<[10.0, 22.0, 10.0]> : tensor<3xf32>) : tensor<3xf32>
    return
  }

  func.func @padding_excluded_from_candidates() {
    %operand = util.unfoldable_constant dense<[-3.0, -1.0, -2.0]> : tensor<3xf32>
    %source = util.unfoldable_constant dense<[2.0, 3.0, 5.0]> : tensor<3xf32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 3>, window_strides = array<i64: 1>, padding = dense<[[1, 1]]> : tensor<1x2xi64>} : (tensor<3xf32>, tensor<3xf32>, tensor<f32>) -> tensor<3xf32>
    check.expect_eq_const(%result, dense<[10.0, 20.0, 10.0]> : tensor<3xf32>) : tensor<3xf32>
    return
  }

  func.func @rank0() {
    %operand = util.unfoldable_constant dense<4.0> : tensor<f32>
    %source = util.unfoldable_constant dense<7.0> : tensor<f32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64>, window_strides = array<i64>, padding = dense<> : tensor<0x2xi64>} : (tensor<f32>, tensor<f32>, tensor<f32>) -> tensor<f32>
    check.expect_eq_const(%result, dense<17.0> : tensor<f32>) : tensor<f32>
    return
  }

  func.func @unary_windows() {
    %operand = util.unfoldable_constant dense<[3.0, 1.0]> : tensor<2xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 1>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<2xf32>, tensor<2xf32>, tensor<f32>) -> tensor<2xf32>
    check.expect_eq_const(%result, dense<[15.0, 17.0]> : tensor<2xf32>) : tensor<2xf32>
    return
  }

  func.func @unary_windows_empty_defaults() {
    %operand = util.unfoldable_constant dense<[3.0, 1.0]> : tensor<2xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 1>, window_strides = array<i64>, padding = dense<> : tensor<0x2xi64>} : (tensor<2xf32>, tensor<2xf32>, tensor<f32>) -> tensor<2xf32>
    check.expect_eq_const(%result, dense<[15.0, 17.0]> : tensor<2xf32>) : tensor<2xf32>
    return
  }

  func.func @empty_source() {
    %operand = util.unfoldable_constant dense<> : tensor<0xf32>
    %source = util.unfoldable_constant dense<> : tensor<0xf32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 1>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<0xf32>, tensor<0xf32>, tensor<f32>) -> tensor<0xf32>
    check.expect_eq_const(%result, dense<> : tensor<0xf32>) : tensor<0xf32>
    return
  }

func.func @ties_ge() {
    %operand = util.unfoldable_constant dense<[2.0, 2.0, 1.0]> : tensor<3xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %init = util.unfoldable_constant dense<0.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %selected = "stablehlo.compare"(%lhs, %rhs) {
        compare_type = #stablehlo<comparison_type TOTALORDER>,
        comparison_direction = #stablehlo<comparison_direction GE>
      } : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%selected) : (tensor<i1>) -> ()
    }, {
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      "stablehlo.return"(%sum) : (tensor<f32>) -> ()
    }) {
      window_dimensions = array<i64: 2>,
      window_strides = array<i64: 1>
    } : (tensor<3xf32>, tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
    check.expect_eq_const(%result, dense<[5.0, 7.0, 0.0]> : tensor<3xf32>) : tensor<3xf32>
    return
  }

  func.func @ties_gt() {
    %operand = util.unfoldable_constant dense<[2.0, 2.0, 1.0]> : tensor<3xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %init = util.unfoldable_constant dense<0.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %selected = "stablehlo.compare"(%lhs, %rhs) {
        compare_type = #stablehlo<comparison_type TOTALORDER>,
        comparison_direction = #stablehlo<comparison_direction GT>
      } : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%selected) : (tensor<i1>) -> ()
    }, {
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      "stablehlo.return"(%sum) : (tensor<f32>) -> ()
    }) {
      window_dimensions = array<i64: 2>,
      window_strides = array<i64: 1>
    } : (tensor<3xf32>, tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
    check.expect_eq_const(%result, dense<[0.0, 12.0, 0.0]> : tensor<3xf32>) : tensor<3xf32>
    return
  }

  func.func private @dynamic_select_and_scatter(%operand: tensor<?xf32>, %source: tensor<?xf32>) -> tensor<?xf32> attributes {no_inline} {
    %init = util.unfoldable_constant dense<0.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %selected = "stablehlo.compare"(%lhs, %rhs) {
        compare_type = #stablehlo<comparison_type TOTALORDER>,
        comparison_direction = #stablehlo<comparison_direction GE>
      } : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%selected) : (tensor<i1>) -> ()
    }, {
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      "stablehlo.return"(%sum) : (tensor<f32>) -> ()
    }) {
      window_dimensions = array<i64: 2>,
      window_strides = array<i64: 1>
    } : (tensor<?xf32>, tensor<?xf32>, tensor<f32>) -> tensor<?xf32>
    return %result : tensor<?xf32>
  }

  func.func @dynamic_case() {
    %operand_static = util.unfoldable_constant dense<[1.0, 5.0, 3.0, 2.0]> : tensor<4xf32>
    %source_static = util.unfoldable_constant dense<[2.0, 4.0, 8.0]> : tensor<3xf32>
    %operand = tensor.cast %operand_static : tensor<4xf32> to tensor<?xf32>
    %source = tensor.cast %source_static : tensor<3xf32> to tensor<?xf32>
    %dynamic_result = func.call @dynamic_select_and_scatter(%operand, %source) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
    %result = tensor.cast %dynamic_result : tensor<?xf32> to tensor<4xf32>
    check.expect_eq_const(%result, dense<[0.0, 6.0, 8.0, 0.0]> : tensor<4xf32>) : tensor<4xf32>
    return
  }

func.func @promoted_scatter_region() {
    %operand = util.unfoldable_constant dense<[1, 3, 2]> : tensor<3xi8>
    %source = util.unfoldable_constant dense<[5, 7]> : tensor<2xi8>
    %init = util.unfoldable_constant dense<10> : tensor<i8>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<i8>, %rhs: tensor<i8>):
      %selected = "stablehlo.compare"(%lhs, %rhs) {
        comparison_direction = #stablehlo<comparison_direction GE>
      } : (tensor<i8>, tensor<i8>) -> tensor<i1>
      "stablehlo.return"(%selected) : (tensor<i1>) -> ()
    }, {
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<i32>
      "stablehlo.return"(%sum) : (tensor<i32>) -> ()
    }) {
      window_dimensions = array<i64: 2>,
      window_strides = array<i64: 1>
    } : (tensor<3xi8>, tensor<2xi8>, tensor<i8>) -> tensor<3xi32>
    check.expect_eq_const(%result, dense<[10, 22, 10]> : tensor<3xi32>) : tensor<3xi32>
    return
  }

func.func @boolean_overlap() {
    %operand = util.unfoldable_constant dense<[false, true, false]> : tensor<3xi1>
    %source = util.unfoldable_constant dense<[true, true]> : tensor<2xi1>
    %init = util.unfoldable_constant dense<false> : tensor<i1>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<i1>, tensor<i1>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
        %sum = stablehlo.or %lhs, %rhs : tensor<i1>
        stablehlo.return %sum : tensor<i1>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<3xi1>, tensor<2xi1>, tensor<i1>) -> tensor<3xi1>
    %bytes = stablehlo.convert %result : (tensor<3xi1>) -> tensor<3xi8>
    check.expect_eq_const(%bytes, dense<[0, 1, 0]> : tensor<3xi8>) : tensor<3xi8>
    return
  }

func.func @empty_source_nonempty_result() {
    %operand = util.unfoldable_constant dense<[1.0, 3.0]> : tensor<2xf32>
    %source = util.unfoldable_constant dense<> : tensor<0xf32>
    %init = util.unfoldable_constant dense<10.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 3>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<2xf32>, tensor<0xf32>, tensor<f32>) -> tensor<2xf32>
    check.expect_eq_const(%result, dense<[10.0, 10.0]> : tensor<2xf32>) : tensor<2xf32>
    return
  }

func.func @quantized_equal_parameters() {
    %operand_raw = util.unfoldable_constant dense<[1, 3, 2]> : tensor<3xi8>
    %source_raw = util.unfoldable_constant dense<[6, 10]> : tensor<2xi8>
    %init_raw = util.unfoldable_constant dense<2> : tensor<i8>
    %operand = stablehlo.bitcast_convert %operand_raw : (tensor<3xi8>) -> tensor<3x!quant.uniform<i8:f32, 0.1:2>>
    %source = stablehlo.bitcast_convert %source_raw : (tensor<2xi8>) -> tensor<2x!quant.uniform<i8:f32, 0.1:2>>
    %init = stablehlo.bitcast_convert %init_raw : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 0.1:2>>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 0.1:2>>, %rhs: tensor<!quant.uniform<i8:f32, 0.1:2>>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 0.1:2>>, %rhs: tensor<!quant.uniform<i8:f32, 0.1:2>>):
        %sum = stablehlo.add %lhs, %rhs : tensor<!quant.uniform<i8:f32, 0.1:2>>
        stablehlo.return %sum : tensor<!quant.uniform<i8:f32, 0.1:2>>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<3x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<3x!quant.uniform<i8:f32, 0.1:2>>
    %raw = stablehlo.bitcast_convert %result : (tensor<3x!quant.uniform<i8:f32, 0.1:2>>) -> tensor<3xi8>
    check.expect_eq_const(%raw, dense<[2, 14, 2]> : tensor<3xi8>) : tensor<3xi8>
    return
  }
  func.func @quantized_promoted_parameters() {
    %operand_raw = util.unfoldable_constant dense<[1, 3, 2]> : tensor<3xi8>
    %source_raw = util.unfoldable_constant dense<[6, 10]> : tensor<2xi8>
    %init_raw = util.unfoldable_constant dense<2> : tensor<i8>
    %operand = stablehlo.bitcast_convert %operand_raw : (tensor<3xi8>) -> tensor<3x!quant.uniform<i8:f32, 0.1:2>>
    %source = stablehlo.bitcast_convert %source_raw : (tensor<2xi8>) -> tensor<2x!quant.uniform<i8:f32, 0.1:2>>
    %init = stablehlo.bitcast_convert %init_raw : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 0.1:2>>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 0.1:2>>, %rhs: tensor<!quant.uniform<i8:f32, 0.1:2>>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<!quant.uniform<i32:f32, 0.2>>, %rhs: tensor<!quant.uniform<i32:f32, 0.2>>):
        %sum = stablehlo.add %lhs, %rhs : tensor<!quant.uniform<i32:f32, 0.2>>
        stablehlo.return %sum : tensor<!quant.uniform<i32:f32, 0.2>>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<3x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<3x!quant.uniform<i32:f32, 0.2>>
    %raw = stablehlo.bitcast_convert %result : (tensor<3x!quant.uniform<i32:f32, 0.2>>) -> tensor<3xi32>
    check.expect_eq_const(%raw, dense<[0, 6, 0]> : tensor<3xi32>) : tensor<3xi32>
    return
  }

func.func @quantized_select_unsigned() {
  %operand_raw = util.unfoldable_constant dense<[200, 100]> : tensor<2xi8>
  %source_raw = util.unfoldable_constant dense<[7]> : tensor<1xi8>
  %init_raw = util.unfoldable_constant dense<0> : tensor<i8>
  %operand = stablehlo.bitcast_convert %operand_raw : (tensor<2xi8>) -> tensor<2x!quant.uniform<u8:f32, 1.0>>
  %source = stablehlo.bitcast_convert %source_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %init = stablehlo.bitcast_convert %init_raw : (tensor<i8>) -> tensor<!quant.uniform<u8:f32, 1.0>>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<!quant.uniform<u8:f32, 1.0>>, %rhs: tensor<!quant.uniform<u8:f32, 1.0>>):
      %keep = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<u8:f32, 1.0>>, tensor<!quant.uniform<u8:f32, 1.0>>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%lhs: tensor<!quant.uniform<u8:f32, 1.0>>, %rhs: tensor<!quant.uniform<u8:f32, 1.0>>):
      stablehlo.return %rhs : tensor<!quant.uniform<u8:f32, 1.0>>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2x!quant.uniform<u8:f32, 1.0>>, tensor<1x!quant.uniform<u8:f32, 1.0>>, tensor<!quant.uniform<u8:f32, 1.0>>) -> tensor<2x!quant.uniform<u8:f32, 1.0>>
  %raw = stablehlo.bitcast_convert %result : (tensor<2x!quant.uniform<u8:f32, 1.0>>) -> tensor<2xi8>
  check.expect_eq_const(%raw, dense<[7, 0]> : tensor<2xi8>) : tensor<2xi8>
  return
}
func.func @quantized_select_f32_rounding_tie() {
  %operand_raw = util.unfoldable_constant dense<[16777216, 16777217]> : tensor<2xi32>
  %source_raw = util.unfoldable_constant dense<[7]> : tensor<1xi32>
  %init_raw = util.unfoldable_constant dense<0> : tensor<i32>
  %operand = stablehlo.bitcast_convert %operand_raw : (tensor<2xi32>) -> tensor<2x!quant.uniform<i32:f32, 1.0>>
  %source = stablehlo.bitcast_convert %source_raw : (tensor<1xi32>) -> tensor<1x!quant.uniform<i32:f32, 1.0>>
  %init = stablehlo.bitcast_convert %init_raw : (tensor<i32>) -> tensor<!quant.uniform<i32:f32, 1.0>>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%lhs: tensor<!quant.uniform<i32:f32, 1.0>>, %rhs: tensor<!quant.uniform<i32:f32, 1.0>>):
      %keep = stablehlo.compare GE, %lhs, %rhs : (tensor<!quant.uniform<i32:f32, 1.0>>, tensor<!quant.uniform<i32:f32, 1.0>>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%lhs: tensor<!quant.uniform<i32:f32, 1.0>>, %rhs: tensor<!quant.uniform<i32:f32, 1.0>>):
      stablehlo.return %rhs : tensor<!quant.uniform<i32:f32, 1.0>>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2x!quant.uniform<i32:f32, 1.0>>, tensor<1x!quant.uniform<i32:f32, 1.0>>, tensor<!quant.uniform<i32:f32, 1.0>>) -> tensor<2x!quant.uniform<i32:f32, 1.0>>
  %raw = stablehlo.bitcast_convert %result : (tensor<2x!quant.uniform<i32:f32, 1.0>>) -> tensor<2xi32>
  check.expect_eq_const(%raw, dense<[7, 0]> : tensor<2xi32>) : tensor<2xi32>
  return
}

func.func @negative_padding_crop() {
    %operand = util.unfoldable_constant dense<[1.0, 4.0, 2.0, 5.0]> : tensor<4xf32>
    %source = util.unfoldable_constant dense<[7.0, 11.0]> : tensor<2xf32>
    %init = util.unfoldable_constant dense<3.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>, padding = dense<[[-1, 0]]> : tensor<1x2xi64>} : (tensor<4xf32>, tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
    check.expect_eq_const(%result, dense<[3.0, 10.0, 3.0, 14.0]> : tensor<4xf32>) : tensor<4xf32>
    return
  }

func.func @two_dimensional_windows() {
    %operand = util.unfoldable_constant dense<[[1.0, 5.0], [2.0, 5.0], [3.0, 6.0], [4.0, 4.0]]> : tensor<4x2xf32>
    %source = util.unfoldable_constant dense<[[5.0, 6.0], [7.0, 8.0]]> : tensor<2x2xf32>
    %init = util.unfoldable_constant dense<0.0> : tensor<f32>
    %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %cmp = stablehlo.compare GE, %lhs, %rhs : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cmp : tensor<i1>
    }, {
      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %sum : tensor<f32>
    }) {window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>, padding = dense<[[0, 1], [0, 0]]> : tensor<2x2xi64>} : (tensor<4x2xf32>, tensor<2x2xf32>, tensor<f32>) -> tensor<4x2xf32>
    check.expect_eq_const(%result, dense<[[0.0, 0.0], [0.0, 0.0], [5.0, 14.0], [7.0, 0.0]]> : tensor<4x2xf32>) : tensor<4x2xf32>
    return
  }

  // Large window attributes must be checked before narrowing coordinates to
  // the target index type. Only intersecting windows may read the operand.
  func.func @window_count_beyond_signed_extent() {
    %operand = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %initial = util.unfoldable_constant dense<3.0> : tensor<1xf32>
    %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [9223372036854775807], window_strides = [1], padding_low = [9223372036854775807], padding_high = [0]>
        ins(%operand, %source : tensor<1xf32>, tensor<2xf32>) outs(%initial : tensor<1xf32>) {
      ^bb0(%a: f32, %b: f32):
        %keep = arith.cmpf oge, %a, %b : f32
        iree_linalg_ext.yield %keep : i1
    } {
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        iree_linalg_ext.yield %sum : f32
    } -> tensor<1xf32>
    check.expect_eq_const(%result, dense<[10.0]> : tensor<1xf32>) : tensor<1xf32>
    return
  }

  // Large window attributes must be checked before narrowing coordinates to
  // the target index type. Only intersecting windows may read the operand.
  func.func @window_product_overflow() {
    %operand = util.unfoldable_constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
    %source = util.unfoldable_constant dense<[2.0, 3.0, 5.0, 7.0, 11.0]> : tensor<5xf32>
    %initial = util.unfoldable_constant dense<3.0> : tensor<3xf32>
    %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [1], window_strides = [4611686018427387904], padding_low = [9223372036854775807], padding_high = [9223372036854775807]>
        ins(%operand, %source : tensor<3xf32>, tensor<5xf32>) outs(%initial : tensor<3xf32>) {
      ^bb0(%a: f32, %b: f32):
        %keep = arith.cmpf oge, %a, %b : f32
        iree_linalg_ext.yield %keep : i1
    } {
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        iree_linalg_ext.yield %sum : f32
    } -> tensor<3xf32>
    check.expect_eq_const(%result, dense<[3.0, 8.0, 3.0]> : tensor<3xf32>) : tensor<3xf32>
    return
  }

  // Large window attributes must be checked before narrowing coordinates to
  // the target index type. Only intersecting windows may read the operand.
  func.func @negative_padding_outside_operand() {
    %operand = util.unfoldable_constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
    %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
    %initial = util.unfoldable_constant dense<3.0> : tensor<3xf32>
    %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [2], window_strides = [1], padding_low = [-9223372036854775807], padding_high = [9223372036854775807]>
        ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%initial : tensor<3xf32>) {
      ^bb0(%a: f32, %b: f32):
        %keep = arith.cmpf oge, %a, %b : f32
        iree_linalg_ext.yield %keep : i1
    } {
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        iree_linalg_ext.yield %sum : f32
    } -> tensor<3xf32>
    check.expect_eq_const(%result, dense<[3.0, 3.0, 3.0]> : tensor<3xf32>) : tensor<3xf32>
    return
  }

func.func @promoted_select_region() {
  %operand = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf16>
  %source = util.unfoldable_constant dense<[5.0]> : tensor<1xf16>
  %init = stablehlo.constant dense<0.0> : tensor<f16>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %epsilon = stablehlo.constant dense<0.0001> : tensor<f32>
      %biased = stablehlo.add %a, %epsilon : tensor<f32>
      %keep = stablehlo.compare GT, %biased, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f16>, %b: tensor<f16>):
      %sum = stablehlo.add %a, %b : tensor<f16>
      stablehlo.return %sum : tensor<f16>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2xf16>, tensor<1xf16>, tensor<f16>) -> tensor<2xf16>
  check.expect_eq_const(%result, dense<[5.0, 0.0]> : tensor<2xf16>) : tensor<2xf16>
  return
}

func.func @disjoint_ties_ge() {
  %operand = util.unfoldable_constant dense<2.0> : tensor<4xf32>
  %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %keep = stablehlo.compare GE, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 2>} : (tensor<4xf32>, tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
  check.expect_eq_const(%result, dense<[5.0, 0.0, 7.0, 0.0]> : tensor<4xf32>) : tensor<4xf32>
  return
}

func.func @disjoint_ties_gt() {
  %operand = util.unfoldable_constant dense<2.0> : tensor<4xf32>
  %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %keep = stablehlo.compare GT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 2>} : (tensor<4xf32>, tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
  check.expect_eq_const(%result, dense<[0.0, 5.0, 0.0, 7.0]> : tensor<4xf32>) : tensor<4xf32>
  return
}

// Region temporaries must preserve the captured tensor across windows.
func.func @select_region_captured_tensor() {
  %operand = util.unfoldable_constant dense<[0.0, 15.0, 35.0]> : tensor<3xf32>
  %source = util.unfoldable_constant dense<[5.0, 7.0]> : tensor<2xf32>
  %initial = stablehlo.constant dense<0.0> : tensor<f32>
  %seed = util.unfoldable_constant 10.0 : f32
  %empty = tensor.empty() : tensor<2xf32>
  %captured = linalg.fill ins(%seed : f32) outs(%empty : tensor<2xf32>) -> tensor<2xf32>
  %c0 = arith.constant 0 : index
  %result = "stablehlo.select_and_scatter"(%operand, %source, %initial) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %twice = stablehlo.add %captured, %captured : tensor<2xf32>
      %value = tensor.extract %twice[%c0] : tensor<2xf32>
      %wrapped = tensor.from_elements %value : tensor<f32>
      %biased = stablehlo.add %a, %wrapped : tensor<f32>
      %keep = stablehlo.compare GT, %biased, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<3xf32>, tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
  check.expect_eq_const(%result, dense<[5.0, 0.0, 7.0]> : tensor<3xf32>) : tensor<3xf32>
  return
}

// The select body keeps bf16 rounding even with f16 operand storage.
func.func @select_region_bf16_rounding() {
  %operand = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf16>
  %source = util.unfoldable_constant dense<[5.0]> : tensor<1xf16>
  %init = stablehlo.constant dense<0.0> : tensor<f16>
  %result = "stablehlo.select_and_scatter"(%operand, %source, %init) ({
    ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
      %epsilon = stablehlo.constant dense<0.001> : tensor<bf16>
      %biased = stablehlo.add %a, %epsilon : tensor<bf16>
      %keep = stablehlo.compare GT, %biased, %b : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
      stablehlo.return %keep : tensor<i1>
  }, {
    ^bb0(%a: tensor<f16>, %b: tensor<f16>):
      %sum = stablehlo.add %a, %b : tensor<f16>
      stablehlo.return %sum : tensor<f16>
  }) {window_dimensions = array<i64: 2>, window_strides = array<i64: 1>} : (tensor<2xf16>, tensor<1xf16>, tensor<f16>) -> tensor<2xf16>
  check.expect_eq_const(%result, dense<[0.0, 5.0]> : tensor<2xf16>) : tensor<2xf16>
  return
}
}
