// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

func.func @reduce_equal_params() {
  %raw = util.unfoldable_constant dense<3> : tensor<4x8xi8>
  %raw_init = util.unfoldable_constant dense<2> : tensor<i8>
  %input = stablehlo.bitcast_convert %raw : (tensor<4x8xi8>) -> tensor<4x8x!quant.uniform<i8:f32, 0.1:2>>
  %init = stablehlo.bitcast_convert %raw_init : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 0.1:2>>
  %result = "stablehlo.reduce"(%input, %init) ({
  ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 0.1:2>>, %rhs: tensor<!quant.uniform<i8:f32, 0.1:2>>):
    %sum = stablehlo.add %lhs, %rhs : tensor<!quant.uniform<i8:f32, 0.1:2>>
    "stablehlo.return"(%sum) : (tensor<!quant.uniform<i8:f32, 0.1:2>>) -> ()
  }) {dimensions = array<i64: 1>} : (tensor<4x8x!quant.uniform<i8:f32, 0.1:2>>, tensor<!quant.uniform<i8:f32, 0.1:2>>) -> tensor<4x!quant.uniform<i8:f32, 0.1:2>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<4x!quant.uniform<i8:f32, 0.1:2>>) -> tensor<4xi8>
  check.expect_eq_const(%result_raw, dense<10> : tensor<4xi8>) : tensor<4xi8>
  return
}

func.func @reduce_i32_identity() {
  %raw = util.unfoldable_constant dense<16777217> : tensor<4x8xi32>
  %raw_init = util.unfoldable_constant dense<16777217> : tensor<i32>
  %input = stablehlo.bitcast_convert %raw : (tensor<4x8xi32>) -> tensor<4x8x!quant.uniform<i32:f32, 1.0:0>>
  %init = stablehlo.bitcast_convert %raw_init : (tensor<i32>) -> tensor<!quant.uniform<i32:f32, 1.0:0>>
  %result = "stablehlo.reduce"(%input, %init) ({
  ^bb0(%lhs: tensor<!quant.uniform<i32:f32, 1.0:0>>, %rhs: tensor<!quant.uniform<i32:f32, 1.0:0>>):
    "stablehlo.return"(%rhs) : (tensor<!quant.uniform<i32:f32, 1.0:0>>) -> ()
  }) {dimensions = array<i64: 1>} : (tensor<4x8x!quant.uniform<i32:f32, 1.0:0>>, tensor<!quant.uniform<i32:f32, 1.0:0>>) -> tensor<4x!quant.uniform<i32:f32, 1.0:0>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<4x!quant.uniform<i32:f32, 1.0:0>>) -> tensor<4xi32>
  check.expect_eq_const(%result_raw, dense<16777217> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @scatter_partial_window() {
  %operand_raw = flow.tensor.dynamic_constant dense<2> : tensor<4xi8> -> tensor<?xi8>
  %updates_raw = flow.tensor.dynamic_constant dense<[[3, 4], [5, 6]]> : tensor<2x2xi8> -> tensor<?x?xi8>
  %operand = stablehlo.bitcast_convert %operand_raw : (tensor<?xi8>) -> tensor<?x!quant.uniform<i8:f32, 0.1:2>>
  %updates = stablehlo.bitcast_convert %updates_raw : (tensor<?x?xi8>) -> tensor<?x?x!quant.uniform<i8:f32, 0.1:2>>
  %indices = util.unfoldable_constant dense<[[-1], [3]]> : tensor<2x1xi64>
  %result = "stablehlo.scatter"(%operand, %indices, %updates) ({
  ^bb0(%old: tensor<!quant.uniform<i8:f32, 0.1:2>>, %update: tensor<!quant.uniform<i8:f32, 0.1:2>>):
    "stablehlo.return"(%update) : (tensor<!quant.uniform<i8:f32, 0.1:2>>) -> ()
  }) {
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    unique_indices = false
  } : (tensor<?x!quant.uniform<i8:f32, 0.1:2>>, tensor<2x1xi64>, tensor<?x?x!quant.uniform<i8:f32, 0.1:2>>) -> tensor<?x!quant.uniform<i8:f32, 0.1:2>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<?x!quant.uniform<i8:f32, 0.1:2>>) -> tensor<?xi8>
  %expected = arith.constant dense<[4, 2, 2, 5]> : tensor<4xi8>
  %dynamic_expected = tensor.cast %expected : tensor<4xi8> to tensor<?xi8>
  check.expect_eq(%result_raw, %dynamic_expected) : tensor<?xi8>
  return
}

func.func @reduce_promoted_storage_rounding() {
  %raw = util.unfoldable_constant dense<-109> : tensor<1xi8>
  %init_raw = util.unfoldable_constant dense<-109> : tensor<i8>
  %input = stablehlo.bitcast_convert %raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 0.1>>
  %init = stablehlo.bitcast_convert %init_raw : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 0.1>>
  %result = "stablehlo.reduce"(%input, %init) ({
  ^bb0(%lhs: tensor<!quant.uniform<i16:f32, 0.2>>, %rhs: tensor<!quant.uniform<i16:f32, 0.2>>):
    stablehlo.return %rhs : tensor<!quant.uniform<i16:f32, 0.2>>
  }) {dimensions = array<i64: 0>} : (tensor<1x!quant.uniform<i8:f32, 0.1>>, tensor<!quant.uniform<i8:f32, 0.1>>) -> tensor<!quant.uniform<i16:f32, 0.2>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<!quant.uniform<i16:f32, 0.2>>) -> tensor<i16>
  check.expect_eq_const(%result_raw, dense<-55> : tensor<i16>) : tensor<i16>
  return
}

func.func @reduce_empty_promoted_init() {
  %raw = util.unfoldable_constant dense<0> : tensor<0xi8>
  %init_raw = util.unfoldable_constant dense<4> : tensor<i8>
  %input = stablehlo.bitcast_convert %raw : (tensor<0xi8>) -> tensor<0x!quant.uniform<i8:f32, 0.5>>
  %init = stablehlo.bitcast_convert %init_raw : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 0.5>>
  %result = "stablehlo.reduce"(%input, %init) ({
  ^bb0(%lhs: tensor<!quant.uniform<i16:f32, 0.25:3>>, %rhs: tensor<!quant.uniform<i16:f32, 0.25:3>>):
    stablehlo.return %rhs : tensor<!quant.uniform<i16:f32, 0.25:3>>
  }) {dimensions = array<i64: 0>} : (tensor<0x!quant.uniform<i8:f32, 0.5>>, tensor<!quant.uniform<i8:f32, 0.5>>) -> tensor<!quant.uniform<i16:f32, 0.25:3>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<!quant.uniform<i16:f32, 0.25:3>>) -> tensor<i16>
  check.expect_eq_const(%result_raw, dense<11> : tensor<i16>) : tensor<i16>
  return
}

func.func @reduce_rankzero() {
  %raw = util.unfoldable_constant dense<7> : tensor<i8>
  %init_raw = util.unfoldable_constant dense<7> : tensor<i8>
  %input = stablehlo.bitcast_convert %raw : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 1.0>>
  %init = stablehlo.bitcast_convert %init_raw : (tensor<i8>) -> tensor<!quant.uniform<i8:f32, 1.0>>
  %result = "stablehlo.reduce"(%input, %init) ({
  ^bb0(%lhs: tensor<!quant.uniform<i8:f32, 1.0>>, %rhs: tensor<!quant.uniform<i8:f32, 1.0>>):
    stablehlo.return %rhs : tensor<!quant.uniform<i8:f32, 1.0>>
  }) {dimensions = array<i64>} : (tensor<!quant.uniform<i8:f32, 1.0>>, tensor<!quant.uniform<i8:f32, 1.0>>) -> tensor<!quant.uniform<i8:f32, 1.0>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<!quant.uniform<i8:f32, 1.0>>) -> tensor<i8>
  check.expect_eq_const(%result_raw, dense<7> : tensor<i8>) : tensor<i8>
  return
}

// Explicit requantization follows dequantize then float quantize at a rounding boundary.
func.func @requantize_written_sequence() {
  %raw = util.unfoldable_constant dense<-109> : tensor<1xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 0.1>>
  %result = stablehlo.uniform_quantize %input : (tensor<1x!quant.uniform<i8:f32, 0.1>>) -> tensor<1x!quant.uniform<i8:f32, 0.2>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<1x!quant.uniform<i8:f32, 0.2>>) -> tensor<1xi8>
  check.expect_eq_const(%result_raw, dense<-55> : tensor<1xi8>) : tensor<1xi8>
  return
}

func.func @scatter_promoted_rounding_and_saturation() {
  %raw = util.unfoldable_constant dense<[-109, 127, -128]> : tensor<3xi8>
  %updates_raw = util.unfoldable_constant dense<127> : tensor<1xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<3xi8>) -> tensor<3x!quant.uniform<i8:f32, 0.1>>
  %updates = stablehlo.bitcast_convert %updates_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 0.1>>
  %indices = util.unfoldable_constant dense<1> : tensor<1x1xi64>
  %result = "stablehlo.scatter"(%input, %indices, %updates) ({
  ^bb0(%old: tensor<!quant.uniform<i8:f32, 0.01>>, %update: tensor<!quant.uniform<i8:f32, 0.01>>):
    stablehlo.return %update : tensor<!quant.uniform<i8:f32, 0.01>>
  }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<3x!quant.uniform<i8:f32, 0.1>>, tensor<1x1xi64>, tensor<1x!quant.uniform<i8:f32, 0.1>>) -> tensor<3x!quant.uniform<i8:f32, 0.01>>
  %result_raw = stablehlo.bitcast_convert %result : (tensor<3x!quant.uniform<i8:f32, 0.01>>) -> tensor<3xi8>
  check.expect_eq_const(%result_raw, dense<[-128, 127, -128]> : tensor<3xi8>) : tensor<3xi8>
  return
}

func.func @scatter_mixed_coupled_lanes() {
  %raw = util.unfoldable_constant dense<3> : tensor<3xi8>
  %updates_raw = util.unfoldable_constant dense<5> : tensor<1xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<3xi8>) -> tensor<3x!quant.uniform<i8:f32, 1.0:2>>
  %updates = stablehlo.bitcast_convert %updates_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 1.0:2>>
  %ints = util.unfoldable_constant dense<10> : tensor<3xi32>
  %int_updates = util.unfoldable_constant dense<7> : tensor<1xi32>
  %indices = util.unfoldable_constant dense<1> : tensor<1x1xi64>
  %result:2 = "stablehlo.scatter"(%input, %ints, %indices, %updates, %int_updates) ({
  ^bb0(%old: tensor<!quant.uniform<i8:f32, 1.0:2>>, %old_int: tensor<i32>, %update: tensor<!quant.uniform<i8:f32, 1.0:2>>, %update_int: tensor<i32>):
    %sum = stablehlo.add %old, %update : tensor<!quant.uniform<i8:f32, 1.0:2>>
    %old_float = stablehlo.uniform_dequantize %old : (tensor<!quant.uniform<i8:f32, 1.0:2>>) -> tensor<f32>
    %old_value = stablehlo.convert %old_float : (tensor<f32>) -> tensor<i32>
    %sum_int = stablehlo.add %old_int, %update_int : tensor<i32>
    %coupled = stablehlo.add %sum_int, %old_value : tensor<i32>
    stablehlo.return %sum, %coupled : tensor<!quant.uniform<i8:f32, 1.0:2>>, tensor<i32>
  }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<3x!quant.uniform<i8:f32, 1.0:2>>, tensor<3xi32>, tensor<1x1xi64>, tensor<1x!quant.uniform<i8:f32, 1.0:2>>, tensor<1xi32>) -> (tensor<3x!quant.uniform<i8:f32, 1.0:2>>, tensor<3xi32>)
  %result_raw = stablehlo.bitcast_convert %result#0 : (tensor<3x!quant.uniform<i8:f32, 1.0:2>>) -> tensor<3xi8>
  check.expect_eq_const(%result_raw, dense<[3, 6, 3]> : tensor<3xi8>) : tensor<3xi8>
  check.expect_eq_const(%result#1, dense<[10, 18, 10]> : tensor<3xi32>) : tensor<3xi32>
  return
}

func.func @unsigned_quantized_add() {
  %raw = util.unfoldable_constant dense<200> : tensor<1xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %result = stablehlo.add %input, %input : tensor<1x!quant.uniform<u8:f32, 1.0>>
  %storage = stablehlo.bitcast_convert %result : (tensor<1x!quant.uniform<u8:f32, 1.0>>) -> tensor<1xi8>
  check.expect_eq_const(%storage, dense<255> : tensor<1xi8>) : tensor<1xi8>
  return
}

func.func @unsigned_quantized_reduce() {
  %raw = util.unfoldable_constant dense<200> : tensor<1xi8>
  %zero = util.unfoldable_constant dense<0> : tensor<i8>
  %input = stablehlo.bitcast_convert %raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %init = stablehlo.bitcast_convert %zero : (tensor<i8>) -> tensor<!quant.uniform<u8:f32, 1.0>>
  %result = "stablehlo.reduce"(%input, %init) ({
  ^bb0(%a: tensor<!quant.uniform<u8:f32, 1.0>>, %b: tensor<!quant.uniform<u8:f32, 1.0>>):
    %sum = stablehlo.add %a, %b : tensor<!quant.uniform<u8:f32, 1.0>>
    stablehlo.return %sum : tensor<!quant.uniform<u8:f32, 1.0>>
  }) {dimensions = array<i64: 0>} : (tensor<1x!quant.uniform<u8:f32, 1.0>>, tensor<!quant.uniform<u8:f32, 1.0>>) -> tensor<!quant.uniform<u8:f32, 1.0>>
  %storage = stablehlo.bitcast_convert %result : (tensor<!quant.uniform<u8:f32, 1.0>>) -> tensor<i8>
  check.expect_eq_const(%storage, dense<200> : tensor<i8>) : tensor<i8>
  return
}

// The two half units sum to one before the single final nearest-even rounding.
func.func @quantized_add_differing_parameters() {
  %raw = util.unfoldable_constant dense<1> : tensor<1xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 0.5>>
  %result = "stablehlo.add"(%input, %input) : (tensor<1x!quant.uniform<i8:f32, 0.5>>, tensor<1x!quant.uniform<i8:f32, 0.5>>) -> tensor<1x!quant.uniform<i8:f32, 1.0>>
  %storage = stablehlo.bitcast_convert %result : (tensor<1x!quant.uniform<i8:f32, 1.0>>) -> tensor<1xi8>
  check.expect_eq_const(%storage, dense<1> : tensor<1xi8>) : tensor<1xi8>
  return
}

func.func @quantized_add_f64() {
  %raw = util.unfoldable_constant dense<3> : tensor<1xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f64, 0.1:2>>
  %result = stablehlo.add %input, %input : tensor<1x!quant.uniform<i8:f64, 0.1:2>>
  %storage = stablehlo.bitcast_convert %result : (tensor<1x!quant.uniform<i8:f64, 0.1:2>>) -> tensor<1xi8>
  check.expect_eq_const(%storage, dense<4> : tensor<1xi8>) : tensor<1xi8>
  return
}

func.func @unsigned_dequantize_zero_point() {
  %raw = util.unfoldable_constant dense<[0, 200, 255]> : tensor<3xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<3xi8>) -> tensor<3x!quant.uniform<u8:f32, 1.0:200>>
  %result = stablehlo.uniform_dequantize %input : (tensor<3x!quant.uniform<u8:f32, 1.0:200>>) -> tensor<3xf32>
  check.expect_eq_const(%result, dense<[-200.0, 0.0, 55.0]> : tensor<3xf32>) : tensor<3xf32>
  return
}

// These f64 values and conversions are exact, including the u32 upper bound.
func.func @quantized_32bit_exact_endpoints() {
  %signed = util.unfoldable_constant dense<[-2147483648.0, 2147483647.0]> : tensor<2xf64>
  %unsigned = util.unfoldable_constant dense<[0.0, 4294967295.0]> : tensor<2xf64>
  %sq = stablehlo.uniform_quantize %signed : (tensor<2xf64>) -> tensor<2x!quant.uniform<i32:f64, 1.0>>
  %uq = stablehlo.uniform_quantize %unsigned : (tensor<2xf64>) -> tensor<2x!quant.uniform<u32:f64, 1.0>>
  %sraw = stablehlo.bitcast_convert %sq : (tensor<2x!quant.uniform<i32:f64, 1.0>>) -> tensor<2xi32>
  %uraw = stablehlo.bitcast_convert %uq : (tensor<2x!quant.uniform<u32:f64, 1.0>>) -> tensor<2xi32>
  check.expect_eq_const(%sraw, dense<[-2147483648, 2147483647]> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%uraw, dense<[0, -1]> : tensor<2xi32>) : tensor<2xi32>
  return
}

// IREE policy for the spec's TBD conversion boundaries: saturate infinities
// and map NaN to the zero point. This is not a portable StableHLO golden.
func.func @quantize_tbd_nonfinite_policy() {
  %input = util.unfoldable_constant dense<[0x7C00, 0xFC00, 0x7E00]> : tensor<3xf16>
  %result = stablehlo.uniform_quantize %input : (tensor<3xf16>) -> tensor<3x!quant.uniform<u32:f16, 1.0:7>>
  %raw = stablehlo.bitcast_convert %result : (tensor<3x!quant.uniform<u32:f16, 1.0:7>>) -> tensor<3xi32>
  check.expect_eq_const(%raw, dense<[-1, 0, 7]> : tensor<3xi32>) : tensor<3xi32>
  return
}

func.func @unsigned_quantized_minmax() {
  %a_raw = util.unfoldable_constant dense<200> : tensor<1xi8>
  %b_raw = util.unfoldable_constant dense<100> : tensor<1xi8>
  %a = stablehlo.bitcast_convert %a_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %b = stablehlo.bitcast_convert %b_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %min = stablehlo.minimum %a, %b : tensor<1x!quant.uniform<u8:f32, 1.0>>
  %max = stablehlo.maximum %a, %b : tensor<1x!quant.uniform<u8:f32, 1.0>>
  %min_raw = stablehlo.bitcast_convert %min : (tensor<1x!quant.uniform<u8:f32, 1.0>>) -> tensor<1xi8>
  %max_raw = stablehlo.bitcast_convert %max : (tensor<1x!quant.uniform<u8:f32, 1.0>>) -> tensor<1xi8>
  check.expect_eq_const(%min_raw, dense<100> : tensor<1xi8>) : tensor<1xi8>
  check.expect_eq_const(%max_raw, dense<200> : tensor<1xi8>) : tensor<1xi8>
  return
}

func.func @quantized_minmax_differing_parameters() {
  %a_raw = util.unfoldable_constant dense<200> : tensor<1xi8>
  %b_raw = util.unfoldable_constant dense<100> : tensor<1xi8>
  %a = stablehlo.bitcast_convert %a_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 0.5>>
  %b = stablehlo.bitcast_convert %b_raw : (tensor<1xi8>) -> tensor<1x!quant.uniform<u8:f32, 2.0>>
  %min = "stablehlo.minimum"(%a, %b) : (tensor<1x!quant.uniform<u8:f32, 0.5>>, tensor<1x!quant.uniform<u8:f32, 2.0>>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %max = "stablehlo.maximum"(%a, %b) : (tensor<1x!quant.uniform<u8:f32, 0.5>>, tensor<1x!quant.uniform<u8:f32, 2.0>>) -> tensor<1x!quant.uniform<u8:f32, 1.0>>
  %min_raw = stablehlo.bitcast_convert %min : (tensor<1x!quant.uniform<u8:f32, 1.0>>) -> tensor<1xi8>
  %max_raw = stablehlo.bitcast_convert %max : (tensor<1x!quant.uniform<u8:f32, 1.0>>) -> tensor<1xi8>
  check.expect_eq_const(%min_raw, dense<100> : tensor<1xi8>) : tensor<1xi8>
  check.expect_eq_const(%max_raw, dense<200> : tensor<1xi8>) : tensor<1xi8>
  return
}

// Quantized operands with differing parameters compare by their dequantized
// values; comparing the storage would give other answers here.
func.func @quantized_compare_differing_parameters() {
  %a_raw = util.unfoldable_constant dense<[[4, 2, -6], [0, 10, 3]]> : tensor<2x3xi8>
  %b_raw = util.unfoldable_constant dense<[[6, 8, -10], [2, 22, 8]]> : tensor<2x3xi8>
  %a = stablehlo.bitcast_convert %a_raw : (tensor<2x3xi8>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5>>
  %b = stablehlo.bitcast_convert %b_raw : (tensor<2x3xi8>) -> tensor<2x3x!quant.uniform<i8:f32, 0.25:2>>
  %gt = stablehlo.compare GT, %a, %b : (tensor<2x3x!quant.uniform<i8:f32, 0.5>>, tensor<2x3x!quant.uniform<i8:f32, 0.25:2>>) -> tensor<2x3xi1>
  %eq = stablehlo.compare EQ, %a, %b : (tensor<2x3x!quant.uniform<i8:f32, 0.5>>, tensor<2x3x!quant.uniform<i8:f32, 0.25:2>>) -> tensor<2x3xi1>
  check.expect_eq_const(%gt, dense<[[true, false, false], [false, false, false]]> : tensor<2x3xi1>) : tensor<2x3xi1>
  check.expect_eq_const(%eq, dense<[[false, false, true], [true, true, true]]> : tensor<2x3xi1>) : tensor<2x3xi1>
  return
}
