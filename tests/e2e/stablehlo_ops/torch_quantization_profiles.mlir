// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Constant f64 parameters leave f32 runtime arithmetic after input conversion.
// Register these checks with every existing ordinary StableHLO backend suite.
func.func @eager_quantize_ties() {
  %data = util.unfoldable_constant dense<[-100.0, -1.25, -0.75, 0.75, 1.25, 100.0]> : tensor<6xf32>
  %scale = stablehlo.constant dense<0.5> : tensor<f64>
  %zp = stablehlo.constant dense<1> : tensor<i64>
  %q = stablehlo.composite "torch.quantize_per_tensor" %data, %scale, %zp {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @quantize_reference, version = 1 : i32
  } : (tensor<6xf32>, tensor<f64>, tensor<i64>) -> tensor<6xi8>
  check.expect_eq_const(%q, dense<[-128, -1, -1, 3, 3, 127]> : tensor<6xi8>) : tensor<6xi8>
  return
}
func.func private @quantize_reference(%data: tensor<6xf32>, %scale: tensor<f64>, %zp: tensor<i64>) -> tensor<6xi8> {
  %s32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %inv = stablehlo.divide %one, %s32 : tensor<f32>
  %s = stablehlo.broadcast_in_dim %inv, dims = [] : (tensor<f32>) -> tensor<6xf32>
  %scaled = stablehlo.multiply %data, %s : tensor<6xf32>
  %rounded = stablehlo.round_nearest_even %scaled : tensor<6xf32>
  %z32 = stablehlo.convert %zp : (tensor<i64>) -> tensor<f32>
  %z = stablehlo.broadcast_in_dim %z32, dims = [] : (tensor<f32>) -> tensor<6xf32>
  %offset = stablehlo.add %rounded, %z : tensor<6xf32>
  %lo = stablehlo.constant dense<-128.0> : tensor<6xf32>
  %hi = stablehlo.constant dense<127.0> : tensor<6xf32>
  %clamped = stablehlo.clamp %lo, %offset, %hi : tensor<6xf32>
  %q = stablehlo.convert %clamped : (tensor<6xf32>) -> tensor<6xi8>
  return %q : tensor<6xi8>
}

// Subtraction must happen before f32 conversion: 16777217 - 1 = 16777216.
func.func @eager_qint32_integer_difference() {
  %data = util.unfoldable_constant dense<[16777217, 2147483647, -2147483648]> : tensor<3xi32>
  %scale = stablehlo.constant dense<1.0> : tensor<f64>
  %zp = stablehlo.constant dense<1> : tensor<i64>
  %result = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint32"},
    decomposition = @dequantize_reference, version = 1 : i32
  } : (tensor<3xi32>, tensor<f64>, tensor<i64>) -> tensor<3xf32>
  check.expect_eq_const(%result, dense<[16777216.0, 2147483648.0, -2147483648.0]> : tensor<3xf32>) : tensor<3xf32>
  return
}
func.func private @dequantize_reference(%data: tensor<3xi32>, %scale: tensor<f64>, %zp: tensor<i64>) -> tensor<3xf32> {
  %wide = stablehlo.convert %data : (tensor<3xi32>) -> tensor<3xi64>
  %z = stablehlo.broadcast_in_dim %zp, dims = [] : (tensor<i64>) -> tensor<3xi64>
  %diff = stablehlo.subtract %wide, %z : tensor<3xi64>
  %real = stablehlo.convert %diff : (tensor<3xi64>) -> tensor<3xf32>
  %s32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %s = stablehlo.broadcast_in_dim %s32, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %result = stablehlo.multiply %real, %s : tensor<3xf32>
  return %result : tensor<3xf32>
}

// These range arguments describe a grid, not a promise that all inputs fit i4.
// Incorrect range propagation can pack 127 as -1 before the contraction.
func.func @dequantize_unproven_range_contraction() {
  %lhs = util.unfoldable_constant dense<127> : tensor<1x1xi8>
  %rhs = util.unfoldable_constant dense<2> : tensor<1x1xi8>
  %scale = stablehlo.constant dense<1.0> : tensor<1xf32>
  %a = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %lhs, %scale {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_min = -8 : i64, quant_max = 7 : i64, storage_kind = "int8"},
    decomposition = @channel_reference, version = 1 : i32
  } : (tensor<1x1xi8>, tensor<1xf32>) -> tensor<1x1xf32>
  %b = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %rhs, %scale {
    composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_min = -8 : i64, quant_max = 7 : i64, storage_kind = "int8"},
    decomposition = @channel_reference, version = 1 : i32
  } : (tensor<1x1xi8>, tensor<1xf32>) -> tensor<1x1xf32>
  %result = stablehlo.dot %a, %b : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
  check.expect_eq_const(%result, dense<254.0> : tensor<1x1xf32>) : tensor<1x1xf32>
  return
}
func.func private @channel_reference(%data: tensor<1x1xi8>, %scales: tensor<1xf32>) -> tensor<1x1xf32> {
  %real = stablehlo.convert %data : (tensor<1x1xi8>) -> tensor<1x1xf32>
  %s = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<1xf32>) -> tensor<1x1xf32>
  %result = stablehlo.multiply %real, %s : tensor<1x1xf32>
  return %result : tensor<1x1xf32>
}

// A future numerical profile retains the producer's observable reference.
func.func @unknown_profile_reference() {
  %data = util.unfoldable_constant dense<[3.0, 4.0]> : tensor<2xf32>
  %scale = stablehlo.constant dense<1.0> : tensor<f64>
  %zp = stablehlo.constant dense<0> : tensor<i64>
  %result = stablehlo.composite "torch.quantize_per_tensor" %data, %scale, %zp {
    composite_attributes = {numerical_profile = "future_profile", storage_kind = "qint8"},
    decomposition = @future_reference, version = 1 : i32
  } : (tensor<2xf32>, tensor<f64>, tensor<i64>) -> tensor<2xi8>
  check.expect_eq_const(%result, dense<42> : tensor<2xi8>) : tensor<2xi8>
  return
}
func.func private @future_reference(%data: tensor<2xf32>, %scale: tensor<f64>, %zp: tensor<i64>) -> tensor<2xi8> {
  %result = stablehlo.constant dense<42> : tensor<2xi8>
  return %result : tensor<2xi8>
}

// A supported assertion beside the reference decomposition compiles in every
// ordinary StableHLO backend suite without a Python dependency. Compilation
// assumes the asserted condition, so it adds no runtime check.
func.func @checked_group_quantization() {
  %data = util.unfoldable_constant dense<[[-1.25, 0.875], [63.5, -64.5]]> : tensor<2x2xf32>
  %scales = util.unfoldable_constant dense<[[0.5], [0.25]]> : tensor<2x1xf32>
  %points = util.unfoldable_constant dense<[[1], [-1]]> : tensor<2x1xi32>
  %nan = stablehlo.compare NE, %data, %data, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %any_nan = "stablehlo.reduce"(%nan, %false) ({
  ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
    %or = stablehlo.or %lhs, %rhs : tensor<i1>
    stablehlo.return %or : tensor<i1>
  }) {dimensions = array<i64: 0, 1>} : (tensor<2x2xi1>, tensor<i1>) -> tensor<i1>
  %valid = stablehlo.not %any_nan : tensor<i1>
  stablehlo.custom_call @iree.torch.assert(%valid) {api_version = 4 : i32, backend_config = {message = "group quantization input must not contain NaNs", requires_f64 = false}, has_side_effect = true} : (tensor<i1>) -> ()
  %result = stablehlo.composite "quantized_decomposed.quantize_per_channel_group.default" %data, %scales, %points {
    composite_attributes = {dtype = "int8", group_size = 2 : i64, quant_min = -128 : i64, quant_max = 127 : i64},
    decomposition = @checked_group_reference, version = 1 : i32
  } : (tensor<2x2xf32>, tensor<2x1xf32>, tensor<2x1xi32>) -> tensor<2x2xi8>
  check.expect_eq_const(%result, dense<[[-2, 3], [127, -128]]> : tensor<2x2xi8>) : tensor<2x2xi8>
  return
}
func.func private @checked_group_reference(%data: tensor<2x2xf32>, %scales: tensor<2x1xf32>, %points: tensor<2x1xi32>) -> tensor<2x2xi8> {
  %one = stablehlo.constant dense<1.0> : tensor<2x1xf32>
  %inverse = stablehlo.divide %one, %scales : tensor<2x1xf32>
  %s = stablehlo.broadcast_in_dim %inverse, dims = [0, 1] : (tensor<2x1xf32>) -> tensor<2x2xf32>
  %z32 = stablehlo.convert %points : (tensor<2x1xi32>) -> tensor<2x1xf32>
  %z = stablehlo.broadcast_in_dim %z32, dims = [0, 1] : (tensor<2x1xf32>) -> tensor<2x2xf32>
  %scaled = stablehlo.multiply %data, %s : tensor<2x2xf32>
  %shifted = stablehlo.add %scaled, %z : tensor<2x2xf32>
  %rounded = stablehlo.round_nearest_even %shifted : tensor<2x2xf32>
  %lo = stablehlo.constant dense<-128.0> : tensor<2x2xf32>
  %hi = stablehlo.constant dense<127.0> : tensor<2x2xf32>
  %clamped = stablehlo.clamp %lo, %rounded, %hi : tensor<2x2xf32>
  %result = stablehlo.convert %clamped : (tensor<2x2xf32>) -> tensor<2x2xi8>
  return %result : tensor<2x2xi8>
}
