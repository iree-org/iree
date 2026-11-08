// RUN: iree-opt --split-input-file --iree-stablehlo-input-transformation-pipeline %s | FileCheck %s

// Fixtures are a PT2E quantization exporter's output for the arguments of its
// integration tests, reprinted without locations.

// Static scale and zero point: the reciprocal is taken in f64 and rounded to f32.
// CHECK-LABEL: func.func @q_tensor_default(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: quant_min = -128, quant_max = 127, inverse_scale
// CHECK-NOT: call @
module {
  func.func @q_tensor_default(%arg0: tensor<4x6xf32>, %arg1: tensor<4x6xf32>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.default" %arg0 {composite_attributes = {dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64, scale = 7.000000e-02 : f64, zero_point = 2 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_default_v0, version = 1 : i32} : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_default_v0(%arg0: tensor<4x6xf32>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %cst_2 = stablehlo.constant dense<14.2857141> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %1 = stablehlo.multiply %arg0, %0 : tensor<4x6xf32>
    %2 = stablehlo.round_nearest_even %1 : tensor<4x6xf32>
    %3 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %4 = stablehlo.add %2, %3 : tensor<4x6xf32>
    %5 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %6 = stablehlo.maximum %4, %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.minimum %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.convert %8 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %9 : tensor<4x6xi8>
  }
}

// -----

// Unsigned storage.
// CHECK-LABEL: func.func @q_tensor_default_u8(
// CHECK-SAME: iree.abi.encoding = tensor<4x6xui8>
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: quant_min = 0, quant_max = 255, storage_unsigned, inverse_scale
module {
  func.func @q_tensor_default_u8(%arg0: tensor<4x6xf32>, %arg1: tensor<4x6xf32>) -> tensor<4x6xui8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.default" %arg0 {composite_attributes = {dtype = "uint8", quant_max = 255 : i64, quant_min = 0 : i64, scale = 7.000000e-02 : f64, zero_point = 2 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_default_v0, version = 1 : i32} : (tensor<4x6xf32>) -> tensor<4x6xui8>
    return %0 : tensor<4x6xui8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_default_v0(%arg0: tensor<4x6xf32>) -> tensor<4x6xui8> {
    %cst = stablehlo.constant dense<2.550000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %cst_1 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %cst_2 = stablehlo.constant dense<14.2857141> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %1 = stablehlo.multiply %arg0, %0 : tensor<4x6xf32>
    %2 = stablehlo.round_nearest_even %1 : tensor<4x6xf32>
    %3 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %4 = stablehlo.add %2, %3 : tensor<4x6xf32>
    %5 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %6 = stablehlo.maximum %4, %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.minimum %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.convert %8 : (tensor<4x6xf32>) -> tensor<4x6xui8>
    return %9 : tensor<4x6xui8>
  }
}

// -----

// Runtime scale and zero point.
// CHECK-LABEL: func.func @q_tensor(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: inverse_scale
// CHECK-NOT: call @
module {
  func.func @q_tensor(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<4x6xf32>, %arg4: tensor<f32>, %arg5: tensor<i64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor" %arg0, %arg1, %arg2 {composite_attributes = {dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_tensor_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<f32>, tensor<i64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_tensor_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %1 = stablehlo.divide %cst_1, %0 : tensor<f64>
    %2 = stablehlo.convert %1 : (tensor<f64>) -> tensor<f32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %arg0, %4 : tensor<4x6xf32>
    %6 = stablehlo.round_nearest_even %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.add %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %10 = stablehlo.maximum %8, %9 : tensor<4x6xf32>
    %11 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %12 = stablehlo.minimum %10, %11 : tensor<4x6xf32>
    %13 = stablehlo.convert %12 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %13 : tensor<4x6xi8>
  }
}

// -----

// A constant range in operands.
// CHECK-LABEL: func.func @q_tensor2_constant_range(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: quant_min = -100, quant_max = 100
// CHECK-NOT: call @
module {
  func.func @q_tensor2_constant_range(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<i64>, %arg4: tensor<i64>, %arg5: tensor<4x6xf32>, %arg6: tensor<f32>, %arg7: tensor<i64>, %arg8: tensor<i64>, %arg9: tensor<i64>) -> tensor<4x6xi8> {
    %low = stablehlo.constant dense<-100> : tensor<i64>
    %high = stablehlo.constant dense<100> : tensor<i64>
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor2" %arg0, %arg1, %arg2, %low, %high {composite_attributes = {dtype = "int8"}, decomposition = @quantized_decomposed_quantize_per_tensor_tensor2_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<f32>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_tensor2_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<i64>, %arg4: tensor<i64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg3 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.convert %arg4 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %3 = stablehlo.divide %cst, %2 : tensor<f64>
    %4 = stablehlo.convert %3 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %7 = stablehlo.multiply %arg0, %6 : tensor<4x6xf32>
    %8 = stablehlo.round_nearest_even %7 : tensor<4x6xf32>
    %9 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %10 = stablehlo.add %8, %9 : tensor<4x6xf32>
    %11 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %12 = stablehlo.maximum %10, %11 : tensor<4x6xf32>
    %13 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %14 = stablehlo.minimum %12, %13 : tensor<4x6xf32>
    %15 = stablehlo.convert %14 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %15 : tensor<4x6xi8>
  }
}

// -----

// Dequantization with a static zero point.
// CHECK-LABEL: func.func @dq_tensor_default(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: call @
module {
  func.func @dq_tensor_default(%arg0: tensor<4x6xi8>, %arg1: tensor<4x6xi8>) -> tensor<4x6xf32> {
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor.default" %arg0 {composite_attributes = {dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, quant_min = -128 : i64, scale = 7.000000e-02 : f64, zero_point = 2 : i64}, decomposition = @quantized_decomposed_dequantize_per_tensor_default_v0, version = 1 : i32} : (tensor<4x6xi8>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_tensor_default_v0(%arg0: tensor<4x6xi8>) -> tensor<4x6xf32> {
    %cst = stablehlo.constant dense<7.000000e-02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %0 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xf32>
    %1 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %2 = stablehlo.subtract %0, %1 : tensor<4x6xf32>
    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %4 = stablehlo.multiply %2, %3 : tensor<4x6xf32>
    return %4 : tensor<4x6xf32>
  }
}

// -----

// A constant zero point operand.
// CHECK-LABEL: func.func @dq_tensor_constant_zero_point(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: call @
module {
  func.func @dq_tensor_constant_zero_point(%arg0: tensor<4x6xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<4x6xi8>, %arg4: tensor<f32>, %arg5: tensor<i64>) -> tensor<4x6xf32> {
    %zp = stablehlo.constant dense<2> : tensor<i64>
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor.tensor" %arg0, %arg1, %zp {composite_attributes = {dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_dequantize_per_tensor_tensor_v0, version = 1 : i32} : (tensor<4x6xi8>, tensor<f32>, tensor<i64>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_tensor_tensor_v0(%arg0: tensor<4x6xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<4x6xf32> {
    %0 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xf32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %3 = stablehlo.subtract %1, %2 : tensor<4x6xf32>
    %4 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %3, %4 : tensor<4x6xf32>
    return %5 : tensor<4x6xf32>
  }
}

// -----

// tensor2's range does not enter dequantization.
// CHECK-LABEL: func.func @dq_tensor2_constant_zero_point(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: call @
module {
  func.func @dq_tensor2_constant_zero_point(%arg0: tensor<4x6xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<i64>, %arg4: tensor<i64>, %arg5: tensor<4x6xi8>, %arg6: tensor<f32>, %arg7: tensor<i64>, %arg8: tensor<i64>, %arg9: tensor<i64>) -> tensor<4x6xf32> {
    %zp = stablehlo.constant dense<2> : tensor<i64>
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor.tensor2" %arg0, %arg1, %zp, %arg3, %arg4 {composite_attributes = {dtype = "int8", out_dtype = "float32"}, decomposition = @quantized_decomposed_dequantize_per_tensor_tensor2_v0, version = 1 : i32} : (tensor<4x6xi8>, tensor<f32>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_tensor_tensor2_v0(%arg0: tensor<4x6xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<i64>, %arg4: tensor<i64>) -> tensor<4x6xf32> {
    %0 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xf32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %3 = stablehlo.subtract %1, %2 : tensor<4x6xf32>
    %4 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %3, %4 : tensor<4x6xf32>
    return %5 : tensor<4x6xf32>
  }
}

// -----

// Per channel: the reciprocal is taken in f32.
// CHECK-LABEL: func.func @q_channel(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: reciprocal_scale
// CHECK-NOT: call @
module {
  func.func @q_channel(%arg0: tensor<4x6xf32>, %arg1: tensor<6xf32>, %arg2: tensor<6xi64>, %arg3: tensor<4x6xf32>, %arg4: tensor<6xf32>, %arg5: tensor<6xi64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_channel.default" %arg0, %arg1, %arg2 {composite_attributes = {axis = 1 : i64, dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_channel_default_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<6xf32>, tensor<6xi64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_channel_default_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<6xf32>, %arg2: tensor<6xi64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg1 : (tensor<6xf32>) -> tensor<1x6xf32>
    %1 = stablehlo.reshape %arg2 : (tensor<6xi64>) -> tensor<1x6xi64>
    %2 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<1x6xf32>
    %3 = stablehlo.divide %2, %0 : tensor<1x6xf32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [0, 1] : (tensor<1x6xf32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %arg0, %4 : tensor<4x6xf32>
    %6 = stablehlo.round_nearest_even %5 : tensor<4x6xf32>
    %7 = stablehlo.convert %1 : (tensor<1x6xi64>) -> tensor<1x6xf32>
    %8 = stablehlo.broadcast_in_dim %7, dims = [0, 1] : (tensor<1x6xf32>) -> tensor<4x6xf32>
    %9 = stablehlo.add %6, %8 : tensor<4x6xf32>
    %10 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %11 = stablehlo.maximum %9, %10 : tensor<4x6xf32>
    %12 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %13 = stablehlo.minimum %11, %12 : tensor<4x6xf32>
    %14 = stablehlo.convert %13 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %14 : tensor<4x6xi8>
  }
}

// -----

// Per-channel dequantization with constant zero points.
// CHECK-LABEL: func.func @dq_channel(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: call @
module {
  func.func @dq_channel(%arg0: tensor<4x6xi8>, %arg1: tensor<4xf32>, %arg2: tensor<4xi64>, %arg3: tensor<4x6xi8>, %arg4: tensor<4xf32>, %arg5: tensor<4xi64>) -> tensor<4x6xf32> {
    %zp = stablehlo.constant dense<[-3, 0, 1, 3]> : tensor<4xi64>
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel.default" %arg0, %arg1, %zp {composite_attributes = {axis = 0 : i64, dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_dequantize_per_channel_default_v0, version = 1 : i32} : (tensor<4x6xi8>, tensor<4xf32>, tensor<4xi64>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_channel_default_v0(%arg0: tensor<4x6xi8>, %arg1: tensor<4xf32>, %arg2: tensor<4xi64>) -> tensor<4x6xf32> {
    %0 = stablehlo.reshape %arg2 : (tensor<4xi64>) -> tensor<4x1xi64>
    %1 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xi64>
    %2 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<4x1xi64>) -> tensor<4x6xi64>
    %3 = stablehlo.subtract %1, %2 : tensor<4x6xi64>
    %4 = stablehlo.reshape %arg1 : (tensor<4xf32>) -> tensor<4x1xf32>
    %5 = stablehlo.convert %3 : (tensor<4x6xi64>) -> tensor<4x6xf32>
    %6 = stablehlo.broadcast_in_dim %4, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x6xf32>
    %7 = stablehlo.multiply %5, %6 : tensor<4x6xf32>
    return %7 : tensor<4x6xf32>
  }
}

// -----

// Unsigned per-channel dequantization.
// CHECK-LABEL: func.func @dq_channel_u8(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: input_unsigned
// CHECK-NOT: call @
module {
  func.func @dq_channel_u8(%arg0: tensor<4x6xui8>, %arg1: tensor<4xf32>, %arg2: tensor<4xi64>, %arg3: tensor<4x6xui8>, %arg4: tensor<4xf32>, %arg5: tensor<4xi64>) -> tensor<4x6xf32> {
    %zp = stablehlo.constant dense<[0, 1, 2, 3]> : tensor<4xi64>
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel.default" %arg0, %arg1, %zp {composite_attributes = {axis = 0 : i64, dtype = "uint8", out_dtype = "float32", quant_max = 255 : i64, quant_min = 0 : i64}, decomposition = @quantized_decomposed_dequantize_per_channel_default_v0, version = 1 : i32} : (tensor<4x6xui8>, tensor<4xf32>, tensor<4xi64>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_channel_default_v0(%arg0: tensor<4x6xui8>, %arg1: tensor<4xf32>, %arg2: tensor<4xi64>) -> tensor<4x6xf32> {
    %0 = stablehlo.reshape %arg2 : (tensor<4xi64>) -> tensor<4x1xi64>
    %1 = stablehlo.convert %arg0 : (tensor<4x6xui8>) -> tensor<4x6xi64>
    %2 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<4x1xi64>) -> tensor<4x6xi64>
    %3 = stablehlo.subtract %1, %2 : tensor<4x6xi64>
    %4 = stablehlo.reshape %arg1 : (tensor<4xf32>) -> tensor<4x1xf32>
    %5 = stablehlo.convert %3 : (tensor<4x6xi64>) -> tensor<4x6xf32>
    %6 = stablehlo.broadcast_in_dim %4, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x6xf32>
    %7 = stablehlo.multiply %5, %6 : tensor<4x6xf32>
    return %7 : tensor<4x6xf32>
  }
}

// -----

// f64 scales: the source computes in f64, as quantize_affine does in the
// scale type.
// CHECK-LABEL: func.func @q_channel_f64(
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: reciprocal_scale
// CHECK-SAME: tensor<6xf64>
// CHECK-NOT: call @
module {
  func.func @q_channel_f64(%arg0: tensor<4x6xf32>, %arg1: tensor<6xf64>, %arg2: tensor<6xi64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_channel.default" %arg0, %arg1, %arg2 {composite_attributes = {axis = 1 : i64, dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_channel_default_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<6xf64>, tensor<6xi64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_channel_default_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<6xf64>, %arg2: tensor<6xi64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f64>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f64>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.reshape %arg1 : (tensor<6xf64>) -> tensor<1x6xf64>
    %1 = stablehlo.reshape %arg2 : (tensor<6xi64>) -> tensor<1x6xi64>
    %2 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<1x6xf64>
    %3 = stablehlo.divide %2, %0 : tensor<1x6xf64>
    %4 = stablehlo.convert %arg0 : (tensor<4x6xf32>) -> tensor<4x6xf64>
    %5 = stablehlo.broadcast_in_dim %3, dims = [0, 1] : (tensor<1x6xf64>) -> tensor<4x6xf64>
    %6 = stablehlo.multiply %4, %5 : tensor<4x6xf64>
    %7 = stablehlo.round_nearest_even %6 : tensor<4x6xf64>
    %8 = stablehlo.convert %1 : (tensor<1x6xi64>) -> tensor<1x6xf64>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1] : (tensor<1x6xf64>) -> tensor<4x6xf64>
    %10 = stablehlo.add %7, %9 : tensor<4x6xf64>
    %11 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<4x6xf64>
    %12 = stablehlo.maximum %10, %11 : tensor<4x6xf64>
    %13 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<4x6xf64>
    %14 = stablehlo.minimum %12, %13 : tensor<4x6xf64>
    %15 = stablehlo.convert %14 : (tensor<4x6xf64>) -> tensor<4x6xi8>
    return %15 : tensor<4x6xi8>
  }
}

// -----

// f64 scales dequantize in f64, then convert to float32.
// CHECK-LABEL: func.func @dq_channel_f64(
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: -> tensor<4x6xf64>
// CHECK: arith.truncf %{{.+}} : f64 to f32
// CHECK-NOT: call @
module {
  func.func @dq_channel_f64(%arg0: tensor<4x6xi8>, %arg1: tensor<4xf64>, %arg2: tensor<4xi64>) -> tensor<4x6xf32> {
    %zp = stablehlo.constant dense<[-3, 0, 1, 3]> : tensor<4xi64>
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel.default" %arg0, %arg1, %zp {composite_attributes = {axis = 0 : i64, dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_dequantize_per_channel_default_v0, version = 1 : i32} : (tensor<4x6xi8>, tensor<4xf64>, tensor<4xi64>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_channel_default_v0(%arg0: tensor<4x6xi8>, %arg1: tensor<4xf64>, %arg2: tensor<4xi64>) -> tensor<4x6xf32> {
    %0 = stablehlo.reshape %arg2 : (tensor<4xi64>) -> tensor<4x1xi64>
    %1 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xi64>
    %2 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<4x1xi64>) -> tensor<4x6xi64>
    %3 = stablehlo.subtract %1, %2 : tensor<4x6xi64>
    %4 = stablehlo.reshape %arg1 : (tensor<4xf64>) -> tensor<4x1xf64>
    %5 = stablehlo.convert %3 : (tensor<4x6xi64>) -> tensor<4x6xf64>
    %6 = stablehlo.broadcast_in_dim %4, dims = [0, 1] : (tensor<4x1xf64>) -> tensor<4x6xf64>
    %7 = stablehlo.multiply %5, %6 : tensor<4x6xf64>
    %8 = stablehlo.convert %7 : (tensor<4x6xf64>) -> tensor<4x6xf32>
    return %8 : tensor<4x6xf32>
  }
}

// -----

// A runtime range keeps the decomposition.
// CHECK-LABEL: func.func @q_tensor2_runtime_range(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: math.roundeven
module {
  func.func @q_tensor2_runtime_range(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<i64>, %arg4: tensor<i64>, %arg5: tensor<4x6xf32>, %arg6: tensor<f32>, %arg7: tensor<i64>, %arg8: tensor<i64>, %arg9: tensor<i64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor2" %arg0, %arg1, %arg2, %arg3, %arg4 {composite_attributes = {dtype = "int8"}, decomposition = @quantized_decomposed_quantize_per_tensor_tensor2_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<f32>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_tensor2_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<i64>, %arg4: tensor<i64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg3 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.convert %arg4 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %3 = stablehlo.divide %cst, %2 : tensor<f64>
    %4 = stablehlo.convert %3 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %7 = stablehlo.multiply %arg0, %6 : tensor<4x6xf32>
    %8 = stablehlo.round_nearest_even %7 : tensor<4x6xf32>
    %9 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %10 = stablehlo.add %8, %9 : tensor<4x6xf32>
    %11 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %12 = stablehlo.maximum %10, %11 : tensor<4x6xf32>
    %13 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %14 = stablehlo.minimum %12, %13 : tensor<4x6xf32>
    %15 = stablehlo.convert %14 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %15 : tensor<4x6xi8>
  }
}

// -----

// A runtime zero point keeps the decomposition: dequantize_affine needs it on
// the storage grid, which the source does not check.
// CHECK-LABEL: func.func @dq_tensor_runtime_zero_point(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: arith.subf
module {
  func.func @dq_tensor_runtime_zero_point(%arg0: tensor<4x6xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<4x6xi8>, %arg4: tensor<f32>, %arg5: tensor<i64>) -> tensor<4x6xf32> {
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor.tensor" %arg0, %arg1, %arg2 {composite_attributes = {dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_dequantize_per_tensor_tensor_v0, version = 1 : i32} : (tensor<4x6xi8>, tensor<f32>, tensor<i64>) -> tensor<4x6xf32>
    return %0 : tensor<4x6xf32>
  }
  func.func private @quantized_decomposed_dequantize_per_tensor_tensor_v0(%arg0: tensor<4x6xi8>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<4x6xf32> {
    %0 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xf32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %3 = stablehlo.subtract %1, %2 : tensor<4x6xf32>
    %4 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %3, %4 : tensor<4x6xf32>
    return %5 : tensor<4x6xf32>
  }
}

// -----

// A bfloat16 output keeps the decomposition.
// CHECK-LABEL: func.func @dq_tensor_bf16(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: arith.subf
module {
  func.func @dq_tensor_bf16(%arg0: tensor<4x6xi8>, %arg1: tensor<4x6xi8>) -> tensor<4x6xbf16> {
    %0 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor.default" %arg0 {composite_attributes = {dtype = "int8", out_dtype = "bfloat16", quant_max = 127 : i64, quant_min = -128 : i64, scale = 7.000000e-02 : f64, zero_point = 2 : i64}, decomposition = @quantized_decomposed_dequantize_per_tensor_default_v0, version = 1 : i32} : (tensor<4x6xi8>) -> tensor<4x6xbf16>
    return %0 : tensor<4x6xbf16>
  }
  func.func private @quantized_decomposed_dequantize_per_tensor_default_v0(%arg0: tensor<4x6xi8>) -> tensor<4x6xbf16> {
    %cst = stablehlo.constant dense<7.000000e-02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<2.000000e+00> : tensor<bf16>
    %0 = stablehlo.convert %arg0 : (tensor<4x6xi8>) -> tensor<4x6xbf16>
    %1 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<bf16>) -> tensor<4x6xbf16>
    %2 = stablehlo.subtract %0, %1 : tensor<4x6xbf16>
    %3 = stablehlo.convert %2 : (tensor<4x6xbf16>) -> tensor<4x6xf32>
    %4 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %3, %4 : tensor<4x6xf32>
    %6 = stablehlo.convert %5 : (tensor<4x6xf32>) -> tensor<4x6xbf16>
    return %6 : tensor<4x6xbf16>
  }
}

// -----

// int32 storage keeps the decomposition: it clamps in f32.
// CHECK-LABEL: func.func @q_tensor_i32(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: math.roundeven
module {
  func.func @q_tensor_i32(%arg0: tensor<4x6xf32>, %arg1: tensor<4x6xf32>) -> tensor<4x6xi32> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.default" %arg0 {composite_attributes = {dtype = "int32", quant_max = 2147483647 : i64, quant_min = -2147483648 : i64, scale = 7.000000e-02 : f64, zero_point = 2 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_default_v0, version = 1 : i32} : (tensor<4x6xf32>) -> tensor<4x6xi32>
    return %0 : tensor<4x6xi32>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_default_v0(%arg0: tensor<4x6xf32>) -> tensor<4x6xi32> {
    %cst = stablehlo.constant dense<2.14748365E+9> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-2.14748365E+9> : tensor<f32>
    %cst_1 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %cst_2 = stablehlo.constant dense<14.2857141> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %1 = stablehlo.multiply %arg0, %0 : tensor<4x6xf32>
    %2 = stablehlo.round_nearest_even %1 : tensor<4x6xf32>
    %3 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %4 = stablehlo.add %2, %3 : tensor<4x6xf32>
    %5 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %6 = stablehlo.maximum %4, %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.minimum %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.convert %8 : (tensor<4x6xf32>) -> tensor<4x6xi32>
    return %9 : tensor<4x6xi32>
  }
}

// -----

// Another version keeps the decomposition.
// CHECK-LABEL: func.func @q_tensor_version2(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: math.roundeven
module {
  func.func @q_tensor_version2(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<4x6xf32>, %arg4: tensor<f32>, %arg5: tensor<i64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor" %arg0, %arg1, %arg2 {composite_attributes = {dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_tensor_v0, version = 2 : i32} : (tensor<4x6xf32>, tensor<f32>, tensor<i64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_tensor_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %1 = stablehlo.divide %cst_1, %0 : tensor<f64>
    %2 = stablehlo.convert %1 : (tensor<f64>) -> tensor<f32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %arg0, %4 : tensor<4x6xf32>
    %6 = stablehlo.round_nearest_even %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.add %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %10 = stablehlo.maximum %8, %9 : tensor<4x6xf32>
    %11 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %12 = stablehlo.minimum %10, %11 : tensor<4x6xf32>
    %13 = stablehlo.convert %12 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %13 : tensor<4x6xi8>
  }
}

// -----

// An unknown attribute keeps the decomposition.
// CHECK-LABEL: func.func @q_tensor_unknown_attribute(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: math.roundeven
module {
  func.func @q_tensor_unknown_attribute(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<4x6xf32>, %arg4: tensor<f32>, %arg5: tensor<i64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor" %arg0, %arg1, %arg2 {composite_attributes = {dtype = "int8", foo = 1 : i64, quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_tensor_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<f32>, tensor<i64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_tensor_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %1 = stablehlo.divide %cst_1, %0 : tensor<f64>
    %2 = stablehlo.convert %1 : (tensor<f64>) -> tensor<f32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %arg0, %4 : tensor<4x6xf32>
    %6 = stablehlo.round_nearest_even %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.add %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %10 = stablehlo.maximum %8, %9 : tensor<4x6xf32>
    %11 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %12 = stablehlo.minimum %10, %11 : tensor<4x6xf32>
    %13 = stablehlo.convert %12 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %13 : tensor<4x6xi8>
  }
}

// -----

// Per token rounds after adding the zero point, so it keeps the decomposition.
// CHECK-LABEL: func.func @q_token(
// CHECK-NOT: iree_linalg_ext.{{(de)?}}quantize_affine
// CHECK: arith.addf
// CHECK: math.roundeven
module {
  func.func @q_token(%arg0: tensor<4x6xf32>, %arg1: tensor<4x1xf32>, %arg2: tensor<4x1xi64>, %arg3: tensor<4x6xf32>, %arg4: tensor<4x1xf32>, %arg5: tensor<4x1xi64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_token.default" %arg0, %arg1, %arg2 {composite_attributes = {dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_token_default_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<4x1xf32>, tensor<4x1xi64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_token_default_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<4x1xf32>, %arg2: tensor<4x1xi64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %1 = stablehlo.divide %0, %arg1 : tensor<4x1xf32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x6xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<4x6xf32>
    %4 = stablehlo.convert %arg2 : (tensor<4x1xi64>) -> tensor<4x1xf32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x6xf32>
    %6 = stablehlo.add %3, %5 : tensor<4x6xf32>
    %7 = stablehlo.round_nearest_even %6 : tensor<4x6xf32>
    %8 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %9 = stablehlo.maximum %7, %8 : tensor<4x6xf32>
    %10 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %11 = stablehlo.minimum %9, %10 : tensor<4x6xf32>
    %12 = stablehlo.convert %11 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %12 : tensor<4x6xi8>
  }
}

// -----

// A placed composite is still specialised, inside its wrapper.
// CHECK-LABEL: func.func @q_tensor_placed(
// CHECK: call @placed.quantized_decomposed.quantize_per_tensor.tensor(
// CHECK: func.func private @placed.quantized_decomposed.quantize_per_tensor.tensor(
// CHECK-SAME: stream.affinity = #hal.device.promise<@npu>
// CHECK: iree_linalg_ext.quantize_affine
module {
  util.global private @npu : !hal.device
  func.func @q_tensor_placed(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>, %arg3: tensor<4x6xf32>, %arg4: tensor<f32>, %arg5: tensor<i64>) -> tensor<4x6xi8> {
    %0 = stablehlo.composite "quantized_decomposed.quantize_per_tensor.tensor" %arg0, %arg1, %arg2 {composite_attributes = {dtype = "int8", iree.affinity = #hal.device.promise<@npu>, quant_max = 127 : i64, quant_min = -128 : i64}, decomposition = @quantized_decomposed_quantize_per_tensor_tensor_v0, version = 1 : i32} : (tensor<4x6xf32>, tensor<f32>, tensor<i64>) -> tensor<4x6xi8>
    return %0 : tensor<4x6xi8>
  }
  func.func private @quantized_decomposed_quantize_per_tensor_tensor_v0(%arg0: tensor<4x6xf32>, %arg1: tensor<f32>, %arg2: tensor<i64>) -> tensor<4x6xi8> {
    %cst = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<f64>
    %1 = stablehlo.divide %cst_1, %0 : tensor<f64>
    %2 = stablehlo.convert %1 : (tensor<f64>) -> tensor<f32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %5 = stablehlo.multiply %arg0, %4 : tensor<4x6xf32>
    %6 = stablehlo.round_nearest_even %5 : tensor<4x6xf32>
    %7 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %8 = stablehlo.add %6, %7 : tensor<4x6xf32>
    %9 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %10 = stablehlo.maximum %8, %9 : tensor<4x6xf32>
    %11 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %12 = stablehlo.minimum %10, %11 : tensor<4x6xf32>
    %13 = stablehlo.convert %12 : (tensor<4x6xf32>) -> tensor<4x6xi8>
    return %13 : tensor<4x6xi8>
  }
}

// -----

// Range arguments do not check or clamp the dequantized payload.
// CHECK-LABEL: func.func @unknown_payload_range
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: quant_min
// CHECK: return
func.func @unknown_payload_range(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel.default" %payload, %scales {
    composite_attributes = {axis = 0 : i64, quant_max = 7 : i64, quant_min = -8 : i64, dtype = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2x1xi8>, tensor<2xf32>) -> tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
func.func private @reference(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %real = stablehlo.convert %payload : (tensor<2x1xi8>) -> tensor<2x1xf32>
  %scale = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<2xf32>) -> tensor<2x1xf32>
  %0 = stablehlo.multiply %real, %scale : tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}

// -----

// Range arguments do not check or clamp the dequantized payload.
// CHECK-LABEL: func.func @known_payload_range
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-SAME: quant_min = -8, quant_max = 7
// CHECK: return
func.func @known_payload_range(%scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %payload = stablehlo.constant dense<[[-8], [7]]> : tensor<2x1xi8>
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel.default" %payload, %scales {
    composite_attributes = {axis = 0 : i64, quant_max = 7 : i64, quant_min = -8 : i64, dtype = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2x1xi8>, tensor<2xf32>) -> tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
func.func private @reference(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %real = stablehlo.convert %payload : (tensor<2x1xi8>) -> tensor<2x1xf32>
  %scale = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<2xf32>) -> tensor<2x1xf32>
  %0 = stablehlo.multiply %real, %scale : tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}

// -----

// Range arguments do not check or clamp the dequantized payload.
// CHECK-LABEL: func.func @payload_outside_range
// CHECK: iree_linalg_ext.dequantize_affine
// CHECK-NOT: quant_min
// CHECK: return
func.func @payload_outside_range(%scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %payload = stablehlo.constant dense<[[127], [7]]> : tensor<2x1xi8>
  %0 = stablehlo.composite "quantized_decomposed.dequantize_per_channel.default" %payload, %scales {
    composite_attributes = {axis = 0 : i64, quant_max = 7 : i64, quant_min = -8 : i64, dtype = "int8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2x1xi8>, tensor<2xf32>) -> tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
func.func private @reference(%payload: tensor<2x1xi8>, %scales: tensor<2xf32>) -> tensor<2x1xf32> {
  %real = stablehlo.convert %payload : (tensor<2x1xi8>) -> tensor<2x1xf32>
  %scale = stablehlo.broadcast_in_dim %scales, dims = [0] : (tensor<2xf32>) -> tensor<2x1xf32>
  %0 = stablehlo.multiply %real, %scale : tensor<2x1xf32>
  return %0 : tensor<2x1xf32>
}
