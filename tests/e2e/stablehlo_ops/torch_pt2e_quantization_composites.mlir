// Generated from torch eager through the torchax overrides in
// iree_torchax.torchax_quantization; torch 2.14.1.
// x[0, 0] and x[0, 1:3] separate the PT2E per-tensor multiplier from both
// 1.0f / scale and division; scale 0.3 at q = -127 separates the f64
// per-channel multiply from an f32 one. choose_qparams has no affine op and
// lowers through its decomposition.
module {
  func.func @pt2e_composites() {
    %in0 = util.unfoldable_constant dense<[[ 8.024313e+00, -3.942380e+01,  3.942380e+01], [ 1.250000e-01, -1.000000e+05,  1.250000e+01]]> : tensor<2x3xf32>
    %in1 = util.unfoldable_constant dense<0.6977663939392427> : tensor<f64>
    %in2 = util.unfoldable_constant dense<-3> : tensor<i64>
    %in3 = util.unfoldable_constant dense<[[-1.27e+01,  3.30e+00,  5.00e-02,  2.10e+00], [-3.96e+01,  7.77e+00, -2.10e-01,  3.00e+01], [-8.90e+01,  1.40e+00,  6.19e+01, -7.00e-01]]> : tensor<3x4xf32>
    %in4 = util.unfoldable_constant dense<[[-5.303156 ,  0.75     ,  2.5      , -1.125    ,  5.3735266], [ 0.       , -3.3      ,  4.1      , -0.01     ,  1.9      ]]> : tensor<2x5xf32>
    %r:16 = func.call @pt2e_model(%in0, %in1, %in2, %in3, %in4) : (tensor<2x3xf32>, tensor<f64>, tensor<i64>, tensor<3x4xf32>, tensor<2x5xf32>) -> (tensor<2x3xi8>, tensor<2x3xf32>, tensor<2x3xui8>, tensor<2x3xf32>, tensor<2x3xi16>, tensor<2x3xf32>, tensor<3x4xi8>, tensor<3x4xf32>, tensor<3x4xui8>, tensor<3x4xf32>, tensor<1xi64>, tensor<2x5xi8>, tensor<2x5xf32>, tensor<1xi64>, tensor<2x5xui8>, tensor<2x5xf32>)
    check.expect_eq_const(%r#0, dense<[[   9,  -60,   54], [  -3, -128,   15]]> : tensor<2x3xi8>) : tensor<2x3xi8>
    %b1 = stablehlo.bitcast_convert %r#1 : (tensor<2x3xf32>) -> tensor<2x3xi32>
    check.expect_eq_const(%b1, dense<[[ 1090910366, -1038149829,  1109333819], [          0, -1028755187,  1095300332]]> : tensor<2x3xi32>) : tensor<2x3xi32>
    %b2 = stablehlo.bitcast_convert %r#2 : (tensor<2x3xui8>) -> tensor<2x3xi8>
    check.expect_eq_const(%b2, dense<[[-101,   10,   -6], [-128,   10,  -86]]> : tensor<2x3xi8>) : tensor<2x3xi8>
    %b3 = stablehlo.bitcast_convert %r#3 : (tensor<2x3xf32>) -> tensor<2x3xi32>
    check.expect_eq_const(%b3, dense<[[ 1090623898, -1039296102,  1108502119], [          0, -1039296102,  1095342490]]> : tensor<2x3xi32>) : tensor<2x3xi32>
    check.expect_eq_const(%r#4, dense<[[  4709, -23201,  23179], [    63, -32768,   7342]]> : tensor<2x3xi16>) : tensor<2x3xi16>
    %b5 = stablehlo.bitcast_convert %r#5 : (tensor<2x3xf32>) -> tensor<2x3xi32>
    check.expect_eq_const(%b5, dense<[[ 1090544206, -1038241497,  1109242151], [ 1040241079, -1033978013,  1095237737]]> : tensor<2x3xi32>) : tensor<2x3xi32>
    check.expect_eq_const(%r#6, dense<[[-127,   33,    1,   21], [-127,   31,    4,  105], [-128,   -7,   79,  -10]]> : tensor<3x4xi8>) : tensor<3x4xi8>
    %b7 = stablehlo.bitcast_convert %r#7 : (tensor<3x4xf32>) -> tensor<3x4xi32>
    check.expect_eq_const(%b7, dense<[[-1052036301,  1079194419,  1036831949,  1074161254], [-1038195098,  1090099610, -1097229926,  1106247680], [-1029269094,  1068708659,  1115055718, -1087163597]]> : tensor<3x4xi32>) : tensor<3x4xi32>
    %b8 = stablehlo.bitcast_convert %r#8 : (tensor<3x4xui8>) -> tensor<3x4xi8>
    check.expect_eq_const(%b8, dense<[[  0,  30,   0,   2], [  0,  71,   0,  33], [  0,  13, -89,   0]]> : tensor<3x4xi8>) : tensor<3x4xi8>
    %b9 = stablehlo.bitcast_convert %r#9 : (tensor<3x4xf32>) -> tensor<3x4xi32>
    check.expect_eq_const(%b9, dense<[[         0, 1079194419,          0, 1072064102], [         0, 1090120581,          0, 1106090393], [         0, 1068960317, 1115105526,          0]]> : tensor<3x4xi32>) : tensor<3x4xi32>
    check.expect_eq_const(%r#10, dense<[-1]> : tensor<1xi64>) : tensor<1xi64>
    check.expect_eq_const(%r#11, dense<[[-128,   17,   59,  -28,  127], [  -1,  -80,   97,   -1,   44]]> : tensor<2x5xi8>) : tensor<2x5xi8>
    %b12 = stablehlo.bitcast_convert %r#12 : (tensor<2x5xf32>) -> tensor<2x5xi32>
    check.expect_eq_const(%b12, dense<[[-1062590414,  1061220118,  1075889981, -1081035952,  1084981040], [          0, -1068257025,  1082346849,           0,  1072769756]]> : tensor<2x5xi32>) : tensor<2x5xi32>
    check.expect_eq_const(%r#13, dense<[128]> : tensor<1xi64>) : tensor<1xi64>
    %b14 = stablehlo.bitcast_convert %r#14 : (tensor<2x5xui8>) -> tensor<2x5xi8>
    check.expect_eq_const(%b14, dense<[[   2, -110,  -69,  101,   -1], [-128,   50,  -31, -128,  -83]]> : tensor<2x5xi8>) : tensor<2x5xi8>
    %b15 = stablehlo.bitcast_convert %r#15 : (tensor<2x5xf32>) -> tensor<2x5xi32>
    check.expect_eq_const(%b15, dense<[[-1062605299,  1061303457,  1075782660, -1080973447,  1084966734], [          0, -1068342354,  1082315180,           0,  1072873929]]> : tensor<2x5xi32>) : tensor<2x5xi32>
    return
  }
  func.func private @pt2e_model(%arg0: tensor<2x3xf32>, %arg1: tensor<f64>, %arg2: tensor<i64>, %arg3: tensor<3x4xf32>, %arg4: tensor<2x5xf32>) -> (tensor<2x3xi8>, tensor<2x3xf32>, tensor<2x3xui8>, tensor<2x3xf32>, tensor<2x3xi16>, tensor<2x3xf32>, tensor<3x4xi8>, tensor<3x4xf32>, tensor<3x4xui8>, tensor<3x4xf32>, tensor<1xi64>, tensor<2x5xi8>, tensor<2x5xf32>, tensor<1xi64>, tensor<2x5xui8>, tensor<2x5xf32>) {
    %cst = stablehlo.constant dense<[1.000000e-01, 3.000000e-01, 0.69999999999999996]> : tensor<3xf64>
    %c = stablehlo.constant dense<[0, 5, -9]> : tensor<3xi64>
    %cst_0 = stablehlo.constant dense<[1.000000e-01, 3.000000e-01, 0.69999999999999996]> : tensor<3xf64>
    %c_1 = stablehlo.constant dense<[0, 5, -9]> : tensor<3xi64>
    %cst_2 = stablehlo.constant dense<[5.000000e-02, 1.100000e-01, 3.700000e-01, 0.899999976]> : tensor<4xf32>
    %c_3 = stablehlo.constant dense<0> : tensor<4xi64>
    %cst_4 = stablehlo.constant dense<[5.000000e-02, 1.100000e-01, 3.700000e-01, 0.899999976]> : tensor<4xf32>
    %0 = stablehlo.reshape %arg1 : (tensor<f64>) -> tensor<f64>
    %1 = stablehlo.reshape %arg2 : (tensor<i64>) -> tensor<i64>
    %2 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %arg0, %0, %1 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.quantize_per_tensor, version = 1 : i32} : (tensor<2x3xf32>, tensor<f64>, tensor<i64>) -> tensor<2x3xi8>
    %3 = stablehlo.reshape %arg1 : (tensor<f64>) -> tensor<f64>
    %4 = stablehlo.reshape %arg2 : (tensor<i64>) -> tensor<i64>
    %5 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %2, %3, %4 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.dequantize_per_tensor, version = 1 : i32} : (tensor<2x3xi8>, tensor<f64>, tensor<i64>) -> tensor<2x3xf32>
    %cst_5 = stablehlo.constant dense<3.000000e-01> : tensor<f64>
    %c_6 = stablehlo.constant dense<128> : tensor<i64>
    %6 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %arg0, %cst_5, %c_6 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 250 : i64, quant_min = 10 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.quantize_per_tensor_0, version = 1 : i32} : (tensor<2x3xf32>, tensor<f64>, tensor<i64>) -> tensor<2x3xui8>
    %cst_7 = stablehlo.constant dense<3.000000e-01> : tensor<f64>
    %c_8 = stablehlo.constant dense<128> : tensor<i64>
    %7 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %6, %cst_7, %c_8 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 250 : i64, quant_min = 10 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.dequantize_per_tensor_1, version = 1 : i32} : (tensor<2x3xui8>, tensor<f64>, tensor<i64>) -> tensor<2x3xf32>
    %cst_9 = stablehlo.constant dense<1.700000e-03> : tensor<f64>
    %c_10 = stablehlo.constant dense<-11> : tensor<i64>
    %8 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %arg0, %cst_9, %c_10 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 32767 : i64, quant_min = -32768 : i64, storage_kind = "int16"}, decomposition = @quantized_decomposed.quantize_per_tensor_2, version = 1 : i32} : (tensor<2x3xf32>, tensor<f64>, tensor<i64>) -> tensor<2x3xi16>
    %cst_11 = stablehlo.constant dense<1.700000e-03> : tensor<f64>
    %c_12 = stablehlo.constant dense<-11> : tensor<i64>
    %9 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %8, %cst_11, %c_12 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 32767 : i64, quant_min = -32768 : i64, storage_kind = "int16"}, decomposition = @quantized_decomposed.dequantize_per_tensor_3, version = 1 : i32} : (tensor<2x3xi16>, tensor<f64>, tensor<i64>) -> tensor<2x3xf32>
    %10 = stablehlo.composite "quantized_decomposed.quantize_per_channel" %arg3, %cst, %c {composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.quantize_per_channel, version = 1 : i32} : (tensor<3x4xf32>, tensor<3xf64>, tensor<3xi64>) -> tensor<3x4xi8>
    %11 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %10, %cst_0, %c_1 {composite_attributes = {axis = 0 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.dequantize_per_channel, version = 1 : i32} : (tensor<3x4xi8>, tensor<3xf64>, tensor<3xi64>) -> tensor<3x4xf64>
    %12 = stablehlo.convert %11 : (tensor<3x4xf64>) -> tensor<3x4xf32>
    %13 = stablehlo.composite "quantized_decomposed.quantize_per_channel" %arg3, %cst_2, %c_3 {composite_attributes = {axis = 1 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 255 : i64, quant_min = 0 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.quantize_per_channel_6, version = 1 : i32} : (tensor<3x4xf32>, tensor<4xf32>, tensor<4xi64>) -> tensor<3x4xui8>
    %14 = stablehlo.composite "quantized_decomposed.dequantize_per_channel" %13, %cst_4 {composite_attributes = {axis = 1 : i64, numerical_profile = "pt2e_decomposed_v1", quant_max = 255 : i64, quant_min = 0 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.dequantize_per_channel_9, version = 1 : i32} : (tensor<3x4xui8>, tensor<4xf32>) -> tensor<3x4xf32>
    %15:2 = stablehlo.composite "quantized_decomposed.choose_qparams" %arg4 {composite_attributes = {eps = 1.1920928955078125E-7 : f64, numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.choose_qparams, version = 1 : i32} : (tensor<2x5xf32>) -> (tensor<1xf64>, tensor<1xi64>)
    %16 = stablehlo.reshape %15#0 : (tensor<1xf64>) -> tensor<f64>
    %17 = stablehlo.reshape %15#1 : (tensor<1xi64>) -> tensor<i64>
    %18 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %arg4, %16, %17 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.quantize_per_tensor_12, version = 1 : i32} : (tensor<2x5xf32>, tensor<f64>, tensor<i64>) -> tensor<2x5xi8>
    %19 = stablehlo.reshape %15#0 : (tensor<1xf64>) -> tensor<f64>
    %20 = stablehlo.reshape %15#1 : (tensor<1xi64>) -> tensor<i64>
    %21 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %18, %19, %20 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"}, decomposition = @quantized_decomposed.dequantize_per_tensor_15, version = 1 : i32} : (tensor<2x5xi8>, tensor<f64>, tensor<i64>) -> tensor<2x5xf32>
    %22:2 = stablehlo.composite "quantized_decomposed.choose_qparams_symmetric" %arg4 {composite_attributes = {eps = 1.1920928955078125E-7 : f64, numerical_profile = "pt2e_decomposed_v1", quant_max = 255 : i64, quant_min = 0 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.choose_qparams_symmetric, version = 1 : i32} : (tensor<2x5xf32>) -> (tensor<1xf64>, tensor<1xi64>)
    %23 = stablehlo.reshape %22#0 : (tensor<1xf64>) -> tensor<f64>
    %24 = stablehlo.reshape %22#1 : (tensor<1xi64>) -> tensor<i64>
    %25 = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %arg4, %23, %24 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 255 : i64, quant_min = 0 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.quantize_per_tensor_16, version = 1 : i32} : (tensor<2x5xf32>, tensor<f64>, tensor<i64>) -> tensor<2x5xui8>
    %26 = stablehlo.reshape %22#0 : (tensor<1xf64>) -> tensor<f64>
    %27 = stablehlo.reshape %22#1 : (tensor<1xi64>) -> tensor<i64>
    %28 = stablehlo.composite "quantized_decomposed.dequantize_per_tensor" %25, %26, %27 {composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 255 : i64, quant_min = 0 : i64, storage_kind = "uint8"}, decomposition = @quantized_decomposed.dequantize_per_tensor_17, version = 1 : i32} : (tensor<2x5xui8>, tensor<f64>, tensor<i64>) -> tensor<2x5xf32>
    return %2, %5, %6, %7, %8, %9, %10, %12, %13, %14, %15#1, %18, %21, %22#1, %25, %28 : tensor<2x3xi8>, tensor<2x3xf32>, tensor<2x3xui8>, tensor<2x3xf32>, tensor<2x3xi16>, tensor<2x3xf32>, tensor<3x4xi8>, tensor<3x4xf32>, tensor<3x4xui8>, tensor<3x4xf32>, tensor<1xi64>, tensor<2x5xi8>, tensor<2x5xf32>, tensor<1xi64>, tensor<2x5xui8>, tensor<2x5xf32>
  }
  func.func private @quantized_decomposed.quantize_per_tensor(%arg0: tensor<2x3xf32>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x3xi8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.divide %cst, %arg1 : tensor<f64>
    %1 = stablehlo.convert %0 : (tensor<f64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<2x3xf32>
    %4 = call @round(%3) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %7 = stablehlo.add %4, %6 : tensor<2x3xf32>
    %c = stablehlo.constant dense<-128> : tensor<i64>
    %c_0 = stablehlo.constant dense<127> : tensor<i64>
    %8 = call @clip(%7, %c, %c_0) : (tensor<2x3xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
    %9 = stablehlo.convert %8 : (tensor<2x3xf32>) -> tensor<2x3xi8>
    return %9 : tensor<2x3xi8>
  }
  func.func private @round(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.round_nearest_even %arg0 : tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
  func.func private @clip(%arg0: tensor<2x3xf32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<2x3xf32> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %2 = stablehlo.maximum %1, %arg0 : tensor<2x3xf32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %5 = stablehlo.minimum %4, %2 : tensor<2x3xf32>
    return %5 : tensor<2x3xf32>
  }
  func.func private @quantized_decomposed.dequantize_per_tensor(%arg0: tensor<2x3xi8>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x3xf32> {
    %0 = stablehlo.convert %arg0 : (tensor<2x3xi8>) -> tensor<2x3xf32>
    %1 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.subtract %0, %2 : tensor<2x3xf32>
    %4 = stablehlo.convert %arg1 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %6 = stablehlo.multiply %3, %5 : tensor<2x3xf32>
    return %6 : tensor<2x3xf32>
  }
  func.func private @quantized_decomposed.quantize_per_tensor_0(%arg0: tensor<2x3xf32>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x3xui8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.divide %cst, %arg1 : tensor<f64>
    %1 = stablehlo.convert %0 : (tensor<f64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<2x3xf32>
    %4 = call @round(%3) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %7 = stablehlo.add %4, %6 : tensor<2x3xf32>
    %c = stablehlo.constant dense<10> : tensor<i64>
    %c_0 = stablehlo.constant dense<250> : tensor<i64>
    %8 = call @clip(%7, %c, %c_0) : (tensor<2x3xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
    %9 = stablehlo.convert %8 : (tensor<2x3xf32>) -> tensor<2x3xui8>
    return %9 : tensor<2x3xui8>
  }
  func.func private @quantized_decomposed.dequantize_per_tensor_1(%arg0: tensor<2x3xui8>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x3xf32> {
    %0 = stablehlo.convert %arg0 : (tensor<2x3xui8>) -> tensor<2x3xf32>
    %1 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.subtract %0, %2 : tensor<2x3xf32>
    %4 = stablehlo.convert %arg1 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %6 = stablehlo.multiply %3, %5 : tensor<2x3xf32>
    return %6 : tensor<2x3xf32>
  }
  func.func private @quantized_decomposed.quantize_per_tensor_2(%arg0: tensor<2x3xf32>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x3xi16> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.divide %cst, %arg1 : tensor<f64>
    %1 = stablehlo.convert %0 : (tensor<f64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<2x3xf32>
    %4 = call @round(%3) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %7 = stablehlo.add %4, %6 : tensor<2x3xf32>
    %c = stablehlo.constant dense<-32768> : tensor<i64>
    %c_0 = stablehlo.constant dense<32767> : tensor<i64>
    %8 = call @clip(%7, %c, %c_0) : (tensor<2x3xf32>, tensor<i64>, tensor<i64>) -> tensor<2x3xf32>
    %9 = stablehlo.convert %8 : (tensor<2x3xf32>) -> tensor<2x3xi16>
    return %9 : tensor<2x3xi16>
  }
  func.func private @quantized_decomposed.dequantize_per_tensor_3(%arg0: tensor<2x3xi16>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x3xf32> {
    %0 = stablehlo.convert %arg0 : (tensor<2x3xi16>) -> tensor<2x3xf32>
    %1 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %3 = stablehlo.subtract %0, %2 : tensor<2x3xf32>
    %4 = stablehlo.convert %arg1 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
    %6 = stablehlo.multiply %3, %5 : tensor<2x3xf32>
    return %6 : tensor<2x3xf32>
  }
  func.func private @quantized_decomposed.quantize_per_channel(%arg0: tensor<3x4xf32>, %arg1: tensor<3xf64>, %arg2: tensor<3xi64>) -> tensor<3x4xi8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3xf64>
    %1 = stablehlo.divide %0, %arg1 : tensor<3xf64>
    %2 = stablehlo.reshape %1 : (tensor<3xf64>) -> tensor<3x1xf64>
    %3 = stablehlo.convert %arg0 : (tensor<3x4xf32>) -> tensor<3x4xf64>
    %4 = stablehlo.broadcast_in_dim %2, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x4xf64>
    %5 = stablehlo.multiply %3, %4 : tensor<3x4xf64>
    %6 = call @round_4(%5) : (tensor<3x4xf64>) -> tensor<3x4xf64>
    %7 = stablehlo.convert %arg2 : (tensor<3xi64>) -> tensor<3xf64>
    %8 = stablehlo.reshape %7 : (tensor<3xf64>) -> tensor<3x1xf64>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x4xf64>
    %10 = stablehlo.add %6, %9 : tensor<3x4xf64>
    %c = stablehlo.constant dense<-128> : tensor<i64>
    %c_0 = stablehlo.constant dense<127> : tensor<i64>
    %11 = call @clip_5(%10, %c, %c_0) : (tensor<3x4xf64>, tensor<i64>, tensor<i64>) -> tensor<3x4xf64>
    %12 = stablehlo.convert %11 : (tensor<3x4xf64>) -> tensor<3x4xi8>
    return %12 : tensor<3x4xi8>
  }
  func.func private @round_4(%arg0: tensor<3x4xf64>) -> tensor<3x4xf64> {
    %0 = stablehlo.round_nearest_even %arg0 : tensor<3x4xf64>
    return %0 : tensor<3x4xf64>
  }
  func.func private @clip_5(%arg0: tensor<3x4xf64>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<3x4xf64> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<f64>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f64>) -> tensor<3x4xf64>
    %2 = stablehlo.maximum %1, %arg0 : tensor<3x4xf64>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f64>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f64>) -> tensor<3x4xf64>
    %5 = stablehlo.minimum %4, %2 : tensor<3x4xf64>
    return %5 : tensor<3x4xf64>
  }
  func.func private @quantized_decomposed.dequantize_per_channel(%arg0: tensor<3x4xi8>, %arg1: tensor<3xf64>, %arg2: tensor<3xi64>) -> tensor<3x4xf64> {
    %0 = stablehlo.convert %arg0 : (tensor<3x4xi8>) -> tensor<3x4xi64>
    %1 = stablehlo.reshape %arg2 : (tensor<3xi64>) -> tensor<3x1xi64>
    %2 = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<3x1xi64>) -> tensor<3x4xi64>
    %3 = stablehlo.subtract %0, %2 : tensor<3x4xi64>
    %4 = stablehlo.convert %3 : (tensor<3x4xi64>) -> tensor<3x4xf64>
    %5 = stablehlo.reshape %arg1 : (tensor<3xf64>) -> tensor<3x1xf64>
    %6 = stablehlo.broadcast_in_dim %5, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x4xf64>
    %7 = stablehlo.multiply %4, %6 : tensor<3x4xf64>
    return %7 : tensor<3x4xf64>
  }
  func.func private @quantized_decomposed.quantize_per_channel_6(%arg0: tensor<3x4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xi64>) -> tensor<3x4xui8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1 = stablehlo.divide %0, %arg1 : tensor<4xf32>
    %2 = stablehlo.reshape %1 : (tensor<4xf32>) -> tensor<1x4xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<3x4xf32>
    %4 = stablehlo.multiply %arg0, %3 : tensor<3x4xf32>
    %5 = call @round_7(%4) : (tensor<3x4xf32>) -> tensor<3x4xf32>
    %6 = stablehlo.convert %arg2 : (tensor<4xi64>) -> tensor<4xf32>
    %7 = stablehlo.reshape %6 : (tensor<4xf32>) -> tensor<1x4xf32>
    %8 = stablehlo.broadcast_in_dim %7, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<3x4xf32>
    %9 = stablehlo.add %5, %8 : tensor<3x4xf32>
    %c = stablehlo.constant dense<0> : tensor<i64>
    %c_0 = stablehlo.constant dense<255> : tensor<i64>
    %10 = call @clip_8(%9, %c, %c_0) : (tensor<3x4xf32>, tensor<i64>, tensor<i64>) -> tensor<3x4xf32>
    %11 = stablehlo.convert %10 : (tensor<3x4xf32>) -> tensor<3x4xui8>
    return %11 : tensor<3x4xui8>
  }
  func.func private @round_7(%arg0: tensor<3x4xf32>) -> tensor<3x4xf32> {
    %0 = stablehlo.round_nearest_even %arg0 : tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
  func.func private @clip_8(%arg0: tensor<3x4xf32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<3x4xf32> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<3x4xf32>
    %2 = stablehlo.maximum %1, %arg0 : tensor<3x4xf32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<3x4xf32>
    %5 = stablehlo.minimum %4, %2 : tensor<3x4xf32>
    return %5 : tensor<3x4xf32>
  }
  func.func private @quantized_decomposed.dequantize_per_channel_9(%arg0: tensor<3x4xui8>, %arg1: tensor<4xf32>) -> tensor<3x4xf32> {
    %0 = stablehlo.convert %arg0 : (tensor<3x4xui8>) -> tensor<3x4xi64>
    %1 = stablehlo.convert %0 : (tensor<3x4xi64>) -> tensor<3x4xf32>
    %2 = stablehlo.reshape %arg1 : (tensor<4xf32>) -> tensor<1x4xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<3x4xf32>
    %4 = stablehlo.multiply %1, %3 : tensor<3x4xf32>
    return %4 : tensor<3x4xf32>
  }
  func.func private @quantized_decomposed.choose_qparams(%arg0: tensor<2x5xf32>) -> (tensor<1xf64>, tensor<1xi64>) {
    %cst = stablehlo.constant dense<0x7F800000> : tensor<f32>
    %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.minimum across dimensions = [0, 1] : (tensor<2x5xf32>, tensor<f32>) -> tensor<f32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.minimum %0, %cst_0 : tensor<f32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %2 = stablehlo.reduce(%arg0 init: %cst_1) applies stablehlo.maximum across dimensions = [0, 1] : (tensor<2x5xf32>, tensor<f32>) -> tensor<f32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %3 = stablehlo.maximum %2, %cst_2 : tensor<f32>
    %4 = stablehlo.subtract %3, %1 : tensor<f32>
    %cst_3 = stablehlo.constant dense<2.550000e+02> : tensor<f32>
    %5 = stablehlo.divide %4, %cst_3 : tensor<f32>
    %cst_4 = stablehlo.constant dense<1.1920929E-7> : tensor<f32>
    %6 = stablehlo.maximum %5, %cst_4 : tensor<f32>
    %7 = stablehlo.divide %1, %6 : tensor<f32>
    %8 = call @round_10(%7) : (tensor<f32>) -> tensor<f32>
    %9 = stablehlo.convert %8 : (tensor<f32>) -> tensor<i32>
    %c = stablehlo.constant dense<-128> : tensor<i32>
    %10 = stablehlo.subtract %c, %9 : tensor<i32>
    %c_5 = stablehlo.constant dense<-128> : tensor<i64>
    %c_6 = stablehlo.constant dense<127> : tensor<i64>
    %11 = call @clip_11(%10, %c_5, %c_6) : (tensor<i32>, tensor<i64>, tensor<i64>) -> tensor<i32>
    %12 = stablehlo.convert %11 : (tensor<i32>) -> tensor<i64>
    %13 = stablehlo.convert %6 : (tensor<f32>) -> tensor<f64>
    %14 = stablehlo.reshape %13 : (tensor<f64>) -> tensor<1xf64>
    %15 = stablehlo.reshape %12 : (tensor<i64>) -> tensor<1xi64>
    return %14, %15 : tensor<1xf64>, tensor<1xi64>
  }
  func.func private @round_10(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = stablehlo.round_nearest_even %arg0 : tensor<f32>
    return %0 : tensor<f32>
  }
  func.func private @clip_11(%arg0: tensor<i32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<i32> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
    %1 = stablehlo.maximum %0, %arg0 : tensor<i32>
    %2 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<i32>
    %3 = stablehlo.minimum %2, %1 : tensor<i32>
    return %3 : tensor<i32>
  }
  func.func private @quantized_decomposed.quantize_per_tensor_12(%arg0: tensor<2x5xf32>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x5xi8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.divide %cst, %arg1 : tensor<f64>
    %1 = stablehlo.convert %0 : (tensor<f64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<2x5xf32>
    %4 = call @round_13(%3) : (tensor<2x5xf32>) -> tensor<2x5xf32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %7 = stablehlo.add %4, %6 : tensor<2x5xf32>
    %c = stablehlo.constant dense<-128> : tensor<i64>
    %c_0 = stablehlo.constant dense<127> : tensor<i64>
    %8 = call @clip_14(%7, %c, %c_0) : (tensor<2x5xf32>, tensor<i64>, tensor<i64>) -> tensor<2x5xf32>
    %9 = stablehlo.convert %8 : (tensor<2x5xf32>) -> tensor<2x5xi8>
    return %9 : tensor<2x5xi8>
  }
  func.func private @round_13(%arg0: tensor<2x5xf32>) -> tensor<2x5xf32> {
    %0 = stablehlo.round_nearest_even %arg0 : tensor<2x5xf32>
    return %0 : tensor<2x5xf32>
  }
  func.func private @clip_14(%arg0: tensor<2x5xf32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> tensor<2x5xf32> {
    %0 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %2 = stablehlo.maximum %1, %arg0 : tensor<2x5xf32>
    %3 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %5 = stablehlo.minimum %4, %2 : tensor<2x5xf32>
    return %5 : tensor<2x5xf32>
  }
  func.func private @quantized_decomposed.dequantize_per_tensor_15(%arg0: tensor<2x5xi8>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x5xf32> {
    %0 = stablehlo.convert %arg0 : (tensor<2x5xi8>) -> tensor<2x5xf32>
    %1 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %3 = stablehlo.subtract %0, %2 : tensor<2x5xf32>
    %4 = stablehlo.convert %arg1 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %6 = stablehlo.multiply %3, %5 : tensor<2x5xf32>
    return %6 : tensor<2x5xf32>
  }
  func.func private @quantized_decomposed.choose_qparams_symmetric(%arg0: tensor<2x5xf32>) -> (tensor<1xf64>, tensor<1xi64>) {
    %cst = stablehlo.constant dense<0x7F800000> : tensor<f32>
    %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.minimum across dimensions = [0, 1] : (tensor<2x5xf32>, tensor<f32>) -> tensor<f32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.minimum %0, %cst_0 : tensor<f32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %2 = stablehlo.reduce(%arg0 init: %cst_1) applies stablehlo.maximum across dimensions = [0, 1] : (tensor<2x5xf32>, tensor<f32>) -> tensor<f32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %3 = stablehlo.maximum %2, %cst_2 : tensor<f32>
    %4 = stablehlo.negate %1 : tensor<f32>
    %5 = stablehlo.maximum %4, %3 : tensor<f32>
    %cst_3 = stablehlo.constant dense<1.275000e+02> : tensor<f32>
    %6 = stablehlo.divide %5, %cst_3 : tensor<f32>
    %cst_4 = stablehlo.constant dense<1.1920929E-7> : tensor<f32>
    %7 = stablehlo.maximum %6, %cst_4 : tensor<f32>
    %8 = stablehlo.convert %7 : (tensor<f32>) -> tensor<f64>
    %9 = stablehlo.reshape %8 : (tensor<f64>) -> tensor<1xf64>
    %c = stablehlo.constant dense<128> : tensor<i64>
    %10 = stablehlo.reshape %c : (tensor<i64>) -> tensor<1xi64>
    return %9, %10 : tensor<1xf64>, tensor<1xi64>
  }
  func.func private @quantized_decomposed.quantize_per_tensor_16(%arg0: tensor<2x5xf32>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x5xui8> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %0 = stablehlo.divide %cst, %arg1 : tensor<f64>
    %1 = stablehlo.convert %0 : (tensor<f64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<2x5xf32>
    %4 = call @round_13(%3) : (tensor<2x5xf32>) -> tensor<2x5xf32>
    %5 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %7 = stablehlo.add %4, %6 : tensor<2x5xf32>
    %c = stablehlo.constant dense<0> : tensor<i64>
    %c_0 = stablehlo.constant dense<255> : tensor<i64>
    %8 = call @clip_14(%7, %c, %c_0) : (tensor<2x5xf32>, tensor<i64>, tensor<i64>) -> tensor<2x5xf32>
    %9 = stablehlo.convert %8 : (tensor<2x5xf32>) -> tensor<2x5xui8>
    return %9 : tensor<2x5xui8>
  }
  func.func private @quantized_decomposed.dequantize_per_tensor_17(%arg0: tensor<2x5xui8>, %arg1: tensor<f64>, %arg2: tensor<i64>) -> tensor<2x5xf32> {
    %0 = stablehlo.convert %arg0 : (tensor<2x5xui8>) -> tensor<2x5xf32>
    %1 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %3 = stablehlo.subtract %0, %2 : tensor<2x5xf32>
    %4 = stablehlo.convert %arg1 : (tensor<f64>) -> tensor<f32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2x5xf32>
    %6 = stablehlo.multiply %3, %5 : tensor<2x5xf32>
    return %6 : tensor<2x5xf32>
  }

  // This scale is nonzero in f64 but zero in f32. The f64 reciprocal becomes
  // infinity when rounded to f32 and saturates the result.
  func.func @pt2e_tiny_scale_nonzero() {
    %input = util.unfoldable_constant dense<1.0> : tensor<2x3xf32>
    %scale = util.unfoldable_constant dense<1.0e-300> : tensor<f64>
    %zero_point = stablehlo.constant dense<0> : tensor<i64>
    %result = stablehlo.composite "quantized_decomposed.quantize_per_tensor" %input, %scale, %zero_point {
      composite_attributes = {numerical_profile = "pt2e_decomposed_v1", quant_max = 127 : i64, quant_min = -128 : i64, storage_kind = "int8"},
      decomposition = @quantized_decomposed.quantize_per_tensor, version = 1 : i32
    } : (tensor<2x3xf32>, tensor<f64>, tensor<i64>) -> tensor<2x3xi8>
    check.expect_eq_const(%result, dense<127> : tensor<2x3xi8>) : tensor<2x3xi8>
    return
  }

}
