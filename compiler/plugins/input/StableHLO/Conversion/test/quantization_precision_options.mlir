// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(iree-stablehlo-verify-torch-quantization-precision{demote-f64-to-f32=true demote-f32-to-f16=true})" --verify-diagnostics %s

// -----

// eager_f32: only recognised schemas impose precision requirements.
func.func @eager_f32(%data: tensor<2xi8>, %scale: tensor<f64>, %zp: tensor<i64>) -> tensor<2xf32> {
  // expected-error@+1 {{quantization profile conflicts with f32 to f16 input demotion}}
  %0 = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xi8>, tensor<f64>, tensor<i64>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%data: tensor<2xi8>, %scale: tensor<f64>, %zp: tensor<i64>) -> tensor<2xf32> {
  %0 = stablehlo.convert %data : (tensor<2xi8>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

// channel_f64: only recognised schemas impose precision requirements.
func.func @channel_f64(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  // expected-error@+1 {{quantization profile conflicts with f32 to f16 input demotion}}
  %0 = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {axis = 0 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %0 = stablehlo.convert %data : (tensor<2xi8>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

// placed_channel_f64: only recognised schemas impose precision requirements.
func.func @placed_channel_f64(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  // expected-error@+1 {{quantization profile conflicts with f32 to f16 input demotion}}
  %0 = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {axis = 0 : i64, iree.affinity = #hal.device.promise<@npu>, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %0 = stablehlo.convert %data : (tensor<2xi8>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

// unknown_version: only recognised schemas impose precision requirements.
func.func @unknown_version(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %0 = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {axis = 0 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 2 : i32
  } : (tensor<2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %0 = stablehlo.convert %data : (tensor<2xi8>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

// unknown_attribute: only recognised schemas impose precision requirements.
func.func @unknown_attribute(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %0 = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {axis = 0 : i64, unsupported = true, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %0 = stablehlo.convert %data : (tensor<2xi8>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

func.func @dynamic_f64(%data: tensor<2xf32>) -> tensor<2xi8> {
  // expected-error@+1 {{quantization profile requires f64 arithmetic}}
  %q, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %data {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xf32>) -> (tensor<2xi8>, tensor<f64>, tensor<i64>)
  return %q : tensor<2xi8>
}
func.func private @reference(%data: tensor<2xf32>) -> (tensor<2xi8>, tensor<f64>, tensor<i64>) {
  %q = stablehlo.convert %data : (tensor<2xf32>) -> tensor<2xi8>
  %s = stablehlo.constant dense<1.0> : tensor<f64>
  %z = stablehlo.constant dense<0> : tensor<i64>
  return %q, %s, %z : tensor<2xi8>, tensor<f64>, tensor<i64>
}

// -----

// Off-grid constant zero points decline specialization, including precision
// constraints that would only apply to that specialization.
func.func @off_grid_reference(%data: tensor<2xi8>, %scale: tensor<2xf64>) -> tensor<2xf32> {
  %zp = stablehlo.constant dense<300> : tensor<2xi64>
  %0 = stablehlo.composite "torch.dequantize" %data, %scale, %zp {
    composite_attributes = {axis = 0 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @reference, version = 1 : i32
  } : (tensor<2xi8>, tensor<2xf64>, tensor<2xi64>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
func.func private @reference(%data: tensor<2xi8>, %scale: tensor<2xf64>, %zp: tensor<2xi64>) -> tensor<2xf32> {
  %result = stablehlo.convert %data : (tensor<2xi8>) -> tensor<2xf32>
  return %result : tensor<2xf32>
}

// -----

func.func @assertion_f64(%condition: tensor<i1>) {
  // expected-error@+1 {{quantization profile requires f64 arithmetic}}
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, has_side_effect = true, backend_config = {message = "invalid quantization input", requires_f64 = true}} : (tensor<i1>) -> ()
  return
}

// -----

func.func @assertion_integer(%condition: tensor<i1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, has_side_effect = true, backend_config = {message = "invalid quantization input", requires_f64 = false}} : (tensor<i1>) -> ()
  return
}
