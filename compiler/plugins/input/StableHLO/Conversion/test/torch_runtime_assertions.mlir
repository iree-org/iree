// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-stablehlo-legalize-custom-calls))" %s | FileCheck %s
// RUN: not iree-opt --split-input-file --iree-stablehlo-input-transformation-pipeline %s 2>&1 | FileCheck --check-prefix=REJECT %s

// REJECT: error: 'stablehlo.custom_call' op no applicable lowering for custom call target 'iree.torch.assert'

// The trusted input satisfies the assertion, so it lowers to nothing.
// CHECK-LABEL: func.func @predicate
// CHECK-NOT: util.status.check_ok
// CHECK-NOT: stablehlo.custom_call
// CHECK: return
func.func @predicate(%condition: tensor<i1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, has_side_effect = true, backend_config = {message = "invalid quantization input", requires_f64 = false}} : (tensor<i1>) -> ()
  return
}

// -----

// Unknown attributes must not disappear through partial assertion lowering.
// CHECK-LABEL: func.func @unknown_attribute
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @iree.torch.assert
// CHECK-SAME: future_contract = true
func.func @unknown_attribute(%condition: tensor<i1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, has_side_effect = true, backend_config = {message = "invalid quantization input", requires_f64 = false}, future_contract = true} : (tensor<i1>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @unsupported_predicate
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @iree.torch.assert
func.func @unsupported_predicate(%condition: tensor<2xi1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, has_side_effect = true, backend_config = {message = "invalid quantization input", requires_f64 = false}} : (tensor<2xi1>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @unknown_api
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @iree.torch.assert
func.func @unknown_api(%condition: tensor<i1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 0 : i32, has_side_effect = true, message = "invalid quantization input", requires_f64 = false} : (tensor<i1>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @unknown_configuration
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @iree.torch.assert
// CHECK-SAME: future_contract = true
func.func @unknown_configuration(%condition: tensor<i1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, backend_config = {message = "invalid quantization input", requires_f64 = false, future_contract = true}, has_side_effect = true} : (tensor<i1>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @nonboolean_predicate
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @iree.torch.assert
func.func @nonboolean_predicate(%condition: tensor<i8>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, backend_config = {message = "invalid quantization input", requires_f64 = false}, has_side_effect = true} : (tensor<i8>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @empty_message
// CHECK-NOT: util.status.check_ok
// CHECK: stablehlo.custom_call @iree.torch.assert
func.func @empty_message(%condition: tensor<i1>) {
  stablehlo.custom_call @iree.torch.assert(%condition) {api_version = 4 : i32, backend_config = {message = "", requires_f64 = false}, has_side_effect = true} : (tensor<i1>) -> ()
  return
}
