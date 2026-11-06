// RUN: iree-opt --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(func.func(iree-stablehlo-preprocessing-report-result-accuracy))' %s | FileCheck %s
// RUN: iree-opt --split-input-file --verify-diagnostics --iree-stablehlo-input-transformation-pipeline %s | FileCheck %s --check-prefix=PIPELINE

// An explicit accuracy request IREE cannot honour fails compilation.
func.func @highest(%x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  // expected-error @+1 {{result_accuracy HIGHEST is not supported: IREE has no implementation of this op selected for an explicit accuracy request}}
  %0 = stablehlo.exponential %x {result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<3x5xf32>
  return %0 : tensor<3x5xf32>
}

// -----

func.func @tolerance(%x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  // expected-error @+1 {{result_accuracy TOLERANCE (atol = 1.000000e-05, rtol = 0.000000e+00, ulps = 2) is not supported}}
  %0 = stablehlo.tanh %x {result_accuracy = #stablehlo.result_accuracy<atol = 1.000000e-05, rtol = 0.000000e+00, ulps = 2, mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<3x5xf32>
  return %0 : tensor<3x5xf32>
}

// -----

// DEFAULT, explicit or implied, is silent.
// CHECK-LABEL: func.func @default_is_silent
// PIPELINE-LABEL: @default_is_silent
func.func @default_is_silent(%x: tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>) {
  %0 = stablehlo.log %x {result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<DEFAULT>>} : tensor<3x5xf32>
  %1 = stablehlo.sine %x : tensor<3x5xf32>
  return %0, %1 : tensor<3x5xf32>, tensor<3x5xf32>
}

// -----

// Diagnose the request before canonicalisation can discard the unused result.
func.func @unused_highest(%x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  // expected-error @+1 {{result_accuracy HIGHEST is not supported}}
  %unused = stablehlo.cosine %x {result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<3x5xf32>
  return %x : tensor<3x5xf32>
}

// -----

// An attribute attached to another dialect does not establish a StableHLO
// accuracy request. Preserve that dialect's metadata without interpreting it.
// CHECK-LABEL: func.func @other_dialect_metadata
// CHECK: arith.addf
// CHECK-SAME: result_accuracy = #stablehlo.result_accuracy<
// PIPELINE-LABEL: @other_dialect_metadata
func.func @other_dialect_metadata(%x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %sum = arith.addf %x, %x {result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<3x5xf32>
  return %sum : tensor<3x5xf32>
}
