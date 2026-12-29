// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=64 f64-extension=false truncate-unsupported-floats=true},cse)' %s | FileCheck %s

// Without the f64 extension, f64 values are truncated to f32 by the type
// converter, so arith.truncf from f64 to f32 is a no-op.

// CHECK-LABEL: @truncf_f64_f32
module @truncf_f64_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f64) -> f32 {
    // CHECK-NOT: vm.trunc.f64.f32
    // CHECK: vm.return %[[ARG0]] : f32
    %0 = arith.truncf %arg0 : f64 to f32
    return %0 : f32
  }
}
