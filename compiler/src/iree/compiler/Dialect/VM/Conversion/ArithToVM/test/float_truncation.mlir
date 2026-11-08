// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=64},cse)' %s | FileCheck --check-prefix=NATIVE %s
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=64 f64-extension=false truncate-unsupported-floats=true},cse)' %s | FileCheck --check-prefix=DEMOTE %s

// Default truncation rounds to nearest with ties to even.
// NATIVE-LABEL: @trunc_default
// NATIVE: vm.func private @fn(%[[INPUT:.+]]: f64)
// NATIVE: %[[RESULT:.+]] = vm.trunc.f64.f32 %[[INPUT]] : f64 -> f32
// NATIVE: vm.return %[[RESULT]] : f32
// DEMOTE-LABEL: @trunc_default
// DEMOTE: vm.func private @fn(%[[INPUT:.+]]: f32)
// DEMOTE-NOT: vm.trunc.f64.f32
// DEMOTE: vm.return %[[INPUT]] : f32
module @trunc_default {
  func.func @fn(%input: f64) -> f32 {
    %result = arith.truncf %input : f64 to f32
    return %result : f32
  }
}

// -----

// NATIVE-LABEL: @trunc_nearest_even
// NATIVE: vm.func private @fn(%[[INPUT:.+]]: f64)
// NATIVE: %[[RESULT:.+]] = vm.trunc.f64.f32 %[[INPUT]] : f64 -> f32
// NATIVE: vm.return %[[RESULT]] : f32
// DEMOTE-LABEL: @trunc_nearest_even
// DEMOTE: vm.func private @fn(%[[INPUT:.+]]: f32)
// DEMOTE-NOT: vm.trunc.f64.f32
// DEMOTE: vm.return %[[INPUT]] : f32
module @trunc_nearest_even {
  func.func @fn(%input: f64) -> f32 {
    %result = arith.truncf %input to_nearest_even : f64 to f32
    return %result : f32
  }
}
