// RUN: iree-compile --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-triple=wasm32-unknown-unknown --iree-llvmcpu-target-cpu=generic --iree-vm-target-extension-f64 --iree-input-demote-f64-to-f32=false --iree-llvmcpu-wasm-linker-path=lld --output-format=vm-asm %s -o - | FileCheck %s

// Wasm executables need their own math definitions even though they do not use
// the embedded ELF loader. LLVM lowers these remainders to fmodf and fmod.
// CHECK-LABEL: vm.func private @remainder_f32
func.func @remainder_f32(%lhs: tensor<4xf32>, %rhs: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.remf %lhs, %rhs : tensor<4xf32>
  return %result : tensor<4xf32>
}

// -----

// CHECK-LABEL: vm.func private @remainder_f64
func.func @remainder_f64(%lhs: tensor<4xf64>, %rhs: tensor<4xf64>) -> tensor<4xf64> {
  %result = arith.remf %lhs, %rhs : tensor<4xf64>
  return %result : tensor<4xf64>
}

// -----

// Affine quantisation uses numeric extrema to clamp NaNs before conversion.
// Scalar Wasm lowers these operations to fmaxf and fminf.
// CHECK-LABEL: vm.func private @maximum_number_f32
func.func @maximum_number_f32(%lhs: tensor<4xf32>, %rhs: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.maxnumf %lhs, %rhs : tensor<4xf32>
  return %result : tensor<4xf32>
}

// -----

// CHECK-LABEL: vm.func private @minimum_number_f32
func.func @minimum_number_f32(%lhs: tensor<4xf32>, %rhs: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.minnumf %lhs, %rhs : tensor<4xf32>
  return %result : tensor<4xf32>
}
