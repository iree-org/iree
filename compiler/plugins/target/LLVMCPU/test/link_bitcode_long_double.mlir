// The embedded musl library carries no long-double ABI flag, so user bitcode
// compiled for x86-64 `long double` links next to it.
// RUN: iree-compile --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-triple=x86_64-unknown-linux-gnu --iree-link-bitcode=%S/link_bitcode_x87_helper.bc %s -o /dev/null
// Two user libraries with different long-double ABIs still conflict.
// RUN: not iree-compile --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-triple=x86_64-unknown-linux-gnu --iree-link-bitcode=%S/link_bitcode_x87_helper.bc,%S/link_bitcode_fp128_helper.bc %s -o /dev/null 2>&1 | FileCheck %s

// CHECK: failed to link
func.func @add(%lhs: tensor<4x3xf32>, %rhs: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %sum = arith.addf %lhs, %rhs : tensor<4x3xf32>
  return %sum : tensor<4x3xf32>
}
