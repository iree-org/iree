// RUN: iree-compile --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=riscv64-unknown-elf \
// RUN:   --iree-llvmcpu-target-cpu-features=+m,+a,+f,+d,+c,+v,+zvl256b \
// RUN:   --iree-llvmcpu-enable-ukernels=none --iree-opt-data-tiling \
// RUN:   --iree-llvmcpu-enable-scalable-vectorization \
// RUN:   --iree-experimental-vscale-value=4 --iree-llvmcpu-vscale-range=4,4 \
// RUN:   --iree-hal-dump-executable-intermediates-to=- %s -o /dev/null \
// RUN:   | FileCheck %s

// A data-tiled i8 x i8 -> i32 matmul on RVV extends each LHS element as a
// scalar, so LLVM selects `vsext.vf2` (i8 -> i16) and one `vwmacc.vx`
// (widening multiply-accumulate into i32) per row of the 7-row tile, instead
// of `vsext.vf4` (i8 -> i32) and `vmacc.vv`.

// CHECK-LABEL: {{^}}matmul_i8_dispatch_0_matmul_32x64x16_i8xi8xi32:
// CHECK-NOT:     vsext.vf4
// CHECK-COUNT-7: vwmacc.vx
// CHECK-NOT:     vsext.vf4
// CHECK:       {{^}}.Lfunc_end0:

func.func @matmul_i8(%lhs: tensor<32x16xi8>, %rhs: tensor<16x64xi8>) -> tensor<32x64xi32> {
  %c0 = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<32x64xi32>
  %fill = linalg.fill ins(%c0 : i32) outs(%empty : tensor<32x64xi32>) -> tensor<32x64xi32>
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<32x16xi8>, tensor<16x64xi8>) outs(%fill : tensor<32x64xi32>) -> tensor<32x64xi32>
  return %0 : tensor<32x64xi32>
}
