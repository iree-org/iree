// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu --iree-llvmcpu-target-cpu-features=+sme --iree-llvmcpu-enable-scalable-vectorization --iree-opt-generalize-matmul=false --compile-to=executable-targets | FileCheck %s
// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu --iree-llvmcpu-target-cpu-features=+sve,+sme --iree-llvmcpu-enable-scalable-vectorization --iree-opt-generalize-matmul=false --compile-to=executable-targets | FileCheck %s
// RUN: iree-compile %s --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu --iree-llvmcpu-target-cpu-features=+sme --iree-llvmcpu-enable-scalable-vectorization --iree-opt-generalize-matmul=false --iree-llvmcpu-vscale-range=4,4 --compile-to=executable-targets | FileCheck %s --check-prefixes=CHECK,EXPLICIT

// EXPLICIT: vscale_range = [4, 4]
// CHECK-LABEL: llvm.func @main_dispatch_0_matmul_
// CHECK-SAME: arm_locally_streaming
// CHECK-SAME: arm_new_za
// CHECK: llvm.alloca
// CHECK: llvm.return
func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>,
                %bias: tensor<2xf32>) -> tensor<2x2xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x2xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x2xf32>) -> tensor<2x2xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<2x2xf32>, tensor<2x2xf32>)
                      outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(m,n)->(m,n)>, affine_map<(m,n)->(n)>,
                     affine_map<(m,n)->(m,n)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%mm, %bias : tensor<2x2xf32>, tensor<2xf32>)
    outs(%empty : tensor<2x2xf32>) {
    ^bb0(%v: f32, %bias_v: f32, %unused: f32):
      %sum = arith.addf %v, %bias_v : f32
      linalg.yield %sum : f32
    } -> tensor<2x2xf32>
  return %out : tensor<2x2xf32>
}
