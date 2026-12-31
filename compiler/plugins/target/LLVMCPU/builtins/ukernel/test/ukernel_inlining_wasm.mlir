// RUN: rm -rf %t && mkdir -p %t

// RUN: iree-compile --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=wasm32-unknown-unknown \
// RUN:   --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+simd128 \
// RUN:   --iree-opt-level=O3 --iree-opt-data-tiling --iree-llvmcpu-enable-ukernels=all \
// RUN:   --iree-llvmcpu-link-static --iree-llvmcpu-static-library-output-path=%t/wasm32.o \
// RUN:   --iree-hal-dump-executable-intermediates-to=%t/wasm32 %s -o /dev/null
// RUN: cat %t/wasm32/*.linked.ll | FileCheck %s --check-prefix=WASM-LINKED
// RUN: cat %t/wasm32/*.optimized.ll | FileCheck %s --check-prefix=OPT
// RUN: iree-compile --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=wasm64-unknown-unknown \
// RUN:   --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+simd128 \
// RUN:   --iree-opt-level=O3 --iree-opt-data-tiling --iree-llvmcpu-enable-ukernels=all \
// RUN:   --iree-llvmcpu-link-static --iree-llvmcpu-static-library-output-path=%t/wasm64.o \
// RUN:   --iree-hal-dump-executable-intermediates-to=%t/wasm64 %s -o /dev/null
// RUN: cat %t/wasm64/*.linked.ll | FileCheck %s --check-prefix=WASM-LINKED
// RUN: cat %t/wasm64/*.optimized.ll | FileCheck %s --check-prefix=OPT

// OPT: define {{.*}}_dispatch_0
// OPT-NOT: call {{.*}}@iree_uk_

// WASM-LINKED-DAG: define {{.*}}@iree_uk_mmt4d(
// WASM-LINKED-DAG: define {{.*}}@iree_uk_pack(
// WASM-LINKED-DAG: define {{.*}}@iree_uk_unpack(

func.func @matmul(%a: tensor<128x128xi8>, %b: tensor<128x128xi8>)
    -> tensor<128x128xi32> {
  %c0 = arith.constant 0 : i32
  %init = tensor.empty() : tensor<128x128xi32>
  %fill = linalg.fill ins(%c0 : i32) outs(%init : tensor<128x128xi32>)
      -> tensor<128x128xi32>
  %result = linalg.matmul ins(%a, %b : tensor<128x128xi8>, tensor<128x128xi8>)
      outs(%fill : tensor<128x128xi32>) -> tensor<128x128xi32>
  return %result : tensor<128x128xi32>
}

func.func @matmul_f32(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %init = tensor.empty() : tensor<16x16xf32>
  %fill = linalg.fill ins(%c0 : f32) outs(%init : tensor<16x16xf32>)
      -> tensor<16x16xf32>
  %result = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%fill : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %result : tensor<16x16xf32>
}
