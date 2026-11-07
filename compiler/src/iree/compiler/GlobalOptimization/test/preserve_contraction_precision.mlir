// RUN: iree-opt --split-input-file --iree-global-opt-demote-contraction-inputs="type=f16 operation=matmul" --verify-diagnostics %s
// RUN: iree-opt --split-input-file --iree-global-opt-demote-contraction-inputs="type=bf16 operation=all" --verify-diagnostics %s
// RUN: iree-opt --split-input-file --iree-global-opt-demote-contraction-inputs="type=f16 operation=conv" %s | FileCheck %s
// RUN: iree-opt --split-input-file --iree-global-opt-demote-contraction-inputs="type=bf16 operation=none" %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(util.func(iree-global-opt-demote-contraction-inputs{type=f16 operation=matmul}))' --verify-diagnostics %s

// Protect a function whether demotion is scheduled on its module or itself.
// expected-error @+1 {{F32 contraction precision requirement conflicts with contraction input demotion}}
module attributes {util.preserve_f32_contraction_inputs} {
  // CHECK-LABEL: util.func public @preserve_f32
  util.func public @preserve_f32(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %c: tensor<2x4xf32>) -> tensor<2x4xf32> {
    // CHECK: linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<2x3xf32>, tensor<3x4xf32>)
    %0 = linalg.matmul ins(%a, %b : tensor<2x3xf32>, tensor<3x4xf32>) outs(%c : tensor<2x4xf32>) -> tensor<2x4xf32>
    util.return %0 : tensor<2x4xf32>
  }
}
