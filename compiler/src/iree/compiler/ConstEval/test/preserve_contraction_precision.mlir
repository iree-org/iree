// RUN: iree-opt --iree-consteval-jit-globals --iree-consteval-jit-debug %s 2>&1 | FileCheck %s

// Copy the obligation into the temporary module used for constant evaluation.
// CHECK: ::: COMPILING JIT
// CHECK-SAME: util.preserve_f32_contraction_inputs
// CHECK: util.global private @product = dense<6.000000e+00> : tensor<1x1xf32>
module attributes {util.preserve_f32_contraction_inputs} {
  util.global private @product : tensor<1x1xf32>
  util.initializer {
    %lhs = arith.constant dense<2.0> : tensor<1x1xf32>
    %rhs = arith.constant dense<3.0> : tensor<1x1xf32>
    %zero = arith.constant dense<0.0> : tensor<1x1xf32>
    %result = linalg.matmul ins(%lhs, %rhs : tensor<1x1xf32>, tensor<1x1xf32>) outs(%zero : tensor<1x1xf32>) -> tensor<1x1xf32>
    util.global.store %result, @product : tensor<1x1xf32>
    util.return
  }
  util.func public @get_product() -> tensor<1x1xf32> {
    %result = util.global.load @product : tensor<1x1xf32>
    util.return %result : tensor<1x1xf32>
  }
}
