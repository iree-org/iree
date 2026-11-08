// RUN: iree-compile --compile-to=global-optimization \
// RUN:   --iree-global-opt-demote-contraction-inputs-type=bf16 \
// RUN:   --iree-global-opt-demote-contraction-inputs-operations=matmul %s \
// RUN:   | FileCheck %s

func.func @matmul(%lhs : tensor<3x5xf32>, %rhs : tensor<5x7xf32>, %acc : tensor<3x7xf32>) -> tensor<3x7xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<3x5xf32>, tensor<5x7xf32>)
      outs(%acc : tensor<3x7xf32>) -> tensor<3x7xf32>
  return %0 : tensor<3x7xf32>
}

func.func @conv(%input : tensor<2x9x8x3xf32>, %filter : tensor<4x2x3x5xf32>, %acc : tensor<2x6x7x5xf32>) -> tensor<2x6x7x5xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<2x9x8x3xf32>, tensor<4x2x3x5xf32>)
      outs(%acc : tensor<2x6x7x5xf32>) -> tensor<2x6x7x5xf32>
  return %0 : tensor<2x6x7x5xf32>
}

// CHECK-LABEL: util.func public @matmul(
//       CHECK:   arith.truncf %{{.+}} : f32 to bf16
//       CHECK:   linalg.matmul ins(%{{.+}}, %{{.+}} : tensor<3x5xbf16>, tensor<5x7xbf16>) outs(%{{.+}} : tensor<3x7xf32>)

// CHECK-LABEL: util.func public @conv(
//   CHECK-NOT:   bf16
//       CHECK:   ins(%{{.+}}, %{{.+}} : tensor<2x9x8x3xf32>, tensor<4x2x3x5xf32>)
//   CHECK-NOT:   bf16
//       CHECK:   util.return
