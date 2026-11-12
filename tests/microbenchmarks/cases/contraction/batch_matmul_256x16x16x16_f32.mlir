// Batch matmul with many small matrices, BxMxNxK = 256x16x16x16, f32.

func.func @batch_matmul_256x16x16x16_f32(%a: tensor<256x16x16xf32>, %b: tensor<256x16x16xf32>) -> tensor<256x16x16xf32> {
  %e = tensor.empty() : tensor<256x16x16xf32>
  %zero = arith.constant 0.0 : f32
  %fill = linalg.fill ins(%zero : f32) outs(%e : tensor<256x16x16xf32>) -> tensor<256x16x16xf32>
  %r = linalg.batch_matmul ins(%a, %b : tensor<256x16x16xf32>, tensor<256x16x16xf32>) outs(%fill : tensor<256x16x16xf32>) -> tensor<256x16x16xf32>
  return %r : tensor<256x16x16xf32>
}
