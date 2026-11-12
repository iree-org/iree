// Batch matmul BxMxNxK = 12x384x384x64 (attention scores shape), f32.
// Written as a linalg.generic, so it reaches codegen in generic form at every
// optimization level. Compare with the named batch_matmul cases.

func.func @batch_matmul_generic_12x384x384x64_f32(%a: tensor<12x384x64xf32>, %b: tensor<12x64x384xf32>) -> tensor<12x384x384xf32> {
  %e = tensor.empty() : tensor<12x384x384xf32>
  %zero = arith.constant 0.0 : f32
  %fill = linalg.fill ins(%zero : f32) outs(%e : tensor<12x384x384xf32>) -> tensor<12x384x384xf32>
  %r = linalg.generic {
      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>,
                       affine_map<(b, m, n, k) -> (b, k, n)>,
                       affine_map<(b, m, n, k) -> (b, m, n)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<12x384x64xf32>, tensor<12x64x384xf32>) outs(%fill : tensor<12x384x384xf32>) {
    ^bb0(%x: f32, %y: f32, %acc: f32):
      %mul = arith.mulf %x, %y : f32
      %add = arith.addf %acc, %mul : f32
      linalg.yield %add : f32
  } -> tensor<12x384x384xf32>
  return %r : tensor<12x384x384xf32>
}
