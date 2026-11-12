// Batch matmul BxMxNxK = 64x64x64x64, i32.
// Written as a linalg.generic, so it reaches codegen in generic form at every
// optimization level. Compare with the named batch_matmul cases.

func.func @batch_matmul_generic_64x64x64x64_i32(%a: tensor<64x64x64xi32>, %b: tensor<64x64x64xi32>) -> tensor<64x64x64xi32> {
  %e = tensor.empty() : tensor<64x64x64xi32>
  %zero = arith.constant 0 : i32
  %fill = linalg.fill ins(%zero : i32) outs(%e : tensor<64x64x64xi32>) -> tensor<64x64x64xi32>
  %r = linalg.generic {
      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>,
                       affine_map<(b, m, n, k) -> (b, k, n)>,
                       affine_map<(b, m, n, k) -> (b, m, n)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<64x64x64xi32>, tensor<64x64x64xi32>) outs(%fill : tensor<64x64x64xi32>) {
    ^bb0(%x: i32, %y: i32, %acc: i32):
      %mul = arith.muli %x, %y : i32
      %add = arith.addi %acc, %mul : i32
      linalg.yield %add : i32
  } -> tensor<64x64x64xi32>
  return %r : tensor<64x64x64xi32>
}
