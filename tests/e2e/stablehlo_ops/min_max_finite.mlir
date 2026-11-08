// maxnumf and minnumf on finite values. NaN and signed-zero handling are
// outside this case.

func.func @maxnumf_minnumf_finite() {
  %lhs = util.unfoldable_constant dense<[[1.5, -2.0, 3.25], [-4.5, 0.5, 7.0]]> : tensor<2x3xf32>
  %rhs = util.unfoldable_constant dense<[[2.5, -3.0, 1.0], [-1.5, 0.25, 9.0]]> : tensor<2x3xf32>
  %init = tensor.empty() : tensor<2x3xf32>
  %max, %min = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%lhs, %rhs : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init, %init : tensor<2x3xf32>, tensor<2x3xf32>) {
  ^bb0(%a: f32, %b: f32, %o0: f32, %o1: f32):
    %mx = arith.maxnumf %a, %b : f32
    %mn = arith.minnumf %a, %b : f32
    linalg.yield %mx, %mn : f32, f32
  } -> (tensor<2x3xf32>, tensor<2x3xf32>)
  check.expect_eq_const(%max, dense<[[2.5, -2.0, 3.25], [-1.5, 0.5, 9.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  check.expect_eq_const(%min, dense<[[1.5, -3.0, 1.0], [-4.5, 0.25, 7.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  return
}
