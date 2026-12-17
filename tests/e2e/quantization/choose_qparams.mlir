// The expected values come from the PT2E `quantized_decomposed` ops in PyTorch
// and from torchao's `choose_qparams_affine`.

// choose_qparams.tensor, per row.
func.func @asymmetric() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<4xf32>
  %zi = tensor.empty() : tensor<4xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = asymmetric, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>, tensor<4xi32>
  check.expect_almost_eq_const(%r#0, dense<[1.9607844e-02, 1.5686274e-03, 1.5686275e-02, 9.9999997e-06]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  check.expect_eq_const(%r#1, dense<[-52, -128, 127, -128]> : tensor<4xi32>) : tensor<4xi32>
  return
}

// choose_qparams_per_token_asymmetric, which uses the f32 machine epsilon. The
// zero point of the all-zero row comes from the upper bound.
func.func @asymmetric_min_error() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<4xf32>
  %zi = tensor.empty() : tensor<4xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = asymmetric_min_error, quant_min = -128, quant_max = 127, eps = 1.1920928955078125e-07>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>, tensor<4xi32>
  check.expect_almost_eq_const(%r#0, dense<[1.9607844e-02, 1.5686274e-03, 1.5686275e-02, 1.1920929e-07]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  check.expect_eq_const(%r#1, dense<[-52, -128, 127, 127]> : tensor<4xi32>) : tensor<4xi32>
  return
}

// choose_qparams_symmetric.tensor, per row.
func.func @symmetric() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<4xf32>
  %zi = tensor.empty() : tensor<4xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = symmetric, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>, tensor<4xi32>
  check.expect_almost_eq_const(%r#0, dense<[2.7450981e-02, 3.1372549e-03, 3.1372551e-02, 9.9999997e-06]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  check.expect_eq_const(%r#1, dense<[0, 0, 0, 0]> : tensor<4xi32>) : tensor<4xi32>
  return
}

// choose_qparams_per_token, without a zero point.
func.func @symmetric_qmax() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<4xf32>
  %r = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = symmetric_qmax, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<4x4xf32>) outs(%si : tensor<4xf32>) -> tensor<4xf32>
  check.expect_almost_eq_const(%r, dense<[2.7559055e-02, 3.1496063e-03, 3.1496063e-02, 7.8740158e-08]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  return
}

// choose_qparams.tensor over the whole tensor: min = -4.0, max = 3.5.
func.func @asymmetric_per_tensor() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<f32>
  %zi = tensor.empty() : tensor<i32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>],
       mapping = asymmetric, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<f32>, tensor<i32>) -> tensor<f32>, tensor<i32>
  check.expect_almost_eq_const(%r#0, dense<2.9411765e-02> : tensor<f32>, atol 0.0, rtol 1.0e-6) : tensor<f32>
  check.expect_eq_const(%r#1, dense<8> : tensor<i32>) : tensor<i32>
  return
}

// choose_qparams_symmetric.tensor over the whole tensor.
func.func @symmetric_per_tensor() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<f32>
  %zi = tensor.empty() : tensor<i32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>],
       mapping = symmetric, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<f32>, tensor<i32>) -> tensor<f32>, tensor<i32>
  check.expect_almost_eq_const(%r#0, dense<3.1372551e-02> : tensor<f32>, atol 0.0, rtol 1.0e-6) : tensor<f32>
  check.expect_eq_const(%r#1, dense<0> : tensor<i32>) : tensor<i32>
  return
}

// choose_qparams_per_token_asymmetric on a rank-3 input, with one token per
// pair of leading indices.
func.func @asymmetric_min_error_per_token_rank3() {
  %x = util.unfoldable_constant dense<[[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4]], [[-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]]> : tensor<2x2x4xf32>
  %si = tensor.empty() : tensor<2x2xf32>
  %zi = tensor.empty() : tensor<2x2xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>],
       mapping = asymmetric_min_error, quant_min = -128, quant_max = 127, eps = 1.1920928955078125e-07>
      ins(%x : tensor<2x2x4xf32>) outs(%si, %zi : tensor<2x2xf32>, tensor<2x2xi32>) -> tensor<2x2xf32>, tensor<2x2xi32>
  check.expect_almost_eq_const(%r#0, dense<[[1.9607844e-02, 1.5686274e-03], [1.5686275e-02, 1.1920929e-07]]> : tensor<2x2xf32>, atol 0.0, rtol 1.0e-6) : tensor<2x2xf32>
  check.expect_eq_const(%r#1, dense<[[-52, -128], [127, 127]]> : tensor<2x2xi32>) : tensor<2x2xi32>
  return
}

// choose_qparams_per_token with a dynamic number of tokens.
func.func @symmetric_qmax_dynamic() {
  %x = flow.tensor.dynamic_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32> -> tensor<?x4xf32>
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %x, %c0 : tensor<?x4xf32>
  %si = tensor.empty(%d0) : tensor<?xf32>
  %r = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = symmetric_qmax, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<?x4xf32>) outs(%si : tensor<?xf32>) -> tensor<?xf32>
  %s = tensor.cast %r : tensor<?xf32> to tensor<4xf32>
  check.expect_almost_eq_const(%s, dense<[2.7559055e-02, 3.1496063e-03, 3.1496063e-02, 7.8740158e-08]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  return
}

// choose_qparams.tensor with a dynamic reduced dimension.
func.func @asymmetric_per_tensor_dynamic() {
  %x = flow.tensor.dynamic_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32> -> tensor<?x?xf32>
  %si = tensor.empty() : tensor<f32>
  %zi = tensor.empty() : tensor<i32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> ()>],
       mapping = asymmetric, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<?x?xf32>) outs(%si, %zi : tensor<f32>, tensor<i32>) -> tensor<f32>, tensor<i32>
  check.expect_almost_eq_const(%r#0, dense<2.9411765e-02> : tensor<f32>, atol 0.0, rtol 1.0e-6) : tensor<f32>
  check.expect_eq_const(%r#1, dense<8> : tensor<i32>) : tensor<i32>
  return
}

// choose_qparams_per_token_asymmetric on f16, which PT2E computes in f16, so
// the scales match the f32 ones to f16 precision. The clamp of the zero point
// must not become an `fmaxf`/`fminf` libcall on CPUs without native f16.
func.func @asymmetric_min_error_f16() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5]]> : tensor<3x4xf16>
  %si = tensor.empty() : tensor<3xf32>
  %zi = tensor.empty() : tensor<3xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = asymmetric_min_error, quant_min = -128, quant_max = 127, eps = 1.1920928955078125e-07>
      ins(%x : tensor<3x4xf16>) outs(%si, %zi : tensor<3xf32>, tensor<3xi32>) -> tensor<3xf32>, tensor<3xi32>
  check.expect_almost_eq_const(%r#0, dense<[1.9607844e-02, 1.5686274e-03, 1.5686275e-02]> : tensor<3xf32>, atol 0.0, rtol 1.0e-3) : tensor<3xf32>
  check.expect_eq_const(%r#1, dense<[-52, -128, 127]> : tensor<3xi32>) : tensor<3xi32>
  return
}

// torchao SYMMETRIC_NO_CLIPPING_ERR per row: the larger of min_neg / -128 and
// max_pos / 127, at least eps.
func.func @symmetric_no_clipping_err_per_row() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<4xf32>
  %zi = tensor.empty() : tensor<4xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = symmetric_no_clipping_err, quant_min = -128, quant_max = 127, eps = 1.0e-05>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>, tensor<4xi32>
  check.expect_almost_eq_const(%r#0, dense<[2.7559055e-02, 3.1496063e-03, 3.125e-02, 1.0e-05]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  check.expect_eq_const(%r#1, dense<0> : tensor<4xi32>) : tensor<4xi32>
  return
}

// symmetric_no_clipping_err with uint8 bounds: min_neg / 0 is never larger, so
// each scale is max_pos / 255, at least eps, and the zero point is 128.
func.func @symmetric_no_clipping_err_unsigned() {
  %x = util.unfoldable_constant dense<[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4], [-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %si = tensor.empty() : tensor<4xf32>
  %zi = tensor.empty() : tensor<4xi32>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>],
       mapping = symmetric_no_clipping_err, quant_min = 0, quant_max = 255, eps = 1.0e-05,
       zp_unsigned>
      ins(%x : tensor<4x4xf32>) outs(%si, %zi : tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>, tensor<4xi32>
  check.expect_almost_eq_const(%r#0, dense<[1.3725490e-02, 1.5686274e-03, 1.0e-05, 1.0e-05]> : tensor<4xf32>, atol 0.0, rtol 1.0e-6) : tensor<4xf32>
  check.expect_eq_const(%r#1, dense<128> : tensor<4xi32>) : tensor<4xi32>
  return
}

// torchao ASYMMETRIC with a block size of [1, 4] on a 2x8 input, which splits
// each row into two groups. The all-zero group takes torchao's default eps, the
// smallest normal f32.
func.func @torchao_asymmetric_per_group() {
  %x = util.unfoldable_constant dense<[[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4]], [[-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]]> : tensor<2x2x4xf32>
  %si = tensor.empty() : tensor<2x2xf32>
  %zi = tensor.empty() : tensor<2x2xi8>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>],
       mapping = asymmetric, quant_min = -128, quant_max = 127, eps = 1.1754943508222875e-38>
      ins(%x : tensor<2x2x4xf32>) outs(%si, %zi : tensor<2x2xf32>, tensor<2x2xi8>) -> tensor<2x2xf32>, tensor<2x2xi8>
  check.expect_almost_eq_const(%r#0, dense<[[1.9607844e-02, 1.5686274e-03], [1.5686275e-02, 1.1754944e-38]]> : tensor<2x2xf32>, atol 0.0, rtol 1.0e-6) : tensor<2x2xf32>
  check.expect_eq_const(%r#1, dense<[[-52, -128], [127, -128]]> : tensor<2x2xi8>) : tensor<2x2xi8>
  return
}

// torchao SYMMETRIC with a block size of [1, 4] and the default eps: each scale
// is max(-min_neg, max_pos) / 127.5 and the zero point is 0.
func.func @torchao_symmetric_per_group() {
  %x = util.unfoldable_constant dense<[[[-1.5, 0.25, 2.0, 3.5], [0.1, 0.2, 0.3, 0.4]], [[-4.0, -2.0, -1.0, -0.5], [0.0, 0.0, 0.0, 0.0]]]> : tensor<2x2x4xf32>
  %si = tensor.empty() : tensor<2x2xf32>
  %zi = tensor.empty() : tensor<2x2xi8>
  %r:2 = iree_linalg_ext.choose_qparams_affine
      <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>,
                        affine_map<(d0, d1, d2) -> (d0, d1)>],
       mapping = symmetric, quant_min = -128, quant_max = 127, eps = 1.1754943508222875e-38>
      ins(%x : tensor<2x2x4xf32>) outs(%si, %zi : tensor<2x2xf32>, tensor<2x2xi8>) -> tensor<2x2xf32>, tensor<2x2xi8>
  check.expect_almost_eq_const(%r#0, dense<[[2.7450981e-02, 3.1372549e-03], [3.1372551e-02, 1.1754944e-38]]> : tensor<2x2xf32>, atol 0.0, rtol 1.0e-6) : tensor<2x2xf32>
  check.expect_eq_const(%r#1, dense<0> : tensor<2x2xi8>) : tensor<2x2xi8>
  return
}
