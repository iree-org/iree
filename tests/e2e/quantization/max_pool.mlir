// Max pooling of dequantized values runs on the quantized values when the
// integer rewrite is enabled. Inputs stay unfoldable so these checks execute
// the compiled pooling.

// Unsigned storage: 200, 255 and 128 are stored as -56, -1 and -128, so a
// signed max would pick the wrong maxima. The -inf padding never wins.
func.func @padded_unsigned_max_pool() {
  %q = util.unfoldable_constant dense<[[[10, -56, 30, 40], [50, 60, 70, 80], [90, 100, 110, -1], [0, 5, 120, -126]], [[1, 2, 3, 4], [5, 6, 7, -128], [9, 10, 11, 12], [13, 14, 15, 16]]]> : tensor<2x4x4xi8>
  %scale = arith.constant 0.5 : f32
  %ninf = arith.constant 0xFF800000 : f32
  %init = tensor.empty() : tensor<2x4x4xf32>
  %dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(c, h, w) -> (c, h, w)>,
                        affine_map<(c, h, w) -> ()>,
                        affine_map<(c, h, w) -> (c, h, w)>],
       quant_min = 0, quant_max = 255, input_unsigned>
      ins(%q, %scale : tensor<2x4x4xi8>, f32)
      outs(%init : tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
  %padded = tensor.pad %dq low[0, 1, 1] high[0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %ninf : f32
  } : tensor<2x4x4xf32> to tensor<2x6x6xf32>
  %window = tensor.empty() : tensor<3x3xf32>
  %empty = tensor.empty() : tensor<2x2x2xf32>
  %fill = linalg.fill ins(%ninf : f32) outs(%empty : tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
  %pool = linalg.generic {
      indexing_maps = [affine_map<(c, h, w, kh, kw) -> (c, h * 2 + kh, w * 2 + kw)>,
                       affine_map<(c, h, w, kh, kw) -> (kh, kw)>,
                       affine_map<(c, h, w, kh, kw) -> (c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%padded, %window : tensor<2x6x6xf32>, tensor<3x3xf32>)
      outs(%fill : tensor<2x2x2xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<2x2x2xf32>
  check.expect_eq_const(%pool, dense<[[[100.0, 100.0], [50.0, 127.5]], [[3.0, 64.0], [7.0, 64.0]]]> : tensor<2x2x2xf32>) : tensor<2x2x2xf32>
  return
}

// Signed storage with a per-channel scale and zero point. The second channel
// stores only negative values, so its maxima are the stored values closest to
// zero, and a pad above the storage minimum would win in its padded windows.
// The pad amounts differ on each side.
func.func @per_channel_signed_max_pool() {
  %q = util.unfoldable_constant dense<[[[-100, 20, -3], [4, -128, 60], [7, 8, 127]], [[-1, -2, -3], [-4, -5, -6], [-7, -8, -9]]]> : tensor<2x3x3xi8>
  %zp = util.unfoldable_constant dense<[1, -2]> : tensor<2xi8>
  %scale = arith.constant dense<[0.5, 0.25]> : tensor<2xf32>
  %lowest = arith.constant -3.40282347E+38 : f32
  %init = tensor.empty() : tensor<2x3x3xf32>
  %dq = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(c, h, w) -> (c, h, w)>,
                        affine_map<(c, h, w) -> (c)>,
                        affine_map<(c, h, w) -> (c)>,
                        affine_map<(c, h, w) -> (c, h, w)>]>
      ins(%q, %scale, %zp : tensor<2x3x3xi8>, tensor<2xf32>, tensor<2xi8>)
      outs(%init : tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  %padded = tensor.pad %dq low[0, 1, 0] high[0, 0, 1] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %lowest : f32
  } : tensor<2x3x3xf32> to tensor<2x4x4xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %empty = tensor.empty() : tensor<2x3x3xf32>
  %fill = linalg.fill ins(%lowest : f32) outs(%empty : tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  %pool = linalg.generic {
      indexing_maps = [affine_map<(c, h, w, kh, kw) -> (c, h + kh, w + kw)>,
                       affine_map<(c, h, w, kh, kw) -> (kh, kw)>,
                       affine_map<(c, h, w, kh, kw) -> (c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%padded, %window : tensor<2x4x4xf32>, tensor<2x2xf32>)
      outs(%fill : tensor<2x3x3xf32>) {
  ^bb0(%in: f32, %w: f32, %acc: f32):
    %max = arith.maximumf %acc, %in : f32
    linalg.yield %max : f32
  } -> tensor<2x3x3xf32>
  check.expect_eq_const(%pool, dense<[[[9.5, 9.5, -2.0], [9.5, 29.5, 29.5], [3.5, 63.0, 63.0]], [[0.25, 0.0, -0.25], [0.25, 0.0, -0.25], [-0.5, -0.75, -1.0]]]> : tensor<2x3x3xf32>) : tensor<2x3x3xf32>
  return
}
