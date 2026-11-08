// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-linalg-ext-decompose-aggregated-ops{filter-ops=iree_linalg_ext.quantize_affine}))" --verify-diagnostics %s

// A positive-only format without zero cannot represent the rounding and
// conversion guard. The required decomposition must fail without crashing.
func.func @unsupported_compute_format(%x: tensor<2xf8E8M0FNU>, %scale: tensor<f8E8M0FNU>, %init: tensor<2xi8>) -> tensor<2xi8> {
  // expected-error @+1 {{Could not decompose iree_linalg_ext.quantize_affine}}
  %r = iree_linalg_ext.quantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], quant_min = 0, quant_max = 127, inverse_scale>
    ins(%x, %scale : tensor<2xf8E8M0FNU>, tensor<f8E8M0FNU>) outs(%init : tensor<2xi8>) -> tensor<2xi8>
  return %r : tensor<2xi8>
}
