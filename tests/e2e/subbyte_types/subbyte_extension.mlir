// Sub-byte values sign-extended into a wider narrow type; every buffer here is
// whole 32-bit words.

func.func @extend_i4_to_i8() {
  %source = util.unfoldable_constant dense<[[-6, 3, -1, 7], [-8, 0, 5, -2]]> : tensor<2x4xi4>
  %barrier = util.optimization_barrier %source : tensor<2x4xi4>
  %wide = stablehlo.convert %barrier : (tensor<2x4xi4>) -> tensor<2x4xi8>
  check.expect_eq_const(%wide, dense<[[-6, 3, -1, 7], [-8, 0, 5, -2]]> : tensor<2x4xi8>) : tensor<2x4xi8>
  return
}

func.func @extend_i4_to_i16() {
  %source = util.unfoldable_constant dense<[[-6, 3, -1, 7], [-8, 0, 5, -2]]> : tensor<2x4xi4>
  %barrier = util.optimization_barrier %source : tensor<2x4xi4>
  %wide = stablehlo.convert %barrier : (tensor<2x4xi4>) -> tensor<2x4xi16>
  check.expect_eq_const(%wide, dense<[[-6, 3, -1, 7], [-8, 0, 5, -2]]> : tensor<2x4xi16>) : tensor<2x4xi16>
  return
}

// The extended value meets a signed consumer in the same dispatch.
func.func @extend_i4_to_i8_then_maximum() {
  %source = util.unfoldable_constant dense<[[-6, 3, -1, 7], [-8, 0, 5, -2]]> : tensor<2x4xi4>
  %zeros = util.unfoldable_constant dense<0> : tensor<2x4xi8>
  %barrier = util.optimization_barrier %source : tensor<2x4xi4>
  %wide = stablehlo.convert %barrier : (tensor<2x4xi4>) -> tensor<2x4xi8>
  %max = stablehlo.maximum %wide, %zeros : tensor<2x4xi8>
  check.expect_eq_const(%max, dense<[[0, 3, 0, 7], [0, 0, 5, 0]]> : tensor<2x4xi8>) : tensor<2x4xi8>
  return
}
