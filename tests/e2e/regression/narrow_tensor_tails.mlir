// Six-byte tensors end inside a 32-bit word; targets without 8-bit storage
// access that word whole.

func.func @tail_i8_six_bytes() {
  %lhs = util.unfoldable_constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi8>
  %rhs = util.unfoldable_constant dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi8>
  %sum = arith.addi %lhs, %rhs : tensor<2x3xi8>
  check.expect_eq_const(%sum, dense<[[11, 22, 33], [44, 55, 66]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  return
}

func.func @tail_i4_six_bytes() {
  %lhs = util.unfoldable_constant dense<[[1, -2, 3, -4], [5, -6, 7, -8], [0, 2, -3, 4]]> : tensor<3x4xi4>
  %rhs = util.unfoldable_constant dense<[[2, 3, -1, 1], [1, 2, -1, 7], [6, -5, 4, -4]]> : tensor<3x4xi4>
  %sum = arith.addi %lhs, %rhs : tensor<3x4xi4>
  %barrier = util.optimization_barrier %sum : tensor<3x4xi4>
  %wide = arith.extsi %barrier : tensor<3x4xi4> to tensor<3x4xi8>
  check.expect_eq_const(%wide, dense<[[3, 1, 2, -3], [6, -4, 6, -1], [6, -3, 1, 0]]> : tensor<3x4xi8>) : tensor<3x4xi8>
  return
}

// The second tensor is written after the first and both stay live; a write
// past either tensor's own word would show in the other.
func.func @adjacent_binding_padding() {
  %lhs = util.unfoldable_constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi8>
  %rhs = util.unfoldable_constant dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi8>
  %sum = arith.addi %lhs, %rhs : tensor<2x3xi8>
  %first = util.optimization_barrier %sum : tensor<2x3xi8>
  %second = arith.subi %first, %lhs : tensor<2x3xi8>
  check.expect_eq_const(%first, dense<[[11, 22, 33], [44, 55, 66]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  check.expect_eq_const(%second, dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  return
}

// Two 6-byte dispatch results concatenated: each keeps its own words, so the
// second does not start at byte 6 of the first's word.
func.func @emplace_narrow_concat_six_bytes() {
  %lhs = util.unfoldable_constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi8>
  %rhs = util.unfoldable_constant dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi8>
  %sum = arith.addi %lhs, %rhs : tensor<2x3xi8>
  %difference = arith.subi %rhs, %lhs : tensor<2x3xi8>
  %concat = tensor.concat dim(0) %sum, %difference : (tensor<2x3xi8>, tensor<2x3xi8>) -> tensor<4x3xi8>
  check.expect_eq_const(%concat, dense<[[11, 22, 33], [44, 55, 66], [9, 18, 27], [36, 45, 54]]> : tensor<4x3xi8>) : tensor<4x3xi8>
  return
}

// A dispatch result followed by zeros: the zero fill at byte 6 patches the word
// holding the result's last bytes, so it runs after the result is written.
func.func @concat_dispatch_and_zero_fill() {
  %lhs = util.unfoldable_constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi8>
  %rhs = util.unfoldable_constant dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi8>
  %sum = arith.addi %lhs, %rhs : tensor<2x3xi8>
  %zeros = arith.constant dense<0> : tensor<2x3xi8>
  %concat = tensor.concat dim(0) %sum, %zeros : (tensor<2x3xi8>, tensor<2x3xi8>) -> tensor<4x3xi8>
  check.expect_eq_const(%concat, dense<[[11, 22, 33], [44, 55, 66], [0, 0, 0], [0, 0, 0]]> : tensor<4x3xi8>) : tensor<4x3xi8>
  return
}
