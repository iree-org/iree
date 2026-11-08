// Narrow integers sit in wider registers on some targets; ops that read the
// high bits must see the sign or zero extension their signedness implies. One
// generic keeps the truncated value in a register.

#map = affine_map<(d0, d1) -> (d0, d1)>

func.func @narrow_operands_after_trunci() {
  %wide = util.unfoldable_constant dense<[[-1, 255, 1], [-128, 127, 0]]> : tensor<2x3xi32>
  %rhs = util.unfoldable_constant dense<[[3, -3, 2], [-2, 5, -7]]> : tensor<2x3xi8>
  %init = tensor.empty() : tensor<2x3xi8>
  %r:6 = linalg.generic {
      indexing_maps = [#map, #map, #map, #map, #map, #map, #map, #map],
      iterator_types = ["parallel", "parallel"]}
      ins(%wide, %rhs : tensor<2x3xi32>, tensor<2x3xi8>)
      outs(%init, %init, %init, %init, %init, %init : tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>) {
  ^bb0(%w: i32, %b: i8, %o0: i8, %o1: i8, %o2: i8, %o3: i8, %o4: i8, %o5: i8):
    %a = arith.trunci %w : i32 to i8
    %slt = arith.cmpi slt, %a, %b : i8
    %ult = arith.cmpi ult, %a, %b : i8
    %slt8 = arith.extui %slt : i1 to i8
    %ult8 = arith.extui %ult : i1 to i8
    %max = arith.maxsi %a, %b : i8
    %min = arith.minui %a, %b : i8
    %div = arith.divsi %a, %b : i8
    %rem = arith.remsi %a, %b : i8
    linalg.yield %slt8, %ult8, %max, %min, %div, %rem : i8, i8, i8, i8, i8, i8
  } -> (tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>)
  check.expect_eq_const(%r#0, dense<[[1, 0, 1], [1, 0, 0]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  check.expect_eq_const(%r#1, dense<[[0, 0, 1], [1, 0, 1]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  check.expect_eq_const(%r#2, dense<[[3, -1, 2], [-2, 127, 0]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  check.expect_eq_const(%r#3, dense<[[3, -3, 1], [-128, 5, 0]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  check.expect_eq_const(%r#4, dense<[[0, 0, 0], [64, 25, 0]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  check.expect_eq_const(%r#5, dense<[[-1, -1, 1], [0, 2, 0]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  return
}
