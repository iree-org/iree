// Checks retain the dynamic extents of an scf.if result through lowering;
// the two branches yield different extents.

func.func private @select(%cond: i1) -> tensor<?x?xf32> {
  %a = util.unfoldable_constant dense<[[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0, 15.0]]> : tensor<3x5xf32>
  %b = util.unfoldable_constant dense<[[-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, -7.0, -8.0]]> : tensor<2x4xf32>
  %result = scf.if %cond -> tensor<?x?xf32> {
    %dynamic_a = tensor.cast %a : tensor<3x5xf32> to tensor<?x?xf32>
    %doubled = arith.addf %dynamic_a, %dynamic_a : tensor<?x?xf32>
    scf.yield %doubled : tensor<?x?xf32>
  } else {
    %dynamic_b = tensor.cast %b : tensor<2x4xf32> to tensor<?x?xf32>
    scf.yield %dynamic_b : tensor<?x?xf32>
  }
  return %result : tensor<?x?xf32>
}

func.func @dynamic_if_then() {
  %cond = util.unfoldable_constant true
  %result = call @select(%cond) : (i1) -> tensor<?x?xf32>
  %expected = arith.constant dense<[[2.0, 4.0, 6.0, 8.0, 10.0], [12.0, 14.0, 16.0, 18.0, 20.0], [22.0, 24.0, 26.0, 28.0, 30.0]]> : tensor<3x5xf32>
  %dynamic_expected = tensor.cast %expected : tensor<3x5xf32> to tensor<?x?xf32>
  check.expect_eq(%result, %dynamic_expected) : tensor<?x?xf32>
  return
}

func.func @dynamic_if_else() {
  %cond = util.unfoldable_constant false
  %result = call @select(%cond) : (i1) -> tensor<?x?xf32>
  %expected = arith.constant dense<[[-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, -7.0, -8.0]]> : tensor<2x4xf32>
  %dynamic_expected = tensor.cast %expected : tensor<2x4xf32> to tensor<?x?xf32>
  check.expect_almost_eq(%result, %dynamic_expected, atol 1.0e-6, rtol 0.0) : tensor<?x?xf32>
  return
}
