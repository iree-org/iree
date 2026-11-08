func.func @sort1D() {
  %input = util.unfoldable_constant dense<[3, 2, 1, 4]> : tensor<4xi32>

  %sort = "stablehlo.sort"(%input) ( {
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %compare = "stablehlo.compare"(%arg1, %arg2) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%compare) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = false} : (tensor<4xi32>) -> tensor<4xi32>

  check.expect_eq_const(%sort, dense<[1, 2, 3, 4]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @sort2D() {
  %input = util.unfoldable_constant dense<[[1, 2, 3, 4],
                                           [4, 3, 2, 1]]> : tensor<2x4xi32>

  %sort = "stablehlo.sort"(%input) ( {
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %compare = "stablehlo.compare"(%arg1, %arg2) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%compare) : (tensor<i1>) -> ()
  }) {dimension = 1 : i64, is_stable = false} : (tensor<2x4xi32>) -> tensor<2x4xi32>

  check.expect_eq_const(%sort, dense<[[1, 2, 3, 4], [1, 2, 3, 4]]> : tensor<2x4xi32>) : tensor<2x4xi32>
  return
}

func.func @sort3D() {
  %input = util.unfoldable_constant dense<[[[1, 2, 3, 4],
                                            [4, 3, 2, 1]]]> : tensor<1x2x4xi32>

  %sort = "stablehlo.sort"(%input) ( {
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %compare = "stablehlo.compare"(%arg1, %arg2) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%compare) : (tensor<i1>) -> ()
  }) {dimension = 2 : i64, is_stable = false} : (tensor<1x2x4xi32>) -> tensor<1x2x4xi32>

  check.expect_eq_const(%sort, dense<[[[1, 2, 3, 4], [1, 2, 3, 4]]]> : tensor<1x2x4xi32>) : tensor<1x2x4xi32>
  return
}

func.func @sort_to_decreasing_seq() {
  %input = util.unfoldable_constant dense<[3, 2, 1, 4]> : tensor<4xi32>

  %sort = "stablehlo.sort"(%input) ( {
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %compare = "stablehlo.compare"(%arg1, %arg2) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
    "stablehlo.return"(%compare) : (tensor<i1>) -> ()
  }) {dimension = 0 : i64, is_stable = false} : (tensor<4xi32>) -> tensor<4xi32>

  check.expect_eq_const(%sort, dense<[4, 3, 2, 1]> : tensor<4xi32>) : tensor<4xi32>
  return
}

// Equal keys must retain the original payload order. Three elements expose
// repeated exchanges that key-only checks cannot detect.
func.func @stable_ascending() {
  %keys = util.unfoldable_constant dense<[1, 1, 2]> : tensor<3xi32>
  %payload = util.unfoldable_constant dense<[10, 11, 12]> : tensor<3xi32>
  %sorted:2 = "stablehlo.sort"(%keys, %payload) ({
    ^bb0(%k0: tensor<i32>, %k1: tensor<i32>, %p0: tensor<i32>, %p1: tensor<i32>):
      %before = stablehlo.compare LT, %k0, %k1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %before : tensor<i1>
  }) {dimension = 0 : i64, is_stable = true} : (tensor<3xi32>, tensor<3xi32>) -> (tensor<3xi32>, tensor<3xi32>)
  check.expect_eq_const(%sorted#0, dense<[1, 1, 2]> : tensor<3xi32>) : tensor<3xi32>
  check.expect_eq_const(%sorted#1, dense<[10, 11, 12]> : tensor<3xi32>) : tensor<3xi32>
  return
}

func.func @stable_descending() {
  %keys = util.unfoldable_constant dense<[2, 2, 1]> : tensor<3xi32>
  %payload = util.unfoldable_constant dense<[10, 11, 12]> : tensor<3xi32>
  %sorted:2 = "stablehlo.sort"(%keys, %payload) ({
    ^bb0(%k0: tensor<i32>, %k1: tensor<i32>, %p0: tensor<i32>, %p1: tensor<i32>):
      %before = stablehlo.compare GT, %k0, %k1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %before : tensor<i1>
  }) {dimension = 0 : i64, is_stable = true} : (tensor<3xi32>, tensor<3xi32>) -> (tensor<3xi32>, tensor<3xi32>)
  check.expect_eq_const(%sorted#0, dense<[2, 2, 1]> : tensor<3xi32>) : tensor<3xi32>
  check.expect_eq_const(%sorted#1, dense<[10, 11, 12]> : tensor<3xi32>) : tensor<3xi32>
  return
}

func.func @stable_second_operand() {
  %keys = util.unfoldable_constant dense<[1, 1, 2]> : tensor<3xi32>
  %payload = util.unfoldable_constant dense<[10, 11, 12]> : tensor<3xi32>
  %sorted:2 = "stablehlo.sort"(%payload, %keys) ({
    ^bb0(%p0: tensor<i32>, %p1: tensor<i32>, %k0: tensor<i32>, %k1: tensor<i32>):
      %before = stablehlo.compare LT, %k0, %k1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %before : tensor<i1>
  }) {dimension = 0 : i64, is_stable = true} : (tensor<3xi32>, tensor<3xi32>) -> (tensor<3xi32>, tensor<3xi32>)
  check.expect_eq_const(%sorted#1, dense<[1, 1, 2]> : tensor<3xi32>) : tensor<3xi32>
  check.expect_eq_const(%sorted#0, dense<[10, 11, 12]> : tensor<3xi32>) : tensor<3xi32>
  return
}

// FLOAT comparison makes the signed zeros equivalent; retain their input order.
func.func @stable_signed_zero() {
  %keys = util.unfoldable_constant dense<[-0.0, 0.0, 1.0]> : tensor<3xf32>
  %payload = util.unfoldable_constant dense<[10, 11, 12]> : tensor<3xi32>
  %sorted:2 = "stablehlo.sort"(%keys, %payload) ({
    ^bb0(%k0: tensor<f32>, %k1: tensor<f32>, %p0: tensor<i32>, %p1: tensor<i32>):
      %before = stablehlo.compare LT, %k0, %k1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %before : tensor<i1>
  }) {dimension = 0 : i64, is_stable = true} : (tensor<3xf32>, tensor<3xi32>) -> (tensor<3xf32>, tensor<3xi32>)
  %bits = stablehlo.bitcast_convert %sorted#0 : (tensor<3xf32>) -> tensor<3xi32>
  check.expect_eq_const(%bits, dense<[-2147483648, 0, 1065353216]> : tensor<3xi32>) : tensor<3xi32>
  check.expect_eq_const(%sorted#1, dense<[10, 11, 12]> : tensor<3xi32>) : tensor<3xi32>
  return
}
