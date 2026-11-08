// Integer edge cases, against the StableHLO reference interpreter where the
// spec is silent: shift amounts outside [0, bit width) give 0, or the sign fill
// for an arithmetic shift; a negative exponent gives 0 unless the base is 1 or
// -1. Narrow unsigned values have their high bit set, which a backend
// computing in wider registers must not read as a sign.

func.func @shift_left_i8() {
  %l = util.unfoldable_constant dense<[[-100, -100, -100, -100, -100, -100], [77, 77, 77, 77, 77, 77], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi8>
  %r = util.unfoldable_constant dense<[[0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1]]> : tensor<4x6xi8>
  %0 = stablehlo.shift_left %l, %r : tensor<4x6xi8>
  check.expect_eq_const(%0, dense<[[-100, -32, 0, 0, 0, 0], [77, 104, -128, 0, 0, 0], [-1, -8, -128, 0, 0, 0], [1, 8, -128, 0, 0, 0]]> : tensor<4x6xi8>) : tensor<4x6xi8>
  return
}

func.func @shift_right_logical_i8() {
  %l = util.unfoldable_constant dense<[[-100, -100, -100, -100, -100, -100], [77, 77, 77, 77, 77, 77], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi8>
  %r = util.unfoldable_constant dense<[[0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1]]> : tensor<4x6xi8>
  %0 = stablehlo.shift_right_logical %l, %r : tensor<4x6xi8>
  check.expect_eq_const(%0, dense<[[-100, 19, 1, 0, 0, 0], [77, 9, 0, 0, 0, 0], [-1, 31, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]]> : tensor<4x6xi8>) : tensor<4x6xi8>
  return
}

func.func @shift_right_arithmetic_i8() {
  %l = util.unfoldable_constant dense<[[-100, -100, -100, -100, -100, -100], [77, 77, 77, 77, 77, 77], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi8>
  %r = util.unfoldable_constant dense<[[0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1], [0, 3, 7, 8, 13, -1]]> : tensor<4x6xi8>
  %0 = stablehlo.shift_right_arithmetic %l, %r : tensor<4x6xi8>
  check.expect_eq_const(%0, dense<[[-100, -13, -1, -1, -1, -1], [77, 9, 0, 0, 0, 0], [-1, -1, -1, -1, -1, -1], [1, 0, 0, 0, 0, 0]]> : tensor<4x6xi8>) : tensor<4x6xi8>
  return
}

func.func @power_i8() {
  %l = util.unfoldable_constant dense<[[2, 2, 2, 2, 2, 2], [-3, -3, -3, -3, -3, -3], [1, 1, 1, 1, 1, 1], [-1, -1, -1, -1, -1, -1], [0, 0, 0, 0, 0, 0]]> : tensor<5x6xi8>
  %r = util.unfoldable_constant dense<[[0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5]]> : tensor<5x6xi8>
  %0 = stablehlo.power %l, %r : tensor<5x6xi8>
  check.expect_eq_const(%0, dense<[[1, 2, 8, 0, 0, 0], [1, -3, -27, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, -1, -1, -1, 1, -1], [1, 0, 0, 0, 0, 0]]> : tensor<5x6xi8>) : tensor<5x6xi8>
  return
}

func.func @shift_left_i32() {
  %l = util.unfoldable_constant dense<[[-123456, -123456, -123456, -123456, -123456, -123456], [98765, 98765, 98765, 98765, 98765, 98765], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi32>
  %r = util.unfoldable_constant dense<[[0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1]]> : tensor<4x6xi32>
  %0 = stablehlo.shift_left %l, %r : tensor<4x6xi32>
  check.expect_eq_const(%0, dense<[[-123456, -987648, 0, 0, 0, 0], [98765, 790120, -2147483648, 0, 0, 0], [-1, -8, -2147483648, 0, 0, 0], [1, 8, -2147483648, 0, 0, 0]]> : tensor<4x6xi32>) : tensor<4x6xi32>
  return
}

func.func @shift_right_logical_i32() {
  %l = util.unfoldable_constant dense<[[-123456, -123456, -123456, -123456, -123456, -123456], [98765, 98765, 98765, 98765, 98765, 98765], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi32>
  %r = util.unfoldable_constant dense<[[0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1]]> : tensor<4x6xi32>
  %0 = stablehlo.shift_right_logical %l, %r : tensor<4x6xi32>
  check.expect_eq_const(%0, dense<[[-123456, 536855480, 1, 0, 0, 0], [98765, 12345, 0, 0, 0, 0], [-1, 536870911, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]]> : tensor<4x6xi32>) : tensor<4x6xi32>
  return
}

func.func @shift_right_arithmetic_i32() {
  %l = util.unfoldable_constant dense<[[-123456, -123456, -123456, -123456, -123456, -123456], [98765, 98765, 98765, 98765, 98765, 98765], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi32>
  %r = util.unfoldable_constant dense<[[0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1], [0, 3, 31, 32, 37, -1]]> : tensor<4x6xi32>
  %0 = stablehlo.shift_right_arithmetic %l, %r : tensor<4x6xi32>
  check.expect_eq_const(%0, dense<[[-123456, -15432, -1, -1, -1, -1], [98765, 12345, 0, 0, 0, 0], [-1, -1, -1, -1, -1, -1], [1, 0, 0, 0, 0, 0]]> : tensor<4x6xi32>) : tensor<4x6xi32>
  return
}

func.func @power_i32() {
  %l = util.unfoldable_constant dense<[[2, 2, 2, 2, 2, 2], [-3, -3, -3, -3, -3, -3], [1, 1, 1, 1, 1, 1], [-1, -1, -1, -1, -1, -1], [0, 0, 0, 0, 0, 0]]> : tensor<5x6xi32>
  %r = util.unfoldable_constant dense<[[0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5]]> : tensor<5x6xi32>
  %0 = stablehlo.power %l, %r : tensor<5x6xi32>
  check.expect_eq_const(%0, dense<[[1, 2, 8, 0, 0, 0], [1, -3, -27, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, -1, -1, -1, 1, -1], [1, 0, 0, 0, 0, 0]]> : tensor<5x6xi32>) : tensor<5x6xi32>
  return
}

func.func @shift_left_i64() {
  %l = util.unfoldable_constant dense<[[-123456, -123456, -123456, -123456, -123456, -123456], [98765, 98765, 98765, 98765, 98765, 98765], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi64>
  %r = util.unfoldable_constant dense<[[0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1]]> : tensor<4x6xi64>
  %0 = stablehlo.shift_left %l, %r : tensor<4x6xi64>
  check.expect_eq_const(%0, dense<[[-123456, -987648, 0, 0, 0, 0], [98765, 790120, -9223372036854775808, 0, 0, 0], [-1, -8, -9223372036854775808, 0, 0, 0], [1, 8, -9223372036854775808, 0, 0, 0]]> : tensor<4x6xi64>) : tensor<4x6xi64>
  return
}

func.func @shift_right_logical_i64() {
  %l = util.unfoldable_constant dense<[[-123456, -123456, -123456, -123456, -123456, -123456], [98765, 98765, 98765, 98765, 98765, 98765], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi64>
  %r = util.unfoldable_constant dense<[[0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1]]> : tensor<4x6xi64>
  %0 = stablehlo.shift_right_logical %l, %r : tensor<4x6xi64>
  check.expect_eq_const(%0, dense<[[-123456, 2305843009213678520, 1, 0, 0, 0], [98765, 12345, 0, 0, 0, 0], [-1, 2305843009213693951, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]]> : tensor<4x6xi64>) : tensor<4x6xi64>
  return
}

func.func @shift_right_arithmetic_i64() {
  %l = util.unfoldable_constant dense<[[-123456, -123456, -123456, -123456, -123456, -123456], [98765, 98765, 98765, 98765, 98765, 98765], [-1, -1, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]> : tensor<4x6xi64>
  %r = util.unfoldable_constant dense<[[0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1], [0, 3, 63, 64, 69, -1]]> : tensor<4x6xi64>
  %0 = stablehlo.shift_right_arithmetic %l, %r : tensor<4x6xi64>
  check.expect_eq_const(%0, dense<[[-123456, -15432, -1, -1, -1, -1], [98765, 12345, 0, 0, 0, 0], [-1, -1, -1, -1, -1, -1], [1, 0, 0, 0, 0, 0]]> : tensor<4x6xi64>) : tensor<4x6xi64>
  return
}

func.func @power_i64() {
  %l = util.unfoldable_constant dense<[[2, 2, 2, 2, 2, 2], [-3, -3, -3, -3, -3, -3], [1, 1, 1, 1, 1, 1], [-1, -1, -1, -1, -1, -1], [0, 0, 0, 0, 0, 0]]> : tensor<5x6xi64>
  %r = util.unfoldable_constant dense<[[0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5], [0, 1, 3, -1, -2, -5]]> : tensor<5x6xi64>
  %0 = stablehlo.power %l, %r : tensor<5x6xi64>
  check.expect_eq_const(%0, dense<[[1, 2, 8, 0, 0, 0], [1, -3, -27, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, -1, -1, -1, 1, -1], [1, 0, 0, 0, 0, 0]]> : tensor<5x6xi64>) : tensor<5x6xi64>
  return
}

func.func @remainder_signs() {
  %l = util.unfoldable_constant dense<[[-7, 7, -7, 7], [-8, 8, 0, -1]]> : tensor<2x4xi32>
  %r = util.unfoldable_constant dense<[[3, -3, -3, 3], [3, -5, 7, 2]]> : tensor<2x4xi32>
  %0 = stablehlo.remainder %l, %r : tensor<2x4xi32>
  check.expect_eq_const(%0, dense<[[-1, 1, -1, 1], [-2, 3, 0, -1]]> : tensor<2x4xi32>) : tensor<2x4xi32>
  %1 = stablehlo.divide %l, %r : tensor<2x4xi32>
  check.expect_eq_const(%1, dense<[[-2, -2, 2, 2], [-2, -1, 0, 0]]> : tensor<2x4xi32>) : tensor<2x4xi32>
  return
}
func.func @clamp_min_above_max() {
  %x = util.unfoldable_constant dense<[[0, 4, 9], [-3, 3, 5]]> : tensor<2x3xi32>
  %lo = util.unfoldable_constant dense<5> : tensor<i32>
  %hi = util.unfoldable_constant dense<3> : tensor<i32>
  %0 = stablehlo.clamp %lo, %x, %hi : (tensor<i32>, tensor<2x3xi32>, tensor<i32>) -> tensor<2x3xi32>
  check.expect_eq_const(%0, dense<3> : tensor<2x3xi32>) : tensor<2x3xi32>
  return
}

func.func @divide_ui8() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-100, -100, -100, -100], [-56, -56, -56, -56], [3, 3, 3, 3]]> : tensor<4x4xi8>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi8>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %0 = stablehlo.divide %l, %r : tensor<4x4xui8>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui8>) -> tensor<4x4xi8>
  check.expect_eq_const(%1, dense<[[85, 36, 1, -1], [52, 22, 0, -100], [66, 28, 0, -56], [1, 0, 0, 3]]> : tensor<4x4xi8>) : tensor<4x4xi8>
  return
}

func.func @remainder_ui8() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-100, -100, -100, -100], [-56, -56, -56, -56], [3, 3, 3, 3]]> : tensor<4x4xi8>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi8>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %0 = stablehlo.remainder %l, %r : tensor<4x4xui8>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui8>) -> tensor<4x4xi8>
  check.expect_eq_const(%1, dense<[[0, 3, 1, 0], [0, 2, -100, 0], [2, 4, -56, 0], [0, 3, 3, 0]]> : tensor<4x4xi8>) : tensor<4x4xi8>
  return
}

func.func @maximum_ui8() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-100, -100, -100, -100], [-56, -56, -56, -56], [3, 3, 3, 3]]> : tensor<4x4xi8>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi8>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %0 = stablehlo.maximum %l, %r : tensor<4x4xui8>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui8>) -> tensor<4x4xi8>
  check.expect_eq_const(%1, dense<[[-1, -1, -1, -1], [-100, -100, -2, -100], [-56, -56, -2, -56], [3, 7, -2, 3]]> : tensor<4x4xi8>) : tensor<4x4xi8>
  return
}

func.func @minimum_ui8() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-100, -100, -100, -100], [-56, -56, -56, -56], [3, 3, 3, 3]]> : tensor<4x4xi8>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi8>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %0 = stablehlo.minimum %l, %r : tensor<4x4xui8>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui8>) -> tensor<4x4xi8>
  check.expect_eq_const(%1, dense<[[3, 7, -2, 1], [3, 7, -100, 1], [3, 7, -56, 1], [3, 3, 3, 1]]> : tensor<4x4xi8>) : tensor<4x4xi8>
  return
}

func.func @shift_right_logical_ui8() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-100, -100, -100, -100], [-56, -56, -56, -56], [3, 3, 3, 3]]> : tensor<4x4xi8>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi8>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %0 = stablehlo.shift_right_logical %l, %r : tensor<4x4xui8>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui8>) -> tensor<4x4xi8>
  check.expect_eq_const(%1, dense<[[31, 1, 0, 127], [19, 1, 0, 78], [25, 1, 0, 100], [0, 0, 0, 1]]> : tensor<4x4xi8>) : tensor<4x4xi8>
  return
}

func.func @compare_lt_ui8() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-100, -100, -100, -100], [-56, -56, -56, -56], [3, 3, 3, 3]]> : tensor<4x4xi8>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi8>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi8>) -> tensor<4x4xui8>
  %0 = stablehlo.compare LT, %l, %r : (tensor<4x4xui8>, tensor<4x4xui8>) -> tensor<4x4xi1>
  check.expect_eq_const(%0, dense<[[false, false, false, false], [false, false, true, false], [false, false, true, false], [false, true, true, false]]> : tensor<4x4xi1>) : tensor<4x4xi1>
  return
}

func.func @divide_ui16() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-1000, -1000, -1000, -1000], [-25536, -25536, -25536, -25536], [3, 3, 3, 3]]> : tensor<4x4xi16>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi16>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %0 = stablehlo.divide %l, %r : tensor<4x4xui16>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui16>) -> tensor<4x4xi16>
  check.expect_eq_const(%1, dense<[[21845, 9362, 1, -1], [21512, 9219, 0, -1000], [13333, 5714, 0, -25536], [1, 0, 0, 3]]> : tensor<4x4xi16>) : tensor<4x4xi16>
  return
}

func.func @remainder_ui16() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-1000, -1000, -1000, -1000], [-25536, -25536, -25536, -25536], [3, 3, 3, 3]]> : tensor<4x4xi16>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi16>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %0 = stablehlo.remainder %l, %r : tensor<4x4xui16>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui16>) -> tensor<4x4xi16>
  check.expect_eq_const(%1, dense<[[0, 1, 1, 0], [0, 3, -1000, 0], [1, 2, -25536, 0], [0, 3, 3, 0]]> : tensor<4x4xi16>) : tensor<4x4xi16>
  return
}

func.func @maximum_ui16() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-1000, -1000, -1000, -1000], [-25536, -25536, -25536, -25536], [3, 3, 3, 3]]> : tensor<4x4xi16>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi16>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %0 = stablehlo.maximum %l, %r : tensor<4x4xui16>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui16>) -> tensor<4x4xi16>
  check.expect_eq_const(%1, dense<[[-1, -1, -1, -1], [-1000, -1000, -2, -1000], [-25536, -25536, -2, -25536], [3, 7, -2, 3]]> : tensor<4x4xi16>) : tensor<4x4xi16>
  return
}

func.func @minimum_ui16() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-1000, -1000, -1000, -1000], [-25536, -25536, -25536, -25536], [3, 3, 3, 3]]> : tensor<4x4xi16>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi16>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %0 = stablehlo.minimum %l, %r : tensor<4x4xui16>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui16>) -> tensor<4x4xi16>
  check.expect_eq_const(%1, dense<[[3, 7, -2, 1], [3, 7, -1000, 1], [3, 7, -25536, 1], [3, 3, 3, 1]]> : tensor<4x4xi16>) : tensor<4x4xi16>
  return
}

func.func @shift_right_logical_ui16() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-1000, -1000, -1000, -1000], [-25536, -25536, -25536, -25536], [3, 3, 3, 3]]> : tensor<4x4xi16>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi16>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %0 = stablehlo.shift_right_logical %l, %r : tensor<4x4xui16>
  %1 = stablehlo.bitcast_convert %0 : (tensor<4x4xui16>) -> tensor<4x4xi16>
  check.expect_eq_const(%1, dense<[[8191, 511, 0, 32767], [8067, 504, 0, 32268], [5000, 312, 0, 20000], [0, 0, 0, 1]]> : tensor<4x4xi16>) : tensor<4x4xi16>
  return
}

func.func @compare_lt_ui16() {
  %lb = util.unfoldable_constant dense<[[-1, -1, -1, -1], [-1000, -1000, -1000, -1000], [-25536, -25536, -25536, -25536], [3, 3, 3, 3]]> : tensor<4x4xi16>
  %rb = util.unfoldable_constant dense<[[3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1], [3, 7, -2, 1]]> : tensor<4x4xi16>
  %l = stablehlo.bitcast_convert %lb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %r = stablehlo.bitcast_convert %rb : (tensor<4x4xi16>) -> tensor<4x4xui16>
  %0 = stablehlo.compare LT, %l, %r : (tensor<4x4xui16>, tensor<4x4xui16>) -> tensor<4x4xi1>
  check.expect_eq_const(%0, dense<[[false, false, false, false], [false, false, true, false], [false, false, true, false], [false, true, true, false]]> : tensor<4x4xi1>) : tensor<4x4xi1>
  return
}

func.func @convert_ui8() {
  %xb = util.unfoldable_constant dense<[[-1, -128, 0], [1, -56, 127]]> : tensor<2x3xi8>
  %x = stablehlo.bitcast_convert %xb : (tensor<2x3xi8>) -> tensor<2x3xui8>
  %0 = stablehlo.convert %x : (tensor<2x3xui8>) -> tensor<2x3xf32>
  check.expect_eq_const(%0, dense<[[255.0, 128.0, 0.0], [1.0, 200.0, 127.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  %1 = stablehlo.convert %x : (tensor<2x3xui8>) -> tensor<2x3xi32>
  check.expect_eq_const(%1, dense<[[255, 128, 0], [1, 200, 127]]> : tensor<2x3xi32>) : tensor<2x3xi32>
  return
}

func.func @clz_i8() {
  %x = util.unfoldable_constant dense<[[0, -1, 1], [64, -128, 127]]> : tensor<2x3xi8>
  %0 = stablehlo.count_leading_zeros %x : tensor<2x3xi8>
  check.expect_eq_const(%0, dense<[[8, 0, 7], [1, 0, 1]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  return
}
func.func @clz_i16() {
  %x = util.unfoldable_constant dense<[[0, -1, 1], [256, -32768, 32767]]> : tensor<2x3xi16>
  %0 = stablehlo.count_leading_zeros %x : tensor<2x3xi16>
  check.expect_eq_const(%0, dense<[[16, 0, 15], [7, 0, 1]]> : tensor<2x3xi16>) : tensor<2x3xi16>
  return
}

func.func @popcnt_i8() {
  %x = util.unfoldable_constant dense<[[0, -1, 1], [127, -128, 90]]> : tensor<2x3xi8>
  %0 = stablehlo.popcnt %x : tensor<2x3xi8>
  check.expect_eq_const(%0, dense<[[0, 8, 1], [7, 1, 4]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  return
}

func.func @popcnt_i16() {
  %x = util.unfoldable_constant dense<[[0, -1, 1], [32767, -32768, 23130]]> : tensor<2x3xi16>
  %0 = stablehlo.popcnt %x : tensor<2x3xi16>
  check.expect_eq_const(%0, dense<[[0, 16, 1], [15, 1, 8]]> : tensor<2x3xi16>) : tensor<2x3xi16>
  return
}

func.func @popcnt_i32() {
  %x = util.unfoldable_constant dense<[[0, -1, 1], [2147483647, -2147483648, 1515870810]]> : tensor<2x3xi32>
  %0 = stablehlo.popcnt %x : tensor<2x3xi32>
  check.expect_eq_const(%0, dense<[[0, 32, 1], [31, 1, 16]]> : tensor<2x3xi32>) : tensor<2x3xi32>
  return
}

func.func @popcnt_i64() {
  %x = util.unfoldable_constant dense<[[0, -1, 1], [9223372036854775807, -9223372036854775808, 6510615555426900570]]> : tensor<2x3xi64>
  %0 = stablehlo.popcnt %x : tensor<2x3xi64>
  check.expect_eq_const(%0, dense<[[0, 64, 1], [63, 1, 32]]> : tensor<2x3xi64>) : tensor<2x3xi64>
  return
}
