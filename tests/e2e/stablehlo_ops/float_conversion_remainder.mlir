// Exercise runtime arithmetic using unfolding barriers and exact storage checks.
module {
  func.func @signed_f32() {
    %input = util.unfoldable_constant dense<[-1.75, 1.75, -0.75, 0.75, -0.0]> : tensor<5xf32>
    %r32 = stablehlo.convert %input : (tensor<5xf32>) -> tensor<5xi32>
    check.expect_eq_const(%r32, dense<[-1, 1, 0, 0, 0]> : tensor<5xi32>) : tensor<5xi32>
    %r64 = stablehlo.convert %input : (tensor<5xf32>) -> tensor<5xi64>
    check.expect_eq_const(%r64, dense<[-1, 1, 0, 0, 0]> : tensor<5xi64>) : tensor<5xi64>
    return
  }

  func.func @unsigned_f32() {
    %input = util.unfoldable_constant dense<[-0.75, 0.75, 1.75, 123.75]> : tensor<4xf32>
    %r32 = stablehlo.convert %input : (tensor<4xf32>) -> tensor<4xui32>
    %b32 = stablehlo.bitcast_convert %r32 : (tensor<4xui32>) -> tensor<4xi32>
    check.expect_eq_const(%b32, dense<[0, 0, 1, 123]> : tensor<4xi32>) : tensor<4xi32>
    %r64 = stablehlo.convert %input : (tensor<4xf32>) -> tensor<4xui64>
    %b64 = stablehlo.bitcast_convert %r64 : (tensor<4xui64>) -> tensor<4xi64>
    check.expect_eq_const(%b64, dense<[0, 0, 1, 123]> : tensor<4xi64>) : tensor<4xi64>
    return
  }

  func.func @signed_f64() {
    %input = util.unfoldable_constant dense<[-1.75, 1.75, -0.75, 0.75, -0.0]> : tensor<5xf64>
    %r32 = stablehlo.convert %input : (tensor<5xf64>) -> tensor<5xi32>
    check.expect_eq_const(%r32, dense<[-1, 1, 0, 0, 0]> : tensor<5xi32>) : tensor<5xi32>
    %r64 = stablehlo.convert %input : (tensor<5xf64>) -> tensor<5xi64>
    check.expect_eq_const(%r64, dense<[-1, 1, 0, 0, 0]> : tensor<5xi64>) : tensor<5xi64>
    return
  }

  func.func @unsigned_f64() {
    %input = util.unfoldable_constant dense<[-0.75, 0.75, 1.75, 123.75]> : tensor<4xf64>
    %r32 = stablehlo.convert %input : (tensor<4xf64>) -> tensor<4xui32>
    %b32 = stablehlo.bitcast_convert %r32 : (tensor<4xui32>) -> tensor<4xi32>
    check.expect_eq_const(%b32, dense<[0, 0, 1, 123]> : tensor<4xi32>) : tensor<4xi32>
    %r64 = stablehlo.convert %input : (tensor<4xf64>) -> tensor<4xui64>
    %b64 = stablehlo.bitcast_convert %r64 : (tensor<4xui64>) -> tensor<4xi64>
    check.expect_eq_const(%b64, dense<[0, 0, 1, 123]> : tensor<4xi64>) : tensor<4xi64>
    return
  }

  func.func @upper_ui32_f32() {
    %input = util.unfoldable_constant dense<[4294967040.0]> : tensor<1xf32>
    %r = stablehlo.convert %input : (tensor<1xf32>) -> tensor<1xui32>
    %bits = stablehlo.bitcast_convert %r : (tensor<1xui32>) -> tensor<1xi32>
    check.expect_eq_const(%bits, dense<[-256]> : tensor<1xi32>) : tensor<1xi32>
    return
  }

  func.func @upper_ui64_f32() {
    %input = util.unfoldable_constant dense<[9.223372036854776e+18, 1.8446742974197924e+19]> : tensor<2xf32>
    %r = stablehlo.convert %input : (tensor<2xf32>) -> tensor<2xui64>
    %bits = stablehlo.bitcast_convert %r : (tensor<2xui64>) -> tensor<2xi64>
    check.expect_eq_const(%bits, dense<[-9223372036854775808, -1099511627776]> : tensor<2xi64>) : tensor<2xi64>
    return
  }

  func.func @upper_ui64_f64() {
    %input = util.unfoldable_constant dense<[9.223372036854778e+18, 1.844674407370955e+19]> : tensor<2xf64>
    %r = stablehlo.convert %input : (tensor<2xf64>) -> tensor<2xui64>
    %bits = stablehlo.bitcast_convert %r : (tensor<2xui64>) -> tensor<2xi64>
    check.expect_eq_const(%bits, dense<[-9223372036854773760, -2048]> : tensor<2xi64>) : tensor<2xi64>
    return
  }

  func.func @wide_signed_f64() {
    %input = util.unfoldable_constant dense<[-4294967296.75, 4294967296.75]> : tensor<2xf64>
    %r = stablehlo.convert %input : (tensor<2xf64>) -> tensor<2xi64>
    check.expect_eq_const(%r, dense<[-4294967296, 4294967296]> : tensor<2xi64>) : tensor<2xi64>
    return
  }

  func.func @remainder_f32() {
    %lhs_bits = util.unfoldable_constant dense<[1061158912, -1086324736, 1071644672, -1075838976, 1075838976, -1071644672, 0, -2147483648, 3, -2147483645, 1904214016, 1077936128, 1077936128, 2139095040, -8388608, 1065353216, 2143289344, 1065353216]> : tensor<18xi32>
    %rhs_bits = util.unfoldable_constant dense<[1065353216, 1065353216, -1082130432, -1082130432, 1065353216, 1065353216, 1073741824, 1073741824, 2, -2147483646, 1077936128, 2139095040, -8388608, 1073741824, 1073741824, 0, 1065353216, 2143289344]> : tensor<18xi32>
    %lhs = stablehlo.bitcast_convert %lhs_bits : (tensor<18xi32>) -> tensor<18xf32>
    %rhs = stablehlo.bitcast_convert %rhs_bits : (tensor<18xi32>) -> tensor<18xf32>
    %result = stablehlo.remainder %lhs, %rhs : tensor<18xf32>
    %nan = "stablehlo.compare"(%result, %result) {comparison_direction = #stablehlo<comparison_direction NE>, compare_type = #stablehlo<comparison_type FLOAT>} : (tensor<18xf32>, tensor<18xf32>) -> tensor<18xi1>
    %classes = stablehlo.convert %nan : (tensor<18xi1>) -> tensor<18xi8>
    check.expect_eq_const(%classes, dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]> : tensor<18xi8>) : tensor<18xi8>
    %bits = stablehlo.bitcast_convert %result : (tensor<18xf32>) -> tensor<18xi32>
    %zero = stablehlo.constant dense<0> : tensor<18xi32>
    %finite_bits = "stablehlo.select"(%nan, %zero, %bits) : (tensor<18xi1>, tensor<18xi32>, tensor<18xi32>) -> tensor<18xi32>
    check.expect_eq_const(%finite_bits, dense<[1061158912, -1086324736, 1061158912, -1086324736, 1056964608, -1090519040, 0, -2147483648, 1, -2147483647, 1065353216, 1077936128, 1077936128, 0, 0, 0, 0, 0]> : tensor<18xi32>) : tensor<18xi32>
    return
  }

  func.func @remainder_f64() {
    %lhs_bits = util.unfoldable_constant dense<[4604930618986332160, -4618441417868443648, 4610560118520545280, -4612811918334230528, 4612811918334230528, -4610560118520545280, 0, -9223372036854775808, 3, -9223372036854775805, 5057542381537067008, 4613937818241073152, 4613937818241073152, 9218868437227405312, -4503599627370496, 4607182418800017408, 9221120237041090560, 4607182418800017408]> : tensor<18xi64>
    %rhs_bits = util.unfoldable_constant dense<[4607182418800017408, 4607182418800017408, -4616189618054758400, -4616189618054758400, 4607182418800017408, 4607182418800017408, 4611686018427387904, 4611686018427387904, 2, -9223372036854775806, 4613937818241073152, 9218868437227405312, -4503599627370496, 4611686018427387904, 4611686018427387904, 0, 4607182418800017408, 9221120237041090560]> : tensor<18xi64>
    %lhs = stablehlo.bitcast_convert %lhs_bits : (tensor<18xi64>) -> tensor<18xf64>
    %rhs = stablehlo.bitcast_convert %rhs_bits : (tensor<18xi64>) -> tensor<18xf64>
    %result = stablehlo.remainder %lhs, %rhs : tensor<18xf64>
    %nan = "stablehlo.compare"(%result, %result) {comparison_direction = #stablehlo<comparison_direction NE>, compare_type = #stablehlo<comparison_type FLOAT>} : (tensor<18xf64>, tensor<18xf64>) -> tensor<18xi1>
    %classes = stablehlo.convert %nan : (tensor<18xi1>) -> tensor<18xi8>
    check.expect_eq_const(%classes, dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]> : tensor<18xi8>) : tensor<18xi8>
    %bits = stablehlo.bitcast_convert %result : (tensor<18xf64>) -> tensor<18xi64>
    %zero = stablehlo.constant dense<0> : tensor<18xi64>
    %finite_bits = "stablehlo.select"(%nan, %zero, %bits) : (tensor<18xi1>, tensor<18xi64>, tensor<18xi64>) -> tensor<18xi64>
    check.expect_eq_const(%finite_bits, dense<[4604930618986332160, -4618441417868443648, 4604930618986332160, -4618441417868443648, 4602678819172646912, -4620693217682128896, 0, -9223372036854775808, 1, -9223372036854775807, 4607182418800017408, 4613937818241073152, 4613937818241073152, 0, 0, 0, 0, 0]> : tensor<18xi64>) : tensor<18xi64>
    return
  }

}
