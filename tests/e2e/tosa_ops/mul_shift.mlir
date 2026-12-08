// tosa.mul with a non-zero shift lowers through tosa.apply_scale, which the
// backends lower for their target.

func.func @tensor_int_shifted() {
  %0 = util.unfoldable_constant dense<[1, 0, 3, 4, 4]> : tensor<5xi32>
  %1 = util.unfoldable_constant dense<[5, 6, -3, 8, 8]> : tensor<5xi32>
  %shift = "tosa.const"() {values = dense<1> : tensor<1xi8>} : () -> tensor<1xi8>
  %result = tosa.mul %0, %1, %shift : (tensor<5xi32>, tensor<5xi32>, tensor<1xi8>) -> tensor<5xi32>
  check.expect_eq_const(%result, dense<[3, 0, -4, 16, 16]> : tensor<5xi32>) : tensor<5xi32>
  return
}

// 16 elements get vectorized. Some products need more than 32 bits, and some
// results are rounding ties of either sign.
func.func @tensor_int_shifted_wide_products() {
  %0 = util.unfoldable_constant dense<[1, -1, 3, -3, 1048575, -1048575, 1000003, -999983, 65536, 123457, -7, 524288, 0, 2047, -2048, 1]> : tensor<16xi32>
  %1 = util.unfoldable_constant dense<[512, 512, 512, 512, 1023, 1023, -1001, -1009, 65536, 77777, 3, -1048576, 999, -2049, -2049, -1536]> : tensor<16xi32>
  %shift = "tosa.const"() {values = dense<10> : tensor<1xi8>} : () -> tensor<1xi8>
  %result = tosa.mul %0, %1, %shift : (tensor<16xi32>, tensor<16xi32>, tensor<1xi8>) -> tensor<16xi32>
  check.expect_eq_const(%result, dense<[1, 0, 2, -1, 1047551, -1047551, -977542, 985335, 4194304, 9377066, 0, -536870912, 0, -4096, 4098, -1]> : tensor<16xi32>) : tensor<16xi32>
  return
}
