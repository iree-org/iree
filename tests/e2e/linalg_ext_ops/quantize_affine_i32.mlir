// Exercises the default division and opt-in reciprocal quantize_affine modes at
// qint32 endpoints, the adjacent f32 values, infinities, NaN (quant_min), and
// ties-to-even rounding; then unsigned 32-bit storage and a signed subrange
// whose bounds f32 cannot represent.
module {
  func.func @quantize_i32_division_endpoints() {
    %input = util.unfoldable_constant dense<[0x4F000000, 0xCF000000,
        0x7F800000, 0xFF800000, 2.5, -2.5, 0x4EFFFFFF, 0xCEFFFFFF,
        0x7FC00000]> : tensor<9xf32>
    %scale = arith.constant dense<1.0> : tensor<f32>
    %zero_point = arith.constant dense<0> : tensor<i32>
    %init = tensor.empty() : tensor<9xi32>
    %result = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> (d0)>],
         quant_min = -2147483648, quant_max = 2147483647>
        ins(%input, %scale, %zero_point : tensor<9xf32>, tensor<f32>, tensor<i32>)
        outs(%init : tensor<9xi32>) -> tensor<9xi32>
    check.expect_eq_const(%result,
        dense<[2147483647, -2147483648, 2147483647, -2147483648, 2, -2,
               2147483520, -2147483520, -2147483648]> : tensor<9xi32>) : tensor<9xi32>
    return
  }

  func.func @quantize_i32_reciprocal_endpoints() {
    %input = util.unfoldable_constant dense<[0x4F000000, 0xCF000000,
        0x7F800000, 0xFF800000, 2.5, -2.5, 0x4EFFFFFF, 0xCEFFFFFF,
        0x7FC00000]> : tensor<9xf32>
    %scale = arith.constant dense<1.0> : tensor<f32>
    %zero_point = arith.constant dense<0> : tensor<i32>
    %init = tensor.empty() : tensor<9xi32>
    %result = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> (d0)>],
         quant_min = -2147483648, quant_max = 2147483647,
         reciprocal_scale>
        ins(%input, %scale, %zero_point : tensor<9xf32>, tensor<f32>, tensor<i32>)
        outs(%init : tensor<9xi32>) -> tensor<9xi32>
    check.expect_eq_const(%result,
        dense<[2147483647, -2147483648, 2147483647, -2147483648, 2, -2,
               2147483520, -2147483520, -2147483648]> : tensor<9xi32>) : tensor<9xi32>
    return
  }

  // The i32 results hold unsigned values: 4294967040 and 4294967295 read as
  // -256 and -1.
  func.func @quantize_u32_endpoints() {
    %input = util.unfoldable_constant dense<[0.0, -1.0, 0x4F7FFFFF, 0x4F800000,
        0x7F800000, 0x7FC00000]> : tensor<6xf32>
    %scale = arith.constant dense<1.0> : tensor<f32>
    %zero_point = arith.constant dense<0> : tensor<i32>
    %init = tensor.empty() : tensor<6xi32>
    %result = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> (d0)>],
         quant_min = 0, quant_max = 4294967295, storage_unsigned>
        ins(%input, %scale, %zero_point : tensor<6xf32>, tensor<f32>, tensor<i32>)
        outs(%init : tensor<6xi32>) -> tensor<6xi32>
    check.expect_eq_const(%result,
        dense<[0, 0, -256, -1, -1, 0]> : tensor<6xi32>) : tensor<6xi32>
    return
  }

  // +-16777217 round to +-16777216 in f32; the bounds hold exactly.
  func.func @quantize_i32_subrange() {
    %input = util.unfoldable_constant dense<[-16777218.0, 16777218.0,
        0x7FC00000]> : tensor<3xf32>
    %scale = arith.constant dense<1.0> : tensor<f32>
    %zero_point = arith.constant dense<0> : tensor<i32>
    %init = tensor.empty() : tensor<3xi32>
    %result = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> (d0)>],
         quant_min = -16777217, quant_max = 16777217>
        ins(%input, %scale, %zero_point : tensor<3xf32>, tensor<f32>, tensor<i32>)
        outs(%init : tensor<3xi32>) -> tensor<3xi32>
    check.expect_eq_const(%result,
        dense<[-16777217, 16777217, -16777217]> : tensor<3xi32>) : tensor<3xi32>
    return
  }

  // A rank-2 input with a scale and zero point; one value saturates.
  func.func @quantize_i32_division_rank2() {
    %input = util.unfoldable_constant dense<[[0.0, 1.5, -2.5],
                                             [3.5, -1.0, 0x4F000000]]> : tensor<2x3xf32>
    %scale = arith.constant dense<0.5> : tensor<f32>
    %zero_point = arith.constant dense<1> : tensor<i32>
    %init = tensor.empty() : tensor<2x3xi32>
    %result = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                          affine_map<(d0, d1) -> ()>,
                          affine_map<(d0, d1) -> ()>,
                          affine_map<(d0, d1) -> (d0, d1)>],
         quant_min = -2147483648, quant_max = 2147483647>
        ins(%input, %scale, %zero_point : tensor<2x3xf32>, tensor<f32>, tensor<i32>)
        outs(%init : tensor<2x3xi32>) -> tensor<2x3xi32>
    check.expect_eq_const(%result,
        dense<[[1, 4, -4], [8, -1, 2147483647]]> : tensor<2x3xi32>) : tensor<2x3xi32>
    return
  }
  func.func @quantize_i32_inverse_endpoints() {
    %input = util.unfoldable_constant dense<[0x4F000000, 0xCF000000,
        0x7F800000, 0xFF800000, 2.5, -2.5, 0x4EFFFFFF, 0xCEFFFFFF,
        0x7FC00000]> : tensor<9xf32>
    %scale = arith.constant dense<1.0> : tensor<f32>
    %zero_point = arith.constant dense<0> : tensor<i32>
    %init = tensor.empty() : tensor<9xi32>
    %result = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>,
                          affine_map<(d0) -> (d0)>],
         quant_min = -2147483648, quant_max = 2147483647,
         inverse_scale>
        ins(%input, %scale, %zero_point : tensor<9xf32>, tensor<f32>, tensor<i32>)
        outs(%init : tensor<9xi32>) -> tensor<9xi32>
    check.expect_eq_const(%result,
        dense<[2147483647, -2147483648, 2147483647, -2147483648, 2, -2,
               2147483520, -2147483520, -2147483648]> : tensor<9xi32>) : tensor<9xi32>
    return
  }

  // Division rounds this input to 2.5, while reciprocal multiplication rounds
  // it just above 2.5. An odd zero point verifies that rounding precedes its
  // addition. A second input distinguishes multiplication by the precomputed
  // inverse from division by that value.
  func.func @quantize_arithmetic_modes() {
    %input = util.unfoldable_constant dense<[0x40320DFC, 5.0]> : tensor<2xf32>
    %scale = arith.constant dense<0x3F8E7196> : tensor<f32>
    %inverse_scale = arith.constant dense<0x3F660AB2> : tensor<f32>
    %zp = arith.constant dense<1> : tensor<i8>
    %init = tensor.empty() : tensor<2xi8>
    %division = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
         quant_min = -128, quant_max = 127>
        ins(%input, %scale, %zp : tensor<2xf32>, tensor<f32>, tensor<i8>)
        outs(%init : tensor<2xi8>) -> tensor<2xi8>
    check.expect_eq_const(%division, dense<[3, 5]> : tensor<2xi8>) : tensor<2xi8>
    %reciprocal = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
         quant_min = -128, quant_max = 127, reciprocal_scale>
        ins(%input, %scale, %zp : tensor<2xf32>, tensor<f32>, tensor<i8>)
        outs(%init : tensor<2xi8>) -> tensor<2xi8>
    check.expect_eq_const(%reciprocal, dense<[4, 5]> : tensor<2xi8>) : tensor<2xi8>
    %inverse = iree_linalg_ext.quantize_affine
        <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>,
                          affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
         quant_min = -128, quant_max = 127, inverse_scale>
        ins(%input, %inverse_scale, %zp : tensor<2xf32>, tensor<f32>, tensor<i8>)
        outs(%init : tensor<2xi8>) -> tensor<2xi8>
    check.expect_eq_const(%inverse, dense<[4, 5]> : tensor<2xi8>) : tensor<2xi8>
    return
  }
}
