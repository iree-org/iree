func.func @batch_norm_grad_feature_axis_1() {
  %operand = util.unfoldable_constant dense<[[1.0], [3.0]]> : tensor<2x1xf32>
  %scale = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %mean = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
  %grad_output = util.unfoldable_constant dense<[[2.0], [4.0]]> : tensor<2x1xf32>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 1 : i64} : (tensor<2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<2x1xf32>) -> (tensor<2x1xf32>, tensor<1xf32>, tensor<1xf32>)
  check.expect_eq_const(%grad_operand, dense<[[-0.75], [0.75]]> : tensor<2x1xf32>) : tensor<2x1xf32>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xf32>) : tensor<1xf32>
  check.expect_eq_const(%grad_offset, dense<[6.0]> : tensor<1xf32>) : tensor<1xf32>
  return
}

func.func @batch_norm_grad_rank_1() {
  %operand = util.unfoldable_constant dense<[1.0, 3.0]> : tensor<2xf32>
  %scale = util.unfoldable_constant dense<[2.0, 4.0]> : tensor<2xf32>
  %mean = util.unfoldable_constant dense<[1.0, 3.0]> : tensor<2xf32>
  %variance = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf32>
  %grad_output = util.unfoldable_constant dense<[2.0, 4.0]> : tensor<2xf32>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 0.0 : f32, feature_index = 0 : i64} : (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>)
  check.expect_eq_const(%grad_operand, dense<[0.0, 0.0]> : tensor<2xf32>) : tensor<2xf32>
  check.expect_eq_const(%grad_scale, dense<[0.0, 0.0]> : tensor<2xf32>) : tensor<2xf32>
  check.expect_eq_const(%grad_offset, dense<[2.0, 4.0]> : tensor<2xf32>) : tensor<2xf32>
  return
}

func.func private @dynamic_grad(%operand: tensor<?x?xf32>, %scale: tensor<?xf32>, %mean: tensor<?xf32>, %variance: tensor<?xf32>, %grad_output: tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>) attributes {no_inline} {
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 1 : i64} : (tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>)
  return %grad_operand, %grad_scale, %grad_offset : tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>
}

func.func @dynamic_feature() {
  %operand_static = util.unfoldable_constant dense<[[1.0], [3.0]]> : tensor<2x1xf32>
  %scale_static = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %mean_static = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %variance_static = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
  %grad_output_static = util.unfoldable_constant dense<[[2.0], [4.0]]> : tensor<2x1xf32>
  %operand = tensor.cast %operand_static : tensor<2x1xf32> to tensor<?x?xf32>
  %scale = tensor.cast %scale_static : tensor<1xf32> to tensor<?xf32>
  %mean = tensor.cast %mean_static : tensor<1xf32> to tensor<?xf32>
  %variance = tensor.cast %variance_static : tensor<1xf32> to tensor<?xf32>
  %grad_output = tensor.cast %grad_output_static : tensor<2x1xf32> to tensor<?x?xf32>
  %grad_operand_dyn, %grad_scale_dyn, %grad_offset_dyn = call @dynamic_grad(%operand, %scale, %mean, %variance, %grad_output) : (tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>)
  %grad_operand = tensor.cast %grad_operand_dyn : tensor<?x?xf32> to tensor<2x1xf32>
  %grad_scale = tensor.cast %grad_scale_dyn : tensor<?xf32> to tensor<1xf32>
  %grad_offset = tensor.cast %grad_offset_dyn : tensor<?xf32> to tensor<1xf32>
  check.expect_eq_const(%grad_operand, dense<[[-0.75], [0.75]]> : tensor<2x1xf32>) : tensor<2x1xf32>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xf32>) : tensor<1xf32>
  check.expect_eq_const(%grad_offset, dense<[6.0]> : tensor<1xf32>) : tensor<1xf32>
  return
}

func.func @empty_batch() {
  %operand = util.unfoldable_constant dense<> : tensor<0x2xf32>
  %scale = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf32>
  %mean = util.unfoldable_constant dense<[0.0, 0.0]> : tensor<2xf32>
  %variance = util.unfoldable_constant dense<[1.0, 1.0]> : tensor<2xf32>
  %grad_output = util.unfoldable_constant dense<> : tensor<0x2xf32>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 0.0 : f32, feature_index = 1 : i64} : (tensor<0x2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<0x2xf32>) -> (tensor<0x2xf32>, tensor<2xf32>, tensor<2xf32>)
  check.expect_eq_const(%grad_operand, dense<> : tensor<0x2xf32>) : tensor<0x2xf32>
  check.expect_eq_const(%grad_scale, dense<[0.0, 0.0]> : tensor<2xf32>) : tensor<2xf32>
  check.expect_eq_const(%grad_offset, dense<[0.0, 0.0]> : tensor<2xf32>) : tensor<2xf32>
  return
}

func.func @batch_norm_grad_f16() {
  %operand = util.unfoldable_constant dense<[[1.0], [3.0]]> : tensor<2x1xf16>
  %scale = util.unfoldable_constant dense<[2.0]> : tensor<1xf16>
  %mean = util.unfoldable_constant dense<[2.0]> : tensor<1xf16>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %grad_output = util.unfoldable_constant dense<[[2.0], [4.0]]> : tensor<2x1xf16>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 1 : i64} : (tensor<2x1xf16>, tensor<1xf16>, tensor<1xf16>, tensor<1xf16>, tensor<2x1xf16>) -> (tensor<2x1xf16>, tensor<1xf16>, tensor<1xf16>)
  check.expect_eq_const(%grad_operand, dense<[[-0.75], [0.75]]> : tensor<2x1xf16>) : tensor<2x1xf16>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xf16>) : tensor<1xf16>
  check.expect_eq_const(%grad_offset, dense<[6.0]> : tensor<1xf16>) : tensor<1xf16>
  return
}

func.func @batch_norm_grad_bf16() {
  %operand = util.unfoldable_constant dense<[[1.0], [3.0]]> : tensor<2x1xbf16>
  %scale = util.unfoldable_constant dense<[2.0]> : tensor<1xbf16>
  %mean = util.unfoldable_constant dense<[2.0]> : tensor<1xbf16>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xbf16>
  %grad_output = util.unfoldable_constant dense<[[2.0], [4.0]]> : tensor<2x1xbf16>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 1 : i64} : (tensor<2x1xbf16>, tensor<1xbf16>, tensor<1xbf16>, tensor<1xbf16>, tensor<2x1xbf16>) -> (tensor<2x1xbf16>, tensor<1xbf16>, tensor<1xbf16>)
  check.expect_eq_const(%grad_operand, dense<[[-0.75], [0.75]]> : tensor<2x1xbf16>) : tensor<2x1xbf16>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xbf16>) : tensor<1xbf16>
  check.expect_eq_const(%grad_offset, dense<[6.0]> : tensor<1xbf16>) : tensor<1xbf16>
  return
}

func.func @batch_norm_grad_f64() {
  %operand = util.unfoldable_constant dense<[[1.0], [3.0]]> : tensor<2x1xf64>
  %scale = util.unfoldable_constant dense<[2.0]> : tensor<1xf64>
  %mean = util.unfoldable_constant dense<[2.0]> : tensor<1xf64>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf64>
  %grad_output = util.unfoldable_constant dense<[[2.0], [4.0]]> : tensor<2x1xf64>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 1 : i64} : (tensor<2x1xf64>, tensor<1xf64>, tensor<1xf64>, tensor<1xf64>, tensor<2x1xf64>) -> (tensor<2x1xf64>, tensor<1xf64>, tensor<1xf64>)
  check.expect_eq_const(%grad_operand, dense<[[-0.75], [0.75]]> : tensor<2x1xf64>) : tensor<2x1xf64>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xf64>) : tensor<1xf64>
  check.expect_eq_const(%grad_offset, dense<[6.0]> : tensor<1xf64>) : tensor<1xf64>
  return
}

func.func @batch_norm_grad_feature_axis_0() {
  %operand = util.unfoldable_constant dense<[[1.0, 3.0]]> : tensor<1x2xf32>
  %scale = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %mean = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
  %grad_output = util.unfoldable_constant dense<[[2.0, 4.0]]> : tensor<1x2xf32>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 0 : i64} : (tensor<1x2xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1x2xf32>) -> (tensor<1x2xf32>, tensor<1xf32>, tensor<1xf32>)
  check.expect_eq_const(%grad_operand, dense<[[-0.75, 0.75]]> : tensor<1x2xf32>) : tensor<1x2xf32>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xf32>) : tensor<1xf32>
  check.expect_eq_const(%grad_offset, dense<[6.0]> : tensor<1xf32>) : tensor<1xf32>
  return
}

func.func @quantized_grad() {
  %operand_i8 = util.unfoldable_constant dense<[[1], [3]]> : tensor<2x1xi8>
  %scale_i8 = util.unfoldable_constant dense<[2]> : tensor<1xi8>
  %mean_i8 = util.unfoldable_constant dense<[2]> : tensor<1xi8>
  %variance_i8 = util.unfoldable_constant dense<[1]> : tensor<1xi8>
  %grad_output_i8 = util.unfoldable_constant dense<[[2], [4]]> : tensor<2x1xi8>
  %operand = stablehlo.bitcast_convert %operand_i8 : (tensor<2x1xi8>) -> tensor<2x1x!quant.uniform<i8:f32, 1.0>>
  %scale = stablehlo.bitcast_convert %scale_i8 : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 1.0>>
  %mean = stablehlo.bitcast_convert %mean_i8 : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 1.0>>
  %variance = stablehlo.bitcast_convert %variance_i8 : (tensor<1xi8>) -> tensor<1x!quant.uniform<i8:f32, 1.0>>
  %grad_output = stablehlo.bitcast_convert %grad_output_i8 : (tensor<2x1xi8>) -> tensor<2x1x!quant.uniform<i8:f32, 1.0>>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 3.0 : f32, feature_index = 1 : i64} : (tensor<2x1x!quant.uniform<i8:f32, 1.0>>, tensor<1x!quant.uniform<i8:f32, 1.0>>, tensor<1x!quant.uniform<i8:f32, 1.0>>, tensor<1x!quant.uniform<i8:f32, 1.0>>, tensor<2x1x!quant.uniform<i8:f32, 1.0>>) -> (tensor<2x1x!quant.uniform<i8:f32, 0.25>>, tensor<1x!quant.uniform<i8:f32, 0.25>>, tensor<1x!quant.uniform<i8:f32, 0.25>>)
  %grad_operand_i8 = stablehlo.bitcast_convert %grad_operand : (tensor<2x1x!quant.uniform<i8:f32, 0.25>>) -> tensor<2x1xi8>
  %grad_scale_i8 = stablehlo.bitcast_convert %grad_scale : (tensor<1x!quant.uniform<i8:f32, 0.25>>) -> tensor<1xi8>
  %grad_offset_i8 = stablehlo.bitcast_convert %grad_offset : (tensor<1x!quant.uniform<i8:f32, 0.25>>) -> tensor<1xi8>
  check.expect_eq_const(%grad_operand_i8, dense<[[-3], [3]]> : tensor<2x1xi8>) : tensor<2x1xi8>
  check.expect_eq_const(%grad_scale_i8, dense<[4]> : tensor<1xi8>) : tensor<1xi8>
  check.expect_eq_const(%grad_offset_i8, dense<[24]> : tensor<1xi8>) : tensor<1xi8>
  return
}

func.func @rank_one_supplied_statistics() {
  %operand = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
  %scale = util.unfoldable_constant dense<[2.0]> : tensor<1xf32>
  %mean = util.unfoldable_constant dense<[0.0]> : tensor<1xf32>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
  %grad_output = util.unfoldable_constant dense<[3.0]> : tensor<1xf32>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 0.0 : f32, feature_index = 0 : i64} : (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>)
  check.expect_eq_const(%grad_operand, dense<[-6.0]> : tensor<1xf32>) : tensor<1xf32>
  check.expect_eq_const(%grad_scale, dense<[3.0]> : tensor<1xf32>) : tensor<1xf32>
  check.expect_eq_const(%grad_offset, dense<[3.0]> : tensor<1xf32>) : tensor<1xf32>
  return
}

func.func @empty_feature() {
  %operand = util.unfoldable_constant dense<> : tensor<2x0xf32>
  %scale = util.unfoldable_constant dense<> : tensor<0xf32>
  %mean = util.unfoldable_constant dense<> : tensor<0xf32>
  %variance = util.unfoldable_constant dense<> : tensor<0xf32>
  %grad_output = util.unfoldable_constant dense<> : tensor<2x0xf32>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 0.0 : f32, feature_index = 1 : i64} : (tensor<2x0xf32>, tensor<0xf32>, tensor<0xf32>, tensor<0xf32>, tensor<2x0xf32>) -> (tensor<2x0xf32>, tensor<0xf32>, tensor<0xf32>)
  check.expect_eq_const(%grad_operand, dense<> : tensor<2x0xf32>) : tensor<2x0xf32>
  check.expect_eq_const(%grad_scale, dense<> : tensor<0xf32>) : tensor<0xf32>
  check.expect_eq_const(%grad_offset, dense<> : tensor<0xf32>) : tensor<0xf32>
  return
}

// The native-f64 profiles must retain the part below f32 precision in every
// output. The ordinary suite also exercises its configured f64 demotion.
func.func @f64_supplied_statistics_precision() {
  %operand = util.unfoldable_constant dense<[1.0]> : tensor<1xf64>
  %scale = util.unfoldable_constant dense<[1.0]> : tensor<1xf64>
  %mean = util.unfoldable_constant dense<[0.0]> : tensor<1xf64>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf64>
  %grad_output = util.unfoldable_constant dense<[1.000000000931322574615478515625]> : tensor<1xf64>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 0.0 : f32, feature_index = 0 : i64} : (tensor<1xf64>, tensor<1xf64>, tensor<1xf64>, tensor<1xf64>, tensor<1xf64>) -> (tensor<1xf64>, tensor<1xf64>, tensor<1xf64>)
  check.expect_eq_const(%grad_operand, dense<[-1.000000000931322574615478515625]> : tensor<1xf64>) : tensor<1xf64>
  check.expect_eq_const(%grad_scale, dense<[1.000000000931322574615478515625]> : tensor<1xf64>) : tensor<1xf64>
  check.expect_eq_const(%grad_offset, dense<[1.000000000931322574615478515625]> : tensor<1xf64>) : tensor<1xf64>
  return
}

// Epsilon is rounded to f16 even when the conversion underflows or overflows.
func.func @epsilon_underflow_f16() {
  %operand = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %scale = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %mean = util.unfoldable_constant dense<[0.0]> : tensor<1xf16>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %grad_output = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 9.31322574615478515625e-10 : f32, feature_index = 0 : i64} : (tensor<1xf16>, tensor<1xf16>, tensor<1xf16>, tensor<1xf16>, tensor<1xf16>) -> (tensor<1xf16>, tensor<1xf16>, tensor<1xf16>)
  check.expect_eq_const(%grad_operand, dense<[-1.0]> : tensor<1xf16>) : tensor<1xf16>
  check.expect_eq_const(%grad_scale, dense<[1.0]> : tensor<1xf16>) : tensor<1xf16>
  check.expect_eq_const(%grad_offset, dense<[1.0]> : tensor<1xf16>) : tensor<1xf16>
  return
}

// Epsilon is rounded to f16 even when the conversion underflows or overflows.
func.func @epsilon_overflow_f16() {
  %operand = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %scale = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %mean = util.unfoldable_constant dense<[0.0]> : tensor<1xf16>
  %variance = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %grad_output = util.unfoldable_constant dense<[1.0]> : tensor<1xf16>
  %grad_operand, %grad_scale, %grad_offset = "stablehlo.batch_norm_grad"(%operand, %scale, %mean, %variance, %grad_output) {epsilon = 65536.0 : f32, feature_index = 0 : i64} : (tensor<1xf16>, tensor<1xf16>, tensor<1xf16>, tensor<1xf16>, tensor<1xf16>) -> (tensor<1xf16>, tensor<1xf16>, tensor<1xf16>)
  check.expect_eq_const(%grad_operand, dense<[0.0]> : tensor<1xf16>) : tensor<1xf16>
  check.expect_eq_const(%grad_scale, dense<[0.0]> : tensor<1xf16>) : tensor<1xf16>
  check.expect_eq_const(%grad_offset, dense<[1.0]> : tensor<1xf16>) : tensor<1xf16>
  return
}
