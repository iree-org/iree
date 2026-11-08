// Oracle source pins: PyTorch b50a07471edbdf47bdd042a13b774d3a7a1664d2
// and FBGEMM bf6dce360a4fe133bc779e2fd036277678509f95.
// Exercises the fbgemm_scalar_f32_v1 dynamic quantization profile. Fallback
// bodies implement the chooser and affine path on finite, nonempty inputs;
// guard-failure equivalence is covered separately by direct-target tests.


func.func private @dynamic_reference(%input: tensor<?xf32>, %qmin: f64, %qmax: f64,
    %storage_min: f32, %storage_max: f32, %unsigned: i1)
    -> (tensor<?xi8>, tensor<f64>, tensor<i64>) {
  %zero = arith.constant 0.0 : f32
  %idx0 = arith.constant 0 : index
  %inf = stablehlo.constant dense<0x7F800000> : tensor<f32>
  %min_init = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %n = tensor.dim %input, %idx0 : tensor<?xf32>
  %min_t = "stablehlo.reduce"(%input, %inf) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.minimum %a, %b : tensor<f32>
      "stablehlo.return"(%r) : (tensor<f32>) -> ()
  }) {dimensions = array<i64: 0>} : (tensor<?xf32>, tensor<f32>) -> tensor<f32>
  %max_t = "stablehlo.reduce"(%input, %min_init) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.maximum %a, %b : tensor<f32>
      "stablehlo.return"(%r) : (tensor<f32>) -> ()
  }) {dimensions = array<i64: 0>} : (tensor<?xf32>, tensor<f32>) -> tensor<f32>
  %min_raw = tensor.extract %min_t[] : tensor<f32>
  %max_raw = tensor.extract %max_t[] : tensor<f32>
  %min = arith.minimumf %min_raw, %zero : f32
  %max = arith.maximumf %max_raw, %zero : f32
  %min64 = arith.extf %min : f32 to f64
  %max64 = arith.extf %max : f32 to f64
  %range = arith.subf %max64, %min64 : f64
  %qrange = arith.subf %qmax, %qmin : f64
  %scale_initial = arith.divf %range, %qrange : f64
  %scale32_initial = arith.truncf %scale_initial : f64 to f32
  %one32 = arith.constant 1.0 : f32
  %recip_initial = arith.divf %one32, %scale32_initial : f32
  %zero32 = arith.constant 0.0 : f32
  %inf32 = arith.constant 0x7F800000 : f32
  %scale_zero = arith.cmpf oeq, %scale32_initial, %zero32 : f32
  %recip_inf = arith.cmpf oeq, %recip_initial, %inf32 : f32
  %default_needed = arith.ori %scale_zero, %recip_inf : i1
  %default = arith.constant 0.1 : f64
  %scale = arith.select %default_needed, %default, %scale_initial : f64
  %threshold = arith.constant 6.099999882280826568603515625e-5 : f64
  %small = arith.cmpf olt, %scale, %threshold : f64
  %min_zero = arith.cmpf oeq, %min, %zero : f32
  %max_zero = arith.cmpf oeq, %max, %zero : f32
  %threshold32 = arith.truncf %threshold : f64 to f32
  %qrange32 = arith.truncf %qrange : f64 to f32
  %adjmax = arith.mulf %threshold32, %qrange32 : f32
  %adjmin = arith.negf %adjmax : f32
  %original32 = arith.truncf %scale : f64 to f32
  %amplifier = arith.divf %threshold32, %original32 : f32
  %ampmin = arith.mulf %min, %amplifier : f32
  %ampmax = arith.mulf %max, %amplifier : f32
  %maxcase_min = arith.select %max_zero, %adjmin, %ampmin : f32
  %small_min = arith.select %min_zero, %min, %maxcase_min : f32
  %min_adj = arith.select %small, %small_min, %min : f32
  %min64_adj = arith.extf %min_adj : f32 to f64
  %maxcase_max = arith.select %max_zero, %max, %ampmax : f32
  %small_max = arith.select %min_zero, %adjmax, %maxcase_max : f32
  %max_adj = arith.select %small, %small_max, %max : f32
  %max64_adj = arith.extf %max_adj : f32 to f64
  %scale_adj = arith.select %small, %threshold, %scale : f64
  %min_scaled = arith.divf %min64_adj, %scale_adj : f64
  %max_scaled = arith.divf %max64_adj, %scale_adj : f64
  %zp_min = arith.subf %qmin, %min_scaled : f64
  %zp_max = arith.subf %qmax, %max_scaled : f64
  %abs_min_scaled = math.absf %min_scaled : f64
  %abs_max_scaled = math.absf %max_scaled : f64
  %abs_qmin = math.absf %qmin : f64
  %abs_qmax = math.absf %qmax : f64
  %err_min = arith.subf %abs_qmin, %abs_min_scaled : f64
  %err_max = arith.subf %abs_qmax, %abs_max_scaled : f64
  %choose_min = arith.cmpf olt, %err_min, %err_max : f64
  %initial_zp = arith.select %choose_min, %zp_min, %zp_max : f64
  %below = arith.cmpf olt, %initial_zp, %qmin : f64
  %above = arith.cmpf ogt, %initial_zp, %qmax : f64
  %clamp_low = arith.select %below, %qmin, %initial_zp : f64
  %clamped_zp = arith.select %above, %qmax, %clamp_low : f64
  %rounded_zp = math.roundeven %clamped_zp : f64
  %zp = arith.fptosi %rounded_zp : f64 to i64
  %scale_tensor = tensor.from_elements %scale_adj : tensor<f64>
  %zp_tensor = tensor.from_elements %zp : tensor<i64>
  %scale32 = arith.truncf %scale_adj : f64 to f32
  %inverse = arith.divf %one32, %scale32 : f32
  %zp32_i = arith.sitofp %zp : i64 to f32
  %out = tensor.empty(%n) : tensor<?xi8>
  %lower = arith.constant 0 : index
  %step = arith.constant 1 : index
  %payload = scf.for %i = %lower to %n step %step iter_args(%acc = %out) -> (tensor<?xi8>) {
    %x = tensor.extract %input[%i] : tensor<?xf32>
    %scaled = arith.mulf %x, %inverse : f32
    %rounded = math.roundeven %scaled : f32
    %shifted = arith.addf %rounded, %zp32_i : f32
    %low = arith.maximumf %shifted, %storage_min : f32
    %clamped = arith.minimumf %low, %storage_max : f32
    %value = scf.if %unsigned -> (i8) {
      %as_ui8 = arith.fptoui %clamped : f32 to i8
      scf.yield %as_ui8 : i8
    } else {
      %as_i8_signed = arith.fptosi %clamped : f32 to i8
      scf.yield %as_i8_signed : i8
    }
    %next = tensor.insert %value into %acc[%i] : tensor<?xi8>
    scf.yield %next : tensor<?xi8>
  }
  return %payload, %scale_tensor, %zp_tensor : tensor<?xi8>, tensor<f64>, tensor<i64>
}

func.func private @dynamic_fallback_qint8(%input: tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>) {
  %qmin = arith.constant -128.0 : f64
  %qmax = arith.constant 127.0 : f64
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %u = arith.constant false
  %p, %s, %z = func.call @dynamic_reference(%input, %qmin, %qmax, %lo, %hi, %u) : (tensor<?xf32>, f64, f64, f32, f32, i1) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  return %p, %s, %z : tensor<?xi8>, tensor<f64>, tensor<i64>
}
func.func private @dynamic_fallback_qint8_reduced(%input: tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>) {
  %qmin = arith.constant -64.0 : f64
  %qmax = arith.constant 63.0 : f64
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %u = arith.constant false
  %p, %s, %z = func.call @dynamic_reference(%input, %qmin, %qmax, %lo, %hi, %u) : (tensor<?xf32>, f64, f64, f32, f32, i1) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  return %p, %s, %z : tensor<?xi8>, tensor<f64>, tensor<i64>
}
func.func private @dynamic_fallback_quint8(%input: tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>) {
  %qmin = arith.constant 0.0 : f64
  %qmax = arith.constant 255.0 : f64
  %lo = arith.constant 0.0 : f32
  %hi = arith.constant 255.0 : f32
  %u = arith.constant true
  %p, %s, %z = func.call @dynamic_reference(%input, %qmin, %qmax, %lo, %hi, %u) : (tensor<?xf32>, f64, f64, f32, f32, i1) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  return %p, %s, %z : tensor<?xi8>, tensor<f64>, tensor<i64>
}
func.func private @dynamic_fallback_quint8_reduced(%input: tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>) {
  %qmin = arith.constant 0.0 : f64
  %qmax = arith.constant 127.0 : f64
  %lo = arith.constant 0.0 : f32
  %hi = arith.constant 255.0 : f32
  %u = arith.constant true
  %p, %s, %z = func.call @dynamic_reference(%input, %qmin, %qmax, %lo, %hi, %u) : (tensor<?xf32>, f64, f64, f32, f32, i1) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  return %p, %s, %z : tensor<?xi8>, tensor<f64>, tensor<i64>
}

func.func @qint8_zero() {
  %v = util.unfoldable_constant dense<[0.0]> : tensor<1xf32>
  %input = tensor.cast %v : tensor<1xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<1xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[127]> : tensor<1xi8>) : tensor<1xi8>
  check.expect_eq_const(%sb, dense<4591870180066957722> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<127> : tensor<i64>) : tensor<i64>
  return
}

func.func @qint8_positive_constant() {
  %v = util.unfoldable_constant dense<[1.0]> : tensor<1xf32>
  %input = tensor.cast %v : tensor<1xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<1xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[127]> : tensor<1xi8>) : tensor<1xi8>
  check.expect_eq_const(%sb, dense<4571171282956062736> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<-128> : tensor<i64>) : tensor<i64>
  return
}

func.func @qint8_negative_constant() {
  %v = util.unfoldable_constant dense<[-1.0]> : tensor<1xf32>
  %input = tensor.cast %v : tensor<1xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<1xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[-128]> : tensor<1xi8>) : tensor<1xi8>
  check.expect_eq_const(%sb, dense<4571171282956062736> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<127> : tensor<i64>) : tensor<i64>
  return
}

func.func @qint8_mixed() {
  %v = util.unfoldable_constant dense<[-1.0, 2.0]> : tensor<2xf32>
  %input = tensor.cast %v : tensor<2xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<2xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[-128, 127]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%sb, dense<4577935512984623128> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<-43> : tensor<i64>) : tensor<i64>
  return
}

// Version 2 is intentionally unsupported by the direct target handler and
// must run the attached reference decomposition.
func.func @qint8_dynamic_version_fallback() {
  %v = util.unfoldable_constant dense<[-1.0, 2.0]> : tensor<2xf32>
  %input = tensor.cast %v : tensor<2xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8, version = 2 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<2xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[-128, 127]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%sb, dense<4577935512984623128> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<-43> : tensor<i64>) : tensor<i64>
  return
}

func.func @qint8_mixed_reduced() {
  %v = util.unfoldable_constant dense<[-1.0, 2.0]> : tensor<2xf32>
  %input = tensor.cast %v : tensor<2xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = true, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8_reduced, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<2xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[-64, 63]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%sb, dense<4582465812971062796> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<-22> : tensor<i64>) : tensor<i64>
  return
}

func.func @quint8_mixed() {
  %v = util.unfoldable_constant dense<[-1.0, 2.0]> : tensor<2xf32>
  %input = tensor.cast %v : tensor<2xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "quint8"},
    decomposition = @dynamic_fallback_quint8, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<2xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[0, -1]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%sb, dense<4577935512984623128> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<85> : tensor<i64>) : tensor<i64>
  return
}

func.func @quint8_mixed_reduced() {
  %v = util.unfoldable_constant dense<[-1.0, 2.0]> : tensor<2xf32>
  %input = tensor.cast %v : tensor<2xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = true, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "quint8"},
    decomposition = @dynamic_fallback_quint8_reduced, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<2xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[0, 127]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%z, dense<42> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%sb, dense<4582465812971062796> : tensor<i64>) : tensor<i64>
  return
}

func.func @qint8_tiny() {
  %v = util.unfoldable_constant dense<[-1.0e-9, 1.0e-9]> : tensor<2xf32>
  %input = tensor.cast %v : tensor<2xf32> to tensor<?xf32>
  %p, %s, %z = stablehlo.composite "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8, version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %p_static = tensor.cast %p : tensor<?xi8> to tensor<2xi8>
  %sb = stablehlo.bitcast_convert %s : (tensor<f64>) -> tensor<i64>
  check.expect_eq_const(%p_static, dense<[-1, -1]> : tensor<2xi8>) : tensor<2xi8>
  check.expect_eq_const(%sb, dense<4544126835696336896> : tensor<i64>) : tensor<i64>
  check.expect_eq_const(%z, dense<-1> : tensor<i64>) : tensor<i64>
  return
}


// Returned scale and zero-point values cross a private function boundary into
// dequantization, so the test checks qparams as runtime values rather than
// constants folded from the input construction.
func.func @qint8_dynamic_roundtrip() {
  %bits = util.unfoldable_constant dense<[3212836864, 1073741824]> : tensor<2xi32>
  %static_input = stablehlo.bitcast_convert %bits : (tensor<2xi32>) -> tensor<2xf32>
  %input = tensor.cast %static_input : tensor<2xf32> to tensor<?xf32>
  %payload, %scale, %zero_point = stablehlo.composite
      "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false,
                           numerical_profile = "fbgemm_scalar_f32_v1",
                           storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8,
    version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  %dequantized = stablehlo.composite "torch.dequantize"
      %payload, %scale, %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1",
                           storage_kind = "qint8"},
    decomposition = @dequantize_qint8,
    version = 1 : i32
  } : (tensor<?xi8>, tensor<f64>, tensor<i64>) -> tensor<?xf32>
  %dequantized_static = tensor.cast %dequantized : tensor<?xf32> to tensor<2xf32>
  %dequantized_bits = stablehlo.bitcast_convert %dequantized_static : (tensor<2xf32>) -> tensor<2xi32>
  check.expect_eq_const(%dequantized_bits, dense<[3212836864, 1073741824]> : tensor<2xi32>) : tensor<2xi32>
  return
}

func.func private @dequantize_qint8(%payload: tensor<?xi8>, %scale: tensor<f64>,
    %zero_point: tensor<i64>) -> tensor<?xf32> {
  %payload64 = stablehlo.convert %payload : (tensor<?xi8>) -> tensor<?xi64>
  %idx0 = arith.constant 0 : index
  %extent = tensor.dim %payload, %idx0 : tensor<?xi8>
  %shape = tensor.from_elements %extent : tensor<1xindex>
  %zero_b = stablehlo.dynamic_broadcast_in_dim %zero_point, %shape, dims = [] : (tensor<i64>, tensor<1xindex>) -> tensor<?xi64>
  %difference = stablehlo.subtract %payload64, %zero_b : tensor<?xi64>
  %difference32 = stablehlo.convert %difference : (tensor<?xi64>) -> tensor<?xf32>
  %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %scale_b = stablehlo.dynamic_broadcast_in_dim %scale32, %shape, dims = [] : (tensor<f32>, tensor<1xindex>) -> tensor<?xf32>
  %result = stablehlo.multiply %difference32, %scale_b : tensor<?xf32>
  return %result : tensor<?xf32>
}
