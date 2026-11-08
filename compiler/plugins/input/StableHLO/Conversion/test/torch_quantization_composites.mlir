// RUN: iree-opt --iree-stablehlo-input-transformation-pipeline %s | FileCheck %s

// Known profile composites lower to the explicit affine quantization mode.
// CHECK-LABEL: func.func @quantize_per_tensor
// CHECK-NOT: scf.for
// CHECK: iree_linalg_ext.quantize_affine
// CHECK: reciprocal_scale
func.func @quantize_per_tensor(%data: tensor<4xf32>, %scale: tensor<f64>,
                               %zero_point: tensor<i64>) -> tensor<4xi8> {
  %0 = stablehlo.composite "torch.quantize_per_tensor" %data, %scale,
       %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1",
                            storage_kind = "qint8"},
    decomposition = @quantize_fallback,
    version = 1 : i32
  } : (tensor<4xf32>, tensor<f64>, tensor<i64>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}

// This is the actual portable scalar profile used if the composite declines:
// narrow scale, reciprocal/multiply in f32, ties-to-even, add f32 zero point,
// then clamp before converting to the payload type.
func.func private @quantize_fallback(%data: tensor<4xf32>, %scale: tensor<f64>,
                                     %zero_point: tensor<i64>) -> tensor<4xi8> {
  %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %inverse = stablehlo.divide %one, %scale32 : tensor<f32>
  %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %scaled = stablehlo.multiply %data, %inverse_b : tensor<4xf32>
  %rounded = stablehlo.round_nearest_even %scaled : tensor<4xf32>
  %zp32 = stablehlo.convert %zero_point : (tensor<i64>) -> tensor<f32>
  %zp_b = stablehlo.broadcast_in_dim %zp32, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %shifted = stablehlo.add %rounded, %zp_b : tensor<4xf32>
  %min = stablehlo.constant dense<-128.0> : tensor<4xf32>
  %max = stablehlo.constant dense<127.0> : tensor<4xf32>
  %clamped = stablehlo.clamp %min, %shifted, %max : tensor<4xf32>
  %result = stablehlo.convert %clamped : (tensor<4xf32>) -> tensor<4xi8>
  return %result : tensor<4xi8>
}

// A rank-2 payload keeps both dims through the direct rewrite.
// CHECK-LABEL: func.func @quantize_per_tensor_rank2
// CHECK-NOT: scf.for
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: tensor<3x5xf32>
// CHECK-SAME: tensor<3x5xi8>
func.func @quantize_per_tensor_rank2(%data: tensor<3x5xf32>, %scale: tensor<f64>,
                                     %zero_point: tensor<i64>) -> tensor<3x5xi8> {
  %0 = stablehlo.composite "torch.quantize_per_tensor" %data, %scale,
       %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1",
                            storage_kind = "qint8"},
    decomposition = @quantize_rank2_fallback,
    version = 1 : i32
  } : (tensor<3x5xf32>, tensor<f64>, tensor<i64>) -> tensor<3x5xi8>
  return %0 : tensor<3x5xi8>
}
func.func private @quantize_rank2_fallback(%data: tensor<3x5xf32>,
                                           %scale: tensor<f64>,
                                           %zero_point: tensor<i64>)
    -> tensor<3x5xi8> {
  %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %inverse = stablehlo.divide %one, %scale32 : tensor<f32>
  %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [] : (tensor<f32>) -> tensor<3x5xf32>
  %scaled = stablehlo.multiply %data, %inverse_b : tensor<3x5xf32>
  %rounded = stablehlo.round_nearest_even %scaled : tensor<3x5xf32>
  %zp32 = stablehlo.convert %zero_point : (tensor<i64>) -> tensor<f32>
  %zp_b = stablehlo.broadcast_in_dim %zp32, dims = [] : (tensor<f32>) -> tensor<3x5xf32>
  %shifted = stablehlo.add %rounded, %zp_b : tensor<3x5xf32>
  %min = stablehlo.constant dense<-128.0> : tensor<3x5xf32>
  %max = stablehlo.constant dense<127.0> : tensor<3x5xf32>
  %clamped = stablehlo.clamp %min, %shifted, %max : tensor<3x5xf32>
  %result = stablehlo.convert %clamped : (tensor<3x5xf32>) -> tensor<3x5xi8>
  return %result : tensor<3x5xi8>
}

// Qint32 needs an exact clamp after widening the f32 zero-point sum.
// CHECK-LABEL: func.func @quantize_qint32
// CHECK: iree_linalg_ext.quantize_affine
// CHECK: quant_max = 2147483647
func.func @quantize_qint32(%data: tensor<4xf32>, %scale: tensor<f64>,
                           %zero_point: tensor<i64>) -> tensor<4xi32> {
  %0 = stablehlo.composite "torch.quantize_per_tensor" %data, %scale,
       %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1",
                            storage_kind = "qint32"},
    decomposition = @quantize_qint32_fallback,
    version = 1 : i32
  } : (tensor<4xf32>, tensor<f64>, tensor<i64>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}
func.func private @quantize_qint32_fallback(%data: tensor<4xf32>,
                                            %scale: tensor<f64>,
                                            %zero_point: tensor<i64>)
    -> tensor<4xi32> {
  %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %inverse = stablehlo.divide %one, %scale32 : tensor<f32>
  %inverse_b = stablehlo.broadcast_in_dim %inverse, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %scaled = stablehlo.multiply %data, %inverse_b : tensor<4xf32>
  %rounded = stablehlo.round_nearest_even %scaled : tensor<4xf32>
  %zp32 = stablehlo.convert %zero_point : (tensor<i64>) -> tensor<f32>
  %zp_b = stablehlo.broadcast_in_dim %zp32, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %shifted = stablehlo.add %rounded, %zp_b : tensor<4xf32>
  %wide = stablehlo.convert %shifted : (tensor<4xf32>) -> tensor<4xf64>
  %min = stablehlo.constant dense<-2.147483648e+09> : tensor<4xf64>
  %max = stablehlo.constant dense<2.147483647e+09> : tensor<4xf64>
  %clamped = stablehlo.clamp %min, %wide, %max : tensor<4xf64>
  %result = stablehlo.convert %clamped : (tensor<4xf64>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// Unknown schema versions and profiles keep the decomposition instead of
// partially applying the direct target rewrite.
// CHECK-LABEL: func.func @unknown_version_falls_back
// CHECK: math.roundeven
// CHECK-LABEL: func.func @unknown_profile_falls_back
// CHECK: math.roundeven
func.func @unknown_version_falls_back(%data: tensor<4xf32>,
                                      %scale: tensor<f64>,
                                      %zero_point: tensor<i64>)
    -> tensor<4xi8> {
  %0 = stablehlo.composite "torch.quantize_per_tensor" %data, %scale,
       %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1",
                            storage_kind = "qint8"},
    decomposition = @quantize_fallback,
    version = 2 : i32
  } : (tensor<4xf32>, tensor<f64>, tensor<i64>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}

func.func @unknown_profile_falls_back(%data: tensor<4xf32>,
                                      %scale: tensor<f64>,
                                      %zero_point: tensor<i64>)
    -> tensor<4xi8> {
  %0 = stablehlo.composite "torch.quantize_per_tensor" %data, %scale,
       %zero_point {
    composite_attributes = {numerical_profile = "unknown_profile",
                            storage_kind = "qint8"},
    decomposition = @quantize_fallback,
    version = 1 : i32
  } : (tensor<4xf32>, tensor<f64>, tensor<i64>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}


// Dynamic qparams from this composite feed the registered affine target. If
// direct registry matching regresses, this check sees the reference fallback
// arithmetic instead of the affine op.
// The minimum and maximum come from one device reduction, not a host loop.
// CHECK-LABEL: func.func @dynamic_quantize(
// CHECK-NOT: scf.for
// CHECK: linalg.generic {{.*}}iterator_types = ["reduction"]
// CHECK-NOT: util.status.check_ok
// CHECK-NOT: scf.for
// CHECK: iree_linalg_ext.quantize_affine
// CHECK-SAME: reciprocal_scale
func.func @dynamic_quantize(%input: tensor<?xf32>)
    -> (tensor<?xi8>, tensor<f64>, tensor<i64>) {
  %payload, %scale, %zero_point = stablehlo.composite
      "torch.quantize_per_tensor_dynamic" %input {
    composite_attributes = {effective_reduce_range = false,
                           numerical_profile = "fbgemm_scalar_f32_v1",
                           storage_kind = "qint8"},
    decomposition = @dynamic_fallback_qint8,
    version = 1 : i32
  } : (tensor<?xf32>) -> (tensor<?xi8>, tensor<f64>, tensor<i64>)
  return %payload, %scale, %zero_point : tensor<?xi8>, tensor<f64>, tensor<i64>
}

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

// Per-channel dequantization multiplies by the f64 scale, as Torch's kernel
// does, and rounds the product to f32.
// CHECK-LABEL: func.func @dequantize_per_channel
// CHECK-SAME:    (%[[PAYLOAD:.+]]: tensor<4x3xi8>, %[[SCALES:.+]]: tensor<3xf64>, %[[ZPS:.+]]: tensor<3xi64>)
// CHECK:         iree_linalg_ext.dequantize_affine
// CHECK-SAME:      ins(%[[PAYLOAD]], %[[SCALES]], %[[ZPS]] : tensor<4x3xi8>, tensor<3xf64>, tensor<3xi64>)
// CHECK-SAME:      -> tensor<4x3xf32>
func.func @dequantize_per_channel(%payload: tensor<4x3xi8>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xf32> {
  %0 = stablehlo.composite "torch.dequantize" %payload, %scales, %zero_points {
    composite_attributes = {axis = 1 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dequantize_per_channel_impl, version = 1 : i32
  } : (tensor<4x3xi8>, tensor<3xf64>, tensor<3xi64>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
func.func private @dequantize_per_channel_impl(%payload: tensor<4x3xi8>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<4x3xf32> {
  %0 = stablehlo.convert %payload : (tensor<4x3xi8>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}

// A constant zero point off the storage grid keeps the decomposition.
// CHECK-LABEL: func.func @dequantize_off_grid_zero_point
// CHECK-NOT: iree_linalg_ext.dequantize_affine
// CHECK: return
func.func @dequantize_off_grid_zero_point(%payload: tensor<6x5xi8>, %scale: tensor<f64>) -> tensor<6x5xf32> {
  %zero_point = stablehlo.constant dense<300> : tensor<i64>
  %0 = stablehlo.composite "torch.dequantize" %payload, %scale, %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint8"},
    decomposition = @dequantize_off_grid_zero_point_impl, version = 1 : i32
  } : (tensor<6x5xi8>, tensor<f64>, tensor<i64>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}
func.func private @dequantize_off_grid_zero_point_impl(%payload: tensor<6x5xi8>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.convert %payload : (tensor<6x5xi8>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}

// qint32 payloads take the affine op too, per tensor and per channel.
// CHECK-LABEL: func.func @dequantize_qint32_per_tensor
// CHECK-SAME:    (%[[PAYLOAD:.+]]: tensor<6x5xi32>, %{{.+}}: tensor<f64>, %[[ZP:.+]]: tensor<i64>)
// CHECK:         iree_linalg_ext.dequantize_affine
// CHECK-SAME:      ins(%[[PAYLOAD]], %{{.+}}, %[[ZP]] : tensor<6x5xi32>, tensor<f32>, tensor<i64>)
// CHECK-SAME:      -> tensor<6x5xf32>
func.func @dequantize_qint32_per_tensor(%payload: tensor<6x5xi32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %0 = stablehlo.composite "torch.dequantize" %payload, %scale, %zero_point {
    composite_attributes = {numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint32"},
    decomposition = @dequantize_qint32_per_tensor_impl, version = 1 : i32
  } : (tensor<6x5xi32>, tensor<f64>, tensor<i64>) -> tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}
func.func private @dequantize_qint32_per_tensor_impl(%payload: tensor<6x5xi32>, %scale: tensor<f64>, %zero_point: tensor<i64>) -> tensor<6x5xf32> {
  %wide = stablehlo.convert %payload : (tensor<6x5xi32>) -> tensor<6x5xi64>
  %zp = stablehlo.broadcast_in_dim %zero_point, dims = [] : (tensor<i64>) -> tensor<6x5xi64>
  %diff = stablehlo.subtract %wide, %zp : tensor<6x5xi64>
  %real = stablehlo.convert %diff : (tensor<6x5xi64>) -> tensor<6x5xf32>
  %scale32 = stablehlo.convert %scale : (tensor<f64>) -> tensor<f32>
  %s = stablehlo.broadcast_in_dim %scale32, dims = [] : (tensor<f32>) -> tensor<6x5xf32>
  %0 = stablehlo.multiply %real, %s : tensor<6x5xf32>
  return %0 : tensor<6x5xf32>
}

// CHECK-LABEL: func.func @dequantize_qint32_per_channel
// CHECK-SAME:    (%[[PAYLOAD:.+]]: tensor<5x3xi32>, %[[SCALES:.+]]: tensor<3xf64>, %[[ZPS:.+]]: tensor<3xi64>)
// CHECK:         iree_linalg_ext.dequantize_affine
// CHECK-SAME:      ins(%[[PAYLOAD]], %[[SCALES]], %[[ZPS]] : tensor<5x3xi32>, tensor<3xf64>, tensor<3xi64>)
// CHECK-SAME:      -> tensor<5x3xf32>
func.func @dequantize_qint32_per_channel(%payload: tensor<5x3xi32>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<5x3xf32> {
  %0 = stablehlo.composite "torch.dequantize" %payload, %scales, %zero_points {
    composite_attributes = {axis = 1 : i64, numerical_profile = "fbgemm_scalar_f32_v1", storage_kind = "qint32"},
    decomposition = @dequantize_qint32_per_channel_impl, version = 1 : i32
  } : (tensor<5x3xi32>, tensor<3xf64>, tensor<3xi64>) -> tensor<5x3xf32>
  return %0 : tensor<5x3xf32>
}
func.func private @dequantize_qint32_per_channel_impl(%payload: tensor<5x3xi32>, %scales: tensor<3xf64>, %zero_points: tensor<3xi64>) -> tensor<5x3xf32> {
  %wide = stablehlo.convert %payload : (tensor<5x3xi32>) -> tensor<5x3xi64>
  %zp = stablehlo.broadcast_in_dim %zero_points, dims = [1] : (tensor<3xi64>) -> tensor<5x3xi64>
  %diff = stablehlo.subtract %wide, %zp : tensor<5x3xi64>
  %real = stablehlo.convert %diff : (tensor<5x3xi64>) -> tensor<5x3xf64>
  %s = stablehlo.broadcast_in_dim %scales, dims = [1] : (tensor<3xf64>) -> tensor<5x3xf64>
  %product = stablehlo.multiply %real, %s : tensor<5x3xf64>
  %0 = stablehlo.convert %product : (tensor<5x3xf64>) -> tensor<5x3xf32>
  return %0 : tensor<5x3xf32>
}
