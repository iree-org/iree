// RUN: iree-opt --split-input-file --iree-vm-conversion %s | FileCheck %s

// CHECK-LABEL: @arithmetic_i32
func.func @arithmetic_i32(%arg0: i32) -> i32 {
  // CHECK: vm.ctlz.i32
  %0 = math.ctlz %arg0 : i32

  // CHECK: vm.abs.i32
  %1 = math.absi %0 : i32

  return %1 : i32
}

// -----

// CHECK-LABEL: @arithmetic_i64
func.func @arithmetic_i64(%arg0: i64) -> i64 {
  // CHECK: vm.ctlz.i64
  %0 = math.ctlz %arg0 : i64

  // CHECK: vm.abs.i64
  %1 = math.absi %0 : i64

  return %1 : i64
}

// -----

// CHECK-LABEL: @arithmetic_f32
func.func @arithmetic_f32(%arg0: f32) -> f32 {
  // CHECK: vm.atan.f32
  %0 = math.atan %arg0 : f32

  // CHECK: vm.atan2.f32
  %1 = math.atan2 %arg0, %0 : f32

  // CHECK: vm.cos.f32
  %2 = math.cos %1 : f32

  // CHECK: vm.sin.f32
  %3 = math.sin %2 : f32

  // CHECK: vm.exp.f32
  %4 = math.exp %3 : f32

  // CHECK: vm.exp2.f32
  %5 = math.exp2 %4 : f32

  // CHECK: vm.expm1.f32
  %6 = math.expm1 %5 : f32

  // CHECK: vm.log.f32
  %7 = math.log %6 : f32

  // CHECK: vm.log10.f32
  %8 = math.log10 %7 : f32

  // CHECK: vm.log1p.f32
  %9 = math.log1p %8 : f32

  // CHECK: vm.log2.f32
  %10 = math.log2 %9 : f32

  // CHECK: vm.pow.f32
  %11 = math.powf %arg0, %10 : f32

  // CHECK: vm.rsqrt.f32
  %12 = math.rsqrt %11 : f32

  // CHECK: vm.sqrt.f32
  %13 = math.sqrt %12 : f32

  // CHECK: vm.tanh.f32
  %14 = math.tanh %13 : f32

  // CHECK: vm.erf.f32
  %15 = math.erf %14 : f32

  // CHECK: vm.fma.f32
  %16 = math.fma %arg0, %arg0, %15 : f32

  // CHECK: vm.abs.f32
  %17 = math.absf %16 : f32

  // CHECK: vm.ceil.f32
  %18 = math.ceil %17 : f32

  // CHECK: vm.floor.f32
  %19 = math.floor %18 : f32

  // CHECK: vm.round.f32
  %20 = math.round %19 : f32

  // CHECK: vm.round.f32.even
  %21 = math.roundeven %20 : f32

  return %21 : f32
}

// -----

// CHECK-LABEL: @arithmetic_f32_i64
func.func @arithmetic_f32_i64(%arg0: f32, %arg1: i64) -> f32 {

  // CHECK: vm.fpowi.f32
  %0 = math.fpowi %arg0, %arg1 : f32, i64

  return %0 : f32
}

// -----

// A narrow count of leading zeros discounts the zeros above its width.
// CHECK-LABEL: @ctlz_i8
// CHECK-SAME: %[[ARG:[a-zA-Z0-9$._-]+]]
func.func @ctlz_i8(%arg0: i8) -> i8 {
  // CHECK: %[[WIDE:.+]] = vm.ext.i8.i32.u %[[ARG]]
  // CHECK: %[[COUNT:.+]] = vm.ctlz.i32 %[[WIDE]]
  // CHECK: %[[EXTRA:.+]] = vm.const.i32 24
  // CHECK: %[[NARROW:.+]] = vm.sub.i32 %[[COUNT]], %[[EXTRA]]
  // CHECK: vm.trunc.i32.i8 %[[NARROW]]
  %0 = math.ctlz %arg0 : i8
  return %0 : i8
}

// -----

// The VM has no population count; the bits of each byte are counted in
// parallel and the bytes summed by a multiply.
// CHECK-LABEL: @ctpop_i16
// CHECK-SAME: %[[ARG:[a-zA-Z0-9$._-]+]]
func.func @ctpop_i16(%arg0: i16) -> i16 {
  // CHECK: %[[WIDE:.+]] = vm.ext.i16.i32.u %[[ARG]]
  // CHECK: vm.const.i32 1431655765
  // CHECK: vm.const.i32 858993459
  // CHECK: vm.const.i32 252645135
  // CHECK: %[[SUM:.+]] = vm.mul.i32 %{{.+}}, %{{.+}}
  // CHECK: %[[TOP:.+]] = vm.const.i32 24
  // CHECK: %[[COUNT:.+]] = vm.shr.i32.u %[[SUM]], %[[TOP]]
  // CHECK: vm.trunc.i32.i16 %[[COUNT]]
  %0 = math.ctpop %arg0 : i16
  return %0 : i16
}

// -----

// CHECK-LABEL: @ctpop_i64
func.func @ctpop_i64(%arg0: i64) -> i64 {
  // CHECK: vm.const.i64 6148914691236517205
  // CHECK: %[[SUM:.+]] = vm.mul.i64
  // CHECK: %[[TOP:.+]] = vm.const.i32 56
  // CHECK: vm.shr.i64.u %[[SUM]], %[[TOP]]
  %0 = math.ctpop %arg0 : i64
  return %0 : i64
}

// -----

// CHECK-LABEL: @ctlz_i1
func.func @ctlz_i1(%a: i1) -> i1 {
  // CHECK: vm.and.i32
  // CHECK: vm.ctlz.i32
  // CHECK: vm.const.i32 31
  // CHECK: vm.sub.i32
  %count = math.ctlz %a : i1
  return %count : i1
}

// -----

// CHECK-LABEL: @ctpop_i7
func.func @ctpop_i7(%a: i7) -> i7 {
  // CHECK: %[[MASK:.+]] = vm.const.i32 127
  // CHECK: vm.and.i32 %{{.+}}, %[[MASK]]
  // CHECK: vm.mul.i32
  // CHECK: vm.shr.i32.u
  // CHECK: vm.and.i32 %{{.+}}, %[[MASK]]
  %count = math.ctpop %a : i7
  return %count : i7
}

// -----

// CopySign changes only the sign bit, including for signed zeros and NaNs.
// CHECK-LABEL: @copysign_f32
// CHECK-SAME: %[[LHS:[a-zA-Z0-9$._-]+]]: f32, %[[RHS:[a-zA-Z0-9$._-]+]]: f32
func.func @copysign_f32(%lhs: f32, %rhs: f32) -> f32 {
  // CHECK: %[[MAG_BITS:.+]] = vm.bitcast.f32.i32 %[[LHS]]
  // CHECK: %[[MAG_MASK:.+]] = vm.const.i32 2147483647
  // CHECK: %[[MAG:.+]] = vm.and.i32 %[[MAG_BITS]], %[[MAG_MASK]]
  // CHECK: %[[SIGN_BITS:.+]] = vm.bitcast.f32.i32 %[[RHS]]
  // CHECK: %[[SIGN_MASK:.+]] = vm.const.i32 -2147483648
  // CHECK: %[[SIGN:.+]] = vm.and.i32 %[[SIGN_BITS]], %[[SIGN_MASK]]
  // CHECK: %[[BITS:.+]] = vm.or.i32 %[[MAG]], %[[SIGN]]
  // CHECK: %[[RESULT:.+]] = vm.bitcast.i32.f32 %[[BITS]]
  // CHECK: vm.return %[[RESULT]]
  %result = math.copysign %lhs, %rhs : f32
  return %result : f32
}

// -----

// CopySign changes only the sign bit, including for signed zeros and NaNs.
// CHECK-LABEL: @copysign_f64
// CHECK-SAME: %[[LHS:[a-zA-Z0-9$._-]+]]: f64, %[[RHS:[a-zA-Z0-9$._-]+]]: f64
func.func @copysign_f64(%lhs: f64, %rhs: f64) -> f64 {
  // CHECK: %[[MAG_BITS:.+]] = vm.bitcast.f64.i64 %[[LHS]]
  // CHECK: %[[MAG_MASK:.+]] = vm.const.i64 9223372036854775807
  // CHECK: %[[MAG:.+]] = vm.and.i64 %[[MAG_BITS]], %[[MAG_MASK]]
  // CHECK: %[[SIGN_BITS:.+]] = vm.bitcast.f64.i64 %[[RHS]]
  // CHECK: %[[SIGN_MASK:.+]] = vm.const.i64 -9223372036854775808
  // CHECK: %[[SIGN:.+]] = vm.and.i64 %[[SIGN_BITS]], %[[SIGN_MASK]]
  // CHECK: %[[BITS:.+]] = vm.or.i64 %[[MAG]], %[[SIGN]]
  // CHECK: %[[RESULT:.+]] = vm.bitcast.i64.f64 %[[BITS]]
  // CHECK: vm.return %[[RESULT]]
  %result = math.copysign %lhs, %rhs : f64
  return %result : f64
}
