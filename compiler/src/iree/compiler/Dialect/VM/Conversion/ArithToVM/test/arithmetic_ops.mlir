// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=64},cse)' %s | FileCheck %s

// -----
// CHECK-LABEL: @t001_addi
module @t001_addi {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.add.i32 %[[ARG0]], %[[ARG1]]
    %0 = arith.addi %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t002_divis
module @t002_divis {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.div.i32.s %[[ARG0]], %[[ARG1]]
    %0 = arith.divsi %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t002_diviu
module @t002_diviu {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.div.i32.u %[[ARG0]], %[[ARG1]]
    %0 = arith.divui %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t003_muli
module @t003_muli {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.mul.i32 %[[ARG0]], %[[ARG1]]
    %0 = arith.muli %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t004_remis
module @t004_remis {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.rem.i32.s %[[ARG0]], %[[ARG1]]
    %0 = arith.remsi %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t005_remiu
module @t005_remiu {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.rem.i32.u %[[ARG0]], %[[ARG1]]
    %0 = arith.remui %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t006_subi
module @t006_subi {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.sub.i32 %[[ARG0]], %[[ARG1]]
    %0 = arith.subi %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t007_and
module @t007_and {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.and.i32 %[[ARG0]], %[[ARG1]]
    %0 = arith.andi %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t008_or
module @t008_or {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.or.i32 %[[ARG0]], %[[ARG1]]
    %0 = arith.ori %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t009_xor
module @t009_xor {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32, %arg1: i32) -> (i32) {
    // CHECK: vm.xor.i32 %[[ARG0]], %[[ARG1]]
    %0 = arith.xori %arg0, %arg1 : i32
    return %0 : i32
  }
}

}

// -----
// CHECK-LABEL: @t010_shift_left
module @t010_shift_left {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32) -> (i32) {
    %c3 = arith.constant 3 : i32
    // CHECK: vm.shl.i32 %[[ARG0]], %c3 : i32
    %1 = arith.shli %arg0, %c3 : i32
    return %1 : i32
  }
}

}

// -----
// CHECK-LABEL: @t011_shift_right
module @t011_shift_right {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i32) -> (i32) {
    %c3 = arith.constant 3 : i32
    // CHECK: %[[T:.+]] = vm.shr.i32.s %[[ARG0]], %c3 : i32
    %1 = arith.shrsi %arg0, %c3 : i32
    // CHECK: vm.shr.i32.u %[[T]], %c3 : i32
    %2 = arith.shrui %1, %c3 : i32
    return %2 : i32
  }
}

}

// -----

// Narrow unsigned operands are zero-extended: their registers' high bits hold
// a sign extension or carries.
// CHECK-LABEL: @narrow_unsigned
module @narrow_unsigned {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG2:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG3:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i16, %arg1: i16, %arg2: i8, %arg3: i8) -> (i16, i8, i8) {
    // CHECK-DAG: %[[LHS16:.+]] = vm.ext.i16.i32.u %[[ARG0]]
    // CHECK-DAG: %[[RHS16:.+]] = vm.ext.i16.i32.u %[[ARG1]]
    // CHECK: %[[DIV:.+]] = vm.div.i32.u %[[LHS16]], %[[RHS16]]
    // CHECK: vm.trunc.i32.i16 %[[DIV]]
    %0 = arith.divui %arg0, %arg1 : i16
    // CHECK-DAG: %[[LHS8:.+]] = vm.ext.i8.i32.u %[[ARG2]]
    // CHECK-DAG: %[[RHS8:.+]] = vm.ext.i8.i32.u %[[ARG3]]
    // CHECK: %[[REM:.+]] = vm.rem.i32.u %[[LHS8]], %[[RHS8]]
    // CHECK: vm.trunc.i32.i8 %[[REM]]
    %1 = arith.remui %arg2, %arg3 : i8
    // CHECK: %[[SHR:.+]] = vm.shr.i32.u %[[LHS8]], %[[RHS8]]
    // CHECK: vm.trunc.i32.i8 %[[SHR]]
    %2 = arith.shrui %arg2, %arg3 : i8
    return %0, %1, %2 : i16, i8, i8
  }
}

}

// -----

// Narrow signed operands are sign-extended and narrow comparisons extend by
// their predicate's signedness.
// CHECK-LABEL: @narrow_signed_and_compare
module @narrow_signed_and_compare {

module {
  // CHECK: vm.func private @my_fn
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG2:[a-zA-Z0-9$._-]+]]
  // CHECK-SAME: %[[ARG3:[a-zA-Z0-9$._-]+]]
  func.func @my_fn(%arg0: i16, %arg1: i16, %arg2: i8, %arg3: i8) -> (i16, i8, i8, i8, i1, i1) {
    // CHECK-DAG: %[[SLHS16:.+]] = vm.ext.i16.i32.s %[[ARG0]]
    // CHECK-DAG: %[[SRHS16:.+]] = vm.ext.i16.i32.s %[[ARG1]]
    // CHECK: %[[DIV:.+]] = vm.div.i32.s %[[SLHS16]], %[[SRHS16]]
    // CHECK: vm.trunc.i32.i16 %[[DIV]]
    %0 = arith.divsi %arg0, %arg1 : i16
    // CHECK-DAG: %[[SLHS8:.+]] = vm.ext.i8.i32.s %[[ARG2]]
    // CHECK-DAG: %[[SRHS8:.+]] = vm.ext.i8.i32.s %[[ARG3]]
    // CHECK: %[[SHR:.+]] = vm.shr.i32.s %[[SLHS8]], %[[SRHS8]]
    // CHECK: vm.trunc.i32.i8 %[[SHR]]
    %1 = arith.shrsi %arg2, %arg3 : i8
    // CHECK: %[[MAX:.+]] = vm.max.i32.s %[[SLHS8]], %[[SRHS8]]
    // CHECK: vm.trunc.i32.i8 %[[MAX]]
    %2 = arith.maxsi %arg2, %arg3 : i8
    // CHECK-DAG: %[[ULHS8:.+]] = vm.ext.i8.i32.u %[[ARG2]]
    // CHECK-DAG: %[[URHS8:.+]] = vm.ext.i8.i32.u %[[ARG3]]
    // CHECK: %[[MIN:.+]] = vm.min.i32.u %[[ULHS8]], %[[URHS8]]
    // CHECK: vm.trunc.i32.i8 %[[MIN]]
    %3 = arith.minui %arg2, %arg3 : i8
    // CHECK: vm.cmp.lt.i32.s %[[SLHS8]], %[[SRHS8]]
    %4 = arith.cmpi slt, %arg2, %arg3 : i8
    // CHECK: vm.cmp.eq.i32 %[[ULHS8]], %[[URHS8]]
    %5 = arith.cmpi eq, %arg2, %arg3 : i8
    return %0, %1, %2, %3, %4, %5 : i16, i8, i8, i8, i1, i1
  }
}

}

// -----

// CHECK-LABEL: @truncating_remainder_f32
module @truncating_remainder_f32 {
  func.func @fn(%lhs: f32, %rhs: f32) -> f32 {
    // CHECK: vm.rem.f32
    // CHECK: vm.abs.f32
    // CHECK: vm.neg.f32
    // CHECK: vm.select.f32
    // CHECK: vm.add.f32
    // CHECK: vm.select.f32
    %result = arith.remf %lhs, %rhs : f32
    return %result : f32
  }
}

// -----

// CHECK-LABEL: @truncating_remainder_f64
module @truncating_remainder_f64 {
  func.func @fn(%lhs: f64, %rhs: f64) -> f64 {
    // CHECK: vm.rem.f64
    // CHECK: vm.abs.f64
    // CHECK: vm.neg.f64
    // CHECK: vm.select.f64
    // CHECK: vm.add.f64
    // CHECK: vm.select.f64
    %result = arith.remf %lhs, %rhs : f64
    return %result : f64
  }
}

// -----

// CHECK-LABEL: @numeric_max_f32
module @numeric_max_f32 {
  // CHECK: vm.func private @fn(%[[LHS:.+]]: f32, %[[RHS:.+]]: f32)
  func.func @fn(%lhs: f32, %rhs: f32) -> f32 {
    // CHECK: %[[MAX:.+]] = vm.max.f32 %[[LHS]], %[[RHS]]
    // CHECK: %[[RHS_NAN:.+]] = vm.cmp.nan.f32 %[[RHS]]
    // CHECK: %[[KEEP_LHS:.+]] = vm.select.f32 %[[RHS_NAN]], %[[LHS]], %[[MAX]]
    // CHECK: %[[LHS_NAN:.+]] = vm.cmp.nan.f32 %[[LHS]]
    // CHECK: vm.select.f32 %[[LHS_NAN]], %[[RHS]], %[[KEEP_LHS]]
    %result = arith.maxnumf %lhs, %rhs : f32
    return %result : f32
  }
}

// -----

// CHECK-LABEL: @numeric_min_f64
module @numeric_min_f64 {
  // CHECK: vm.func private @fn(%[[LHS:.+]]: f64, %[[RHS:.+]]: f64)
  func.func @fn(%lhs: f64, %rhs: f64) -> f64 {
    // CHECK: %[[MIN:.+]] = vm.min.f64 %[[LHS]], %[[RHS]]
    // CHECK: %[[RHS_NAN:.+]] = vm.cmp.nan.f64 %[[RHS]]
    // CHECK: %[[KEEP_LHS:.+]] = vm.select.f64 %[[RHS_NAN]], %[[LHS]], %[[MIN]]
    // CHECK: %[[LHS_NAN:.+]] = vm.cmp.nan.f64 %[[LHS]]
    // CHECK: vm.select.f64 %[[LHS_NAN]], %[[RHS]], %[[KEEP_LHS]]
    %result = arith.minnumf %lhs, %rhs : f64
    return %result : f64
  }
}
