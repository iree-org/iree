// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=64},cse)' --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: @zext_i1_i32
module @zext_i1_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i1) -> i32 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 1
    // CHECK: vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    %0 = arith.extui %arg0 : i1 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @zext_i8_i32
module @zext_i8_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> i32 {
    // CHECK: vm.ext.i8.i32.u %[[ARG0]] : i32 -> i32
    %0 = arith.extui %arg0 : i8 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @zext_i16_i32
module @zext_i16_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i16) -> i32 {
    // CHECK: vm.ext.i16.i32.u %[[ARG0]] : i32 -> i32
    %0 = arith.extui %arg0 : i16 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @zext_i1_i64
module @zext_i1_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i1) -> i64 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 1
    // CHECK: %[[MASKED:.+]] = vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    // CHECK: vm.ext.i32.i64.u %[[MASKED]] : i32 -> i64
    %0 = arith.extui %arg0 : i1 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @zext_i4_i32
module @zext_i4_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i4) -> i32 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 15
    // CHECK: vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    %0 = arith.extui %arg0 : i4 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @zext_i4_i64
module @zext_i4_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i4) -> i64 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 15
    // CHECK: %[[MASKED:.+]] = vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    // CHECK: vm.ext.i32.i64.u %[[MASKED]] : i32 -> i64
    %0 = arith.extui %arg0 : i4 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @zext_i2_i32
module @zext_i2_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i2) -> i32 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 3
    // CHECK: vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    %0 = arith.extui %arg0 : i2 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @zext_i8_i64
module @zext_i8_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> i64 {
    // CHECK: vm.ext.i8.i64.u %[[ARG0]] : i32 -> i64
    %0 = arith.extui %arg0 : i8 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @zext_i16_i64
module @zext_i16_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i16) -> i64 {
    // CHECK: vm.ext.i16.i64.u %[[ARG0]] : i32 -> i64
    %0 = arith.extui %arg0 : i16 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @zext_i32_i64
module @zext_i32_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i64 {
    // CHECK: vm.ext.i32.i64.u %[[ARG0]] : i32 -> i64
    %0 = arith.extui %arg0 : i32 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @sext_i1_i32
module @sext_i1_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i1) -> i32 {
    // CHECK: %[[SHIFT:.+]] = vm.const.i32 31
    // CHECK: %[[SIGN:.+]] = vm.shl.i32 %[[ARG0]], %[[SHIFT]]
    // CHECK: %[[SIGNED:.+]] = vm.shr.i32.s %[[SIGN]], %[[SHIFT]]
    // CHECK: vm.return %[[SIGNED]] : i32
    %0 = arith.extsi %arg0 : i1 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @sext_i4_i32
module @sext_i4_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i4) -> i32 {
    // CHECK: %[[SHIFT:.+]] = vm.const.i32 28
    // CHECK: %[[SHL:.+]] = vm.shl.i32 %[[ARG0]], %[[SHIFT]] : i32
    // CHECK: vm.shr.i32.s %[[SHL]], %[[SHIFT]] : i32
    %0 = arith.extsi %arg0 : i4 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @sext_i4_i64
module @sext_i4_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i4) -> i64 {
    // CHECK: %[[SHIFT:.+]] = vm.const.i32 28
    // CHECK: %[[SHL:.+]] = vm.shl.i32 %[[ARG0]], %[[SHIFT]] : i32
    // CHECK: %[[SHR:.+]] = vm.shr.i32.s %[[SHL]], %[[SHIFT]] : i32
    // CHECK: vm.ext.i32.i64.s %[[SHR]] : i32 -> i64
    %0 = arith.extsi %arg0 : i4 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @sext_i2_i32
module @sext_i2_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i2) -> i32 {
    // CHECK: %[[SHIFT:.+]] = vm.const.i32 30
    // CHECK: %[[SHL:.+]] = vm.shl.i32 %[[ARG0]], %[[SHIFT]] : i32
    // CHECK: vm.shr.i32.s %[[SHL]], %[[SHIFT]] : i32
    %0 = arith.extsi %arg0 : i2 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @sext_i8_i32
module @sext_i8_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> i32 {
    // CHECK: vm.ext.i8.i32.s %[[ARG0]] : i32 -> i32
    %0 = arith.extsi %arg0 : i8 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @sext_i16_i32
module @sext_i16_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i16) -> i32 {
    // CHECK: vm.ext.i16.i32.s %[[ARG0]] : i32 -> i32
    %0 = arith.extsi %arg0 : i16 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @sext_i1_i64
module @sext_i1_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i1) -> i64 {
    // CHECK: %[[SHIFT:.+]] = vm.const.i32 31
    // CHECK: %[[SIGN:.+]] = vm.shl.i32 %[[ARG0]], %[[SHIFT]]
    // CHECK: %[[SIGNED:.+]] = vm.shr.i32.s %[[SIGN]], %[[SHIFT]]
    // CHECK: vm.ext.i32.i64.s %[[SIGNED]] : i32 -> i64
    %0 = arith.extsi %arg0 : i1 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @sext_i8_i64
module @sext_i8_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> i64 {
    // CHECK: vm.ext.i8.i64.s %[[ARG0]] : i32 -> i64
    %0 = arith.extsi %arg0 : i8 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @sext_i16_i64
module @sext_i16_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i16) -> i64 {
    // CHECK: vm.ext.i16.i64.s %[[ARG0]] : i32 -> i64
    %0 = arith.extsi %arg0 : i16 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @sext_i32_i64
module @sext_i32_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i64 {
    // CHECK: vm.ext.i32.i64.s %[[ARG0]] : i32 -> i64
    %0 = arith.extsi %arg0 : i32 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @trunc_i32_i1
module @trunc_i32_i1 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i1 {
    // CHECK-DAG: %[[MASK:.+]] = vm.const.i32 1
    // CHECK: vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    %0 = arith.trunci %arg0 : i32 to i1
    return %0 : i1
  }
}

// -----

// CHECK-LABEL: @trunc_i32_i4
module @trunc_i32_i4 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i4 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 15
    // CHECK: vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    %0 = arith.trunci %arg0 : i32 to i4
    return %0 : i4
  }
}

// -----

// CHECK-LABEL: @trunc_i32_i2
module @trunc_i32_i2 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i2 {
    // CHECK: %[[MASK:.+]] = vm.const.i32 3
    // CHECK: vm.and.i32 %[[ARG0]], %[[MASK]] : i32
    %0 = arith.trunci %arg0 : i32 to i2
    return %0 : i2
  }
}

// -----

// CHECK-LABEL: @trunc_i32_i8
module @trunc_i32_i8 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i8 {
    // CHECK: vm.trunc.i32.i8 %[[ARG0]] : i32 -> i32
    %0 = arith.trunci %arg0 : i32 to i8
    return %0 : i8
  }
}

// -----

// CHECK-LABEL: @trunc_i32_i16
module @trunc_i32_i16 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> i16 {
    // CHECK: vm.trunc.i32.i16 %[[ARG0]] : i32 -> i32
    %0 = arith.trunci %arg0 : i32 to i16
    return %0 : i16
  }
}

// -----

// CHECK-LABEL: @trunc_i64_i1
module @trunc_i64_i1 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> i1 {
    // CHECK-DAG: %[[TRUNC:.+]] = vm.trunc.i64.i32 %[[ARG0]] : i64 -> i32
    // CHECK-DAG: %[[MASK:.+]] = vm.const.i32 1
    // CHECK: vm.and.i32 %[[TRUNC]], %[[MASK]] : i32
    %0 = arith.trunci %arg0 : i64 to i1
    return %0 : i1
  }
}

// -----

// CHECK-LABEL: @trunc_i64_i4
module @trunc_i64_i4 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> i4 {
    // CHECK-DAG: %[[TRUNC:.+]] = vm.trunc.i64.i32 %[[ARG0]] : i64 -> i32
    // CHECK-DAG: %[[MASK:.+]] = vm.const.i32 15
    // CHECK: vm.and.i32 %[[TRUNC]], %[[MASK]] : i32
    %0 = arith.trunci %arg0 : i64 to i4
    return %0 : i4
  }
}

// -----

// CHECK-LABEL: @trunc_i64_i2
module @trunc_i64_i2 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> i2 {
    // CHECK-DAG: %[[TRUNC:.+]] = vm.trunc.i64.i32 %[[ARG0]] : i64 -> i32
    // CHECK-DAG: %[[MASK:.+]] = vm.const.i32 3
    // CHECK: vm.and.i32 %[[TRUNC]], %[[MASK]] : i32
    %0 = arith.trunci %arg0 : i64 to i2
    return %0 : i2
  }
}

// -----

// CHECK-LABEL: @trunc_i64_i8
module @trunc_i64_i8 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> i8 {
    // CHECK: vm.trunc.i64.i8 %[[ARG0]] : i64 -> i32
    %0 = arith.trunci %arg0 : i64 to i8
    return %0 : i8
  }
}

// -----

// CHECK-LABEL: @trunc_i64_i16
module @trunc_i64_i16 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> i16 {
    // CHECK: vm.trunc.i64.i16 %[[ARG0]] : i64 -> i32
    %0 = arith.trunci %arg0 : i64 to i16
    return %0 : i16
  }
}

// -----

// CHECK-LABEL: @trunc_i64_i32
module @trunc_i64_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> i32 {
    // CHECK: vm.trunc.i64.i32 %[[ARG0]] : i64 -> i32
    %0 = arith.trunci %arg0 : i64 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @sitofp_i8_f32
module @sitofp_i8_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> f32 {
    // CHECK: %[[X:.*]] = vm.ext.i8.i32.s %[[ARG0]]
    // CHECK: vm.cast.si32.f32 %[[X]] : i32 -> f32
    %0 = arith.sitofp %arg0 : i8 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @sitofp_i64_f32
module @sitofp_i64_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> f32 {
    // CHECK: vm.cast.si64.f32 %[[ARG0]] : i64 -> f32
    %0 = arith.sitofp %arg0 : i64 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @uitofp_i8_f32
module @uitofp_i8_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> f32 {
    // CHECK: %[[X:.*]] = vm.ext.i8.i32.u %[[ARG0]]
    // CHECK: vm.cast.ui32.f32 %[[X]] : i32 -> f32
    %0 = arith.uitofp %arg0 : i8 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @uitofp_i32_f32
module @uitofp_i32_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> f32 {
    // CHECK: vm.cast.ui32.f32 %[[ARG0]] : i32 -> f32
    %0 = arith.uitofp %arg0 : i32 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @uitofp_i64_f32
module @uitofp_i64_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i64)
  func.func @fn(%arg0: i64) -> f32 {
    // CHECK: vm.cast.ui64.f32 %[[ARG0]] : i64 -> f32
    %0 = arith.uitofp %arg0 : i64 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @fptosi_fp32_i8
module @fptosi_fp32_i8 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i8 {
    // CHECK: %[[CEIL:.+]] = vm.ceil.f32 %[[ARG0]] : f32
    // CHECK: %[[FLOOR:.+]] = vm.floor.f32 %[[ARG0]] : f32
    // CHECK: %[[TRUNC:.+]] = vm.select.f32 %{{.+}}, %[[CEIL]], %[[FLOOR]] : f32
    // CHECK: vm.cast.f32.si32 %[[TRUNC]] : f32 -> i32
    %0 = arith.fptosi %arg0 : f32 to i8
    return %0 : i8
  }
}

// -----

// CHECK-LABEL: @fptosi_fp32_i32
module @fptosi_fp32_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i32 {
    // CHECK: %[[CEIL:.+]] = vm.ceil.f32 %[[ARG0]] : f32
    // CHECK: %[[FLOOR:.+]] = vm.floor.f32 %[[ARG0]] : f32
    // CHECK: %[[TRUNC:.+]] = vm.select.f32 %{{.+}}, %[[CEIL]], %[[FLOOR]] : f32
    // CHECK: vm.cast.f32.si32 %[[TRUNC]] : f32 -> i32
    %0 = arith.fptosi %arg0 : f32 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @fptosi_fp32_i64
module @fptosi_fp32_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i64 {
    // CHECK: %[[CEIL:.+]] = vm.ceil.f32 %[[ARG0]] : f32
    // CHECK: %[[FLOOR:.+]] = vm.floor.f32 %[[ARG0]] : f32
    // CHECK: %[[TRUNC:.+]] = vm.select.f32 %{{.+}}, %[[CEIL]], %[[FLOOR]] : f32
    // CHECK: vm.cast.f32.si64 %[[TRUNC]] : f32 -> i64
    %0 = arith.fptosi %arg0 : f32 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @fptoui_fp32_i8
module @fptoui_fp32_i8 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i8 {
    // CHECK: %[[CEIL:.+]] = vm.ceil.f32 %[[ARG0]] : f32
    // CHECK: %[[FLOOR:.+]] = vm.floor.f32 %[[ARG0]] : f32
    // CHECK: %[[TRUNC:.+]] = vm.select.f32 %{{.+}}, %[[CEIL]], %[[FLOOR]] : f32
    // CHECK: vm.cast.f32.ui32 %[[TRUNC]] : f32 -> i32
    %0 = arith.fptoui %arg0 : f32 to i8
    return %0 : i8
  }
}

// -----

// CHECK-LABEL: @fptoui_fp32_i32
module @fptoui_fp32_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i32 {
    // CHECK: %[[CEIL:.+]] = vm.ceil.f32 %[[ARG0]] : f32
    // CHECK: %[[FLOOR:.+]] = vm.floor.f32 %[[ARG0]] : f32
    // CHECK: %[[TRUNC:.+]] = vm.select.f32 %{{.+}}, %[[CEIL]], %[[FLOOR]] : f32
    // CHECK: vm.cast.f32.ui32 %[[TRUNC]] : f32 -> i32
    %0 = arith.fptoui %arg0 : f32 to i32
    return %0 : i32
  }
}

// -----

// CHECK-LABEL: @fptoui_fp32_i64
module @fptoui_fp32_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i64 {
    // CHECK: %[[CEIL:.+]] = vm.ceil.f32 %[[ARG0]] : f32
    // CHECK: %[[FLOOR:.+]] = vm.floor.f32 %[[ARG0]] : f32
    // CHECK: %[[TRUNC:.+]] = vm.select.f32 %{{.+}}, %[[CEIL]], %[[FLOOR]] : f32
    // CHECK: vm.cast.f32.ui64 %[[TRUNC]] : f32 -> i64
    %0 = arith.fptoui %arg0 : f32 to i64
    return %0 : i64
  }
}

// -----

// CHECK-LABEL: @extf_f32_f64
module @extf_f32_f64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> f64 {
    // CHECK: ext.f32.f64 %[[ARG0]] : f32 -> f64
    %0 = arith.extf %arg0 : f32 to f64
    return %0 : f64
  }
}

// -----

// CHECK-LABEL: @bitcast_i32_f32
module @bitcast_i32_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> f32 {
    // CHECK: vm.bitcast.i32.f32 %[[ARG0]] : i32 -> f32
    %0 = arith.bitcast %arg0 : i32 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @bitcast_f32_i32
module @bitcast_f32_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f32)
  func.func @fn(%arg0: f32) -> i32 {
    // CHECK: vm.bitcast.f32.i32 %[[ARG0]] : f32 -> i32
    %0 = arith.bitcast %arg0 : f32 to i32
    return %0 : i32
  }
}

// -----

// Both f16 and bf16 convert to i32 in VM, so bitcast is a no-op.
// CHECK-LABEL: @bitcast_f16_bf16
module @bitcast_f16_bf16 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: f16) -> bf16 {
    // CHECK: vm.return %[[ARG0]] : i32
    %0 = arith.bitcast %arg0 : f16 to bf16
    return %0 : bf16
  }
}

// -----

// Both f8E5M2FNUZ and i8 convert to i32 in VM, so bitcast is a no-op.
// CHECK-LABEL: @bitcast_f8_i8
module @bitcast_f8_i8 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: f8E5M2FNUZ) -> i8 {
    // CHECK: vm.return %[[ARG0]] : i32
    %0 = arith.bitcast %arg0 : f8E5M2FNUZ to i8
    return %0 : i8
  }
}

// -----

// Both i8 and f8E5M2FNUZ convert to i32 in VM, so bitcast is a no-op.
// CHECK-LABEL: @bitcast_i8_f8
module @bitcast_i8_f8 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> f8E5M2FNUZ {
    // CHECK: vm.return %[[ARG0]] : i32
    %0 = arith.bitcast %arg0 : i8 to f8E5M2FNUZ
    return %0 : f8E5M2FNUZ
  }
}

// -----

// CHECK-LABEL: @sitofp_i32_f64
module @sitofp_i32_f64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> f64 {
    // CHECK: %[[EXT:.*]] = vm.ext.i32.i64.s %[[ARG0]] : i32 -> i64
    // CHECK: vm.cast.si64.f64 %[[EXT]] : i64 -> f64
    %0 = arith.sitofp %arg0 : i32 to f64
    return %0 : f64
  }
}

// -----

// CHECK-LABEL: @sitofp_i8_f64
module @sitofp_i8_f64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> f64 {
    // CHECK: %[[EXT:.*]] = vm.ext.i8.i64.s %[[ARG0]] : i32 -> i64
    // CHECK: vm.cast.si64.f64 %[[EXT]] : i64 -> f64
    %0 = arith.sitofp %arg0 : i8 to f64
    return %0 : f64
  }
}

// -----

// CHECK-LABEL: @uitofp_i32_f64
module @uitofp_i32_f64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i32) -> f64 {
    // CHECK: %[[EXT:.*]] = vm.ext.i32.i64.u %[[ARG0]] : i32 -> i64
    // CHECK: vm.cast.ui64.f64 %[[EXT]] : i64 -> f64
    %0 = arith.uitofp %arg0 : i32 to f64
    return %0 : f64
  }
}

// -----

// CHECK-LABEL: @uitofp_i8_f64
module @uitofp_i8_f64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: i32)
  func.func @fn(%arg0: i8) -> f64 {
    // CHECK: %[[EXT:.*]] = vm.ext.i8.i64.u %[[ARG0]] : i32 -> i64
    // CHECK: vm.cast.ui64.f64 %[[EXT]] : i64 -> f64
    %0 = arith.uitofp %arg0 : i8 to f64
    return %0 : f64
  }
}

// -----

// CHECK-LABEL: @truncf_f64_f32
module @truncf_f64_f32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f64)
  // CHECK: vm.trunc.f64.f32 %[[ARG0]] : f64 -> f32
  func.func @fn(%arg0: f64) -> f32 {
    %0 = arith.truncf %arg0 : f64 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @truncf_f64_f32_rne
module @truncf_f64_f32_rne {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f64)
  // CHECK: vm.trunc.f64.f32 %[[ARG0]] : f64 -> f32
  func.func @fn(%arg0: f64) -> f32 {
    %0 = arith.truncf %arg0 to_nearest_even : f64 to f32
    return %0 : f32
  }
}

// -----

// CHECK-LABEL: @fptosi_fp64_i32
module @fptosi_fp64_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f64)
  func.func @fn(%arg0: f64) -> i32 {
    // CHECK: vm.ceil.f64 %[[ARG0]]
    // CHECK: vm.floor.f64 %[[ARG0]]
    // CHECK: %[[TRUNC:.+]] = vm.select.f64
    // CHECK: %[[INTEGER:.+]] = vm.cast.f64.si64 %[[TRUNC]] : f64 -> i64
    // CHECK: vm.trunc.i64.i32 %[[INTEGER]]
    %result = arith.fptosi %arg0 : f64 to i32
    return %result : i32
  }
}

// -----

// CHECK-LABEL: @fptosi_fp64_i64
module @fptosi_fp64_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f64)
  func.func @fn(%arg0: f64) -> i64 {
    // CHECK: vm.ceil.f64 %[[ARG0]]
    // CHECK: vm.floor.f64 %[[ARG0]]
    // CHECK: %[[TRUNC:.+]] = vm.select.f64
    // CHECK: %[[INTEGER:.+]] = vm.cast.f64.si64 %[[TRUNC]] : f64 -> i64
    %result = arith.fptosi %arg0 : f64 to i64
    return %result : i64
  }
}

// -----

// CHECK-LABEL: @fptoui_fp64_i32
module @fptoui_fp64_i32 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f64)
  func.func @fn(%arg0: f64) -> i32 {
    // CHECK: vm.ceil.f64 %[[ARG0]]
    // CHECK: vm.floor.f64 %[[ARG0]]
    // CHECK: %[[TRUNC:.+]] = vm.select.f64
    // CHECK: %[[INTEGER:.+]] = vm.cast.f64.ui64 %[[TRUNC]] : f64 -> i64
    // CHECK: vm.trunc.i64.i32 %[[INTEGER]]
    %result = arith.fptoui %arg0 : f64 to i32
    return %result : i32
  }
}

// -----

// The signed cast behind vm.cast.f64.ui64 converts values from 2^63 up
// after they drop 2^63.
// CHECK-LABEL: @fptoui_fp64_i64
module @fptoui_fp64_i64 {
  // CHECK: vm.func private @fn(%[[ARG0:.+]]: f64)
  func.func @fn(%arg0: f64) -> i64 {
    // CHECK: vm.ceil.f64 %[[ARG0]]
    // CHECK: vm.floor.f64 %[[ARG0]]
    // CHECK: %[[TRUNC:.+]] = vm.select.f64
    // CHECK: %[[LIMIT:.+]] = vm.const.f64 9.2233720368547758E+18
    // CHECK: %[[UPPER:.+]] = vm.cmp.lte.f64.o %[[LIMIT]], %[[TRUNC]]
    // CHECK: %[[DROPPED:.+]] = vm.sub.f64 %[[TRUNC]], %[[LIMIT]]
    // CHECK: %[[LOW:.+]] = vm.select.f64 %[[UPPER]], %[[DROPPED]], %[[TRUNC]]
    // CHECK: %[[INTEGER:.+]] = vm.cast.f64.ui64 %[[LOW]] : f64 -> i64
    // CHECK: %[[RESTORED:.+]] = vm.xor.i64 %[[INTEGER]]
    // CHECK: vm.select.i64 %[[UPPER]], %[[RESTORED]], %[[INTEGER]]
    %result = arith.fptoui %arg0 : f64 to i64
    return %result : i64
  }
}

// -----

// i1 addition can leave a carry in the register, so nonzero is not its sign.
// CHECK-LABEL: @i1_carry_sign
func.func @i1_carry_sign(%a: i1, %b: i1) -> i32 {
  // CHECK: %[[SUM:.+]] = vm.add.i32
  // CHECK: %[[SHIFT:.+]] = vm.const.i32 31
  // CHECK: %[[ISOLATED:.+]] = vm.shl.i32 %[[SUM]], %[[SHIFT]]
  // CHECK: vm.shr.i32.s %[[ISOLATED]], %[[SHIFT]]
  %sum = arith.addi %a, %b : i1
  %sign = arith.extsi %sum : i1 to i32
  return %sign : i32
}

// -----

// Widths admitted into i32 registers use the same low-bit cast contract.
// CHECK-LABEL: @integer_i7_casts
func.func @integer_i7_casts(%a: i7, %b: i32) -> (i32, i64, i7) {
  // CHECK: %[[MASK:.+]] = vm.const.i32 127
  // CHECK: %[[ZERO:.+]] = vm.and.i32 %{{.+}}, %[[MASK]]
  // CHECK: %[[SHIFT:.+]] = vm.const.i32 25
  // CHECK: %[[SIGN:.+]] = vm.shl.i32 %{{.+}}, %[[SHIFT]]
  // CHECK: %[[SIGNED:.+]] = vm.shr.i32.s %[[SIGN]], %[[SHIFT]]
  // CHECK: vm.ext.i32.i64.s %[[SIGNED]]
  // CHECK: vm.and.i32 %{{.+}}, %[[MASK]]
  %zero = arith.extui %a : i7 to i32
  %sign = arith.extsi %a : i7 to i64
  %low = arith.trunci %b : i32 to i7
  return %zero, %sign, %low : i32, i64, i7
}
