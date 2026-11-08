// RUN: not iree-opt --pass-pipeline='builtin.module(iree-vm-conversion{index-bits=64})' %s 2>&1 | FileCheck %s

// The VM opcode has no configurable rounding mode.
// CHECK: error: failed to legalize operation 'arith.truncf'
module @trunc_toward_zero {
  func.func @fn(%input: f64) -> f32 {
    %result = arith.truncf %input toward_zero : f64 to f32
    return %result : f32
  }
}
