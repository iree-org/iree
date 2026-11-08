// RUN: iree-opt --verify-diagnostics --pass-pipeline='builtin.module(func.func(iree-spirv-emulate-i64))' %s

// Capability selection requires a declared target, including in standalone use.
// expected-error @+1 {{requires a GPU target for integer capability selection}}
func.func @negative_missing_target(%value: i64) -> i64 {
  return %value : i64
}
