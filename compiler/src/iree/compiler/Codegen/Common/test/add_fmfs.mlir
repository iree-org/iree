// RUN: iree-opt -iree-codegen-add-fast-math-flags --split-input-file %s | FileCheck %s

// CHECK-LABEL: llvm.func @add_fastmath_flags
llvm.func @add_fastmath_flags() -> f32 {
  %c3 = llvm.mlir.constant(3.000000e+00 : f32) : f32
  %c6 = llvm.mlir.constant(6.000000e+00 : f32) : f32
  %mul = llvm.fmul %c3, %c3 : f32
  %add = llvm.fadd %mul, %c6 : f32
  llvm.return %add : f32
}

// CHECK: llvm.fmul %{{.*}}, %{{.*}} fastmath<contract> : f32
// CHECK: llvm.fadd %{{.*}}, %{{.*}} fastmath<contract> : f32

// -----

// CHECK-LABEL: llvm.func @preserve_fastmath_flags
llvm.func @preserve_fastmath_flags(%lhs: f32, %rhs: f32) -> f32 {
  // CHECK: llvm.fadd %{{.*}}, %{{.*}} fastmath<contract, reassoc> : f32
  %add = llvm.fadd %lhs, %rhs fastmath<reassoc> : f32
  // CHECK: llvm.fsub %{{.*}}, %{{.*}} fastmath<nnan, contract> : f32
  %sub = llvm.fsub %add, %rhs fastmath<nnan> : f32
  // CHECK: llvm.fmul %{{.*}}, %{{.*}} fastmath<nsz, contract> : f32
  %mul = llvm.fmul %sub, %lhs fastmath<nsz> : f32
  // CHECK: llvm.fneg %{{.*}} fastmath<fast> : f32
  %neg = llvm.fneg %mul fastmath<fast> : f32
  llvm.return %neg : f32
}
