// RUN: iree-opt --split-input-file --verify-diagnostics --iree-codegen-convert-unsupported-float-to-int-buffers='include-f64=true' %s

func.func @negative_arithmetic(%a: f64, %b: f64) -> f64 {
  // expected-error@+1 {{f64 storage conversion requires arithmetic and unsupported storage operations to be lowered first}}
  %sum = arith.addf %a, %b : f64
  return %sum : f64
}

// -----

// An atomic add observes floating-point values, so retyping it as an integer
// operation would change the result despite its storage-shaped operands.
func.func @negative_atomic_add(%buffer: memref<1xf64>, %value: f64) {
  %zero = arith.constant 0 : index
  // expected-error@+1 {{f64 storage conversion requires arithmetic and unsupported storage operations to be lowered first}}
  %old = memref.atomic_rmw addf %value, %buffer[%zero] : (f64, memref<1xf64>) -> f64
  return
}

// -----

// Retyping a declaration would silently change an external calling convention.
// expected-error@+1 {{f64 storage conversion requires arithmetic and unsupported storage operations to be lowered first}}
func.func private @negative_external(f64) -> f64

// -----

// Complex tensor elements cannot become vector elements before bufferisation.
func.func @negative_complex_tensor(%value: tensor<2xcomplex<f64>>) -> tensor<2xcomplex<f64>> {
  // expected-error@+1 {{f64 storage conversion requires arithmetic and unsupported storage operations to be lowered first}}
  return %value : tensor<2xcomplex<f64>>
}
