// RUN: iree-opt --split-input-file --iree-vmvx-conversion --verify-diagnostics %s

// Only internal direct calls may change a complex scalar ABI.

// expected-error @+1 {{cannot decompose an external complex scalar ABI}}
func.func private @external_complex(complex<f32>) -> complex<f32>

// -----

// HAL-to-VMVX conversion rejects a public signature with I/O first.
// expected-error @+1 {{exported functions must have no I/O}}
func.func @public_complex(%value: complex<f32>) -> f32 {
  %real = complex.re %value : complex<f32>
  return %real : f32
}

// -----

// expected-error @+1 {{complex function must have only direct calls}}
func.func private @indirect_complex(%value: complex<f32>) -> f32 {
  %real = complex.re %value : complex<f32>
  return %real : f32
}

func.func @take_indirect_complex() {
  %callee = func.constant @indirect_complex : (complex<f32>) -> f32
  return
}
