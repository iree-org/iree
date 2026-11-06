// RUN: iree-opt --split-input-file --verify-diagnostics --iree-stablehlo-convert-buffers-to-hal %s

func.func private @pure_allocation() -> memref<4xi32> {
  // expected-error @+1 {{mutable buffer targets require has_side_effect = true}}
  %buffer = stablehlo.custom_call @CreateBuffer() {api_version = 4 : i32, backend_config = {}} : () -> memref<4xi32>
  return %buffer : memref<4xi32>
}

// -----

func.func private @pure_pin(%input: tensor<4xi32>) -> memref<4xi32> {
  // expected-error @+1 {{mutable buffer targets require has_side_effect = true}}
  %buffer = stablehlo.custom_call @Pin(%input) {api_version = 4 : i32, backend_config = {}} : (tensor<4xi32>) -> memref<4xi32>
  return %buffer : memref<4xi32>
}

// -----

func.func private @pure_snapshot(%buffer: memref<4xi32>) -> tensor<4xi32> {
  // expected-error @+1 {{mutable buffer targets require has_side_effect = true}}
  %result = stablehlo.custom_call @Unpin(%buffer) {api_version = 4 : i32, backend_config = {}, has_side_effect = false} : (memref<4xi32>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}
