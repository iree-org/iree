// RUN: iree-opt --split-input-file --iree-stablehlo-input-transformation-pipeline --verify-diagnostics %s

// CreateBuffer takes no operands, so a dynamic result has no source for its
// extents; no shape is invented.
func.func @create_buffer_dynamic_rows() -> tensor<?x3xf32> {
  // expected-error @+1 {{CreateBuffer needs a static result shape; it takes no extent operands}}
  %buffer = stablehlo.custom_call @CreateBuffer() {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : () -> memref<?x3xf32>
  %tensor = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<?x3xf32>) -> tensor<?x3xf32>
  return %tensor : tensor<?x3xf32>
}

// -----

func.func @create_buffer_dynamic_columns() -> tensor<4x?xi32> {
  // expected-error @+1 {{CreateBuffer needs a static result shape; it takes no extent operands}}
  %buffer = stablehlo.custom_call @CreateBuffer() {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : () -> memref<4x?xi32>
  %tensor = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4x?xi32>) -> tensor<4x?xi32>
  return %tensor : tensor<4x?xi32>
}
