func.func @pin_unpin_i32() {
  %input = util.unfoldable_constant dense<[-1, 0, 7, 2147483647]> : tensor<4xi32>
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<4xi32>) -> memref<4xi32>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4xi32>) -> tensor<4xi32>
  check.expect_eq_const(%output, dense<[-1, 0, 7, 2147483647]> : tensor<4xi32>) : tensor<4xi32>
  return
}


func.func private @pin_unpin_dynamic(%input: tensor<?xi32>) -> tensor<?xi32> attributes {no_inline} {
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<?xi32>) -> memref<?xi32>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<?xi32>) -> tensor<?xi32>
  return %output : tensor<?xi32>
}

func.func @pin_unpin_dynamic_caller() {
  %input = util.unfoldable_constant dense<[-1, 0, 7, 2147483647]> : tensor<4xi32>
  %dynamic_input = tensor.cast %input : tensor<4xi32> to tensor<?xi32>
  %dynamic_output = func.call @pin_unpin_dynamic(%dynamic_input) : (tensor<?xi32>) -> tensor<?xi32>
  %output = tensor.cast %dynamic_output : tensor<?xi32> to tensor<4xi32>
  check.expect_eq_const(%output, dense<[-1, 0, 7, 2147483647]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @pin_unpin_zero_sized() {
  %input = util.unfoldable_constant dense<> : tensor<0xi32>
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<0xi32>) -> memref<0xi32>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<0xi32>) -> tensor<0xi32>
  check.expect_eq_const(%output, dense<> : tensor<0xi32>) : tensor<0xi32>
  return
}

func.func private @shape_pin_refine(%input: tensor<?xi32>) -> tensor<4xi32> attributes {no_inline} {
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<?xi32>) -> memref<4xi32>
  %result = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4xi32>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}

func.func private @shape_unpin_refine(%input: tensor<?xi32>) -> tensor<4xi32> attributes {no_inline} {
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<?xi32>) -> memref<?xi32>
  %result = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<?xi32>) -> tensor<4xi32>
  return %result : tensor<4xi32>
}

func.func private @shape_relax(%input: tensor<4xi32>) -> tensor<?xi32> attributes {no_inline} {
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<4xi32>) -> memref<?xi32>
  %result = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<?xi32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}

func.func private @shape_unpin_relax(%input: tensor<4xi32>) -> tensor<?xi32> attributes {no_inline} {
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<4xi32>) -> memref<4xi32>
  %result = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4xi32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}

func.func private @shape_mixed(%input: tensor<?x3xi32>) -> tensor<2x?xi32> attributes {no_inline} {
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<?x3xi32>) -> memref<2x?xi32>
  %result = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<2x?xi32>) -> tensor<2x?xi32>
  return %result : tensor<2x?xi32>
}

func.func @pin_refines_dynamic_source() {
  %input = util.unfoldable_constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %dynamic_input = tensor.cast %input : tensor<4xi32> to tensor<?xi32>
  %result = func.call @shape_pin_refine(%dynamic_input) : (tensor<?xi32>) -> tensor<4xi32>
  check.expect_eq_const(%result, dense<[1, 2, 3, 4]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @unpin_refines_dynamic_source() {
  %input = util.unfoldable_constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %dynamic_input = tensor.cast %input : tensor<4xi32> to tensor<?xi32>
  %result = func.call @shape_unpin_refine(%dynamic_input) : (tensor<?xi32>) -> tensor<4xi32>
  check.expect_eq_const(%result, dense<[1, 2, 3, 4]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @relaxes_static_source_to_dynamic_buffer() {
  %input = util.unfoldable_constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %dynamic_result = func.call @shape_relax(%input) : (tensor<4xi32>) -> tensor<?xi32>
  %result = tensor.cast %dynamic_result : tensor<?xi32> to tensor<4xi32>
  check.expect_eq_const(%result, dense<[1, 2, 3, 4]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @unpin_relaxes_static_buffer_result() {
  %input = util.unfoldable_constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %dynamic_result = func.call @shape_unpin_relax(%input) : (tensor<4xi32>) -> tensor<?xi32>
  %result = tensor.cast %dynamic_result : tensor<?xi32> to tensor<4xi32>
  check.expect_eq_const(%result, dense<[1, 2, 3, 4]> : tensor<4xi32>) : tensor<4xi32>
  return
}

func.func @mixed_refined_and_dynamic_axes() {
  %input = util.unfoldable_constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  %dynamic_input = tensor.cast %input : tensor<2x3xi32> to tensor<?x3xi32>
  %dynamic_result = func.call @shape_mixed(%dynamic_input) : (tensor<?x3xi32>) -> tensor<2x?xi32>
  %result = tensor.cast %dynamic_result : tensor<2x?xi32> to tensor<2x3xi32>
  check.expect_eq_const(%result, dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>) : tensor<2x3xi32>
  return
}

func.func @pin_unpin_ui8() {
  %raw = util.unfoldable_constant dense<[-1, 0, -128, 7]> : tensor<4xi8>
  %input = stablehlo.bitcast_convert %raw : (tensor<4xi8>) -> tensor<4xui8>
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<4xui8>) -> memref<4xui8>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4xui8>) -> tensor<4xui8>
  %result = stablehlo.bitcast_convert %output : (tensor<4xui8>) -> tensor<4xi8>
  check.expect_eq_const(%result, dense<[-1, 0, -128, 7]> : tensor<4xi8>) : tensor<4xi8>
  return
}

func.func @pin_unpin_ui32() {
  %raw = util.unfoldable_constant dense<[-1, 0, -2147483648, 7]> : tensor<4xi32>
  %input = stablehlo.bitcast_convert %raw : (tensor<4xi32>) -> tensor<4xui32>
  %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<4xui32>) -> memref<4xui32>
  %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<4xui32>) -> tensor<4xui32>
  %zero = stablehlo.constant dense<0> : tensor<4xui32>
  %positive = stablehlo.compare GT, %output, %zero, UNSIGNED : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xi1>
  check.expect_eq_const(%positive, dense<[true, false, true, true]> : tensor<4xi1>) : tensor<4xi1>
  %result = stablehlo.bitcast_convert %output : (tensor<4xui32>) -> tensor<4xi32>
  check.expect_eq_const(%result, dense<[-1, 0, -2147483648, 7]> : tensor<4xi32>) : tensor<4xi32>
  return
}

  func.func @pin_unpin_complex_f32() {
    %real = util.unfoldable_constant dense<[1.0, -2.0]> : tensor<2xf32>
    %imag = util.unfoldable_constant dense<[3.0, -4.0]> : tensor<2xf32>
    %input = stablehlo.complex %real, %imag : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xcomplex<f32>>
    %buffer = stablehlo.custom_call @Pin(%input) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (tensor<2xcomplex<f32>>) -> memref<2xcomplex<f32>>
    %output = stablehlo.custom_call @Unpin(%buffer) {has_side_effect = true, api_version = 4 : i32, backend_config = {}} : (memref<2xcomplex<f32>>) -> tensor<2xcomplex<f32>>
    %out_real = stablehlo.real %output : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
    %out_imag = stablehlo.imag %output : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
    check.expect_eq_const(%out_real, dense<[1.0, -2.0]> : tensor<2xf32>) : tensor<2xf32>
    check.expect_eq_const(%out_imag, dense<[3.0, -4.0]> : tensor<2xf32>) : tensor<2xf32>
    return
  }

// Identical pin operands still produce independent writable allocations.
func.func @pin_copies_have_independent_storage() {
  %input = util.unfoldable_constant dense<[7, 11]> : tensor<2xi32>
  %first = stablehlo.custom_call @Pin(%input) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (tensor<2xi32>) -> memref<2xi32>
  %second = stablehlo.custom_call @Pin(%input) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (tensor<2xi32>) -> memref<2xi32>
  %zero = arith.constant 0 : index
  %updated = arith.constant 99 : i32
  memref.store %updated, %first[%zero] : memref<2xi32>
  %first_snapshot = stablehlo.custom_call @Unpin(%first) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (memref<2xi32>) -> tensor<2xi32>
  %second_snapshot = stablehlo.custom_call @Unpin(%second) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (memref<2xi32>) -> tensor<2xi32>
  check.expect_eq_const(%input, dense<[7, 11]> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%first_snapshot, dense<[99, 11]> : tensor<2xi32>) : tensor<2xi32>
  check.expect_eq_const(%second_snapshot, dense<[7, 11]> : tensor<2xi32>) : tensor<2xi32>
  return
}

// Two explicit allocations retain distinct identity even with equal types.
func.func @created_buffers_have_independent_storage() {
  %first = stablehlo.custom_call @CreateBuffer() {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : () -> memref<1xi32>
  %second = stablehlo.custom_call @CreateBuffer() {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : () -> memref<1xi32>
  %zero = arith.constant 0 : index
  %seven = arith.constant 7 : i32
  %eleven = arith.constant 11 : i32
  memref.store %seven, %first[%zero] : memref<1xi32>
  memref.store %eleven, %second[%zero] : memref<1xi32>
  %first_snapshot = stablehlo.custom_call @Unpin(%first) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (memref<1xi32>) -> tensor<1xi32>
  %second_snapshot = stablehlo.custom_call @Unpin(%second) {api_version = 4 : i32, backend_config = {}, has_side_effect = true} : (memref<1xi32>) -> tensor<1xi32>
  check.expect_eq_const(%first_snapshot, dense<7> : tensor<1xi32>) : tensor<1xi32>
  check.expect_eq_const(%second_snapshot, dense<11> : tensor<1xi32>) : tensor<1xi32>
  return
}
