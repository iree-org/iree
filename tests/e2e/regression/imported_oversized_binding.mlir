// A 2x3xi8 tensor imported from a view longer than the tensor: the import ABI
// accepts storage past the tensor, and the binding owns the word its last byte
// shares. The second call replays with a shorter view.

util.func private @padded_view(%storage: tensor<2x8xi8>, %length: index) -> !hal.buffer_view {
  %view = hal.tensor.export %storage : tensor<2x8xi8> -> !hal.buffer_view
  %buffer = hal.buffer_view.buffer<%view : !hal.buffer_view> : !hal.buffer
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %type = hal.element_type<i8> : i32
  %encoding = hal.encoding_type<dense_row_major> : i32
  %padded = hal.buffer_view.create buffer(%buffer : !hal.buffer)[%c0, %length] shape([%c2, %c3]) type(%type) encoding(%encoding) : !hal.buffer_view
  util.return %padded : !hal.buffer_view
}

util.func private @add_imported(%view: !hal.buffer_view) -> tensor<2x3xi8> attributes {inlining_policy = #util.inline.never} {
  %lhs = hal.tensor.import %view : !hal.buffer_view -> tensor<2x3xi8>
  %rhs = util.unfoldable_constant dense<[[10, 20, 30], [40, 50, 60]]> : tensor<2x3xi8>
  %sum = arith.addi %lhs, %rhs : tensor<2x3xi8>
  util.return %sum : tensor<2x3xi8>
}

func.func @imported_oversized_binding() {
  %storage = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]]> : tensor<2x8xi8>
  %c16 = util.unfoldable_constant 16 : index
  %c12 = util.unfoldable_constant 12 : index
  %first = util.call @padded_view(%storage, %c16) : (tensor<2x8xi8>, index) -> !hal.buffer_view
  %first_sum = util.call @add_imported(%first) : (!hal.buffer_view) -> tensor<2x3xi8>
  check.expect_eq_const(%first_sum, dense<[[11, 22, 33], [44, 55, 66]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  %second = util.call @padded_view(%storage, %c12) : (tensor<2x8xi8>, index) -> !hal.buffer_view
  %second_sum = util.call @add_imported(%second) : (!hal.buffer_view) -> tensor<2x3xi8>
  check.expect_eq_const(%second_sum, dense<[[11, 22, 33], [44, 55, 66]]> : tensor<2x3xi8>) : tensor<2x3xi8>
  return
}
