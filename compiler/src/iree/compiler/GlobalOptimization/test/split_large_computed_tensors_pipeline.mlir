// RUN: iree-opt --iree-global-optimization-transformation-pipeline="data-tiling=true" --iree-global-opt-enable-early-materialization=false --iree-stream-resource-max-allocation-size=512 --verify-diagnostics %s | FileCheck %s

// This test ensures that the split happens before data tiling. Otherwise, the
// full tensors would have to be reconstructed for the encoding ops, and the
// split would no longer avoid large allocations.

util.func public @attention(%q: tensor<4x8x2xf32>, %k: tensor<4x2x8xf32>, %v: tensor<4x8x2xf32>) -> tensor<4x8x2xf32> {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x8x8xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%empty : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %scores = linalg.batch_matmul ins(%q, %k : tensor<4x8x2xf32>, tensor<4x2x8xf32>) outs(%fill : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %probs = linalg.softmax dimension(2) ins(%scores : tensor<4x8x8xf32>) outs(%empty : tensor<4x8x8xf32>) -> tensor<4x8x8xf32>
  %out_empty = tensor.empty() : tensor<4x8x2xf32>
  %out_fill = linalg.fill ins(%cst : f32) outs(%out_empty : tensor<4x8x2xf32>) -> tensor<4x8x2xf32>
  %out = linalg.batch_matmul ins(%probs, %v : tensor<4x8x8xf32>, tensor<4x8x2xf32>) outs(%out_fill : tensor<4x8x2xf32>) -> tensor<4x8x2xf32>
  util.return %out : tensor<4x8x2xf32>
}

// CHECK-LABEL: util.func public @attention
//   CHECK-NOT:   tensor<4x8x8x
//       CHECK:   iree_encoding.set_encoding {{.+}} : tensor<2x8x2xf32>
//   CHECK-NOT:   tensor<4x8x8x
//       CHECK:   linalg.softmax dimension(2) ins({{.+}} : tensor<2x8x8xf32>)
//   CHECK-NOT:   tensor<4x8x8x
//       CHECK:   linalg.softmax dimension(2) ins({{.+}} : tensor<2x8x8xf32>)
//   CHECK-NOT:   tensor<4x8x8x
//       CHECK:   util.return
