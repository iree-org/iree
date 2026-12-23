// Descending sort of 4420 f32 values that are in ascending order (worst case
// for insertion-style algorithms).
//
// The runner only feeds splat inputs, which would make every sort trivial, so
// the keys are generated in the function: an integer hash of the element index
// and the %seed argument (uniform in [0, 1) for f32, full range for i32). The
// generator is O(n); sort/datagen_1d_4420_f32 measures it alone.

func.func @sort_1d_4420_f32_reversed(%seed: i32) -> tensor<4420xf32> {
  %keys_e = tensor.empty() : tensor<4420xf32>
  %keys = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      outs(%keys_e : tensor<4420xf32>) {
  ^bb0(%o: f32):
    %i0 = linalg.index 0 : index
    %ii = arith.index_cast %i0 : index to i32
    %h = arith.addi %ii, %seed : i32
    %v = arith.sitofp %h : i32 to f32
    linalg.yield %v : f32
  } -> tensor<4420xf32>
  %init = tensor.empty() : tensor<4420xf32>
  %sorted = iree_linalg_ext.sort dimension(0)
      ins(%keys : tensor<4420xf32>) outs(%init : tensor<4420xf32>) {
  ^bb0(%a: f32, %b: f32):
    %c = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %c : i1
  } -> tensor<4420xf32>
  return %sorted : tensor<4420xf32>
}
