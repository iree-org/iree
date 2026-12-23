// Stable sort (is_stable): 4420 i32 values. Equal integers cannot be told apart, so the
// compiler is free to use an unstable algorithm.
//
// The runner only feeds splat inputs, which would make every sort trivial, so
// the keys are generated in the function: an integer hash of the element index
// and the %seed argument (uniform in [0, 1) for f32, full range for i32). The
// generator is O(n); sort/datagen_1d_4420_f32 measures it alone.

func.func @stable_sort_1d_4420_i32(%seed: i32) -> tensor<4420xi32> {
  %keys_e = tensor.empty() : tensor<4420xi32>
  %keys = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      outs(%keys_e : tensor<4420xi32>) {
  ^bb0(%o: i32):
    %i0 = linalg.index 0 : index
    %ii = arith.index_cast %i0 : index to i32
    %k1 = arith.constant -1640531535 : i32
    %k2 = arith.constant -2048144789 : i32
    %s15 = arith.constant 15 : i32
    %s13 = arith.constant 13 : i32
    %h0 = arith.muli %ii, %k1 : i32
    %h1 = arith.addi %h0, %seed : i32
    %h2s = arith.shrui %h1, %s15 : i32
    %h2 = arith.xori %h1, %h2s : i32
    %h3 = arith.muli %h2, %k2 : i32
    %h4s = arith.shrui %h3, %s13 : i32
    %h = arith.xori %h3, %h4s : i32
    linalg.yield %h : i32
  } -> tensor<4420xi32>
  %init = tensor.empty() : tensor<4420xi32>
  %sorted = iree_linalg_ext.sort dimension(0) is_stable(true)
      ins(%keys : tensor<4420xi32>) outs(%init : tensor<4420xi32>) {
  ^bb0(%a: i32, %b: i32):
    %c = arith.cmpi slt, %a, %b : i32
    iree_linalg_ext.yield %c : i1
  } -> tensor<4420xi32>
  return %sorted : tensor<4420xi32>
}
