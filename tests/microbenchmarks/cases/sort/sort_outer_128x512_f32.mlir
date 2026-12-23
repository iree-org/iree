// 512 independent descending sorts of 128 f32 values each, sorting along the
// outer dimension (strided access to each sorted column).
//
// The runner only feeds splat inputs, which would make every sort trivial, so
// the keys are generated in the function: an integer hash of the element index
// and the %seed argument (uniform in [0, 1) for f32, full range for i32). The
// generator is O(n); sort/datagen_1d_4420_f32 measures it alone.

func.func @sort_outer_128x512_f32(%seed: i32) -> tensor<128x512xf32> {
  %keys_e = tensor.empty() : tensor<128x512xf32>
  %keys = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      outs(%keys_e : tensor<128x512xf32>) {
  ^bb0(%o: f32):
    %i0 = linalg.index 0 : index
    %c1 = arith.constant 512 : index
    %m1 = arith.muli %i0, %c1 : index
    %i1 = linalg.index 1 : index
    %l1 = arith.addi %m1, %i1 : index
    %ii = arith.index_cast %l1 : index to i32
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
    %s8 = arith.constant 8 : i32
    %hm = arith.shrui %h, %s8 : i32
    %hf = arith.uitofp %hm : i32 to f32
    %sc = arith.constant 5.9604645e-08 : f32
    %v = arith.mulf %hf, %sc : f32
    linalg.yield %v : f32
  } -> tensor<128x512xf32>
  %init = tensor.empty() : tensor<128x512xf32>
  %sorted = iree_linalg_ext.sort dimension(0)
      ins(%keys : tensor<128x512xf32>) outs(%init : tensor<128x512xf32>) {
  ^bb0(%a: f32, %b: f32):
    %c = arith.cmpf ogt, %a, %b : f32
    iree_linalg_ext.yield %c : i1
  } -> tensor<128x512xf32>
  return %sorted : tensor<128x512xf32>
}
