// Baseline: only the key generator used by the sort cases (no sort). Subtract
// it from sort_1d_4420_* times when they get close to it.

func.func @datagen_1d_4420_f32(%seed: i32) -> tensor<4420xf32> {
  %keys_e = tensor.empty() : tensor<4420xf32>
  %keys = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      outs(%keys_e : tensor<4420xf32>) {
  ^bb0(%o: f32):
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
    %s8 = arith.constant 8 : i32
    %hm = arith.shrui %h, %s8 : i32
    %hf = arith.uitofp %hm : i32 to f32
    %sc = arith.constant 5.9604645e-08 : f32
    %v = arith.mulf %hf, %sc : f32
    linalg.yield %v : f32
  } -> tensor<4420xf32>
  return %keys : tensor<4420xf32>
}
