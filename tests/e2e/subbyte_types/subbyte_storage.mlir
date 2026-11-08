// Packed i2 and i4 storage whose rows, slices or updates end inside a byte.

func.func @add_i4_rows_end_inside_byte() {
  %lhs = util.unfoldable_constant dense<[[1, -2, 3, -4, 5], [-6, 7, -8, 0, 1], [2, 3, 4, 5, 6]]> : tensor<3x5xi4>
  %rhs = util.unfoldable_constant dense<[[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 2]]> : tensor<3x5xi4>
  %sum = stablehlo.add %lhs, %rhs : tensor<3x5xi4>
  %wide = stablehlo.convert %sum : (tensor<3x5xi4>) -> tensor<3x5xi32>
  check.expect_eq_const(%wide, dense<[[2, -1, 4, -3, 6], [-5, -8, -7, 1, 2], [3, 4, 5, 6, -8]]> : tensor<3x5xi32>) : tensor<3x5xi32>
  return
}

func.func @add_i4_constant_rows_end_inside_byte() {
  %lhs = stablehlo.constant dense<[[1, -2, 3, -4, 5], [-6, 7, -8, 0, 1], [2, 3, 4, 5, 6]]> : tensor<3x5xi4>
  %rhs = stablehlo.constant dense<1> : tensor<3x5xi4>
  %barrier = util.optimization_barrier %lhs : tensor<3x5xi4>
  %sum = stablehlo.add %barrier, %rhs : tensor<3x5xi4>
  %wide = stablehlo.convert %sum : (tensor<3x5xi4>) -> tensor<3x5xi32>
  check.expect_eq_const(%wide, dense<[[2, -1, 4, -3, 6], [-5, -8, -7, 1, 2], [3, 4, 5, 6, 7]]> : tensor<3x5xi32>) : tensor<3x5xi32>
  return
}

func.func @add_i2_rows_end_inside_byte() {
  %lhs = util.unfoldable_constant dense<[[0, 1, -1, -2, 0, 1, -1], [1, 1, 1, 1, 1, 1, 1], [-2, -2, 0, 0, 1, 1, -1]]> : tensor<3x7xi2>
  %rhs = stablehlo.constant dense<1> : tensor<3x7xi2>
  %sum = stablehlo.add %lhs, %rhs : tensor<3x7xi2>
  %wide = stablehlo.convert %sum : (tensor<3x7xi2>) -> tensor<3x7xi32>
  check.expect_eq_const(%wide, dense<[[1, -2, 0, -1, 1, -2, 0], [-2, -2, -2, -2, -2, -2, -2], [-1, -1, 1, 1, -2, -2, 0]]> : tensor<3x7xi32>) : tensor<3x7xi32>
  return
}

func.func @slice_i4_inside_byte() {
  %source = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6, 7, -1], [-8, -7, -6, -5, -4, -3, -2, 0]]> : tensor<2x8xi4>
  %slice = stablehlo.slice %source [0:2, 1:6] : (tensor<2x8xi4>) -> tensor<2x5xi4>
  %wide = stablehlo.convert %slice : (tensor<2x5xi4>) -> tensor<2x5xi32>
  check.expect_eq_const(%wide, dense<[[2, 3, 4, 5, 6], [-7, -6, -5, -4, -3]]> : tensor<2x5xi32>) : tensor<2x5xi32>
  return
}

func.func @update_i4_inside_byte() {
  %dest = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6, 7, -1], [-8, -7, -6, -5, -4, -3, -2, 0]]> : tensor<2x8xi4>
  %update = util.unfoldable_constant dense<[[0, 0, 0]]> : tensor<1x3xi4>
  %row = stablehlo.constant dense<1> : tensor<i32>
  %column = stablehlo.constant dense<3> : tensor<i32>
  %result = stablehlo.dynamic_update_slice %dest, %update, %row, %column : (tensor<2x8xi4>, tensor<1x3xi4>, tensor<i32>, tensor<i32>) -> tensor<2x8xi4>
  %wide = stablehlo.convert %result : (tensor<2x8xi4>) -> tensor<2x8xi32>
  check.expect_eq_const(%wide, dense<[[1, 2, 3, 4, 5, 6, 7, -1], [-8, -7, -6, 0, 0, 0, -2, 0]]> : tensor<2x8xi32>) : tensor<2x8xi32>
  return
}

// Rank-0 i4 values cross dispatches through their own storage byte.
func.func @rank0_i4_add() {
  %a = util.unfoldable_constant dense<7> : tensor<i4>
  %b = util.unfoldable_constant dense<-3> : tensor<i4>
  %c = util.unfoldable_constant dense<3> : tensor<i4>
  %ab = util.optimization_barrier %a : tensor<i4>
  %sum = stablehlo.add %ab, %b : tensor<i4>
  %wrap = stablehlo.add %ab, %c : tensor<i4>
  %sum_b = util.optimization_barrier %sum : tensor<i4>
  %wrap_b = util.optimization_barrier %wrap : tensor<i4>
  %sum8 = stablehlo.convert %sum_b : (tensor<i4>) -> tensor<i8>
  %wrap8 = stablehlo.convert %wrap_b : (tensor<i4>) -> tensor<i8>
  check.expect_eq_const(%sum8, dense<4> : tensor<i8>) : tensor<i8>
  check.expect_eq_const(%wrap8, dense<-6> : tensor<i8>) : tensor<i8>
  return
}

func.func @rank0_i4_broadcast() {
  %s = util.unfoldable_constant dense<-5> : tensor<i4>
  %sb = util.optimization_barrier %s : tensor<i4>
  %m = util.unfoldable_constant dense<[[1, 2, 3, 4, 5], [-1, -2, -3, 6, 7], [0, 1, -8, 2, 3]]> : tensor<3x5xi4>
  %bc = stablehlo.broadcast_in_dim %sb, dims = [] : (tensor<i4>) -> tensor<3x5xi4>
  %r = stablehlo.add %m, %bc : tensor<3x5xi4>
  %rb = util.optimization_barrier %r : tensor<3x5xi4>
  %r8 = stablehlo.convert %rb : (tensor<3x5xi4>) -> tensor<3x5xi8>
  check.expect_eq_const(%r8, dense<[[-4, -3, -2, -1, 0], [-6, -7, -8, 1, 2], [-5, -4, 3, -3, -2]]> : tensor<3x5xi8>) : tensor<3x5xi8>
  return
}

// Each row of the update starts inside a byte, and tiles of it end inside
// bytes; a lost nibble changes the sum.
func.func @update_i4_rows_starting_inside_byte() {
  %dest = util.unfoldable_constant dense<5> : tensor<64x4002xi4>
  %update = util.unfoldable_constant dense<3> : tensor<64x4000xi4>
  %row = stablehlo.constant dense<0> : tensor<i32>
  %column = stablehlo.constant dense<1> : tensor<i32>
  %result = stablehlo.dynamic_update_slice %dest, %update, %row, %column : (tensor<64x4002xi4>, tensor<64x4000xi4>, tensor<i32>, tensor<i32>) -> tensor<64x4002xi4>
  %wide = stablehlo.convert %result : (tensor<64x4002xi4>) -> tensor<64x4002xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %sum = stablehlo.reduce(%wide init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<64x4002xi32>, tensor<i32>) -> tensor<i32>
  check.expect_eq_const(%sum, dense<768640> : tensor<i32>) : tensor<i32>
  return
}

// A run-time row length known to be even takes the masked whole-byte vector
// path; the barrier keeps the packed sum a dispatch result.
func.func @add_i4_dynamic_extent() {
  %src = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6, 7, -1, -2, -3], [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1], [2, -2, 3, -3, 4, -4, 5, -5, 6, -6]]> : tensor<3x10xi4>
  %c10 = util.unfoldable_constant 10 : index
  %n = util.assume.int %c10<umin = 2, umax = 1024, udiv = 2> : index
  %t = flow.tensor.reshape %src : tensor<3x10xi4> -> tensor<3x?xi4>{%n}
  %sum = arith.addi %t, %t : tensor<3x?xi4>
  %kept = util.optimization_barrier %sum : tensor<3x?xi4>
  %wide = arith.extsi %kept : tensor<3x?xi4> to tensor<3x?xi32>
  %static = tensor.cast %wide : tensor<3x?xi32> to tensor<3x10xi32>
  check.expect_eq_const(%static, dense<[[2, 4, 6, -8, -6, -4, -2, -2, -4, -6], [0, 2, 4, 6, -8, -6, -4, -2, 0, 2], [4, -4, 6, -6, -8, -8, -6, 6, -4, 4]]> : tensor<3x10xi32>) : tensor<3x10xi32>
  return
}

// A run-time-width update leaves the bytes on either side unchanged.
func.func @update_i4_dynamic_extent_keeps_tail() {
  %dst = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6, 7, -1, -2, -3], [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1]]> : tensor<2x10xi4>
  %upd = util.unfoldable_constant dense<[[-4, -3, -2, -1, 3, 3, 3, 3], [4, 5, 6, 7, -5, -5, -5, -5]]> : tensor<2x8xi4>
  %width = flow.tensor.dynamic_constant dense<0> : tensor<4xi8> -> tensor<?xi8>
  %c0 = arith.constant 0 : index
  %d = tensor.dim %width, %c0 : tensor<?xi8>
  %n = util.assume.int %d<umin = 2, umax = 8, udiv = 2> : index
  %u = tensor.extract_slice %upd[0, 0] [2, %n] [1, 1] : tensor<2x8xi4> to tensor<2x?xi4>
  %old = tensor.extract_slice %dst[0, 2] [2, %n] [1, 1] : tensor<2x10xi4> to tensor<2x?xi4>
  %sum = arith.addi %old, %u : tensor<2x?xi4>
  %r = tensor.insert_slice %sum into %dst[0, 2] [2, %n] [1, 1] : tensor<2x?xi4> into tensor<2x10xi4>
  %wide = arith.extsi %r : tensor<2x10xi4> to tensor<2x10xi32>
  check.expect_eq_const(%wide, dense<[[1, 2, -1, 1, 3, 5, 7, -1, -2, -3], [-8, -7, -2, 0, 2, 4, -2, -1, 0, 1]]> : tensor<2x10xi32>) : tensor<2x10xi32>
  return
}

// A convolution feeding a packed result: its filter tiles cover whole bytes,
// or the dispatch falls back to element-wise code.
func.func @conv_to_i4() {
  %in = util.unfoldable_constant dense<[[[[ 1.,  0.,  1.],   [ 1.,  0.,  1.],   [ 1., -1., -1.],   [-1., -1.,  1.],   [ 1., -1.,  0.],   [ 1., -1.,  1.],   [-1.,  0.,  1.]],  [[-1.,  0., -1.],   [ 1., -1.,  1.],   [ 0.,  0.,  0.],   [ 0.,  0.,  0.],   [ 1.,  1.,  1.],   [ 1.,  0.,  0.],   [ 1.,  0., -1.]],  [[ 1., -1.,  1.],   [ 0., -1., -1.],   [ 0., -1., -1.],   [ 0.,  1.,  0.],   [ 1.,  1.,  1.],   [ 0.,  0.,  0.],   [-1.,  0.,  0.]],  [[-1.,  1., -1.],   [-1., -1.,  1.],   [ 1.,  1., -1.],   [ 1.,  0.,  0.],   [-1.,  0.,  1.],   [ 0., -1.,  0.],   [-1.,  1.,  1.]],  [[-1.,  0.,  1.],   [ 1.,  1.,  0.],   [-1.,  1.,  0.],   [-1., -1.,  0.],   [ 1.,  0.,  0.],   [ 1.,  1.,  0.],   [ 0.,  0., -1.]],  [[-1.,  0.,  0.],   [ 0., -1., -1.],   [-1.,  0.,  1.],   [ 0.,  0.,  0.],   [ 1.,  0.,  0.],   [ 0.,  0.,  0.],   [ 0.,  0.,  1.]],  [[ 1., -1.,  0.],   [ 0.,  0., -1.],   [-1.,  0.,  1.],   [-1.,  0.,  1.],   [ 1., -1., -1.],   [ 1., -1., -1.],   [ 0.,  1., -1.]],  [[ 0.,  0., -1.],   [ 1.,  1.,  0.],   [ 1.,  0.,  1.],   [ 1.,  0., -1.],   [-1.,  0., -1.],   [ 1.,  1., -1.],   [ 0., -1., -1.]],  [[ 0.,  1.,  1.],   [ 0.,  0.,  0.],   [-1.,  0.,  1.],   [ 0., -1., -1.],   [ 1., -1.,  1.],   [ 1.,  0.,  0.],   [ 1.,  0.,  0.]]]]> : tensor<1x9x7x3xf32>
  %w = util.unfoldable_constant dense<[[[[-1.,  0.,  1., -1., -1.,  1.],   [ 0.,  1., -1.,  1., -1.,  0.],   [ 1., -1.,  0.,  1.,  0., -1.]],  [[ 0.,  0.,  1.,  1.,  0., -1.],   [ 0., -1.,  1.,  1.,  0.,  1.],   [ 0.,  0.,  1.,  1.,  1.,  1.]]], [[[-1.,  0.,  1., -1., -1.,  0.],   [ 1.,  1.,  1.,  0., -1.,  1.],   [ 0.,  1.,  1.,  1., -1.,  1.]],  [[ 0.,  0.,  1.,  1.,  0., -1.],   [ 1., -1., -1., -1., -1.,  1.],   [ 0., -1., -1.,  0.,  0., -1.]]], [[[ 1.,  1.,  0.,  1.,  0., -1.],   [-1., -1.,  1., -1.,  0., -1.],   [ 1., -1.,  0.,  1.,  0.,  1.]],  [[ 1.,  1.,  1.,  0.,  0.,  1.],   [ 0.,  1.,  1.,  0.,  0.,  1.],   [ 1., -1., -1., -1.,  0., -1.]]]]> : tensor<3x2x3x6xf32>
  %cst = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<1x7x6x6xf32>
  %f = linalg.fill ins(%cst : f32) outs(%e : tensor<1x7x6x6xf32>) -> tensor<1x7x6x6xf32>
  %c = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%in, %w : tensor<1x9x7x3xf32>, tensor<3x2x3x6xf32>) outs(%f : tensor<1x7x6x6xf32>) -> tensor<1x7x6x6xf32>
  %e4 = tensor.empty() : tensor<1x7x6x6xi4>
  %q = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%c : tensor<1x7x6x6xf32>) outs(%e4 : tensor<1x7x6x6xi4>) {
  ^bb0(%x: f32, %o: i4):
    // Out-of-range fptosi is poison, so saturate to the i4 range first.
    %lo = arith.constant -8.0 : f32
    %hi = arith.constant 7.0 : f32
    %floor = arith.maximumf %x, %lo : f32
    %sat = arith.minimumf %floor, %hi : f32
    %i = arith.fptosi %sat : f32 to i4
    linalg.yield %i : i4
  } -> tensor<1x7x6x6xi4>
  %wide = arith.extsi %q : tensor<1x7x6x6xi4> to tensor<1x7x6x6xi32>
  check.expect_eq_const(%wide, dense<[[[[ 2, -1,  1,  7,  3, -3],   [-3,  2,  0,  0, -3, -3],   [-2,  4,  1, -4,  1,  4],   [ 4, -3,  1, -1,  1, -5],   [ 0,  1,  7,  1, -2,  0],   [-2, -2,  4, -1,  0,  1]],  [[-6,  0,  1, -2,  2, -5],   [-1,  0,  4,  1,  3,  4],   [ 0, -1, -1, -3,  1, -3],   [ 3, -3,  1,  3, -1, -2],   [ 0, -1,  3,  2, -5,  2],   [ 0,  0, -2, -2, -2,  0]],  [[ 2, -1,  0, -3,  1,  1],   [-1,  1,  0, -2,  0, -2],   [-4, -5,  3, -4,  0, -1],   [ 0,  0,  1,  2, -1,  4],   [ 2,  5,  3,  5, -1,  1],   [-1, -2, -3, -2,  0,  0]],  [[ 0,  2, -3,  2,  0,  3],   [ 3, -3, -2, -2, -2, -2],   [-1,  2,  1,  1, -1,  4],   [ 0,  0,  1,  1,  2,  2],   [ 3,  0, -1,  1, -1, -4],   [ 1, -1,  4, -2,  0,  4]],  [[ 3,  3,  2,  7,  3, -1],   [-3, -4, -6, -4,  0, -2],   [ 2, -1, -6,  1,  0,  0],   [ 1, -2,  3,  3,  2,  0],   [-1,  3,  4,  2, -2,  1],   [-1,  5, -1,  1, -3,  0]],  [[-1,  4,  0, -3,  0, -2],   [ 1, -2, -1, -5,  3,  0],   [ 5,  1, -1,  6,  1,  1],   [-2,  5,  4,  6,  1, -3],   [-6,  3,  6, -2,  1,  1],   [-3, -1,  1, -2,  1, -2]],  [[ 0, -5,  1, -4, -1, -1],   [-1, -1,  0, -2, -1,  0],   [ 0, -1,  3,  4,  0,  3],   [ 3,  1, -4, -3,  0, -5],   [ 4,  2,  0, -1,  0,  1],   [-1,  3,  6, -3, -1,  2]]]]> : tensor<1x7x6x6xi32>) : tensor<1x7x6x6xi32>
  return
}

// One reduced row per workgroup would split each byte of the packed result;
// the row tile is aligned to whole bytes.
func.func @reduce_rows_to_i4() {
  %a = util.unfoldable_constant dense<[[1.0, 2.0, -1.0, 0.0], [3.0, -2.0, 1.0, 1.0], [-4.0, 1.0, 0.0, -1.0], [2.0, 2.0, 2.0, 0.0], [0.0, -1.0, -1.0, -1.0], [5.0, 1.0, 0.0, 1.0]]> : tensor<6x4xf32>
  %cst = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<6xf32>
  %f = linalg.fill ins(%cst : f32) outs(%e : tensor<6xf32>) -> tensor<6xf32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%a : tensor<6x4xf32>) outs(%f : tensor<6xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  } -> tensor<6xf32>
  %e4 = tensor.empty() : tensor<6xi4>
  %q = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%r : tensor<6xf32>) outs(%e4 : tensor<6xi4>) {
  ^bb0(%x: f32, %o: i4):
    %i = arith.fptosi %x : f32 to i4
    linalg.yield %i : i4
  } -> tensor<6xi4>
  %wide = arith.extsi %q : tensor<6xi4> to tensor<6xi32>
  check.expect_eq_const(%wide, dense<[2, 3, -4, 6, -3, 7]> : tensor<6xi32>) : tensor<6xi32>
  return
}

// A slice starting at an odd i4 column with whole-byte rows reads bytes shared
// with the column before it.
func.func @slice_i4_odd_column_whole_byte_rows() {
  %source = util.unfoldable_constant dense<[[1, 2, 3, 4, 5, 6, 7, -8, -7, -6], [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]]> : tensor<2x10xi4>
  %slice = tensor.extract_slice %source[0, 1] [2, 8] [1, 1] : tensor<2x10xi4> to tensor<2x8xi4>
  %init = tensor.empty() : tensor<2x8xi8>
  %wide = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%slice : tensor<2x8xi4>) outs(%init : tensor<2x8xi8>) {
  ^bb0(%in: i4, %out: i8):
    %ext = arith.extsi %in : i4 to i8
    %twice = arith.addi %ext, %ext : i8
    linalg.yield %twice : i8
  } -> tensor<2x8xi8>
  check.expect_eq_const(%wide, dense<[[4, 6, 8, 10, 12, 14, -16, -14], [-8, -6, -4, -2, 0, 2, 4, 6]]> : tensor<2x8xi8>) : tensor<2x8xi8>
  return
}
