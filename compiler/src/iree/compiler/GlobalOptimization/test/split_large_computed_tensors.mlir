// RUN: iree-opt --split-input-file --verify-diagnostics --iree-stream-resource-max-allocation-size=512 --pass-pipeline="builtin.module(util.func(iree-global-opt-split-large-computed-tensors,canonicalize,cse))" %s | FileCheck %s
// RUN: iree-opt --split-input-file --verify-diagnostics --iree-stream-resource-max-allocation-size=512 --pass-pipeline="builtin.module(util.func(iree-global-opt-split-large-computed-tensors{max-unrolled-shards=1},canonicalize,cse))" %s | FileCheck %s --check-prefix=LOOP

// The f32 scores have 1024 bytes, so the attention is computed in two shards
// of two heads each, one after the other.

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
//  CHECK-SAME:     %[[Q:[a-z0-9]+]]: tensor<4x8x2xf32>, %[[K:[a-z0-9]+]]: tensor<4x2x8xf32>, %[[V:[a-z0-9]+]]: tensor<4x8x2xf32>
//   CHECK-NOT:   tensor<4x8x8xf32>
//   CHECK-NOT:   scf.for
//   CHECK-DAG:   %[[Q0:.+]] = tensor.extract_slice %[[Q]][0, 0, 0] [2, 8, 2] [1, 1, 1]
//   CHECK-DAG:   %[[K0:.+]] = tensor.extract_slice %[[K]][0, 0, 0] [2, 2, 8] [1, 1, 1]
//       CHECK:   %[[S0:.+]] = linalg.batch_matmul ins(%[[Q0]], %[[K0]] :
//       CHECK:   %[[P0:.+]] = linalg.softmax dimension(2) ins(%[[S0]] :
//       CHECK:   %[[O0:.+]] = linalg.batch_matmul ins(%[[P0]],
//       CHECK:   %[[R0:.+]] = tensor.insert_slice %[[O0]] into %{{.+}}[0, 0, 0] [2, 8, 2] [1, 1, 1]
//   CHECK-DAG:   %[[Q1:.+]] = tensor.extract_slice %[[Q]][2, 0, 0] [2, 8, 2] [1, 1, 1]
//   CHECK-DAG:   %[[K1:.+]] = tensor.extract_slice %[[K]][2, 0, 0] [2, 2, 8] [1, 1, 1]
//       CHECK:   %[[S1:.+]] = linalg.batch_matmul ins(%[[Q1]], %[[K1]] :
//       CHECK:   %[[P1:.+]] = linalg.softmax dimension(2) ins(%[[S1]] :
//       CHECK:   %[[O1:.+]] = linalg.batch_matmul ins(%[[P1]],
//       CHECK:   %[[R1:.+]] = tensor.insert_slice %[[O1]] into %[[R0]][2, 0, 0] [2, 8, 2] [1, 1, 1]
//       CHECK:   util.return %[[R1]]

// LOOP-LABEL: util.func public @attention
//   LOOP-NOT:   tensor<4x8x8xf32>
//       LOOP:   %[[R:.+]] = scf.for %[[I:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[D:.+]] =
//       LOOP:     linalg.batch_matmul {{.+}} -> tensor<2x8x8xf32>
//       LOOP:     linalg.softmax {{.+}} -> tensor<2x8x8xf32>
//       LOOP:     linalg.batch_matmul {{.+}} -> tensor<2x8x2xf32>
//       LOOP:     tensor.insert_slice %{{.+}} into %[[D]][%[[I]], 0, 0] [2, 8, 2] [1, 1, 1]
//       LOOP:   util.return %[[R]]

// -----

// Dimension 0 of the product is reduced by its user, so it is split along
// dimension 1.

#map = affine_map<(d0, d1) -> (d0, d1)>
#sum = affine_map<(d0, d1) -> (d1)>
util.func public @splitInnerDimension(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16xf32>) -> tensor<16xf32> {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<16x16xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  %product = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%fill : tensor<16x16xf32>) -> tensor<16x16xf32>
  %out = linalg.generic {indexing_maps = [#map, #sum], iterator_types = ["reduction", "parallel"]}
      ins(%product : tensor<16x16xf32>) outs(%init : tensor<16xf32>) {
  ^bb0(%in: f32, %acc: f32):
    %add = arith.addf %in, %acc : f32
    linalg.yield %add : f32
  } -> tensor<16xf32>
  util.return %out : tensor<16xf32>
}

// CHECK-LABEL: util.func public @splitInnerDimension
//   CHECK-NOT:   tensor<16x16xf32>
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x8xf32>
//       CHECK:   linalg.generic
//       CHECK:   tensor.insert_slice %{{.+}} into %{{.+}}[0] [8] [1]
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x8xf32>
//       CHECK:   linalg.generic
//       CHECK:   tensor.insert_slice %{{.+}} into %{{.+}}[8] [8] [1]

// -----

// A tensor of exactly the max allocation size is not split.

util.func public @fits(%lhs: tensor<16x2xf32>, %rhs: tensor<2x8xf32>, %v: tensor<8x2xf32>, %init: tensor<16x8xf32>, %out: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x8xf32>) outs(%init : tensor<16x8xf32>) -> tensor<16x8xf32>
  %1 = linalg.matmul ins(%0, %v : tensor<16x8xf32>, tensor<8x2xf32>) outs(%out : tensor<16x2xf32>) -> tensor<16x2xf32>
  util.return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: util.func public @fits
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x8xf32>
//  CHECK-NEXT:   linalg.matmul {{.+}} -> tensor<16x2xf32>

// -----

// The result of the function is materialized as a whole by definition.

util.func public @returned(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: unsupported user}}
  util.return %0 : tensor<16x16xf32>
}

// CHECK-LABEL: util.func public @returned
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x16xf32>

// -----

// The softmax needs all of dimension 1, the sum all of dimension 0.

#map = affine_map<(d0, d1) -> (d0, d1)>
#sum = affine_map<(d0, d1) -> (d1)>
util.func public @noParallelDimension(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16x16xf32>, %acc: tensor<16xf32>) -> tensor<16xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %1 = linalg.softmax dimension(1) ins(%0 : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: no parallel dimension reaches all ops that use it}}
  %2 = linalg.generic {indexing_maps = [#map, #sum], iterator_types = ["reduction", "parallel"]}
      ins(%1 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %add = arith.addf %in, %out : f32
    linalg.yield %add : f32
  } -> tensor<16xf32>
  util.return %2 : tensor<16xf32>
}

// CHECK-LABEL: util.func public @noParallelDimension
//       CHECK:   linalg.softmax {{.+}} -> tensor<16x16xf32>

// -----

// The f16 tensor between the ops has exactly the max allocation size. It is
// split with the f32 tensors, and the result is narrowed per shard.

#id = affine_map<(d0, d1) -> (d0, d1)>
util.func public @narrowValues(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %v: tensor<16x2xf16>, %init: tensor<16x16xf32>) -> tensor<16x2xf16> {
  %cst = arith.constant 0.0 : f32
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %empty = tensor.empty() : tensor<16x16xf16>
  %1 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%0 : tensor<16x16xf32>) outs(%empty : tensor<16x16xf16>) {
  ^bb0(%in: f32, %out: f16):
    %t = arith.truncf %in : f32 to f16
    linalg.yield %t : f16
  } -> tensor<16x16xf16>
  %wide = tensor.empty() : tensor<16x2xf32>
  %fill = linalg.fill ins(%cst : f32) outs(%wide : tensor<16x2xf32>) -> tensor<16x2xf32>
  %2 = linalg.matmul ins(%1, %v : tensor<16x16xf16>, tensor<16x2xf16>) outs(%fill : tensor<16x2xf32>) -> tensor<16x2xf32>
  %narrow = tensor.empty() : tensor<16x2xf16>
  %3 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%2 : tensor<16x2xf32>) outs(%narrow : tensor<16x2xf16>) {
  ^bb0(%in: f32, %out: f16):
    %t = arith.truncf %in : f32 to f16
    linalg.yield %t : f16
  } -> tensor<16x2xf16>
  util.return %3 : tensor<16x2xf16>
}

// CHECK-LABEL: util.func public @narrowValues
//   CHECK-NOT:   -> tensor<16x16xf16>
//   CHECK-NOT:   -> tensor<16x2xf32>
//       CHECK:   tensor.insert_slice %{{.+}}[0, 0] [8, 2] [1, 1] : tensor<8x2xf16> into tensor<16x2xf16>
//       CHECK:   tensor.insert_slice %{{.+}}[8, 0] [8, 2] [1, 1] : tensor<8x2xf16> into tensor<16x2xf16>

// -----

// The row sums are used only by the division, so they are computed per shard
// too. The quotient has two users, which both materialize a result.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @diamondAndTwoSinks(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %v: tensor<16x2xf32>, %init: tensor<16x16xf32>, %acc: tensor<16xf32>, %out: tensor<16x2xf32>) -> (tensor<16x2xf32>, tensor<16xf32>) {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %sum = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  %div = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]}
      ins(%0, %sum : tensor<16x16xf32>, tensor<16xf32>) outs(%init : tensor<16x16xf32>) {
  ^bb0(%in: f32, %s: f32, %o: f32):
    %d = arith.divf %in, %s : f32
    linalg.yield %d : f32
  } -> tensor<16x16xf32>
  %1 = linalg.matmul ins(%div, %v : tensor<16x16xf32>, tensor<16x2xf32>) outs(%out : tensor<16x2xf32>) -> tensor<16x2xf32>
  %2 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%div : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %m = arith.maximumf %in, %o : f32
    linalg.yield %m : f32
  } -> tensor<16xf32>
  util.return %1, %2 : tensor<16x2xf32>, tensor<16xf32>
}

// CHECK-LABEL: util.func public @diamondAndTwoSinks
//   CHECK-NOT:   -> tensor<16x16xf32>
//       CHECK:   linalg.matmul {{.+}} -> tensor<8x16xf32>
//       CHECK:   arith.addf
//       CHECK:   arith.divf
//       CHECK:   linalg.matmul {{.+}} -> tensor<8x2xf32>
//       CHECK:   arith.maximumf
//       CHECK:   linalg.matmul {{.+}} -> tensor<8x16xf32>
//       CHECK:   arith.addf
//       CHECK:   arith.divf
//       CHECK:   linalg.matmul {{.+}} -> tensor<8x2xf32>
//       CHECK:   arith.maximumf

// -----

// The sum is returned, so it is materialized as a whole, but the next op of
// the group already needs it for the first shard.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @sinkUsedInside(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16x16xf32>, %acc: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %sum = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: uses a result before all shards are computed}}
  %1 = linalg.generic {indexing_maps = [#id, #row, #row], iterator_types = ["parallel", "reduction"]} ins(%0, %sum : tensor<16x16xf32>, tensor<16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %s: f32, %o: f32):
    %d = arith.divf %in, %s : f32
    %m = arith.maximumf %d, %o : f32
    linalg.yield %m : f32
  } -> tensor<16xf32>
  util.return %1, %sum : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: util.func public @sinkUsedInside
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x16xf32>

// -----

// The negation between the two users of the product needs the whole sum.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#one = affine_map<(d0) -> (d0)>
util.func public @userBetweenSinks(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %v: tensor<16x2xf32>, %init: tensor<16x16xf32>, %acc: tensor<16xf32>, %out: tensor<16x2xf32>) -> (tensor<16x2xf32>, tensor<16xf32>) {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %sum = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: uses a result before all shards are computed}}
  %neg = linalg.generic {indexing_maps = [#one, #one], iterator_types = ["parallel"]} ins(%sum : tensor<16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.negf %in : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  %1 = linalg.matmul ins(%0, %v : tensor<16x16xf32>, tensor<16x2xf32>) outs(%out : tensor<16x2xf32>) -> tensor<16x2xf32>
  util.return %1, %neg : tensor<16x2xf32>, tensor<16xf32>
}

// CHECK-LABEL: util.func public @userBetweenSinks
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x16xf32>

// -----

// Same, but the next op reads the sum in its body instead of as an operand.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @sinkUsedInsideBody(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16x16xf32>, %acc: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %sum = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: uses a result before all shards are computed}}
  %1 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %i = linalg.index 0 : index
    %s = tensor.extract %sum[%i] : tensor<16xf32>
    %d = arith.divf %in, %s : f32
    %m = arith.maximumf %d, %o : f32
    linalg.yield %m : f32
  } -> tensor<16xf32>
  util.return %1, %sum : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: util.func public @sinkUsedInsideBody
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x16xf32>

// -----

// The product has a static shape, but the op that consumes it does not.

util.func public @dynamicSink(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %v: tensor<16x?xf32>, %init: tensor<16x16xf32>, %out: tensor<16x?xf32>) -> tensor<16x?xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: dynamic shapes are not supported}}
  %1 = linalg.matmul ins(%0, %v : tensor<16x16xf32>, tensor<16x?xf32>) outs(%out : tensor<16x?xf32>) -> tensor<16x?xf32>
  util.return %1 : tensor<16x?xf32>
}

// CHECK-LABEL: util.func public @dynamicSink
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x16xf32>
//   CHECK-NOT:   tensor.insert_slice

// -----

// The storage size of index is not known here, so the tensor is ignored.

#m = affine_map<(d0) -> (d0)>
util.func public @unknownElementSize(%a: tensor<4xi32>, %o: tensor<4xi32>) -> tensor<4xi32> {
  %e = tensor.empty() : tensor<4xindex>
  %0 = linalg.generic {indexing_maps = [#m, #m], iterator_types = ["parallel"]} ins(%a : tensor<4xi32>) outs(%e : tensor<4xindex>) {
  ^bb0(%in: i32, %x: index):
    %c = arith.index_cast %in : i32 to index
    linalg.yield %c : index
  } -> tensor<4xindex>
  %1 = linalg.generic {indexing_maps = [#m, #m], iterator_types = ["parallel"]} ins(%0 : tensor<4xindex>) outs(%o : tensor<4xi32>) {
  ^bb0(%in: index, %x: i32):
    %c = arith.index_cast %in : index to i32
    linalg.yield %c : i32
  } -> tensor<4xi32>
  util.return %1 : tensor<4xi32>
}

// CHECK-LABEL: util.func public @unknownElementSize
//   CHECK-NOT:   tensor.insert_slice

// -----

// Same for integers wider than 64 bits.

util.func public @wideElement(%a: tensor<16x16xi128>, %b: tensor<16x16xi128>, %o: tensor<16x16xi128>) -> tensor<16x16xi128> {
  %0 = linalg.matmul ins(%a, %b : tensor<16x16xi128>, tensor<16x16xi128>) outs(%o : tensor<16x16xi128>) -> tensor<16x16xi128>
  util.return %0 : tensor<16x16xi128>
}

// CHECK-LABEL: util.func public @wideElement
//   CHECK-NOT:   tensor.insert_slice

// -----

// The only parallel dimension that reaches both ops is the outer one, and one
// index of it alone has 1024 bytes.

#id = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#outer = affine_map<(d0, d1, d2) -> (d0)>
util.func public @indexTooLarge(%in: tensor<2xf32>, %init: tensor<2x16x16xf32>, %acc: tensor<2xf32>) -> tensor<2xf32> {
  %0 = linalg.generic {indexing_maps = [#outer, #id], iterator_types = ["parallel", "parallel", "parallel"]} ins(%in : tensor<2xf32>) outs(%init : tensor<2x16x16xf32>) {
  ^bb0(%b: f32, %o: f32):
    %a = arith.addf %b, %o : f32
    linalg.yield %a : f32
  } -> tensor<2x16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: a single index of its parallel dimension is still too large}}
  %1 = linalg.generic {indexing_maps = [#id, #outer], iterator_types = ["parallel", "reduction", "reduction"]} ins(%0 : tensor<2x16x16xf32>) outs(%acc : tensor<2xf32>) {
  ^bb0(%b: f32, %o: f32):
    %a = arith.addf %b, %o : f32
    linalg.yield %a : f32
  } -> tensor<2xf32>
  util.return %1 : tensor<2xf32>
}

// CHECK-LABEL: util.func public @indexTooLarge
//   CHECK-NOT:   tensor.insert_slice

// -----

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @unsupportedProducer(%arg: tensor<16x8xf32>, %cst: f32, %acc: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: unsupported producer}}
  %0 = tensor.pad %arg low[0, 0] high[0, 8] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<16x8xf32> to tensor<16x16xf32>
  %1 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  util.return %1 : tensor<16xf32>
}

// CHECK-LABEL: util.func public @unsupportedProducer
//       CHECK:   tensor.pad

// -----

// One warning for all slices of a decomposed concatenation.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @concatenation(%lhs: tensor<8x16xf32>, %rhs: tensor<8x16xf32>, %acc: tensor<16xf32>) -> tensor<16xf32> {
  %empty = tensor.empty() : tensor<16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: unsupported producer}}
  %first = tensor.insert_slice %lhs into %empty[0, 0] [8, 16] [1, 1] : tensor<8x16xf32> into tensor<16x16xf32>
  %0 = tensor.insert_slice %rhs into %first[8, 0] [8, 16] [1, 1] : tensor<8x16xf32> into tensor<16x16xf32>
  %1 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  util.return %1 : tensor<16xf32>
}

// CHECK-LABEL: util.func public @concatenation
// CHECK-COUNT-2: tensor.insert_slice

// -----

// The pad is both an unsupported user and an unsupported producer. It warns
// once.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @unsupportedUserAndProducer(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16x16xf32>, %cst: f32, %acc: tensor<16xf32>) -> tensor<16xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: unsupported user}}
  %padded = tensor.pad %0 low[0, 0] high[0, 4] {
  ^bb0(%i: index, %j: index):
    tensor.yield %cst : f32
  } : tensor<16x16xf32> to tensor<16x20xf32>
  %1 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%padded : tensor<16x20xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in: f32, %o: f32):
    %a = arith.addf %in, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  util.return %1 : tensor<16xf32>
}

// CHECK-LABEL: util.func public @unsupportedUserAndProducer
//       CHECK:   linalg.matmul {{.+}} -> tensor<16x16xf32>

// -----

// The tensors in the body of the sum are oversized as well, but they are local
// to its dispatch. They neither warn nor prevent the split.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @tensorsInBody(%lhs: tensor<16x2xf32>, %rhs: tensor<2x16xf32>, %init: tensor<16x16xf32>, %in: tensor<8x16xf32>, %acc: tensor<16xf32>) -> tensor<16xf32> {
  %0 = linalg.matmul ins(%lhs, %rhs : tensor<16x2xf32>, tensor<2x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %sum = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%x: f32, %o: f32):
    %pad = tensor.pad %in low[0, 0] high[8, 0] {
    ^bb0(%i: index, %j: index):
      tensor.yield %x : f32
    } : tensor<8x16xf32> to tensor<16x16xf32>
    %neg = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%pad : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) {
    ^bb0(%p: f32, %q: f32):
      %n = arith.negf %p : f32
      linalg.yield %n : f32
    } -> tensor<16x16xf32>
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %y = tensor.extract %neg[%i, %j] : tensor<16x16xf32>
    %a = arith.addf %y, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  util.return %sum : tensor<16xf32>
}

// CHECK-LABEL: util.func public @tensorsInBody
// CHECK-COUNT-2: linalg.matmul {{.+}} -> tensor<8x16xf32>

// -----

// With a stride of 2 the convolution does not read the last row and column.

#id = affine_map<(n, h, w, c) -> (n, h, w, c)>
util.func public @partiallyReadShard(%input: tensor<2x8x8x2xf32>, %filter: tensor<3x3x2x2xf32>, %empty: tensor<2x8x8x2xf32>, %init: tensor<2x3x3x2xf32>) -> tensor<2x3x3x2xf32> {
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%input : tensor<2x8x8x2xf32>) outs(%empty : tensor<2x8x8x2xf32>) {
  ^bb0(%x: f32, %o: f32):
    %e = math.exp %x : f32
    linalg.yield %e : f32
  } -> tensor<2x8x8x2xf32>
  %1 = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%0, %filter : tensor<2x8x8x2xf32>, tensor<3x3x2x2xf32>) outs(%init : tensor<2x3x3x2xf32>) -> tensor<2x3x3x2xf32>
  util.return %1 : tensor<2x3x3x2xf32>
}

// CHECK-LABEL: util.func public @partiallyReadShard
//       CHECK:   %[[SHARD0:.+]] = linalg.generic {{.+}} outs({{.+}} : tensor<1x8x8x2xf32>)
//       CHECK:   %[[READ0:.+]] = tensor.extract_slice %[[SHARD0]][0, 0, 0, 0] [1, 7, 7, 2] [1, 1, 1, 1]
//       CHECK:   linalg.conv_2d_nhwc_hwcf {{.+}} ins(%[[READ0]],
//       CHECK:   %[[SHARD1:.+]] = linalg.generic {{.+}} outs({{.+}} : tensor<1x8x8x2xf32>)
//       CHECK:   %[[READ1:.+]] = tensor.extract_slice %[[SHARD1]][0, 0, 0, 0] [1, 7, 7, 2] [1, 1, 1, 1]
//       CHECK:   linalg.conv_2d_nhwc_hwcf {{.+}} ins(%[[READ1]],

// LOOP-LABEL: util.func public @partiallyReadShard
//       LOOP:   scf.for
//       LOOP:     %[[SHARD:.+]] = linalg.generic {{.+}} outs({{.+}} : tensor<1x8x8x2xf32>)
//       LOOP:     %[[READ:.+]] = tensor.extract_slice %[[SHARD]][0, 0, 0, 0] [1, 7, 7, 2] [1, 1, 1, 1]
//       LOOP:     linalg.conv_2d_nhwc_hwcf {{.+}} ins(%[[READ]],

// -----

// One scale per group of 6 rows: shards of 8 rows would not start at a group.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#group = affine_map<(d0, d1) -> (d0 floordiv 6)>
util.func public @dividedIndex(%in: tensor<16xf32>, %scale: tensor<3xf32>, %empty: tensor<16x16xf32>, %acc: tensor<16xf32>) -> tensor<16xf32> {
  %0 = linalg.generic {indexing_maps = [#row, #group, #id], iterator_types = ["parallel", "parallel"]} ins(%in, %scale : tensor<16xf32>, tensor<3xf32>) outs(%empty : tensor<16x16xf32>) {
  ^bb0(%x: f32, %g: f32, %o: f32):
    %m = arith.mulf %x, %g : f32
    linalg.yield %m : f32
  } -> tensor<16x16xf32>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: an indexing map divides the index of its parallel dimension}}
  %sum = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x16xf32>) outs(%acc : tensor<16xf32>) {
  ^bb0(%x: f32, %o: f32):
    %a = arith.addf %x, %o : f32
    linalg.yield %a : f32
  } -> tensor<16xf32>
  util.return %sum : tensor<16xf32>
}

// CHECK-LABEL: util.func public @dividedIndex
//   CHECK-NOT:   tensor.insert_slice

// -----

// The f64 product is split. The i8 values have 128 bytes and are used only
// by the sum, so they are computed one shard at a time as well.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @smallerResultInside(%arg: tensor<16x8xf64>, %acc: tensor<16xf32>) -> tensor<16xf32> {
  %e0 = tensor.empty() : tensor<16x8xf64>
  %e1 = tensor.empty() : tensor<16x8xi8>
  %0:2 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%arg : tensor<16x8xf64>) outs(%e0, %e1 : tensor<16x8xf64>, tensor<16x8xi8>) {
  ^bb0(%in: f64, %out0: f64, %out1: i8):
    %square = arith.mulf %in, %in : f64
    %int = arith.fptosi %in : f64 to i8
    linalg.yield %square, %int : f64, i8
  } -> (tensor<16x8xf64>, tensor<16x8xi8>)
  %1 = linalg.generic {indexing_maps = [#id, #id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%0#0, %0#1 : tensor<16x8xf64>, tensor<16x8xi8>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in0: f64, %in1: i8, %out: f32):
    %a = arith.truncf %in0 : f64 to f32
    %b = arith.sitofp %in1 : i8 to f32
    %mul = arith.mulf %a, %b : f32
    %add = arith.addf %mul, %out : f32
    linalg.yield %add : f32
  } -> tensor<16xf32>
  util.return %1 : tensor<16xf32>
}

// CHECK-LABEL: util.func public @smallerResultInside
//  CHECK-SAME:     %[[ARG:[a-z0-9]+]]: tensor<16x8xf64>
//   CHECK-NOT:   tensor<16x8x
//       CHECK:   %[[IN0:.+]] = tensor.extract_slice %[[ARG]][0, 0] [8, 8] [1, 1]
//       CHECK:   %[[P0:.+]]:2 = linalg.generic {{.+}} ins(%[[IN0]] : tensor<8x8xf64>) outs({{.+}} : tensor<8x8xf64>, tensor<8x8xi8>)
//       CHECK:   %[[S0:.+]] = linalg.generic {{.+}} ins(%[[P0]]#0, %[[P0]]#1 : tensor<8x8xf64>, tensor<8x8xi8>)
//       CHECK:   %[[R0:.+]] = tensor.insert_slice %[[S0]] into %{{.+}}[0] [8] [1]
//       CHECK:   %[[IN1:.+]] = tensor.extract_slice %[[ARG]][8, 0] [8, 8] [1, 1]
//       CHECK:   %[[P1:.+]]:2 = linalg.generic {{.+}} ins(%[[IN1]] : tensor<8x8xf64>)
//       CHECK:   %[[S1:.+]] = linalg.generic {{.+}} ins(%[[P1]]#0, %[[P1]]#1 :
//       CHECK:   %[[R1:.+]] = tensor.insert_slice %[[S1]] into %[[R0]][8] [8] [1]
//       CHECK:   util.return %[[R1]]

// -----

// The i8 values are also returned, so they would have to be assembled whole
// while the f64 product is kept per shard.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
util.func public @smallerResultOutside(%arg: tensor<16x8xf64>, %acc: tensor<16xf32>) -> (tensor<16xf32>, tensor<16x8xi8>) {
  %e0 = tensor.empty() : tensor<16x8xf64>
  %e1 = tensor.empty() : tensor<16x8xi8>
  // expected-warning @+1 {{cannot split a computed tensor that exceeds the max allocation size of 512 bytes: its op also has smaller results used outside the group}}
  %0:2 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%arg : tensor<16x8xf64>) outs(%e0, %e1 : tensor<16x8xf64>, tensor<16x8xi8>) {
  ^bb0(%in: f64, %out0: f64, %out1: i8):
    %square = arith.mulf %in, %in : f64
    %int = arith.fptosi %in : f64 to i8
    linalg.yield %square, %int : f64, i8
  } -> (tensor<16x8xf64>, tensor<16x8xi8>)
  %1 = linalg.generic {indexing_maps = [#id, #id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%0#0, %0#1 : tensor<16x8xf64>, tensor<16x8xi8>) outs(%acc : tensor<16xf32>) {
  ^bb0(%in0: f64, %in1: i8, %out: f32):
    %a = arith.truncf %in0 : f64 to f32
    %b = arith.sitofp %in1 : i8 to f32
    %mul = arith.mulf %a, %b : f32
    %add = arith.addf %mul, %out : f32
    linalg.yield %add : f32
  } -> tensor<16xf32>
  util.return %1, %0#1 : tensor<16xf32>, tensor<16x8xi8>
}

// CHECK-LABEL: util.func public @smallerResultOutside
//   CHECK-NOT:   tensor.insert_slice
//       CHECK:   linalg.generic {{.+}} outs({{.+}} : tensor<16x8xf64>, tensor<16x8xi8>)
