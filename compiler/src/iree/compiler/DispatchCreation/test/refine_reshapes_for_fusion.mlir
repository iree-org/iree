// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(iree-dispatch-creation-preprocessing-pipeline,util.func(iree-dispatch-creation-form-dispatch-regions))" %s | FileCheck %s
// RUN: iree-opt --split-input-file --iree-dispatch-creation-propagate-collapse-across-expands=false --pass-pipeline="builtin.module(iree-dispatch-creation-preprocessing-pipeline,util.func(iree-dispatch-creation-form-dispatch-regions))" %s | FileCheck %s --check-prefix=OFF
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(util.func(iree-dispatch-creation-bubble-up-expand-shapes))" %s | FileCheck %s --check-prefix=GROUP
// RUN: iree-opt --split-input-file --iree-dispatch-creation-propagate-collapse-across-expands=false --pass-pipeline="builtin.module(util.func(iree-dispatch-creation-bubble-up-expand-shapes))" %s | FileCheck %s --check-prefix=GROUP-OFF

// Fuse the truncation and residual add with the 1x1024 matmul. Reshape the
// f16 dispatch result through 1x4x256 to get the requested 4x256 output.
// CHECK-LABEL: util.func public @matmul_unit_epilogue
// CHECK: %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<1x1024xf16>)
// CHECK: %[[MATMUL:.+]] = linalg.matmul
// CHECK-NOT: flow.return
// CHECK: %[[EPILOGUE:.+]] = linalg.generic {{.*}} ins(%[[MATMUL]],
// CHECK-NOT: flow.return
// CHECK: arith.truncf
// CHECK: arith.addf
// CHECK: flow.return %[[EPILOGUE]] : tensor<1x1024xf16>
// CHECK: %[[EXP:.+]] = tensor.expand_shape %[[DISPATCH]] {{.*}} into tensor<1x4x256xf16>
// CHECK: %[[RESULT:.+]] = tensor.collapse_shape %[[EXP]] {{.*}} into tensor<4x256xf16>
// CHECK-NOT: flow.dispatch.region
// CHECK: util.return %[[RESULT]]
util.func public @matmul_unit_epilogue(
    %lhs: tensor<1x256xf16>, %rhs: tensor<256x1024xf16>,
    %residual: tensor<1024xf16>) -> tensor<4x256xf16> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<1x1024xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x1024xf32>) -> tensor<1x1024xf32>
  %matmul = linalg.matmul ins(%lhs, %rhs : tensor<1x256xf16>, tensor<256x1024xf16>)
      outs(%fill : tensor<1x1024xf32>) -> tensor<1x1024xf32>
  %collapsed = tensor.collapse_shape %matmul [[0, 1]] : tensor<1x1024xf32> into tensor<1024xf32>
  %init = tensor.empty() : tensor<1024xf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%collapsed, %residual : tensor<1024xf32>, tensor<1024xf16>) outs(%init : tensor<1024xf16>) {
  ^bb0(%in: f32, %in_0: f16, %out: f16):
    %1 = arith.truncf %in : f32 to f16
    %2 = arith.addf %1, %in_0 : f16
    linalg.yield %2 : f16
  } -> tensor<1024xf16>
  %expanded = tensor.expand_shape %0 [[0, 1]] output_shape [4, 256] : tensor<1024xf16> into tensor<4x256xf16>
  util.return %expanded : tensor<4x256xf16>
}

// -----

// Refine 2x512 and 4x256 to 2x2x256 so the truncation can fuse with the
// matmul. With propagation disabled the f32 accumulator is flattened first.
// GROUP-LABEL: @matmul_split_epilogue
// GROUP: %[[MATMUL:.+]] = linalg.matmul
// GROUP: %[[EXP:.+]] = tensor.expand_shape %[[MATMUL]] {{.*}} : tensor<2x512xf32> into tensor<2x2x256xf32>
// GROUP: %[[TRUNC:.+]] = linalg.generic {{.*}} ins(%[[EXP]] : tensor<2x2x256xf32>)
// GROUP: arith.truncf
// GROUP: tensor.collapse_shape %[[TRUNC]] {{.*}} : tensor<2x2x256xf16> into tensor<4x256xf16>
// GROUP-OFF-LABEL: @matmul_split_epilogue
// GROUP-OFF: %[[MATMUL:.+]] = linalg.matmul
// GROUP-OFF: %[[FLAT:.+]] = tensor.collapse_shape %[[MATMUL]] {{.*}} into tensor<1024xf32>
// GROUP-OFF: tensor.expand_shape %[[FLAT]] {{.*}} into tensor<4x256xf32>
// CHECK-LABEL: util.func public @matmul_split_epilogue
// CHECK: %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<2x512xf16>)
// CHECK: %[[MATMUL:.+]] = linalg.matmul
// CHECK-NOT: flow.return
// CHECK: %[[EPILOGUE:.+]] = linalg.generic {{.*}} ins(%[[MATMUL]] : tensor<2x512xf32>
// CHECK-NOT: flow.return
// CHECK: arith.truncf
// CHECK: flow.return %[[EPILOGUE]] : tensor<2x512xf16>
// CHECK: %[[EXP:.+]] = tensor.expand_shape %[[DISPATCH]] {{.*}} into tensor<2x2x256xf16>
// CHECK: %[[RESULT:.+]] = tensor.collapse_shape %[[EXP]] {{.*}} into tensor<4x256xf16>
// CHECK-NOT: flow.dispatch.region
// CHECK: util.return %[[RESULT]]
// OFF-LABEL: util.func public @matmul_split_epilogue
// OFF: flow.dispatch.region -> (tensor<2x512xf32>)
// OFF: flow.dispatch.region -> (tensor<4x256xf16>)
util.func public @matmul_split_epilogue(
    %lhs: tensor<2x256xf16>, %rhs: tensor<256x512xf16>) -> tensor<4x256xf16> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x512xf32>
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x512xf32>) -> tensor<2x512xf32>
  %matmul = linalg.matmul ins(%lhs, %rhs : tensor<2x256xf16>, tensor<256x512xf16>)
      outs(%fill : tensor<2x512xf32>) -> tensor<2x512xf32>
  %collapsed = tensor.collapse_shape %matmul [[0, 1]] : tensor<2x512xf32> into tensor<1024xf32>
  %init = tensor.empty() : tensor<1024xf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%collapsed : tensor<1024xf32>) outs(%init : tensor<1024xf16>) {
  ^bb0(%in: f32, %out: f16):
    %1 = arith.truncf %in : f32 to f16
    linalg.yield %1 : f16
  } -> tensor<1024xf16>
  %expanded = tensor.expand_shape %0 [[0, 1]] output_shape [4, 256] : tensor<1024xf16> into tensor<4x256xf16>
  util.return %expanded : tensor<4x256xf16>
}

// -----

// The returned matmul has another use. Both adds should share the second
// dispatch whichever side of the first add the reshape ends up on.
// CHECK-LABEL: util.func public @multi_use_matmul
// CHECK: flow.dispatch.region -> (tensor<2x16xf32>)
// CHECK: linalg.matmul
// CHECK: flow.return
// CHECK: flow.dispatch.region -> (tensor<2x16xf32>)
// CHECK: arith.addf
// CHECK-NOT: flow.return
// CHECK: arith.addf
// CHECK: flow.return
// CHECK-NOT: flow.dispatch.region
// CHECK: util.return
util.func public @multi_use_matmul(%lhs: tensor<2x32xf32>, %rhs: tensor<32x16xf32>, %bias: tensor<32xf32>, %res: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<2x16xf32>) {
  %z = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x16xf32>
  %fill = linalg.fill ins(%z : f32) outs(%empty : tensor<2x16xf32>) -> tensor<2x16xf32>
  %p = linalg.matmul ins(%lhs, %rhs : tensor<2x32xf32>, tensor<32x16xf32>) outs(%fill : tensor<2x16xf32>) -> tensor<2x16xf32>
  %flat = tensor.collapse_shape %p [[0, 1]] : tensor<2x16xf32> into tensor<32xf32>
  %init = tensor.empty() : tensor<32xf32>
  %biased = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%flat, %bias : tensor<32xf32>, tensor<32xf32>) outs(%init : tensor<32xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %sum = arith.addf %x, %y : f32
    linalg.yield %sum : f32
  } -> tensor<32xf32>
  %b = tensor.expand_shape %biased [[0, 1]] output_shape [4, 8] : tensor<32xf32> into tensor<4x8xf32>
  %result_init = tensor.empty() : tensor<4x8xf32>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%b, %res : tensor<4x8xf32>, tensor<4x8xf32>) outs(%result_init : tensor<4x8xf32>) {
  ^bb0(%v0: f32, %v1: f32, %v2: f32):
    %v = arith.addf %v0, %v1 : f32
    linalg.yield %v : f32
  } -> tensor<4x8xf32>
  util.return %result, %p : tensor<4x8xf32>, tensor<2x16xf32>
}

// -----

// 2x3 and 3x2 have crossing boundaries. Keep the two existing dispatches.
// CHECK-LABEL: util.func public @crossing
// CHECK: %[[PRODUCER:.+]] = flow.dispatch.region -> (tensor<2x3xf32>)
// CHECK: linalg.matmul
// CHECK: flow.return
// CHECK: %[[FLAT:.+]] = tensor.collapse_shape %[[PRODUCER]] {{.*}} into tensor<6xf32>
// CHECK: tensor.expand_shape %[[FLAT]] {{.*}} into tensor<3x2xf32>
// CHECK: flow.dispatch.region -> (tensor<3x2xf16>)
// CHECK: arith.truncf
// CHECK: flow.return
util.func public @crossing(%lhs: tensor<2x32xf16>, %rhs: tensor<32x3xf16>) -> (tensor<3x2xf16>) {
  %z = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x3xf32>
  %fill = linalg.fill ins(%z : f32) outs(%empty : tensor<2x3xf32>) -> tensor<2x3xf32>
  %p = linalg.matmul ins(%lhs, %rhs : tensor<2x32xf16>, tensor<32x3xf16>) outs(%fill : tensor<2x3xf32>) -> tensor<2x3xf32>
  %a = tensor.collapse_shape %p [[0, 1]] : tensor<2x3xf32> into tensor<6xf32>
  %b = tensor.expand_shape %a [[0, 1]] output_shape [3, 2] : tensor<6xf32> into tensor<3x2xf32>
  %result_init = tensor.empty() : tensor<3x2xf16>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%b : tensor<3x2xf32>) outs(%result_init : tensor<3x2xf16>) {
  ^bb0(%v0: f32, %v1: f16):
    %v = arith.truncf %v0 : f32 to f16
    linalg.yield %v : f16
  } -> tensor<3x2xf16>
  util.return %result : tensor<3x2xf16>
}

// -----

// Refine each reassociation group independently. The second group has a
// leading unit on one side and a trailing unit on the other.
// GROUP-LABEL: @refine_groups
// GROUP: %[[EXP:.*]] = tensor.expand_shape {{.*}} {{\[}}[0], [1, 2], [3, 4], [5]] output_shape [2, 2, 3, 1, 5, 1]
// GROUP: tensor.collapse_shape %[[EXP]] {{\[}}[0, 1], [2], [3], [4, 5]]
util.func public @refine_groups(%arg0: tensor<2x6x5x1xf32>) -> tensor<4x3x1x5xf32> {
  %p = linalg.copy ins(%arg0 : tensor<2x6x5x1xf32>) outs(%arg0 : tensor<2x6x5x1xf32>) -> tensor<2x6x5x1xf32>
  %flat = tensor.collapse_shape %p [[0, 1], [2, 3]] : tensor<2x6x5x1xf32> into tensor<12x5xf32>
  %e = tensor.expand_shape %flat [[0, 1], [2, 3]] output_shape [4, 3, 1, 5] : tensor<12x5xf32> into tensor<4x3x1x5xf32>
  %q = linalg.copy ins(%e : tensor<4x3x1x5xf32>) outs(%e : tensor<4x3x1x5xf32>) -> tensor<4x3x1x5xf32>
  util.return %q : tensor<4x3x1x5xf32>
}

// -----

// If the reshapes already separate the two adds, recover the same grouping.
// CHECK-LABEL: @multi_use_matmul_adjacent_reshapes
// CHECK: flow.dispatch.region -> (tensor<2x16xf32>)
// CHECK: linalg.matmul
// CHECK: flow.return
// CHECK: flow.dispatch.region -> (tensor<2x16xf32>)
// CHECK: arith.addf
// CHECK-NOT: flow.return
// CHECK: arith.addf
// CHECK: flow.return
// CHECK-NOT: flow.dispatch.region
// CHECK: util.return
// OFF-LABEL: @multi_use_matmul_adjacent_reshapes
// OFF-COUNT-3: flow.dispatch.region
// OFF: util.return
util.func public @multi_use_matmul_adjacent_reshapes(%lhs: tensor<2x32xf32>, %rhs: tensor<32x16xf32>, %bias: tensor<32xf32>, %res: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<2x16xf32>) {
  %z = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x16xf32>
  %fill = linalg.fill ins(%z : f32) outs(%empty : tensor<2x16xf32>) -> tensor<2x16xf32>
  %p = linalg.matmul ins(%lhs, %rhs : tensor<2x32xf32>, tensor<32x16xf32>) outs(%fill : tensor<2x16xf32>) -> tensor<2x16xf32>
  %bias2 = tensor.expand_shape %bias [[0, 1]] output_shape [2, 16] : tensor<32xf32> into tensor<2x16xf32>
  %biased_init = tensor.empty() : tensor<2x16xf32>
  %biased = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%p, %bias2 : tensor<2x16xf32>, tensor<2x16xf32>) outs(%biased_init : tensor<2x16xf32>) {
  ^bb0(%v0: f32, %v1: f32, %v2: f32):
    %v = arith.addf %v0, %v1 : f32
    linalg.yield %v : f32
  } -> tensor<2x16xf32>
  %a = tensor.collapse_shape %biased [[0, 1]] : tensor<2x16xf32> into tensor<32xf32>
  %b = tensor.expand_shape %a [[0, 1]] output_shape [4, 8] : tensor<32xf32> into tensor<4x8xf32>
  %result_init = tensor.empty() : tensor<4x8xf32>
  %result = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%b, %res : tensor<4x8xf32>, tensor<4x8xf32>) outs(%result_init : tensor<4x8xf32>) {
  ^bb0(%v0: f32, %v1: f32, %v2: f32):
    %v = arith.addf %v0, %v1 : f32
    linalg.yield %v : f32
  } -> tensor<4x8xf32>
  util.return %result, %p : tensor<4x8xf32>, tensor<2x16xf32>
}

// -----

// Collapse the first pair and expand the last dimension. The same switch
// controls the existing disjoint case and the overlapping cases above.
// GROUP-LABEL: @disjoint_groups
// GROUP: %[[E:.+]] = tensor.expand_shape %arg0
// GROUP: tensor.collapse_shape %[[E]]
// GROUP-OFF-LABEL: @disjoint_groups
// GROUP-OFF: %[[C:.+]] = tensor.collapse_shape %arg0
// GROUP-OFF: tensor.expand_shape %[[C]]
util.func public @disjoint_groups(%arg0: tensor<2x3x12xf32>) -> tensor<6x3x4xf32> {
  %c = tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<2x3x12xf32> into tensor<6x12xf32>
  %e = tensor.expand_shape %c [[0], [1, 2]] output_shape [6, 3, 4] : tensor<6x12xf32> into tensor<6x3x4xf32>
  util.return %e : tensor<6x3x4xf32>
}

// -----

// A second use of the collapsed value keeps the overlapping pair in place.
// GROUP-LABEL: @shared_collapse
// GROUP: %[[P:.+]] = linalg.copy
// GROUP: %[[C:.+]] = tensor.collapse_shape %[[P]]
// GROUP: %[[E:.+]] = tensor.expand_shape %[[C]]
// GROUP: util.return %[[C]],
util.func public @shared_collapse(%arg0: tensor<2x6xf32>) -> (tensor<12xf32>, tensor<4x3xf32>) {
  %p = linalg.copy ins(%arg0 : tensor<2x6xf32>) outs(%arg0 : tensor<2x6xf32>) -> tensor<2x6xf32>
  %c = tensor.collapse_shape %p [[0, 1]] : tensor<2x6xf32> into tensor<12xf32>
  %e = tensor.expand_shape %c [[0, 1]] output_shape [4, 3] : tensor<12xf32> into tensor<4x3xf32>
  %q = linalg.copy ins(%e : tensor<4x3xf32>) outs(%e : tensor<4x3xf32>) -> tensor<4x3xf32>
  util.return %c, %q : tensor<12xf32>, tensor<4x3xf32>
}

// -----

// GROUP-LABEL: @zero_extent
// GROUP: %[[C:.+]] = tensor.collapse_shape
// GROUP: tensor.expand_shape %[[C]]
util.func public @zero_extent(%arg0: tensor<2x0xf32>) -> tensor<4x0xf32> {
  %p = linalg.copy ins(%arg0 : tensor<2x0xf32>) outs(%arg0 : tensor<2x0xf32>) -> tensor<2x0xf32>
  %c = tensor.collapse_shape %p [[0, 1]] : tensor<2x0xf32> into tensor<0xf32>
  %e = tensor.expand_shape %c [[0, 1]] output_shape [4, 0] : tensor<0xf32> into tensor<4x0xf32>
  %q = linalg.copy ins(%e : tensor<4x0xf32>) outs(%e : tensor<4x0xf32>) -> tensor<4x0xf32>
  util.return %q : tensor<4x0xf32>
}

// -----

// GROUP-LABEL: @dynamic_extent
// GROUP: %[[C:.+]] = tensor.collapse_shape
// GROUP: tensor.expand_shape %[[C]]
util.func public @dynamic_extent(%arg0: tensor<2x?xf32>, %n: index) -> tensor<?x4xf32> {
  %p = linalg.copy ins(%arg0 : tensor<2x?xf32>) outs(%arg0 : tensor<2x?xf32>) -> tensor<2x?xf32>
  %c = tensor.collapse_shape %p [[0, 1]] : tensor<2x?xf32> into tensor<?xf32>
  %e = tensor.expand_shape %c [[0, 1]] output_shape [%n, 4] : tensor<?xf32> into tensor<?x4xf32>
  %q = linalg.copy ins(%e : tensor<?x4xf32>) outs(%e : tensor<?x4xf32>) -> tensor<?x4xf32>
  util.return %q : tensor<?x4xf32>
}
