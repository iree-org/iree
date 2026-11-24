// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-i8mm=true enable-arm-bf16=true}))" --split-input-file | FileCheck %s
// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-i8mm=true enable-arm-bf16=true}))" --split-input-file | FileCheck %s --check-prefix=LOOP
// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{enable-arm-i8mm=true enable-arm-bf16=true}))" --split-input-file | FileCheck %s --check-prefix=NOCONV

// The SVE MMLA lowering converts the accumulator to the MMLA 2x2 sub-tile
// layout (vector.interleave) and back (vector.deinterleave). When the
// accumulator is carried by a reduction loop, both conversions are hoisted out
// of it and the loop carries the MMLA sub-tiles.
//
// The CHECK lines follow the tile carried last: its MMLA reads the loop's
// last iter_arg and is yielded last. The LOOP lines check that no layout
// conversion is left anywhere between scf.for and scf.yield, and NOCONV that
// no util.hoistable_conversion survives the pass.

// NOCONV-NOT: util.hoistable_conversion

#matmul_trait = {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}

// CHECK-LABEL: func.func @k_loop_i8
// CHECK-COUNT-4: vector.interleave
// CHECK-NOT:     vector.interleave
// CHECK:         scf.for {{.*}} iter_args({{.*}}%[[ACC:[a-zA-Z0-9]+]] = %{{[a-zA-Z0-9]+}}) -> ({{.*}}vector<[4]xi32>) {
// CHECK-COUNT-15: arm_sve.smmla %{{.+}} : {{.+}} to vector<[4]xi32>
// CHECK:           %[[MM:.+]] = arm_sve.smmla %[[ACC]], %{{.+}} : {{.+}} to vector<[4]xi32>
// CHECK-NOT:       arm_sve.smmla
// CHECK:           scf.yield {{.*}}%[[MM]] : {{.*}}vector<[4]xi32>{{$}}
// CHECK-NEXT:    }
// CHECK-NOT:     vector.interleave
// CHECK-COUNT-4: vector.deinterleave
// CHECK-NOT:     vector.deinterleave
// CHECK:         return

// LOOP-LABEL: func.func @k_loop_i8
// LOOP:         scf.for
// LOOP-NOT:       vector.interleave
// LOOP-NOT:       vector.deinterleave
// LOOP:           scf.yield

func.func @k_loop_i8(%lhs: memref<?x8x8xi8>, %rhs: memref<?x?x8xi8>, %init: vector<8x[8]xi32>, %k: index) -> vector<8x[8]xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0 : i8
  %0 = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %init) -> (vector<8x[8]xi32>) {
    %l = vector.transfer_read %lhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x8x8xi8>, vector<8x8xi8>
    %r = vector.transfer_read %rhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x?x8xi8>, vector<[8]x8xi8>
    %1 = vector.contract #matmul_trait %l, %r, %acc : vector<8x8xi8>, vector<[8]x8xi8> into vector<8x[8]xi32>
    scf.yield %1 : vector<8x[8]xi32>
  }
  return %0 : vector<8x[8]xi32>
}

// -----

#matmul_trait = {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}

// CHECK-LABEL: func.func @k_loop_bf16
// CHECK-COUNT-4: vector.interleave
// CHECK-NOT:     vector.interleave
// CHECK:         scf.for {{.*}} iter_args({{.*}}%[[ACC:[a-zA-Z0-9]+]] = %{{[a-zA-Z0-9]+}}) -> ({{.*}}vector<[4]xf32>) {
// CHECK-COUNT-15: arm_sve.intr.bfmmla %{{.+}} : {{.+}} to vector<[4]xf32>
// CHECK:           %[[MM:.+]] = arm_sve.intr.bfmmla %[[ACC]], %{{.+}} : {{.+}} to vector<[4]xf32>
// CHECK-NOT:       arm_sve.intr.bfmmla
// CHECK:           scf.yield {{.*}}%[[MM]] : {{.*}}vector<[4]xf32>{{$}}
// CHECK-NEXT:    }
// CHECK-NOT:     vector.interleave
// CHECK-COUNT-4: vector.deinterleave
// CHECK-NOT:     vector.deinterleave
// CHECK:         return

// LOOP-LABEL: func.func @k_loop_bf16
// LOOP:         scf.for
// LOOP-NOT:       vector.interleave
// LOOP-NOT:       vector.deinterleave
// LOOP:           scf.yield

func.func @k_loop_bf16(%lhs: memref<?x8x4xbf16>, %rhs: memref<?x?x4xbf16>, %init: vector<8x[8]xf32>, %k: index) -> vector<8x[8]xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0.0 : bf16
  %0 = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %init) -> (vector<8x[8]xf32>) {
    %l = vector.transfer_read %lhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x8x4xbf16>, vector<8x4xbf16>
    %r = vector.transfer_read %rhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x?x4xbf16>, vector<[8]x4xbf16>
    %1 = vector.contract #matmul_trait %l, %r, %acc : vector<8x4xbf16>, vector<[8]x4xbf16> into vector<8x[8]xf32>
    scf.yield %1 : vector<8x[8]xf32>
  }
  return %0 : vector<8x[8]xf32>
}

// -----

// CHECK-LABEL: func.func @k_loop_vecmat_i8
// CHECK-SAME:    %{{[a-zA-Z0-9]+}}: memref<?x8xi8>, %{{[a-zA-Z0-9]+}}: memref<?x?x8xi8>, %[[INIT:[a-zA-Z0-9]+]]: vector<[8]xi32>
// CHECK:         %[[INIT64:.+]] = vector.bitcast %[[INIT]] : vector<[8]xi32> to vector<[4]xi64>
// CHECK:         vector.interleave %[[INIT64]], %{{.+}} : vector<[4]xi64>
// CHECK-NOT:     vector.interleave
// CHECK:         scf.for {{.*}} iter_args({{.*}}%[[ACC:[a-zA-Z0-9]+]] = %{{[a-zA-Z0-9]+}}) -> ({{.*}}vector<[4]xi32>) {
// CHECK-COUNT-3: arm_sve.smmla %{{.+}} : {{.+}} to vector<[4]xi32>
// CHECK:           %[[MM:.+]] = arm_sve.smmla %[[ACC]], %{{.+}} : {{.+}} to vector<[4]xi32>
// CHECK-NOT:       arm_sve.smmla
// CHECK:           scf.yield {{.*}}%[[MM]] : {{.*}}vector<[4]xi32>{{$}}
// CHECK-NEXT:    }
// CHECK-NOT:     vector.interleave
// CHECK:         %[[EVEN:.+]], %{{.+}} = vector.deinterleave
// CHECK-NOT:     vector.deinterleave
// CHECK:         %[[RES:.+]] = vector.bitcast %[[EVEN]] : vector<[4]xi64> to vector<[8]xi32>
// CHECK:         return %[[RES]]

// LOOP-LABEL: func.func @k_loop_vecmat_i8
// LOOP:         scf.for
// LOOP-NOT:       vector.interleave
// LOOP-NOT:       vector.deinterleave
// LOOP:           scf.yield
func.func @k_loop_vecmat_i8(%lhs: memref<?x8xi8>, %rhs: memref<?x?x8xi8>, %init: vector<[8]xi32>, %k: index) -> vector<[8]xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0 : i8
  %0 = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %init) -> (vector<[8]xi32>) {
    %l = vector.transfer_read %lhs[%i, %c0], %pad {in_bounds = [true]} : memref<?x8xi8>, vector<8xi8>
    %r = vector.transfer_read %rhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x?x8xi8>, vector<[8]x8xi8>
    %1 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %l, %r, %acc : vector<8xi8>, vector<[8]x8xi8> into vector<[8]xi32>
    scf.yield %1 : vector<[8]xi32>
  }
  return %0 : vector<[8]xi32>
}

// -----

#matmul_trait = {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}

// Signed LHS x unsigned RHS: there is no "summla", so usmmla takes the
// unsigned RHS tile first and the signed LHS tile second, on transposed
// accumulator sub-tiles (an i32-element interleave of the two rows).

// CHECK-LABEL: func.func @k_loop_unrolled_signed_unsigned
// CHECK-SAME:    %[[L0:[a-zA-Z0-9]+]]: vector<2x8xi8>, %[[R0:[a-zA-Z0-9]+]]: vector<[2]x8xi8>, %[[L1:[a-zA-Z0-9]+]]: vector<2x8xi8>, %[[R1:[a-zA-Z0-9]+]]: vector<[2]x8xi8>, %[[INIT:[a-zA-Z0-9]+]]: vector<2x[2]xi32>
// CHECK-DAG:     %[[I0:.+]] = vector.extract %[[INIT]][0] : vector<[2]xi32>
// CHECK-DAG:     %[[I1:.+]] = vector.extract %[[INIT]][1] : vector<[2]xi32>
// CHECK:         vector.interleave %[[I0]], %[[I1]] : vector<[2]xi32> -> vector<[4]xi32>
// CHECK-NOT:     vector.interleave
// CHECK:         scf.for {{.*}} iter_args({{.*}}%[[ACC:[a-zA-Z0-9]+]] = %{{[a-zA-Z0-9]+}}) -> ({{.*}}vector<[4]xi32>) {
// CHECK:           vector.extract %[[L0]][0]
// CHECK:           %[[LT0:.+]] = arm_sve.dupq_lane
// CHECK:           vector.shape_cast %[[R0]]
// CHECK:           %[[RT0:.+]] = vector.scalable.extract
// CHECK:           %[[MM0:.+]] = arm_sve.usmmla %[[ACC]], %[[RT0]], %[[LT0]] : vector<[16]xi8> to vector<[4]xi32>
// CHECK:           vector.extract %[[L1]][0]
// CHECK:           %[[LT1:.+]] = arm_sve.dupq_lane
// CHECK:           vector.shape_cast %[[R1]]
// CHECK:           %[[RT1:.+]] = vector.scalable.extract
// CHECK:           %[[MM1:.+]] = arm_sve.usmmla %[[MM0]], %[[RT1]], %[[LT1]] : vector<[16]xi8> to vector<[4]xi32>
// CHECK:           scf.yield {{.*}}%[[MM1]] : {{.*}}vector<[4]xi32>{{$}}
// CHECK-NEXT:    }
// CHECK-NOT:     vector.interleave
// CHECK:         %[[EVEN:.+]], %[[ODD:.+]] = vector.deinterleave %{{.+}} : vector<[4]xi32> -> vector<[2]xi32>
// CHECK:         %[[OUT0:.+]] = vector.insert %[[EVEN]], %{{.+}} [0] : vector<[2]xi32> into vector<2x[2]xi32>
// CHECK:         %[[OUT1:.+]] = vector.insert %[[ODD]], %[[OUT0]] [1] : vector<[2]xi32> into vector<2x[2]xi32>
// CHECK:         return %[[OUT1]]

// LOOP-LABEL: func.func @k_loop_unrolled_signed_unsigned
// LOOP:         scf.for
// LOOP-NOT:       vector.interleave
// LOOP-NOT:       vector.deinterleave
// LOOP:           scf.yield
func.func @k_loop_unrolled_signed_unsigned(%l0: vector<2x8xi8>, %r0: vector<[2]x8xi8>, %l1: vector<2x8xi8>, %r1: vector<[2]x8xi8>, %init: vector<2x[2]xi32>, %k: index) -> vector<2x[2]xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %init) -> (vector<2x[2]xi32>) {
    %a0 = arith.extsi %l0 : vector<2x8xi8> to vector<2x8xi32>
    %b0 = arith.extui %r0 : vector<[2]x8xi8> to vector<[2]x8xi32>
    %1 = vector.contract #matmul_trait %a0, %b0, %acc : vector<2x8xi32>, vector<[2]x8xi32> into vector<2x[2]xi32>
    %a1 = arith.extsi %l1 : vector<2x8xi8> to vector<2x8xi32>
    %b1 = arith.extui %r1 : vector<[2]x8xi8> to vector<[2]x8xi32>
    %2 = vector.contract #matmul_trait %a1, %b1, %1 : vector<2x8xi32>, vector<[2]x8xi32> into vector<2x[2]xi32>
    scf.yield %2 : vector<2x[2]xi32>
  }
  return %0 : vector<2x[2]xi32>
}

// -----

#matmul_trait = {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}

// Without a loop, the conversions are inlined in place.

// CHECK-LABEL: func.func @no_loop_i8
// CHECK:         vector.interleave
// CHECK:         arm_sve.smmla
// CHECK:         vector.deinterleave
// CHECK:         return
func.func @no_loop_i8(%lhs: vector<2x8xi8>, %rhs: vector<[2]x8xi8>, %acc: vector<2x[2]xi32>) -> vector<2x[2]xi32> {
  %0 = vector.contract #matmul_trait %lhs, %rhs, %acc : vector<2x8xi8>, vector<[2]x8xi8> into vector<2x[2]xi32>
  return %0 : vector<2x[2]xi32>
}

// Unsigned x unsigned: ummla on the ordinary (i64-pair interleaved) layout.

// CHECK-LABEL: func.func @no_loop_ummla
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]: vector<2x8xi8>, %[[RHS:[a-zA-Z0-9]+]]: vector<[2]x8xi8>
// CHECK:         vector.extract %[[LHS]][0]
// CHECK:         %[[LT:.+]] = arm_sve.dupq_lane
// CHECK:         vector.shape_cast %[[RHS]]
// CHECK:         %[[RT:.+]] = vector.scalable.extract
// CHECK:         vector.bitcast {{.*}} : vector<[2]xi32> to vector<[1]xi64>
// CHECK:         vector.interleave {{.*}} : vector<[1]xi64> -> vector<[2]xi64>
// CHECK:         arm_sve.ummla %{{.+}}, %[[LT]], %[[RT]] : vector<[16]xi8> to vector<[4]xi32>
// CHECK:         vector.deinterleave {{.*}} : vector<[2]xi64> -> vector<[1]xi64>
// CHECK:         return
func.func @no_loop_ummla(%lhs: vector<2x8xi8>, %rhs: vector<[2]x8xi8>, %acc: vector<2x[2]xi32>) -> vector<2x[2]xi32> {
  %a = arith.extui %lhs : vector<2x8xi8> to vector<2x8xi32>
  %b = arith.extui %rhs : vector<[2]x8xi8> to vector<[2]x8xi32>
  %0 = vector.contract #matmul_trait %a, %b, %acc : vector<2x8xi32>, vector<[2]x8xi32> into vector<2x[2]xi32>
  return %0 : vector<2x[2]xi32>
}

// Unsigned LHS x signed RHS: usmmla without swapping, on the ordinary layout.

// CHECK-LABEL: func.func @no_loop_unsigned_signed
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]: vector<2x8xi8>, %[[RHS:[a-zA-Z0-9]+]]: vector<[2]x8xi8>
// CHECK:         vector.extract %[[LHS]][0]
// CHECK:         %[[LT:.+]] = arm_sve.dupq_lane
// CHECK:         vector.shape_cast %[[RHS]]
// CHECK:         %[[RT:.+]] = vector.scalable.extract
// CHECK:         vector.interleave {{.*}} : vector<[1]xi64> -> vector<[2]xi64>
// CHECK:         arm_sve.usmmla %{{.+}}, %[[LT]], %[[RT]] : vector<[16]xi8> to vector<[4]xi32>
// CHECK:         vector.deinterleave {{.*}} : vector<[2]xi64> -> vector<[1]xi64>
// CHECK:         return
func.func @no_loop_unsigned_signed(%lhs: vector<2x8xi8>, %rhs: vector<[2]x8xi8>, %acc: vector<2x[2]xi32>) -> vector<2x[2]xi32> {
  %a = arith.extui %lhs : vector<2x8xi8> to vector<2x8xi32>
  %b = arith.extsi %rhs : vector<[2]x8xi8> to vector<[2]x8xi32>
  %0 = vector.contract #matmul_trait %a, %b, %acc : vector<2x8xi32>, vector<[2]x8xi32> into vector<2x[2]xi32>
  return %0 : vector<2x[2]xi32>
}

// Signed x unsigned vecmat: swapped usmmla on transposed sub-tiles; the
// accumulator row is interleaved with itself and the even elements (row 0)
// are returned.

// CHECK-LABEL: func.func @no_loop_vecmat_signed_unsigned
// CHECK-SAME:    %[[LHS:[a-zA-Z0-9]+]]: vector<8xi8>, %[[RHS:[a-zA-Z0-9]+]]: vector<[4]x8xi8>, %[[ACC:[a-zA-Z0-9]+]]: vector<[4]xi32>
// CHECK:         vector.shuffle %[[LHS]], %[[LHS]]
// CHECK:         %[[LT:.+]] = arm_sve.dupq_lane
// CHECK:         vector.shape_cast %[[RHS]]
// CHECK:         vector.interleave %[[ACC]], %[[ACC]] : vector<[4]xi32> -> vector<[8]xi32>
// CHECK-COUNT-2: arm_sve.usmmla %{{.+}}, %{{.+}}, %[[LT]] : vector<[16]xi8> to vector<[4]xi32>
// CHECK:         %[[EVEN:.+]], %{{.+}} = vector.deinterleave %{{.+}} : vector<[8]xi32> -> vector<[4]xi32>
// CHECK:         return %[[EVEN]]
func.func @no_loop_vecmat_signed_unsigned(%lhs: vector<8xi8>, %rhs: vector<[4]x8xi8>, %acc: vector<[4]xi32>) -> vector<[4]xi32> {
  %a = arith.extsi %lhs : vector<8xi8> to vector<8xi32>
  %b = arith.extui %rhs : vector<[4]x8xi8> to vector<[4]x8xi32>
  %0 = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %a, %b, %acc : vector<8xi32>, vector<[4]x8xi32> into vector<[4]xi32>
  return %0 : vector<[4]xi32>
}

// -----

#matmul_trait = {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}

// A masked contraction is left to the generic, mask-aware lowering by every
// MMLA pattern: no MMLA and no layout conversion.

// CHECK-LABEL: func.func @k_loop_masked_i8
// CHECK:         scf.for
// CHECK-NOT:       arm_sve.
// CHECK-NOT:       vector.interleave
// CHECK:           scf.yield
// CHECK:         return
func.func @k_loop_masked_i8(%lhs: memref<?x8x8xi8>, %rhs: memref<?x?x8xi8>, %init: vector<8x[8]xi32>, %k: index, %m: index, %n: index) -> vector<8x[8]xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %pad = arith.constant 0 : i8
  %mask = vector.create_mask %m, %n, %c8 : vector<8x[8]x8xi1>
  %0 = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %init) -> (vector<8x[8]xi32>) {
    %l = vector.transfer_read %lhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x8x8xi8>, vector<8x8xi8>
    %r = vector.transfer_read %rhs[%i, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x?x8xi8>, vector<[8]x8xi8>
    %1 = vector.mask %mask { vector.contract #matmul_trait %l, %r, %acc : vector<8x8xi8>, vector<[8]x8xi8> into vector<8x[8]xi32> } : vector<8x[8]x8xi1> -> vector<8x[8]xi32>
    scf.yield %1 : vector<8x[8]xi32>
  }
  return %0 : vector<8x[8]xi32>
}
