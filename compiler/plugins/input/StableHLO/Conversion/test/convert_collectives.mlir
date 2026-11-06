// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(iree-stablehlo-legalize-custom-calls),iree-stablehlo-to-iree-input,cse)' \
// RUN:   %s | FileCheck %s

// CHECK-LABEL: @replica_id
func.func @replica_id() -> tensor<ui32> {
  // CHECK-DAG: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK-DAG: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]] : index
  // CHECK-DAG: %[[CAST:.+]] = arith.index_castui %[[RANK]] : index to i32
  // CHECK-DAG: %[[TENSOR:.+]] = tensor.from_elements %[[CAST]] : tensor<i32>
  // CHECK-DAG: return %[[TENSOR]] : tensor<i32>
  %id = stablehlo.replica_id : tensor<ui32>
  return %id : tensor<ui32>
}

// -----

// Variadic collectives share a channel and preserve every operand/result pair.
// CHECK-LABEL: @all_reduce_variadic
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4xf32>, %[[ARG1:.+]]: tensor<4xf32>)
func.func @all_reduce_variadic(%lhs: tensor<4xf32>, %rhs: tensor<4xf32>)
    -> (tensor<4xf32>, tensor<4xf32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY0:.+]] = tensor.empty() : tensor<4xf32>
  // CHECK: %[[REDUCE0:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY0]], %[[ARG0]], %[[CHANNEL]]
  // CHECK: %[[REDUCE1:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY0]], %[[ARG1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %sum = stablehlo.add %x, %y : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
  // CHECK: return %[[REDUCE0]], %[[REDUCE1]] : tensor<4xf32>, tensor<4xf32>
  return %out#0, %out#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// CHECK-LABEL: @all_reduce_variadic_uint
// CHECK-SAME: (%[[UINT_ARG0:.+]]: tensor<4xi32> {{.*}}, %[[UINT_ARG1:.+]]: tensor<4xi32> {{.*}})
func.func @all_reduce_variadic_uint(%lhs: tensor<4xui32>, %rhs: tensor<4xui32>)
    -> (tensor<4xui32>, tensor<4xui32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: flow.collective.all_reduce maximum, ui32, {{.*}}, %[[UINT_ARG0]], %[[CHANNEL]]
  // CHECK: flow.collective.all_reduce maximum, ui32, {{.*}}, %[[UINT_ARG1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
      %maximum = stablehlo.maximum %x, %y : tensor<ui32>
      stablehlo.return %maximum : tensor<ui32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xui32>, tensor<4xui32>) -> (tensor<4xui32>, tensor<4xui32>)
  return %out#0, %out#1 : tensor<4xui32>, tensor<4xui32>
}

// -----

// Inputs are promoted to the reducer element type before the collective.
// CHECK-LABEL: @all_reduce_variadic_promoted_float
// CHECK-SAME: (%[[HALF0:.+]]: tensor<4xf16>, %[[HALF1:.+]]: tensor<4xf16>)
func.func @all_reduce_variadic_promoted_float(%lhs: tensor<4xf16>,
                                              %rhs: tensor<4xf16>)
    -> (tensor<4xf32>, tensor<4xf32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[PROMOTE0:.+]] = arith.extf %[[HALF0]] : tensor<4xf16> to tensor<4xf32>
  // CHECK: %[[EMPTY0:.+]] = tensor.empty() : tensor<4xf32>
  // CHECK: %[[REDUCE0:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY0]], %[[PROMOTE0]], %[[CHANNEL]]
  // CHECK: %[[PROMOTE1:.+]] = arith.extf %[[HALF1]] : tensor<4xf16> to tensor<4xf32>
  // CHECK: %[[REDUCE1:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY0]], %[[PROMOTE1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %sum = stablehlo.add %x, %y : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xf16>, tensor<4xf16>) -> (tensor<4xf32>, tensor<4xf32>)
  // CHECK: return %[[REDUCE0]], %[[REDUCE1]] : tensor<4xf32>, tensor<4xf32>
  return %out#0, %out#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// Unsigned narrow inputs use zero extension while retaining an unsigned
// collective element type.
// CHECK-LABEL: @all_reduce_variadic_promoted_uint
// CHECK-SAME: (%[[NARROW0:.+]]: tensor<4xi8> {{.*}}, %[[NARROW1:.+]]: tensor<4xi8> {{.*}})
func.func @all_reduce_variadic_promoted_uint(%lhs: tensor<4xui8>,
                                             %rhs: tensor<4xui8>)
    -> (tensor<4xui32>, tensor<4xui32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[PROMOTE0:.+]] = arith.extui %[[NARROW0]] : tensor<4xi8> to tensor<4xi32>
  // CHECK: flow.collective.all_reduce maximum, ui32, {{.*}}, %[[PROMOTE0]], %[[CHANNEL]]
  // CHECK: %[[PROMOTE1:.+]] = arith.extui %[[NARROW1]] : tensor<4xi8> to tensor<4xi32>
  // CHECK: flow.collective.all_reduce maximum, ui32, {{.*}}, %[[PROMOTE1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
      %maximum = stablehlo.maximum %x, %y : tensor<ui32>
      stablehlo.return %maximum : tensor<ui32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xui8>, tensor<4xui8>) -> (tensor<4xui32>, tensor<4xui32>)
  return %out#0, %out#1 : tensor<4xui32>, tensor<4xui32>
}

// -----

// Signed inputs are sign-extended before reduction.
// CHECK-LABEL: @all_reduce_promoted_signed
// CHECK-SAME: (%[[SIGNED:.+]]: tensor<4xi8>)
func.func @all_reduce_promoted_signed(%input: tensor<4xi8>) -> tensor<4xi32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[PROMOTE:.+]] = arith.extsi %[[SIGNED]] : tensor<4xi8> to tensor<4xi32>
  // CHECK: flow.collective.all_reduce sum, si32, {{.*}}, %[[PROMOTE]], %[[CHANNEL]]
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi8>) -> tensor<4xi32>
  return %out : tensor<4xi32>
}

// -----

// Equal-width f16 and bf16 values convert through f32 before reduction.
// CHECK-LABEL: @all_reduce_promoted_equal_width_float
// CHECK-SAME: (%[[HALF:.+]]: tensor<4xf16>)
func.func @all_reduce_promoted_equal_width_float(%input: tensor<4xf16>)
    -> tensor<4xbf16> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EXTENDED:.+]] = arith.extf %[[HALF]] : tensor<4xf16> to tensor<4xf32>
  // CHECK: %[[PROMOTE:.+]] = arith.truncf %[[EXTENDED]] : tensor<4xf32> to tensor<4xbf16>
  // CHECK: flow.collective.all_reduce sum, bf16, {{.*}}, %[[PROMOTE]], %[[CHANNEL]]
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<bf16>, %y: tensor<bf16>):
      %sum = stablehlo.add %x, %y : tensor<bf16>
      stablehlo.return %sum : tensor<bf16>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xf16>) -> tensor<4xbf16>
  return %out : tensor<4xbf16>
}

// -----

// Signless StableHLO integers carry signed semantics for minimum/maximum.
// CHECK-LABEL: @all_reduce_minimum_signed_integer
func.func @all_reduce_minimum_signed_integer() -> tensor<4xi32> {
  // CHECK: flow.collective.all_reduce minimum, si32,
  %input = stablehlo.constant dense<[-3, -1, -2, -4]> : tensor<4xi32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %minimum = stablehlo.minimum %x, %y : tensor<i32>
      stablehlo.return %minimum : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi32>) -> tensor<4xi32>
  return %out : tensor<4xi32>
}

// -----

// CHECK-LABEL: @all_reduce_maximum_signed_integer
func.func @all_reduce_maximum_signed_integer() -> tensor<4xi32> {
  // CHECK: %[[NEGATIVE:.+]] = arith.constant dense<[-3, -1, -2, -4]> : tensor<4xi32>
  // CHECK: flow.collective.all_reduce maximum, si32, {{.*}}, %[[NEGATIVE]],
  %input = stablehlo.constant dense<[-3, -1, -2, -4]> : tensor<4xi32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %maximum = stablehlo.maximum %x, %y : tensor<i32>
      stablehlo.return %maximum : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi32>) -> tensor<4xi32>
  return %out : tensor<4xi32>
}

// -----

// Explicit unsigned StableHLO integers retain unsigned collective metadata.
// CHECK-LABEL: @all_reduce_minimum_unsigned_integer
func.func @all_reduce_minimum_unsigned_integer(%input: tensor<4xui32>)
    -> tensor<4xui32> {
  // CHECK: flow.collective.all_reduce minimum, ui32,
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
      %minimum = stablehlo.minimum %x, %y : tensor<ui32>
      stablehlo.return %minimum : tensor<ui32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xui32>) -> tensor<4xui32>
  return %out : tensor<4xui32>
}

// -----

// Boolean AND is equivalent to unsigned minimum on zero-extended values.
// CHECK-LABEL: @all_reduce_boolean_and
// CHECK-SAME: (%[[AND0:.+]]: tensor<4xi1>, %[[AND1:.+]]: tensor<4xi1>)
func.func @all_reduce_boolean_and(%lhs: tensor<4xi1>, %rhs: tensor<4xi1>)
    -> (tensor<4xi1>, tensor<4xi1>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[AND0_EXT:.+]] = arith.extui %[[AND0]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4xi8>
  // CHECK: %[[AND0_REDUCE:.+]] = flow.collective.all_reduce minimum, ui8, %[[EMPTY]], %[[AND0_EXT]], %[[CHANNEL]]
  // CHECK: %[[AND0_RESULT:.+]] = arith.trunci %[[AND0_REDUCE]] : tensor<4xi8> to tensor<4xi1>
  // CHECK: %[[AND1_EXT:.+]] = arith.extui %[[AND1]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: %[[AND1_REDUCE:.+]] = flow.collective.all_reduce minimum, ui8, %[[EMPTY]], %[[AND1_EXT]], %[[CHANNEL]]
  // CHECK: %[[AND1_RESULT:.+]] = arith.trunci %[[AND1_REDUCE]] : tensor<4xi8> to tensor<4xi1>
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %reduced = stablehlo.and %x, %y : tensor<i1>
      stablehlo.return %reduced : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi1>, tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi1>)
  // CHECK: return %[[AND0_RESULT]], %[[AND1_RESULT]] : tensor<4xi1>, tensor<4xi1>
  return %out#0, %out#1 : tensor<4xi1>, tensor<4xi1>
}

// -----

// Boolean OR is equivalent to unsigned maximum on zero-extended values.
// CHECK-LABEL: @all_reduce_boolean_or
// CHECK-SAME: (%[[OR0:.+]]: tensor<4xi1>, %[[OR1:.+]]: tensor<4xi1>)
func.func @all_reduce_boolean_or(%lhs: tensor<4xi1>, %rhs: tensor<4xi1>)
    -> (tensor<4xi1>, tensor<4xi1>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[OR0_EXT:.+]] = arith.extui %[[OR0]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4xi8>
  // CHECK: %[[OR0_REDUCE:.+]] = flow.collective.all_reduce maximum, ui8, %[[EMPTY]], %[[OR0_EXT]], %[[CHANNEL]]
  // CHECK: %[[OR0_RESULT:.+]] = arith.trunci %[[OR0_REDUCE]] : tensor<4xi8> to tensor<4xi1>
  // CHECK: %[[OR1_EXT:.+]] = arith.extui %[[OR1]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: %[[OR1_REDUCE:.+]] = flow.collective.all_reduce maximum, ui8, %[[EMPTY]], %[[OR1_EXT]], %[[CHANNEL]]
  // CHECK: %[[OR1_RESULT:.+]] = arith.trunci %[[OR1_REDUCE]] : tensor<4xi8> to tensor<4xi1>
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %reduced = stablehlo.or %x, %y : tensor<i1>
      stablehlo.return %reduced : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi1>, tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi1>)
  // CHECK: return %[[OR0_RESULT]], %[[OR1_RESULT]] : tensor<4xi1>, tensor<4xi1>
  return %out#0, %out#1 : tensor<4xi1>, tensor<4xi1>
}

// -----

// Boolean XOR is the parity of an unsigned sum; two members fit in ui8.
// CHECK-LABEL: @all_reduce_boolean_xor
// CHECK-SAME: (%[[XOR0:.+]]: tensor<4xi1>, %[[XOR1:.+]]: tensor<4xi1>)
func.func @all_reduce_boolean_xor(%lhs: tensor<4xi1>, %rhs: tensor<4xi1>)
    -> (tensor<4xi1>, tensor<4xi1>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[XOR0_EXT:.+]] = arith.extui %[[XOR0]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4xi8>
  // CHECK: %[[XOR0_REDUCE:.+]] = flow.collective.all_reduce sum, ui8, %[[EMPTY]], %[[XOR0_EXT]], %[[CHANNEL]]
  // CHECK: %[[XOR0_RESULT:.+]] = arith.trunci %[[XOR0_REDUCE]] : tensor<4xi8> to tensor<4xi1>
  // CHECK: %[[XOR1_EXT:.+]] = arith.extui %[[XOR1]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: %[[XOR1_REDUCE:.+]] = flow.collective.all_reduce sum, ui8, %[[EMPTY]], %[[XOR1_EXT]], %[[CHANNEL]]
  // CHECK: %[[XOR1_RESULT:.+]] = arith.trunci %[[XOR1_REDUCE]] : tensor<4xi8> to tensor<4xi1>
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %reduced = stablehlo.xor %x, %y : tensor<i1>
      stablehlo.return %reduced : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi1>, tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi1>)
  // CHECK: return %[[XOR0_RESULT]], %[[XOR1_RESULT]] : tensor<4xi1>, tensor<4xi1>
  return %out#0, %out#1 : tensor<4xi1>, tensor<4xi1>
}

// -----

// Unsigned comparisons in a generic reducer retain unsigned semantics after
// gathering values for the ordered fold.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  // CHECK-LABEL: @unsigned_compare_subtract
  func.func @unsigned_compare_subtract(%input: tensor<2xui32>)
      -> tensor<2xui32> {
    // CHECK: flow.collective.all_gather ui32,
    // CHECK: arith.cmpi ugt,
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
      %p = stablehlo.compare GT, %x, %y, UNSIGNED : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
      %d = stablehlo.subtract %x, %y : tensor<ui32>
      %v = stablehlo.select %p, %d, %y : tensor<i1>, tensor<ui32>
      stablehlo.return %v : tensor<ui32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xui32>) -> tensor<2xui32>
    return %out : tensor<2xui32>
  }
}

// -----

// Unsigned narrow inputs are zero-extended before the generic ui32 gather.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  // CHECK-LABEL: @unsigned_promoted
  func.func @unsigned_promoted(%input: tensor<2xui8>) -> tensor<2xui32> {
    // CHECK: %[[PROMOTED:.+]] = arith.extui {{.*}} : tensor<2xi8> to tensor<2xi32>
    // CHECK: flow.collective.all_gather ui32,
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
      %p = stablehlo.compare GT, %x, %y, UNSIGNED : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
      %d = stablehlo.subtract %x, %y : tensor<ui32>
      %v = stablehlo.select %p, %d, %y : tensor<i1>, tensor<ui32>
      stablehlo.return %v : tensor<ui32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xui8>) -> tensor<2xui32>
    return %out : tensor<2xui32>
  }
}

// -----

// Boolean reducer inputs use ui8 carriers around the generic gather and fold.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  // CHECK-LABEL: @boolean_not_left
  func.func @boolean_not_left(%input: tensor<2xi1>) -> tensor<2xi1> {
    // CHECK: arith.extui {{.*}} : tensor<2xi1> to tensor<2xi8>
    // CHECK: flow.collective.all_gather ui8,
    // CHECK: arith.trunci {{.*}} : tensor<?x2xi8> to tensor<?x2xi1>
    // CHECK: scf.for
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %v = stablehlo.not %x : tensor<i1>
      stablehlo.return %v : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xi1>) -> tensor<2xi1>
    return %out : tensor<2xi1>
  }
}

// -----

// A scalar reducer gathers into a rank-one ui8 carrier and reconstructs a
// scalar before the generic fold.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  // CHECK-LABEL: @boolean_not_left_rank0
  func.func @boolean_not_left_rank0(%input: tensor<i1>) -> tensor<i1> {
    // CHECK: arith.extui {{.*}} : tensor<i1> to tensor<i8>
    // CHECK: flow.collective.all_gather ui8,
    // CHECK-SAME: tensor<?xi8>
    // CHECK: arith.trunci {{.*}} : tensor<?xi8> to tensor<?xi1>
    // CHECK: tensor.from_elements {{.*}} : tensor<i1>
    // CHECK: scf.for
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %v = stablehlo.not %x : tensor<i1>
      stablehlo.return %v : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<i1>) -> tensor<i1>
    return %out : tensor<i1>
  }
}

// -----

// Integer bitwise reducers use one packed bit-plane collective per operand.
// The variadic operands have different ranks and are promoted to i32 first.
// CHECK-LABEL: @all_reduce_integer_and_variadic
func.func @all_reduce_integer_and_variadic(%vector: tensor<2xui8>,
                                            %scalar: tensor<i16>)
    -> (tensor<2xi32>, tensor<i32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: arith.extui {{.*}} : tensor<2xi8> to tensor<2xi32>
  // CHECK: linalg.generic {{.*}} ins({{.*}} : tensor<2xi32>) outs({{.*}} : tensor<2x32xi8>)
  // CHECK: flow.collective.all_reduce minimum, ui8, {{.*}} : (tensor<2x32xi8>, tensor<2x32xi8>, !flow.channel) -> {{.*}} as tensor<2x32xi8>
  // CHECK: linalg.generic {{.*}} ins({{.*}} : tensor<2x32xi8>) outs({{.*}} : tensor<2xi32>)
  // CHECK: linalg.generic {{.*}} ins({{.*}} : tensor<i32>) outs({{.*}} : tensor<32xi8>)
  // CHECK: flow.collective.all_reduce minimum, ui8, {{.*}} : (tensor<32xi8>, tensor<32xi8>, !flow.channel) -> {{.*}} as tensor<32xi8>
  // CHECK: linalg.generic {{.*}} ins({{.*}} : tensor<32xi8>) outs({{.*}} : tensor<i32>)
  %out:2 = "stablehlo.all_reduce"(%vector, %scalar) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %reduced = stablehlo.and %x, %y : tensor<i32>
      stablehlo.return %reduced : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xui8>, tensor<i16>) -> (tensor<2xi32>, tensor<i32>)
  // CHECK: return {{.*}} : tensor<2xi32>, tensor<i32>
  return %out#0, %out#1 : tensor<2xi32>, tensor<i32>
}

// -----

// Signed and unsigned integer values use their raw bit patterns for OR.
// CHECK-LABEL: @all_reduce_integer_or
func.func @all_reduce_integer_or(%input: tensor<4xi32>) -> tensor<4xi32> {
  // CHECK: flow.collective.all_reduce maximum, ui8, {{.*}} : (tensor<4x32xi8>, tensor<4x32xi8>, !flow.channel) -> {{.*}} as tensor<4x32xi8>
  // CHECK: linalg.generic
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %reduced = stablehlo.or %x, %y : tensor<i32>
      stablehlo.return %reduced : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi32>) -> tensor<4xi32>
  return %out : tensor<4xi32>
}

// -----

// Rank-zero i64 XOR uses parity from each packed ui8 bit plane.
// CHECK-LABEL: @all_reduce_integer_xor_scalar
func.func @all_reduce_integer_xor_scalar(%input: tensor<i64>) -> tensor<i64> {
  // CHECK: flow.collective.all_reduce sum, ui8, {{.*}} : (tensor<64xi8>, tensor<64xi8>, !flow.channel) -> {{.*}} as tensor<64xi8>
  // CHECK: linalg.generic
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i64>, %y: tensor<i64>):
      %reduced = stablehlo.xor %x, %y : tensor<i64>
      stablehlo.return %reduced : tensor<i64>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<i64>) -> tensor<i64>
  return %out : tensor<i64>
}

// -----

// Narrow unsigned inputs are zero-extended before decomposing every output
// bit, including the sign bit of the eventual wider result type.
// CHECK-LABEL: @all_reduce_integer_xor_unsigned_narrow
func.func @all_reduce_integer_xor_unsigned_narrow(%input: tensor<2xui4>)
    -> tensor<2xui16> {
  // CHECK: arith.extui {{.*}} : tensor<2xi4> to tensor<2xi16>
  // CHECK: flow.collective.all_reduce sum, ui8, {{.*}} : (tensor<2x16xi8>, tensor<2x16xi8>, !flow.channel) -> {{.*}} as tensor<2x16xi8>
  // CHECK: linalg.generic
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<ui16>, %y: tensor<ui16>):
      %reduced = stablehlo.xor %x, %y : tensor<ui16>
      stablehlo.return %reduced : tensor<ui16>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xui4>) -> tensor<2xui16>
  return %out : tensor<2xui16>
}

// -----

// CHECK-LABEL: @all_reduce_variadic_rank2
// CHECK-SAME: (%[[RANK2_ARG0:.+]]: tensor<3x5xf32>, %[[RANK2_ARG1:.+]]: tensor<2x7xf32>)
func.func @all_reduce_variadic_rank2(%lhs: tensor<3x5xf32>, %rhs: tensor<2x7xf32>)
    -> (tensor<3x5xf32>, tensor<2x7xf32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY0:.+]] = tensor.empty() : tensor<3x5xf32>
  // CHECK: %[[REDUCE0:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY0]], %[[RANK2_ARG0]], %[[CHANNEL]]
  // CHECK: %[[EMPTY1:.+]] = tensor.empty() : tensor<2x7xf32>
  // CHECK: %[[REDUCE1:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY1]], %[[RANK2_ARG1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_reduce"(%lhs, %rhs) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %sum = stablehlo.add %x, %y : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xf32>, tensor<2x7xf32>) -> (tensor<3x5xf32>, tensor<2x7xf32>)
  // CHECK: return %[[REDUCE0]], %[[REDUCE1]] : tensor<3x5xf32>, tensor<2x7xf32>
  return %out#0, %out#1 : tensor<3x5xf32>, tensor<2x7xf32>
}

// -----

// CHECK-LABEL: @all_reduce_promoted_signed_rank2
// CHECK-SAME: (%[[SIGNED_RANK2:.+]]: tensor<3x5xi8>)
func.func @all_reduce_promoted_signed_rank2(%input: tensor<3x5xi8>) -> tensor<3x5xi32> {
  // CHECK: %[[PROMOTE:.+]] = arith.extsi %[[SIGNED_RANK2]] : tensor<3x5xi8> to tensor<3x5xi32>
  // CHECK: flow.collective.all_reduce sum, si32, {{.*}}, %[[PROMOTE]], {{.*}} -> {{.*}} as tensor<3x5xi32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %sum = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xi8>) -> tensor<3x5xi32>
  return %out : tensor<3x5xi32>
}

// -----

// CHECK-LABEL: @all_reduce_minimum_unsigned_rank2
func.func @all_reduce_minimum_unsigned_rank2(%input: tensor<3x5xui32>)
    -> tensor<3x5xui32> {
  // CHECK: flow.collective.all_reduce minimum, ui32, {{.*}} -> {{.*}} as tensor<3x5xi32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
      %minimum = stablehlo.minimum %x, %y : tensor<ui32>
      stablehlo.return %minimum : tensor<ui32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xui32>) -> tensor<3x5xui32>
  return %out : tensor<3x5xui32>
}

// -----

// CHECK-LABEL: @all_reduce_boolean_or_rank2
// CHECK-SAME: (%[[OR_RANK2:.+]]: tensor<3x5xi1>)
func.func @all_reduce_boolean_or_rank2(%input: tensor<3x5xi1>) -> tensor<3x5xi1> {
  // CHECK: %[[EXT:.+]] = arith.extui %[[OR_RANK2]] : tensor<3x5xi1> to tensor<3x5xi8>
  // CHECK: %[[REDUCE:.+]] = flow.collective.all_reduce maximum, ui8, {{.*}}, %[[EXT]], {{.*}} -> {{.*}} as tensor<3x5xi8>
  // CHECK: %[[RESULT:.+]] = arith.trunci %[[REDUCE]] : tensor<3x5xi8> to tensor<3x5xi1>
  // CHECK: return %[[RESULT]]
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %reduced = stablehlo.or %x, %y : tensor<i1>
      stablehlo.return %reduced : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xi1>) -> tensor<3x5xi1>
  return %out : tensor<3x5xi1>
}

// -----

// Each element's bit planes form an innermost dim.
// CHECK-LABEL: @all_reduce_integer_xor_rank2
func.func @all_reduce_integer_xor_rank2(%input: tensor<3x5xi16>) -> tensor<3x5xi16> {
  // CHECK: linalg.generic {{.*}} ins({{.*}} : tensor<3x5xi16>) outs({{.*}} : tensor<3x5x16xi8>)
  // CHECK: flow.collective.all_reduce sum, ui8, {{.*}} : (tensor<3x5x16xi8>, tensor<3x5x16xi8>, !flow.channel) -> {{.*}} as tensor<3x5x16xi8>
  // CHECK: linalg.generic {{.*}} ins({{.*}} : tensor<3x5x16xi8>) outs({{.*}} : tensor<3x5xi16>)
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i16>, %y: tensor<i16>):
      %reduced = stablehlo.xor %x, %y : tensor<i16>
      stablehlo.return %reduced : tensor<i16>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xi16>) -> tensor<3x5xi16>
  return %out : tensor<3x5xi16>
}

// -----

// Two replicas across 128 partitions form groups of 256; their bit sums need
// ui32 planes.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 128 : i32} {
  // CHECK-LABEL: @all_reduce_integer_xor_wide_group
  func.func @all_reduce_integer_xor_wide_group(%input: tensor<3x5xi16>) -> tensor<3x5xi16> {
    // CHECK: flow.collective.all_reduce sum, ui32, {{.*}} : (tensor<3x5x16xi32>, tensor<3x5x16xi32>, !flow.channel) -> {{.*}} as tensor<3x5x16xi32>
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i16>, %y: tensor<i16>):
        %reduced = stablehlo.xor %x, %y : tensor<i16>
        stablehlo.return %reduced : tensor<i16>
      }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<3x5xi16>) -> tensor<3x5xi16>
    return %out : tensor<3x5xi16>
  }
}

// -----

// CHECK-LABEL: @all_gather_variadic
// CHECK-SAME: (%[[GATHER_ARG0:.+]]: tensor<2x4xf32>, %[[GATHER_ARG1:.+]]: tensor<2x5xf32>)
func.func @all_gather_variadic(%lhs: tensor<2x4xf32>, %rhs: tensor<2x5xf32>)
    -> (tensor<4x4xf32>, tensor<4x5xf32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[GATHER0:.+]] = flow.collective.all_gather f32, {{.*}}, %[[GATHER_ARG0]], %[[CHANNEL]]
  // CHECK: %[[GATHER1:.+]] = flow.collective.all_gather f32, {{.*}}, %[[GATHER_ARG1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_gather"(%lhs, %rhs) {
    all_gather_dim = 0 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<2x4xf32>, tensor<2x5xf32>) -> (tensor<4x4xf32>, tensor<4x5xf32>)
  // CHECK: return %[[GATHER0]], %[[GATHER1]] : tensor<4x4xf32>, tensor<4x5xf32>
  return %out#0, %out#1 : tensor<4x4xf32>, tensor<4x5xf32>
}

// -----

// CHECK-LABEL: @all_to_all_variadic
// CHECK-SAME: (%[[A2A_ARG0:.+]]: tensor<4x4xf32>, %[[A2A_ARG1:.+]]: tensor<8x4xf32>)
func.func @all_to_all_variadic(%lhs: tensor<4x4xf32>, %rhs: tensor<8x4xf32>)
    -> (tensor<2x8xf32>, tensor<4x8xf32>) {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: flow.collective.all_to_all f32, {{.*}}, %[[A2A_ARG0]], %[[CHANNEL]]
  // CHECK: flow.collective.all_to_all f32, {{.*}}, %[[A2A_ARG1]], %[[CHANNEL]]
  %out:2 = "stablehlo.all_to_all"(%lhs, %rhs) {
    split_dimension = 0 : i64,
    concat_dimension = 1 : i64,
    split_count = 2 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<4x4xf32>, tensor<8x4xf32>) -> (tensor<2x8xf32>, tensor<4x8xf32>)
  // CHECK: return %{{.+}}, %{{.+}} : tensor<2x8xf32>, tensor<4x8xf32>
  return %out#0, %out#1 : tensor<2x8xf32>, tensor<4x8xf32>
}

// -----

// CHECK-LABEL: @all_to_all_variadic_rank2
// CHECK-SAME: (%[[A2A_RANK2_ARG0:.+]]: tensor<6x5xf32>, %[[A2A_RANK2_ARG1:.+]]: tensor<4x7xf32>)
func.func @all_to_all_variadic_rank2(%lhs: tensor<6x5xf32>, %rhs: tensor<4x7xf32>)
    -> (tensor<3x10xf32>, tensor<2x14xf32>) {
  // CHECK: flow.collective.all_to_all f32, {{.*}}, %[[A2A_RANK2_ARG0]], {{.*}} -> {{.*}} as tensor<6x5xf32>
  // CHECK: tensor.expand_shape {{.*}} output_shape [2, 3, 5] : tensor<6x5xf32> into tensor<2x3x5xf32>
  // CHECK: %[[CONCAT0:.+]] = tensor.collapse_shape {{.*}} : tensor<3x2x5xf32> into tensor<3x10xf32>
  // CHECK: flow.collective.all_to_all f32, {{.*}}, %[[A2A_RANK2_ARG1]], {{.*}} -> {{.*}} as tensor<4x7xf32>
  // CHECK: tensor.expand_shape {{.*}} output_shape [2, 2, 7] : tensor<4x7xf32> into tensor<2x2x7xf32>
  // CHECK: %[[CONCAT1:.+]] = tensor.collapse_shape {{.*}} : tensor<2x2x7xf32> into tensor<2x14xf32>
  // CHECK: return %[[CONCAT0]], %[[CONCAT1]] : tensor<3x10xf32>, tensor<2x14xf32>
  %out:2 = "stablehlo.all_to_all"(%lhs, %rhs) {
    split_dimension = 0 : i64,
    concat_dimension = 1 : i64,
    split_count = 2 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<6x5xf32>, tensor<4x7xf32>) -> (tensor<3x10xf32>, tensor<2x14xf32>)
  return %out#0, %out#1 : tensor<3x10xf32>, tensor<2x14xf32>
}

// -----

// Dynamic native all-reduce targets inherit the input extents.
// CHECK-LABEL: @all_reduce_dynamic_shape
// CHECK-SAME: (%[[DYN_REDUCE_INPUT:.+]]: tensor<?xi32>)
func.func @all_reduce_dynamic_shape(%input: tensor<?xi32>) -> tensor<?xi32> {
  // CHECK: %[[DYN_REDUCE_DIM:.+]] = tensor.dim %[[DYN_REDUCE_INPUT]], %{{.+}} : tensor<?xi32>
  // CHECK: %[[DYN_REDUCE_EMPTY:.+]] = tensor.empty(%[[DYN_REDUCE_DIM]]) : tensor<?xi32>
  // CHECK: flow.collective.all_reduce sum, si32, %[[DYN_REDUCE_EMPTY]], %[[DYN_REDUCE_INPUT]]
  %result = "stablehlo.all_reduce"(%input) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<i32>
      stablehlo.return %sum : tensor<i32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<?xi32>) -> tensor<?xi32>
  return %result : tensor<?xi32>
}

// -----

// CHECK-LABEL: @all_reduce_dynamic_rank2
// CHECK-SAME: (%[[DYN_RANK2_INPUT:.+]]: tensor<?x5xi32>)
func.func @all_reduce_dynamic_rank2(%input: tensor<?x5xi32>) -> tensor<?x5xi32> {
  // CHECK: %[[DYN_RANK2_DIM:.+]] = tensor.dim %[[DYN_RANK2_INPUT]], %{{.+}} : tensor<?x5xi32>
  // CHECK: %[[DYN_RANK2_EMPTY:.+]] = tensor.empty(%[[DYN_RANK2_DIM]]) : tensor<?x5xi32>
  // CHECK: flow.collective.all_reduce sum, si32, %[[DYN_RANK2_EMPTY]], %[[DYN_RANK2_INPUT]]
  %result = "stablehlo.all_reduce"(%input) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<i32>
      stablehlo.return %sum : tensor<i32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<?x5xi32>) -> tensor<?x5xi32>
  return %result : tensor<?x5xi32>
}

// -----

// Boolean all-reduce transport allocation also carries dynamic extents.
// CHECK-LABEL: @all_reduce_dynamic_boolean
// CHECK-SAME: (%[[DYN_BOOL_INPUT:.+]]: tensor<?xi1>)
func.func @all_reduce_dynamic_boolean(%input: tensor<?xi1>) -> tensor<?xi1> {
  // CHECK: %[[DYN_BOOL_DIM:.+]] = tensor.dim %{{.+}}, %{{.+}} : tensor<?xi8>
  // CHECK: %[[DYN_BOOL_EMPTY:.+]] = tensor.empty(%[[DYN_BOOL_DIM]]) : tensor<?xi8>
  // CHECK: flow.collective.all_reduce minimum, ui8, %[[DYN_BOOL_EMPTY]]
  %result = "stablehlo.all_reduce"(%input) ({
    ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
      %and = stablehlo.and %lhs, %rhs : tensor<i1>
      stablehlo.return %and : tensor<i1>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<?xi1>) -> tensor<?xi1>
  return %result : tensor<?xi1>
}

// -----

// CHECK-LABEL: @all_to_all_dynamic_shape
// CHECK-SAME: (%[[DYN_A2A_INPUT:.+]]: tensor<?x4xf32>)
func.func @all_to_all_dynamic_shape(%input: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // CHECK: %[[DYN_A2A_DIM:.+]] = tensor.dim %[[DYN_A2A_INPUT]], %{{.+}} : tensor<?x4xf32>
  // CHECK: %[[DYN_A2A_EMPTY:.+]] = tensor.empty(%[[DYN_A2A_DIM]]) : tensor<?x4xf32>
  // CHECK: flow.collective.all_to_all f32, %[[DYN_A2A_EMPTY]]
  %result = "stablehlo.all_to_all"(%input) {
    split_dimension = 0 : i64,
    concat_dimension = 0 : i64,
    split_count = 2 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<?x4xf32>) -> tensor<?x4xf32>
  return %result : tensor<?x4xf32>
}

// -----

// The Flow target carries the result dynamic size of reduce-scatter.
// CHECK-LABEL: @reduce_scatter_dynamic_shape
// CHECK-SAME: (%[[DYN_RS_INPUT:.+]]: tensor<?x4xf32>)
func.func @reduce_scatter_dynamic_shape(%input: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // CHECK: %[[DYN_RS_INPUT_DIM:.+]] = tensor.dim %[[DYN_RS_INPUT]], %{{.+}} : tensor<?x4xf32>
  // CHECK: %[[DYN_RS_COUNT:.+]] = flow.channel.count %{{.+}} : index
  // CHECK: %[[DYN_RS_DIM:.+]] = arith.divui %[[DYN_RS_INPUT_DIM]], %[[DYN_RS_COUNT]] : index
  // CHECK: %[[DYN_RS_EMPTY:.+]] = tensor.empty(%[[DYN_RS_DIM]]) : tensor<?x4xf32>
  // CHECK: flow.collective.reduce_scatter sum, f32, %[[DYN_RS_EMPTY]]
  %result = "stablehlo.reduce_scatter"(%input) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {
    scatter_dimension = 0 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<?x4xf32>) -> tensor<?x4xf32>
  return %result : tensor<?x4xf32>
}

// -----

// CHECK-LABEL: @collective_permute_dynamic_shape
// CHECK-SAME: (%[[DYN_PERMUTE_INPUT:.+]]: tensor<?xf32>)
func.func @collective_permute_dynamic_shape(%input: tensor<?xf32>) -> tensor<?xf32> {
  // CHECK: %[[DYN_PERMUTE_DIM:.+]] = tensor.dim %[[DYN_PERMUTE_INPUT]], %{{.+}} : tensor<?xf32>
  // CHECK: %[[DYN_PERMUTE_EMPTY:.+]] = tensor.empty(%[[DYN_PERMUTE_DIM]]) : tensor<?xf32>
  // CHECK: flow.collective.send_recv f32, %[[DYN_PERMUTE_EMPTY]]
  %result = "stablehlo.collective_permute"(%input) {
    source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
  } : (tensor<?xf32>) -> tensor<?xf32>
  return %result : tensor<?xf32>
}

// -----

module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @replica_id_with_partitions
  func.func @replica_id_with_partitions() -> tensor<ui32> {
    // CHECK-DAG: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
    // CHECK-DAG: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]] : index
    // CHECK-DAG: %[[DIV2:.+]] = arith.divui %[[RANK]], %c2 : index
    // CHECK-DAG: %[[CAST:.+]] = arith.index_castui %[[DIV2]] : index to i32
    // CHECK-DAG: %[[TENSOR:.+]] = tensor.from_elements %[[CAST]] : tensor<i32>
    // CHECK-DAG: return %[[TENSOR]] : tensor<i32>
    %id = stablehlo.replica_id : tensor<ui32>
    return %id : tensor<ui32>
  }
}

// -----

// Returns 0 since num_partitions is not set.

// CHECK-LABEL: @partition_id
func.func @partition_id() -> tensor<ui32> {
  // CHECK-DAG: %[[CST0:.+]] = arith.constant dense<0> : tensor<i32>
  // CHECK-DAG: return %[[CST0]] : tensor<i32>
  %id = stablehlo.partition_id : tensor<ui32>
  return %id : tensor<ui32>
}

// -----

module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @partition_id_with_partitions
  func.func @partition_id_with_partitions() -> tensor<ui32> {
    // CHECK-DAG: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
    // CHECK-DAG: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]] : index
    // CHECK-DAG: %[[REM2:.+]] = arith.remui %[[RANK]], %c2 : index
    // CHECK-DAG: %[[CAST:.+]] = arith.index_castui %[[REM2]] : index to i32
    // CHECK-DAG: %[[TENSOR:.+]] = tensor.from_elements %[[CAST]] : tensor<i32>
    // CHECK-DAG: return %[[TENSOR]] : tensor<i32>
    %id = stablehlo.partition_id : tensor<ui32>
    return %id : tensor<ui32>
  }
}

// -----

// CHECK-LABEL: @all_reduce_sum
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2304xf32>)
func.func @all_reduce_sum(%input : tensor<2304xf32>) -> tensor<2304xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2304xf32>
  // CHECK: %[[ALLREDUCE:.+]] = flow.collective.all_reduce sum, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2304xf32>
  // CHECK: return %[[ALLREDUCE]] : tensor<2304xf32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
        use_global_device_ids} : (tensor<2304xf32>) -> tensor<2304xf32>
  return %out : tensor<2304xf32>
}

// -----

// CHECK-LABEL: @all_reduce_sum_uint
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2304xi32>
func.func @all_reduce_sum_uint(%input : tensor<2304xui32>) -> tensor<2304xui32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2304xi32>
  // CHECK: %[[OP:.+]] = flow.collective.all_reduce sum, ui32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2304xi32>, tensor<2304xi32>, !flow.channel) -> %[[EMPTY]] as tensor<2304xi32>
  // CHECK: return %[[OP]] : tensor<2304xi32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<ui32>, %arg1: tensor<ui32>):
      %sum = stablehlo.add %arg0, %arg1 : tensor<ui32>
      stablehlo.return %sum : tensor<ui32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
        use_global_device_ids} : (tensor<2304xui32>) -> tensor<2304xui32>
  return %out : tensor<2304xui32>
}

// -----

// CHECK-LABEL: @all_reduce_product
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2304xf32>)
func.func @all_reduce_product(%input : tensor<2304xf32>) -> tensor<2304xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2304xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_reduce product, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2304xf32>
  // CHECK: return %[[OP]] : tensor<2304xf32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      %mul = stablehlo.multiply %arg0, %arg1 : tensor<f32>
      stablehlo.return %mul : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
        use_global_device_ids} : (tensor<2304xf32>) -> tensor<2304xf32>
  return %out : tensor<2304xf32>
}

// -----

// CHECK-LABEL: @all_reduce_minimum
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2304xf32>)
func.func @all_reduce_minimum(%input : tensor<2304xf32>) -> tensor<2304xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2304xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_reduce minimum, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2304xf32>
  // CHECK: return %[[OP]] : tensor<2304xf32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      %mul = stablehlo.minimum %arg0, %arg1 : tensor<f32>
      stablehlo.return %mul : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
        use_global_device_ids} : (tensor<2304xf32>) -> tensor<2304xf32>
  return %out : tensor<2304xf32>
}

// -----

// CHECK-LABEL: @all_reduce_maximum
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2304xf32>)
func.func @all_reduce_maximum(%input : tensor<2304xf32>) -> tensor<2304xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2304xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_reduce maximum, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2304xf32>
  // CHECK: return %[[OP]] : tensor<2304xf32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      %mul = stablehlo.maximum %arg0, %arg1 : tensor<f32>
      stablehlo.return %mul : tensor<f32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
        use_global_device_ids} : (tensor<2304xf32>) -> tensor<2304xf32>
  return %out : tensor<2304xf32>
}

// -----

// CHECK-LABEL: @all_reduce_maximum_optional_attrs
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2304xf32>)
func.func @all_reduce_maximum_optional_attrs(%input : tensor<2304xf32>) -> tensor<2304xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2304xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_reduce maximum, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2304xf32>
  // CHECK: return %[[OP]] : tensor<2304xf32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
      %mul = stablehlo.maximum %arg0, %arg1 : tensor<f32>
      stablehlo.return %mul : tensor<f32>
    }) {replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>} : (tensor<2304xf32>) -> tensor<2304xf32>
  return %out : tensor<2304xf32>
}

// -----

// CHECK-LABEL: @all_reduce_sum_with_groups
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x4xi32>)
func.func @all_reduce_sum_with_groups(%input : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: %[[BASE_CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[BASE_RANK:.+]] = flow.channel.rank %[[BASE_CHANNEL]]
  // CHECK: %[[SPLIT_COLOR:.+]] = util.switch index from [%c0, %c1] at %[[BASE_RANK]] else %c-1
  // CHECK: %[[SPLIT_KEY:.+]] = util.switch index from [%c0, %c0] at %[[BASE_RANK]] else %c-1
  // CHECK: %[[SPLIT_CHANNEL:.+]] = flow.channel.split %[[BASE_CHANNEL]], %[[SPLIT_COLOR]], %[[SPLIT_KEY]] : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2x4xi32>
  // CHECK: %[[OP:.+]] = flow.collective.all_reduce sum, si32, %[[EMPTY]], %[[ARG0]], %[[SPLIT_CHANNEL]] : (tensor<2x4xi32>, tensor<2x4xi32>, !flow.channel) -> %[[EMPTY]] as tensor<2x4xi32>
  // CHECK: return %[[OP]] : tensor<2x4xi32>
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%arg0: tensor<i32>, %arg1: tensor<i32>):
      %sum = stablehlo.add %arg0, %arg1 : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0], [1]]> : tensor<2x1xi64>,
        use_global_device_ids} : (tensor<2x4xi32>) -> tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}

// -----

// CHECK-LABEL: @all_gather_dim_0
// CHECK-SAME: (%[[ARG0:.+]]: tensor<512xf32>) -> tensor<1024xf32>
func.func @all_gather_dim_0(%input : tensor<512xf32>) -> tensor<1024xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<1024xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_gather f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<1024xf32>, tensor<512xf32>, !flow.channel) -> %[[EMPTY]] as tensor<1024xf32>
  // CHECK: return %[[OP]] : tensor<1024xf32>
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 0 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
     use_global_device_ids} : (tensor<512xf32>) -> tensor<1024xf32>
  return %out : tensor<1024xf32>
}

// -----

// CHECK-LABEL: @all_gather_dim_0_uint
// CHECK-SAME: (%[[ARG0:.+]]: tensor<512xi32>
func.func @all_gather_dim_0_uint(%input : tensor<512xui32>) -> tensor<1024xui32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<1024xi32>
  // CHECK: %[[OP:.+]] = flow.collective.all_gather ui32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<1024xi32>, tensor<512xi32>, !flow.channel) -> %[[EMPTY]] as tensor<1024xi32>
  // CHECK: return %[[OP]] : tensor<1024xi32>
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 0 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
     use_global_device_ids} : (tensor<512xui32>) -> tensor<1024xui32>
  return %out : tensor<1024xui32>
}

// -----

// CHECK-LABEL: @all_gather_dim_1
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x2xf32>) -> tensor<2x4xf32>
func.func @all_gather_dim_1(%input : tensor<2x2xf32>) -> tensor<2x4xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: tensor.empty() : tensor<2x2xf32>
  // CHECK: %[[TRANSPOSE_ARG:.+]] = linalg.generic
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4x2xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_gather f32, %[[EMPTY]], %[[TRANSPOSE_ARG]], %[[CHANNEL]]  : (tensor<4x2xf32>, tensor<2x2xf32>, !flow.channel) -> %[[EMPTY]] as tensor<4x2xf32>
  // CHECK: tensor.empty() : tensor<2x4xf32>
  // CHECK: %[[TRANSPOSE_OUT:.+]] = linalg.generic
  // CHECK: return %[[TRANSPOSE_OUT]] : tensor<2x4xf32>
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 1 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
     use_global_device_ids} : (tensor<2x2xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// -----

// CHECK-LABEL: @all_gather_dim_0_optional_attrs
// CHECK-SAME: (%[[ARG0:.+]]: tensor<512xf32>) -> tensor<1024xf32>
func.func @all_gather_dim_0_optional_attrs(%input : tensor<512xf32>) -> tensor<1024xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<1024xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_gather f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<1024xf32>, tensor<512xf32>, !flow.channel) -> %[[EMPTY]] as tensor<1024xf32>
  // CHECK: return %[[OP]] : tensor<1024xf32>
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 0 : i64,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<512xf32>) -> tensor<1024xf32>
  return %out : tensor<1024xf32>
}

// -----

// CHECK-LABEL: @all_to_all_split_concat_same
// CHECK-SAME: (%[[ARG0:.+]]: tensor<1024xf32>) -> tensor<1024xf32>
func.func @all_to_all_split_concat_same(%input : tensor<1024xf32>) -> tensor<1024xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<1024xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_to_all f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<1024xf32>, tensor<1024xf32>, !flow.channel) -> %[[EMPTY]] as tensor<1024xf32>
  // CHECK: return %[[OP]] : tensor<1024xf32>
  %out = "stablehlo.all_to_all"(%input) {
     split_dimension = 0 : i64,
     concat_dimension = 0 : i64,
     split_count = 2 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<1024xf32>) -> tensor<1024xf32>
  return %out : tensor<1024xf32>
}

// -----

// CHECK-LABEL: @all_to_all_split_concat_same_uint
// CHECK-SAME: (%[[ARG0:.+]]: tensor<1024xi32>
func.func @all_to_all_split_concat_same_uint(%input : tensor<1024xui32>) -> tensor<1024xui32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<1024xi32>
  // CHECK: %[[OP:.+]] = flow.collective.all_to_all ui32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<1024xi32>, tensor<1024xi32>, !flow.channel) -> %[[EMPTY]] as tensor<1024xi32>
  // CHECK: return %[[OP]] : tensor<1024xi32>
  %out = "stablehlo.all_to_all"(%input) {
     split_dimension = 0 : i64,
     concat_dimension = 0 : i64,
     split_count = 2 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<1024xui32>) -> tensor<1024xui32>
  return %out : tensor<1024xui32>
}

// -----

// CHECK-LABEL: @all_to_all_split_concat_same_dim_1
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x4xf32>) -> tensor<2x4xf32>
func.func @all_to_all_split_concat_same_dim_1(%input : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4x2xf32>
  // CHECK: %[[TRANSPOSE_ARG:.+]] = linalg.generic
  // CHECK: %[[OP:.+]] = flow.collective.all_to_all f32, %[[EMPTY]], %[[TRANSPOSE_ARG]], %[[CHANNEL]]  : (tensor<4x2xf32>, tensor<4x2xf32>, !flow.channel) -> %[[EMPTY]] as tensor<4x2xf32>
  // CHECK: %[[TRANSPOSE_OUT:.+]] = linalg.generic
  // CHECK: return %[[TRANSPOSE_OUT]] : tensor<2x4xf32>
  %out = "stablehlo.all_to_all"(%input) {
     split_dimension = 1 : i64,
     concat_dimension = 1 : i64,
     split_count = 2 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// -----

// CHECK-LABEL: @all_to_all_split_dim_0
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4x4xf32>) -> tensor<2x8xf32>
func.func @all_to_all_split_dim_0(%input : tensor<4x4xf32>) -> tensor<2x8xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4x4xf32>
  // CHECK: %[[OP:.+]] = flow.collective.all_to_all f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<4x4xf32>, tensor<4x4xf32>, !flow.channel) -> %[[EMPTY]] as tensor<4x4xf32>
  // CHECK: %[[REARRANGE_RESHAPE:.+]] = tensor.expand_shape %[[OP]] {{\[}}[0, 1], [2]] output_shape [2, 2, 4] : tensor<4x4xf32> into tensor<2x2x4xf32>
  // CHECK: %[[REARRANGE_TRANSPOSE:.+]] = linalg.generic
  // CHECK: %[[RESHAPE_OUT:.+]] = tensor.collapse_shape %[[REARRANGE_TRANSPOSE]] {{\[}}[0], [1, 2]] : tensor<2x2x4xf32> into tensor<2x8xf32>
  // CHECK: return %[[RESHAPE_OUT]] : tensor<2x8xf32>
  %out = "stablehlo.all_to_all"(%input) {
     split_dimension = 0 : i64,
     concat_dimension = 1 : i64,
     split_count = 2 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4x4xf32>) -> tensor<2x8xf32>
  return %out : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: @all_to_all_split_dim_1
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4x4xf32>) -> tensor<8x2xf32>
func.func @all_to_all_split_dim_1(%input : tensor<4x4xf32>) -> tensor<8x2xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4x4xf32>
  // CHECK: %[[TRANSPOSE_ARG:.+]] = linalg.generic
  // CHECK: %[[OP:.+]] = flow.collective.all_to_all f32, %[[EMPTY]], %[[TRANSPOSE_ARG]], %[[CHANNEL]]  : (tensor<4x4xf32>, tensor<4x4xf32>, !flow.channel) -> %[[EMPTY]] as tensor<4x4xf32>
  // CHECK: %[[TRANSPOSE_OUT:.+]] = linalg.generic
  // CHECK: %[[REARRANGE_RESHAPE1:.+]] = tensor.expand_shape %[[TRANSPOSE_OUT]] {{\[}}[0], [1, 2]] output_shape [4, 2, 2] : tensor<4x4xf32> into tensor<4x2x2xf32>
  // CHECK: %[[EMPTY2:.+]] = tensor.empty() : tensor<2x4x2xf32>
  // CHECK: %[[REARRANGE_TRANSPOSE:.+]] = linalg.generic
  // CHECK: %[[REARRANGE_RESHAPE2:.+]] = tensor.collapse_shape %[[REARRANGE_TRANSPOSE]] {{\[}}[0, 1], [2]] : tensor<2x4x2xf32> into tensor<8x2xf32>
  // CHECK: return %[[REARRANGE_RESHAPE2]] : tensor<8x2xf32>
  %out = "stablehlo.all_to_all"(%input) {
     split_dimension = 1 : i64,
     concat_dimension = 0 : i64,
     split_count = 2 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4x4xf32>) -> tensor<8x2xf32>
  return %out : tensor<8x2xf32>
}

// -----

// CHECK-LABEL: @all_to_all_3d_split_dim_1
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4x4x4xf32>) -> tensor<4x2x8xf32>
func.func @all_to_all_3d_split_dim_1(%input : tensor<4x4x4xf32>) -> tensor<4x2x8xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<4x4x4xf32>
  // CHECK: %[[TRANSPOSE_ARG:.+]] = linalg.generic
  // CHECK: %[[OP:.+]] = flow.collective.all_to_all f32, %[[EMPTY]], %[[TRANSPOSE_ARG]], %[[CHANNEL]]  : (tensor<4x4x4xf32>, tensor<4x4x4xf32>, !flow.channel) -> %[[EMPTY]] as tensor<4x4x4xf32>
  // CHECK: %[[TRANSPOSE_OUT:.+]] = linalg.generic
  // CHECK: %[[REARRANGE_RESHAPE1:.+]] = tensor.expand_shape %[[TRANSPOSE_OUT]] {{\[}}[0], [1, 2], [3]] output_shape [4, 2, 2, 4] : tensor<4x4x4xf32> into tensor<4x2x2x4xf32>
  // CHECK: %[[EMPTY_1:.+]] = tensor.empty() : tensor<4x2x2x4xf32>
  // CHECK: %[[REARRANGE_TRANSPOSE:.+]] = linalg.generic
  // CHECK: %[[REARRANGE_RESHAPE2:.+]] = tensor.collapse_shape %[[REARRANGE_TRANSPOSE]] {{\[}}[0], [1], [2, 3]] : tensor<4x2x2x4xf32> into tensor<4x2x8xf32>
  // CHECK: return %[[REARRANGE_RESHAPE2]] : tensor<4x2x8xf32>
  %out = "stablehlo.all_to_all"(%input) {
     split_dimension = 1 : i64,
     concat_dimension = 2 : i64,
     split_count = 2 : i64,
     channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
     replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4x4x4xf32>) -> tensor<4x2x8xf32>
  return %out : tensor<4x2x8xf32>
}

// -----

// CHECK-LABEL: @reduce_scatter_dim_0
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4x2xf32>) -> tensor<2x2xf32>
func.func @reduce_scatter_dim_0(%input : tensor<4x2xf32>) -> tensor<2x2xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2x2xf32>
  // CHECK: %[[OP:.+]] = flow.collective.reduce_scatter sum, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2x2xf32>, tensor<4x2xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2x2xf32>
  // CHECK: return %[[OP]] : tensor<2x2xf32>
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%arg0: tensor<f32> , %arg1: tensor<f32>) :
    %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {scatter_dimension = 0 : i64,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
      use_global_device_ids} : (tensor<4x2xf32>) -> tensor<2x2xf32>
  return %out : tensor<2x2xf32>
}

// -----

// CHECK-LABEL: @reduce_scatter_dim_0_uint
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4x2xi32>
func.func @reduce_scatter_dim_0_uint(%input : tensor<4x2xui32>) -> tensor<2x2xui32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2x2xi32>
  // CHECK: %[[OP:.+]] = flow.collective.reduce_scatter sum, ui32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2x2xi32>, tensor<4x2xi32>, !flow.channel) -> %[[EMPTY]] as tensor<2x2xi32>
  // CHECK: return %[[OP]] : tensor<2x2xi32>
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%arg0: tensor<ui32> , %arg1: tensor<ui32>) :
    %sum = stablehlo.add %arg0, %arg1 : tensor<ui32>
    stablehlo.return %sum : tensor<ui32>
  }) {scatter_dimension = 0 : i64,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
      use_global_device_ids} : (tensor<4x2xui32>) -> tensor<2x2xui32>
  return %out : tensor<2x2xui32>
}

// -----

// CHECK-LABEL: @reduce_scatter_dim_1
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x4xf32>) -> tensor<2x2xf32>
func.func @reduce_scatter_dim_1(%input : tensor<2x4xf32>) -> tensor<2x2xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: tensor.empty() : tensor<4x2xf32>
  // CHECK: %[[TRANSPOSE_ARG:.+]] = linalg.generic
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2x2xf32>
  // CHECK: %[[OP:.+]] = flow.collective.reduce_scatter sum, f32, %[[EMPTY]], %[[TRANSPOSE_ARG]], %[[CHANNEL]]  : (tensor<2x2xf32>, tensor<4x2xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2x2xf32>
  // CHECK: %[[TRANSPOSE_OUT:.+]] = linalg.generic
  // CHECK: return %[[TRANSPOSE_OUT]] : tensor<2x2xf32>
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%arg0: tensor<f32> , %arg1: tensor<f32>) :
    %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {scatter_dimension = 1 : i64,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
      use_global_device_ids} : (tensor<2x4xf32>) -> tensor<2x2xf32>
  return %out : tensor<2x2xf32>
}

// -----

// CHECK-LABEL: @reduce_scatter_dim_0_optional_attrs
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4x2xf32>) -> tensor<2x2xf32>
func.func @reduce_scatter_dim_0_optional_attrs(%input : tensor<4x2xf32>) -> tensor<2x2xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<2x2xf32>
  // CHECK: %[[OP:.+]] = flow.collective.reduce_scatter sum, f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]]  : (tensor<2x2xf32>, tensor<4x2xf32>, !flow.channel) -> %[[EMPTY]] as tensor<2x2xf32>
  // CHECK: return %[[OP]] : tensor<2x2xf32>
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%arg0: tensor<f32> , %arg1: tensor<f32>) :
    %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4x2xf32>) -> tensor<2x2xf32>
  return %out : tensor<2x2xf32>
}

// -----

// flattened_ids: channel_id > 0 && use_global_device_ids = true
module @jit_fn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32 } {
  // CHECK-LABEL: @flattened_ids
  // CHECK-SAME: ([[ARG0:%.+]]: tensor<2304xf32>)
  func.func @flattened_ids(%input : tensor<2304xf32>) -> tensor<2304xf32> {
    // CHECK: [[CHANNEL:%.+]] = flow.channel.default : !flow.channel
    // CHECK: [[EMPTY:%.+]] = tensor.empty() : tensor<2304xf32>
    // CHECK: [[ALLREDUCE:%.+]] = flow.collective.all_reduce sum, f32, [[EMPTY]], [[ARG0]], [[CHANNEL]] : (tensor<2304xf32>, tensor<2304xf32>, !flow.channel) -> [[EMPTY]] as tensor<2304xf32>
    // CHECK: return [[ALLREDUCE]] : tensor<2304xf32>
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
        %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
        stablehlo.return %sum : tensor<f32>
      }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
          use_global_device_ids} : (tensor<2304xf32>) -> tensor<2304xf32>
    return %out : tensor<2304xf32>
  }
}

// -----

// cross-replica: channel_id <= 0 && use_global_device_ids = false
module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @cross_replica
  func.func @cross_replica(%input : tensor<2304xf32>) -> tensor<2304xf32> {
    // Cross replica should form groups (0,2,4,6),(1,3,5,7), where each number represents a cell below.
    // +---+---+
    // | 0 | 1 |
    // | 2 | 3 |
    // | 4 | 5 |
    // | 6 | 7 |
    // +---+---+
    //                          rank:   0    1    2    3    4    5    6    7
    // CHECK: util.switch index from [%c0, %c1, %c0, %c1, %c0, %c1, %c0, %c1] at %channel_rank else %c-1 : index
    // CHECK: util.switch index from [%c0, %c0, %c1, %c1, %c2, %c2, %c3, %c3] at %channel_rank else %c-1 : index
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
        %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
        stablehlo.return %sum : tensor<f32>
      }) {channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>,
          replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>
         } : (tensor<2304xf32>) -> tensor<2304xf32>
    return %out : tensor<2304xf32>
  }
}

// -----

// cross_replica_and_partition: channel_id > 0 && use_global_device_ids = false
module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @cross_replica_and_partition
  func.func @cross_replica_and_partition(%input : tensor<2304xf32>) -> tensor<2304xf32> {
    // Cross replica_and_partition should form groups (0,2,1,3),(4,6,5,7), where each number represents a cell below.
    // Note that the rank is assigned in a partition first, e.g., rank 0 and 1 are assigned to cell 0 and 2, respectively.
    // +---+---+
    // | 0   1 |
    // | 2   3 |
    // |---+---|
    // | 4   5 |
    // | 6   7 |
    // +---+---+
    //                          rank:   0    1    2    3    4    5    6    7
    // CHECK: util.switch index from [%c0, %c0, %c0, %c0, %c1, %c1, %c1, %c1] at %channel_rank else %c-1 : index
    // CHECK: util.switch index from [%c0, %c2, %c1, %c3, %c0, %c2, %c1, %c3] at %channel_rank else %c-1 : index
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
        %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
        stablehlo.return %sum : tensor<f32>
      }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>
         } : (tensor<2304xf32>) -> tensor<2304xf32>
    return %out : tensor<2304xf32>
  }
}

// -----

// cross_partition: channel_id > 0
module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @cross_partition
  func.func @cross_partition(%input : tensor<2304xf32>) -> tensor<2304xf32> {
    // Cross partition should form groups (0,1),(2,3),(4,5),(6,7) where each number represents a cell below.
    // +---+---+
    // | 0   1 |
    // +---+---+
    // | 2   3 |
    // |---+---|
    // | 4   5 |
    // +---+---+
    // | 6   7 |
    // +---+---+
    //                          rank:   0    1    2    3    4    5    6    7
    // CHECK: util.switch index from [%c0, %c0, %c1, %c1, %c2, %c2, %c3, %c3] at %channel_rank else %c-1 : index
    // CHECK: util.switch index from [%c0, %c1, %c0, %c1, %c0, %c1, %c0, %c1] at %channel_rank else %c-1 : index
    %out = "stablehlo.all_to_all"(%input) {
      split_dimension = 0 : i64,
      concat_dimension = 0 : i64,
      split_count = 2 : i64,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2304xf32>) -> tensor<2304xf32>
    return %out : tensor<2304xf32>
  }
}

// -----

// CHECK-LABEL: @collective_permute
// CHECK-SAME: (%[[ARG0:.+]]: tensor<8xf32>) -> tensor<8xf32>
func.func @collective_permute(%input : tensor<8xf32>) -> tensor<8xf32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]] : index
  // CHECK: %[[SEND:.+]] = util.switch index from [%c1, %c2, %c3, %c0] at %[[RANK]] else %c-1
  // CHECK: %[[RECV:.+]] = util.switch index from [%c3, %c0, %c1, %c2] at %[[RANK]] else %c-1
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<8xf32>
  // CHECK: %[[OP:.+]] = flow.collective.send_recv f32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]], %[[SEND]], %[[RECV]] : (tensor<8xf32>, tensor<8xf32>, !flow.channel, index, index) -> %[[EMPTY]] as tensor<8xf32>
  // CHECK: return %[[OP]] : tensor<8xf32>
  %out = "stablehlo.collective_permute"(%input) {
        source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>,
        channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>} : (tensor<8xf32>) -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

// CHECK-LABEL: @collective_permute_uint
// CHECK-SAME: (%[[ARG0:.+]]: tensor<8xi32>
func.func @collective_permute_uint(%input : tensor<8xui32>) -> tensor<8xui32> {
  // CHECK: %[[CHANNEL:.+]] = flow.channel.default : !flow.channel
  // CHECK: %[[RANK:.+]] = flow.channel.rank %[[CHANNEL]] : index
  // CHECK: %[[SEND:.+]] = util.switch index from [%c1, %c2, %c3, %c0] at %[[RANK]] else %c-1
  // CHECK: %[[RECV:.+]] = util.switch index from [%c3, %c0, %c1, %c2] at %[[RANK]] else %c-1
  // CHECK: %[[EMPTY:.+]] = tensor.empty() : tensor<8xi32>
  // CHECK: %[[OP:.+]] = flow.collective.send_recv ui32, %[[EMPTY]], %[[ARG0]], %[[CHANNEL]], %[[SEND]], %[[RECV]] : (tensor<8xi32>, tensor<8xi32>, !flow.channel, index, index) -> %[[EMPTY]] as tensor<8xi32>
  // CHECK: return %[[OP]] : tensor<8xi32>
  %out = "stablehlo.collective_permute"(%input) {
        source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>,
        channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>} : (tensor<8xui32>) -> tensor<8xui32>
  return %out : tensor<8xui32>
}

// -----

// -----

// collective_permute cross_replica: channel_id <= 0
module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @collective_permute_cross_replica
  func.func @collective_permute_cross_replica(%input : tensor<8xf32>) -> tensor<8xf32> {
    // Cross replica should form groups (0,2,4,6),(1,3,5,7) where each number represents a cell below.
    // +---+---+
    // | 0 | 1 |
    // |   |   |
    // | 2 | 3 |
    // |   |   |
    // | 4 | 5 |
    // |   |   |
    // | 6 | 7 |
    // +---+---+
    //                          rank:   0    1    2    3    4    5    6    7
    // CHECK: util.switch index from [%c0, %c1, %c0, %c1, %c0, %c1, %c0, %c1] at %channel_rank else %c-1 : index
    // CHECK: util.switch index from [%c0, %c0, %c1, %c1, %c2, %c2, %c3, %c3] at %channel_rank else %c-1 : index
    %out = "stablehlo.collective_permute"(%input) {
          source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>,
          channel_handle = #stablehlo.channel_handle<handle = 0, type = 1>} : (tensor<8xf32>) -> tensor<8xf32>
    return %out : tensor<8xf32>
  }
}

// -----

// collective_permute cross_partition: channel_id > 0
module @jit_fn attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 4 : i32 } {
  // CHECK-LABEL: @collective_permute_cross_partition
  func.func @collective_permute_cross_partition(%input : tensor<8xf32>) -> tensor<8xf32> {
    // Cross partition should form groups (0,1),(2,3),(4,5),(6,7) where each number represents a cell below.
    // +---+---+
    // | 0   1 |
    // +---+---+
    // | 2   3 |
    // |---+---|
    // | 4   5 |
    // +---+---+
    // | 6   7 |
    // +---+---+
    //                          rank:   0    1    2    3    4    5    6    7
    // CHECK: util.switch index from [%c0, %c0, %c1, %c1, %c2, %c2, %c3, %c3] at %channel_rank else %c-1 : index
    // CHECK: util.switch index from [%c0, %c1, %c0, %c1, %c0, %c1, %c0, %c1] at %channel_rank else %c-1 : index
    %out = "stablehlo.collective_permute"(%input) {
          source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>} : (tensor<8xf32>) -> tensor<8xf32>
    return %out : tensor<8xf32>
  }
}

// -----

// Arbitrary pure scalar reducers use an ordered all-gather and local fold.
// The reversed group order must be represented by a channel split key.
// CHECK-LABEL: @all_reduce_subtract_fallback
func.func @all_reduce_subtract_fallback(%input: tensor<2xi32>) -> tensor<2xi32> {
  // CHECK: flow.channel.split
  // CHECK: flow.collective.all_gather
  // CHECK: scf.for
  // CHECK: linalg.generic
  // CHECK: ^bb0(%[[PARTICIPANT:.+]]: i32, %[[ACCUMULATOR:.+]]: i32)
  // CHECK: arith.subi %[[ACCUMULATOR]], %[[PARTICIPANT]] : i32
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %reduced = stablehlo.subtract %x, %y : tensor<i32>
      stablehlo.return %reduced : tensor<i32>
  }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>,
      use_global_device_ids} : (tensor<2xi32>) -> tensor<2xi32>
  return %out : tensor<2xi32>
}

// Returning one reducer argument is valid and folds to the first participant.
// CHECK-LABEL: @all_reduce_return_arg_fallback
func.func @all_reduce_return_arg_fallback(%input: tensor<i32>) -> tensor<i32> {
  // CHECK: flow.channel.split
  // CHECK: flow.collective.all_gather
  // CHECK: scf.for
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      stablehlo.return %x : tensor<i32>
  }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>,
      use_global_device_ids} : (tensor<i32>) -> tensor<i32>
  return %out : tensor<i32>
}

// -----

// A one-row replica group can still define a non-identity participant order.
// CHECK-LABEL: @all_gather_reversed_group
func.func @all_gather_reversed_group(%input: tensor<2xi32>) -> tensor<4xi32> {
  // CHECK: flow.channel.split
  // CHECK: flow.collective.all_gather
  %out = "stablehlo.all_gather"(%input) {
    all_gather_dim = 0 : i64,
    channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
    replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>,
    use_global_device_ids
  } : (tensor<2xi32>) -> tensor<4xi32>
  return %out : tensor<4xi32>
}

// CHECK-LABEL: @all_to_all_reversed_group
func.func @all_to_all_reversed_group(%input: tensor<4x2xi32>) -> tensor<2x4xi32> {
  // CHECK: flow.channel.split
  // CHECK: flow.collective.all_to_all
  %out = "stablehlo.all_to_all"(%input) {
    split_dimension = 0 : i64,
    concat_dimension = 1 : i64,
    split_count = 2 : i64,
    channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
    replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>,
    use_global_device_ids
  } : (tensor<4x2xi32>) -> tensor<2x4xi32>
  return %out : tensor<2x4xi32>
}

// -----

// Generic reducers returning or reusing one argument remain supported for
// floating-point payloads.
// CHECK-LABEL: @all_reduce_float_return_arg
func.func @all_reduce_float_return_arg(%input: tensor<2xf32>) -> tensor<2xf32> {
  // CHECK: flow.collective.all_gather f32
  // CHECK: scf.for
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      stablehlo.return %x : tensor<f32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// CHECK-LABEL: @all_reduce_float_repeated_arg
func.func @all_reduce_float_repeated_arg(%input: tensor<2xf32>) -> tensor<2xf32> {
  // CHECK: flow.collective.all_gather f32
  // CHECK: scf.for
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %sum = stablehlo.add %x, %x : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// Nested regions and side effects in a reducer are retained in the ordered
// fold.
// CHECK-LABEL: @all_reduce_nested_pure_if
func.func @all_reduce_nested_pure_if(%input: tensor<2xf32>) -> tensor<2xf32> {
  // CHECK: flow.collective.all_gather
  // CHECK: scf.for
  // CHECK: scf.if
  // CHECK: util.status.check_ok
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %predicate = stablehlo.compare GT, %x, %y, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %condition = tensor.extract %predicate[] : tensor<i1>
      %selected = scf.if %condition -> (tensor<f32>) {
        stablehlo.custom_call @shape_assertion(%predicate) {
          error_message = "nested shape check", has_side_effect = true
        } : (tensor<i1>) -> ()
        %one = stablehlo.constant dense<1.0> : tensor<f32>
        %sum = stablehlo.add %x, %one : tensor<f32>
        scf.yield %sum : tensor<f32>
      } else {
        %two = stablehlo.constant dense<2.0> : tensor<f32>
        %sum = stablehlo.add %y, %two : tensor<f32>
        scf.yield %sum : tensor<f32>
      }
      stablehlo.return %selected : tensor<f32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// -----

// Same-type narrow-float reducers gather byte encodings, then reconstruct the
// original scalar type before applying the reducer.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
  // CHECK-LABEL: @all_reduce_f4_return_left
  func.func @all_reduce_f4_return_left(%input: tensor<2xf4E2M1FN>)
      -> tensor<2xf4E2M1FN> {
    // CHECK: arith.bitcast {{.*}} : tensor<2xf4E2M1FN> to tensor<2xi4>
    // CHECK: arith.extui {{.*}} : tensor<2xi4> to tensor<2xi8>
    // CHECK: flow.collective.all_gather ui8,
    // CHECK: arith.trunci {{.*}} : tensor<?x2xi8> to tensor<?x2xi4>
    // CHECK: arith.bitcast {{.*}} : tensor<?x2xi4> to tensor<?x2xf4E2M1FN>
    // CHECK: scf.for
    // CHECK-NOT: arith.{{bitcast|trunci|extui}}
    // CHECK-NOT: arith.extf
    // CHECK-NOT: arith.truncf
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f4E2M1FN>, %y: tensor<f4E2M1FN>):
      stablehlo.return %x : tensor<f4E2M1FN>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xf4E2M1FN>) -> tensor<2xf4E2M1FN>
    return %out : tensor<2xf4E2M1FN>
  }

  // CHECK-LABEL: @all_reduce_f6_return_left
  func.func @all_reduce_f6_return_left(%input: tensor<2xf6E2M3FN>)
      -> tensor<2xf6E2M3FN> {
    // CHECK: arith.bitcast {{.*}} : tensor<2xf6E2M3FN> to tensor<2xi6>
    // CHECK: arith.extui {{.*}} : tensor<2xi6> to tensor<2xi8>
    // CHECK: flow.collective.all_gather ui8,
    // CHECK: arith.trunci {{.*}} : tensor<?x2xi8> to tensor<?x2xi6>
    // CHECK: arith.bitcast {{.*}} : tensor<?x2xi6> to tensor<?x2xf6E2M3FN>
    // CHECK: scf.for
    // CHECK-NOT: arith.{{bitcast|trunci|extui}}
    // CHECK-NOT: arith.extf
    // CHECK-NOT: arith.truncf
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f6E2M3FN>, %y: tensor<f6E2M3FN>):
      stablehlo.return %x : tensor<f6E2M3FN>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xf6E2M3FN>) -> tensor<2xf6E2M3FN>
    return %out : tensor<2xf6E2M3FN>
  }

  // CHECK-LABEL: @all_reduce_f8_return_left
  func.func @all_reduce_f8_return_left(%input: tensor<2xf8E5M2>)
      -> tensor<2xf8E5M2> {
    // CHECK: arith.bitcast {{.*}} : tensor<2xf8E5M2> to tensor<2xi8>
    // CHECK: flow.collective.all_gather ui8,
    // CHECK: arith.bitcast {{.*}} : tensor<?x2xi8> to tensor<?x2xf8E5M2>
    // CHECK: scf.for
    // CHECK-NOT: arith.{{bitcast|trunci|extui}}
    // CHECK-NOT: arith.extf
    // CHECK-NOT: arith.truncf
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f8E5M2>, %y: tensor<f8E5M2>):
      stablehlo.return %x : tensor<f8E5M2>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xf8E5M2>) -> tensor<2xf8E5M2>
    return %out : tensor<2xf8E5M2>
  }

  // Floating-point add stays in its logical type inside the generic reducer.
  // CHECK-LABEL: @all_reduce_f8_add
  func.func @all_reduce_f8_add(%input: tensor<2xf8E5M2>) -> tensor<2xf8E5M2> {
    // CHECK: flow.collective.all_gather ui8,
    // CHECK: scf.for
    // CHECK: arith.addf {{.*}} : f8E5M2
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f8E5M2>, %y: tensor<f8E5M2>):
      %sum = stablehlo.add %x, %y : tensor<f8E5M2>
      stablehlo.return %sum : tensor<f8E5M2>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<2xf8E5M2>) -> tensor<2xf8E5M2>
    return %out : tensor<2xf8E5M2>
  }

  // Dynamic shapes retain their logical rank and dimensions through the byte
  // transport.
  // CHECK-LABEL: @all_reduce_dynamic_f4_return_left
  // CHECK-SAME: (%[[DYNAMIC_INPUT:.+]]: tensor<?xf4E2M1FN>) -> tensor<?xf4E2M1FN>
  func.func @all_reduce_dynamic_f4_return_left(%input: tensor<?xf4E2M1FN>)
      -> tensor<?xf4E2M1FN> {
    // CHECK: arith.bitcast {{.*}} : tensor<?xf4E2M1FN> to tensor<?xi4>
    // CHECK: arith.extui {{.*}} : tensor<?xi4> to tensor<?xi8>
    // CHECK: flow.collective.all_gather ui8,
    // CHECK-SAME: tensor<?x?xi8>
    // CHECK: arith.trunci {{.*}} : tensor<?x?xi8> to tensor<?x?xi4>
    // CHECK: arith.bitcast {{.*}} : tensor<?x?xi4> to tensor<?x?xf4E2M1FN>
    // CHECK: scf.for
    %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f4E2M1FN>, %y: tensor<f4E2M1FN>):
      stablehlo.return %x : tensor<f4E2M1FN>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
        : (tensor<?xf4E2M1FN>) -> tensor<?xf4E2M1FN>
    return %out : tensor<?xf4E2M1FN>
  }
}

// A top-level reducer assertion is also part of the ordered fold body.
// CHECK-LABEL: @all_reduce_assertion_effect
func.func @all_reduce_assertion_effect(%input: tensor<2xf32>) -> tensor<2xf32> {
  // CHECK: flow.collective.all_gather
  // CHECK: scf.for
  // CHECK: linalg.generic
  // CHECK: util.status.check_ok
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %zero = stablehlo.constant dense<0.0> : tensor<f32>
      %valid = stablehlo.compare GE, %x, %zero, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.custom_call @shape_assertion(%valid) {
        error_message = "negative current", has_side_effect = true
      } : (tensor<i1>) -> ()
      %sum = stablehlo.add %x, %y : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// -----

// CHECK-LABEL: @all_reduce_boolean_reuses_argument
func.func @all_reduce_boolean_reuses_argument(%input: tensor<4xi1>)
    -> tensor<4xi1> {
  // CHECK: flow.collective.all_gather ui8
  // CHECK: scf.for
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i1>, %y: tensor<i1>):
      %and = stablehlo.and %x, %x : tensor<i1>
      stablehlo.return %and : tensor<i1>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xi1>) -> tensor<4xi1>
  return %out : tensor<4xi1>
}

// -----

// Real and imaginary participants are reconstructed before the coupled reducer.
// CHECK-LABEL: @complex_product
// CHECK-COUNT-2: flow.collective.all_gather f32
// CHECK: scf.for
// CHECK: complex.mul
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @complex_product(%input: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>> {
  %out = "stablehlo.all_reduce"(%input) ({
  ^bb0(%x: tensor<complex<f32>>, %y: tensor<complex<f32>>):
    %v = stablehlo.multiply %x, %y : tensor<complex<f32>>
    stablehlo.return %v : tensor<complex<f32>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>>
  return %out : tensor<2xcomplex<f32>>
}}

// -----

// Real and imaginary participants are reconstructed before the coupled reducer.
// CHECK-LABEL: @complex_promoted_product
// CHECK: arith.extf
// CHECK-COUNT-2: flow.collective.all_gather f64
// CHECK: scf.for
// CHECK: complex.mul
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @complex_promoted_product(%input: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f64>> {
  %out = "stablehlo.all_reduce"(%input) ({
  ^bb0(%x: tensor<complex<f64>>, %y: tensor<complex<f64>>):
    %v = stablehlo.multiply %x, %y : tensor<complex<f64>>
    stablehlo.return %v : tensor<complex<f64>>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f64>>
  return %out : tensor<2xcomplex<f64>>
}}

// -----

// A complex sum is componentwise: the promoted real and imaginary parts each
// take a native sum.
// CHECK-LABEL: @all_reduce_promotes_complex
// CHECK: arith.extf
// CHECK-COUNT-2: flow.collective.all_reduce sum, f64
// CHECK-NOT: flow.collective.all_gather
func.func @all_reduce_promotes_complex(%input: tensor<4xcomplex<f32>>)
    -> tensor<4xcomplex<f64>> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<complex<f64>>, %y: tensor<complex<f64>>):
      %sum = stablehlo.add %x, %y : tensor<complex<f64>>
      stablehlo.return %sum : tensor<complex<f64>>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f64>>
  return %out : tensor<4xcomplex<f64>>
}

// -----

// CHECK-LABEL: @all_reduce_complex_sum_rank2
// CHECK-COUNT-2: flow.collective.all_reduce sum, f32, {{.+}} -> {{.+}} as tensor<3x5xf32>
// CHECK-NOT: flow.collective.all_gather
// CHECK: return {{.+}} : tensor<3x5xcomplex<f32>>
func.func @all_reduce_complex_sum_rank2(%input: tensor<3x5xcomplex<f32>>)
    -> tensor<3x5xcomplex<f32>> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<complex<f32>>, %y: tensor<complex<f32>>):
      %sum = stablehlo.add %x, %y : tensor<complex<f32>>
      stablehlo.return %sum : tensor<complex<f32>>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xcomplex<f32>>) -> tensor<3x5xcomplex<f32>>
  return %out : tensor<3x5xcomplex<f32>>
}

// Sub-byte values use byte transport while retaining their logical reducer
// element type.
// CHECK-LABEL: @all_reduce_i2_return_left
// CHECK: flow.collective.all_gather ui8
// CHECK: linalg.generic
func.func @all_reduce_i2_return_left(%input: tensor<2xi2>) -> tensor<2xi2> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i2>, %y: tensor<i2>):
      stablehlo.return %x : tensor<i2>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xi2>) -> tensor<2xi2>
  return %out : tensor<2xi2>
}

// -----

// Narrow integer addition wraps at the reducer's logical width.
// CHECK-LABEL: @all_reduce_i4_add
// CHECK: flow.collective.all_gather ui8
// CHECK: linalg.generic
// CHECK: arith.addi {{.*}} : i4
func.func @all_reduce_i4_add(%input: tensor<2xi4>) -> tensor<2xi4> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i4>, %y: tensor<i4>):
      %sum = stablehlo.add %x, %y : tensor<i4>
      stablehlo.return %sum : tensor<i4>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xi4>) -> tensor<2xi4>
  return %out : tensor<2xi4>
}

// -----

// Signed and unsigned narrow comparisons remain inside the logical reducer.
// CHECK-LABEL: @all_reduce_i4_signed_compare
// CHECK: flow.collective.all_gather ui8
// CHECK: arith.cmpi sgt, {{.*}} : i4
func.func @all_reduce_i4_signed_compare(%input: tensor<2xi4>)
    -> tensor<2xi4> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<i4>, %y: tensor<i4>):
      %cmp = stablehlo.compare GT, %x, %y, SIGNED : (tensor<i4>, tensor<i4>) -> tensor<i1>
      %v = stablehlo.select %cmp, %x, %y : tensor<i1>, tensor<i4>
      stablehlo.return %v : tensor<i4>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xi4>) -> tensor<2xi4>
  return %out : tensor<2xi4>
}

// -----

// CHECK-LABEL: @all_reduce_ui4_unsigned_compare
// CHECK: flow.collective.all_gather ui8
// CHECK: arith.cmpi ugt, {{.*}} : i4
func.func @all_reduce_ui4_unsigned_compare(%input: tensor<2xui4>)
    -> tensor<2xui4> {
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<ui4>, %y: tensor<ui4>):
      %cmp = stablehlo.compare GT, %x, %y, UNSIGNED : (tensor<ui4>, tensor<ui4>) -> tensor<i1>
      %v = stablehlo.select %cmp, %x, %y : tensor<i1>, tensor<ui4>
      stablehlo.return %v : tensor<ui4>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2xui4>) -> tensor<2xui4>
  return %out : tensor<2xui4>
}

// -----

// Each group sums the bits of its first member with zeros from every other
// member in one all_reduce, which moves the root's value exactly. Ranks
// outside every group split into one more color, keyed by their rank.
// CHECK-LABEL: @collective_broadcast_groups
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x3xf32>)
// CHECK-DAG: %[[ZEROS:.+]] = arith.constant dense<0> : tensor<2x3xi32>
// CHECK: %[[RANK:.+]] = flow.channel.rank
// CHECK: %[[COLOR:.+]] = util.switch index from [%c0, %c0, %c0, %c1, %c1, %c1] at %[[RANK]] else %c-1
// CHECK: %[[KEY:.+]] = util.switch index from [%c2, %c0, %c1, %c2, %c0, %c1] at %[[RANK]] else %c-1
// CHECK: %[[OUTSIDE:.+]] = arith.cmpi eq, %[[COLOR]], %c-1
// CHECK: %[[SPLIT_COLOR:.+]] = arith.select %[[OUTSIDE]], %c2, %[[COLOR]]
// CHECK: %[[SPLIT_KEY:.+]] = arith.select %[[OUTSIDE]], %[[RANK]], %[[KEY]]
// CHECK: %[[CHANNEL:.+]] = flow.channel.split %{{.+}}, %[[SPLIT_COLOR]], %[[SPLIT_KEY]]
// CHECK: %[[IS_ROOT:.+]] = arith.cmpi eq, %[[KEY]], %c0
// CHECK: %[[BITS:.+]] = arith.bitcast %[[ARG0]] : tensor<2x3xf32> to tensor<2x3xi32>
// CHECK: %[[OWN:.+]] = arith.select %[[IS_ROOT]], %[[BITS]], %[[ZEROS]] : tensor<2x3xi32>
// CHECK: %[[SUM:.+]] = flow.collective.all_reduce sum, ui32, %{{.+}}, %[[OWN]], %[[CHANNEL]]
// CHECK-NOT: flow.collective
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[SUM]] : tensor<2x3xi32> to tensor<2x3xf32>
// CHECK: return %[[RESULT]]
module attributes {mhlo.num_partitions = 6 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @collective_broadcast_groups(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %out = "stablehlo.collective_broadcast"(%input) {
      replica_groups = dense<[[1, 2, 0], [4, 5, 3]]> : tensor<2x3xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>
    } : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
  }
}

// -----

// Single-member groups sum only the root's own bits; integers need no bitcast.
// CHECK-LABEL: @collective_broadcast_single_member_groups
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x3xi32>)
// CHECK: %[[OWN:.+]] = arith.select %{{.+}}, %[[ARG0]], %{{.+}} : tensor<2x3xi32>
// CHECK: %[[SUM:.+]] = flow.collective.all_reduce sum, ui32, %{{.+}}, %[[OWN]]
// CHECK-NOT: flow.collective
// CHECK: return %[[SUM]]
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @collective_broadcast_single_member_groups(%input: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %out = "stablehlo.collective_broadcast"(%input) {
      replica_groups = dense<[[0], [1]]> : tensor<2x1xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>
    } : (tensor<2x3xi32>) -> tensor<2x3xi32>
    return %out : tensor<2x3xi32>
  }
}

// -----

// 16-bit bits move zero-extended in a 32-bit sum, since NCCL and RCCL have no
// 16-bit integer reduction.
// CHECK-LABEL: @collective_broadcast_f16
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x3xf16>)
// CHECK: %[[BITS:.+]] = arith.bitcast %[[ARG0]] : tensor<2x3xf16> to tensor<2x3xi16>
// CHECK: %[[WIDE:.+]] = arith.extui %[[BITS]] : tensor<2x3xi16> to tensor<2x3xi32>
// CHECK: %[[OWN:.+]] = arith.select %{{.+}}, %[[WIDE]], %{{.+}} : tensor<2x3xi32>
// CHECK: %[[SUM:.+]] = flow.collective.all_reduce sum, ui32, %{{.+}}, %[[OWN]]
// CHECK: %[[NARROW:.+]] = arith.trunci %[[SUM]] : tensor<2x3xi32> to tensor<2x3xi16>
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[NARROW]] : tensor<2x3xi16> to tensor<2x3xf16>
// CHECK: return %[[RESULT]]
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @collective_broadcast_f16(%input: tensor<2x3xf16>) -> tensor<2x3xf16> {
    %out = "stablehlo.collective_broadcast"(%input) {
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>
    } : (tensor<2x3xf16>) -> tensor<2x3xf16>
    return %out : tensor<2x3xf16>
  }
}

// -----

// Operands share one channel; dynamic extents size the zeros and the target.
// CHECK-LABEL: @collective_broadcast_variadic
// CHECK-SAME: (%[[ARG0:.+]]: tensor<?x3xf32>, %[[ARG1:.+]]: tensor<4x2xi8>)
// CHECK: %[[CHANNEL:.+]] = flow.channel.split
// CHECK: %[[DIM:.+]] = tensor.dim %[[ARG0]], %c0
// CHECK: %[[ZEROS:.+]] = tensor.splat %{{.+}}[%[[DIM]]] : tensor<?x3xi32>
// CHECK: %[[TARGET:.+]] = tensor.empty(%[[DIM]]) : tensor<?x3xi32>
// CHECK: flow.collective.all_reduce sum, ui32, %[[TARGET]], %{{.+}}, %[[CHANNEL]]
// CHECK: flow.collective.all_reduce sum, ui8, %{{.+}}, %{{.+}}, %[[CHANNEL]] : (tensor<4x2xi8>, tensor<4x2xi8>, !flow.channel)
// CHECK-NOT: flow.collective
module attributes {mhlo.num_partitions = 6 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @collective_broadcast_variadic(%a: tensor<?x3xf32>, %b: tensor<4x2xi8>) -> (tensor<?x3xf32>, tensor<4x2xi8>) {
    %out:2 = "stablehlo.collective_broadcast"(%a, %b) {
      replica_groups = dense<[[2, 0, 1], [4, 3, 5]]> : tensor<2x3xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>
    } : (tensor<?x3xf32>, tensor<4x2xi8>) -> (tensor<?x3xf32>, tensor<4x2xi8>)
    return %out#0, %out#1 : tensor<?x3xf32>, tensor<4x2xi8>
  }
}

// -----

// collective_reduce is an all_reduce whose result only each group's root
// keeps. With a channel a group takes every partition of its replicas,
// partition by partition: ranks 2, 0, 4, 3, 1, 5.
// CHECK-LABEL: @collective_reduce_partitions
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x3xf32>)
// CHECK: %[[KEY:.+]] = util.switch index from [%c1, %c4, %c0, %c3, %c2, %c5] at %{{.+}} else %c-1
// CHECK: %[[CHANNEL:.+]] = flow.channel.split %{{.+}}, %{{.+}}, %[[KEY]]
// CHECK: %[[SUM:.+]] = flow.collective.all_reduce sum, f32, %{{.+}}, %[[ARG0]], %[[CHANNEL]]
// CHECK: %[[IS_ROOT:.+]] = arith.cmpi eq, %[[KEY]], %c0
// CHECK: linalg.generic {{.+}} ins(%[[SUM]]
// CHECK:   arith.select %[[IS_ROOT]], %{{.+}}, %{{.+}} : f32
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 3 : i32} {
  func.func @collective_reduce_partitions(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %out = "stablehlo.collective_reduce"(%input) ({
      ^bb0(%x: tensor<f32>, %y: tensor<f32>):
        %sum = stablehlo.add %x, %y : tensor<f32>
        stablehlo.return %sum : tensor<f32>
      }) {replica_groups = dense<[[1, 0, 2]]> : tensor<1x3xi64>,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>}
        : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
  }
}

// -----

// A dynamic root names each result's receiving group position; a root outside
// the group names no member.
// CHECK-LABEL: @collective_reduce_dynamic_root
// CHECK-SAME: (%[[ARG0:.+]]: tensor<?x3xi32>, %[[ROOTS:.+]]: tensor<1xi32>)
// CHECK: %[[KEY:.+]] = util.switch index from [%c0, %c1, %c0, %c1] at %{{.+}} else %c-1
// CHECK: %[[MAX:.+]] = flow.collective.all_reduce maximum, si32, %{{.+}}, %[[ARG0]]
// CHECK: %[[ROOT32:.+]] = tensor.extract %[[ROOTS]][%c0] : tensor<1xi32>
// CHECK: %[[ROOT:.+]] = arith.index_cast %[[ROOT32]] : i32 to index
// CHECK: %[[IN_GROUP:.+]] = arith.cmpi ult, %[[ROOT]], %c2
// CHECK: %[[IS_ROOT:.+]] = arith.cmpi eq, %[[KEY]], %[[ROOT]]
// CHECK: %[[KEPT:.+]] = arith.andi %[[IS_ROOT]], %[[IN_GROUP]]
// CHECK: arith.select %[[KEPT]], %{{.+}}, %{{.+}} : i32
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {
  func.func @collective_reduce_dynamic_root(%input: tensor<?x3xi32>, %roots: tensor<1xi32>) -> tensor<?x3xi32> {
    %out = "stablehlo.collective_reduce"(%input, %roots) ({
      ^bb0(%x: tensor<i32>, %y: tensor<i32>):
        %max = stablehlo.maximum %x, %y : tensor<i32>
        stablehlo.return %max : tensor<i32>
      }) {replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
          has_dynamic_root} : (tensor<?x3xi32>, tensor<1xi32>) -> tensor<?x3xi32>
    return %out : tensor<?x3xi32>
  }
}

// -----

// A reducer without a native collective folds the gathered values in group
// order before the root keeps the result.
// CHECK-LABEL: @collective_reduce_generic_reducer
// CHECK: flow.collective.all_gather f32
// CHECK: scf.for
// CHECK: arith.subf
// CHECK: arith.select
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @collective_reduce_generic_reducer(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %out = "stablehlo.collective_reduce"(%input) ({
      ^bb0(%x: tensor<f32>, %y: tensor<f32>):
        %diff = stablehlo.subtract %x, %y : tensor<f32>
        stablehlo.return %diff : tensor<f32>
      }) {replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>}
        : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
  }
}

// -----

// Each result reads its root from the trailing operand; a root outside the
// group makes every member contribute zeros.
// CHECK-LABEL: @collective_broadcast_dynamic_root
// CHECK-SAME: (%[[ARG0:.+]]: tensor<2x3xf32>, %[[ARG1:.+]]: tensor<?x2xi32>, %[[ROOTS:.+]]: tensor<2xi32>)
// CHECK: %[[KEY:.+]] = util.switch index from [%c0, %c1, %c0, %c1] at %{{.+}} else %c-1
// CHECK: %[[CHANNEL:.+]] = flow.channel.split
// CHECK: %[[ROOT32:.+]] = tensor.extract %[[ROOTS]][%c0] : tensor<2xi32>
// CHECK: %[[ROOT:.+]] = arith.index_cast %[[ROOT32]] : i32 to index
// CHECK: %[[IN_GROUP:.+]] = arith.cmpi ult, %[[ROOT]], %c2 : index
// CHECK: %[[AT_ROOT:.+]] = arith.cmpi eq, %[[KEY]], %[[ROOT]] : index
// CHECK: %[[IS_ROOT:.+]] = arith.andi %[[AT_ROOT]], %[[IN_GROUP]] : i1
// CHECK: %[[BITS:.+]] = arith.bitcast %[[ARG0]] : tensor<2x3xf32> to tensor<2x3xi32>
// CHECK: %[[OWN:.+]] = arith.select %[[IS_ROOT]], %[[BITS]], %{{.+}} : tensor<2x3xi32>
// CHECK: flow.collective.all_reduce sum, ui32, %{{.+}}, %[[OWN]], %[[CHANNEL]]
// CHECK: %[[ROOT32_1:.+]] = tensor.extract %[[ROOTS]][%c1] : tensor<2xi32>
// CHECK: %[[OWN_1:.+]] = arith.select %{{.+}}, %[[ARG1]], %{{.+}} : tensor<?x2xi32>
// CHECK: flow.collective.all_reduce sum, ui32, %{{.+}}, %[[OWN_1]], %[[CHANNEL]]
// CHECK-NOT: flow.collective
module attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {
  func.func @collective_broadcast_dynamic_root(%a: tensor<2x3xf32>, %b: tensor<?x2xi32>, %roots: tensor<2xi32>) -> (tensor<2x3xf32>, tensor<?x2xi32>) {
    %out:2 = "stablehlo.collective_broadcast"(%a, %b, %roots) {
      replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
      has_dynamic_root
    } : (tensor<2x3xf32>, tensor<?x2xi32>, tensor<2xi32>) -> (tensor<2x3xf32>, tensor<?x2xi32>)
    return %out#0, %out#1 : tensor<2x3xf32>, tensor<?x2xi32>
  }
}

// -----

// Bool values travel as bytes and are truncated back after the gather.
// CHECK-LABEL: @all_gather_bool
// CHECK: flow.collective.all_gather ui8, {{.+}} : (tensor<4x3xi8>, tensor<2x3xi8>, !flow.channel)
// CHECK: arith.trunci %{{.+}} : tensor<4x3xi8> to tensor<4x3xi1>
// CHECK: return {{.+}} : tensor<4x3xi1>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @all_gather_bool(%input: tensor<2x3xi1>) -> tensor<4x3xi1> {
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2x3xi1>) -> tensor<4x3xi1>
  return %out : tensor<4x3xi1>
}}

// -----

// Signed sub-byte values are widened for transport and truncated back, so the
// sign survives.
// CHECK-LABEL: @all_gather_i4_signed
// CHECK: arith.extui %{{.+}} : tensor<3x5xi4> to tensor<3x5xi8>
// CHECK: flow.collective.all_gather ui8, {{.+}} : (tensor<10x3xi8>, tensor<5x3xi8>, !flow.channel)
// CHECK: arith.trunci %{{.+}} : tensor<3x10xi8> to tensor<3x10xi4>
// CHECK: return {{.+}} : tensor<3x10xi4>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @all_gather_i4_signed(%input: tensor<3x5xi4>) -> tensor<3x10xi4> {
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 1 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xi4>) -> tensor<3x10xi4>
  return %out : tensor<3x10xi4>
}}

// -----

// Complex values gather their real and imaginary parts separately.
// CHECK-LABEL: @all_gather_complex
// CHECK-COUNT-2: flow.collective.all_gather f32, {{.+}} : (tensor<4x3xf32>, tensor<2x3xf32>, !flow.channel)
// CHECK: complex.create
// CHECK: return {{.+}} : tensor<4x3xcomplex<f32>>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @all_gather_complex(%input: tensor<2x3xcomplex<f32>>) -> tensor<4x3xcomplex<f32>> {
  %out = "stablehlo.all_gather"(%input) {all_gather_dim = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2x3xcomplex<f32>>) -> tensor<4x3xcomplex<f32>>
  return %out : tensor<4x3xcomplex<f32>>
}}

// -----

// Complex all-to-all moves the real and imaginary parts with the same split.
// CHECK-LABEL: @all_to_all_complex
// CHECK-COUNT-2: flow.collective.all_to_all f32, {{.+}} : (tensor<4x3xf32>, tensor<4x3xf32>, !flow.channel)
// CHECK: complex.create
// CHECK: return {{.+}} : tensor<4x3xcomplex<f32>>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @all_to_all_complex(%input: tensor<4x3xcomplex<f32>>) -> tensor<4x3xcomplex<f32>> {
  %out = "stablehlo.all_to_all"(%input) {split_dimension = 0 : i64,
      concat_dimension = 0 : i64, split_count = 2 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x3xcomplex<f32>>) -> tensor<4x3xcomplex<f32>>
  return %out : tensor<4x3xcomplex<f32>>
}}

// -----

// An 8-bit float moves as its bits.
// CHECK-LABEL: @collective_permute_f8
// CHECK: arith.bitcast %{{.+}} : tensor<2x3xf8E5M2> to tensor<2x3xi8>
// CHECK: flow.collective.send_recv ui8, {{.+}} : (tensor<2x3xi8>, tensor<2x3xi8>, !flow.channel, index, index)
// CHECK: arith.bitcast %{{.+}} : tensor<2x3xi8> to tensor<2x3xf8E5M2>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @collective_permute_f8(%input: tensor<2x3xf8E5M2>) -> tensor<2x3xf8E5M2> {
  %out = "stablehlo.collective_permute"(%input) {
      source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>}
      : (tensor<2x3xf8E5M2>) -> tensor<2x3xf8E5M2>
  return %out : tensor<2x3xf8E5M2>
}}

// -----

// A sub-byte broadcast moves widened bytes and truncates the result.
// CHECK-LABEL: @collective_broadcast_i4
// CHECK: arith.extui %{{.+}} : tensor<2x3xi4> to tensor<2x3xi8>
// CHECK: flow.collective.all_reduce sum, ui8, {{.+}} : (tensor<2x3xi8>, tensor<2x3xi8>, !flow.channel)
// CHECK: arith.trunci %{{.+}} : tensor<2x3xi8> to tensor<2x3xi4>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @collective_broadcast_i4(%input: tensor<2x3xi4>) -> tensor<2x3xi4> {
  %out = "stablehlo.collective_broadcast"(%input) {
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<2x3xi4>) -> tensor<2x3xi4>
  return %out : tensor<2x3xi4>
}}

// -----

// A reducer without a HAL reduction runs as an all-reduce; each rank keeps the
// block at its rank.
// CHECK-LABEL: @reduce_scatter_subtract
// CHECK: flow.collective.all_gather si32
// CHECK: %[[RANK:.+]] = flow.channel.rank %{{.+}} : index
// CHECK: %[[OFFSET:.+]] = arith.muli %[[RANK]], %c2 : index
// CHECK: %[[LOW:.+]] = arith.maxsi %[[OFFSET]], %c0 : index
// CHECK: %[[START:.+]] = arith.minsi %[[LOW]], %c2 : index
// CHECK: tensor.extract_slice %{{.+}}[%[[START]], %c0] [2, 3] [%c1, %c1] : tensor<4x3xi32> to tensor<2x3xi32>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_subtract(%input: tensor<4x3xi32>) -> tensor<2x3xi32> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<i32>, %y: tensor<i32>):
    %d = stablehlo.subtract %x, %y : tensor<i32>
    stablehlo.return %d : tensor<i32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x3xi32>) -> tensor<2x3xi32>
  return %out : tensor<2x3xi32>
}}

// -----

// A bool reduce-scatter on dimension 1 slices that dimension.
// CHECK-LABEL: @reduce_scatter_bool_or
// CHECK: %[[RANK:.+]] = flow.channel.rank %{{.+}} : index
// CHECK: %[[OFFSET:.+]] = arith.muli %[[RANK]], %c3 : index
// CHECK: %[[LOW:.+]] = arith.maxsi %[[OFFSET]], %c0 : index
// CHECK: %[[START:.+]] = arith.minsi %[[LOW]], %c3 : index
// CHECK: tensor.extract_slice %{{.+}}[%c0, %[[START]]] [4, 3] [%c1, %c1] : tensor<4x6xi1> to tensor<4x3xi1>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_bool_or(%input: tensor<4x6xi1>) -> tensor<4x3xi1> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<i1>, %y: tensor<i1>):
    %d = stablehlo.or %x, %y : tensor<i1>
    stablehlo.return %d : tensor<i1>
  }) {scatter_dimension = 1 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x6xi1>) -> tensor<4x3xi1>
  return %out : tensor<4x3xi1>
}}

// -----

// An unsigned generic reduce-scatter slices the converted signless result.
// CHECK-LABEL: @reduce_scatter_unsigned_subtract
// CHECK: flow.collective.all_gather ui32
// CHECK: flow.channel.rank
// CHECK: return {{.+}} : tensor<2x3xi32>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_unsigned_subtract(%input: tensor<4x3xui32>) -> tensor<2x3xui32> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<ui32>, %y: tensor<ui32>):
    %d = stablehlo.subtract %x, %y : tensor<ui32>
    stablehlo.return %d : tensor<ui32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x3xui32>) -> tensor<2x3xui32>
  return %out : tensor<2x3xui32>
}}

// -----

// A generic reducer wider than the operand promotes before the fold.
// CHECK-LABEL: @reduce_scatter_promoted_subtract
// CHECK: arith.extsi
// CHECK: flow.collective.all_gather si32
// CHECK: return {{.+}} : tensor<2x3xi32>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_promoted_subtract(%input: tensor<4x3xi16>) -> tensor<2x3xi32> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<i32>, %y: tensor<i32>):
    %d = stablehlo.subtract %x, %y : tensor<i32>
    stablehlo.return %d : tensor<i32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x3xi16>) -> tensor<2x3xi32>
  return %out : tensor<2x3xi32>
}}

// -----

// The fallback reads its group position from the replica groups and splits
// the channel only for the all-reduce.
// CHECK-LABEL: @reduce_scatter_fallback_single_split
// CHECK: flow.channel.split
// CHECK-NOT: flow.channel.split
// CHECK: return {{.+}} : tensor<2x5xi32>
module attributes {mhlo.num_replicas = 4 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_fallback_single_split(%input: tensor<4x5xi32>) -> tensor<2x5xi32> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<i32>, %y: tensor<i32>):
    %d = stablehlo.subtract %x, %y : tensor<i32>
    stablehlo.return %d : tensor<i32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}
      : (tensor<4x5xi32>) -> tensor<2x5xi32>
  return %out : tensor<2x5xi32>
}}

// -----

// A HAL reducer wider than the operand promotes the operand, then
// reduce-scatters natively.
// CHECK-LABEL: @reduce_scatter_promoted_add
// CHECK: %[[PROMOTED:.+]] = arith.extsi %{{.+}} : tensor<4x3xi16> to tensor<4x3xi32>
// CHECK: flow.collective.reduce_scatter sum, si32, %{{.+}}, %[[PROMOTED]]
// CHECK-NOT: flow.collective.all_reduce
// CHECK: return {{.+}} : tensor<2x3xi32>
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_promoted_add(%input: tensor<4x3xi16>) -> tensor<2x3xi32> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<i32>, %y: tensor<i32>):
    %d = stablehlo.add %x, %y : tensor<i32>
    stablehlo.return %d : tensor<i32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x3xi16>) -> tensor<2x3xi32>
  return %out : tensor<2x3xi32>
}}

// -----

// A reducer that reuses one argument is not a HAL sum.
// CHECK-LABEL: @reduce_scatter_reused_argument
// CHECK-NOT: flow.collective.reduce_scatter
// CHECK: flow.collective.all_gather si32
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 1 : i32} {
func.func @reduce_scatter_reused_argument(%input: tensor<4x3xi32>) -> tensor<2x3xi32> {
  %out = "stablehlo.reduce_scatter"(%input) ({
  ^bb0(%x: tensor<i32>, %y: tensor<i32>):
    %d = stablehlo.add %x, %x : tensor<i32>
    stablehlo.return %d : tensor<i32>
  }) {scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<4x3xi32>) -> tensor<2x3xi32>
  return %out : tensor<2x3xi32>
}}

// -----

// A scalar collective_reduce selects the root's value without a broadcast.
// CHECK-LABEL: @collective_reduce_scalar
// CHECK: %[[SUM:.+]] = flow.collective.all_reduce sum, si32, {{.+}} : (tensor<i32>, tensor<i32>, !flow.channel)
// CHECK: %[[IS_ROOT:.+]] = arith.cmpi eq
// CHECK: %[[PRED:.+]] = tensor.from_elements %[[IS_ROOT]] : tensor<i1>
// CHECK: linalg.generic {{.+}} ins(%[[PRED]], %[[SUM]] : tensor<i1>, tensor<i32>)
// CHECK: arith.select
module @collective_reduce_scalar attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @collective_reduce_scalar(%a: tensor<i32>) -> tensor<i32> {
    %0 = "stablehlo.collective_reduce"(%a) ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %1 = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %1 : tensor<i32>
    }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<i32>) -> tensor<i32>
    return %0 : tensor<i32>
  }
}

// -----

// Partition groups need not cover every partition: rank = replica *
// num_partitions + partition, so replica 1's group is ranks 4 and 5.
module attributes {mhlo.num_replicas = 2 : i32, mhlo.num_partitions = 4 : i32} {
  // CHECK-LABEL: @broadcast_partial_partition_groups
  // CHECK: %[[RANK:.+]] = flow.channel.rank
  // CHECK: util.switch index from [%c0, %c0, %c-1, %c-1, %c1, %c1] at %[[RANK]]
  func.func @broadcast_partial_partition_groups(%input: tensor<3x5xi32>) -> tensor<3x5xi32> {
    %out = "stablehlo.collective_broadcast"(%input) {
        channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
        replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
      : (tensor<3x5xi32>) -> tensor<3x5xi32>
    return %out : tensor<3x5xi32>
  }
}

// -----

// A positive channel without global ids takes every partition of the listed
// replicas: on a 2x2 grid, [[0, 1]] is one group of ranks 0, 2, 1, 3.
// CHECK-LABEL: @collective_reduce_replica_and_partition_grid
// CHECK: %[[COLOR:.+]] = util.switch index from [%c0, %c0, %c0, %c0] at %{{.+}} else %c-1
// CHECK: %[[KEY:.+]] = util.switch index from [%c0, %c2, %c1, %c3] at %{{.+}} else %c-1
// CHECK: %[[IS_ROOT:.+]] = arith.cmpi eq, %[[KEY]], %c0
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @collective_reduce_replica_and_partition_grid(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %out = "stablehlo.collective_reduce"(%input) ({
      ^bb0(%x: tensor<f32>, %y: tensor<f32>):
        %sum = stablehlo.add %x, %y : tensor<f32>
        stablehlo.return %sum : tensor<f32>
      }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>}
        : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
  }
}

// -----

// Global device ids are flattened ranks already: [[0, 3], [1, 2]] keeps that
// order, so ranks 0 and 1 are the roots.
// CHECK-LABEL: @collective_reduce_global_device_ids
// CHECK: %[[COLOR:.+]] = util.switch index from [%c0, %c1, %c1, %c0] at %{{.+}} else %c-1
// CHECK: %[[KEY:.+]] = util.switch index from [%c0, %c0, %c1, %c1] at %{{.+}} else %c-1
// CHECK: %[[IS_ROOT:.+]] = arith.cmpi eq, %[[KEY]], %c0
module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @collective_reduce_global_device_ids(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %out = "stablehlo.collective_reduce"(%input) ({
      ^bb0(%x: tensor<f32>, %y: tensor<f32>):
        %sum = stablehlo.add %x, %y : tensor<f32>
        stablehlo.return %sum : tensor<f32>
      }) {replica_groups = dense<[[0, 3], [1, 2]]> : tensor<2x2xi64>,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          use_global_device_ids}
        : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
  }
}

// -----

// XOR transport boundary: 255 participants, i1 values.
module attributes {mhlo.num_replicas = 1 : i32, mhlo.num_partitions = 255 : i32} {
  // CHECK-LABEL: @all_reduce_xor_i1_255
  func.func @all_reduce_xor_i1_255(%input: tensor<i1>) -> tensor<i1> {
    // CHECK: flow.collective.all_reduce sum, ui8,
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i1>, %y: tensor<i1>):
        %v = stablehlo.xor %x, %y : tensor<i1>
        stablehlo.return %v : tensor<i1>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0]]> : tensor<1x1xi64>}
      : (tensor<i1>) -> tensor<i1>
    return %out : tensor<i1>
  }
}

// -----

// XOR transport boundary: 255 participants, i16 values.
module attributes {mhlo.num_replicas = 1 : i32, mhlo.num_partitions = 255 : i32} {
  // CHECK-LABEL: @all_reduce_xor_i16_255
  func.func @all_reduce_xor_i16_255(%input: tensor<i16>) -> tensor<i16> {
    // CHECK: flow.collective.all_reduce sum, ui8,
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i16>, %y: tensor<i16>):
        %v = stablehlo.xor %x, %y : tensor<i16>
        stablehlo.return %v : tensor<i16>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0]]> : tensor<1x1xi64>}
      : (tensor<i16>) -> tensor<i16>
    return %out : tensor<i16>
  }
}

// -----

// XOR transport boundary: 256 participants, i1 values.
module attributes {mhlo.num_replicas = 1 : i32, mhlo.num_partitions = 256 : i32} {
  // CHECK-LABEL: @all_reduce_xor_i1_256
  func.func @all_reduce_xor_i1_256(%input: tensor<i1>) -> tensor<i1> {
    // CHECK: flow.collective.all_reduce sum, ui32,
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i1>, %y: tensor<i1>):
        %v = stablehlo.xor %x, %y : tensor<i1>
        stablehlo.return %v : tensor<i1>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0]]> : tensor<1x1xi64>}
      : (tensor<i1>) -> tensor<i1>
    return %out : tensor<i1>
  }
}

// -----

// XOR transport boundary: 256 participants, i16 values.
module attributes {mhlo.num_replicas = 1 : i32, mhlo.num_partitions = 256 : i32} {
  // CHECK-LABEL: @all_reduce_xor_i16_256
  func.func @all_reduce_xor_i16_256(%input: tensor<i16>) -> tensor<i16> {
    // CHECK: flow.collective.all_reduce sum, ui32,
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i16>, %y: tensor<i16>):
        %v = stablehlo.xor %x, %y : tensor<i16>
        stablehlo.return %v : tensor<i16>
    }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0]]> : tensor<1x1xi64>}
      : (tensor<i16>) -> tensor<i16>
    return %out : tensor<i16>
  }
}

// -----

// XOR transport boundary: unknown participants, i1 values.
module attributes {} {
  // CHECK-LABEL: @all_reduce_xor_i1_unknown
  func.func @all_reduce_xor_i1_unknown(%input: tensor<i1>) -> tensor<i1> {
    // CHECK: flow.collective.all_reduce sum, ui32,
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i1>, %y: tensor<i1>):
        %v = stablehlo.xor %x, %y : tensor<i1>
        stablehlo.return %v : tensor<i1>
    }) { replica_groups = dense<> : tensor<0x0xi64>}
      : (tensor<i1>) -> tensor<i1>
    return %out : tensor<i1>
  }
}

// -----

// XOR transport boundary: unknown participants, i16 values.
module attributes {} {
  // CHECK-LABEL: @all_reduce_xor_i16_unknown
  func.func @all_reduce_xor_i16_unknown(%input: tensor<i16>) -> tensor<i16> {
    // CHECK: flow.collective.all_reduce sum, ui32,
    %out = "stablehlo.all_reduce"(%input) ({
      ^bb0(%x: tensor<i16>, %y: tensor<i16>):
        %v = stablehlo.xor %x, %y : tensor<i16>
        stablehlo.return %v : tensor<i16>
    }) { replica_groups = dense<> : tensor<0x0xi64>}
      : (tensor<i16>) -> tensor<i16>
    return %out : tensor<i16>
  }
}

// -----

// A binary operation present in the reducer is not enough: it must be returned.
// CHECK-LABEL: @all_reduce_unused_add_returns_argument
func.func @all_reduce_unused_add_returns_argument(%input: tensor<2xf32>) -> tensor<2xf32> {
  // CHECK-NOT: flow.collective.all_reduce
  // CHECK: flow.collective.all_gather
  // CHECK: scf.for
  %out = "stablehlo.all_reduce"(%input) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %unused = stablehlo.add %x, %y : tensor<f32>
      stablehlo.return %y : tensor<f32>
  }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}
    : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// -----

// The target's dynamic gathered extent follows the operand and group size.
// CHECK-LABEL: func.func @all_gather_dynamic_second_dimension(
// CHECK-SAME: %[[INPUT:[a-zA-Z0-9_]+]]: tensor<3x?xf32>
// CHECK: %[[TRANSPOSE:.+]] = linalg.generic {{.*}} ins(%[[INPUT]]
// CHECK: %[[EXTENT:.+]] = tensor.dim %[[TRANSPOSE]], %c0
// CHECK: %[[COUNT:.+]] = flow.channel.count
// CHECK: %[[GATHERED:.+]] = arith.muli %[[EXTENT]], %[[COUNT]]
// CHECK: %[[TARGET:.+]] = tensor.empty(%[[GATHERED]]) : tensor<?x3xf32>
// CHECK: flow.collective.all_gather f32, %[[TARGET]], %[[TRANSPOSE]]
func.func @all_gather_dynamic_second_dimension(%input: tensor<3x?xf32>) -> tensor<3x?xf32> {
  %out = "stablehlo.all_gather"(%input) {
    all_gather_dim = 1 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<3x?xf32>) -> tensor<3x?xf32>
  return %out : tensor<3x?xf32>
}

// -----

// A dynamic split/concat must retain its runtime quotient and product.
// CHECK-LABEL: func.func @all_to_all_dynamic_split_concat(
// CHECK: flow.collective.all_to_all
// CHECK: arith.divui
// CHECK: tensor.reshape
// CHECK: linalg.generic
// CHECK: arith.muli
// CHECK: tensor.reshape
func.func @all_to_all_dynamic_split_concat(%input: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %out = "stablehlo.all_to_all"(%input) {
    split_dimension = 0 : i64, concat_dimension = 1 : i64,
    split_count = 2 : i64,
    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
  } : (tensor<?x?xf32>) -> tensor<?x?xf32>
  return %out : tensor<?x?xf32>
}
