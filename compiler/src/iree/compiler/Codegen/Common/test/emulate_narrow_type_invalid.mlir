// RUN: iree-opt --split-input-file --verify-diagnostics --iree-codegen-emulate-narrow-type %s

// An out-of-range dim of a reinterpret_cast is left for emulation to reject.
// expected-error @+1 {{failed to emulate bit width}}
module {
  func.func @dim_of_reinterpret_cast_i4_out_of_range(%arg0: memref<?xi4>) -> index {
    %c3 = arith.constant 3 : index
    %cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8], strides: [1] : memref<?xi4> to memref<8xi4>
    // expected-error @+1 {{failed to legalize operation 'memref.dim'}}
    %dim = memref.dim %cast, %c3 : memref<8xi4>
    return %dim : index
  }
}

// -----

// Rank-defining view metadata must be flattened before changing buffer rank.
module {
  func.func @rank_zero_reinterpret_requires_flattening(%offset: index) -> i4 {
    %buffer = memref.alloca() : memref<i4>
    // expected-error @+1 {{requires flattening rank-defining packed views before rank-zero storage emulation}}
    %view = memref.reinterpret_cast %buffer to offset: [%offset], sizes: [], strides: [] : memref<i4> to memref<i4, strided<[], offset: ?>>
    %value = memref.load %view[] : memref<i4, strided<[], offset: ?>>
    return %value : i4
  }
}
