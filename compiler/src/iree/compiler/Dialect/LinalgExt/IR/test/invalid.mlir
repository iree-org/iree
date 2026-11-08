// RUN: iree-opt --split-input-file --verify-diagnostics %s

func.func @sort_invalid_dimension(%arg0: tensor<128xi32>) -> tensor<128xi32> {
  %empty = tensor.empty() : tensor<128xi32>
  // expected-error @+1 {{dimension must be within (0, 1]}}
  %0 = iree_linalg_ext.sort dimension(1)
    ins(%arg0 : tensor<128xi32>)
    outs(%empty : tensor<128xi32>) {
  ^bb0(%arg1: i32, %arg2: i32):
    %1 = arith.cmpi sgt, %arg1, %arg2 : i32
    iree_linalg_ext.yield %1 : i1
  } -> tensor<128xi32>
  return %0 : tensor<128xi32>
}

// -----

func.func @sort_mismatch_rank(%arg0: tensor<?x?xi32>, %arg1: tensor<?xf32>)
    -> (tensor<?x?xi32>, tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?xi32>
  %d1 = tensor.dim %arg0, %c0 : tensor<?x?xi32>
  %d2 = tensor.dim %arg1, %c0 : tensor<?xf32>
  %empty0 = tensor.empty(%d0, %d1) : tensor<?x?xi32>
  %empty1 = tensor.empty(%d2) : tensor<?xf32>
  // expected-error @+1 {{expected operand 1 to be rank 2, same as other operands}}
  %0:2 = iree_linalg_ext.sort dimension(0)
      ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?xf32>)
      outs(%empty0, %empty1 : tensor<?x?xi32>, tensor<?xf32>) {
      ^bb0(%arg2: i32, %arg3: i32, %arg4 : f32, %arg5 : f32):
        %1 = arith.cmpf ogt, %arg4, %arg5 : f32
        iree_linalg_ext.yield %1 : i1
      } -> tensor<?x?xi32>, tensor<?xf32>
  return %0#0, %0#1 : tensor<?x?xi32>, tensor<?xf32>
}

// -----

func.func @sort_mismatch_shape(%arg0: tensor<5x41xi32>, %arg1: tensor<5x42xf32>)
    -> (tensor<5x41xi32>, tensor<5x42xf32>) {
  %empty0 = tensor.empty() : tensor<5x41xi32>
  %empty1 = tensor.empty() : tensor<5x42xf32>
  // expected-error @+1 {{expected operand 1 to have same shape as other operands}}
  %0:2 = iree_linalg_ext.sort dimension(1)
      ins(%arg0, %arg1 : tensor<5x41xi32>, tensor<5x42xf32>)
      outs(%empty0, %empty1 : tensor<5x41xi32>, tensor<5x42xf32>) {
      ^bb0(%arg2: i32, %arg3: i32, %arg4 : f32, %arg5 : f32):
        %1 = arith.cmpf ogt, %arg4, %arg5 : f32
        iree_linalg_ext.yield %1 : i1
      } -> tensor<5x41xi32>, tensor<5x42xf32>
  return %0#0, %0#1 : tensor<5x41xi32>, tensor<5x42xf32>
}

// -----

func.func @scatter_extra_outputs(
    %update : tensor<?x?xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?x?xf32>) {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected the number of tensor results (2) to be equal to the number of output tensors (1)}}
  %0, %1 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
      ins(%update, %indices : tensor<?x?xf32>, tensor<?x1xi32>)
      outs(%original : tensor<?x?xf32>) {
      ^bb0(%arg1: f32, %arg2: f32):
        %1 = arith.addf %arg1, %arg2 : f32
        iree_linalg_ext.yield %1 : f32
      } -> tensor<?x?xf32>, tensor<?x?xf32>
  return %0, %1 : tensor<?x?xf32>, tensor<?x?xf32>
}

// -----

func.func @scatter_empty_dim_map(
    %update : tensor<?x?xf32>, %indices : tensor<?x2xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op dimension map must have at least one element}}
  %0 = iree_linalg_ext.scatter dimension_map = [] unique_indices(true)
      ins(%update, %indices : tensor<?x?xf32>, tensor<?x2xi32>)
      outs(%original : tensor<?x?xf32>) {
      ^bb0(%arg1: f32, %arg2: f32):
        %1 = arith.addf %arg1, %arg2 : f32
        iree_linalg_ext.yield %1 : f32
      } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_duplicate_dim_map_entries(
    %update : tensor<?x?xf32>, %indices : tensor<?x2xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op dimension map is invalid.}}
  // expected-note @below {{element (1) at index#1 is a duplicate}}
  %0 = iree_linalg_ext.scatter dimension_map = [1, 1] unique_indices(true)
      ins(%update, %indices : tensor<?x?xf32>, tensor<?x2xi32>)
      outs(%original : tensor<?x?xf32>) {
      ^bb0(%arg1: f32, %arg2: f32):
        %1 = arith.addf %arg1, %arg2 : f32
        iree_linalg_ext.yield %1 : f32
      } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_invalid_dim_map_entries(
    %update : tensor<?x?xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op dimension map is invalid.}}
  // expected-note @below {{element (2) at index#0 is out of bounds}}
  %0 = iree_linalg_ext.scatter dimension_map = [2] unique_indices(true)
      ins(%update, %indices : tensor<?x?xf32>, tensor<?x1xi32>)
      outs(%original : tensor<?x?xf32>) {
      ^bb0(%arg1: f32, %arg2: f32):
        %1 = arith.addf %arg1, %arg2 : f32
        iree_linalg_ext.yield %1 : f32
      } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_invalid_dim_map_entries(
    %update : tensor<?x?xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op dimension map is invalid.}}
  // expected-note @below {{element (1) at index#0 is out of bounds}}
  %0 = iree_linalg_ext.scatter dimension_map = [1] unique_indices(true)
      ins(%update, %indices : tensor<?x?xf32>, tensor<?x1xi32>)
      outs(%original : tensor<?x?xf32>) {
      ^bb0(%arg1: f32, %arg2: f32):
        %1 = arith.addf %arg1, %arg2 : f32
        iree_linalg_ext.yield %1 : f32
      } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_output_type_mismatch(
    %update : tensor<?x?xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<4x?xf32> {
  // expected-error @+1 {{expected type of operand #2 ('tensor<?x?xf32>') to match type of corresponding result ('tensor<4x?xf32>')}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
      ins(%update, %indices : tensor<?x?xf32>, tensor<?x1xi32>)
      outs(%original : tensor<?x?xf32>) {
      ^bb0(%arg1: f32, %arg2: f32):
        %1 = arith.addf %arg1, %arg2 : f32
        iree_linalg_ext.yield %1 : f32
      } -> tensor<4x?xf32>
  return %0 : tensor<4x?xf32>
}

// -----

func.func @scatter_dim_mismatch(
    %update : tensor<47x?xf32>, %indices : tensor<48x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op mismatch in shape of indices and update value at dim#0}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<47x?xf32>, tensor<48x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_dim_mismatch(
    %update : tensor<48x9x?xf32>, %indices : tensor<48x10x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op mismatch in shape of indices and update value at dim#1}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<48x9x?xf32>, tensor<48x10x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_dim_mismatch(
    %update : tensor<64x?xf32>, %indices : tensor<48x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @+1 {{mismatch in shape of indices and update value at dim#0}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<64x?xf32>, tensor<48x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_mask_wrong_element_type(
    %update : tensor<4xf32>, %indices : tensor<4x1xi32>,
    %mask : tensor<4xi32>, %original : tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected mask to have i1 or storage-legalized i8 element type}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices, %mask : tensor<4xf32>, tensor<4x1xi32>, tensor<4xi32>)
    outs(%original : tensor<8xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      iree_linalg_ext.yield %arg1 : f32
    } -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

func.func @scatter_mask_wrong_shape(
    %update : tensor<4xf32>, %indices : tensor<4x1xi32>,
    %mask : tensor<5xi1>, %original : tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op mask shape must match batch dimensions at dim#0}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices, %mask : tensor<4xf32>, tensor<4x1xi32>, tensor<5xi1>)
    outs(%original : tensor<8xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      iree_linalg_ext.yield %arg1 : f32
    } -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

func.func @scatter_dim_mismatch(
    %update : tensor<48x?x2x11xf32>, %indices : tensor<48x?x1xi32>,
    %original : tensor<2x?x10xf32>) -> tensor<2x?x10xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op shape of update value dim#3 must match original value at dim#2}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<48x?x2x11xf32>, tensor<48x?x1xi32>)
    outs(%original : tensor<2x?x10xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<2x?x10xf32>
  return %0 : tensor<2x?x10xf32>
}

// -----

func.func @scatter_rank_mismatch(
    %update : tensor<?x?x?x?xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected indices to be equal to batch rank or batch rank + 1}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?x?x?xf32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @group_matmul_invalid_dimensions(
    %input: tensor<4x8xf32>, %weights: tensor<2x7x3xf32>,
    %offsets: tensor<2xi64>, %output: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{input's N dimension must match expert_weights' N}}
  %result = iree_linalg_ext.group_matmul ins(
      %input, %weights, %offsets, %c0 : tensor<4x8xf32>, tensor<2x7x3xf32>,
      tensor<2xi64>, index) outs(%output : tensor<4x3xf32>)
      -> tensor<4x3xf32>
  return %result : tensor<4x3xf32>
}

// -----

func.func @group_matmul_invalid_expert_count(
    %input: tensor<4x8xf32>, %weights: tensor<2x8x3xf32>,
    %offsets: tensor<3xi64>, %output: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{expert_offsets' E dimension must match expert_weights' E}}
  %result = iree_linalg_ext.group_matmul ins(
      %input, %weights, %offsets, %c0 : tensor<4x8xf32>, tensor<2x8x3xf32>,
      tensor<3xi64>, index) outs(%output : tensor<4x3xf32>)
      -> tensor<4x3xf32>
  return %result : tensor<4x3xf32>
}

// -----

func.func @group_mmt4d_invalid_dimensions(
    %input: tensor<2x3x4x5xf32>, %weights: tensor<2x6x3x7x4xf32>,
    %offsets: tensor<2xi64>, %output: tensor<2x6x4x7xf32>)
    -> tensor<2x6x4x7xf32> {
  %c0 = arith.constant 0 : index
  %row_stride_dim = arith.constant 2 : index
  %row_stride = tensor.dim %input, %row_stride_dim : tensor<2x3x4x5xf32>
  // expected-error @+1 {{operand dimensions must match mmt4d}}
  %result = iree_linalg_ext.group_mmt4d ins(%input, %weights, %offsets, %c0, %row_stride : tensor<2x3x4x5xf32>,
      tensor<2x6x3x7x4xf32>, tensor<2xi64>, index, index)
      outs(%output : tensor<2x6x4x7xf32>) -> tensor<2x6x4x7xf32>
  return %result : tensor<2x6x4x7xf32>
}

// -----

func.func @group_mmt4d_invalid_expert_count(
    %input: tensor<2x3x4x5xf32>, %weights: tensor<2x6x3x7x5xf32>,
    %offsets: tensor<3xi64>, %output: tensor<2x6x4x7xf32>)
    -> tensor<2x6x4x7xf32> {
  %c0 = arith.constant 0 : index
  %row_stride_dim = arith.constant 2 : index
  %row_stride = tensor.dim %input, %row_stride_dim : tensor<2x3x4x5xf32>
  // expected-error @+1 {{expert_offsets' E dimension must match expert_weights' E}}
  %result = iree_linalg_ext.group_mmt4d ins(%input, %weights, %offsets, %c0, %row_stride : tensor<2x3x4x5xf32>,
      tensor<2x6x3x7x5xf32>, tensor<3xi64>, index, index)
      outs(%output : tensor<2x6x4x7xf32>) -> tensor<2x6x4x7xf32>
  return %result : tensor<2x6x4x7xf32>
}

// -----

func.func @group_matmul_invalid_element_types(
    %input: tensor<4x8xf32>, %weights: tensor<2x8x3xf16>,
    %offsets: tensor<2xi64>, %output: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{input, expert_weights, and output element types must match}}
  %result = iree_linalg_ext.group_matmul ins(
      %input, %weights, %offsets, %c0 : tensor<4x8xf32>, tensor<2x8x3xf16>,
      tensor<2xi64>, index) outs(%output : tensor<4x3xf32>)
      -> tensor<4x3xf32>
  return %result : tensor<4x3xf32>
}

// -----

func.func @group_mmt4d_invalid_element_types(
    %input: tensor<2x3x4x5xf32>, %weights: tensor<2x6x3x7x5xf16>,
    %offsets: tensor<2xi64>, %output: tensor<2x6x4x7xf32>)
    -> tensor<2x6x4x7xf32> {
  %c0 = arith.constant 0 : index
  %row_stride_dim = arith.constant 2 : index
  %row_stride = tensor.dim %input, %row_stride_dim : tensor<2x3x4x5xf32>
  // expected-error @+1 {{input, expert_weights, and output element types must match}}
  %result = iree_linalg_ext.group_mmt4d ins(%input, %weights, %offsets, %c0, %row_stride : tensor<2x3x4x5xf32>,
      tensor<2x6x3x7x5xf16>, tensor<2xi64>, index, index)
      outs(%output : tensor<2x6x4x7xf32>) -> tensor<2x6x4x7xf32>
  return %result : tensor<2x6x4x7xf32>
}

// -----

func.func @scatter_rank_mismatch(
    %update : tensor<?x?x?x?xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected indices to be equal to batch rank or batch rank + 1}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?x?x?xf32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_rank_mismatch(
    %update : tensor<?x?x?x?x?xf32>, %indices : tensor<?x?x1xi32>,
    %original : tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected indices to be equal to batch rank or batch rank + 1}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?x?x?x?xf32>, tensor<?x?x1xi32>)
    outs(%original : tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_dim_mismatch(
    %update : tensor<?x4xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x3xf32>) -> tensor<?x3xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op shape of update value dim#1 must match original value at dim#1}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x4xf32>, tensor<?x1xi32>)
    outs(%original : tensor<?x3xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x3xf32>
  return %0 : tensor<?x3xf32>
}

// -----

func.func @scatter_region_type_mismatch(
    %update : tensor<?x?xi32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi32>) -> tensor<?x?xi32> {
  // expected-error @+1 {{expected region to have scalar argument of integer or float types}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi32>) {
    ^bb0(%arg1: index, %arg2: index):
      %1 = arith.addi %arg1, %arg2 : index
      %2 = arith.index_cast %1 : index to i32
      iree_linalg_ext.yield %2 : i32
    } -> tensor<?x?xi32>
  return %0 : tensor<?x?xi32>
}

// -----

func.func @scatter_region_type_mismatch(
    %update : tensor<?x?xi32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi32>) -> tensor<?x?xi32> {
  // expected-error @+1 {{mismatch in argument 0 of region 'i64' and element type of update value 'i32'}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi32>) {
    ^bb0(%arg1: i64, %arg2: i32):
      %1 = arith.trunci %arg1 : i64 to i32
      %2 = arith.addi %1, %arg2 : i32
      iree_linalg_ext.yield %2 : i32
    } -> tensor<?x?xi32>
  return %0 : tensor<?x?xi32>
}

// -----

func.func @scatter_region_type_mismatch(
    %update : tensor<?x?xi32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi32>) -> tensor<?x?xi32> {
  // expected-error @+1 {{mismatch in argument 1 of region 'i64' and element type of original value 'i32'}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi32>) {
    ^bb0(%arg1: i32, %arg2: i64):
      %1 = arith.trunci %arg2 : i64 to i32
      %2 = arith.addi %1, %arg1 : i32
      iree_linalg_ext.yield %2 : i32
    } -> tensor<?x?xi32>
  return %0 : tensor<?x?xi32>
}

// -----

func.func @scatter_region_type_mismatch(
    %update : tensor<?x?xi32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi64>) -> tensor<?x?xi64> {
  // expected-error @+1 {{mismatch in region argument types 'i32' and 'i64'}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi64>) {
    ^bb0(%arg1: i32, %arg2: i64):
      %1 = arith.extsi %arg1 : i32 to i64
      %2 = arith.addi %1, %arg2 : i64
      iree_linalg_ext.yield %2 : i64
    } -> tensor<?x?xi64>
  return %0 : tensor<?x?xi64>
}

// -----

func.func @scatter_region_type_mismatch(
    %update : tensor<?x?xi64>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi64>) -> tensor<?x?xi64> {
  // expected-error @+1 {{expected region to have two arguments}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi64>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi64>) {
    ^bb0(%arg1: i64, %arg2: i64, %arg3 : i64):
      %1 = arith.addi %arg1, %arg2 : i64
      iree_linalg_ext.yield %1 : i64
    } -> tensor<?x?xi64>
  return %0 : tensor<?x?xi64>
}


// -----

func.func @scatter_yield_mismatch(
    %update : tensor<?x?xi64>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi64>) -> tensor<?x?xi64> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi64>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi64>) {
    ^bb0(%arg1: i64, %arg2: i64):
      %1 = arith.addi %arg1, %arg2 : i64
      %2 = arith.trunci %1 : i64 to i32
      // expected-error @+1 {{mismatch in type of yielded value 'i32' and argument of the region 'i64'}}
      iree_linalg_ext.yield %2 : i32
    } -> tensor<?x?xi64>
  return %0 : tensor<?x?xi64>
}

// -----

func.func @scatter_yield_mismatch(
    %update : tensor<?x?xi64>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?xi64>) -> tensor<?x?xi64> {
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x?xi64>, tensor<?x1xi32>)
    outs(%original : tensor<?x?xi64>) {
    ^bb0(%arg1: i64, %arg2: i64):
      %1 = arith.addi %arg1, %arg2 : i64
      %2 = arith.trunci %1 : i64 to i32
      // expected-error @+1 {{expected region to yield a single value}}
      iree_linalg_ext.yield %1, %2 : i64, i32
    } -> tensor<?x?xi64>
  return %0 : tensor<?x?xi64>
}

// -----

func.func @scatter_index_depth_too_large(
    %original: tensor<?x?xf32>, %indices: tensor<?x3xi32>,
    %update: tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected update to be at least the rank of non indexed original dims}}
  %0 = iree_linalg_ext.scatter
    dimension_map = [0, 1, 2]
    unique_indices(true)
    ins(%update, %indices : tensor<?x?xf32>, tensor<?x3xi32>)
    outs(%original: tensor<?x?xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @scatter_index_depth_too_small(
    %update : tensor<?x1xf32>, %indices : tensor<?x1xi32>,
    %original : tensor<?x?x1xf32>) -> tensor<?x?xf32> {
  // expected-error @below {{'iree_linalg_ext.scatter' op expected indices to be equal to batch rank or batch rank + 1}}
  %0 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true)
    ins(%update, %indices : tensor<?x1xf32>, tensor<?x1xi32>)
    outs(%original : tensor<?x?x1xf32>) {
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.addf %arg1, %arg2 : f32
      iree_linalg_ext.yield %1 : f32
    } -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

func.func @gather_output_too_large(
    %source : tensor<10xf32>, %idx : tensor<1xi32>,
    %output : tensor<2xf32>) -> tensor<2xf32> {
  // expected-error @below {{'iree_linalg_ext.gather' op mismatch in shape of indices and output value at dim#0}}
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx : tensor<10xf32>, tensor<1xi32>)
    outs(%output : tensor<2xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

func.func @gather_mismatch_output_and_source(
    %source : tensor<10x10xf32>, %idx : tensor<2xi32>,
    %output : tensor<1xf32>) -> tensor<1xf32> {
  // expected-error @below {{'iree_linalg_ext.gather' op shape of output value dim#0 must match source value at dim#1}}
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx : tensor<10x10xf32>, tensor<2xi32>)
    outs(%output : tensor<1xf32>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}

// -----

func.func @gather_indices_batch_rank_too_large(
    %source : tensor<10x10xf32>, %idx : tensor<1x2xi32>,
    %output : tensor<10xf32>) -> tensor<10xf32> {
  // expected-error @below {{'iree_linalg_ext.gather' op expected indices to be equal to batch rank or batch rank + 1}}
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx : tensor<10x10xf32>, tensor<1x2xi32>)
    outs(%output : tensor<10xf32>) -> tensor<10xf32>
  return %0 : tensor<10xf32>
}

// -----

func.func @gather_dim_map_mismatch(
    %source : tensor<2xf32>, %idx : tensor<1xi32>,
    %output : tensor<1xf32>) -> tensor<1xf32> {
  // expected-error @below {{'iree_linalg_ext.gather' op expected output to be at least the rank of non indexed source dims}}
  %0 = iree_linalg_ext.gather
    dimension_map = [0, 1]
    ins(%source, %idx : tensor<2xf32>, tensor<1xi32>)
    outs(%output : tensor<1xf32>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}

// -----

func.func @gather_mask_wrong_rank(
    %source : tensor<10x10xf32>, %idx : tensor<3x1xi32>,
    %mask : tensor<3x1xi1>, %output : tensor<3x10xf32>) -> tensor<3x10xf32> {
  // expected-error @below {{'iree_linalg_ext.gather' op expected mask rank to match batch rank}}
  %0 = iree_linalg_ext.gather
    dimension_map = [0]
    ins(%source, %idx, %mask : tensor<10x10xf32>, tensor<3x1xi32>, tensor<3x1xi1>)
    outs(%output : tensor<3x10xf32>) -> tensor<3x10xf32>
  return %0 : tensor<3x10xf32>
}

// -----

func.func @map_store_mixed_element_types(
    %input: memref<4xf16>, %output: memref<4xf32>
) {
  // expected-error@+1 {{expected input and output element types to match}}
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : memref<4xf16> into memref<4xf32>
  return
}

// -----

func.func @map_store_wrong_num_arguments(
    %input: memref<4xf32>, %output: memref<4xf32>
) {
  // expected-error@+1 {{expected number of block arguments to be equal to the input rank}}
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index, %idx1: index):
      %mask = arith.constant true
      iree_linalg_ext.yield %idx0, %mask : index, i1
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_store_wrong_argument_types(
    %input: memref<4xf32>, %output: memref<4xf32>
) {
  // expected-error@+1 {{expected block arguments to be index types}}
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: i64):
      %mask = arith.constant true
      %idx_cast = arith.index_cast %idx0 : i64 to index
      iree_linalg_ext.yield %idx_cast, %mask : index, i1
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_store_wrong_yielded_types(
    %input: memref<4xf32>, %output: memref<4xf32>
) {
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant true
      %idx_cast = arith.index_cast %idx0 : index to i64
      // expected-error@+1 {{expected yielded indices to be index types}}
      iree_linalg_ext.yield %idx_cast, %mask : i64, i1
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_store_wrong_mask_type(
    %input: memref<4xf32>, %output: memref<4xf32>
) {
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      %mask = arith.constant 1 : i32
      // expected-error@+1 {{expected yielded mask to be i1 type}}
      iree_linalg_ext.yield %idx0, %mask : index, i32
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

// This test uses generic format, because the custom parser would otherwise
// insert a terminator due to the SingleBlockImplicitTerminator trait.
func.func @map_store_no_terminator(
    %input: memref<4xf32>, %output: memref<4xf32>
){
  "iree_linalg_ext.map_store"(%input, %output) ({
  ^bb0(%idx0: index):
    // expected-error@+1 {{block with no terminator}}
    %0 = "arith.constant"() <{value = true}> : () -> i1
  }) : (memref<4xf32>, memref<4xf32>) -> ()
  return
}

// -----

func.func @map_store_wrong_num_yielded_values(
    %input: memref<4xf32>, %output: memref<4xf32>
) {
  iree_linalg_ext.map_store %input into %output {
    ^bb0(%idx0: index):
      // expected-error@+1 {{expected transformation_region to yield a value for each output dimension and a mask}}
      iree_linalg_ext.yield %idx0 : index
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_store_0D(
    %input: vector<f32>, %output: memref<4xf32>
) {
  // expected-error@+1 {{expected input type to have non-zero rank}}
  iree_linalg_ext.map_store %input into %output {
    ^bb0():
      %mask = arith.constant true
      %zero = arith.constant 0 : index
      iree_linalg_ext.yield %zero, %mask : index, i1
  } : vector<f32> into memref<4xf32>
  return
}

// -----

func.func @arg_compare_invalid_dim(
    %input_val: tensor<2x10xf32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<2xi32>) -> (tensor<2xf32>, tensor<2xi32>) {
  // expected-error@+1 {{reduction dimension exceeds or equals input rank. got dimension: 2, but input rank is: 2}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(2)
    ins(%input_val : tensor<2x10xf32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

func.func @arg_compare_invalid_type_mismatch(
    %input_val: tensor<2x10xf32>,
    %out_val: tensor<2xf16>,
    %out_idx: tensor<2xi32>) -> (tensor<2xf16>, tensor<2xi32>) {
  // expected-error@+1 {{input and output value element types must match. Input type: 'f32', output value type: 'f16'}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val : tensor<2x10xf32>)
    outs(%out_val, %out_idx : tensor<2xf16>, tensor<2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf16>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf16>, tensor<2xi32>
}

// -----

func.func @arg_compare_invalid_output_shape_mismatch(
    %input_val: tensor<2x10xf32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<10xi32>) -> (tensor<2xf32>, tensor<10xi32>) {
  // expected-error@+1 {{output indices/values shape must match. Output value shape: [2], output index shape: [10]}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val : tensor<2x10xf32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<10xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<10xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<10xi32>
}

// -----

func.func @arg_compare_invalid_output_shape_wrong_reduction(
    %input_val: tensor<2x10xf32>,
    %out_val: tensor<1xf32>,
    %out_idx: tensor<1xi32>) -> (tensor<1xf32>, tensor<1xi32>) {
  // expected-error@+1 {{output shape must match input shape with reduction dimension removed. Expected: [2], but got: [1]}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val : tensor<2x10xf32>)
    outs(%out_val, %out_idx : tensor<1xf32>, tensor<1xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<1xf32>, tensor<1xi32>
  return %0#0, %0#1 : tensor<1xf32>, tensor<1xi32>
}

// -----

func.func @arg_compare_invalid_output_same_as_input(
    %input_val: tensor<2x10xf32>,
    %out_val: tensor<2x10xf32>,
    %out_idx: tensor<2x10xi32>) -> (tensor<2x10xf32>, tensor<2x10xi32>) {
  // expected-error@+1 {{output shape must match input shape with reduction dimension removed. Expected: [2], but got: [2, 10]}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val : tensor<2x10xf32>)
    outs(%out_val, %out_idx : tensor<2x10xf32>, tensor<2x10xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2x10xf32>, tensor<2x10xi32>
  return %0#0, %0#1 : tensor<2x10xf32>, tensor<2x10xi32>
}

// -----

func.func @arg_compare_missing_region_yield(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>,
    %outi : tensor<2xindex>
) -> (tensor<2xf32>, tensor<2xindex>) {
  // expected-error@+1 {{region block should have 2 arguments, but got 0}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>) {} -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// -----

func.func @arg_compare_invalid_region_argument_type(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>,
    %outi : tensor<2xindex>
) -> (tensor<2xf32>, tensor<2xindex>) {
  // expected-error@+1 {{comparator arguments must match input value element type. Expected: 'f32', but got: 'f32' and 'i32'}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>) {
    ^bb0(%a: f32, %b: i32):
      %cmp = arith.cmpf ogt, %a, %a : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// -----

func.func @arg_compare_missing_yield_operand(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>, %outi : tensor<2xindex>
) -> (tensor<2xf32>, tensor<2xindex>) {
  // expected-error@+1 {{expected linalg_ext.yield to return 1 operand, but got 0}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// -----

func.func @arg_compare_yield_two_operands(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>,
    %outi : tensor<2xindex>
) -> (tensor<2xf32>, tensor<2xindex>) {
  // expected-error@+1 {{expected linalg_ext.yield to return 1 operand, but got 2}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      %unused = arith.constant 0 : i1
      iree_linalg_ext.yield %cmp, %unused : i1, i1
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// -----

func.func @arg_compare_invalid_region_terminator(
    %input : tensor<2x6xf32>,
    %outv : tensor<2xf32>,
    %outi : tensor<2xindex>
) -> (tensor<2xf32>, tensor<2xindex>) {
  // expected-error@+1 {{region block must end with a linalg_ext.yield i1, but got: 'f32'}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x6xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>) {
    ^bb0(%a: f32, %b: f32):
      %add = arith.addf %a, %b : f32
      iree_linalg_ext.yield %add : f32
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// -----

func.func @arg_compare_invalid_index_base_type(
    %input: tensor<2x10xf32>,
    %outv: tensor<2xf32>,
    %outi: tensor<2xindex>,
    %bad_index_base: i32
) -> (tensor<2xf32>, tensor<2xindex>) {
  // expected-error@+1 {{operand #3 must be index, but got 'i32'}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input : tensor<2x10xf32>)
    outs(%outv, %outi : tensor<2xf32>, tensor<2xindex>)
    index_base(%bad_index_base : i32) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xindex>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xindex>
}

// -----

func.func @arg_compare_explicit_index_shape_mismatch(
    %input_val: tensor<2x10xf32>,
    %input_idx: tensor<2x8xi32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<2xi32>
) -> (tensor<2xf32>, tensor<2xi32>) {
  // expected-error@+1 {{explicit-index mode: value and index inputs must have the same shape. Value shape: [2, 10], index shape: [2, 8]}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val, %input_idx : tensor<2x10xf32>, tensor<2x8xi32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

func.func @arg_compare_explicit_index_non_integer(
    %input_val: tensor<2x10xf32>,
    %input_idx: tensor<2x10xf32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<2xi32>
) -> (tensor<2xf32>, tensor<2xi32>) {
  // expected-error@+1 {{explicit-index mode: index input must have integer or index element type, but got 'f32'}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val, %input_idx : tensor<2x10xf32>, tensor<2x10xf32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<2xi32>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

func.func @arg_compare_explicit_index_element_type_mismatch(
    %input_val: tensor<2x10xf32>,
    %input_idx: tensor<2x10xi32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<2xi64>
) -> (tensor<2xf32>, tensor<2xi64>) {
  // expected-error@+1 {{explicit-index mode: input and output index element types must match. Input index type: 'i32', output index type: 'i64'}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val, %input_idx : tensor<2x10xf32>, tensor<2x10xi32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<2xi64>) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi64>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi64>
}

// -----

func.func @arg_compare_explicit_index_wrong_comparator_args_count(
    %input_val: tensor<2x10xf32>,
    %input_idx: tensor<2x10xi32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<2xi32>
) -> (tensor<2xf32>, tensor<2xi32>) {
  // expected-error@+1 {{region block should have 2 arguments, but got 3}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val, %input_idx : tensor<2x10xf32>, tensor<2x10xi32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<2xi32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

func.func @arg_compare_invalid_explicit_index_with_base(
    %input_val: tensor<2x4xf32>,
    %input_idx: tensor<2x4xi32>,
    %out_val: tensor<2xf32>,
    %out_idx: tensor<2xi32>,
    %base: index
) -> (tensor<2xf32>, tensor<2xi32>) {
  // expected-error@+1 {{index_base must not be used with explicit indices}}
  %0:2 = iree_linalg_ext.arg_compare
    dimension(1)
    ins(%input_val, %input_idx : tensor<2x4xf32>, tensor<2x4xi32>)
    outs(%out_val, %out_idx : tensor<2xf32>, tensor<2xi32>)
    index_base(%base : index) {
    ^bb0(%a: f32, %b: f32):
      %cmp = arith.cmpf ogt, %a, %b : f32
      iree_linalg_ext.yield %cmp : i1
  } -> tensor<2xf32>, tensor<2xi32>
  return %0#0, %0#1 : tensor<2xf32>, tensor<2xi32>
}

// -----

func.func @topk_invalid(%input_values: tensor<2x10xi32>, %input_indices: tensor<2x10xi32>, %out_values : tensor<2x3xf32>, %out_indices: tensor<2x3xi32>) -> (tensor<2x3xf32>, tensor<2x3xi32>) {
   // expected-error@+1 {{expected input/output value types to be identical}}
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : tensor<2x10xi32> , tensor<2x10xi32>)
        outs(%out_values, %out_indices : tensor<2x3xf32>, tensor<2x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<2x3xf32>, tensor<2x3xi32>
  return %0#0, %0#1 : tensor<2x3xf32>, tensor<2x3xi32>
}

// -----

func.func @topk_invalid(%input_values: tensor<2x10xf32>, %input_indices: tensor<2x10xf32>, %out_values : tensor<2x3xf32>, %out_indices: tensor<2x3xi32>) -> (tensor<2x3xf32>, tensor<2x3xi32>) {
   // expected-error@+1 {{expected input/output indices types to be int}}
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : tensor<2x10xf32> , tensor<2x10xf32>)
        outs(%out_values, %out_indices : tensor<2x3xf32>, tensor<2x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<2x3xf32>, tensor<2x3xi32>
  return %0#0, %0#1 : tensor<2x3xf32>, tensor<2x3xi32>
}

// -----

func.func @topk_invalid(%input_values: tensor<10x2x10xf32>, %input_indices: tensor<10x2x10xi32>, %out_values : tensor<2x3xf32>, %out_indices: tensor<2x3xi32>) -> (tensor<2x3xf32>, tensor<2x3xi32>) {
   // expected-error@+1 {{expected input/output to have the same rank}}
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : tensor<10x2x10xf32> , tensor<10x2x10xi32>)
        outs(%out_values, %out_indices : tensor<2x3xf32>, tensor<2x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<2x3xf32>, tensor<2x3xi32>
  return %0#0, %0#1 : tensor<2x3xf32>, tensor<2x3xi32>
}

// -----

func.func @topk_invalid(%input_values: tensor<3x10xf32>, %input_indices: tensor<2x10xi32>, %out_values : tensor<2x3xf32>, %out_indices: tensor<2x3xi32>) -> (tensor<2x3xf32>, tensor<2x3xi32>) {
   // expected-error@+1 {{input indices/values shape must match}}
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : tensor<3x10xf32> , tensor<2x10xi32>)
        outs(%out_values, %out_indices : tensor<2x3xf32>, tensor<2x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<2x3xf32>, tensor<2x3xi32>
  return %0#0, %0#1 : tensor<2x3xf32>, tensor<2x3xi32>
}

// -----

func.func @topk_invalid(%input_values: tensor<2x10xf32>, %input_indices: tensor<2x10xi32>, %out_values : tensor<3x3xf32>, %out_indices: tensor<2x3xi32>) -> (tensor<3x3xf32>, tensor<2x3xi32>) {
   // expected-error@+1 {{output indices/values shape must match}}
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices : tensor<2x10xf32> , tensor<2x10xi32>)
        outs(%out_values, %out_indices : tensor<3x3xf32>, tensor<2x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<3x3xf32>, tensor<2x3xi32>
  return %0#0, %0#1 : tensor<3x3xf32>, tensor<2x3xi32>
}

// -----

func.func @topk_invalid(%input_values: tensor<3x10xf32>, %input_indices: tensor<3x10xi32>, %out_values : tensor<2x3xf32>, %out_indices: tensor<2x3xi32>) -> (tensor<2x3xf32>, tensor<2x3xi32>) {
   // expected-error@+1 {{incompatible input/output shapes}}
  %0:2 = iree_linalg_ext.topk
        dimension(1)
        ins(%input_values, %input_indices  : tensor<3x10xf32> , tensor<3x10xi32>)
        outs(%out_values, %out_indices : tensor<2x3xf32>, tensor<2x3xi32>) {
        ^bb0(%arg0: f32, %arg1: f32):
          %0 = arith.cmpf ogt, %arg0, %arg1 : f32
          iree_linalg_ext.yield %0 : i1
        } -> tensor<2x3xf32>, tensor<2x3xi32>
  return %0#0, %0#1 : tensor<2x3xf32>, tensor<2x3xi32>
}

// -----

func.func @topk_v2_dimension_exceeds_rank(%arg0: tensor<128xf32>) -> tensor<128xf32> {
  %out = tensor.empty() : tensor<128xf32>
  // expected-error@+1 {{dimension exceeds rank}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<128xf32>)
      outs(%out : tensor<128xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<128xf32>
  return %0 : tensor<128xf32>
}

// -----

func.func @topk_v2_value_type_mismatch(%arg0: tensor<4x128xi32>) -> tensor<4x128xf32> {
  %out = tensor.empty() : tensor<4x128xf32>
  // expected-error@+1 {{expected input/output value types to be identical}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xi32>)
      outs(%out : tensor<4x128xf32>) {
      ^bb0(%lhs: i32, %rhs: i32):
        %cmp = arith.cmpi sgt, %lhs, %rhs : i32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>
  return %0 : tensor<4x128xf32>
}

// -----

func.func @topk_v2_rank_mismatch(%arg0: tensor<4x128xf32>) -> tensor<128xf32> {
  %out = tensor.empty() : tensor<128xf32>
  // expected-error@+1 {{expected input/output to have the same rank}}
  %0 = iree_linalg_ext.topk_v2 dimension(0)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out : tensor<128xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<128xf32>
  return %0 : tensor<128xf32>
}

// -----

func.func @topk_v2_input_indices_not_integer(
    %arg0: tensor<4x128xf32>, %arg1: tensor<4x128xf32>)
    -> (tensor<4x128xf32>, tensor<4x128xi32>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<4x128xi32>
  // expected-error@+1 {{expected input indices to be integer type}}
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0, %arg1 : tensor<4x128xf32>, tensor<4x128xf32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<4x128xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<4x128xi32>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<4x128xi32>
}

// -----

func.func @topk_v2_input_indices_shape_mismatch(
    %arg0: tensor<4x128xf32>, %arg1: tensor<8x128xi32>)
    -> (tensor<4x128xf32>, tensor<4x128xi32>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<4x128xi32>
  // expected-error@+1 {{input values/indices shape must match}}
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0, %arg1 : tensor<4x128xf32>, tensor<8x128xi32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<4x128xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<4x128xi32>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<4x128xi32>
}

// -----

func.func @topk_v2_indices_not_integer(%arg0: tensor<4x128xf32>) -> (tensor<4x128xf32>, tensor<4x128xf32>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<4x128xf32>
  // expected-error@+1 {{expected output indices to be integer type}}
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<4x128xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<4x128xf32>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<4x128xf32>
}

// -----

func.func @topk_v2_indices_shape_mismatch(%arg0: tensor<4x128xf32>) -> (tensor<4x128xf32>, tensor<8x128xi32>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<8x128xi32>
  // expected-error@+1 {{output values/indices shape must match}}
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<8x128xi32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<8x128xi32>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<8x128xi32>
}

// -----

func.func @topk_v2_non_sort_dim_mismatch(%arg0: tensor<4x128xf32>) -> tensor<8x128xf32> {
  %out = tensor.empty() : tensor<8x128xf32>
  // expected-error@+1 {{incompatible input/output shapes at dimension 0}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out : tensor<8x128xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<8x128xf32>
  return %0 : tensor<8x128xf32>
}

// -----

func.func @topk_v2_wrong_comparator_args(%arg0: tensor<4x128xf32>) -> tensor<4x128xf32> {
  %out = tensor.empty() : tensor<4x128xf32>
  // expected-error@+1 {{region block should have 2 arguments}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out : tensor<4x128xf32>) {
      ^bb0(%lhs: f32, %mid: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>
  return %0 : tensor<4x128xf32>
}

// -----

func.func @topk_v2_comparator_type_mismatch(%arg0: tensor<4x128xf32>) -> tensor<4x128xf32> {
  %out = tensor.empty() : tensor<4x128xf32>
  // expected-error@+1 {{region block types must match input value type}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out : tensor<4x128xf32>) {
      ^bb0(%lhs: i32, %rhs: i32):
        %cmp = arith.cmpi sgt, %lhs, %rhs : i32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>
  return %0 : tensor<4x128xf32>
}

// -----

func.func @topk_v2_comparator_not_i1(%arg0: tensor<4x128xf32>) -> tensor<4x128xf32> {
  %out = tensor.empty() : tensor<4x128xf32>
  // expected-error@+1 {{region block must end with a linalg_ext.yield i1}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x128xf32>)
      outs(%out : tensor<4x128xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        iree_linalg_ext.yield %lhs : f32
      } -> tensor<4x128xf32>
  return %0 : tensor<4x128xf32>
}

// -----

func.func @topk_v2_zero_k(%arg0: tensor<4x8xf32>) -> tensor<4x0xf32> {
  %out = tensor.empty() : tensor<4x0xf32>
  // expected-error@+1 {{output dimension must be positive}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x8xf32>)
      outs(%out : tensor<4x0xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x0xf32>
  return %0 : tensor<4x0xf32>
}

// -----

func.func @topk_v2_output_exceeds_input(%arg0: tensor<4x8xf32>) -> tensor<4x16xf32> {
  %out = tensor.empty() : tensor<4x16xf32>
  // expected-error@+1 {{output dimension must not exceed input}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0 : tensor<4x8xf32>)
      outs(%out : tensor<4x16xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

func.func @topk_v2_input_indices_without_output_indices(
    %arg0: tensor<4x128xf32>, %arg1: tensor<4x128xi32>) -> tensor<4x64xf32> {
  %out = tensor.empty() : tensor<4x64xf32>
  // expected-error@+1 {{input indices require output indices to carry provenance}}
  %0 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0, %arg1 : tensor<4x128xf32>, tensor<4x128xi32>)
      outs(%out : tensor<4x64xf32>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x64xf32>
  return %0 : tensor<4x64xf32>
}

// -----

func.func @topk_v2_indices_element_type_mismatch(
    %arg0: tensor<4x128xf32>, %arg1: tensor<4x128xi32>)
    -> (tensor<4x128xf32>, tensor<4x128xi64>) {
  %out_values = tensor.empty() : tensor<4x128xf32>
  %out_indices = tensor.empty() : tensor<4x128xi64>
  // expected-error@+1 {{expected input/output indices element types to be identical}}
  %0:2 = iree_linalg_ext.topk_v2 dimension(1)
      ins(%arg0, %arg1 : tensor<4x128xf32>, tensor<4x128xi32>)
      outs(%out_values, %out_indices : tensor<4x128xf32>, tensor<4x128xi64>) {
      ^bb0(%lhs: f32, %rhs: f32):
        %cmp = arith.cmpf oge, %lhs, %rhs : f32
        iree_linalg_ext.yield %cmp : i1
      } -> tensor<4x128xf32>, tensor<4x128xi64>
  return %0#0, %0#1 : tensor<4x128xf32>, tensor<4x128xi64>
}

// -----

func.func @exp_reduction_non_zero(%S: tensor<2x3xf32>) -> tensor<2xf32> {
  %M = tensor.empty() : tensor<2xf32>
  %out = tensor.empty() : tensor<2xf32>

  // expected-error@+1 {{operand index in exp_reduced_operands cannot be the 0th operand, it always contains the maximum value}}
  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)->(M,N)>,
      affine_map<(M,N)->(M)>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [0]
  } ins(%S: tensor<2x3xf32>)
    outs(%M, %out: tensor<2xf32>, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    linalg.yield %m, %add: f32, f32
  } -> tensor<2xf32>, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// -----

func.func @exp_reduction_index_check(%S: tensor<2x3xf32>) -> tensor<2xf32> {
  %M = tensor.empty() : tensor<2xf32>
  %out = tensor.empty() : tensor<2xf32>

  // expected-error@+1 {{operand index in exp_reduced_operands must index the outs operands (outs has 2 operands)}}
  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)->(M,N)>,
      affine_map<(M,N)->(M)>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [2]
  } ins(%S: tensor<2x3xf32>)
    outs(%M, %out: tensor<2xf32>, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    linalg.yield %m, %add: f32, f32
  } -> tensor<2xf32>, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// -----

func.func @exp_reduction_shaped_input(%S: f32) -> tensor<2xf32> {
  %M = tensor.empty() : tensor<2xf32>
  %out = tensor.empty() : tensor<2xf32>

  // expected-error@+1 {{operand #0 must be variadic of ranked tensor of any non-token type values, but got 'f32'}}
  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)->()>,
      affine_map<(M,N)->(M)>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [1]
  } ins(%S: f32)
    outs(%M, %out: tensor<2xf32>, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    iree_linalg_ext.yield %m, %add: f32, f32
  } -> tensor<2xf32>, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// -----

func.func @exp_reduction_shaped_init(%S: tensor<2x3xf32>, %M : f32) -> tensor<2xf32> {
  %out = tensor.empty() : tensor<2xf32>

  // expected-error@+1 {{operand #1 must be variadic of ranked tensor of any non-token type values, but got 'f32'}}
  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)->(M,N)>,
      affine_map<(M,N)->()>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [1]
  } ins(%S: tensor<2x3xf32>)
    outs(%M, %out: f32, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    iree_linalg_ext.yield %m, %add: f32, f32
  } -> f32, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// -----

func.func @exp_reduction_projected(%S: tensor<2x3xf32>) -> tensor<2xf32> {
  %M = tensor.empty() : tensor<2xf32>
  %out = tensor.empty() : tensor<2xf32>

  // expected-error@+1 {{all indexing maps must be projected permutations}}
  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)[s0]->(M,N)>,
      affine_map<(M,N)->(M)>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [1]
  } ins(%S: tensor<2x3xf32>)
    outs(%M, %out: tensor<2xf32>, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    iree_linalg_ext.yield %m, %add: f32, f32
  } -> tensor<2xf32>, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// -----

func.func @exp_reduction_index(%S: tensor<2x3xf32>, %M : tensor<2xf32>) -> tensor<2xf32> {
  %out = tensor.empty() : tensor<2xf32>

  // expected-error@+1 {{linalg.index is not supported in body}}
  %max, %sum = iree_linalg_ext.exp_reduction {
    indexing_maps = [
      affine_map<(M,N)->(M,N)>,
      affine_map<(M,N)->(M)>,
      affine_map<(M,N)->(M)>
    ],
    iterator_types = [
      #iree_linalg_ext.iterator_type<parallel>,
      #iree_linalg_ext.iterator_type<reduction>
    ],
    exp_reduced_operands = [1]
  } ins(%S: tensor<2x3xf32>)
    outs(%M, %out: tensor<2xf32>, tensor<2xf32>)
  {
  ^bb0(%s: f32, %m: f32, %o: f32):
    %add = arith.addf %s, %o: f32
    %v = linalg.index 0: index
    iree_linalg_ext.yield %m, %add: f32, f32
  } -> tensor<2xf32>, tensor<2xf32>
  return %sum : tensor<2xf32>
}

// -----

func.func @illegal_im2col_batch_pos_exceeds_output_rank(%arg0: tensor<2x3x4x5xf32>) -> tensor<2xf32> {
  %0 = tensor.empty() : tensor<2xf32>
  // expected-error @+1 {{expected batch_pos size (4) to not exceed output rank (1)}}
  %1 = iree_linalg_ext.im2col strides = [] dilations = [] kernel_size = []
           offsets = [0] output_sizes = [[2]]
           batch_pos = [0, 1, 2, 3] m_pos = [] k_pos = []
           input_k_perm = []
           output_perm = [0]
           ins(%arg0 : tensor<2x3x4x5xf32>)
           outs(%0 : tensor<2xf32>) -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// -----

func.func @illegal_im2col_strides(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected strides rank to be equal to the kernel rank}}
  %1 = iree_linalg_ext.im2col strides = [1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_dilations(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected dilations rank to be equal to the kernel rank}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_kernel_size(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected kernel rank to be equal to the m_pos rank}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_offsets_size_mismatch(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected offsets size (2) to match output rank (3)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_output_sizes_outer_mismatch(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected output_sizes outer size (2) to match output rank (3)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32, 3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_mk_boundary(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{M/K boundary not found: accumulated output_sizes inner dimensions must equal m_pos size at some output dim boundary}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32, 3], [3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_mk_inner_total(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected sum of K output_sizes inner dimensions (2) to equal m_pos.size() + k_pos.size() (3)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_input_rank(%arg0: tensor<1x2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected input rank to be the sum of batch, m, and k ranks}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<1x2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_output_rank(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x9x640xf32> {
  %0 = tensor.empty() : tensor<2x1024x9x640xf32>
  // expected-error @+1 {{expected offsets size (3) to match output rank (4)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2, 3]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x9x640xf32>) -> tensor<2x1024x9x640xf32>
  return %1 : tensor<2x1024x9x640xf32>
}

// -----

func.func @illegal_im2col_perm_num(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected input_k_perm size (2) to match the number of shared dimensions (m_pos + k_pos = 3)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_k_perm_value(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected input_k_perm to be a permutation of [0, 3)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [1, 2, 3]
           output_perm = [0, 1, 2]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_output_perm_value(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected output_perm to be a permutation}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [1, 2, 3]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_output_perm_rank(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected output_perm to have the same rank as the result}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2, 3]
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_pad_size_mismatch(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected input_pad_low and input_pad_high to have the same size}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           input_pad_low = [0, 1, 1] input_pad_high = [0, 1, 1, 0] pad_value(%cst : f32)
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// -----

func.func @illegal_im2col_pad_rank_mismatch(%arg0: tensor<2x34x34x640xf32>) -> tensor<2x1024x5760xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = tensor.empty() : tensor<2x1024x5760xf32>
  // expected-error @+1 {{expected input_pad_low size (2) to match input rank (4)}}
  %1 = iree_linalg_ext.im2col strides = [1, 1] dilations = [1, 1] kernel_size = [3, 3]
           offsets = [0, 0, 0] output_sizes = [[2], [32, 32], [3, 3, 640]]
           batch_pos = [0] m_pos = [1, 2] k_pos = [3]
           input_k_perm = [0, 1, 2]
           output_perm = [0, 1, 2]
           input_pad_low = [0, 1] input_pad_high = [0, 1] pad_value(%cst : f32)
           ins(%arg0 : tensor<2x34x34x640xf32>)
           outs(%0 : tensor<2x1024x5760xf32>) -> tensor<2x1024x5760xf32>
  return %1 : tensor<2x1024x5760xf32>
}

// Note: The verifier also checks that pad_value is present when
// input_pad_low/input_pad_high are specified, and vice versa. However, the
// custom parser always parses all three together (or none), so these error
// paths are unreachable from textual IR and cannot be tested here. They serve
// as defensive checks for programmatically constructed ops.

// -----

func.func @illegal_winograd_input_shape(%arg0: tensor<1x10x10x32xf32>) -> tensor<8x8x1x6x6x32xf32> {
  %0 = tensor.empty() : tensor<8x8x1x6x6x32xf32>
  // expected-error @+1 {{incompatible output shape}}
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<1x10x10x32xf32>) outs(%0 : tensor<8x8x1x6x6x32xf32>) -> tensor<8x8x1x6x6x32xf32>
  return %1 : tensor<8x8x1x6x6x32xf32>
}

// -----

func.func @illegal_winograd_input_rank(%arg0: tensor<1x10x10x32xf32>) -> tensor<8x8x1x6xf32> {
  %0 = tensor.empty() : tensor<8x8x1x6xf32>
  // expected-error @+1 {{expected output rank to be equal to input rank + 2}}
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<1x10x10x32xf32>) outs(%0 : tensor<8x8x1x6xf32>) -> tensor<8x8x1x6xf32>
  return %1 : tensor<8x8x1x6xf32>
}

// -----

func.func @illegal_winograd_output_shape(%arg0: tensor<8x8x1x2x2x32xf32>) -> tensor<1x8x8x32xf32> {
  %0 = tensor.empty() : tensor<1x8x8x32xf32>
  // expected-error @+1 {{incompatible output shape}}
  %1 = iree_linalg_ext.winograd.output_transform output_tile_size(6)
        kernel_size(3) image_dimensions([1, 2])
        ins(%arg0 : tensor<8x8x1x2x2x32xf32>) outs(%0 : tensor<1x8x8x32xf32>) -> tensor<1x8x8x32xf32>
  return %1 : tensor<1x8x8x32xf32>
}

// -----

func.func @illegal_winograd_input_shape_nchw(%arg0: tensor<1x32x10x10xf32>) -> tensor<8x8x1x32x6x6xf32> {
  %0 = tensor.empty() : tensor<8x8x1x32x6x6xf32>
  // expected-error @+1 {{incompatible output shape}}
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([2, 3])
    ins(%arg0 : tensor<1x32x10x10xf32>) outs(%0 : tensor<8x8x1x32x6x6xf32>) -> tensor<8x8x1x32x6x6xf32>
  return %1 : tensor<8x8x1x32x6x6xf32>
}

// -----

func.func @illegal_winograd_input_image_dimensions(%arg0: tensor<1x1280x10x10xf32>) -> tensor<8x8x1x2x2x1280xf32> {
  %0 = tensor.empty() : tensor<8x8x1x2x2x1280xf32>
  // expected-error @+1 {{expect image dimensions to be either [1, 2] or [2, 3]}}
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([0, 3])
    ins(%arg0 : tensor<1x1280x10x10xf32>) outs(%0 : tensor<8x8x1x2x2x1280xf32>) -> tensor<8x8x1x2x2x1280xf32>
  return %1 : tensor<8x8x1x2x2x1280xf32>
}

// -----

func.func @illegal_winograd_input_rank2_dims(%arg0: tensor<8x100xf32>) -> tensor<8x8xf32> {
  %0 = tensor.empty() : tensor<8x8xf32>
  // input tile size = output_tile_size(6) + kernel_size(3) - 1 = 8; dim 1 (100)
  // exceeds it, which must be rejected for a rank-2 input.
  // expected-error @+1 {{expected input dims not greater than input tile size if input is of rank 2}}
  %1 = iree_linalg_ext.winograd.input_transform output_tile_size(6) kernel_size(3) image_dimensions([1, 2])
    ins(%arg0 : tensor<8x100xf32>) outs(%0 : tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

func.func @illegal_winograd_output_image_dimensions(%arg0: tensor<8x8x1x2x2x32xf32>) -> tensor<1x32x12x12xf32> {
  %0 = tensor.empty() : tensor<1x32x12x12xf32>
  // expected-error @+1 {{expect image dimensions to be either [1, 2] or [2, 3]}}
  %1 = iree_linalg_ext.winograd.output_transform output_tile_size(6) kernel_size(3) image_dimensions([0, 3])
        ins(%arg0 : tensor<8x8x1x2x2x32xf32>) outs(%0 : tensor<1x32x12x12xf32>) -> tensor<1x32x12x12xf32>
  return %1 : tensor<1x32x12x12xf32>
}

// -----

func.func @illegal_winograd_filter_kernel_shape(%arg0: tensor<3x2x64x128xf32>) -> tensor<8x8x64x128xf32> {
  %0 = tensor.empty() : tensor<8x8x64x128xf32>
  // expected-error @+1 {{expect all kernel dimensions to have the kernel size}}
  %1 = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3) kernel_dimensions([0, 1])
    ins(%arg0 : tensor<3x2x64x128xf32>) outs(%0 : tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
  return %1 : tensor<8x8x64x128xf32>
}

// -----

func.func @illegal_winograd_filter_kernel_shape_fchw(%arg0: tensor<128x64x3x2xf32>) -> tensor<8x8x64x128xf32> {
  %0 = tensor.empty() : tensor<8x8x64x128xf32>
  // expected-error @+1 {{expect all kernel dimensions to have the kernel size}}
  %1 = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3) kernel_dimensions([2, 3])
    ins(%arg0 : tensor<128x64x3x2xf32>) outs(%0 : tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
  return %1 : tensor<8x8x64x128xf32>
}

// -----

func.func @illegal_winograd_filter_result_shape(%arg0: tensor<3x3x64x128xf32>) -> tensor<8x8x128x64xf32> {
  %0 = tensor.empty() : tensor<8x8x128x64xf32>
  // expected-error @+1 {{incompatible output shape}}
  %1 = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3) kernel_dimensions([0, 1])
    ins(%arg0 : tensor<3x3x64x128xf32>) outs(%0 : tensor<8x8x128x64xf32>) -> tensor<8x8x128x64xf32>
  return %1 : tensor<8x8x128x64xf32>
}

// -----

func.func @illegal_winograd_filter_result_shape_fchw(%arg0: tensor<128x64x3x3xf32>) -> tensor<8x8x128x64xf32> {
  %0 = tensor.empty() : tensor<8x8x128x64xf32>
  // expected-error @+1 {{incompatible output shape}}
  %1 = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3) kernel_dimensions([2, 3])
    ins(%arg0 : tensor<128x64x3x3xf32>) outs(%0 : tensor<8x8x128x64xf32>) -> tensor<8x8x128x64xf32>
  return %1 : tensor<8x8x128x64xf32>
}

// -----

func.func @illegal_winograd_filter_kernel_dimensions(%arg0: tensor<3x3x64x128xf32>) -> tensor<8x8x64x128xf32> {
  %0 = tensor.empty() : tensor<8x8x64x128xf32>
  // expected-error @+1 {{expect kernel dimensions to be either [0, 1] or [2, 3]}}
  %1 = iree_linalg_ext.winograd.filter_transform output_tile_size(6) kernel_size(3) kernel_dimensions([0, 3])
    ins(%arg0 : tensor<3x3x64x128xf32>) outs(%0 : tensor<8x8x64x128xf32>) -> tensor<8x8x64x128xf32>
  return %1 : tensor<8x8x64x128xf32>
}

// -----

func.func @illegal_attention_inputs(%query: tensor<6x12x20x8xf32>, %key: tensor<6x12x20x8xf32>, %value: tensor<6x12x20x8xf32>) -> tensor<6x12x20x8xf32> {
  %0 = tensor.empty() : tensor<6x12x20x8xf32>
  %scale = arith.constant 1.0 : f32
  // expected-error @+1 {{Rank Mismatch for Query. Expected: 3 Got: 4}}
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]>
                    ins(%query, %key, %value, %scale : tensor<6x12x20x8xf32>, tensor<6x12x20x8xf32>, tensor<6x12x20x8xf32>, f32) outs(%0 : tensor<6x12x20x8xf32>) {
                     ^bb0(%score: f32):
                       iree_linalg_ext.yield %score : f32
                    } -> tensor<6x12x20x8xf32>
  return %1 : tensor<6x12x20x8xf32>
}

// -----

func.func @illegal_flash_attention_inputs(%query: tensor<20xf32>, %key: tensor<20x8xf32>, %value: tensor<20x8xf32>) -> tensor<20x8xf32> {
  %result = tensor.empty() : tensor<20x8xf32>
  %scale = arith.constant 1.0 : f32
  // expected-error @+1 {{Rank Mismatch for Query. Expected: 2 Got: 1}}
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d2, d1)>,
                       affine_map<(d0, d1, d2, d3) -> (d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0)>]>
                       ins(%query, %key, %value, %scale : tensor<20xf32>, tensor<20x8xf32>, tensor<20x8xf32>, f32) outs(%result : tensor<20x8xf32>) {
                        ^bb0(%score: f32):
                          iree_linalg_ext.yield %score : f32
                       } -> tensor<20x8xf32>
  return %1 : tensor<20x8xf32>
}

// -----

func.func @illegal_attention_inputs(%query: tensor<192x1024x64xf32>, %key: tensor<192x1024x64xf32>, %value: f32) -> tensor<192x1024x64xf32> {
  %0 = tensor.empty() : tensor<192x1024x64xf32>
  %scale = arith.constant 1.0 : f32
  // expected-error @+6 {{custom op 'iree_linalg_ext.attention' invalid kind of type specified}}
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
                    affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]>
                    ins(%query, %key, %value, %scale : tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, f32, f32) outs(%0 : tensor<192x1024x64xf32>) {
                     ^bb0(%score: f32):
                       iree_linalg_ext.yield %score : f32
                    } -> tensor<192x1024x64xf32>
  return %1 : tensor<192x1024x64xf32>
}

// -----

func.func @attention_missing_affine_map(%query: tensor<192x1024x64xf32>, %key: tensor<192x1024x64xf32>, %value: tensor<192x1024x64xf32>) -> tensor<192x1024x64xf32> {
  %0 = tensor.empty() : tensor<192x1024x64xf32>
  %scale = arith.constant 1.0 : f32
  // expected-error @below {{'iree_linalg_ext.attention' op expected an indexing map for each operand}}
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
                     ins(%query, %key, %value, %scale : tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, f32) outs(%0 : tensor<192x1024x64xf32>) {
                      ^bb0(%score: f32):
                        iree_linalg_ext.yield %score : f32
                     } -> tensor<192x1024x64xf32>
  return %1 : tensor<192x1024x64xf32>
}

// -----

func.func @attention_affine_map_domain_mismatch(%query: tensor<192x1024x64xf32>, %key: tensor<192x1024x64xf32>, %value: tensor<192x1024x64xf32>) -> tensor<192x1024x64xf32> {
  %0 = tensor.empty() : tensor<192x1024x64xf32>
  %scale = arith.constant 1.0 : f32
  // expected-error @below {{Mismatched map domain for Scale. Expected: 5 Got: 4}}
  %1 = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
                     ins(%query, %key, %value, %scale : tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, tensor<192x1024x64xf32>, f32) outs(%0 : tensor<192x1024x64xf32>) {
                      ^bb0(%score: f32):
                        iree_linalg_ext.yield %score : f32
                     } -> tensor<192x1024x64xf32>
  return %1 : tensor<192x1024x64xf32>
}

// -----

func.func @custom_op_memref_operand(%arg0 : memref<?xf32>, %arg1 : tensor<?xf32>, %arg2 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{operand #0 must be variadic of ranked tensor of signless integer or index or floating-point values or signless integer or index or floating-point, but got 'memref<?xf32>'}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0, %arg1 : memref<?xf32>, tensor<?xf32>) outs(%arg2 : tensor<?xf32>) {
    ^bb0(%b0 : memref<?xf32>, %b1 : tensor<?xf32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b1 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_scalar_outs_argument(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>, %arg2 : f32) -> f32 {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{operand #2 must be variadic of ranked tensor of any non-token type values, but got 'f32'}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0, %arg1 : tensor<?xf32>, tensor<?xf32>) outs(%arg2 : f32) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>, %b2 : f32):
      %1 = tensor.extract %b1[%c0] : tensor<?xf32>
      iree_linalg_ext.yield %1 : f32
  } -> f32
  return %0 : f32
}

// -----

func.func @custom_op_missing_indexing_maps(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+2 {{expected 'indexing_maps'}}
  %0 = iree_linalg_ext.custom_op {
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_missing_iterator_types(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+3 {{expected 'iterator_types'}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_outs_result_mismatch(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<10xf32> {
  // expected-error @+1 {{expected type of operand #1 ('tensor<?xf32>') to match type of corresponding result ('tensor<10xf32>')}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<10xf32>
  return %0 : tensor<10xf32>
}

// -----

func.func @custom_op_missing_indexing_map(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>, %arg2 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{expected number of indexing maps (2) to be same as the number of input/output operands (3)}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0, %arg1 : tensor<?xf32>, tensor<?xf32>) outs(%arg2 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_indexing_map_inconsistent_num_symbol(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{inconsistent number of symbol dimensions in indexing_map #1, expected 1 instead of 0}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0)[s0] -> (d0 + s0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_indexing_map_domain_mismatch(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{expected indexing_map #0 to have 1 dim(s) to match the number of loops or be zero}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_indexing_map_range_mismatch(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{expected operand rank(1) to match the result rank of indexing map #0}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_missing_bb_arg(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{expected as many basic block arguments (1) as the number of operands (2)}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_scalar_operand_bb_arg_mismatch(%arg0 : tensor<?xf32>, %arg1 : f32, %arg2 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{for (scalar) operand #1 expected corresponding basic block argument to be of the same type}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0, %arg1 : tensor<?xf32>, f32) outs(%arg2 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<f32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_vector_operand_bb_arg_mismatch(%arg0 : tensor<10xf32>, %arg1 : tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{expected basic block argument corresponding to (tensor) operand #0 to be 'tensor<?xf32>' instead of 'tensor<10xf32>'}}
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<10xf32>) outs(%arg1 : tensor<?xf32>) {
    ^bb0(%b0 : tensor<10xf32>, %b1 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<10xf32>
  } -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @custom_op_number_of_yields_mismatch(%arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
  // expected-error @+1 {{expected as many yields as the numbers of `outs` operand}}
  %0:2 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%arg1, %arg1 : tensor<?xf32>, tensor<?xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b0 : tensor<?xf32>
  } -> tensor<?xf32>, tensor<?xf32>
  return %0#0, %0#1 : tensor<?xf32>, tensor<?xf32>
}

// -----

func.func @custom_op_yield_type_mismatch(%arg0 : tensor<?xf32>, %arg1 : tensor<10xf32>) -> (tensor<?xf32>, tensor<?xf32>) {
  %1 = tensor.cast %arg1 : tensor<10xf32> to tensor<?xf32>
  // expected-error @+1 {{expected type of 1-th operand of yield to match the corresponding output basic block argument}}
  %0:2 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      ins(%arg0 : tensor<?xf32>) outs(%1, %arg1 : tensor<?xf32>, tensor<10xf32>) {
    ^bb0(%b0 : tensor<?xf32>, %b1 : tensor<?xf32>, %b2 : tensor<?xf32>):
      iree_linalg_ext.yield %b0, %arg1 : tensor<?xf32>, tensor<10xf32>
  } -> tensor<?xf32>, tensor<?xf32>
  return %0#0, %0#1 : tensor<?xf32>, tensor<?xf32>
}

// -----

func.func @index_op_outside_custom_op() -> index {
  // expected-error @+1 {{expected parent op to be one of `iree_linalg_ext.custom_op`, `iree_linalg_ext.attention`}}
  %0 = iree_linalg_ext.index 0 : index
  return %0 : index
}

// -----

func.func @index_op_invalid_dim(%arg0 : tensor<?xindex>) -> tensor<?xindex> {
  %0 = iree_linalg_ext.custom_op {
      indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
      outs(%arg0: tensor<?xindex>) {
    ^bb0(%b0 : tensor<?xindex>):
      // expected-error @+1 {{expected dim (1) to be lower than the number of loops (1) of the enclosing operation}}
      %1 = iree_linalg_ext.index 1 : index
      %2 = linalg.generic {
          indexing_maps = [affine_map<(d0) -> (d0)>],
          iterator_types = ["parallel"]}
          outs(%b0 : tensor<?xindex>) {
        ^bb1(%bb0 : index):
          %3 = arith.addi %bb0, %1 : index
          linalg.yield %3 : index
      } -> tensor<?xindex>
      iree_linalg_ext.yield %2 : tensor<?xindex>
  } -> tensor<?xindex>
  return %0 : tensor<?xindex>
}

// -----

func.func @map_load_mixed_element_types(
    %source: memref<4xf16>, %output: memref<4xf32>
) {
  %cst = arith.constant 0.0 : f16
  // expected-error@+1 {{expected source and output element types to match}}
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %pad = arith.constant 0.0 : f16
    iree_linalg_ext.yield %idx0, %pad : index, f16
  } : memref<4xf16> into memref<4xf32>
  return
}

// -----

func.func @map_load_wrong_num_arguments(
    %source: memref<4xf32>, %output: memref<4xf32>
) {
  // expected-error@+1 {{expected number of block arguments to be equal to the output rank}}
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index, %idx1: index):
    %pad = arith.constant 0.0 : f32
    iree_linalg_ext.yield %idx0, %pad : index, f32
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_load_wrong_argument_types(
    %source: memref<4xf32>, %output: memref<4xf32>
) {
  // expected-error@+1 {{expected block arguments to be index types}}
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: i64):
    %pad = arith.constant 0.0 : f32
    %idx_cast = arith.index_cast %idx0 : i64 to index
    iree_linalg_ext.yield %idx_cast, %pad : index, f32
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_load_wrong_yielded_index_types(
    %source: memref<4xf32>, %output: memref<4xf32>
) {
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %pad = arith.constant 0.0 : f32
    %idx_cast = arith.index_cast %idx0 : index to i64
    // expected-error@+1 {{expected yielded indices to be index types}}
    iree_linalg_ext.yield %idx_cast, %pad : i64, f32
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_load_wrong_padding_type(
    %source: memref<4xf32>, %output: memref<4xf32>
) {
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    %pad = arith.constant 0.0 : f16
    // expected-error@+1 {{expected yielded padding value type to match source element type}}
    iree_linalg_ext.yield %idx0, %pad : index, f16
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @map_load_wrong_num_yielded_values(
    %source: memref<4xf32>, %output: memref<4xf32>
) {
  iree_linalg_ext.map_load %source into %output {
  ^bb0(%idx0: index):
    // expected-error@+1 {{expected transformation_region to yield a value for each source dimension and a padding value}}
    iree_linalg_ext.yield %idx0 : index
  } : memref<4xf32> into memref<4xf32>
  return
}

// -----

func.func @quantize_affine_unranked_input(%input: tensor<*xf32>,
    %scale: f32, %init: tensor<4xi8>) -> tensor<4xi8> {
  // expected-error @+1 {{operand #0 must be ranked tensor or memref}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<*xf32>, f32)
      outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}

// -----

func.func @quantize_affine_vector_input(%input: vector<4xf32>,
    %scale: f32, %init: tensor<4xi8>) -> tensor<4xi8> {
  // expected-error @+1 {{operand #0 must be ranked tensor or memref}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : vector<4xf32>, f32)
      outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}

// -----

func.func @dequantize_affine_unranked_scale(%input: tensor<4xi8>,
    %scale: tensor<*xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{operand #1 must be ranked tensor or memref, or scalar}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>]>
      ins(%input, %scale : tensor<4xi8>, tensor<*xf32>)
      outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @quantize_affine_mixed_float_formats(%input: tensor<4xf16>,
    %scale: bf16, %init: tensor<4xi8>) -> tensor<4xi8> {
  // expected-error @+1 {{cannot mix equal-width floating point types 'f16' and 'bf16'}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<4xf16>, bf16)
      outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}

// -----

func.func @dequantize_affine_mixed_float_formats(%input: tensor<4xi8>,
    %scale: f16, %init: tensor<4xbf16>) -> tensor<4xbf16> {
  // expected-error @+1 {{cannot mix equal-width floating point types 'bf16' and 'f16'}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> ()>,
                        affine_map<(d0) -> (d0)>]>
      ins(%input, %scale : tensor<4xi8>, f16)
      outs(%init : tensor<4xbf16>) -> tensor<4xbf16>
  return %0 : tensor<4xbf16>
}

// -----

func.func @quantize_affine_scalar_scale_nonempty_map(%input: tensor<4xf32>,
    %scale: f32, %init: tensor<4xi8>) -> tensor<4xi8> {
  // expected-error @+1 {{expected scalar scale to have an indexing map with no results}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> (d0)>,
                        affine_map<(d0) -> (d0)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<4xf32>, f32)
      outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}

// -----

func.func @quantize_affine_shape_mismatch(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x32xi8>) -> tensor<128x32xi8> {
  // expected-error @+1 {{expected input and output to have the same shape}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x32xi8>) -> tensor<128x32xi8>
  return %0 : tensor<128x32xi8>
}

// -----

func.func @quantize_affine_bad_map_rank(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected indexing map 0 to have 2 dimensions to match the rank of the quantized value, got 3}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                        affine_map<(d0, d1, d2) -> (d0)>,
                        affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_not_projected_permutation(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected indexing map 1 to be a projected permutation}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d1 floordiv 32)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_scale_rank_mismatch(%input: tensor<128x64xf32>,
    %scale: tensor<128x64xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected scale to have rank 1 to match the number of results of its indexing map, got 2}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128x64xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_wrong_number_of_maps(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %zp: tensor<128xi8>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected 4 indexing maps, one per operand, got 3}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<128xf32>, tensor<128xi8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

// A value map that drops a dimension would leave part of the value unread.
func.func @quantize_affine_input_map_not_a_permutation(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected the input indexing map to be a permutation with 2 results}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_zp_size_mismatch(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %zp: tensor<32xi8>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected zero_point dimension 0 to have size 64 to match dimension 1 of the quantized value, got 32}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d1)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<128xf32>, tensor<32xi8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_scale_size_mismatch(%input: tensor<128x64xf32>,
    %scale: tensor<64xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected scale dimension 0 to have size 128 to match dimension 0 of the quantized value, got 64}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<64xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_zp_rank_mismatch(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %zp: tensor<64xi8>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected zero_point to have rank 0 to match the number of results of its indexing map, got 1}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> ()>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<128xf32>, tensor<64xi8>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_float_zp(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %zp: tensor<128xf32>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected zero_point to have a signless integer element type}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale, %zp : tensor<128x64xf32>, tensor<128xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_zp_unsigned_without_zp(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{zp_unsigned is only allowed when a zero_point operand is present}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127, zp_unsigned>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_integer_input(%input: tensor<128x64xi32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected input to have a floating point element type}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xi32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_integer_scale(%input: tensor<128x64xf32>,
    %scale: tensor<128xi32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected scale to have a floating point element type, got 'i32'}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xi32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_inverted_range(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected quant_min to not exceed quant_max}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = 127, quant_max = -128>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_range_too_wide(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{quantization range [0, 255] is not representable in signed 'i8'}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = 0, quant_max = 255>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_negative_unsigned_range(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{quantization range [-128, 127] is not representable in unsigned 'i8'}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127, storage_unsigned>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_signed_storage(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xsi8>) -> tensor<128x64xsi8> {
  // expected-error @+1 {{expected output to have a signless integer element type, got 'si8'}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xsi8>) -> tensor<128x64xsi8>
  return %0 : tensor<128x64xsi8>
}

// -----

func.func @dequantize_affine_unsigned_zp(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %zp: tensor<128xui8>,
    %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  // expected-error @+1 {{expected zero_point to have a signless integer element type, got 'ui8'}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xui8>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

func.func @dequantize_affine_float_input(%input: tensor<128x64xf32>,
    %scale: tensor<128xf32>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  // expected-error @+1 {{expected input to have a signless integer element type}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

func.func @dequantize_affine_integer_scale(%input: tensor<128x64xi8>,
    %scale: tensor<128xi32>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  // expected-error @+1 {{expected scale to have a floating point element type, got 'i32'}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale : tensor<128x64xi8>, tensor<128xi32>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

func.func @dequantize_affine_half_specified_range(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  // expected-error @+1 {{expected quant_min and quant_max to be specified together}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>], quant_min = -127>
      ins(%input, %scale : tensor<128x64xi8>, tensor<128xf32>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

// Subtracting a zero point from an i64 value needs 65 bits, so there is no
// integer type the subtraction can be carried out in.
func.func @dequantize_affine_zp_difference_too_wide(%input: tensor<128x64xi64>,
    %scale: tensor<128xf32>, %zp: tensor<128xi64>,
    %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  // expected-error @+1 {{cannot subtract a zero point from a 'i64' value without exceeding 64 bits}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi64>, tensor<128xf32>, tensor<128xi64>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

func.func @group_mmt4d_short_row_stride(
    %input: tensor<2x1x4x1xf32>, %weights: tensor<2x1x1x1x1xf32>,
    %offsets: tensor<2xi64>, %output: tensor<2x1x4x1xf32>)
    -> tensor<2x1x4x1xf32> {
  %c0 = arith.constant 0 : index
  %stride = arith.constant 2 : index
  // expected-error @+1 {{row_stride must be nonnegative and at least the inner row dimension}}
  %result = iree_linalg_ext.group_mmt4d
      ins(%input, %weights, %offsets, %c0, %stride :
          tensor<2x1x4x1xf32>, tensor<2x1x1x1x1xf32>, tensor<2xi64>, index, index)
      outs(%output : tensor<2x1x4x1xf32>) -> tensor<2x1x4x1xf32>
  return %result : tensor<2x1x4x1xf32>
}

// -----

func.func @general_scatter_unsigned_indices(%updates: tensor<2xi32>, %indices: tensor<2x1xui64>, %original: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error @+1 {{expects signless integer indices of at most 64 bits}}
  %result = iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [], inserted_window_dims = [0], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates : tensor<2xi32>) indices(%indices : tensor<2x1xui64>)
    outs(%original : tensor<4xi32>) {
  ^bb0(%current: i32, %update: i32):
    iree_linalg_ext.yield %update : i32
  } -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// -----

func.func @general_scatter_signed_indices(%updates: tensor<2xi32>, %indices: tensor<2x1xsi32>, %original: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error @+1 {{expects signless integer indices of at most 64 bits}}
  %result = iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [], inserted_window_dims = [0], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates : tensor<2xi32>) indices(%indices : tensor<2x1xsi32>)
    outs(%original : tensor<4xi32>) {
  ^bb0(%current: i32, %update: i32):
    iree_linalg_ext.yield %update : i32
  } -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// -----

func.func @general_scatter_wide_indices(%updates: tensor<2xi32>, %indices: tensor<2x1xi128>, %original: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error @+1 {{expects signless integer indices of at most 64 bits}}
  %result = iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [], inserted_window_dims = [0], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates : tensor<2xi32>) indices(%indices : tensor<2x1xi128>)
    outs(%original : tensor<4xi32>) {
  ^bb0(%current: i32, %update: i32):
    iree_linalg_ext.yield %update : i32
  } -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// -----

func.func @general_scatter_float_indices(%updates: tensor<2xi32>, %indices: tensor<2x1xf32>, %original: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error @+1 {{expects signless integer indices of at most 64 bits}}
  %result = iree_linalg_ext.general_scatter <index_vector_dim = 1, update_window_dims = [], inserted_window_dims = [0], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0]>
    ins(%updates : tensor<2xi32>) indices(%indices : tensor<2x1xf32>)
    outs(%original : tensor<4xi32>) {
  ^bb0(%current: i32, %update: i32):
    iree_linalg_ext.yield %update : i32
  } -> tensor<4xi32>
  return %result : tensor<4xi32>
}

// -----

// Attention indices are score coordinates: (batch, query, key) here.
func.func @attention_index_beyond_score_rank(%query: tensor<3x12x8xf32>, %key: tensor<3x10x8xf32>, %value: tensor<3x10x5xf32>) -> tensor<3x12x5xf32> {
  %init = tensor.empty() : tensor<3x12x5xf32>
  %scale = arith.constant 1.0 : f32
  %result = iree_linalg_ext.attention <indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
                     affine_map<(d0, d1, d2, d3, d4) -> ()>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>]>
                     ins(%query, %key, %value, %scale : tensor<3x12x8xf32>, tensor<3x10x8xf32>, tensor<3x10x5xf32>, f32) outs(%init : tensor<3x12x5xf32>) {
                      ^bb0(%score: f32):
                        // expected-error @+1 {{expected dim (3) to be lower than the score rank (3) of the enclosing attention}}
                        %d = iree_linalg_ext.index 3 : index
                        iree_linalg_ext.yield %score : f32
                     } -> tensor<3x12x5xf32>
  return %result : tensor<3x12x5xf32>
}

// -----

func.func @general_select_and_scatter_invalid_source(%operand: tensor<3xf32>, %source: tensor<3xf32>, %output: tensor<3xf32>) -> tensor<3xf32> {
 // expected-error @+1 {{source shape must match window counts}}
 %result = iree_linalg_ext.general_select_and_scatter <padding_high = [0], padding_low = [0], window_dimensions = [2], window_strides = [1]>
 ins(%operand, %source : tensor<3xf32>, tensor<3xf32>) outs(%output : tensor<3xf32>) {
  ^bb0(%lhs: f32, %rhs: f32):
    %keep = arith.cmpf oge, %lhs, %rhs : f32
    iree_linalg_ext.yield %keep : i1
} {
  ^bb0(%lhs: f32, %rhs: f32):
    %sum = arith.addf %lhs, %rhs : f32
    iree_linalg_ext.yield %sum : f32
} -> tensor<3xf32>
 return %result : tensor<3xf32>
}

// -----

func.func @general_select_and_scatter_zero_window(%operand: tensor<3xf32>, %source: tensor<2xf32>, %output: tensor<3xf32>) -> tensor<3xf32> {
  // expected-error @+1 {{window dimensions and strides must be positive}}
  %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [0], window_strides = [1], padding_low = [0], padding_high = [0]>
      ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%output : tensor<3xf32>) {
    ^bb0(%a: f32, %b: f32):
      %keep = arith.cmpf oge, %a, %b : f32
      iree_linalg_ext.yield %keep : i1
  } {
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      iree_linalg_ext.yield %sum : f32
  } -> tensor<3xf32>
  return %result : tensor<3xf32>
}

// -----

func.func @general_select_and_scatter_zero_stride(%operand: tensor<3xf32>, %source: tensor<2xf32>, %output: tensor<3xf32>) -> tensor<3xf32> {
  // expected-error @+1 {{window dimensions and strides must be positive}}
  %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [2], window_strides = [0], padding_low = [0], padding_high = [0]>
      ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%output : tensor<3xf32>) {
    ^bb0(%a: f32, %b: f32):
      %keep = arith.cmpf oge, %a, %b : f32
      iree_linalg_ext.yield %keep : i1
  } {
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      iree_linalg_ext.yield %sum : f32
  } -> tensor<3xf32>
  return %result : tensor<3xf32>
}

// -----

func.func @general_select_and_scatter_attribute_rank(%operand: tensor<3xf32>, %source: tensor<2xf32>, %output: tensor<3xf32>) -> tensor<3xf32> {
  // expected-error @+1 {{operand ranks and window attribute lengths must match}}
  %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [2], window_strides = [1], padding_low = [], padding_high = [0]>
      ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%output : tensor<3xf32>) {
    ^bb0(%a: f32, %b: f32):
      %keep = arith.cmpf oge, %a, %b : f32
      iree_linalg_ext.yield %keep : i1
  } {
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      iree_linalg_ext.yield %sum : f32
  } -> tensor<3xf32>
  return %result : tensor<3xf32>
}

// -----

func.func @general_select_and_scatter_output_shape(%operand: tensor<3xf32>, %source: tensor<2xf32>, %output: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{operand and output shapes must match}}
  %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [2], window_strides = [1], padding_low = [0], padding_high = [0]>
      ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%output : tensor<4xf32>) {
    ^bb0(%a: f32, %b: f32):
      %keep = arith.cmpf oge, %a, %b : f32
      iree_linalg_ext.yield %keep : i1
  } {
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      iree_linalg_ext.yield %sum : f32
  } -> tensor<4xf32>
  return %result : tensor<4xf32>
}

// -----

func.func @general_select_and_scatter_select_result(%operand: tensor<3xf32>, %source: tensor<2xf32>, %output: tensor<3xf32>) -> tensor<3xf32> {
  // expected-error @+1 {{select or scatter scalar region signature is invalid}}
  %result = iree_linalg_ext.general_select_and_scatter <window_dimensions = [2], window_strides = [1], padding_low = [0], padding_high = [0]>
      ins(%operand, %source : tensor<3xf32>, tensor<2xf32>) outs(%output : tensor<3xf32>) {
    ^bb0(%a: f32, %b: f32):
      %keep = arith.constant 0 : i32
      iree_linalg_ext.yield %keep : i32
  } {
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      iree_linalg_ext.yield %sum : f32
  } -> tensor<3xf32>
  return %result : tensor<3xf32>
}

// -----

func.func @triangular_solve_rank_one(%a: tensor<4xf32>, %b: tensor<4xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{expected operands of rank at least 2}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<4xf32>, tensor<4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @triangular_solve_non_square(%a: tensor<3x4x5xf32>, %b: tensor<3x4x6xf32>, %init: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  // expected-error @+1 {{expected a square coefficient matrix}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x5xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// -----

func.func @triangular_solve_batch_mismatch(%a: tensor<2x4x4xf32>, %b: tensor<3x4x6xf32>, %init: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  // expected-error @+1 {{expected matching batch extents}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<2x4x4xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// -----

func.func @triangular_solve_left_extent(%a: tensor<3x4x4xf32>, %b: tensor<3x6x4xf32>, %init: tensor<3x6x4xf32>) -> tensor<3x6x4xf32> {
  // expected-error @+1 {{expected the coefficient extent to match b's and output's solve dimensions}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x6x4xf32>) outs(%init : tensor<3x6x4xf32>) -> tensor<3x6x4xf32>
  return %0 : tensor<3x6x4xf32>
}

// -----

func.func @triangular_solve_right_extent(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf32>, %init: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  // expected-error @+1 {{expected the coefficient extent to match b's and output's solve dimensions}}
  %0 = iree_linalg_ext.triangular_solve left_side(false) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// -----

func.func @triangular_solve_element_type(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf64>, %init: tensor<3x4x6xf64>) -> tensor<3x4x6xf64> {
  // expected-error @+1 {{expected a, b and output to share a floating-point or complex element type}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x4x6xf64>) outs(%init : tensor<3x4x6xf64>) -> tensor<3x4x6xf64>
  return %0 : tensor<3x4x6xf64>
}

// -----

func.func @triangular_solve_rows_extent(%a: tensor<3x5x?xf32>, %b: tensor<3x4x6xf32>, %init: tensor<3x4x6xf32>) -> tensor<3x4x6xf32> {
  // expected-error @+1 {{expected the coefficient extent to match b's and output's solve dimensions}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x5x?xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x6xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// -----

func.func @triangular_solve_batch_through_dynamic_b(%a: tensor<3x4x4xf32>, %b: tensor<?x4x6xf32>, %init: tensor<2x4x6xf32>) -> tensor<2x4x6xf32> {
  // expected-error @+1 {{expected matching batch extents}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<?x4x6xf32>) outs(%init : tensor<2x4x6xf32>) -> tensor<2x4x6xf32>
  return %0 : tensor<2x4x6xf32>
}

// -----

func.func @triangular_solve_output_shape(%a: tensor<3x4x4xf32>, %b: tensor<3x4x6xf32>, %init: tensor<3x4x5xf32>) -> tensor<3x4x5xf32> {
  // expected-error @+1 {{expected output to match b's shape}}
  %0 = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
         ins(%a, %b : tensor<3x4x4xf32>, tensor<3x4x6xf32>) outs(%init : tensor<3x4x5xf32>) -> tensor<3x4x5xf32>
  return %0 : tensor<3x4x5xf32>
}

// -----

func.func @cholesky_rank_one(%a: tensor<4xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{expected operands of rank at least 2}}
  %0 = iree_linalg_ext.cholesky lower(true) ins(%a : tensor<4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @cholesky_non_square(%a: tensor<3x4x5xf32>, %init: tensor<3x4x5xf32>) -> tensor<3x4x5xf32> {
  // expected-error @+1 {{expected square matrices}}
  %0 = iree_linalg_ext.cholesky lower(true) ins(%a : tensor<3x4x5xf32>) outs(%init : tensor<3x4x5xf32>) -> tensor<3x4x5xf32>
  return %0 : tensor<3x4x5xf32>
}

// -----

func.func @cholesky_output_type(%a: tensor<3x5x5xf32>, %init: tensor<2x5x5xf32>) -> tensor<2x5x5xf32> {
  // expected-error @+1 {{expected input and output of the same shape and element type}}
  %0 = iree_linalg_ext.cholesky lower(true) ins(%a : tensor<3x5x5xf32>) outs(%init : tensor<2x5x5xf32>) -> tensor<2x5x5xf32>
  return %0 : tensor<2x5x5xf32>
}

// -----

func.func @cholesky_integer(%a: tensor<3x5x5xi32>, %init: tensor<3x5x5xi32>) -> tensor<3x5x5xi32> {
  // expected-error @+1 {{expected a floating-point or complex element type}}
  %0 = iree_linalg_ext.cholesky lower(true) ins(%a : tensor<3x5x5xi32>) outs(%init : tensor<3x5x5xi32>) -> tensor<3x5x5xi32>
  return %0 : tensor<3x5x5xi32>
}

// -----

func.func @cholesky_unranked(%a: tensor<*xf32>, %init: tensor<2x2xf32>) -> tensor<2x2xf32> {
  // expected-error @+1 {{operand #0 must be ranked tensor or memref}}
  %result = iree_linalg_ext.cholesky lower(true) ins(%a : tensor<*xf32>) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  return %result : tensor<2x2xf32>
}

// -----

func.func @triangular_solve_unranked(%a: tensor<*xf32>, %b: tensor<2x2xf32>, %init: tensor<2x2xf32>) -> tensor<2x2xf32> {
  // expected-error @+1 {{operand #0 must be ranked tensor or memref}}
  %result = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose)
    ins(%a, %b : tensor<*xf32>, tensor<2x2xf32>) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  return %result : tensor<2x2xf32>
}

// -----

func.func @cholesky_static_output_non_square(%a: tensor<?x?xf32>, %init: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error @+1 {{expected square matrices}}
  %r = iree_linalg_ext.cholesky lower(true) ins(%a : tensor<?x?xf32>) outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

func.func @triangular_solve_static_output_extent(%a: tensor<2x2xf32>, %b: tensor<?x3xf32>, %init: tensor<4x3xf32>) -> tensor<4x3xf32> {
  // expected-error @+1 {{expected the coefficient extent to match b's and output's solve dimensions}}
  %r = iree_linalg_ext.triangular_solve left_side(true) lower(true) unit_diagonal(false) transpose_a(no_transpose) ins(%a, %b : tensor<2x2xf32>, tensor<?x3xf32>) outs(%init : tensor<4x3xf32>) -> tensor<4x3xf32>
  return %r : tensor<4x3xf32>
}

// -----

func.func @quantize_affine_reciprocal_and_inverse_scale(
    %input: tensor<128x64xf32>, %scale: tensor<128xf32>,
    %init: tensor<128x64xi8>) -> tensor<128x64xi8> {
  // expected-error @+1 {{expected at most one of reciprocal_scale and inverse_scale}}
  %0 = iree_linalg_ext.quantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>],
       quant_min = -128, quant_max = 127,
       reciprocal_scale, inverse_scale>
      ins(%input, %scale : tensor<128x64xf32>, tensor<128xf32>)
      outs(%init : tensor<128x64xi8>) -> tensor<128x64xi8>
  return %0 : tensor<128x64xi8>
}

// -----

func.func @quantize_affine_unsigned_i64_negative_range(%x: tensor<2xf32>, %scale: tensor<f32>, %init: tensor<2xi64>) -> tensor<2xi64> {
  // expected-error @+1 {{expected a nonnegative quantization range for unsigned storage}}
  %r = iree_linalg_ext.quantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], quant_min = -1, quant_max = 8, storage_unsigned>
    ins(%x, %scale : tensor<2xf32>, tensor<f32>) outs(%init : tensor<2xi64>) -> tensor<2xi64>
  return %r : tensor<2xi64>
}

// -----

// A constant zero point that is off the quantized grid would be silently
// truncated by the lowering, so it is rejected here.
func.func @dequantize_affine_zp_off_grid(%input: tensor<128x64xi8>,
    %scale: tensor<128xf32>, %init: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %zp = arith.constant dense<300> : tensor<128xi32>
  // expected-error @+1 {{zero point 300 is not representable in the storage type 'i8', whose range is [-128, 127]}}
  %0 = iree_linalg_ext.dequantize_affine
      <indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0)>,
                        affine_map<(d0, d1) -> (d0, d1)>]>
      ins(%input, %scale, %zp : tensor<128x64xi8>, tensor<128xf32>, tensor<128xi32>)
      outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

// Do not truncate an unsigned i64 zero point to a negative host integer.
func.func @invalid_dequantize_unsigned_zero_point(%input: tensor<1xi8>, %init: tensor<1xf32>) -> tensor<1xf32> {
  %scale = arith.constant dense<1.0> : tensor<f32>
  %zp = arith.constant dense<18446744073709551615> : tensor<i64>
  // expected-error @+1 {{zero point 18446744073709551615 is not representable in the storage type 'i8', whose range is [-128, 127]}}
  %r = iree_linalg_ext.dequantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], zp_unsigned>
    ins(%input, %scale, %zp : tensor<1xi8>, tensor<f32>, tensor<i64>)
    outs(%init : tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// A zero point wider than 64 bits must diagnose rather than assert.
func.func @invalid_dequantize_wide_zero_point(%input: tensor<1xi8>, %init: tensor<1xf32>) -> tensor<1xf32> {
  %scale = arith.constant dense<1.0> : tensor<f32>
  %zp = arith.constant dense<18446744073709551616> : tensor<i128>
  // expected-error @+1 {{zero point 18446744073709551616 is not representable in the storage type 'i8', whose range is [-128, 127]}}
  %r = iree_linalg_ext.dequantize_affine
    <indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>]>
    ins(%input, %scale, %zp : tensor<1xi8>, tensor<f32>, tensor<i128>)
    outs(%init : tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}
