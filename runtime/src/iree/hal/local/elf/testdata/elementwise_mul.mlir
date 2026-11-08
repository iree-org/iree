// An elementwise multiply of two 4xf32 values:
//   %dst = arith.mulf %lhs, %rhs : tensor<4xf32>
//
// Can be run with:
// iree/hal/local/executable_library_benchmark \
//    --executable_format=embedded-elf \
//    --executable_file=iree/hal/local/elf/testdata/elementwise_mul_x86_64.so \
//    --entry_point=0 \
//    --workgroup_count_x=1 \
//    --workgroup_count_y=1 \
//    --workgroup_count_z=1 \
//    --workgroup_size_x=1 \
//    --workgroup_size_y=1 \
//    --workgroup_size_z=1 \
//    --binding=4xf32=1,2,3,4 \
//    --binding=4xf32=100,200,300,400 \
//    --binding=4xf32=0,0,0,0

// lhs * rhs => dst / s0b0 * s0b1 => s0b2
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>
]>

// A single executable source definition is allowed per translation in this mode
// as linking and multi-executable embedding support requires our host-side IR.
hal.executable.source public @ex {
  // Exported functions are declared with the layout they use and may optionally
  // contain other information - though when hand-authoring that's usually
  // omitted.
  //
  // The ordinal is used to specify the entry point on command line tools and
  // must be unique across all entry points within the same executable.
  hal.executable.export public @elementwise_mul ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
    %c1 = arith.constant 1 : index
    hal.return %c1, %c1, %c1 : index, index, index
  }

  // The inner module defining the executable. This may have any number of
  // private functions and only those with declared entry points will be
  // exported.
  builtin.module {
    func.func @elementwise_mul() {
      %lhs = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(32) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>>
      %rhs = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) alignment(32) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>>
      %dst = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) alignment(32) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4xf32>>
      %lhs_value = iree_tensor_ext.dispatch.tensor.load %lhs, offsets = [0], sizes = [4], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>> -> tensor<4xf32>
      %rhs_value = iree_tensor_ext.dispatch.tensor.load %rhs, offsets = [0], sizes = [4], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xf32>> -> tensor<4xf32>
      %dst_init = tensor.empty() : tensor<4xf32>
      %dst_value = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
      } ins(%lhs_value, %rhs_value : tensor<4xf32>, tensor<4xf32>)
        outs(%dst_init : tensor<4xf32>) {
        ^bb0(%lhs_element: f32, %rhs_element: f32, %init_element: f32):
          %product = arith.mulf %lhs_element, %rhs_element : f32
          linalg.yield %product : f32
        } -> tensor<4xf32>
      iree_tensor_ext.dispatch.tensor.store %dst_value, %dst, offsets = [0], sizes = [4], strides = [1] : tensor<4xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4xf32>>
      return
    }
  }
}
