// RUN: iree-opt --split-input-file --verify-diagnostics --iree-vm-conversion %s

// Unsupported widths fail conversion without constructing a partial cast.
// expected-error @+1 {{conversion to vm.module failed}}
module @negative_extension_width {
  module {
    func.func @run(%value: i8) -> i32 {
      // expected-error @+1 {{failed to legalize operation 'arith.extui'}}
      %wide = arith.extui %value : i8 to i33
      %result = arith.trunci %wide : i33 to i32
      return %result : i32
    }
  }
}

// -----

// VM vector values use buffers; scalar register casts must decline them.
// expected-error @+1 {{conversion to vm.module failed}}
module @negative_vector_extension {
  module {
    func.func @run(%value: vector<2xi8>) -> vector<2xi32> {
      // expected-error @+1 {{failed to legalize operation 'arith.extui'}}
      %result = arith.extui %value : vector<2xi8> to vector<2xi32>
      return %result : vector<2xi32>
    }
  }
}
