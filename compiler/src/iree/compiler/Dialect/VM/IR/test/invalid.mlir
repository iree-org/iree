// RUN: iree-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{invalid element type for a list: 'index'}}
util.func private @list_invalid_element_type(%arg0: !vm.list<index>)

// -----

// expected-error @+1 {{invalid object type for a ref: 'i32'}}
util.func private @ref_invalid_object_type(%arg0: !vm.ref<i32>)
