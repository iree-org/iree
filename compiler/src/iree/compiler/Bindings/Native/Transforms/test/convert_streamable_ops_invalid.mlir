// RUN: iree-opt --iree-abi-convert-streamable-ops --split-input-file --verify-diagnostics %s

// expected-error @+1 {{iree.abi.dims must supply one argument index per dynamic result dimension}}
util.func private @scalar_result_dims(%n: index) -> (i32 {iree.abi.dims = [0]}) attributes {iree.abi.streamable}

// -----

// expected-error @+1 {{iree.abi.dims must reference index arguments}}
util.func private @out_of_bounds_dims(%n: index) -> (tensor<?xf32> {iree.abi.dims = [1]}) attributes {iree.abi.streamable}

// -----

// expected-error @+1 {{iree.abi.dims must reference index arguments}}
util.func private @wrong_dimension_type(%n: i32) -> (tensor<?xf32> {iree.abi.dims = [0]}) attributes {iree.abi.streamable}

// -----

// expected-error @+1 {{iree.abi.dims must contain valid argument indices}}
util.func private @wrong_attribute_type(%n: index) -> (tensor<?xf32> {iree.abi.dims = ["n"]}) attributes {iree.abi.streamable}

// -----

// expected-error @+1 {{iree.abi.streamable must be a unit attribute}}
util.func private @malformed_streamable() attributes {iree.abi.streamable = "yes"}

// -----

// expected-error @+1 {{iree.abi.result_dims must be a symbol reference}}
util.func private @malformed_result_dims() attributes {iree.abi.streamable, iree.abi.result_dims = "helper"}
