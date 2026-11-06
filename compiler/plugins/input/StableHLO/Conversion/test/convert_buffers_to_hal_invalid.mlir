// RUN: iree-opt --split-input-file --verify-diagnostics --iree-stablehlo-convert-buffers-to-hal %s

// A buffer function referenced other than by a call cannot change its ABI.
// expected-error @+1 {{StableHLO buffer function requires direct calls}}
func.func private @takes_buffer(%buffer: memref<2x3xf32>) {
  return
}

func.func @refers() -> ((memref<2x3xf32>) -> ()) {
  %alloc = memref.alloc() {iree.stablehlo.buffer} : memref<4x5xf32>
  memref.dealloc %alloc : memref<4x5xf32>
  %function = func.constant @takes_buffer : (memref<2x3xf32>) -> ()
  return %function : (memref<2x3xf32>) -> ()
}

// -----

// Type validation wins over tuple metadata and public-ABI rejection.
// expected-error @+1 {{unsupported StableHLO buffer layout or element type}}
func.func @nested_bad_layout(%arg: tuple<memref<2xf32, strided<[2]>>> {test.attr}) {
  return
}

func.func @anchor() {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<1xf32>
  memref.dealloc %allocation : memref<1xf32>
  return
}

// -----

// Argument metadata is checked before result metadata and visibility.
// expected-error @+1 {{non-empty argument attributes on a tuple-wrapped StableHLO buffer are unsupported}}
func.func @tuple_attributes(%arg: tuple<memref<2xf32>> {test.attr}) -> (tuple<memref<2xf32>> {test.result}) {
  return %arg : tuple<memref<2xf32>>
}

func.func @anchor() {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<1xf32>
  memref.dealloc %allocation : memref<1xf32>
  return
}

// -----

// expected-error @+1 {{non-empty result attributes on a tuple-wrapped StableHLO buffer are unsupported}}
func.func private @tuple_result(%arg: tuple<memref<2xf32>>) -> (tuple<memref<2xf32>> {test.result}) {
  return %arg : tuple<memref<2xf32>>
}

func.func @anchor() {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<1xf32>
  memref.dealloc %allocation : memref<1xf32>
  return
}

// -----

// expected-error @+1 {{public or external StableHLO buffer ABI is not supported}}
func.func @public_buffer(%arg: memref<2xf32>) { return }

func.func @anchor() {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<1xf32>
  memref.dealloc %allocation : memref<1xf32>
  return
}

// -----

// expected-error @+1 {{public or external StableHLO buffer ABI is not supported}}
func.func private @external_buffer(memref<2xf32>)

func.func @anchor() {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<1xf32>
  memref.dealloc %allocation : memref<1xf32>
  return
}

// -----

func.func private @missing_copy(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation restrict : memref<2xf32> to tensor<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

func.func private @multiple_copies(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  memref.copy %source, %allocation : memref<2xf32> to memref<2xf32>
  memref.copy %source, %allocation : memref<2xf32> to memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation restrict : memref<2xf32> to tensor<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

func.func private @writable_snapshot(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  memref.copy %source, %allocation : memref<2xf32> to memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation restrict writable : memref<2xf32> to tensor<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

func.func private @unrestricted_snapshot(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  memref.copy %source, %allocation : memref<2xf32> to memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation  : memref<2xf32> to tensor<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

func.func private @deallocated_snapshot(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  memref.copy %source, %allocation : memref<2xf32> to memref<2xf32>
  memref.dealloc %allocation : memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation restrict : memref<2xf32> to tensor<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

func.func private @snapshot_used_as_copy_source(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  memref.copy %allocation, %source : memref<2xf32> to memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation restrict : memref<2xf32> to tensor<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

func.func private @copy_after_snapshot(%source: memref<2xf32>) -> tensor<2xf32> {
  %allocation = memref.alloc() {iree.stablehlo.buffer} : memref<2xf32>
  // expected-error @+1 {{StableHLO buffer snapshot must be fresh and immutable}}
  %snapshot = bufferization.to_tensor %allocation restrict : memref<2xf32> to tensor<2xf32>
  memref.copy %source, %allocation : memref<2xf32> to memref<2xf32>
  return %snapshot : tensor<2xf32>
}

// -----

// The scalar slot after a tuple changes index when that tuple expands. Its
// ABI references need an explicit leaf-level contract, rather than copying.
// expected-error @+1 {{ABI metadata on expanded buffer signatures is unsupported: iree.abi.tied}}
func.func private @buffer_tuple_result_tie(%packed: tuple<memref<1xi32>, memref<1xi32>>, %buffer: memref<1xi32>) -> (memref<1xi32> {iree.abi.tied = 1 : i64}) {
  %anchor = memref.alloc() {iree.stablehlo.buffer} : memref<1xi32>
  return %buffer : memref<1xi32>
}

// -----

func.func private @buffer_tuple_helper(%packed: tuple<memref<1xi32>, memref<1xi32>>, %buffer: memref<1xi32>) -> memref<1xi32> {
  return %buffer : memref<1xi32>
}

func.func private @buffer_tuple_call_tie(%packed: tuple<memref<1xi32>, memref<1xi32>>, %buffer: memref<1xi32>) -> memref<1xi32> {
  %anchor = memref.alloc() {iree.stablehlo.buffer} : memref<1xi32>
  // expected-error @+1 {{ABI metadata on expanded buffer signatures is unsupported: iree.abi.tied_operands}}
  %result = func.call @buffer_tuple_helper(%packed, %buffer) {iree.abi.tied_operands = [1 : index]} : (tuple<memref<1xi32>, memref<1xi32>>, memref<1xi32>) -> memref<1xi32>
  return %result : memref<1xi32>
}
