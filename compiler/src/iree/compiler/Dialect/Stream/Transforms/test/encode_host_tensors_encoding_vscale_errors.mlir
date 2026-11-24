// RUN: not iree-opt --split-input-file --iree-stream-encode-host-tensors \
// RUN:   --iree-stream-verify-lowering-to-async-resources %s 2>&1 | FileCheck %s
// RUN: iree-opt --split-input-file --iree-stream-encode-host-tensors %s \
// RUN:   2>/dev/null | FileCheck %s --check-prefix=IR
// RUN: not iree-opt --iree-experimental-vscale-value=0 %s 2>&1 | FileCheck %s --check-prefix=NONPOSITIVE
// RUN: not iree-opt --iree-experimental-vscale-value=-1 %s 2>&1 | FileCheck %s --check-prefix=NONPOSITIVE

// A scalable encoding needs the runtime vscale to compute the storage size on
// the host. Without --iree-experimental-vscale-value, this is an error instead
// of an assertion. The encoding pass leaves the op unconverted, and the
// lowering verifier that follows it in the stream pipeline fails the compile.
// The error can be reported more than once, so it is checked with FileCheck
// rather than --verify-diagnostics. The IR prefix checks that the failed size
// computation leaves the IR unchanged. An explicit vscale that is not positive
// is rejected rather than treated as unset (NONPOSITIVE).

// NONPOSITIVE: --iree-experimental-vscale-value option: '{{0|-1}}' is not a positive integer
#encoding = #iree_encoding.layout<[#iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {
    innerDimsPos = [0, 1], innerTileSizes = [8, 1], outerDimsPerm = [0, 1], scalableTiles = [true, false]}}>]>
util.func public @sizeof_scalable_layout() -> index {
    %size = stream.tensor.sizeof tensor<24x8xf32, #encoding> : index
    util.return %size : index
}

// CHECK: error: host-side code needs the runtime value of vscale; set --iree-experimental-vscale-value
// CHECK-SAME: (VLEN/64 on RISC-V, SVE vector length in bits/128 on AArch64)
// CHECK: error: 'stream.tensor.sizeof' op illegal for this phase of lowering

// IR-LABEL: util.func public @sizeof_scalable_layout
// IR-NEXT:    stream.tensor.sizeof
// IR-NEXT:    util.return

// -----

// A dynamic, fixed-size tile precedes the scalable one.
#encoding = #iree_encoding.layout<[#iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {
    innerDimsPos = [0, 1], innerTileSizes = [8, 4], outerDimsPerm = [0, 1], scalableTiles = [false, true]}}>]>
util.func public @sizeof_dynamic_fixed_tile_before_scalable_tile(%d0: index) -> index {
    %size = stream.tensor.sizeof tensor<?x8xf32, #encoding>{%d0} : index
    util.return %size : index
}

// CHECK: error: host-side code needs the runtime value of vscale
// CHECK: error: 'stream.tensor.sizeof' op illegal for this phase of lowering

// IR-LABEL: util.func public @sizeof_dynamic_fixed_tile_before_scalable_tile
// IR-NEXT:    stream.tensor.sizeof
// IR-NEXT:    util.return

// -----

// A fixed layout that computes its size precedes the scalable layout.
#fixed = #iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {
    innerDimsPos = [0, 1], innerTileSizes = [8, 4], outerDimsPerm = [0, 1]}}>
#scalable = #iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {
    innerDimsPos = [0, 1], innerTileSizes = [8, 1], outerDimsPerm = [0, 1], scalableTiles = [true, false]}}>
util.func public @sizeof_fixed_layout_then_scalable_layout(%d0: index) -> index {
    %size = stream.tensor.sizeof tensor<?x8xf32, #iree_encoding.layout<[#fixed, #scalable]>>{%d0} : index
    util.return %size : index
}

// CHECK: error: host-side code needs the runtime value of vscale
// CHECK: error: 'stream.tensor.sizeof' op illegal for this phase of lowering

// IR-LABEL: util.func public @sizeof_fixed_layout_then_scalable_layout
// IR-NEXT:    stream.tensor.sizeof
// IR-NEXT:    util.return

// -----

// The size of a later layout must not hide the failure of an earlier one.
#fixed = #iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {
    innerDimsPos = [0, 1], innerTileSizes = [8, 4], outerDimsPerm = [0, 1]}}>
#scalable = #iree_cpu.cpu_encoding_resolver<configuration = {encoding_info = {
    innerDimsPos = [0, 1], innerTileSizes = [8, 1], outerDimsPerm = [0, 1], scalableTiles = [true, false]}}>
util.func public @sizeof_scalable_layout_then_fixed_layout(%d0: index) -> index {
    %size = stream.tensor.sizeof tensor<?x8xf32, #iree_encoding.layout<[#scalable, #fixed]>>{%d0} : index
    util.return %size : index
}

// CHECK: error: host-side code needs the runtime value of vscale
// CHECK: error: 'stream.tensor.sizeof' op illegal for this phase of lowering

// IR-LABEL: util.func public @sizeof_scalable_layout_then_fixed_layout
// IR-NEXT:    stream.tensor.sizeof
// IR-NEXT:    util.return
