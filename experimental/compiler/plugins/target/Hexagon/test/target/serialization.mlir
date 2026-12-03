// RUN: iree-compile --compile-from=executable-targets %s --iree-hal-dump-executable-binaries-to=%t.dir -o %t.vmfb
// RUN: llvm-readobj --file-headers %t.dir/handwritten_kernels_hexagon.o | FileCheck %s --check-prefix=OBJECT
// RUN: llvm-readobj --file-headers --dyn-symbols %t.dir/handwritten_kernels_hexagon.so | FileCheck %s
// RUN: iree-compile --compile-from=executable-targets --compile-to=hal %s | FileCheck %s --check-prefix=HAL
// RUN: sed 's/hexagonv79/hexagonv73/g; s/hexagon.version = "79"/hexagon.version = "73"/g' %s | iree-compile --compile-from=executable-targets - --iree-hal-dump-executable-binaries-to=%t.v73 -o %t.v73.vmfb
// RUN: llvm-readobj --file-headers %t.v73/handwritten_kernels_hexagon.so | FileCheck %s --check-prefix=V73
// RUN: not iree-compile --iree-hexagon-linker-path=missing-hexagon-test-linker --compile-from=executable-targets %s -o %t.invalid 2>&1 | FileCheck %s --check-prefix=LINKER
// V73: Flags [ (0x73)
// LINKER: Hexagon linker 'missing-hexagon-test-linker' not found in PATH
// OBJECT: Format: elf32-hexagon
// OBJECT: Type: Relocatable
// HAL: hal.executable.binary public @hexagon <format = "embedded-elf-hexagon", data = dense<"0x7F454C46
// HAL-SAME: mime_type = "application/x-elf"
// CHECK: Format: elf32-hexagon
// CHECK: Type: SharedObject
// CHECK: Machine: EM_HEXAGON
// CHECK: Flags [ (0x79)
// CHECK: Name: hexagon_executable_library_query
// CHECK: Binding: Global
// CHECK: Type: Function

#target = #hal.executable.target<"hexagon", "embedded-elf-hexagon", {cpu = "hexagonv79", cpu_features = "", data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", hexagon.version = "79", max_stack_allocation_size = 16384 : i64, native_vector_size = 128 : i64, target_triple = "hexagon-unknown-unknown-elf"}>
#device = #hal.device.target<"hexagon", [#target]> : !hal.device
#affinity = #hal.device.affinity<@device>
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>

// hexagon_executable_dispatch_state_t in the DSP executable library ABI.
!dispatch_state = !llvm.struct<(i32, i32, i16, i32, i32, i16, i8, ptr, ptr, ptr, ptr)>

module @handwritten attributes {stream.affinity.default = #affinity} {
  util.global private @device = #device
  hal.executable private @kernels {
    hal.executable.variant public @hexagon target(#target) {
      hal.executable.export public @write_42 ordinal(0) layout(#layout)
          count(%device: !hal.device) -> (index, index, index) {
        %one = arith.constant 1 : index
        hal.return %one, %one, %one : index, index, index
      }
      builtin.module attributes {llvm.data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048", llvm.target_triple = "hexagon-unknown-unknown-elf"} {
        llvm.func @write_42(%env: !llvm.ptr, %state: !llvm.ptr, %workgroup: !llvm.ptr) -> i32 {
          %field = llvm.getelementptr %state[0, 8] : (!llvm.ptr) -> !llvm.ptr, !dispatch_state
          %bindings = llvm.load %field : !llvm.ptr -> !llvm.ptr
          %output = llvm.load %bindings : !llvm.ptr -> !llvm.ptr
          %value = llvm.mlir.constant(42 : i32) : i32
          llvm.store %value, %output : i32, !llvm.ptr
          %ok = llvm.mlir.constant(0 : i32) : i32
          llvm.return %ok : i32
        }
      }
    }
  }

  util.func public @run() -> !hal.buffer_view {
    %offset = arith.constant 0 : index
    %size = arith.constant 4 : index
    %out, %ready = stream.resource.alloca uninitialized on(#affinity)
        : !stream.resource<external>{%size} => !stream.timepoint
    %done = stream.cmd.execute on(#affinity) await(%ready)
        => with(%out as %buffer: !stream.resource<external>{%size}) {
      stream.cmd.dispatch @kernels::@hexagon::@write_42 {
        wo %buffer[%offset for %size] : !stream.resource<external>{%size}
      }
    } => !stream.timepoint
    %result = stream.timepoint.await %done => %out : !stream.resource<external>{%size}
    %view = stream.tensor.export on(#affinity) %result : tensor<1xi32>
        in !stream.resource<external>{%size} -> !hal.buffer_view
    util.return %view : !hal.buffer_view
  }
}
