// RUN: iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(hal.executable(iree-hal-serialize-target-executables{target=llvm-cpu}))' \
// RUN:   --iree-experimental-vscale-value=2 --verify-diagnostics %s | FileCheck %s
// RUN: not iree-opt --split-input-file \
// RUN:   --pass-pipeline='builtin.module(hal.executable(iree-hal-serialize-target-executables{target=llvm-cpu}))' \
// RUN:   --iree-experimental-vscale-value=6 %s 2>&1 | FileCheck %s --check-prefix=POW2

// Host-side code (storage sizes, workgroup counts) is computed with the vscale
// given by --iree-experimental-vscale-value, so it has to be one of the vscales
// of the target's `vscale_range`, which are powers of two. The POW2 prefix uses
// a vscale of 6, which lies between the bounds of the first two ranges.

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>

// `+zvl256b` and the configured range both require a vscale of at least 4.
#executable_target_riscv64 = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu = "generic-rv64", cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128", native_vector_size = 32 : index, target_triple = "riscv64-unknown-unknown-eabi-elf", vscale_range = [4, 16]}>
// POW2: error: --iree-experimental-vscale-value=6 is not a vscale of the target's 'vscale_range' [4, 16]
builtin.module {
  hal.executable public @host_vscale_below_range {
    // expected-error @+2 {{--iree-experimental-vscale-value=2 is not a vscale of the target's 'vscale_range' [4, 16], which contains only powers of two}}
    // expected-error @+1 {{failed to serialize executable for target backend llvm-cpu}}
    hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_riscv64) {
      hal.executable.export public @fn ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        llvm.func @fn() {
          llvm.return
        }
      }
    }
  }
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>

// A vscale of 2 is within [1, 16], so the executable serializes.
// POW2: error: --iree-experimental-vscale-value=6 is not a vscale of the target's 'vscale_range' [1, 16]
#executable_target_arm_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu = "generic", cpu_features = "+sve", data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", native_vector_size = 16 : index, target_triple = "aarch64-none-elf", vscale_range = [1, 16]}>
builtin.module {
  // CHECK: hal.executable.binary public @embedded_elf_arm_64
  hal.executable public @host_vscale_in_range {
    hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_arm_64) {
      hal.executable.export public @fn ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        llvm.func @fn(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
          %0 = llvm.mlir.constant(0 : i32) : i32
          llvm.return %0 : i32
        }
      }
    }
  }
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>

// The configured minimum is 1, but `+zvl256b` raises the effective minimum to 4.
// POW2: error: --iree-experimental-vscale-value=6 is not a vscale of the target's 'vscale_range' [4, 16]
#executable_target_riscv64 = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu = "generic-rv64", cpu_features = "+m,+a,+f,+d,+c,+v,+zvl256b", data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128", native_vector_size = 32 : index, target_triple = "riscv64-unknown-unknown-eabi-elf", vscale_range = [1, 16]}>
builtin.module {
  hal.executable public @host_vscale_below_effective_min {
    // expected-error @+2 {{--iree-experimental-vscale-value=2 is not a vscale of the target's 'vscale_range' [4, 16], which contains only powers of two}}
    // expected-error @+1 {{failed to serialize executable for target backend llvm-cpu}}
    hal.executable.variant public @embedded_elf_riscv_64 target(#executable_target_riscv64) {
      hal.executable.export public @fn ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        llvm.func @fn() {
          llvm.return
        }
      }
    }
  }
}

// -----

#pipeline_layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>

// A vscale of 2 is above the maximum of [1, 1].
// POW2: error: --iree-experimental-vscale-value=6 is not a vscale of the target's 'vscale_range' [1, 1]
#executable_target_arm_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-arm_64", {cpu = "generic", cpu_features = "+sve", data_layout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", native_vector_size = 16 : index, target_triple = "aarch64-none-elf", vscale_range = [1, 1]}>
builtin.module {
  hal.executable public @host_vscale_above_max {
    // expected-error @+2 {{--iree-experimental-vscale-value=2 is not a vscale of the target's 'vscale_range' [1, 1], which contains only powers of two}}
    // expected-error @+1 {{failed to serialize executable for target backend llvm-cpu}}
    hal.executable.variant public @embedded_elf_arm_64 target(#executable_target_arm_64) {
      hal.executable.export public @fn ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        llvm.func @fn(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) -> i32 {
          %0 = llvm.mlir.constant(0 : i32) : i32
          llvm.return %0 : i32
        }
      }
    }
  }
}
