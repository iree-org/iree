// Dumped executable sources, configurations and benchmarks must carry the
// dialect resources they reference (here a dense_resource constant small
// enough to be inlined into the dispatch) so they compile on their own and a
// dumped source can be substituted back.

// RUN: iree-compile %s -o ignored.mlir \
// RUN:     --iree-hal-target-device=local \
// RUN:     --iree-hal-local-target-device-backends=vmvx \
// RUN:     --iree-hal-dump-executable-sources-to=- | \
// RUN: iree-compile - -o /dev/null \
// RUN:     --compile-mode=hal-executable \
// RUN:     --mlir-print-ir-before=iree-hal-serialize-all-executables 2>&1 | \
// RUN: FileCheck %s --check-prefix=SOURCES --implicit-check-not=error:

// RUN: iree-compile %s -o ignored.mlir \
// RUN:     --iree-hal-target-device=local \
// RUN:     --iree-hal-local-target-device-backends=vmvx \
// RUN:     --iree-hal-dump-executable-configurations-to=- | \
// RUN: iree-compile - -o /dev/null \
// RUN:     --compile-mode=hal-executable \
// RUN:     --mlir-print-ir-before=iree-hal-serialize-all-executables 2>&1 | \
// RUN: FileCheck %s --check-prefix=SOURCES --implicit-check-not=error:

// RUN: iree-compile %s -o ignored.mlir \
// RUN:     --iree-hal-target-device=local \
// RUN:     --iree-hal-local-target-device-backends=vmvx \
// RUN:     --iree-hal-dump-executable-sources-to=%t.sources
// RUN: iree-compile %s -o /dev/null \
// RUN:     --iree-hal-target-device=local \
// RUN:     --iree-hal-local-target-device-backends=vmvx \
// RUN:     --iree-hal-substitute-executable-source=scale_dispatch_0=%t.sources/module_scale_dispatch_0.mlir 2>&1 | \
// RUN: FileCheck %s --check-prefix=SUBSTITUTE --implicit-check-not=error:

// RUN: iree-compile %s -o ignored.mlir \
// RUN:     --iree-hal-target-device=local \
// RUN:     --iree-hal-local-target-device-backends=vmvx \
// RUN:     --iree-hal-dump-executable-benchmarks-to=- | \
// RUN: iree-compile - | \
// RUN: iree-benchmark-module --module=- | \
// RUN: FileCheck %s --check-prefix=BENCHMARKS

// SOURCES: IR Dump Before SerializeAllExecutablesPass
// SOURCES: hal.executable public @scale_dispatch_0
// SOURCES:   hal.executable.variant public @vmvx_bytecode_fb
// SOURCES:     vm.func private @scale_dispatch_0_elementwise

// SUBSTITUTE: NOTE: hal.executable `scale_dispatch_0` substituted with MLIR source

// BENCHMARKS: BM_scale_dispatch_0_vmvx_bytecode_fb_scale_dispatch_0_elementwise
func.func @scale(%input : tensor<4xf32>) -> (tensor<4xf32>) {
  %scale = arith.constant dense_resource<scale_f32> : tensor<4xf32>
  %result = arith.mulf %input, %scale : tensor<4xf32>
  return %result : tensor<4xf32>
}

{-#
  dialect_resources: {
    builtin: {
      scale_f32: "0x040000000000803F000000400000404000008040"
    }
  }
#-}
