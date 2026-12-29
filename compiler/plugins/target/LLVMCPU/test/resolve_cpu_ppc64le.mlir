// Tests PowerPC target handling in the LLVMCPU target: CPU name aliases are
// normalized to LLVM's canonical spelling, unknown names are reported with the
// list of accepted CPUs, and big-endian powerpc64 and 32-bit powerpc triples
// are rejected.

// RUN: iree-compile --compile-to=executable-sources \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=powerpc64le-unknown-linux-gnu \
// RUN:   --iree-llvmcpu-target-cpu=power10 %s | FileCheck %s --check-prefix=ALIAS

// RUN: iree-compile --compile-to=executable-sources \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=powerpc64le-unknown-linux-gnu \
// RUN:   --iree-llvmcpu-target-cpu=not-a-cpu %s 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// RUN: not iree-compile --compile-to=hal \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=powerpc64-unknown-linux-gnu %s 2>&1 | FileCheck %s --check-prefix=BIGENDIAN

// RUN: not iree-compile --compile-to=hal \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=powerpc-unknown-linux-gnu %s 2>&1 | FileCheck %s --check-prefix=PPC32

// RUN: not iree-compile --compile-to=hal \
// RUN:   --iree-hal-target-device=local \
// RUN:   --iree-hal-local-target-device-backends=llvm-cpu \
// RUN:   --iree-llvmcpu-target-triple=powerpcle-unknown-linux-gnu %s 2>&1 | FileCheck %s --check-prefix=PPC32LE

// ALIAS: #hal.executable.target<"llvm-cpu", "embedded-elf-ppc_64le", {
// ALIAS-SAME: cpu = "pwr10"

// UNKNOWN: Unknown CPU for target architecture powerpc64le.
// UNKNOWN: List of accepted CPUs:
// UNKNOWN-SAME: pwr10

// BIGENDIAN: Target triple 'powerpc64-unknown-linux-gnu' is not supported.

// PPC32: Target triple 'powerpc-unknown-linux-gnu' is not supported.

// PPC32LE: Target triple 'powerpcle-unknown-linux-gnu' is not supported.

func.func @add(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xf32> {
  %0 = arith.addf %a, %b : tensor<16xf32>
  return %0 : tensor<16xf32>
}
