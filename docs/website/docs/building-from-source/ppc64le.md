---
hide:
  - tags
tags:
  - CPU
icon: octicons/cpu-16
---

# PowerPC64 little-endian (ppc64le) cross-compilation

Running on ppc64le (PowerPC64 little-endian Linux on IBM POWER9 and POWER10
systems) involves cross-compiling from a _host_ platform (e.g. x86_64
Linux) to the ppc64le _target_ platform:

* IREE's _compiler_ is built on the host and is used there to generate modules
  for the target
* IREE's _runtime_ is built on the host for the target. The runtime is then
  pushed to the target (or run under an emulator) to run natively.

Building natively on a ppc64le Linux machine also works: follow the regular
[getting started](./getting-started.md) instructions there and skip the
cross-compilation sections below.

## :octicons-download-16: Prerequisites

### Host environment setup

You should already be able to build IREE from source on your host platform.
Please make sure you have followed the [getting started](./getting-started.md)
steps.

### Install a ppc64le cross-compile toolchain and emulator

You'll need a `clang`/LLVM toolchain capable of targeting
`powerpc64le-unknown-linux-gnu` (clang's multi-target support means a single
`clang`/`clang++`/`lld` install is sufficient), plus a ppc64le `sysroot` with
glibc headers and libraries. On Debian/Ubuntu hosts the distribution cross
packages provide the sysroot:

```shell
sudo apt install gcc-powerpc64le-linux-gnu g++-powerpc64le-linux-gnu \
  libc6-dev-ppc64el-cross
```

If you don't have physical ppc64le hardware, install a ppc64le user-mode
[QEMU](https://www.qemu.org/) emulator (`qemu-user` / `qemu-user-static` on
Debian/Ubuntu, binary `qemu-ppc64le`). QEMU 7.1 or newer is required to
emulate POWER10 (ISA 3.1); Ubuntu 24.04 ships QEMU 8.2.

There is currently no IREE-provided bootstrap script for a ppc64le toolchain
(unlike `build_tools/riscv/riscv_bootstrap.sh` for RISC-V). Point
`PPC64LE_TOOLCHAIN_ROOT` (see below) at whatever clang + sysroot layout you
have available.

## :octicons-sliders-16: Configure and build

### Host configuration

Build and install on your host machine:

``` shell
cmake -GNinja -B ../iree-build/ \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_INSTALL_PREFIX=../iree-build/install \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  .
cmake --build ../iree-build/ --target install
```

### Target configuration

The following instructions show how to build for ppc64le Linux. See
[linux_ppc64le.cmake](https://github.com/iree-org/iree/blob/main/build_tools/cmake/linux_ppc64le.cmake)
for the toolchain file, and
[build_ppc64le.sh](https://github.com/iree-org/iree/blob/main/build_tools/cmake/build_ppc64le.sh)
for a CI-style wrapper script that drives the same configuration.

#### ppc64le Linux target

```shell
cmake -GNinja -B ../iree-build-ppc64le/ \
  -DCMAKE_TOOLCHAIN_FILE="./build_tools/cmake/linux_ppc64le.cmake" \
  -DIREE_HOST_BIN_DIR=$(realpath ../iree-build/install/bin) \
  -DIREE_BUILD_COMPILER=OFF \
  -DPPC64LE_TOOLCHAIN_ROOT=/path/to/ppc64le/toolchain \
  .
cmake --build ../iree-build-ppc64le/
```

`PPC64LE_TOOLCHAIN_ROOT` is expected to contain `bin/clang`, `bin/clang++`,
`bin/llvm-ar`, `bin/llvm-ranlib`, `bin/llvm-strip`, and a `sysroot/` directory
with ppc64le glibc headers/libraries, the same layout used by the RISC-V
toolchain (`RISCV_TOOLCHAIN_ROOT`).

The default `-mcpu` for the toolchain is `power9` (ISA 3.0), the supported
floor: current enterprise ppc64le distributions require POWER9, and it is the
first core with native `f16` conversions. POWER8 is not supported (see
[Status and known gaps](#status-and-known-gaps)). Override
`PPC64LE_COMPILER_FLAGS` at configure time (e.g.
`-DPPC64LE_COMPILER_FLAGS="-mcpu=power10 -mabi=elfv2"`) to build the runtime
for a newer core.

## :octicons-code-16: Running IREE bytecode modules on the ppc64le system

Set the path to a ppc64le Linux QEMU emulator binary in the `QEMU_BIN`
environment variable:

```shell
export QEMU_BIN=<path to qemu-ppc64le binary>
```

Invoke the host compiler tools to produce a bytecode module FlatBuffer,
targeting ppc64le explicitly. `--iree-llvmcpu-target-cpu` accepts both LLVM's
canonical PowerPC processor names (`pwr9`, `pwr10`) and their `power9`-style
aliases; unknown names are rejected with the list of accepted CPUs. Always pass
a CPU: the default `generic` CPU lowers `f16` through soft-float helpers and is
not supported.

``` shell
../iree-build/install/bin/iree-compile \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-triple=powerpc64le-unknown-linux-gnu \
  --iree-llvmcpu-target-cpu=pwr9 \
  samples/models/simple_abs.mlir \
  -o /tmp/simple_abs_cpu.vmfb
```

Run under ppc64le emulation. QEMU's `-cpu` flag uses its own CPU model names
(`power8`, `power9`, `power10`; confirm with `qemu-ppc64le -cpu help`).
User-mode QEMU defaults to a POWER9 model, which is also what the test runner
uses (`PPC64LE_QEMU_CPU_FLAGS`); pass `-cpu power10` (or set
`QEMU_CPU=power10`) only when running modules compiled for POWER10. QEMU 8.2's
POWER10 model has been seen to miscompute a few runtime CTS cases that pass
natively and under the POWER9 model:

```shell
${QEMU_BIN} \
  -cpu power9 \
  -L ${PPC64LE_TOOLCHAIN_ROOT}/sysroot/ \
  ../iree-build-ppc64le/tools/iree-run-module \
  --device=local-task \
  --module=/tmp/simple_abs_cpu.vmfb \
  --function=abs \
  --input=f32=-5
```

## Running tests

[build_tools/cmake/test_ppc64le.sh](https://github.com/iree-org/iree/blob/main/build_tools/cmake/test_ppc64le.sh)
runs the runtime and `tests/e2e` CTest suites against a `build-ppc64le`
directory produced by `build_ppc64le.sh`, using
[run_ppc64le_test.sh](https://github.com/iree-org/iree/blob/main/build_tools/cmake/run_ppc64le_test.sh)
to wrap each test binary in QEMU when `QEMU_BIN` and `QEMU_CPU_FLAGS` are set
(mirroring the RISC-V `run_riscv_test.sh` convention), or to run it directly
on ppc64le hardware otherwise. Tests that cannot run under user-mode QEMU
(for example tests that spawn child processes or need a writable temp
directory) carry the `noppc64le` label, like `noriscv`, and are excluded there.

## Status and known gaps

* **CPU codegen and the runtime** for `powerpc64le-unknown-linux-gnu` are
  supported through the LLVMCPU backend, the `IREE_ARCH_PPC_64LE` runtime
  platform macro (`runtime/src/iree/base/target_platform.h`) and an ELFv2
  loader/relocator for embedded executables
  (`runtime/src/iree/hal/local/elf/arch/ppc_64le.c`). Only little-endian is
  supported: the compiler rejects big-endian `powerpc64-*` triples and the
  runtime refuses to build big-endian.
* **No PowerPC-specific microkernels or codegen tuning exist yet.**
  `runtime/src/iree/builtins/ukernel/arch/` has no `ppc_64le/` directory, so
  matmul and other hot loops rely on generic vectorized codegen. The runtime's
  CPU feature detection (`runtime/src/iree/base/internal/cpu.c`) has no
  PowerPC branch yet, so `iree_cpu_data` reports no Power features; this only
  matters once microkernels dispatch on them. The compiler side is unaffected:
  `--iree-llvmcpu-target-cpu=host` resolves to the host's LLVM CPU name (for
  example `pwr10`) when `iree-compile` runs on ppc64le.
  Power10 MMA (Matrix-Multiply Assist) acceleration is a planned follow-up.
* **POWER9 is the supported floor; `generic` and `pwr8` are not supported.**
  With those CPUs the PowerPC backend lowers `f16` through soft-float
  conversion calls and the results are currently wrong; `pwr9`/`pwr10` use the
  native conversion instructions and pass the `f16` end-to-end tests. Tests
  that hard-code `--iree-llvmcpu-target-cpu=generic` (the generated `f16`
  matmul/convolution suites, the `fp16` check tests and
  `tests/e2e/regression/dynamic_gather_attention.mlir`) therefore fail on
  ppc64le in native and cross builds alike: the cross-build test flags only
  supply `pwr9` to tests that do not set a CPU themselves. `test_ppc64le.sh`
  excludes these tests until they carry a `noppc64le` label.
  `bf16` is emulated by the compiler (promoted to `f32`) and works on every
  supported CPU; Power10 `bf16` MMA instructions are only used once the MMA
  microkernels land.
* **`iree_linalg_ext.group_matmul` does not compile for ppc64le**
  (`tests/e2e/linalg_ext_ops/grouped_matmul.mlir`). The CPU encoding resolver
  has no PowerPC tile tables, so it materializes the identity layout, and
  `MaterializeEncodingPatterns.cpp` explicitly rejects identity layouts for
  `group_matmul` (`matmul` falls back to the unencoded op instead). This needs
  the same fallback upstream or PowerPC tile tables.
* **`iree_linalg_ext.attention` with dynamic shapes does not compile for
  ppc64le yet** (`tests/e2e/linalg_ext_ops/dynamic_attention.mlir` with the
  `llvm-cpu` backend; `tests/e2e/regression/dynamic_gather_attention.mlir`
  also fails to compile). The vectorization of these ops on PowerPC needs a
  follow-up change. All other `tests/e2e` CPU suites pass natively on POWER10
  with `pwr9`/`pwr10`.
* **AIX (`powerpc64-ibm-aix`) is out of scope** of this configuration: it
  differs in object format (XCOFF, not ELF), default endianness and OS/runtime
  assumptions throughout the codebase.
