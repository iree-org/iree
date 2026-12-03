# Experimental Hexagon compiler target

The host compiler can assign a dispatch to the Hexagon DSP and materialize its
HAL executable variant. Target selection requires only the host compiler.

The default target is v79. Use `--iree-hexagon-v` and
`--iree-hexagon-features` to configure the CPU and features recorded on the
HAL executable variant.

To enable Hexagon alongside the usual host plugins, run from the IREE root:

```sh
IREE_TARGET_BACKEND_HEXAGON=ON python3 configure_bazel.py
bazel build //tools:iree-compile
bazel test //experimental/compiler/plugins/target/Hexagon/test:lit
```

A compiler built with only `--iree_compiler_plugins=hal_target_hexagon`
also supports target selection. Pass `--iree-opt-const-eval=false` when
compiling with it because IREE's constant-evaluation JIT uses a local backend.

With CMake, add `-DIREE_TARGET_BACKEND_HEXAGON=ON` to the host build
configuration, build `iree-compile`, `iree-opt`, `iree-lld`, `llvm-readobj`, and
`FileCheck`, and run `ctest --test-dir build -R Hexagon/test/`.

From the IREE root, use a Hexagon-enabled `iree-compile` to inspect the selected
dispatch.

```sh
iree-compile --iree-opt-const-eval=false --iree-hal-target-device=hexagon \
  --compile-to=executable-sources \
  experimental/compiler/plugins/target/Hexagon/test/target/target_selection.mlir
```

The `hal.executable.variant` targets backend `hexagon` and executable format
`embedded-elf-hexagon`. Without `--compile-to=executable-sources`, the compiler
tries to generate DSP code and reports `Hexagon executable lowering is not implemented`.

## Compile and run a handwritten dispatch

The serialization test has a host entry point `run` and one LLVM dialect
dispatch. The dispatch writes 42 to binding zero. Starting at the
`executable-targets` phase supplies the IR that a future lowering pipeline
will produce. The compiler builds the staging DSP library query and export
table, emits a position-independent Hexagon object, and embeds the linked
ELF in the VMFB. The fixture supplies the CPU, features and LLVM data
layout normally written by target selection and lowering.

`Target/Linking/HexagonLinker.cpp` selects the native linker. Set
`--iree-hexagon-linker-path` or `IREE_HEXAGON_LINKER_PATH` to choose one
explicitly. Automatic discovery supports the SDK's `hexagon-clang` and
the SDK-free LLD path (`lld` or `ld.lld`). For an IREE installation that
ships the linker as `iree-lld`, pass `--iree-hexagon-linker-path=iree-lld`
with that binary on PATH, or supply its absolute path.

```sh
iree-compile --compile-from=executable-targets \
  experimental/compiler/plugins/target/Hexagon/test/target/serialization.mlir \
  --iree-hal-dump-executable-binaries-to=artifacts -o write42.vmfb
llvm-readobj --file-headers --dyn-symbols artifacts/handwritten_kernels_hexagon.so
```

With the VMFB on a v79 device running the staging Hexagon HAL driver:

```sh
iree-run-module --device=hexagon --module=write42.vmfb --function=run \
  --expected_output=1xi32=42
```

The upstream experimental runtime still needs executable loading and dispatch
support to run this example. The compiler tests run on the host. The staging ELF inspection tests use
GNU `readelf`.
