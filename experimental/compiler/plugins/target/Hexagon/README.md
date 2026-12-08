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
configuration, build `iree-compile` and `FileCheck`, and run
`ctest --test-dir build -R Hexagon/test/target_selection`.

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
