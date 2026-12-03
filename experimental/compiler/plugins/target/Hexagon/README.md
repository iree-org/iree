# Experimental Hexagon compiler target

The host compiler can assign a dispatch to the Hexagon DSP and materialize its
HAL executable variant. Translation of a dispatch to DSP code currently emits
an unsupported-lowering diagnostic. Target selection requires only the host
compiler.

From a configured IREE Bazel checkout, build the compiler and run the test:

```sh
bazel build --iree_compiler_plugins=hal_target_hexagon //tools:iree-compile
bazel test --iree_compiler_plugins=hal_target_hexagon //experimental/compiler/plugins/target/Hexagon/test:lit
```

With CMake, add `-DIREE_TARGET_BACKEND_HEXAGON=ON` to the host build
configuration, build `iree-compile` and `FileCheck`, and run
`ctest --test-dir build -R Hexagon/test/target_selection`.

To inspect a selected dispatch with the Bazel-built compiler:

```sh
bazel-bin/tools/iree-compile --iree-hal-target-device=hexagon \
  --compile-to=executable-sources \
  experimental/compiler/plugins/target/Hexagon/test/target/target_selection.mlir
```

The `hal.executable.variant` targets backend `hexagon` and executable format
`embedded-elf-hexagon`. Omitting `--compile-to=executable-sources` exercises
the translation diagnostic.
