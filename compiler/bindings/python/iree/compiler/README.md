# IREE Python Compiler API

This package provides an API for compiling IREE binaries from common input formats.

## Model importer plugins

An importer package registers its plugin module in its `pyproject.toml`:

```toml
[project.entry-points."iree.compiler.plugins"]
example = "example_package.plugin"
```

The plugin module provides an `add_importer` hook. Its keys are the names
callers pass to `get_importer_from_enum`. Import the framework inside the
factory so that looking up another importer does not load it.

```python
from iree.core.plugins import hookimpl


def create_importer(**kwargs):
    from .importer import ExampleImporter

    return ExampleImporter(**kwargs)


@hookimpl
def add_importer():
    return {"example": create_importer}
```

`ExampleImporter` subclasses `iree.compiler.importer.Importer`. Its
`import_model` method writes the model artifact and returns an
`iree.core.result.ImportResult`.

## Compile a model

```python
from pathlib import Path
from iree.compiler import driver

result = driver.compile(Path("model.mlir"), output_dir=Path("compiled"))
print(result.vmfb)
```

For a framework model, install an importer plugin and pass its framework name
with `framework=`. To keep the import artifact, call `driver.import_model` with
its own output directory. Pass the resulting `ImportResult` or its
`metadata.json` path to `driver.compile`. Pass `backend_config=` to select a
registered backend or a configuration file. The default is the host CPU.

Set `enable_parameter_encoding=True` to compile and run a host-side encoder
when the compiler generates one. The returned `CompileResult.encoded_irpa`
gives the path to the encoded weights. Compiling an externalized import artifact
consumes its input parameter archive.

The driver accepts `workdir=` for intermediate files. By default it uses a
temporary directory. During compilation the process changes into the workdir,
so concurrent compilations should run in separate processes.

Environment overrides take precedence over the corresponding Python options:
`IREE_COMPILER_WORKDIR`, `IREE_COMPILER_DUMP_COMPILATION_PHASES`,
`IREE_COMPILER_ELIDE_WEIGHTS`, `IREE_COMPILER_PRINT_DEBUG_INFO`, and
`IREE_COMPILER_DUMP_PASS_PIPELINE`. For boolean overrides, use `1` or `0`,
`true` or `false`, `yes` or `no`, or `on` or `off` (case-insensitive). Other values raise
`ValueError`.

### Profile a compilation

Pass `profile=ProfileLevel.PHASES` to `driver.compile()` or `driver.import_model()`
to record wall-clock times for compilation phases. Use `ProfileLevel.PASSES` to
include individual MLIR passes. Import `ProfileLevel` from `iree.compiler.profiling`
or set `IREE_COMPILER_PROFILE` to `0` (off, the default), `1` (phases), or `2`
(passes).

Supply a persistent directory with `workdir=` or `IREE_COMPILER_WORKDIR`. The
driver writes the timing tree to `iree_compiler_profile.json` in that directory.
With a temporary workdir, the driver logs a warning and skips profiling.

## Model command-line tools

`iree-base-compiler` installs `iree-model`. For example:

```shell
iree-model compile model.mlir compiled/
iree-model import model.onnx imported/
iree-model compile imported/ compiled/ --backend host-cpu
iree-model dump-profile work/iree_compiler_profile.json
iree-model create-host-cpu-config host.json
```

Framework inputs require an installed importer plugin. The `compile` command
accepts a registered backend name or a JSON file supplied with `--backend-config`.
Use `-X` once for each extra argument to `iree-compile`.

By default, `create-host-cpu-config` queries both `clang` and `iree-cpuinfo`
on your path. The latter ships in `iree-base-runtime`. To use just one probe,
pass `--no-iree-feature-flags` or `--no-clang-feature-flags`.
