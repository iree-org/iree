# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from pathlib import Path

import typer

from iree.compiler import driver
from iree.compiler.backends import BackendConfigRegistry
from iree.compiler.exceptions import (
    BackendConfigNotFoundError,
    CompilerError,
    ImporterNotFoundError,
)
from iree.compiler.profiling.dump import dump_profile
from iree.core.result import ImportResult

from .host_cpu_config_gen import (
    _create_host_cpu_configuration_json_cli,
)

app = typer.Typer(
    help="IREE model compiler tools.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

_FRAMEWORK_HELP = (
    "Name of an installed importer plugin. If omitted, the framework is "
    "detected from .onnx or .tflite files or a directory (TensorFlow)."
)


@app.callback(invoke_without_command=False)
def _root() -> None:
    pass


def _detect_framework(input_path: Path) -> str | None:
    """Auto-detect framework from file extension or directory."""
    if input_path.is_dir():
        return "tensorflow"
    suffix = input_path.suffix.lower()
    return {
        ".onnx": "onnx",
        ".tflite": "tflite",
    }.get(suffix)


def _is_mlir_file(input_path: Path) -> bool:
    """Check if input is an MLIR file."""
    return input_path.suffix.lower() in [".mlir", ".mlirbc"]


def _resolve_import_artifact(input_path: Path) -> Path | None:
    """Return the metadata.json path if ``input_path`` names an import artifact.

    Accepts either an artifact directory (containing ``metadata.json``) or the
    ``metadata.json`` file itself. Returns ``None`` for anything else.
    """
    if input_path.is_dir():
        candidate = ImportResult.metadata_path(input_path)
        return candidate if candidate.is_file() else None
    if ImportResult.is_metadata(input_path) and input_path.is_file():
        return input_path
    return None


def _resolve_backend(backend: str | None, backend_config: Path | None) -> Path:
    """Resolve backend configuration to a Path. Ensures mutual exclusivity."""
    if backend is not None and backend_config is not None:
        raise typer.BadParameter(
            "Cannot specify both --backend and --backend-config. Use one or the other."
        )

    if backend_config is not None:
        if not backend_config.exists():
            raise typer.BadParameter(f"Backend config file not found: {backend_config}")
        return backend_config

    backend_name = backend if backend is not None else "host-cpu"
    try:
        return BackendConfigRegistry.get_path(backend_name)
    except BackendConfigNotFoundError as exc:
        available = ", ".join(BackendConfigRegistry.list_names())
        raise typer.BadParameter(
            f"Invalid backend '{backend_name}'. Available backends: {available}."
        ) from exc


@app.command(name="import")
def import_model(
    input_path: Path = typer.Argument(
        ..., help="Path to the input model file or directory"
    ),
    output_dir: Path = typer.Argument(
        ...,
        help="Output directory. Will contain imported_model.mlirbc, "
        "metadata.json, and any side artifacts.",
    ),
    framework: str | None = typer.Option(
        None,
        "--framework",
        "-f",
        help=_FRAMEWORK_HELP,
    ),
) -> None:
    """Import a model from a supported framework to an import artifact directory."""
    if framework is None:
        framework = _detect_framework(input_path)
        if framework is None:
            raise typer.BadParameter(
                f"Cannot auto-detect framework for '{input_path}'. "
                "Use --framework to specify an installed importer plugin."
            )

    try:
        driver.import_model(
            model=input_path,
            framework=framework,
            output_dir=output_dir,
        )
    except ImporterNotFoundError as exc:
        raise typer.BadParameter(str(exc), param_hint="'--framework'") from None
    except CompilerError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None


@app.command(name="compile")
def compile_model(
    input_path: Path = typer.Argument(
        ..., help="Path to the input model file or directory"
    ),
    output_dir: Path = typer.Argument(
        ...,
        help="Output directory. Will contain model.vmfb, metadata.json, "
        "and any parameter encoding artifacts.",
    ),
    framework: str | None = typer.Option(
        None,
        "--framework",
        "-f",
        help=_FRAMEWORK_HELP,
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        "-b",
        help="Name of a built-in or plugin-registered backend (default: host-cpu).",
    ),
    backend_config: Path | None = typer.Option(
        None,
        "--backend-config",
        "-c",
        help="Path to custom backend configuration JSON file. "
        "Mutually exclusive with --backend.",
    ),
    enable_parameter_encoding: bool = typer.Option(
        False,
        "--enable-parameter-encoding",
        help="Run the parameter encoder, which writes the weights into an "
        "encoded .irpa alongside the vmfb. Backends whose pipeline needs the "
        "weights inside the module are encoded from there instead of from an "
        "archive the importer wrote.",
    ),
    extra_args: list[str] | None = typer.Option(
        None,
        "--extra-args",
        "-X",
        help="Extra arguments to pass to IREE compiler. Can be specified multiple times. "
        "Example: -X '--iree-flow-trace-dispatch-tensors' -X '--mlir-print-ir-after-all'",
    ),
) -> None:
    """Compile a model to VMFB binary format."""
    resolved_backend = _resolve_backend(backend, backend_config)
    compiler_extra_args = extra_args if extra_args else []

    # An import artifact directory (or its metadata.json) carries its own
    # framework in metadata; skip detection and let the driver load it.
    artifact_metadata = _resolve_import_artifact(input_path)
    if artifact_metadata is not None:
        model_input: Path = artifact_metadata
    else:
        model_input = input_path
        if not _is_mlir_file(input_path) and framework is None:
            framework = _detect_framework(input_path)
            if framework is None:
                raise typer.BadParameter(
                    f"Cannot auto-detect framework for '{input_path}'. "
                    "Use --framework to specify an installed importer plugin."
                )

    try:
        driver.compile(
            model=model_input,
            framework=framework or "torch",
            backend_config=resolved_backend,
            output_dir=output_dir,
            enable_parameter_encoding=enable_parameter_encoding,
            extra_args=compiler_extra_args,
        )
    except ImporterNotFoundError as exc:
        raise typer.BadParameter(str(exc), param_hint="'--framework'") from None
    except CompilerError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None


@app.command(name="dump-profile")
def dump_profile_command(
    input_path: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to iree_compiler_profile.json.",
    ),
    max_rows: int = typer.Option(
        30, min=0, help="Maximum timing rows, including the root; 0 means unlimited."
    ),
    max_depth: int = typer.Option(
        3, min=0, help="Maximum nesting depth; 0 shows only the root."
    ),
) -> None:
    """Show a profile timing tree with the slowest regions first at each level."""
    report = dump_profile(input_path, max_rows=max_rows, max_depth=max_depth)
    typer.echo(report)


app.command(
    name="create-host-cpu-config",
    help="Generate a static CPU backend configuration JSON for the current host.",
)(_create_host_cpu_configuration_json_cli)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
