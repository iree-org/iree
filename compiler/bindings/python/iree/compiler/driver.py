# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import contextlib
import logging
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pluggy
from dacite import DaciteError
from iree.compiler._env import CompilerEnvHelper
from iree.compiler.backends import BackendConfig, BackendConfigRegistry, DefaultBackends
from iree.compiler.exceptions import (
    BackendConfigNotFoundError,
    CompilerDriverError,
    CompilerError,
    CompilerInputError,
)
from iree.compiler.importer import get_importer_from_enum
from iree.compiler.profiling import ProfileLevel, profiling_region, profiling_session
from iree.compiler.tools.binaries import CompilerToolError
from iree.compiler.tools.encode_parameters import (
    EncodeParametersError,
    EncodeParametersTimeoutError,
)
from iree.compiler.tools.run_iree_opt import (
    create_compile_flags_for,
    dump_ir_with_iree_opt,
)
from iree.core.result import CompileResult, ImportResult

__all__ = ["compile", "import_model"]

logger = logging.getLogger(__name__)


@dataclass
class _CompileArgs:
    """
    Options for model compilation.

    extra_args: extra arguments to be forwarded to the iree-compile command line
    print_ir_before_all: if True, print IR before each pass
    print_ir_after_all: if True, print IR after each pass
    dump_compilation_phases_to: dump IR at end of each compilation phase to specified dir
    elide_weights: elide weights with more than the specified number (N) of elements from the dumped IR
                   (elide ElementAttrs >= N elements, elide resource strings >= 8*N characters)
    print_debug_info: if True, print debug locations into the dumped IR
    """

    extra_args: list[str] = field(default_factory=list)
    print_ir_before_all: bool = False
    print_ir_after_all: bool = False
    dump_compilation_phases_to: str | None = None
    elide_weights: int | None = None
    dump_pass_pipeline: bool = False
    print_debug_info: bool = False
    profile: ProfileLevel = ProfileLevel.OFF

    def resolve_paths(self) -> None:
        """Resolve path fields so they survive a later chdir."""
        if self.dump_compilation_phases_to is not None:
            self.dump_compilation_phases_to = str(
                Path(self.dump_compilation_phases_to).resolve()
            )

    def update_from_env(self) -> None:
        """
        Update fields from environment variables, overrides existing values
        """

        self.dump_compilation_phases_to = (
            CompilerEnvHelper.get_dump_compilation_phases_to(
                self.dump_compilation_phases_to
            )
        )
        if self.dump_compilation_phases_to:
            self.dump_compilation_phases_to = str(
                Path(self.dump_compilation_phases_to).resolve()
            )

        self.elide_weights = CompilerEnvHelper.get_elide_weights(self.elide_weights)

        self.dump_pass_pipeline = CompilerEnvHelper.get_enable_dump_pass_pipeline(
            self.dump_pass_pipeline
        )

        self.print_debug_info = CompilerEnvHelper.get_print_debug_info(
            self.print_debug_info
        )

        self.profile = CompilerEnvHelper.get_profile(self.profile)

    def get_comp_flags(self) -> list[str]:
        """Return the flags to pass to the compiler"""
        args = self.extra_args.copy()
        if self.dump_compilation_phases_to is not None:
            args.append(
                f"--dump-compilation-phases-to={self.dump_compilation_phases_to}"
            )
        return args + create_compile_flags_for(
            print_ir_before_all=self.print_ir_before_all,
            print_ir_after_all=self.print_ir_after_all,
            elide_weights=self.elide_weights,
            dump_pass_pipeline=self.dump_pass_pipeline,
            print_debug_info=self.print_debug_info,
        )


def _run_importer(
    model: Any,
    comp_args: _CompileArgs,
    example_args: tuple[Any, ...] | None,
    dynamic_shapes: dict[str, Any] | None,
    importer_name: str,
    pm: pluggy.PluginManager | None,
    output_dir: Path,
    workdir: Path | None = None,
    externalize_parameters: bool = False,
) -> ImportResult:
    """Drive an importer plugin with already-resolved ``_CompileArgs``."""
    factory = get_importer_from_enum(importer_name, pm)

    importer = factory(
        output_dir=output_dir,
        workdir=workdir,
        externalize_parameters=externalize_parameters,
    )
    importer.set_dump_compilation_phases_to(comp_args.dump_compilation_phases_to)
    importer.set_elide_weights(comp_args.elide_weights)
    importer.set_print_debug_info(comp_args.print_debug_info)

    start = time.perf_counter()
    with profiling_region(f"import [{importer_name}]"):
        result = importer.import_model(model, example_args, dynamic_dims=dynamic_shapes)
    end = time.perf_counter()
    logger.info(
        f"Imported model using {importer_name} importer in {end - start:.2f} seconds"
    )
    with profiling_region("save import artifact"):
        result.save(importer.output_dir)
    return result


def _compile_impl(
    model: Any,
    example_args: tuple[Any, ...] | None,
    dynamic_shapes: dict[str, Any] | None,
    output_dir: Path,
    framework: str,
    backend_config: Path,
    enable_parameter_encoding: bool,
    pm: pluggy.PluginManager | None,
    workdir: Path,
    comp_args: _CompileArgs,
) -> CompileResult:
    logger.info(
        f"Compiling model using {framework} with backend configuration {backend_config}"
    )
    try:
        backend = BackendConfig(backend_config)
    except (
        FileNotFoundError,
        IsADirectoryError,
        DaciteError,
        ValueError,
        KeyError,
    ) as exc:
        raise CompilerInputError(
            f"Could not load backend configuration '{backend_config}': {exc}"
        ) from exc

    # Keeping the weights out of the IR is only safe when the encoder will fold
    # them back in, and only for a pipeline that can compile IR referencing an
    # archive. The encoder hoists the parameters on its own either way, so a
    # pipeline that needs the values in the module still gets encoded.
    supports_external_parameters = backend.compile_config.supports_external_parameters
    externalize_parameters = enable_parameter_encoding and supports_external_parameters
    if enable_parameter_encoding and not supports_external_parameters:
        logger.info(
            f"Backend configuration {backend_config} cannot compile external "
            "parameters, importing the weights into the module and encoding "
            "them from there"
        )

    if comp_args.dump_compilation_phases_to is not None:
        Path(comp_args.dump_compilation_phases_to).mkdir(parents=True, exist_ok=True)
    if comp_flags := comp_args.get_comp_flags():
        backend.add_additional_flags(comp_flags)
    backend.set_print_debug_info(comp_args.print_debug_info)

    # Convert str to Path if needed
    if isinstance(model, str):
        model = Path(model)

    import_result: ImportResult | None = None
    if isinstance(model, ImportResult):
        # Already-imported artifact handed in directly: reuse it.
        import_result = model
        mlir_input: Path = import_result.imported_model
    elif isinstance(model, Path) and ImportResult.is_metadata(model):
        # Path to an import-artifact metadata.json: load and reuse.
        try:
            import_result = ImportResult.load(model)
        except (FileNotFoundError, IsADirectoryError, DaciteError, ValueError) as exc:
            raise CompilerInputError(
                f"Could not load import metadata '{model}': {exc}"
            ) from exc
        mlir_input = import_result.imported_model
    elif isinstance(model, Path) and model.suffix in [".mlir", ".mlirbc"]:
        mlir_input = model
        if comp_args.dump_compilation_phases_to is not None:
            try:
                dump_ir_with_iree_opt(
                    input=mlir_input,
                    output_name="import.10.input-ir.mlir",
                    dump_dir=comp_args.dump_compilation_phases_to,
                    elide_weights=comp_args.elide_weights,
                    print_ir_before_all=comp_args.print_ir_before_all,
                    print_ir_after_all=comp_args.print_ir_after_all,
                    dump_pass_pipeline=comp_args.dump_pass_pipeline,
                    print_debug_info=comp_args.print_debug_info,
                )
            except subprocess.CalledProcessError as exc:
                raise CompilerDriverError(
                    f"iree-opt failed to dump the input IR for {mlir_input}: {exc}",
                    framework=framework,
                    backend=backend_config,
                ) from exc
    else:
        # When invoked from compile, the importer's artifact is intermediate;
        # route its output through ``workdir`` so the final ``output_dir`` only
        # ends up holding the vmfb + metadata + carried-over side artifacts.
        import_result = _run_importer(
            model,
            comp_args,
            example_args,
            dynamic_shapes,
            backend.get_importer_name(framework),
            pm,
            output_dir=workdir,
            externalize_parameters=externalize_parameters,
        )
        mlir_input = import_result.imported_model

    encoded_irpa: Path | None = None
    vmfb_path = output_dir / "model.vmfb"
    input_irpa = import_result.input_irpa if import_result is not None else None

    # A pre-imported artifact already made both choices, so neither can be
    # taken back here: the values are out of the IR and only the encoder folds
    # them back into a self-contained artifact.
    if input_irpa is not None and not enable_parameter_encoding:
        raise CompilerInputError(
            f"{mlir_input} keeps its parameters in {input_irpa} and only the "
            "parameter encoder can fold them back in, but this compile runs "
            "without it. Compile with parameter encoding enabled, or import "
            "the model again with the parameters in the module."
        )
    if input_irpa is not None and not supports_external_parameters:
        raise CompilerInputError(
            f"{mlir_input} keeps its parameters in {input_irpa}, which "
            f"{backend_config} cannot compile: its pipeline needs the values in "
            "the module. Import the model again with the parameters in the "
            "module, the encoder picks them up from there."
        )

    start = time.perf_counter()
    with profiling_region("backend compile"):
        if enable_parameter_encoding:
            try:
                encoded_irpa = backend.compile_with_parameter_encoding(
                    input_file=mlir_input,
                    output_file=vmfb_path,
                    input_irpa=input_irpa,
                )
            except (EncodeParametersError, EncodeParametersTimeoutError) as exc:
                raise CompilerDriverError(
                    f"Encoding the parameters of {mlir_input} failed: {exc}",
                    framework=framework,
                    backend=backend_config,
                ) from exc
            if input_irpa is not None:
                # The encoder consumed the input parameter archive.
                input_irpa.unlink(missing_ok=True)
        else:
            backend.compile(input_file=mlir_input, output_file=vmfb_path)
    end = time.perf_counter()
    logger.info(f"Compiled model in {end - start:.2f} seconds")

    final_import_config = (
        import_result.import_config.copy_to(output_dir)
        if import_result is not None
        else None
    )

    result = CompileResult(
        vmfb=vmfb_path,
        compile_config=backend.compile_config,
        import_config=final_import_config,
        encoded_irpa=encoded_irpa,
        entry_function_name=(
            import_result.entry_function_name if import_result is not None else None
        ),
    )
    result.save(output_dir)
    return result


def _effective_profile_level(level: ProfileLevel, workdir: Path | None) -> ProfileLevel:
    """Drop profiling when its report would land in a temporary workdir.

    ``IREE_COMPILER_PROFILE`` is a process-wide switch, so callers that never pass a
    workdir have to keep compiling when it is set rather than fail.
    """
    if level == ProfileLevel.OFF or workdir is not None:
        return level
    if CompilerEnvHelper.get_workdir(None) is not None:
        return level
    logger.warning(
        "Profiling is enabled but no persistent workdir was given, so "
        "iree_compiler_profile.json would be removed along with the temporary "
        "workdir. Pass workdir= or set IREE_COMPILER_WORKDIR to collect a profile."
    )
    return ProfileLevel.OFF


@contextlib.contextmanager
def resolved_workdir(workdir: Path | None) -> Iterator[Path]:
    """Yield the directory used for intermediate compilation artifacts.

    When no workdir is provided (the ``workdir`` argument is ``None`` and the
    ``IREE_COMPILER_WORKDIR`` environment variable is unset) a temporary directory is
    created and removed on exit.
    """
    # The yielded path is always absolute: compile() chdirs into it and the
    # importer writes to it, so a relative path would break after the chdir.
    resolved = CompilerEnvHelper.get_workdir(str(workdir) if workdir else None)
    if resolved is None:
        with tempfile.TemporaryDirectory(prefix="iree-compiler-workdir-") as tmp:
            yield Path(tmp).resolve()
        return
    resolved_path = Path(resolved)
    resolved_path.mkdir(parents=True, exist_ok=True)
    yield resolved_path.resolve()


def _normalize_backend_config(
    backend_config: DefaultBackends | str | Path,
) -> Path:
    """
    Normalize the backend_config input to a resolved Path

    If provided as a string first check if it is a known backend in the
    registry, if not treat it as a file path.
    """
    if isinstance(backend_config, Path):
        return backend_config.absolute()
    elif isinstance(backend_config, DefaultBackends):
        return backend_config.path().absolute()
    try:
        return BackendConfigRegistry.get_path(backend_config).absolute()
    except BackendConfigNotFoundError as e:
        path = Path(backend_config).absolute()
        if not path.is_file():
            raise CompilerInputError(
                f"Backend configuration '{backend_config}' not found as a registered backend or as a file path."
            ) from e
        return path


def compile(
    model: Any,
    example_args: tuple[Any, ...] | None = None,
    dynamic_shapes: dict[str, Any] | None = None,
    framework: str = "torch",
    backend_config: DefaultBackends | str | Path = DefaultBackends.HOST_CPU,
    enable_parameter_encoding: bool = False,
    pm: pluggy.PluginManager | None = None,
    *,
    output_dir: Path,
    workdir: Path | None = None,
    **compiler_args,
) -> CompileResult:
    """
    Compile ``model`` using the requested framework importer and backend.

    Import a framework model if needed, compile it with the selected backend,
    and save the result and its metadata in ``output_dir``.

    Args:
        model: An in-memory model, an MLIR file, an ImportResult, or the path
            to its metadata.json. Compilation with parameter encoding consumes
            the imported artifact's external parameter archive, if present.
        example_args: A tuple of input tensors or values that the model expects
            that will be passed to the importer.
            Please use the corresponding framework's tensor representation.
        dynamic_shapes: Mapping of dynamic dimension annotations to be used
            during import.
        output_dir: Directory where compile artifacts (model.vmfb,
            metadata.json, and optional irpa files) will be written.
        framework: Name of the importer plugin (for example ``"torch"`` or
            ``"onnx"``).
        backend_config: Enum entry from ``DefaultBackends`` or the path to a
            custom backend configuration JSON file.
        enable_parameter_encoding: Whether to run the parameter encoder, which
            writes the weights into an encoded ``.irpa`` alongside the vmfb.
            It also lets the importer keep the weights out of the IR, unless
            the backend configuration declares
            ``supports_external_parameters: false``, in which case they are
            imported into the module and encoded from there.
        pm: Optional ``pluggy.PluginManager`` pre-configured with importer
            plugins. Installed importer plugins are discovered on first use when omitted.
        workdir: Directory for intermediate compilation artifacts. When not
            specified, a temporary directory is created and removed once
            compilation finishes. The ``IREE_COMPILER_WORKDIR`` environment variable
            overrides this argument.
        **compiler_args: Compiler options: extra_args, print_ir_before_all,
            print_ir_after_all, dump_compilation_phases_to, elide_weights,
            dump_pass_pipeline, print_debug_info, and profile.

    Returns:
        A ``CompileResult`` which contains filesystem paths to the
        compiled vmfb and optional irpa artifacts.
    """
    try:
        # Resolve paths before changing directory
        if isinstance(model, (str, Path)):
            model = Path(model).resolve()
        backend_path = _normalize_backend_config(backend_config)
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Resolve compiler args
        comp_args = _CompileArgs(**compiler_args)
        comp_args.update_from_env()
        comp_args.profile = _effective_profile_level(comp_args.profile, workdir)

        # Move to the working directory that was created for the compilation but
        # keep track of the original. A temporary workdir is removed on exit.
        with (
            resolved_workdir(workdir) as workdir_path,
            profiling_session(
                level=comp_args.profile,
                workdir=workdir_path,
                name="iree.compiler.driver.compile",
            ),
            contextlib.chdir(workdir_path),
        ):
            return _compile_impl(
                model,
                example_args,
                dynamic_shapes,
                output_dir,
                framework,
                backend_path,
                enable_parameter_encoding,
                pm,
                workdir_path,
                comp_args,
            )
    except (CompilerError, CompilerToolError):
        raise
    except Exception as exc:
        exc.add_note(
            f"in iree.compiler.driver.compile(framework={framework!r}, backend={backend_config!s})"
        )
        raise


def import_model(
    model: Any,
    example_args: tuple[Any, ...] | None = None,
    dynamic_shapes: dict[str, Any] | None = None,
    framework: str = "torch",
    externalize_parameters: bool = False,
    pm: pluggy.PluginManager | None = None,
    *,
    output_dir: Path,
    workdir: Path | None = None,
    **compiler_args,
) -> ImportResult:
    """Run an importer plugin and write its artifact to ``output_dir``.

    The artifact directory will contain ``imported_model.mlirbc``,
    ``metadata.json``, and any other artifacts the importer produced.

    The returned :class:`ImportResult` is a valid ``model`` argument for
    :func:`compile` — handing it back lets you compile a previously
    imported model without re-running the importer.

    Args:
        model: In-memory object understood by the importer registered under
            ``framework`` (e.g. a ``torch.nn.Module`` for ``"torch"``, bytes
            or a Path for ``"onnx"``).
        example_args: Tuple of inputs in the framework's tensor representation,
            passed to the importer.
        dynamic_shapes: Mapping of dynamic dimension annotations.
        framework: Name of the importer plugin (``"torch"``, ``"onnx"``, ...).
        externalize_parameters: Whether to keep the weights out of the IR and
            write them to an archive beside it, which importers that can do so
            honor. Only the parameter encoder folds the values back into a
            self-contained artifact, so such an artifact has to be compiled
            with ``enable_parameter_encoding`` and on a backend whose pipeline
            can compile external parameters.
        pm: Optional ``pluggy.PluginManager`` pre-configured with importer
            plugins. Installed plugins are discovered on first use when omitted.
        output_dir: Directory where the import artifact will be written.
        workdir: Directory for intermediate scratch files (pre-iree-opt IR,
            dump-stage MLIR). Defaults to a tempdir when omitted; the
            ``IREE_COMPILER_WORKDIR`` environment variable overrides this argument.
        **compiler_args: Compiler options as accepted by compile().

    Returns:
        An ``ImportResult`` describing the artifact on disk.
    """
    if isinstance(model, (str, Path)):
        model = Path(model).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    comp_args = _CompileArgs(**compiler_args)
    comp_args.update_from_env()
    comp_args.profile = _effective_profile_level(comp_args.profile, workdir)

    with (
        resolved_workdir(workdir) as workdir_path,
        profiling_session(
            level=comp_args.profile,
            workdir=workdir_path,
            name="iree.compiler.driver.import_model",
        ),
    ):
        return _run_importer(
            model,
            comp_args,
            example_args,
            dynamic_shapes,
            framework,
            pm,
            output_dir=output_dir,
            workdir=workdir_path,
            externalize_parameters=externalize_parameters,
        )
