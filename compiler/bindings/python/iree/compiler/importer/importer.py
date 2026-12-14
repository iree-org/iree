# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import abc
import logging
import shutil
from pathlib import Path
from typing import Any, ClassVar, NoReturn

from iree.compiler.ir import Context, Module, Operation
from iree.compiler.tools.run_iree_opt import (
    dump_ir_with_iree_opt,
    run_iree_opt_with_flags,
)
from iree.core.config import ImportConfig
from iree.core.result import ImportResult

logger = logging.getLogger(__name__)


class Importer(abc.ABC):
    FRAMEWORK: ClassVar[str]

    def __init__(
        self,
        *,
        output_dir: Path | str,
        workdir: Path | str | None = None,
        externalize_parameters: bool = False,
    ) -> None:
        # ``output_dir`` is where the importer writes its artifact
        # ``workdir`` is for intermediate scratch (pre-iree-opt IR, ...).
        # if workdir is not set it will default to the output dir
        #
        # ``externalize_parameters`` asks the importer to keep weights out of
        # the IR and write them to an archive instead. Compilation sets it when
        # it will encode parameters and the backend pipeline can compile
        # external parameters, since the encoder is what folds the values back
        # into a self-contained artifact.
        self.output_dir = Path(output_dir)
        self.workdir = Path(workdir or output_dir)
        self.imported_model: Path = self.output_dir / "imported_model.mlirbc"
        self.ir_before_iree_opt: Path = self.workdir / "ir_before_iree_opt.mlirbc"
        # The parameter archive the IR references, set by importers that
        # externalize weights instead of inlining them.
        self.input_irpa: Path | None = None
        self.loaded_model = None
        self._dump_compilation_phases_to: Path | None = None
        self._elide_weights: int | None = None
        self._print_debug_info: bool = False
        self._externalize_parameters: bool = externalize_parameters
        self.import_config: ImportConfig = ImportConfig(framework=self.FRAMEWORK)

    def _raise_import_error(
        self, message: str, error_type: type[Exception] = ValueError
    ) -> NoReturn:
        raise error_type(f"{self.__class__.__name__}: {message}")

    @abc.abstractmethod
    def import_model(
        self,
        model: Any,
        inputs: tuple[Any, ...] | None,
        dynamic_dims: dict[str, dict[int, Any]] | None = None,
    ) -> ImportResult:
        """
        Import a model from a target framework to the IREE compatible MLIR format.

        Args:
            model: A model object from a target framework. (e.g., PyTorch, TensorFlow,
                ONNX). See the individual framework importer's for more details.
            inputs: A tuple of input tensors or values that the model expects. Please
                use the corresponding framework's tensor representation.
            dynamic_dims: A list of dimensions that can change dynamically during
                execution. Example for torch:  {"x1": {0: batch}, "x2": {0: batch}}
        Returns:
            The ``ImportResult`` describing the imported model. The artifact
                itself is saved under ``self.imported_model``.
        """
        ...

    def get_model_location(self) -> Path:
        assert self.imported_model.exists()
        return self.imported_model

    def _build_import_result(
        self, entry_function_name: str | None = None
    ) -> ImportResult:
        """
        Build the ``ImportResult`` describing the imported model.

        ``entry_function_name`` is the single entry function resolved at import
        time, or ``None`` when the framework does not define one.
        """
        assert self.imported_model.exists()
        return ImportResult(
            imported_model=self.imported_model,
            import_config=self.import_config,
            input_irpa=self.input_irpa,
            entry_function_name=entry_function_name,
        )

    def get_model_as_operation(self) -> Operation:
        """
        Parses the model from a file internally saved by the importer
        The loaded model is cached to prevent re-parsing
        """
        if self.loaded_model is None:
            assert self.imported_model.exists()
            with Context():
                self.loaded_model = Module.parseFile(str(self.imported_model)).operation

        return self.loaded_model

    def set_dump_compilation_phases_to(self, dump_dir: str | Path | None) -> None:
        """
        Configure an optional directory for import-stage IR dumps.

        When set, ``dump_stage_text`` and ``dump_stage_ir_file`` write
        ``<stage_name>.mlir`` files into this directory. The caller is
        responsible for supplying valid and collision-free stage names.
        """
        if dump_dir is None:
            self._dump_compilation_phases_to = None
            suffix = ".mlirbc"
        else:
            self._dump_compilation_phases_to = Path(dump_dir)
            self._dump_compilation_phases_to.mkdir(parents=True, exist_ok=True)
            # Use text MLIR for better source locations when dumping.
            suffix = ".mlir"

        self.ir_before_iree_opt = self.ir_before_iree_opt.with_suffix(suffix)
        self.imported_model = self.imported_model.with_suffix(suffix)

    def set_elide_weights(self, elide_weights: int | None) -> None:
        """Configure optional elision of large weights in dumped IR."""
        self._elide_weights = elide_weights

    def set_print_debug_info(self, print_debug_info: bool) -> None:
        """Configure whether dumped IR carries debug locations."""
        self._print_debug_info = print_debug_info

    def dump_stage_text(self, stage_name: str, mlir_text: str) -> Path | None:
        """
        Dump MLIR text for ``stage_name``, note this does not respect
        elision of large weights, but allows to dump IR that is not supported
        by iree-opt (e.g. due to missing dialects)
        """
        if self._dump_compilation_phases_to is None:
            return None
        destination = self._dump_compilation_phases_to / f"{stage_name}.mlir"
        destination.write_text(mlir_text)
        return destination

    def dump_stage_ir_file(self, stage_name: str, source: Path | str) -> Path | None:
        """
        Dump an IR file for ``stage_name`` as text MLIR.

        Text ``.mlir`` files are copied verbatim because they may use custom
        assembly from dialects that iree-opt cannot parse. Dumping options
        are not applied to these copies. Bytecode ``.mlirbc`` files still
        need iree-opt to convert them to text.
        """
        if self._dump_compilation_phases_to is None:
            return None
        if Path(source).suffix == ".mlir":
            destination = self._dump_compilation_phases_to / f"{stage_name}.mlir"
            shutil.copy(source, destination)
            if self._elide_weights is not None or self._print_debug_info:
                logger.warning(
                    "Copied text IR to %s without processing it with iree-opt; "
                    "dumping options elide_weights=%s and print_debug_info=%s "
                    "are not applied. Weights and debug locations are preserved "
                    "as they appear in the source.",
                    destination,
                    self._elide_weights,
                    self._print_debug_info,
                )
            return destination
        return dump_ir_with_iree_opt(
            input=Path(source),
            output_name=f"{stage_name}.mlir",
            dump_dir=self._dump_compilation_phases_to,
            elide_weights=self._elide_weights,
            print_debug_info=self._print_debug_info,
            extra_args=["--allow-unregistered-dialect"],
        )

    def save_model_as(self, destination: Path) -> None:
        """
        Saves the model to an mlir or mlirbc file, the destination needs to have one of these two extensions.
        Conversion to assembly happens if caller want's to save to an mlir file
        """
        # Create parent directory if not there
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix == ".mlir":
            run_iree_opt_with_flags(
                input=self.imported_model,
                output=destination,
                elide_weights=self._elide_weights,
            )
        elif destination.suffix == ".mlirbc":
            shutil.copy(self.imported_model, destination)
        else:
            raise ValueError(
                f"You can only copy the imported model to an mlir or mlirbc file, file suffix passed {destination.suffix}"
            )
