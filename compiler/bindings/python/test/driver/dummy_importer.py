# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Importer doubles and backend stand-ins shared by the driver tests."""

from pathlib import Path
from typing import Any

from iree.compiler.importer import Importer
from iree.core.config import CompileConfig
from iree.core.result import ImportResult
from iree.core.plugins import hookimpl

DUMMY_COMPILE_CONFIG = CompileConfig(
    target_device=["local"],
    drivers=["local-task"],
)

DUMMY_COMPILE_CONFIG_WITHOUT_EXTERNAL_PARAMETERS = CompileConfig(
    target_device=["local"],
    drivers=["local-task"],
    supports_external_parameters=False,
)


class DummyImporter(Importer):
    """Concrete importer used by tests via the real plugin-manager pipeline.

    Writes a placeholder mlirbc so ``import_model`` succeeds, and records
    the most recent instance so tests can inspect the kwargs that
    ``driver.compile`` / ``driver.import_model`` forwarded into the importer.
    """

    FRAMEWORK = "driver-test"
    last_instance: "DummyImporter | None" = None

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        DummyImporter.last_instance = self

    def import_model(
        self,
        model: Any,
        inputs: tuple[Any, ...] | None,
        dynamic_dims: dict[str, dict[int, Any]] | None = None,
    ) -> ImportResult:
        self.imported_model.parent.mkdir(parents=True, exist_ok=True)
        self.imported_model.write_bytes(b"dummy-ir")
        return self._build_import_result()


class DummyExternalWeightsImporter(DummyImporter):
    """Importer that keeps weights out of the IR when the compile will encode
    parameters, writing them to a scratch archive beside its output instead."""

    FRAMEWORK = "dummy-external"

    def import_model(
        self,
        model: Any,
        inputs: tuple[Any, ...] | None,
        dynamic_dims: dict[str, dict[int, Any]] | None = None,
    ) -> ImportResult:
        super().import_model(model, inputs, dynamic_dims)
        if self._externalize_parameters:
            archive = self.workdir / "weights.irpa"
            archive.write_bytes(b"weights")
            self.input_irpa = archive
        return self._build_import_result()


class DummyImporterPlugin:
    @hookimpl
    def add_importer(self) -> dict[str, type[DummyImporter]]:
        return {
            DummyImporter.FRAMEWORK: DummyImporter,
            DummyExternalWeightsImporter.FRAMEWORK: DummyExternalWeightsImporter,
        }


def write_dummy_vmfb(*args, **kwargs) -> None:
    output_file = kwargs.get("output_file", args[1] if len(args) > 1 else None)
    assert output_file is not None
    Path(output_file).write_bytes(b"dummy_compiled_model")


def write_parameter_encoding_artifacts(*args, **kwargs) -> Path:
    output_file = kwargs.get("output_file", args[1] if len(args) > 1 else None)
    assert output_file is not None
    Path(output_file).write_bytes(b"dummy_compiled_model")
    encoded_irpa = Path(output_file).parent / "output.irpa"
    encoded_irpa.write_bytes(b"encoded")
    return encoded_irpa
