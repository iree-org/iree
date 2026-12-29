# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Fixtures shared by the compile tests."""

from pathlib import Path

import pluggy
import pytest
from iree.compiler.importer import registry
from iree.core.plugins import create_plugin_manager

from dummy_importer import (
    DummyImporter,
    DummyImporterPlugin,
)


@pytest.fixture
def dummy_plugin_manager() -> pluggy.PluginManager:
    """A pluggy manager exposing ``DummyImporter`` under framework ``"driver-test"``."""
    DummyImporter.last_instance = None
    pm = create_plugin_manager(registry)
    pm.register(DummyImporterPlugin())
    return pm


@pytest.fixture
def get_model_mlir_path(tmp_path: Path) -> Path:
    model = tmp_path / "model.mlir"
    model.write_text(
        """func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %r = arith.addf %a, %b : tensor<4xf32>
  return %r : tensor<4xf32>
}
"""
    )
    return model
