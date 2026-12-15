# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from pathlib import Path

from iree.compiler import driver
from iree.compiler.backends import DefaultBackends


def test_compile_mlir_file(get_model_mlir_path, tmp_path: Path):
    """Test that compile can compile MLIR files directly."""
    compiled_model = driver.compile(
        get_model_mlir_path,
        output_dir=tmp_path / "output",
        backend_config=DefaultBackends.HOST_CPU,
    )

    assert compiled_model is not None
    assert compiled_model.vmfb == tmp_path / "output" / "model.vmfb"
    assert compiled_model.vmfb.exists()
