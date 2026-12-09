# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import tempfile
from pathlib import Path

from iree.compiler.driver import resolved_workdir


def test_resolved_workdir_with_kwarg(tmp_path):
    custom = tmp_path / "custom-workdir"
    with resolved_workdir(custom) as result:
        assert result == custom
        assert result.exists()
    # An explicitly provided workdir is left in place for the caller.
    assert custom.exists()


def test_resolved_workdir_with_env(monkeypatch, tmp_path):
    monkeypatch.setenv("IREE_COMPILER_WORKDIR", str(tmp_path))
    with resolved_workdir(None) as result:
        assert result == tmp_path
        assert result.exists()
    # An env-provided workdir is left in place for the caller.
    assert tmp_path.exists()


def test_resolved_workdir_uses_tempdir_by_default(monkeypatch):
    """With no explicit workdir and no env override, fall back to a tempdir
    so intermediates never leak into the caller's output_dir."""
    monkeypatch.delenv("IREE_COMPILER_WORKDIR", raising=False)

    with resolved_workdir(None) as result:
        assert result.exists()
        assert result.is_dir()
        assert str(result).startswith(str(Path(tempfile.gettempdir()).resolve()))
        assert result.name.startswith("iree-compiler-workdir-")

    # The temporary workdir is removed on exit so it never leaks.
    assert not result.exists()
