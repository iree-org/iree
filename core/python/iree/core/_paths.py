# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Helpers for the paths held by configuration and result objects."""

import dataclasses
import shutil
from pathlib import Path


def copy_path_into(src: Path, dst_dir: Path) -> Path:
    """Copy a file or directory into ``dst_dir`` and return the copied path."""
    if src.name in ("", ".."):
        # Copying "." or ".." would copy a whole directory tree under no name.
        raise ValueError(f"cannot copy {src!r}: it does not name a file or directory")
    dst = dst_dir / src.name
    if src.resolve() == dst.resolve():
        return dst
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
    return dst


def iter_direct_path_fields(obj: object) -> tuple[tuple[str, Path], ...]:
    """Return the ``(field_name, path)`` pairs for each direct ``Path`` field."""
    assert dataclasses.is_dataclass(obj) and not isinstance(obj, type)
    fields: list[tuple[str, Path]] = []
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name)
        if isinstance(value, Path):
            fields.append((field.name, value))
    return tuple(fields)


def collect_paths(data: object) -> tuple[Path, ...]:
    """Collect every ``Path`` in a nested structure of dicts, lists and tuples.

    Meant for the result of ``dataclasses.asdict``.
    """
    if isinstance(data, Path):
        return (data,)
    if isinstance(data, dict):
        return tuple(path for value in data.values() for path in collect_paths(value))
    if isinstance(data, (list, tuple)):
        return tuple(path for item in data for path in collect_paths(item))
    return ()
