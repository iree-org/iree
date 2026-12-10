# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""JSON wall-clock profiling for IREE compilation phases and MLIR passes."""

import contextlib
import dataclasses
import io
import json
import logging
import sys
import time
from collections.abc import Iterator
from enum import IntEnum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ProfileLevel",
    "ProfileNode",
    "Profiler",
    "capture_mlir_timing",
    "get_profiler",
    "mlir_timing_flags",
    "profiling_region",
    "profiling_session",
]


class ProfileLevel(IntEnum):
    """Profiling detail selected by the driver's ``profile`` option or ``IREE_COMPILER_PROFILE``."""

    OFF = 0
    PHASES = 1
    PASSES = 2


# MLIR adds these two synthetic roll-up rows to every timing report.
_MLIR_SYNTHETIC_NAMES = frozenset({"Rest", "Total"})


@dataclasses.dataclass
class ProfileNode:
    """A single timed region and the regions nested inside it."""

    name: str
    wall: float = 0.0
    children: list["ProfileNode"] = dataclasses.field(default_factory=list)

    def add(self, child: "ProfileNode") -> "ProfileNode":
        self.children.append(child)
        return child

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"name": self.name, "wall": round(self.wall, 6)}
        if self.children:
            result["children"] = [c.to_dict() for c in self.children]
        return result


class Profiler:
    """Collect a tree of timed regions for one compilation."""

    def __init__(self, *, level: ProfileLevel = ProfileLevel.OFF) -> None:
        self.level = level
        self.root = ProfileNode("compile")
        self._stack: list[ProfileNode] = [self.root]

    @property
    def enabled(self) -> bool:
        return self.level >= ProfileLevel.PHASES

    @property
    def pass_timings(self) -> bool:
        """Whether MLIR per-pass timings are enabled."""
        return self.level >= ProfileLevel.PASSES

    @contextlib.contextmanager
    def region(self, name: str) -> Iterator[ProfileNode]:
        """Time a region and nest it under the region currently being timed."""
        if not self.enabled:
            yield ProfileNode(name)
            return
        node = self._stack[-1].add(ProfileNode(name))
        self._stack.append(node)
        start = time.perf_counter()
        try:
            yield node
        finally:
            node.wall = time.perf_counter() - start
            self._stack.pop()

    def attach_mlir_timing(
        self, stderr_text: str, node: ProfileNode | None = None
    ) -> str:
        """Attach an MLIR timing report and return remaining diagnostics."""
        report, rest = _split_mlir_timing_json(stderr_text)
        if report is None:
            return rest
        target = node if node is not None else self._stack[-1]
        target.children.extend(_parse_mlir_timing(report))
        return rest


_profiler = Profiler(level=ProfileLevel.OFF)


def get_profiler() -> Profiler:
    return _profiler


@contextlib.contextmanager
def profiling_session(
    *, level: ProfileLevel, workdir: Path, name: str = "compile"
) -> Iterator[Profiler]:
    """Profile one compilation and write ``workdir/iree_compiler_profile.json``."""
    global _profiler
    previous = _profiler
    _profiler = Profiler(level=level)
    _profiler.root.name = name
    start = time.perf_counter()
    try:
        yield _profiler
    finally:
        _profiler.root.wall = time.perf_counter() - start
        current, _profiler = _profiler, previous
        if current.enabled:
            _write_report(current.root, workdir)


@contextlib.contextmanager
def profiling_region(name: str) -> Iterator[ProfileNode]:
    """Shorthand for ``get_profiler().region(...)``."""
    with get_profiler().region(name) as node:
        yield node


def mlir_timing_flags() -> list[str]:
    """Return MLIR JSON timing flags when pass profiling is enabled."""
    if not get_profiler().pass_timings:
        return []
    return [
        "--mlir-timing",
        "--mlir-timing-display=tree",
        "--mlir-output-format=json",
    ]


@contextlib.contextmanager
def capture_mlir_timing(node: ProfileNode | None = None) -> Iterator[None]:
    """Capture an IREE binding's timing report while preserving diagnostics."""
    if not get_profiler().pass_timings:
        yield
        return
    buffer = io.StringIO()
    real_stderr = sys.stderr
    try:
        with contextlib.redirect_stderr(buffer):
            yield
    finally:
        rest = get_profiler().attach_mlir_timing(buffer.getvalue(), node)
        if rest.strip():
            real_stderr.write(rest)


def _write_report(root: ProfileNode, workdir: Path) -> None:
    destination = workdir / "iree_compiler_profile.json"
    with destination.open("w") as report_file:
        json.dump(root.to_dict(), report_file, indent=2)
    logger.info(f"Profile written to {destination}")


def _find_mlir_timing_lines(lines: list[str]) -> tuple[int, int] | None:
    """Locate the line range spanning MLIR's JSON timing array.

    MLIR prints the report as a bare ``[``/``]`` pair on their own lines after
    any diagnostics, so the last such pair is the report and a ``[`` in earlier
    tool output cannot shift the range. A ``[`` in *trailing* output can, which
    is why an inverted range is rejected rather than left to fail as a parse of
    the empty string.
    """
    open_at = close_at = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "[":
            open_at = index
        elif stripped == "]" and open_at is not None:
            close_at = index
    if open_at is None or close_at is None or open_at > close_at:
        return None
    return open_at, close_at


def _split_mlir_timing_json(text: str) -> tuple[list[Any] | None, str]:
    """Split an MLIR JSON timing report from surrounding diagnostics."""
    lines = text.splitlines(keepends=True)
    bounds = _find_mlir_timing_lines(lines)
    if bounds is None:
        return None, text
    open_at, close_at = bounds
    try:
        report = json.loads("".join(lines[open_at : close_at + 1]))
    except json.JSONDecodeError as e:
        logger.debug(f"Could not parse MLIR timing report: {e}")
        return None, text
    if not isinstance(report, list):
        return None, text
    return report, "".join(lines[:open_at] + lines[close_at + 1 :])


def _parse_mlir_timing(entries: list[Any]) -> list[ProfileNode]:
    """Convert MLIR's JSON timer entries into ``ProfileNode`` children."""
    nodes: list[ProfileNode] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        # MLIR terminates every child list with a nameless ``{}`` entry.
        if not isinstance(name, str) or name in _MLIR_SYNTHETIC_NAMES:
            continue
        wall = entry.get("wall")
        node = ProfileNode(
            name=name, wall=float(wall["duration"]) if isinstance(wall, dict) else 0.0
        )
        children = entry.get("passes")
        if isinstance(children, list):
            node.children = _parse_mlir_timing(children)
        nodes.append(node)
    return nodes
