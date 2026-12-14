# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Human-readable summaries of compiler profiling reports."""

import json
import math
from pathlib import Path
from typing import Any

from iree.compiler.profiling import ProfileNode


def _parse_node(value: Any) -> ProfileNode:
    """Validate a decoded JSON node and recursively parse its entire subtree."""
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ValueError("each profile node must have a string 'name'")
    wall = value.get("wall")
    if (
        isinstance(wall, bool)
        or not isinstance(wall, (int, float))
        or not math.isfinite(wall)
        or wall < 0
    ):
        raise ValueError(
            f"node {value['name']!r} must have a finite, nonnegative 'wall'"
        )
    children = value.get("children", [])
    if not isinstance(children, list):
        raise ValueError(f"node {value['name']!r} must have a list of 'children'")
    return ProfileNode(value["name"], float(wall), [_parse_node(c) for c in children])


def _load_profile(path: Path) -> ProfileNode:
    """Load and validate a complete profile timing tree from a JSON file."""
    with path.open() as file:
        return _parse_node(json.load(file))


def dump_profile(path: Path, *, max_rows: int, max_depth: int) -> str:
    """Format inclusive timings, sorting siblings by descending wall time.

    The root has depth zero and counts toward ``max_rows``. Zero rows means
    unlimited rows; depth zero shows only the root. Hidden descendants still
    contribute to their ancestors' timings.
    """
    if max_rows < 0 or max_depth < 0:
        raise ValueError("row and depth limits must be nonnegative")
    root = _load_profile(path)
    rows: list[tuple[ProfileNode, int]] = []
    depth_hidden = 0
    row_hidden = 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            depth_hidden += 1
        elif max_rows and len(rows) >= max_rows:
            row_hidden += 1
        else:
            rows.append((node, depth))
        stack.extend(
            (child, depth + 1)
            for child in sorted(node.children, key=lambda child: child.wall)
        )

    lines = [
        "Inclusive wall time; siblings sorted slowest first. Root depth = 0.",
        "Nested timings overlap (MLIR may double-count); do not sum rows.",
        "",
        f"{'Wall (s)':>12}  {'% total':>8}  Region",
    ]
    for node, depth in rows:
        percentage = f"{100 * node.wall / root.wall:.1f}%" if root.wall else "n/a"
        lines.append(f"{node.wall:12.6f}  {percentage:>8}  {'  ' * depth}{node.name}")
    lines.append(
        f"\nShown {len(rows)} rows; hidden by depth: {depth_hidden}, "
        f"by row limit: {row_hidden}."
    )
    return "\n".join(lines)
