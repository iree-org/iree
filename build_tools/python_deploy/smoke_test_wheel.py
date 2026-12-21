#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Installs the wheel that pip would pick for the running Python and uses it.

Usage: smoke_test_wheel.py {runtime,compiler} WHEEL_DIR

The running Python provides the dependencies of the wheel and `packaging`.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

PACKAGES = {
    "runtime": (
        "iree_base_runtime",
        """
import iree.runtime
iree.runtime.get_device("local-sync")
""",
    ),
    "compiler": (
        "iree_base_compiler",
        """
from iree.compiler import ir, tools
ir.Context()
tools.compile_str(
    "func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {"
    "  %sum = arith.addf %a, %b : tensor<4xf32>"
    "  return %sum : tensor<4xf32>"
    "}",
    target_backends=["vmvx"],
)
""",
    ),
}

GIL_CHECK = """
import sys
import sysconfig
if sysconfig.get_config_var("Py_GIL_DISABLED") and sys._is_gil_enabled():
    sys.exit("The import enabled the GIL of the free-threaded Python.")
"""


def find_wheel(wheel_dir: Path, wheel_prefix: str) -> Path:
    tag_ranks = {tag: rank for rank, tag in enumerate(sys_tags())}
    best_rank = None
    best_wheel = None
    for wheel in sorted(wheel_dir.glob(f"{wheel_prefix}*.whl")):
        wheel_tags = parse_wheel_filename(wheel.name)[3]
        ranks = [tag_ranks[tag] for tag in wheel_tags if tag in tag_ranks]
        if ranks and (best_rank is None or min(ranks) < best_rank):
            best_rank = min(ranks)
            best_wheel = wheel
    if best_wheel is None:
        sys.exit(f"No {wheel_prefix} wheel in {wheel_dir} fits {sys.executable}.")
    return best_wheel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", choices=PACKAGES)
    parser.add_argument("wheel_dir", type=Path)
    args = parser.parse_args()

    wheel_prefix, test = PACKAGES[args.package]
    wheel = find_wheel(args.wheel_dir, wheel_prefix)
    print(f"Smoke test of {wheel.name} with {sys.executable}", flush=True)
    with tempfile.TemporaryDirectory() as work_dir:
        site_dir = Path(work_dir, "site")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-deps",
                "--no-index",
                "--target",
                str(site_dir),
                str(wheel),
            ]
        )
        subprocess.check_call(
            [sys.executable, "-c", test + GIL_CHECK],
            cwd=work_dir,
            env={**os.environ, "PYTHONPATH": str(site_dir)},
        )


if __name__ == "__main__":
    main()
