# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import logging
import platform
import re
import subprocess

logger = logging.getLogger(__name__)


def get_target_triple() -> str:
    uname = platform.uname()
    os_name, proc_name = uname.system, uname.machine
    if os_name == "Darwin":
        kernel_version = uname.release
        target_triple = f"{proc_name}-apple-darwin{kernel_version}"
    elif os_name == "Linux":
        target_triple = f"{proc_name}-linux-gnu"
    elif os_name == "Windows":
        arch = proc_name.lower()
        arch = {"amd64": "x86_64", "arm64": "aarch64", "x86": "i686"}.get(arch, arch)
        target_triple = f"{arch}-pc-windows-msvc"
    else:
        raise ValueError(f"cannot determine a target triple for {os_name!r}")
    logger.debug("Target triple found: %s", target_triple)
    return target_triple


def get_iree_cpuinfo_target_features() -> set[str]:
    """Run `iree-cpuinfo` and return the enabled CPU feature flags."""
    try:
        result = subprocess.run(
            ["iree-cpuinfo"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("`iree-cpuinfo` executable not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip()
        raise RuntimeError(f"`iree-cpuinfo` failed: {stderr}") from exc
    flags = set()
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        parts = line.split()
        if len(parts) != 2:
            logger.warning(f"Unable to parse cpuinfo line: {repr(raw_line)}")
            continue
        feature, enabled_flag = parts[0], parts[1]
        if enabled_flag == "1":
            flags.add(feature)
    return flags


def get_clang_target_features() -> set[str]:
    """Run clang with `-march=native -###` and return the supported target features (uses probing through llvm)."""

    CLANG_FEATURE_PATTERN = re.compile(r'"-target-feature"\s+"\+([^"]+)"')
    CLANG_CMD = ["clang", "-E", "-", "-march=native", "-###"]

    try:
        result = subprocess.run(
            CLANG_CMD,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("`clang` executable not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        output = (exc.stdout or "").strip()
        raise RuntimeError(
            "`clang -E - -march=native -###` failed" + (f": {output}" if output else "")
        ) from exc

    features = set()
    for feature in CLANG_FEATURE_PATTERN.findall(result.stdout):
        features.add(feature)
    logger.debug(f"clang target features detected: {sorted(features)}")
    return features
