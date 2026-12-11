# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import logging
import platform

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
