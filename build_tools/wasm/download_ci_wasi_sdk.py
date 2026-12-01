# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Fetch the pinned Linux x86_64 SDK archive for the CMake and Bazel CI jobs."""

from pathlib import Path
import runpy
import subprocess
import sys

scripts = Path(__file__).resolve().parent
sdk = runpy.run_path(str(scripts / "wasi_sdk_version.bzl"))
destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)
archive = destination / f"wasi-sdk-{sdk['WASI_SDK_VERSION']}-x86_64-linux.tar.gz"
subprocess.run(
    [
        "bash",
        scripts.parent / "scripts/download_github_release.sh",
        "WebAssembly/wasi-sdk",
        sdk["WASI_SDK_LINUX_X86_64_ASSET_ID"],
        sdk["WASI_SDK_SHA256"]["x86_64-linux"],
        archive,
    ],
    check=True,
)
