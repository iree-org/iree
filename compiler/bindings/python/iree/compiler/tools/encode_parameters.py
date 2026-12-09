# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Invoke the parameter encoder shipped with the compiler tools."""

import subprocess
from os import PathLike
from pathlib import Path

from iree.compiler.tools.binaries import find_tool


class EncodeParametersError(Exception):
    """Encoding parameters exception that preserves the command line and error output."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)


class EncodeParametersTimeoutError(Exception):
    """Exception raised if the parameter encoding is cancelled by the user specified timeout."""


def encode_parameters(
    module: PathLike | Path,
    output_path: PathLike | Path,
    input_irpa: PathLike | Path | None = None,
    timeout: float | None = None,
    **kwargs,
) -> None:
    """Run iree-encode-parameters to encode parameters.

    The encoder module carries the constants it hoisted, so it only needs
    archives for parameters the IR references but does not contain.

    Args:
        module: Path to encoder VMFB file.
        output_path: Path to write encoded output IRPA file.
        input_irpa: Parameter archive the encoder module reads from, when the
            IR references parameters it does not contain.
        timeout: Optional timeout in seconds.
    """
    args = [find_tool("iree-encode-parameters")]
    args.append(f"--module={module}")
    # The tool defaults to reading the whole module into wired memory. That is
    # a model-sized allocation whenever the encoder carries its constants
    # rather than referencing them, and the pages are never reclaimable.
    args.append("--module_mode=mmap")
    if input_irpa is not None:
        args.append(f"--parameters=model={input_irpa}")
    args.append(f"--output=encoded={output_path}")

    for k, v in kwargs.items():
        args.append(f"--{k}={v}")

    try:
        result = subprocess.run(
            args=args,
            timeout=timeout,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        raise EncodeParametersTimeoutError(
            f"iree-encode-parameters timed out after {timeout} seconds"
        )

    out = result.stdout.decode()
    err = result.stderr.decode()

    if result.returncode != 0:
        raise EncodeParametersError(f"stderr:\n{err}\nstdout:\n{out}")

    if "INVALID_ARGUMENT;" in err:
        raise ValueError("Invalid inputs specified for encoding parameters")

    if "INTERNAL; " in out:
        raise EncodeParametersError(out)
