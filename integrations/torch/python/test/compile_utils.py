# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Helpers for tests that compile imported programs and run them on the CPU."""

from collections.abc import Callable, Mapping

import ml_dtypes
import numpy as np
import torch
from iree.compiler import tools as iree_tools
from iree.importers.torch import import_programs
from iree.runtime import load_vm_flatbuffer


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dtype == torch.bfloat16:
        # NumPy has no bfloat16 of its own, so torch cannot convert it.
        return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return tensor.numpy()


def _to_torch(array: np.ndarray) -> torch.Tensor:
    if array.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(array.view(np.int16).copy()).view(torch.bfloat16)
    return torch.from_numpy(array.copy())


def compile_programs(
    programs: Mapping[str, torch.export.ExportedProgram],
) -> Callable[..., torch.Tensor]:
    """Import and compile programs for the host CPU.

    Returns:
        A function that calls one of the programs by name with tensors.
    """
    output = import_programs(programs)
    output.lower_to_iree()
    vmfb = iree_tools.compile_str(
        str(output.mlir_module),
        extra_args=[
            "--iree-hal-target-device=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
        ],
    )
    module = load_vm_flatbuffer(vmfb, driver="local-sync")

    def call(name: str, *args: torch.Tensor) -> torch.Tensor:
        result = getattr(module, name)(*(_to_numpy(arg) for arg in args))
        return _to_torch(np.asarray(result))

    return call
