# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from enum import StrEnum
from pathlib import Path

__all__ = ["DefaultBackends"]


class DefaultBackends(StrEnum):
    HOST_CPU = "host-cpu"
    METAL = "metal"
    RPI_5 = "rpi-5"

    def path(self) -> Path:
        config_path = Path(__file__).parent / "configs" / self.value
        return config_path.with_suffix(".json")
