# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import abc


class BackendFactory(abc.ABC):
    """Base class for backends that supply flags to iree-compile.

    Args:
        flags : Flags to pass to iree-compile
        target_device : One or more HAL target device specifiers. Each entry
            produces a ``--iree-hal-target-device=<entry>`` flag prepended to
            the compilation flags.  Supports the named form (``"device_a=local"``,
            ``"device_b=vulkan"``) for multi-device configs.
    """

    def __init__(
        self,
        target_device: list[str] | str,
        flags: list[str] | None = None,
    ) -> None:
        self._flags: list[str] = []
        devices: list[str] = (
            target_device if isinstance(target_device, list) else [target_device]
        )
        for device in devices:
            if device:
                self._flags.append(f"--iree-hal-target-device={device}")
        self._flags.extend(flags if flags is not None else [])

    def get_compilation_flags(self) -> list[str]:
        return self._flags.copy()

    def add_additional_flags(self, flags: list[str]) -> None:
        self._flags.extend(flags)
