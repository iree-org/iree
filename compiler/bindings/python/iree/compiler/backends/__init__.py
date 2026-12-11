# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Named backend configurations for the IREE compiler."""

from .backend_config import BackendConfig, BackendConfigRegistry
from .backends import DefaultBackends

__all__ = ["BackendConfig", "BackendConfigRegistry", "DefaultBackends"]
