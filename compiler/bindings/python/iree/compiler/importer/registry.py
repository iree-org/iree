# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

from iree.compiler.exceptions import ImporterNotFoundError
from iree.core.plugins import create_plugin_manager, hookspec, merge_plugin_mappings

from .importer import Importer

if TYPE_CHECKING:
    from pluggy import PluginManager

ImporterFactory = Callable[..., Importer]


@hookspec
def add_importer() -> dict[str, ImporterFactory]:
    """Return factories keyed by importer name.

    A factory takes the keyword arguments of ``Importer.__init__``. Plugins
    should import framework dependencies inside the selected factory.
    """


@cache
def _installed_importers() -> dict[str, ImporterFactory]:
    manager = create_plugin_manager(sys.modules[__name__], "iree.compiler.plugins")
    return merge_plugin_mappings("importer", manager.hook.add_importer())


def get_importer_from_enum(
    input_enum: str, pm: PluginManager | None = None
) -> ImporterFactory:
    """Find an importer factory by name. Unknown names raise ImporterNotFoundError."""
    factories = (
        _installed_importers()
        if pm is None
        else merge_plugin_mappings("importer", pm.hook.add_importer())
    )
    try:
        return factories[input_enum]
    except KeyError:
        raise ImporterNotFoundError(
            f"No importer named '{input_enum}' is installed. "
            "Install a package that provides it, or compile an MLIR file directly."
        ) from None
