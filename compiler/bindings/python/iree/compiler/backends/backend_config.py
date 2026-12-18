# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import sys
from functools import cache
from pathlib import Path

from iree.compiler.exceptions import BackendConfigNotFoundError
from iree.compiler.tools.binaries import find_tool
from iree.compiler.tools.cpu_utils import get_target_triple
from iree.compiler.tools.formatting import build_map_for_format
from iree.core.config import CompileConfig, ConditionalRule
from iree.core.plugins import create_plugin_manager, hookspec, merge_plugin_mappings

from .backends import DefaultBackends
from .general_backend import BackendFactory


class BackendConfig(BackendFactory):
    """Backend configuration that uses a JSON file as input.
    It fills in additional information from the host machine if needed.
    Additional information only supports target triple and architecture-specific workarounds for now.

    Args:
        config_path: Configuration file path. Must point to a valid JSON file containing
        the target_device and drivers fields.
        Optionally, a dynamic_flags field can be provided to specify flags that depend on the host machine.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
    """

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        config = CompileConfig.load(self.config_path)
        self.compile_config = config
        super().__init__(
            target_device=config.target_device,
            flags=config.flags,
        )

        self.add_additional_flags(self._complete_dynamic_flags(config.dynamic_flags))
        self.add_additional_flags(
            self._process_conditional_flags(config.conditional_flags)
        )

    def _complete_dynamic_flags(self, dyn_flags: list[str]) -> list[str]:
        """
        Process dynamic flags by filling in placeholders with actual values.

        Currently supported placeholders:
        - all supported by _get_dynamic_placeholders()
        - {config_dir_path}: Replaced with the directory path of the configuration file.
        - {target_triple}: Replaced with the target triple of the host machine.
        """

        # determine tools whose paths are referenced in placeholders used in flags
        tool_path_prefix = "tool_path_"
        lookup_funcs = {tool_path_prefix: find_tool}
        tool_paths = build_map_for_format(dyn_flags, lookup_funcs)

        # substitute placeholders in dynamic flags
        fmt_dict = tool_paths | self._get_dynamic_placeholders()
        flags_to_add = []
        for flag in dyn_flags:
            try:
                flag = flag.format(**fmt_dict)
                flags_to_add.append(flag)
            except KeyError as e:
                raise KeyError(
                    f"Unknown placeholder {e} in dynamic flag: {flag}"
                ) from e
        return flags_to_add

    def _get_dynamic_placeholders(self) -> dict[str, str]:
        """
        Get map with values for dynamic placeholders.

        Currently supported placeholders:
        - all supported by _get_dynamic_placeholders()
        - {config_dir_path}: Replaced with the directory path of the configuration file.
        - {target_triple}: Replaced with the target triple of the host machine.
        """
        return {
            "config_dir_path": str(self.config_path.parent),
            "target_triple": get_target_triple(),
        }

    @staticmethod
    def _process_conditional_flags(cond_flags: list[ConditionalRule]) -> list[str]:
        flags_to_add = []
        arch = get_target_triple().partition("-")[0]
        for rule in cond_flags:
            unknown = rule.when.keys() - {"arch_in"}
            if unknown:
                raise ValueError(
                    f"Unknown backend conditions: {', '.join(sorted(unknown))}"
                )
            if arch in rule.when.get("arch_in", []):
                flags_to_add.extend(rule.add)

        return flags_to_add

    def get_importer_name(self, framework: str) -> str:
        """
        Get the importer name for a given framework, based on the compile config.

        Args:
            framework: The name of the framework to get the importer for.
        Returns:
            The name of the importer to use for the given framework.
        """
        return self.compile_config.custom_importers.get(framework, framework)


class BackendConfigRegistry:
    """Map backend names to config files. Discover packaged and plugin configs on first use."""

    _registry: dict[str, Path] = {}

    @classmethod
    def register(cls, name: str, config: Path) -> None:
        """Register a path, raising ValueError if the name maps to a different path."""
        config = config.absolute()
        previous = _installed_configs().get(name)
        if previous is None:
            previous = cls._registry.setdefault(name, config)
        if previous != config:
            raise ValueError(
                f"Backend config '{name}' is already registered with a different config file: {previous}"
            )

    @classmethod
    def list_names(cls) -> list[str]:
        """Return all registered backend names in alphabetical order."""
        return sorted(_installed_configs().keys() | cls._registry.keys())

    @classmethod
    def get_path(cls, name: str) -> Path:
        """Look up a backend configuration path by name.

        Raises:
            BackendConfigNotFoundError: The name is not registered.
            ValueError: Backend configurations conflict.
        """
        if name in cls._registry:
            return cls._registry[name]
        configs = _installed_configs()
        if name not in configs:
            raise BackendConfigNotFoundError(
                f"Backend config '{name}' not found in registry"
            )
        return configs[name]


@hookspec
def register_backend_configs() -> dict[str, Path]:
    """
    Hook specification for registering backend configurations.

    Returns:
        A dictionary mapping backend names to their corresponding configuration file paths.
    """
    return {}


@cache
def _installed_configs() -> dict[str, Path]:
    """Collect default and plugin backend paths when the registry is first used."""
    configs = {backend.value: backend.path() for backend in DefaultBackends}
    plugin_manager = create_plugin_manager(
        sys.modules[__name__], "iree.compiler.plugins"
    )
    backends = merge_plugin_mappings(
        "backend", plugin_manager.hook.register_backend_configs()
    )
    for name, config_path in backends.items():
        path = config_path.absolute()
        if configs.setdefault(name, path) != path:
            raise ValueError(f"Backend config '{name}' conflicts with a default config")
    return configs
