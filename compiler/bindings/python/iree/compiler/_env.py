# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import logging
import os
from typing import Any

from iree.compiler.exceptions import CompilerInputError
from iree.compiler.profiling import ProfileLevel

logger = logging.getLogger(__name__)


class InvalidBooleanOverride(CompilerInputError):
    """A boolean environment override has an unrecognized value."""


class CompilerEnvHelper:
    """
    Helper class to read compiler driver environment overrides
    """

    @staticmethod
    def _get_from_env_or(var: str, default: Any, cast_type: type) -> Any:
        """
        Get override value from environment variable or return default
        """
        val = os.environ.get(var)
        if val is not None:
            logger.info(f"Env override: {var}={val}")
            if cast_type is bool:
                normalized = val.strip().lower()
                if normalized in ("1", "true", "yes", "on"):
                    return True
                if normalized in ("0", "false", "no", "off"):
                    return False
                raise InvalidBooleanOverride(
                    f"Invalid boolean value for {var}: {val!r}"
                )
            try:
                return cast_type(val)
            except ValueError:
                logger.warning(f"Invalid value for {var}: {val}, should be {cast_type}")
        return default

    @staticmethod
    def get_dump_compilation_phases_to(current: str | None) -> str | None:
        """
        Get dump_compilation_phases_to from environment variable or return current
        """
        return CompilerEnvHelper._get_from_env_or(
            "IREE_COMPILER_DUMP_COMPILATION_PHASES",
            current,
            str,
        )

    @staticmethod
    def get_elide_weights(current: int | None) -> int | None:
        """
        Get elide_weights from environment variable or return current
        """
        return CompilerEnvHelper._get_from_env_or(
            "IREE_COMPILER_ELIDE_WEIGHTS",
            current,
            int,
        )

    @staticmethod
    def get_print_debug_info(current: bool) -> bool:
        """
        Get print_debug_info from environment variable or return current
        """
        return CompilerEnvHelper._get_from_env_or(
            "IREE_COMPILER_PRINT_DEBUG_INFO",
            current,
            bool,
        )

    @staticmethod
    def get_workdir(current: str | None) -> str | None:
        """
        Get workdir from environment variable or return current
        """
        return CompilerEnvHelper._get_from_env_or(
            "IREE_COMPILER_WORKDIR",
            current,
            str,
        )

    @staticmethod
    def get_profile(current: int) -> ProfileLevel:
        """
        Get profile from environment variable or return current
        """
        value = CompilerEnvHelper._get_from_env_or(
            "IREE_COMPILER_PROFILE", current, int
        )
        try:
            return ProfileLevel(value)
        except ValueError:
            levels = ", ".join(
                f"{lvl.value} ({lvl.name.lower()})" for lvl in ProfileLevel
            )
            logger.warning(
                f"Invalid profile level {value}, expected one of {levels}; "
                "profiling stays off"
            )
            return ProfileLevel.OFF

    @staticmethod
    def get_enable_dump_pass_pipeline(current: bool) -> bool:
        """
        Get enable dump pass pipeline from environment variable or return current
        """
        return CompilerEnvHelper._get_from_env_or(
            "IREE_COMPILER_DUMP_PASS_PIPELINE", current, bool
        )
