# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exceptions raised by model importers and the compile driver."""

from pathlib import Path

from iree.compiler.backends import DefaultBackends


class CompilerError(Exception):
    """Base error for the compiler driver."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ModelImportError(Exception):
    """An error reported by a model importer."""


class ImporterNotFoundError(ModelImportError, LookupError):
    """No installed importer plugin provides the requested name."""


class CompilerDriverError(CompilerError):
    """Compilation failed in the given framework and backend configuration."""

    def __init__(
        self, message: str, /, backend: DefaultBackends | str | Path, framework: str
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.framework = framework

    def __str__(self) -> str:
        return (
            f"{super().__str__()} (framework={self.framework}, backend={self.backend})"
        )
