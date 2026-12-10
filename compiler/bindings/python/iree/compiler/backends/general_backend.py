# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import abc
import logging
from pathlib import Path

import iree.compiler
from iree.compiler.profiling import (
    capture_mlir_timing,
    mlir_timing_flags,
    profiling_region,
)
from iree.compiler.tools.binaries import CompilerToolError
from iree.compiler.tools.cpu_utils import get_target_triple
from iree.compiler.tools.encode_parameters import encode_parameters

logger = logging.getLogger(__name__)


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
        self._print_debug_info = False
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

    def set_print_debug_info(self, print_debug_info: bool) -> None:
        """Configure whether compiled IR carries debug locations."""
        self._print_debug_info = print_debug_info

    def _compile_file(
        self,
        input_file: Path,
        output_file: Path,
        extra_args: list[str],
    ) -> None:
        """Compile a file with iree-compile.

        Args:
            input_file: Path to the input MLIR file.
            output_file: Path to the output vmfb file.
            extra_args: Extra flags to pass to iree-compile.
        """
        try:
            with (
                profiling_region(f"iree-compile: {output_file.name}") as node,
                capture_mlir_timing(node),
            ):
                iree.compiler.compile_file(
                    input_file=str(input_file),
                    output_file=str(output_file),
                    extra_args=extra_args + mlir_timing_flags(),
                    output_mlir_debuginfo=self._print_debug_info,
                )
        except CompilerToolError as exc:
            logger.error("iree-compile failed for %s: %s", input_file, exc)
            raise

    def compile(
        self,
        input_file: Path,
        output_file: Path,
    ) -> None:
        logger.info("Calling iree-compile")
        self._compile_file(
            input_file,
            output_file,
            self.get_compilation_flags(),
        )

    def compile_with_parameter_encoding(
        self,
        input_file: Path,
        output_file: Path,
        input_irpa: Path | None = None,
    ) -> Path | None:
        """
        Compile with parameter encoding support for offloading LLM weight packing.

        This implements a three-stage compilation flow:
        1. Compile main module + generate encoder.mlirbc
        2. Compile encoder.mlirbc to encoder.vmfb (on host CPU with llvm-cpu backend)
        3. Run encoder to produce encoded output.irpa

        Args:
            input_file: Path to the input MLIR file
            output_file: Path to the output vmfb file. The encoded parameters are stored
                        next to the vmfb with the name "output.irpa".
            input_irpa: The parameter archive the IR references but does not
                contain, when the importer externalized the weights.
        Returns:
            The encoded parameter archive, or ``None`` if there was nothing to
            encode.
        """
        logger.info("Calling iree-compile with parameter encoding")

        output_dir = output_file.parent

        # Note: Always generate encoder as MLIR bytecode, as MLIR text creates
        # a significant overhead when parsing or emitting.
        encoder_mlir_path = output_dir / "encoder.mlirbc"
        encoder_vmfb_path = output_dir / "encoder.vmfb"
        encoded_irpa_path = output_dir / "output.irpa"

        # Stage 1: Compile main module and ask for the encoder alongside it.
        flags_with_encoding = self.get_compilation_flags() + [
            f"--iree-parameter-encoder-output-file={encoder_mlir_path}",
        ]

        self._compile_file(input_file, output_file, flags_with_encoding)

        # No encoder means the module had nothing the encoder could hoist, so
        # its parameters stay where they are and there is nothing to encode.
        if not encoder_mlir_path.exists():
            logger.info(
                f"No {encoder_mlir_path.name} generated, skipping parameter encoding"
            )
            return None

        # Stage 2: Compile encoder.mlir on host CPU.

        logger.info(f"Compiling {encoder_mlir_path.name} to {encoder_vmfb_path.name}")

        self._compile_file(
            input_file=encoder_mlir_path,
            output_file=encoder_vmfb_path,
            extra_args=[
                "--iree-hal-target-device=local",
                "--iree-hal-local-target-device-backends=llvm-cpu",
                "--iree-hal-local-host-device-backends=llvm-cpu",
                "--iree-llvmcpu-target-cpu-features=host",
                f"--iree-llvmcpu-target-triple={get_target_triple()}",
            ],
        )
        encoder_mlir_path.unlink()

        # Stage 3: Run iree-encode-parameters to produce encoded parameters.
        logger.info("Running iree-encode-parameters")
        # The encoder module holds the constants it hoisted, so it only needs
        # the archive when the IR references parameters it does not contain.
        with profiling_region("iree-encode-parameters"):
            self.run_encode_parameters(
                encoder_vmfb_path=encoder_vmfb_path,
                encoded_irpa_path=encoded_irpa_path,
                input_irpa=input_irpa,
            )
        # no longer needed
        encoder_vmfb_path.unlink()
        return encoded_irpa_path

    def run_encode_parameters(
        self,
        encoder_vmfb_path: Path,
        encoded_irpa_path: Path,
        input_irpa: Path | None = None,
    ) -> None:
        """Run iree-encode-parameters tool to encode parameters."""
        try:
            encode_parameters(
                module=encoder_vmfb_path,
                output_path=encoded_irpa_path,
                input_irpa=input_irpa,
            )
        except Exception as exc:
            logger.exception("iree-encode-parameters failed: %s", exc)
            raise
