# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import subprocess
import sys
from pathlib import Path

from iree.compiler.profiling import get_profiler, mlir_timing_flags
from iree.compiler.tools.binaries import find_tool


def run_iree_opt(
    input_ir: Path | str,
    output_ir: Path | str,
    parameters: list[str] | None = None,
    label: str | None = None,
) -> None:
    """Run iree-opt on ``input_ir`` and save to ``output_ir``."""
    iree_opt_path = find_tool("iree-opt")

    parameters = parameters or []

    command = [str(iree_opt_path), str(input_ir), "-o", str(output_ir)] + parameters
    profiler = get_profiler()
    if not profiler.enabled:
        subprocess.check_call(command)
        return

    with profiler.region(label or "iree-opt") as node:
        if not profiler.pass_timings:
            subprocess.check_call(command)
            return
        # iree-opt writes to fd 2 directly, so its timing report has to be
        # captured from the pipe rather than through ``sys.stderr``.
        completed = subprocess.run(
            command + mlir_timing_flags(), capture_output=True, text=True
        )
    diagnostics = profiler.attach_mlir_timing(completed.stderr, node)
    if diagnostics.strip():
        sys.stderr.write(diagnostics)
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode, command, completed.stdout, completed.stderr
        )


def create_compile_flags_for(
    print_ir_before_all: bool = False,
    print_ir_after_all: bool = False,
    elide_weights: int | None = None,
    dump_pass_pipeline: bool = False,
    print_debug_info: bool = False,
) -> list[str]:
    """
    Create a list of flags to pass to iree-compile/iree-opt based on the
    provided arguments.
    """
    args: list[str] = []
    if print_ir_before_all:
        args.append("--mlir-print-ir-before-all")
    if print_ir_after_all:
        args.append("--mlir-print-ir-after-all")
    if print_debug_info:
        args.append("--mlir-print-debuginfo")
    if elide_weights is not None:
        # use 8*N for number of characters of resource strings, because each
        # float element printed to a hex string uses 8 characters
        args.extend(
            [
                f"--mlir-elide-elementsattrs-if-larger={elide_weights}",
                f"--mlir-elide-resource-strings-if-larger={8 * elide_weights}",
            ]
        )
    if dump_pass_pipeline:
        args.append("--print-pipeline-passes")
    return args


def run_iree_opt_with_flags(
    input: Path,
    output: Path,
    print_ir_before_all: bool = False,
    print_ir_after_all: bool = False,
    elide_weights: int | None = None,
    dump_pass_pipeline: bool = False,
    print_debug_info: bool = False,
    extra_args: list[str] | None = None,
    label: str | None = None,
) -> None:
    """
    Run iree-opt on the input file with the specified flags and write output to
    the output file.
    """
    args = create_compile_flags_for(
        print_ir_before_all=print_ir_before_all,
        print_ir_after_all=print_ir_after_all,
        elide_weights=elide_weights,
        dump_pass_pipeline=dump_pass_pipeline,
        print_debug_info=print_debug_info,
    )
    if extra_args is not None:
        args += extra_args
    run_iree_opt(
        input_ir=input,
        output_ir=output,
        parameters=args,
        label=label,
    )


def dump_ir_with_iree_opt(
    input: Path,
    output_name: str,
    dump_dir: str | Path | None,
    print_ir_before_all: bool = False,
    print_ir_after_all: bool = False,
    elide_weights: int | None = None,
    dump_pass_pipeline: bool = False,
    print_debug_info: bool = False,
    extra_args: list[str] | None = None,
    label: str | None = None,
) -> Path | None:
    """
    Dump IR by running iree-opt with the specified flags on the input file and
    writing the output to the dump directory with the specified output name.

    If the dump directory is None, this function does nothing.
    """
    if dump_dir is None:
        return None
    output = Path(dump_dir) / output_name
    run_iree_opt_with_flags(
        input=input,
        output=output,
        print_ir_before_all=print_ir_before_all,
        print_ir_after_all=print_ir_after_all,
        elide_weights=elide_weights,
        dump_pass_pipeline=dump_pass_pipeline,
        print_debug_info=print_debug_info,
        extra_args=extra_args,
        label=label or f"iree-opt: dump {output_name}",
    )
    return output
