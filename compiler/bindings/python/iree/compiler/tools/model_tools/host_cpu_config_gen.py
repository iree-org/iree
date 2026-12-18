# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from pathlib import Path

import typer

from iree.core.config import CompileConfig
from iree.compiler.tools.cpu_utils import (
    get_clang_target_features,
    get_iree_cpuinfo_target_features,
    get_target_triple,
)


def create_host_cpu_configuration_json(
    output_path: Path,
    *,
    additional_flags: list[str] | None = None,
    include_iree_feature_flags: bool = True,
    include_llvm_feature_flags: bool = True,
) -> None:
    """Generate a CPU backend config JSON file for the current Host CPU
    (this is just a convenience wrapper around IREE and LLVM!).
    This generated file can then be used for cross-compilation.
    Args:
        output_path: Location to write the json file to.
        additional_flags: Additional flags to be added to the json. Defaults to [].
        include_iree_feature_flags: Query iree-cpuinfo command to determine cpu feature flags. Defaults to True.
        include_llvm_feature_flags: Query LLVM API to determine cpu feature flags. Defaults to True.
    """
    if not include_iree_feature_flags and not include_llvm_feature_flags:
        raise ValueError(
            "At least one of include_iree_flags or include_llvm_flags must be True"
        )
    feature_flags: set[str] = set()
    if include_iree_feature_flags:
        feature_flags |= get_iree_cpuinfo_target_features()
    if include_llvm_feature_flags:
        feature_flags |= get_clang_target_features()
    sorted_features = sorted(feature_flags)
    feature_string = ",".join(f"+{feature}" for feature in sorted_features)
    flags = [
        "--iree-input-type=auto",
        "--iree-opt-data-tiling=true",
        "--iree-global-opt-use-im2col-for-convs",
        "--iree-llvmcpu-enable-ukernels=all",
        "--iree-hal-local-target-device-backends=llvm-cpu",
        "--iree-hal-local-host-device-backends=llvm-cpu",
        f"--iree-llvmcpu-target-triple={get_target_triple()}",
        f"--iree-llvmcpu-target-cpu-features={feature_string}",
    ]
    flags.extend(additional_flags or [])
    CompileConfig(
        target_device=["local"],
        flags=flags,
        drivers=["local-task"],
        device_lead_allocator=0,
    ).save(output_path)


def _create_host_cpu_configuration_json_cli(
    output_path: str = typer.Argument(
        ...,
        help="Destination path for the generated CPU configuration JSON.",
        dir_okay=False,
    ),
    iree_feature_flags: bool = typer.Option(
        True,
        help="Query iree-cpuinfo for feature flags.",
    ),
    clang_feature_flags: bool = typer.Option(
        True,
        help="Query clang for feature flags.",
    ),
    additional_flags: list[str] | None = typer.Option(
        None,
        "--additional-flag",
        "-f",
        help=("Additional compilation flags to append to the configuration."),
    ),
) -> None:
    """Generate a CPU backend configuration JSON for the current host. This is just for the CLI."""
    try:
        create_host_cpu_configuration_json(
            Path(output_path),
            additional_flags=additional_flags or [],
            include_iree_feature_flags=iree_feature_flags,
            include_llvm_feature_flags=clang_feature_flags,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"CPU configuration written to '{output_path}'.", err=True)
