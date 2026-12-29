# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest
from iree.compiler.tools.model_tools.host_cpu_config_gen import (
    create_host_cpu_configuration_json,
)
from iree.compiler.tools.cpu_utils import (
    get_clang_target_features,
    get_iree_cpuinfo_target_features,
)


@patch("iree.compiler.tools.cpu_utils.subprocess.run")
def test_get_clang_target_features_parses_enabled(mock_run):
    mock_run.return_value = MagicMock(
        stdout='"-target-feature" "+avx2" "-target-feature" "-sse2"', stderr=""
    )

    assert get_clang_target_features() == {"avx2"}

    mock_run.assert_called_once_with(
        ["clang", "-E", "-", "-march=native", "-###"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


@patch("iree.compiler.tools.cpu_utils.subprocess.run")
def test_get_iree_cpuinfo_target_features_parses_enabled(mock_run):
    mock_run.return_value = MagicMock(
        stdout="\n".join(
            [
                "avx 1",
                "sse4_2 0",
                " neon  1 ",
                "",
            ]
        ),
        stderr="",
    )

    assert get_iree_cpuinfo_target_features() == {"avx", "neon"}

    mock_run.assert_called_once_with(
        ["iree-cpuinfo"],
        check=True,
        capture_output=True,
        text=True,
    )


@patch("iree.compiler.tools.cpu_utils.subprocess.run", side_effect=FileNotFoundError())
def test_target_features_missing_binary(mock_run):
    with pytest.raises(RuntimeError, match="executable not found"):
        get_clang_target_features()

    with pytest.raises(RuntimeError, match="executable not found"):
        get_iree_cpuinfo_target_features()


@patch("iree.compiler.tools.model_tools.host_cpu_config_gen.get_target_triple")
@patch(
    "iree.compiler.tools.model_tools.host_cpu_config_gen.get_iree_cpuinfo_target_features"
)
@patch("iree.compiler.tools.model_tools.host_cpu_config_gen.get_clang_target_features")
def test_create_host_cpu_configuration_json(
    mock_get_clang_target_features,
    mock_get_iree_cpuinfo_target_features,
    mock_get_target_triple,
    tmp_path,
):
    iree_features = {"This_is", "sparta"}
    llvm_features = {"That_is", "sparta", "dimwit"}
    target_triple = "coruscant"
    additional_flags = [
        "--liberio",
        "--paradis",
        "--iree-global-opt-use-im2col-for-convs=false",
    ]
    expected_common_flags = [
        "--iree-input-type=auto",
        "--iree-opt-data-tiling=true",
        "--iree-global-opt-use-im2col-for-convs",
        "--iree-llvmcpu-enable-ukernels=all",
        "--iree-hal-local-target-device-backends=llvm-cpu",
        "--iree-hal-local-host-device-backends=llvm-cpu",
    ]
    mock_get_clang_target_features.return_value = llvm_features
    mock_get_iree_cpuinfo_target_features.return_value = iree_features
    mock_get_target_triple.return_value = target_triple
    both_path = tmp_path / "both.json"
    iree_path = tmp_path / "iree.json"
    llvm_path = tmp_path / "llvm.json"
    additional_path = tmp_path / "additional.json"
    create_host_cpu_configuration_json(both_path)
    create_host_cpu_configuration_json(iree_path, include_llvm_feature_flags=False)
    create_host_cpu_configuration_json(llvm_path, include_iree_feature_flags=False)
    create_host_cpu_configuration_json(
        additional_path,
        additional_flags=additional_flags,
    )

    def load_flags(path):
        payload = json.loads(path.read_text())
        assert payload["target_device"] == ["local"]
        return payload["flags"]

    target_flag = f"--iree-llvmcpu-target-triple={target_triple}"

    def features_flag(features: set[str]) -> str:
        ordered = sorted(features)
        features_str = ",".join(f"+{feature}" for feature in ordered)
        return f"--iree-llvmcpu-target-cpu-features={features_str}"

    union_features = iree_features | llvm_features
    assert load_flags(both_path) == expected_common_flags + [
        target_flag,
        features_flag(union_features),
    ]
    assert load_flags(iree_path) == expected_common_flags + [
        target_flag,
        features_flag(iree_features),
    ]
    assert load_flags(llvm_path) == expected_common_flags + [
        target_flag,
        features_flag(llvm_features),
    ]
    assert (
        load_flags(additional_path)
        == expected_common_flags
        + [target_flag, features_flag(union_features)]
        + additional_flags
    )
