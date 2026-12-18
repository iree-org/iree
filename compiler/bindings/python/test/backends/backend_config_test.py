# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import platform
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
from dacite import DaciteError

from iree.compiler.backends import BackendConfig, BackendConfigRegistry, DefaultBackends
from iree.compiler.exceptions import BackendConfigNotFoundError


def test_packaged_presets():
    assert {preset.value for preset in DefaultBackends} == {
        "host-cpu",
        "metal",
        "rpi-5",
    }
    for preset in DefaultBackends:
        assert BackendConfigRegistry.get_path(preset.value) == preset.path()
        assert json.loads(preset.path().read_text())["schema_version"] == 1
        BackendConfig(preset.path())


def test_custom_importer_override(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(
        json.dumps(
            {
                "target_device": ["local"],
                "drivers": ["local-task"],
                "custom_importers": {"example-framework": "example-importer"},
            }
        )
    )
    backend = BackendConfig(path)
    assert backend.get_importer_name("example-framework") == "example-importer"
    assert backend.get_importer_name("other-framework") == "other-framework"


@pytest.mark.parametrize(
    ("machine", "triple", "conditional_flags"),
    [
        ("ARM64", "aarch64-pc-windows-msvc", ["--arm-only"]),
        ("AMD64", "x86_64-pc-windows-msvc", []),
    ],
)
def test_resolve_flags_in_order(
    tmp_path, monkeypatch, machine, triple, conditional_flags
):
    monkeypatch.setattr(
        platform, "uname", lambda: SimpleNamespace(system="Windows", machine=machine)
    )
    tool = tmp_path / "iree-compile"
    tool.touch()
    tool.chmod(0o755)
    monkeypatch.setenv("IREE_TOOL_PATH", str(tmp_path))
    path = tmp_path / "custom.json"
    path.write_text(
        json.dumps(
            {
                "target_device": ["cpu=local", "gpu=vulkan"],
                "drivers": [],
                "flags": ["--static"],
                "dynamic_flags": [
                    "--dir={config_dir_path}",
                    "--triple={target_triple}",
                    "--tool={tool_path_iree-compile}",
                ],
                "conditional_flags": [
                    {"when": {"arch_in": ["aarch64"]}, "add": ["--arm-only"]},
                    {"when": {"arch_in": ["64"]}, "add": ["--partial-arch"]},
                    {"when": {"arch_in": ["windows"]}, "add": ["--os-name"]},
                ],
            }
        )
    )
    backend = BackendConfig(path)
    backend.add_additional_flags(["--extra"])
    assert backend.get_compilation_flags() == [
        "--iree-hal-target-device=cpu=local",
        "--iree-hal-target-device=gpu=vulkan",
        "--static",
        f"--dir={tmp_path}",
        f"--triple={triple}",
        f"--tool={tool}",
        *conditional_flags,
        "--extra",
    ]


def test_conditional_flags_reject_unknown_condition(tmp_path):
    path = tmp_path / "backend.json"
    path.write_text(
        json.dumps(
            {
                "target_device": [],
                "drivers": [],
                "conditional_flags": [
                    {"when": {"arch_in": [], "arch_is": ["x86_64"]}, "add": ["--flag"]}
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="arch_is"):
        BackendConfig(path)


def test_missing_backend_config_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        BackendConfig(tmp_path / "missing.json")


def test_backend_config_reports_missing_required_field(tmp_path):
    path = tmp_path / "malformed.json"
    path.write_text(json.dumps({"flags": [], "drivers": []}))
    with pytest.raises(DaciteError, match="missing value for field .target_device."):
        BackendConfig(path)


def test_unknown_placeholder_names_the_key(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"target_device": [], "drivers": [], "dynamic_flags": ["{typo}"]})
    )
    with pytest.raises(KeyError, match="typo"):
        BackendConfig(path)


def test_repeated_registration_requires_the_same_path(tmp_path, monkeypatch):
    monkeypatch.setattr(BackendConfigRegistry, "_registry", {})
    config = tmp_path / "backend.json"
    BackendConfigRegistry.register("explicit-test-config", config)
    BackendConfigRegistry.register("explicit-test-config", config)
    assert BackendConfigRegistry.get_path("explicit-test-config") == config
    with pytest.raises(ValueError, match="already registered"):
        BackendConfigRegistry.register("explicit-test-config", tmp_path / "other.json")
    with pytest.raises(ValueError, match="already registered"):
        BackendConfigRegistry.register("host-cpu", config)
    with pytest.raises(BackendConfigNotFoundError, match="unknown-test-config"):
        BackendConfigRegistry.get_path("unknown-test-config")


def install_test_plugin(tmp_path, config_name):
    info = tmp_path / "example_backend-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: example-backend\nVersion: 1\n"
    )
    (info / "entry_points.txt").write_text(
        "[iree.compiler.plugins]\nexample = example_backend\n"
    )
    (tmp_path / "example_backend.py").write_text(
        textwrap.dedent(
            f"""\
        from pathlib import Path
        from iree.core.plugins import hookimpl

        @hookimpl
        def register_backend_configs():
            return {{{config_name!r}: Path(__file__).with_name("example.json")}}
    """
        )
    )


def test_plugin_discovery_is_lazy(tmp_path):
    install_test_plugin(tmp_path, "example")
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """\
        import sys
        from pathlib import Path
        from iree.compiler.backends import BackendConfigRegistry
        assert "example_backend" not in sys.modules
        assert BackendConfigRegistry.get_path("example") == Path.cwd() / "example.json"
    """
            ),
        ],
        cwd=tmp_path,
        check=True,
    )


def test_plugin_shadowing_default_raises_value_error(tmp_path):
    install_test_plugin(tmp_path, "host-cpu")
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """\
                import pytest
                from iree.compiler.backends import BackendConfigRegistry
                with pytest.raises(ValueError, match="host-cpu"):
                    BackendConfigRegistry.get_path("host-cpu")
                """
            ),
        ],
        cwd=tmp_path,
        check=True,
    )
