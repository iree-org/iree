# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import typer
from iree.compiler.backends import BackendConfigRegistry, DefaultBackends
from iree.compiler.tools.model_tools.__main__ import (
    _detect_framework,
    _is_mlir_file,
    _resolve_backend,
    app,
)
from typer.testing import CliRunner

runner = CliRunner()


def test_detect_framework_onnx(tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    assert _detect_framework(model) == "onnx"


def test_detect_framework_tflite(tmp_path):
    model = tmp_path / "model.tflite"
    model.touch()
    assert _detect_framework(model) == "tflite"


def test_detect_framework_directory(tmp_path):
    assert _detect_framework(tmp_path) == "tensorflow"


def test_detect_framework_unknown(tmp_path):
    model = tmp_path / "model.pt"
    model.touch()
    assert _detect_framework(model) is None


def test_is_mlir_file_mlir():
    assert _is_mlir_file(Path("model.mlir")) is True


def test_is_mlir_file_mlirbc():
    assert _is_mlir_file(Path("model.mlirbc")) is True


def test_is_mlir_file_case_insensitive():
    assert _is_mlir_file(Path("model.MLIR")) is True


def test_is_mlir_file_other():
    assert _is_mlir_file(Path("model.onnx")) is False
    assert _is_mlir_file(Path("model.pt")) is False


def test_resolve_backend_default():
    result = _resolve_backend(None, None)
    assert result == DefaultBackends.HOST_CPU.path()


def test_resolve_backend_named():
    result = _resolve_backend("metal", None)
    assert result == DefaultBackends.METAL.path()


def test_resolve_registered_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(BackendConfigRegistry, "_registry", {})
    config = tmp_path / "example.json"
    BackendConfigRegistry.register("example-backend", config)
    assert _resolve_backend("example-backend", None) == config


def test_resolve_backend_custom_config(tmp_path):
    config = tmp_path / "my_backend.json"
    config.write_text("{}")
    result = _resolve_backend(None, config)
    assert result == config


def test_resolve_backend_mutual_exclusivity(tmp_path):
    config = tmp_path / "my_backend.json"
    config.write_text("{}")
    with pytest.raises(typer.BadParameter, match="Cannot specify both"):
        _resolve_backend("host-cpu", config)


def test_resolve_backend_invalid_name(tmp_path, monkeypatch):
    monkeypatch.setattr(BackendConfigRegistry, "_registry", {})
    BackendConfigRegistry.register("example-backend", tmp_path / "example.json")
    with pytest.raises(typer.BadParameter) as exc:
        _resolve_backend("does-not-exist", None)
    message = str(exc.value)
    assert "Invalid backend 'does-not-exist'. Available backends:" in message
    assert "host-cpu" in message
    assert "example-backend" in message


def test_resolve_backend_missing_config():
    missing = Path("/tmp/nonexistent_config.json")
    with pytest.raises(typer.BadParameter, match="Backend config file not found"):
        _resolve_backend(None, missing)


@pytest.mark.parametrize("command", ["import", "compile"])
def test_missing_importer_cli(command, tmp_path):
    model = tmp_path / "model.bin"
    model.touch()
    with patch("iree.compiler.importer.registry._installed_importers", return_value={}):
        result = runner.invoke(
            app,
            [command, str(model), str(tmp_path / "out"), "--framework", "onnx"],
            # Disable colors so Typer doesn't insert ANSI escape codes
            # between the two hyphens in "--framework" on GitHub Actions.
            env={"TERM": "dumb"},
        )

    assert result.exit_code == 2, result.output
    assert "--framework" in result.output
    assert "No importer named 'onnx' is installed" in result.output
    assert "Traceback" not in result.output


@patch("iree.compiler.driver.compile")
def test_compile_mlir_cli(mock_compile, get_model_mlir_path, tmp_path):
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compile", str(get_model_mlir_path), str(output_dir), "--backend", "host-cpu"],
    )
    assert result.exit_code == 0, result.stdout
    mock_compile.assert_called_once()
    call_kwargs = mock_compile.call_args
    assert call_kwargs.kwargs["model"] == get_model_mlir_path
    assert call_kwargs.kwargs["output_dir"] == output_dir
    assert call_kwargs.kwargs["backend_config"] == DefaultBackends.HOST_CPU.path()
    assert call_kwargs.kwargs["enable_parameter_encoding"] is False


@patch("iree.compiler.driver.compile")
def test_compile_framework_model_cli(mock_compile, tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compile", str(model), str(output_dir)],
    )
    assert result.exit_code == 0, result.stdout
    mock_compile.assert_called_once()
    assert mock_compile.call_args.kwargs["framework"] == "onnx"


@patch("iree.compiler.driver.compile")
def test_compile_enable_parameter_encoding_cli(mock_compile, tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compile", str(model), str(output_dir), "--enable-parameter-encoding"],
    )
    assert result.exit_code == 0, result.stdout
    mock_compile.assert_called_once()
    assert mock_compile.call_args.kwargs["enable_parameter_encoding"] is True


@patch("iree.compiler.driver.compile")
def test_compile_unknown_framework_cli(mock_compile, tmp_path):
    model = tmp_path / "model.pt"
    model.touch()
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compile", str(model), str(output_dir)],
    )
    assert result.exit_code != 0
    mock_compile.assert_not_called()


# -- CLI: import command ------------------------------------------------------


@patch("iree.compiler.driver.import_model")
def test_import_onnx_cli(mock_import_model, tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["import", str(model), str(output_dir)],
    )
    assert result.exit_code == 0, result.stdout
    mock_import_model.assert_called_once()
    kwargs = mock_import_model.call_args.kwargs
    assert kwargs["model"] == model
    assert kwargs["framework"] == "onnx"
    assert kwargs["output_dir"] == output_dir


@patch("iree.compiler.driver.import_model")
def test_import_with_explicit_framework(mock_import_model, tmp_path):
    model = tmp_path / "model.bin"
    model.touch()
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["import", str(model), str(output_dir), "--framework", "tflite"],
    )
    assert result.exit_code == 0, result.stdout
    mock_import_model.assert_called_once()
    assert mock_import_model.call_args.kwargs["framework"] == "tflite"


@patch("iree.compiler.driver.import_model")
def test_import_unknown_framework_cli(mock_import_model, tmp_path):
    model = tmp_path / "model.pt"
    model.touch()
    output_dir = tmp_path / "out"
    result = runner.invoke(
        app,
        ["import", str(model), str(output_dir)],
    )
    assert result.exit_code != 0
    mock_import_model.assert_not_called()


# -- CLI: compile accepts existing import artifact ---------------------------


@patch("iree.compiler.driver.compile")
def test_compile_accepts_artifact_dir(mock_compile, tmp_path):
    """A directory containing metadata.json is forwarded as the metadata path,
    and framework detection is skipped (the artifact records its framework)."""
    artifact_dir = tmp_path / "imported"
    artifact_dir.mkdir()
    metadata = artifact_dir / "metadata.json"
    metadata.write_text("{}")
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["compile", str(artifact_dir), str(output_dir), "--backend", "host-cpu"]
    )

    assert result.exit_code == 0, result.stdout
    mock_compile.assert_called_once()
    assert mock_compile.call_args.kwargs["model"] == metadata


@patch("iree.compiler.driver.compile")
def test_compile_accepts_metadata_json_path(mock_compile, tmp_path):
    """A direct path to metadata.json is forwarded as-is."""
    artifact_dir = tmp_path / "imported"
    artifact_dir.mkdir()
    metadata = artifact_dir / "metadata.json"
    metadata.write_text("{}")
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app, ["compile", str(metadata), str(output_dir), "--backend", "host-cpu"]
    )

    assert result.exit_code == 0, result.stdout
    mock_compile.assert_called_once()
    assert mock_compile.call_args.kwargs["model"] == metadata


# -- CLI: create-host-cpu-config command --------------------------------------


@patch(
    "iree.compiler.tools.model_tools.host_cpu_config_gen.create_host_cpu_configuration_json"
)
def test_create_host_cpu_config_cli(mock_create_host_cpu_configuration_json, tmp_path):
    output_path = tmp_path / "config.json"
    result = runner.invoke(
        app,
        [
            "create-host-cpu-config",
            str(output_path),
            "--no-iree-feature-flags",
            "--additional-flag",
            "--flag-a",
            "--additional-flag",
            "--flag-b",
        ],
    )
    assert result.exit_code == 0, result.stdout
    mock_create_host_cpu_configuration_json.assert_called_once_with(
        output_path,
        additional_flags=["--flag-a", "--flag-b"],
        include_iree_feature_flags=False,
        include_llvm_feature_flags=True,
    )
    mock_create_host_cpu_configuration_json.reset_mock()
    result = runner.invoke(
        app,
        [
            "create-host-cpu-config",
            str(output_path),
            "--no-clang-feature-flags",
        ],
    )
    assert result.exit_code == 0, result.stdout
    mock_create_host_cpu_configuration_json.assert_called_once_with(
        output_path,
        additional_flags=[],
        include_iree_feature_flags=True,
        include_llvm_feature_flags=False,
    )


@pytest.fixture
def profile_path(tmp_path):
    path = tmp_path / "iree_compiler_profile.json"
    path.write_text(
        json.dumps(
            {
                "name": "iree.compiler.driver.compile",
                "wall": 10,
                "children": [
                    {"name": "import", "wall": 2},
                    {
                        "name": "compile",
                        "wall": 8,
                        "children": [
                            {"name": "cheap pass", "wall": 1},
                            {"name": "expensive pass", "wall": 6},
                        ],
                    },
                ],
            }
        )
    )
    return path


def test_dump_profile_sorts_and_indents(profile_path):
    result = runner.invoke(app, ["dump-profile", str(profile_path)])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    header = lines.index("    Wall (s)   % total  Region")
    assert lines[header + 1 : header + 6] == [
        "   10.000000    100.0%  iree.compiler.driver.compile",
        "    8.000000     80.0%    compile",
        "    6.000000     60.0%      expensive pass",
        "    1.000000     10.0%      cheap pass",
        "    2.000000     20.0%    import",
    ]
    assert "Shown 5 rows; hidden by depth: 0, by row limit: 0" in result.stdout


@pytest.mark.parametrize(
    "options, summary, absent",
    [
        (
            ["--max-depth", "0"],
            "Shown 1 rows; hidden by depth: 4, by row limit: 0",
            "import",
        ),
        (
            ["--max-depth", "1"],
            "Shown 3 rows; hidden by depth: 2, by row limit: 0",
            "pass",
        ),
        (
            ["--max-rows", "2"],
            "Shown 2 rows; hidden by depth: 0, by row limit: 3",
            "import",
        ),
        (
            ["--max-depth", "1", "--max-rows", "2"],
            "Shown 2 rows; hidden by depth: 2, by row limit: 1",
            "import",
        ),
    ],
)
def test_dump_profile_limits(profile_path, options, summary, absent):
    result = runner.invoke(app, ["dump-profile", str(profile_path), *options])
    assert result.exit_code == 0, result.output
    assert summary in result.stdout
    assert absent not in result.stdout
    assert "10.000000    100.0%" in result.stdout


def test_dump_profile_unlimited_rows_and_zero_total(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "name": "root",
                "wall": 0,
                "children": [{"name": f"child-{i}", "wall": 0} for i in range(40)],
            }
        )
    )
    limited = runner.invoke(app, ["dump-profile", str(path)])
    assert limited.exit_code == 0, limited.output
    assert "Shown 30 rows; hidden by depth: 0, by row limit: 11" in limited.stdout
    result = runner.invoke(app, ["dump-profile", str(path), "--max-rows", "0"])
    assert result.exit_code == 0, result.output
    assert "Shown 41 rows; hidden by depth: 0, by row limit: 0" in result.stdout
    assert "n/a" in result.stdout


@pytest.mark.parametrize("option", ["--max-rows", "--max-depth"])
def test_dump_profile_rejects_negative_limits(profile_path, option):
    result = runner.invoke(app, ["dump-profile", str(profile_path), option, "-1"])
    assert result.exit_code == 2


@pytest.mark.parametrize(
    "contents",
    [
        "not json",
        "[]",
        '{"name": "root"}',
        '{"name": "root", "wall": -1}',
        '{"name": "root", "wall": true}',
        '{"name": "root", "wall": NaN}',
        '{"name": "root", "wall": Infinity}',
        '{"name": "root", "wall": 1, "children": {}}',
        '{"name": "root", "wall": 1, "children": [null]}',
    ],
)
def test_dump_profile_rejects_invalid_reports(tmp_path, contents):
    path = tmp_path / "profile.json"
    path.write_text(contents)
    result = runner.invoke(app, ["dump-profile", str(path)])
    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)


def test_dump_profile_rejects_missing_file(tmp_path):
    result = runner.invoke(app, ["dump-profile", str(tmp_path / "missing.json")])
    assert result.exit_code == 2
