# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest
from dacite import DaciteError
from iree.compiler import driver
from iree.compiler.backends import DefaultBackends
from iree.compiler.driver import _CompileArgs
from iree.compiler.exceptions import CompilerDriverError, CompilerInputError
from iree.compiler.profiling import ProfileLevel
from iree.compiler.tools.encode_parameters import (
    EncodeParametersError,
    EncodeParametersTimeoutError,
)
from iree.core.config import ImportConfig
from iree.core.result import CompileResult, ImportResult

from dummy_importer import (
    DUMMY_COMPILE_CONFIG,
    DummyImporter,
    write_dummy_vmfb,
    write_parameter_encoding_artifacts,
)


def test_compile_args_get_comp_flags():
    """
    Test that _CompileArgs assembles the correct list of flags for the
    compiler.
    """
    # test no args
    assert _CompileArgs().get_comp_flags() == []
    # test individual args that go as flags to the compiler one by one
    assert _CompileArgs(extra_args=["my", "extra", "args"]).get_comp_flags() == [
        "my",
        "extra",
        "args",
    ]
    assert _CompileArgs(print_ir_before_all=True).get_comp_flags() == [
        "--mlir-print-ir-before-all"
    ]
    assert _CompileArgs(print_ir_after_all=True).get_comp_flags() == [
        "--mlir-print-ir-after-all"
    ]
    assert _CompileArgs(dump_compilation_phases_to="comp_phases").get_comp_flags() == [
        "--dump-compilation-phases-to=comp_phases"
    ]
    assert _CompileArgs(elide_weights=10203).get_comp_flags() == [
        "--mlir-elide-elementsattrs-if-larger=10203",
        "--mlir-elide-resource-strings-if-larger=81624",
    ]
    assert _CompileArgs(dump_pass_pipeline=True).get_comp_flags() == [
        "--print-pipeline-passes"
    ]
    assert _CompileArgs(print_debug_info=True).get_comp_flags() == [
        "--mlir-print-debuginfo"
    ]
    # test all args at once
    assert _CompileArgs(
        extra_args=["ex", "tra"],
        print_ir_before_all=True,
        print_ir_after_all=True,
        dump_compilation_phases_to="c_phases",
        elide_weights=102,
        dump_pass_pipeline=True,
        print_debug_info=True,
    ).get_comp_flags() == [
        "ex",
        "tra",
        "--dump-compilation-phases-to=c_phases",
        "--mlir-print-ir-before-all",
        "--mlir-print-ir-after-all",
        "--mlir-print-debuginfo",
        "--mlir-elide-elementsattrs-if-larger=102",
        "--mlir-elide-resource-strings-if-larger=816",
        "--print-pipeline-passes",
    ]


def test_compile_args_update_from_env() -> None:
    """
    Test that _CompileArgs updates its fields correctly from environment
    variables.
    """

    # test no env vars set
    args = _CompileArgs()
    args.update_from_env()
    assert args.dump_compilation_phases_to is None
    assert args.elide_weights is None

    # test no env vars, unchanged
    args = _CompileArgs(
        dump_compilation_phases_to="comp_phases",
        elide_weights=123,
    )
    args.update_from_env()
    assert args.dump_compilation_phases_to == str(Path("comp_phases").resolve())
    assert args.elide_weights == 123

    with pytest.MonkeyPatch.context() as m:
        # test all env vars set
        m.setenv("IREE_COMPILER_DUMP_COMPILATION_PHASES", "env_comp_phases")
        m.setenv("IREE_COMPILER_ELIDE_WEIGHTS", "456")
        args = _CompileArgs(elide_weights=123)
        args.update_from_env()
        assert args.dump_compilation_phases_to == str(Path("env_comp_phases").resolve())
        assert args.elide_weights == 456

    # Invalid int value for IREE_COMPILER_ELIDE_WEIGHTS
    with pytest.MonkeyPatch.context() as m:
        m.setenv("IREE_COMPILER_ELIDE_WEIGHTS", "not_an_int")
        args = _CompileArgs()
        args.update_from_env()
        assert args.elide_weights is None


@mock.patch("iree.compiler.driver.BackendConfig")
def test_compile_args_pass_to_backend(
    mock_get_backend, get_model_mlir_path, tmp_path, monkeypatch
):
    """Test that driver.compile passes the args to the backend."""
    monkeypatch.chdir(tmp_path)
    mock_backend = mock.Mock()
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile.side_effect = write_dummy_vmfb
    mock_get_backend.return_value = mock_backend

    compiled_model = driver.compile(
        get_model_mlir_path,
        output_dir=tmp_path / "output",
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=False,
        extra_args=["ex", "tra"],
        print_ir_before_all=True,
        print_ir_after_all=True,
        dump_compilation_phases_to="c_phases",
        elide_weights=102,
    )

    c_phases_path = Path("c_phases").resolve()
    mock_backend.add_additional_flags.assert_called_once_with(
        [
            "ex",
            "tra",
            f"--dump-compilation-phases-to={c_phases_path}",
            "--mlir-print-ir-before-all",
            "--mlir-print-ir-after-all",
            "--mlir-elide-elementsattrs-if-larger=102",
            "--mlir-elide-resource-strings-if-larger=816",
        ]
    )
    assert compiled_model.vmfb == tmp_path / "output" / "model.vmfb"
    assert compiled_model.vmfb.read_bytes() == b"dummy_compiled_model"


@mock.patch("iree.compiler.driver.BackendConfig")
def test_compile_args_pass_none_to_backend(
    mock_get_backend, get_model_mlir_path, tmp_path
):
    """
    Test that driver.compile passes no args to the backend if none are
    supplied.
    """
    mock_backend = mock_get_backend.return_value
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile.side_effect = write_dummy_vmfb

    compiled_model = driver.compile(
        get_model_mlir_path,
        output_dir=tmp_path / "output",
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=False,
    )

    mock_backend.add_additional_flags.assert_not_called()
    assert compiled_model.vmfb == tmp_path / "output" / "model.vmfb"
    assert compiled_model.vmfb.read_bytes() == b"dummy_compiled_model"


@mock.patch("iree.compiler.driver.BackendConfig")
def test_compile_args_dump_input_ir(mock_get_backend, get_model_mlir_path, tmp_path):
    """
    Test that driver.compile exports direct IR input as import stage dump
    if dump_compilation_phases_to is set.
    Test this with IR input.
    """
    mock_backend = mock_get_backend.return_value
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile.side_effect = write_dummy_vmfb

    dump_dir = tmp_path / "dumped"
    compiled_model = driver.compile(
        get_model_mlir_path,
        output_dir=tmp_path / "output",
        backend_config=DefaultBackends.HOST_CPU,
        dump_compilation_phases_to=str(dump_dir),
    )

    dumped_files = sorted(dump_dir.glob("import.*.input-ir.mlir"))
    assert len(dumped_files) == 1
    assert dumped_files[0].exists()
    assert compiled_model == CompileResult(
        vmfb=tmp_path / "output" / "model.vmfb",
        compile_config=DUMMY_COMPILE_CONFIG,
        encoded_irpa=None,
    )
    assert compiled_model.vmfb.read_bytes() == b"dummy_compiled_model"


@pytest.mark.parametrize(
    "profile", [ProfileLevel.OFF, ProfileLevel.PHASES, ProfileLevel.PASSES]
)
def test_compile_reports_iree_opt_dump_failure(tmp_path, profile, capfd):
    model = tmp_path / "invalid.mlir"
    model.write_text("invalid input")
    backend = DefaultBackends.HOST_CPU.path()
    with pytest.raises(CompilerDriverError) as raised:
        driver.compile(
            model,
            framework="example",
            backend_config=backend,
            output_dir=tmp_path / "output",
            dump_compilation_phases_to=str(tmp_path / "dumps"),
            workdir=tmp_path,
            profile=profile,
        )

    assert isinstance(raised.value.__cause__, subprocess.CalledProcessError)
    assert f"iree-opt failed to dump the input IR for {model}" in str(raised.value)
    assert raised.value.framework == "example"
    assert raised.value.backend == backend
    assert "invalid.mlir:1:" in capfd.readouterr().err


@mock.patch("iree.compiler.driver.BackendConfig")
def test_compile_mlir_with_parameter_encoding(
    mock_get_backend, get_model_mlir_path, tmp_path
):
    """Test that driver.compile with .mlir input and enable_parameter_encoding delegates to backend.compile_with_parameter_encoding."""
    mock_backend = mock.Mock()
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile_with_parameter_encoding.side_effect = (
        write_parameter_encoding_artifacts
    )
    mock_get_backend.return_value = mock_backend

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    compiled_model = driver.compile(
        get_model_mlir_path,
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=True,
        output_dir=output_dir,
    )

    mock_backend.compile_with_parameter_encoding.assert_called_once()
    mock_backend.compile.assert_not_called()
    assert isinstance(compiled_model.vmfb, Path)
    assert compiled_model.vmfb == output_dir / "model.vmfb"
    assert compiled_model.encoded_irpa == output_dir / "output.irpa"


@mock.patch("iree.compiler.driver.BackendConfig", autospec=True)
def test_compile_args_forward_dump_dir_to_importer(
    mock_backend_config, dummy_plugin_manager, tmp_path
):
    """
    Test that driver.compile forwards dump_compilation_phases_to
    to importer for non-IR inputs.
    Test this with a (dummy) non-IR model as input (not IR).
    """
    mock_backend = mock_backend_config.return_value
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile.side_effect = write_dummy_vmfb
    mock_backend.get_importer_name.return_value = DummyImporter.FRAMEWORK

    dump_dir = tmp_path / "dumped"
    compiled_model = driver.compile(
        Path("dummy_model"),
        output_dir=tmp_path / "output",
        backend_config=DefaultBackends.HOST_CPU,
        framework=DummyImporter.FRAMEWORK,
        pm=dummy_plugin_manager,
        dump_compilation_phases_to=str(dump_dir),
        elide_weights=102,
    )

    importer = DummyImporter.last_instance
    assert importer is not None
    assert importer._dump_compilation_phases_to == dump_dir
    assert importer._elide_weights == 102
    assert compiled_model == CompileResult(
        vmfb=tmp_path / "output" / "model.vmfb",
        compile_config=DUMMY_COMPILE_CONFIG,
        import_config=ImportConfig(framework=DummyImporter.FRAMEWORK),
        encoded_irpa=None,
    )
    assert compiled_model.vmfb.read_bytes() == b"dummy_compiled_model"


@mock.patch("iree.compiler.driver.BackendConfig", autospec=True)
def test_compile_with_parameter_encoding_delegates_to_backend(
    mock_backend_config, dummy_plugin_manager, tmp_path
):
    """Test that compile with enable_parameter_encoding delegates to backend.compile_with_parameter_encoding."""
    mock_backend = mock_backend_config.return_value
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile_with_parameter_encoding.side_effect = (
        write_parameter_encoding_artifacts
    )
    mock_backend.get_importer_name.return_value = DummyImporter.FRAMEWORK

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    compiled_model = driver.compile(
        Path("dummy_model"),
        backend_config=DefaultBackends.HOST_CPU,
        framework=DummyImporter.FRAMEWORK,
        pm=dummy_plugin_manager,
        enable_parameter_encoding=True,
        output_dir=output_dir,
    )

    mock_backend.compile_with_parameter_encoding.assert_called_once()
    mock_backend.compile.assert_not_called()
    assert isinstance(compiled_model.vmfb, Path)
    assert compiled_model.vmfb == output_dir / "model.vmfb"
    assert compiled_model.encoded_irpa == output_dir / "output.irpa"


@pytest.mark.parametrize(
    "error",
    [
        EncodeParametersError("encoder failed"),
        EncodeParametersTimeoutError("encoder timed out"),
    ],
)
def test_compile_reports_parameter_encoding_failure(
    error, get_model_mlir_path, tmp_path
):
    backend = DefaultBackends.HOST_CPU.path()
    with mock.patch.object(
        driver.BackendConfig, "compile_with_parameter_encoding", side_effect=error
    ), pytest.raises(CompilerDriverError) as raised:
        driver.compile(
            get_model_mlir_path,
            framework="example",
            backend_config=backend,
            enable_parameter_encoding=True,
            output_dir=tmp_path / "output",
        )

    assert raised.value.__cause__ is error
    assert raised.value.framework == "example"
    assert raised.value.backend == backend
    assert f"Encoding the parameters of {get_model_mlir_path} failed: {error}" in str(
        raised.value
    )


@mock.patch("iree.compiler.driver.BackendConfig", autospec=True)
def test_compile_accepts_import_result(
    mock_backend_config, dummy_plugin_manager, tmp_path
):
    """``driver.compile`` should reuse a pre-built ImportResult: skip the
    importer entirely and feed its mlirbc straight to the backend."""
    mlirbc = tmp_path / "imported_model.mlirbc"
    mlirbc.write_bytes(b"")
    import_result = ImportResult(
        imported_model=mlirbc,
        import_config=ImportConfig(framework=DummyImporter.FRAMEWORK),
    )

    mock_backend = mock_backend_config.return_value
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile.side_effect = write_dummy_vmfb

    compiled = driver.compile(
        import_result,
        output_dir=tmp_path / "out",
        backend_config=DefaultBackends.HOST_CPU,
        pm=dummy_plugin_manager,
    )

    # The importer plugin must not have been invoked — the artifact is reused.
    assert DummyImporter.last_instance is None
    # The backend should have received the ImportResult's mlirbc path.
    backend_compile_kwargs = mock_backend.compile.call_args.kwargs
    assert backend_compile_kwargs["input_file"] == mlirbc
    # The import_config flows through into the compile result.
    assert compiled.import_config == ImportConfig(framework=DummyImporter.FRAMEWORK)


@mock.patch("iree.compiler.driver.BackendConfig", autospec=True)
def test_compile_accepts_metadata_json_path(
    mock_backend_config, dummy_plugin_manager, tmp_path
):
    """A Path to an import artifact’s ``metadata.json`` should be loaded and reused."""
    artifact_dir = tmp_path / "imported"
    artifact_dir.mkdir()
    mlirbc = artifact_dir / "imported_model.mlirbc"
    mlirbc.write_bytes(b"")
    metadata_path = ImportResult(
        imported_model=mlirbc,
        import_config=ImportConfig(framework=DummyImporter.FRAMEWORK),
    ).save(artifact_dir)

    mock_backend = mock_backend_config.return_value
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.compile.side_effect = write_dummy_vmfb

    compiled = driver.compile(
        metadata_path,
        output_dir=tmp_path / "out",
        backend_config=DefaultBackends.HOST_CPU,
        pm=dummy_plugin_manager,
    )

    assert DummyImporter.last_instance is None
    assert mock_backend.compile.call_args.kwargs["input_file"] == mlirbc
    assert compiled.import_config == ImportConfig(framework=DummyImporter.FRAMEWORK)


def test_compile_reports_missing_import_metadata(tmp_path):
    metadata = tmp_path / "metadata.json"
    with pytest.raises(CompilerInputError) as raised:
        driver.compile(metadata, output_dir=tmp_path)

    assert str(metadata) in str(raised.value)
    assert isinstance(raised.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize(
    "contents, cause",
    [
        ("{", json.JSONDecodeError),
        ('{"schema_version": 999}', ValueError),
        ("{}", DaciteError),
    ],
)
def test_compile_reports_invalid_import_metadata(tmp_path, contents, cause):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(contents)
    with pytest.raises(CompilerInputError) as raised:
        driver.compile(metadata, output_dir=tmp_path)

    assert str(metadata) in str(raised.value)
    assert isinstance(raised.value.__cause__, cause)
    assert str(raised.value.__cause__) in str(raised.value)


def test_import_model_runs_importer_and_writes_artifact(dummy_plugin_manager, tmp_path):
    """``driver.import_model`` drives the importer with output_dir as the final
    artifact location and returns its ImportResult."""
    output_dir = tmp_path / "out"

    result = driver.import_model(
        Path("dummy_model"),
        framework=DummyImporter.FRAMEWORK,
        pm=dummy_plugin_manager,
        output_dir=output_dir,
    )

    importer = DummyImporter.last_instance
    assert importer is not None
    # Importer instantiated with the user's output_dir (not a tempdir).
    assert importer.output_dir == output_dir.resolve()
    # Importer also receives a workdir distinct from output_dir, so intermediates
    # like ir_before_iree_opt.mlirbc don't leak into the final artifact dir.
    assert importer.workdir != importer.output_dir
    # The returned ImportResult points at the artifact the importer wrote.
    assert result == ImportResult(
        imported_model=output_dir.resolve() / "imported_model.mlirbc",
        import_config=ImportConfig(framework=DummyImporter.FRAMEWORK),
    )
    assert result.imported_model.read_bytes() == b"dummy-ir"


@pytest.mark.parametrize("path_type", [str, Path])
def test_compile_rejects_unknown_backend(tmp_path, path_type):
    with pytest.raises(CompilerInputError, match="missing-backend.json"):
        driver.compile(
            object(),
            backend_config=path_type(tmp_path / "missing-backend.json"),
            output_dir=tmp_path,
        )


@pytest.mark.parametrize(
    "contents, cause",
    [
        ("{", json.JSONDecodeError),
        ('{"schema_version": 999}', ValueError),
        ('{"drivers": []}', DaciteError),
        ('{"target_device": [], "drivers": [], "dynamic_flags": ["{typo}"]}', KeyError),
    ],
)
def test_compile_reports_invalid_backend_config(tmp_path, contents, cause):
    config = tmp_path / "invalid.json"
    config.write_text(contents)
    with pytest.raises(CompilerInputError) as raised:
        driver.compile(object(), backend_config=config, output_dir=tmp_path)

    assert str(config) in str(raised.value)
    assert isinstance(raised.value.__cause__, cause)
    assert str(raised.value.__cause__) in str(raised.value)


def test_compile_preserves_unexpected_error_with_context(tmp_path):
    output_file = tmp_path / "output"
    output_file.touch()
    with pytest.raises(FileExistsError) as raised:
        driver.compile(
            object(),
            framework="example",
            backend_config="host-cpu",
            output_dir=output_file,
        )

    assert raised.value.__notes__ == [
        "in iree.compiler.driver.compile(framework='example', backend=host-cpu)"
    ]


@pytest.mark.parametrize(
    "env_value, expected", [("0", False), ("false", False), ("1", True), ("true", True)]
)
def test_boolean_environment_overrides(monkeypatch, env_value, expected):
    monkeypatch.setenv("IREE_COMPILER_DUMP_PASS_PIPELINE", env_value)
    monkeypatch.setenv("IREE_COMPILER_PRINT_DEBUG_INFO", env_value)
    args = _CompileArgs(dump_pass_pipeline=not expected, print_debug_info=not expected)
    args.update_from_env()
    assert args.dump_pass_pipeline is expected
    assert args.print_debug_info is expected


@pytest.mark.parametrize("run", [driver.compile, driver.import_model])
@pytest.mark.parametrize(
    "variable, value",
    [
        ("IREE_COMPILER_PRINT_DEBUG_INFO", "maybe"),
        ("IREE_COMPILER_DUMP_PASS_PIPELINE", ""),
    ],
)
def test_invalid_boolean_override_raises(run, variable, value, monkeypatch, tmp_path):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError) as raised:
        run(object(), output_dir=tmp_path)
    assert str(raised.value) == f"Invalid boolean value for {variable}: {value!r}"


def test_compile_args_profile_level_from_env() -> None:
    args = _CompileArgs()
    args.update_from_env()
    assert args.profile is ProfileLevel.OFF

    with pytest.MonkeyPatch.context() as m:
        m.setenv("IREE_COMPILER_PROFILE", "2")
        args = _CompileArgs()
        args.update_from_env()
        assert args.profile is ProfileLevel.PASSES

    with pytest.MonkeyPatch.context() as m:
        m.setenv("IREE_COMPILER_PROFILE", "3")
        args = _CompileArgs()
        args.update_from_env()
        assert args.profile is ProfileLevel.OFF

    with pytest.MonkeyPatch.context() as m:
        m.setenv("IREE_COMPILER_PROFILE", "not_an_int")
        args = _CompileArgs(profile=ProfileLevel.PHASES)
        args.update_from_env()
        assert args.profile is ProfileLevel.PHASES

    # Deliberately out of range, which is why the type has to be ignored: the
    # point is that a caller bypassing the enum still gets a valid level back.
    args = _CompileArgs(profile=3)  # type: ignore
    args.update_from_env()
    assert args.profile is ProfileLevel.OFF


def test_profiling_writes_the_report_into_the_workdir(dummy_plugin_manager, tmp_path):
    """The report is workdir scratch and stays out of the artifact dir."""
    output_dir = tmp_path / "out"
    workdir = tmp_path / "work"

    driver.import_model(
        Path("dummy_model"),
        framework=DummyImporter.FRAMEWORK,
        pm=dummy_plugin_manager,
        output_dir=output_dir,
        workdir=workdir,
        profile=ProfileLevel.PHASES,
    )

    report = json.loads((workdir / "iree_compiler_profile.json").read_text())
    assert report["name"] == "iree.compiler.driver.import_model"
    assert [child["name"] for child in report["children"]] == [
        "import [driver-test]",
        "save import artifact",
    ]
    assert not (output_dir / "iree_compiler_profile.json").exists()


def test_profiling_without_a_persistent_workdir_warns_and_keeps_going(
    dummy_plugin_manager, tmp_path, caplog
):
    """IREE_COMPILER_PROFILE is process-wide, so it must not break workdir-less callers."""
    output_dir = tmp_path / "out"
    result = driver.import_model(
        Path("dummy_model"),
        framework=DummyImporter.FRAMEWORK,
        pm=dummy_plugin_manager,
        output_dir=output_dir,
        profile=ProfileLevel.PHASES,
    )

    assert result.imported_model.read_bytes() == b"dummy-ir"
    assert "no persistent workdir" in caplog.text
    assert not (output_dir / "iree_compiler_profile.json").exists()
