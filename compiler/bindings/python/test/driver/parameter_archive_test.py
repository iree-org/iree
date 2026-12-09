# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for the parameter archive: the weights an importer keeps out of the IR
and writes beside the imported model for the compile to consume."""

from unittest import mock

import pytest
from iree.compiler import driver
from iree.compiler.backends import DefaultBackends
from iree.compiler.exceptions import CompilerDriverError
from iree.core.result import ImportResult

from dummy_importer import (
    DUMMY_COMPILE_CONFIG,
    DUMMY_COMPILE_CONFIG_WITHOUT_EXTERNAL_PARAMETERS,
    DummyExternalWeightsImporter,
    DummyImporter,
    write_dummy_vmfb,
    write_parameter_encoding_artifacts,
)


@mock.patch("iree.compiler.driver.BackendConfig")
def test_import_archive_reaches_the_backend_and_is_consumed(
    mock_get_backend, dummy_plugin_manager, tmp_path
):
    """An importer that externalized its weights has to tell the backend where
    the values live; the encoder folds them in, so the archive does not
    survive the compile."""
    mock_backend = mock.Mock()
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.get_importer_name.return_value = DummyExternalWeightsImporter.FRAMEWORK
    mock_backend.compile_with_parameter_encoding.side_effect = (
        write_parameter_encoding_artifacts
    )
    mock_get_backend.return_value = mock_backend

    output_dir = tmp_path / "output"
    workdir = tmp_path / "workdir"
    compiled_model = driver.compile(
        object(),
        framework=DummyExternalWeightsImporter.FRAMEWORK,
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=True,
        pm=dummy_plugin_manager,
        output_dir=output_dir,
        workdir=workdir,
    )

    _, kwargs = mock_backend.compile_with_parameter_encoding.call_args
    assert kwargs["input_irpa"] == workdir / "weights.irpa"
    # Consumed by the encoder, so it is gone once the compile returns and never
    # lands next to the vmfb.
    assert not (workdir / "weights.irpa").exists()
    assert not (output_dir / "weights.irpa").exists()
    assert compiled_model.encoded_irpa == output_dir / "output.irpa"


def test_import_artifact_records_its_archive(dummy_plugin_manager, tmp_path):
    """The two-step export-then-compile flow has to carry the archive across,
    so it survives a round trip through metadata.json."""
    artifact_dir = tmp_path / "artifact"
    imported = driver.import_model(
        object(),
        framework=DummyExternalWeightsImporter.FRAMEWORK,
        externalize_parameters=True,
        pm=dummy_plugin_manager,
        output_dir=artifact_dir,
        workdir=artifact_dir,
    )
    assert imported.input_irpa == artifact_dir / "weights.irpa"

    reloaded = ImportResult.load(ImportResult.metadata_path(artifact_dir))
    assert reloaded.input_irpa == imported.input_irpa


@mock.patch("iree.compiler.driver.BackendConfig")
def test_importer_without_an_archive_hands_the_backend_nothing(
    mock_get_backend, dummy_plugin_manager, tmp_path
):
    """An importer that inlined its weights leaves them in the IR, where the
    encoder picks them up directly, so there is nothing to hand over."""
    mock_backend = mock.Mock()
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.get_importer_name.return_value = DummyImporter.FRAMEWORK
    mock_backend.compile_with_parameter_encoding.side_effect = (
        write_parameter_encoding_artifacts
    )
    mock_get_backend.return_value = mock_backend

    output_dir = tmp_path / "output"
    driver.compile(
        object(),
        framework=DummyImporter.FRAMEWORK,
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=True,
        pm=dummy_plugin_manager,
        output_dir=output_dir,
    )

    _, kwargs = mock_backend.compile_with_parameter_encoding.call_args
    assert kwargs["input_irpa"] is None


def test_import_without_externalizing_keeps_weights_in_the_ir(
    dummy_plugin_manager, tmp_path
):
    """Externalizing is only safe when the encoder will consolidate the values
    back in, so an import that will not be encoded has to inline them."""
    imported = driver.import_model(
        object(),
        framework=DummyExternalWeightsImporter.FRAMEWORK,
        pm=dummy_plugin_manager,
        output_dir=tmp_path / "artifact",
    )
    assert imported.input_irpa is None


@mock.patch("iree.compiler.driver.BackendConfig")
def test_compile_tells_the_importer_whether_parameters_are_encoded(
    mock_get_backend, dummy_plugin_manager, tmp_path
):
    """The importer cannot see the compile flags, so compile has to pass this
    down; without it there is no way to decide whether to externalize."""
    mock_backend = mock.Mock()
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG
    mock_backend.get_importer_name.return_value = DummyImporter.FRAMEWORK
    mock_backend.compile.side_effect = write_dummy_vmfb
    mock_get_backend.return_value = mock_backend

    driver.compile(
        object(),
        framework=DummyImporter.FRAMEWORK,
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=False,
        pm=dummy_plugin_manager,
        output_dir=tmp_path / "off",
    )
    assert DummyImporter.last_instance is not None
    assert DummyImporter.last_instance._externalize_parameters is False

    mock_backend.compile_with_parameter_encoding.side_effect = (
        write_parameter_encoding_artifacts
    )
    driver.compile(
        object(),
        framework=DummyImporter.FRAMEWORK,
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=True,
        pm=dummy_plugin_manager,
        output_dir=tmp_path / "on",
    )
    assert DummyImporter.last_instance._externalize_parameters is True


@mock.patch("iree.compiler.driver.BackendConfig")
def test_backend_without_external_parameters_still_encodes(
    mock_get_backend, dummy_plugin_manager, tmp_path
):
    """A pipeline that needs the values in the module only rules out the
    importer externalizing them. The encoder hoists the parameters itself, so
    it still runs and the weights reach the archive from inside the module."""
    mock_backend = mock.Mock()
    mock_backend.compile_config = DUMMY_COMPILE_CONFIG_WITHOUT_EXTERNAL_PARAMETERS
    mock_backend.get_importer_name.return_value = DummyExternalWeightsImporter.FRAMEWORK
    mock_backend.compile_with_parameter_encoding.side_effect = (
        write_parameter_encoding_artifacts
    )
    mock_get_backend.return_value = mock_backend

    output_dir = tmp_path / "output"
    workdir = tmp_path / "workdir"
    compiled_model = driver.compile(
        object(),
        framework=DummyExternalWeightsImporter.FRAMEWORK,
        backend_config=DefaultBackends.HOST_CPU,
        enable_parameter_encoding=True,
        pm=dummy_plugin_manager,
        output_dir=output_dir,
        workdir=workdir,
    )

    mock_backend.compile.assert_not_called()
    _, kwargs = mock_backend.compile_with_parameter_encoding.call_args
    assert kwargs["input_irpa"] is None
    assert DummyExternalWeightsImporter.last_instance is not None
    assert DummyExternalWeightsImporter.last_instance._externalize_parameters is False
    assert not (workdir / "weights.irpa").exists()
    assert compiled_model.encoded_irpa == output_dir / "output.irpa"


@pytest.mark.parametrize(
    ("compile_config", "enable_parameter_encoding"),
    [
        pytest.param(
            DUMMY_COMPILE_CONFIG_WITHOUT_EXTERNAL_PARAMETERS,
            True,
            id="backend-needs-them-inline",
        ),
        pytest.param(DUMMY_COMPILE_CONFIG, False, id="no-encoder"),
    ],
)
@mock.patch("iree.compiler.driver.BackendConfig")
def test_compiling_an_externalized_artifact_without_the_encoder_fails(
    mock_get_backend,
    compile_config,
    enable_parameter_encoding,
    dummy_plugin_manager,
    tmp_path,
):
    """Both choices are already baked into the artifact, so neither can be taken
    back at compile time: without the encoder nothing folds the values back in,
    and a pipeline that needs them in the module cannot compile this IR at
    all. Either way a vmfb here would reference parameters nothing provides."""
    artifact_dir = tmp_path / "artifact"
    imported = driver.import_model(
        object(),
        framework=DummyExternalWeightsImporter.FRAMEWORK,
        externalize_parameters=True,
        pm=dummy_plugin_manager,
        output_dir=artifact_dir,
        workdir=artifact_dir,
    )
    assert imported.input_irpa == artifact_dir / "weights.irpa"

    mock_backend = mock.Mock()
    mock_backend.compile_config = compile_config
    mock_backend.compile.side_effect = write_dummy_vmfb
    mock_get_backend.return_value = mock_backend

    output_dir = tmp_path / "output"
    with pytest.raises(CompilerDriverError) as raised:
        driver.compile(
            imported,
            backend_config=DefaultBackends.HOST_CPU,
            enable_parameter_encoding=enable_parameter_encoding,
            pm=dummy_plugin_manager,
            output_dir=output_dir,
        )

    assert isinstance(raised.value.__cause__, ValueError)
    assert str(artifact_dir / "weights.irpa") in str(raised.value.__cause__)
    mock_backend.compile.assert_not_called()
    mock_backend.compile_with_parameter_encoding.assert_not_called()
    assert not (output_dir / "model.vmfb").exists()
