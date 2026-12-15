# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from pathlib import Path
from unittest import mock

from iree.compiler.backends import BackendConfig, DefaultBackends


@mock.patch(
    "iree.compiler.backends.general_backend.get_target_triple",
    return_value="x86_64-linux-gnu",
)
@mock.patch("iree.compiler.backends.general_backend.encode_parameters")
@mock.patch("iree.compiler.compile_file")
def test_compile_with_parameter_encoding(
    mock_compile_file: mock.MagicMock,
    mock_encode_params: mock.MagicMock,
    _mock_target_triple: mock.MagicMock,
    tmp_path: Path,
) -> None:
    """Test the 3-stage parameter encoding compilation flow."""
    input_file = tmp_path / "input.mlir"
    input_file.write_text("dummy mlir")
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    def compile_side_effect(
        *,
        input_file,
        output_file,
        extra_args=None,
        target_backends=None,
        output_mlir_debuginfo=None,
    ):
        Path(output_file).write_bytes(b"compiled_bytes")
        encoder_mlir = output_dir / "encoder.mlirbc"
        if not encoder_mlir.exists():
            encoder_mlir.write_text("encoder mlir")

    mock_compile_file.side_effect = compile_side_effect

    def encode_side_effect(module, output_path, input_irpa):
        output_path.write_bytes(b"encoded params")

    mock_encode_params.side_effect = encode_side_effect

    backend = BackendConfig(DefaultBackends.HOST_CPU.path())
    result = backend.compile_with_parameter_encoding(
        input_file=input_file,
        output_file=output_dir / "model.vmfb",
    )

    # Verify all stages ran
    assert mock_compile_file.call_count == 2
    mock_encode_params.assert_called_once()

    # Stage 1: main compilation includes parameter encoding flags
    stage1_args = mock_compile_file.call_args_list[0][1]["extra_args"]
    assert any("--iree-parameter-encoder-output-file=" in a for a in stage1_args)

    # Stage 2: encoder compiled directly with llvm-cpu flags (no BackendConfig)
    stage2_args = set(mock_compile_file.call_args_list[1][1]["extra_args"])
    expected_stage2_flags = {
        "--iree-hal-target-device=local",
        "--iree-hal-local-target-device-backends=llvm-cpu",
        "--iree-hal-local-host-device-backends=llvm-cpu",
        "--iree-llvmcpu-target-cpu-features=host",
        "--iree-llvmcpu-target-triple=x86_64-linux-gnu",
    }
    assert stage2_args == expected_stage2_flags

    assert result == output_dir / "output.irpa"
    assert not (output_dir / "input.irpa").exists()
    assert (output_dir / "output.irpa").exists()
    # Both encoder stages are intermediates and leave nothing behind.
    assert not (output_dir / "encoder.vmfb").exists()
    assert not (output_dir / "encoder.mlirbc").exists()
    assert mock_encode_params.call_args[1]["input_irpa"] is None


@mock.patch("iree.compiler.backends.general_backend.encode_parameters")
@mock.patch("iree.compiler.compile_file")
def test_compile_with_parameter_encoding_reads_the_import_archive(
    mock_compile_file: mock.MagicMock,
    mock_encode_params: mock.MagicMock,
    tmp_path: Path,
) -> None:
    """Parameters the IR references but does not contain are in neither the IR
    nor the encoder module, so the archive holding them has to be handed over."""
    input_file = tmp_path / "input.mlir"
    input_file.write_text("dummy mlir")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    archive = tmp_path / "weights.irpa"
    archive.write_bytes(b"weights")

    def compile_side_effect(
        *,
        input_file,
        output_file,
        extra_args=None,
        target_backends=None,
        output_mlir_debuginfo=None,
    ):
        Path(output_file).write_bytes(b"compiled_bytes")
        encoder_mlir = output_dir / "encoder.mlirbc"
        if not encoder_mlir.exists():
            encoder_mlir.write_text("encoder mlir")

    mock_compile_file.side_effect = compile_side_effect

    def encode_side_effect(module, output_path, input_irpa):
        output_path.write_bytes(b"encoded params")

    mock_encode_params.side_effect = encode_side_effect

    backend = BackendConfig(DefaultBackends.HOST_CPU.path())
    result = backend.compile_with_parameter_encoding(
        input_file=input_file,
        output_file=output_dir / "model.vmfb",
        input_irpa=archive,
    )

    assert result == output_dir / "output.irpa"
    assert mock_encode_params.call_args[1]["input_irpa"] == archive
    assert archive.read_bytes() == b"weights"


@mock.patch("iree.compiler.backends.general_backend.encode_parameters")
@mock.patch("iree.compiler.compile_file")
def test_compile_with_parameter_encoding_no_encoder(
    mock_compile_file: mock.MagicMock,
    mock_encode_params: mock.MagicMock,
    tmp_path: Path,
) -> None:
    """Test parameter encoding when model has no parameters (no encoder generated)."""
    input_file = tmp_path / "input.mlir"
    input_file.write_text("dummy mlir")
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    def compile_side_effect(
        *,
        input_file,
        output_file,
        extra_args=None,
        target_backends=None,
        output_mlir_debuginfo=None,
    ):
        Path(output_file).write_bytes(b"compiled_bytes")

    mock_compile_file.side_effect = compile_side_effect

    backend = BackendConfig(DefaultBackends.HOST_CPU.path())
    result = backend.compile_with_parameter_encoding(
        input_file=input_file,
        output_file=output_dir / "model.vmfb",
    )

    # Only stage 1 should run
    mock_compile_file.assert_called_once()
    mock_encode_params.assert_not_called()

    assert result is None
    assert not (output_dir / "output.irpa").exists()
    assert not (output_dir / "encoder.vmfb").exists()
