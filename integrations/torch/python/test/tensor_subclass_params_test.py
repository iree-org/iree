# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for externalizing parameters that are tensor subclasses.

torchao quantized weights are the tensor subclasses under test.
"""

from pathlib import Path

import pytest
import torch
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

from iree.importers.torch.exporter import export
from iree.importers.torch.fx_programs import FxProgramsBuilder
from iree.importers.torch.params import (
    ParameterArchive,
    ParameterArchiveBuilder,
    externalize_exported_programs,
)


def _int8_linear() -> torch.nn.Module:
    model = torch.nn.Sequential(torch.nn.Linear(16, 8)).eval()
    quantize_(model, Int8DynamicActivationInt8WeightConfig())
    return model


class _Counter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)
        self.register_buffer("calls", torch.zeros(16))


def _two_programs(root: torch.nn.Module) -> FxProgramsBuilder:
    fxb = FxProgramsBuilder(root)

    @fxb.export_program(args=(torch.randn(2, 16),))
    def first(module, x):
        module.calls.add_(1.0)
        return module.linear(x) + module.calls

    @fxb.export_program(args=(torch.randn(3, 16),))
    def second(module, x):
        return module.linear(x) * 2.0

    return fxb


def test_add_tensor_rejects_tensor_subclasses():
    weight = _int8_linear()[0].weight
    with pytest.raises(TypeError, match="tensor subclass"):
        ParameterArchiveBuilder().add_tensor("0.weight", weight)


def test_externalize_exported_programs_requires_decomposition(tmp_path: Path):
    program = torch.export.export(_int8_linear(), (torch.randn(2, 16),), strict=True)
    with pytest.raises(ValueError, match="run_decompositions"):
        with externalize_exported_programs({"main": program}, tmp_path / "w.irpa"):
            pass
    assert not (tmp_path / "w.irpa").exists()


def test_quantized_weights_are_shared_between_programs(tmp_path: Path):
    root = _Counter().eval()
    quantize_(root, Int8DynamicActivationInt8WeightConfig())
    fxb = _two_programs(root)

    # Each decomposition unwraps the Int8Tensor weight into new tensors; the
    # builder points every program at the first program's tensors again.
    key = "root.linear.parametrizations.weight.original0"
    first, second = fxb.programs["first"], fxb.programs["second"]
    assert first.state_dict[key] is second.state_dict[key]
    fxb.save(tmp_path / "programs.json")

    output = export(fxb, parameter_archive=tmp_path / "w.irpa")
    assert output.parameter_archive == tmp_path / "w.irpa"
    archive = dict(ParameterArchive(tmp_path / "w.irpa", mmap=False).items())
    assert key in archive and "root.linear.bias" in archive
    # The mutated buffer is state and stays in the IR.
    assert "root.calls" not in archive
    asm = str(output.mlir_module)
    weight_globals = [
        line
        for line in asm.splitlines()
        if "util.global private" in line and f'"model"::"{key}"' in line
    ]
    assert len(weight_globals) == 1, weight_globals
