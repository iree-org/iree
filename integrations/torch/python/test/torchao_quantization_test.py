# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compares compiled torchao-quantized models against PyTorch."""

import pytest
import torch
from compile_utils import compile_programs
from torchao.quantization import (
    Int8DynamicActivationInt8WeightConfig,
    Int8DynamicActivationIntxWeightConfig,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
    PerGroup,
    quantize_,
)
from torchao.quantization.quant_primitives import MappingType


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            Int8DynamicActivationInt8WeightConfig(),
            id="int8_dynamic_activation_int8_weight",
        ),
        pytest.param(
            Int8DynamicActivationInt8WeightConfig(
                act_mapping_type=MappingType.ASYMMETRIC
            ),
            id="int8_dynamic_asymmetric_activation_int8_weight",
        ),
        pytest.param(Int8WeightOnlyConfig(), id="int8_weight_per_channel"),
        pytest.param(
            Int8WeightOnlyConfig(granularity=PerGroup(32)),
            id="int8_weight_per_group",
        ),
        pytest.param(
            Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int4, weight_granularity=PerGroup(32)
            ),
            id="int8_dynamic_activation_int4_weight",
        ),
        pytest.param(
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
            id="int4_weight_per_group",
        ),
    ],
)
def test_quantized_linear_matches_torch(config):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 512, bias=False)).eval()
    quantize_(model, config)
    x = torch.randn(1, 256)
    call = compile_programs({"main": torch.export.export(model, (x,))})

    result = call("main", x)

    with torch.no_grad():
        expected = model(x)
    torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-5)
