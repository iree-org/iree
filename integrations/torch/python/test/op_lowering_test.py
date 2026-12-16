# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Checks which ops PyTorch ops become in the torch dialect and in IREE input IR."""

import pytest
import torch
from iree.compiler.ir import Operation, WalkOrder, WalkResult
from iree.importers.torch import import_programs


class SafeSoftmax(torch.nn.Module):
    def forward(self, x):
        return torch.ops.aten._safe_softmax(x, dim=0)


class Interpolate(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        return torch.nn.functional.interpolate(
            x, size=(25, 42), mode=self.mode, align_corners=False
        )


class SplitLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 3 * 16)

    def forward(self, x):
        return self.linear(x).split(16, dim=2)


class WeightNormConv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.utils.parametrizations.weight_norm(
            torch.nn.Conv2d(3, 7, kernel_size=3), name="weight", dim=2
        )

    def forward(self, x):
        return self.conv(x)


class Diff(torch.nn.Module):
    def forward(self, x, prepend):
        return torch.diff(x, n=1, dim=-1, prepend=prepend)


class Erfinv(torch.nn.Module):
    def forward(self, x):
        return torch.erfinv(x)


class Multiply(torch.nn.Module):
    def forward(self, x, y):
        return torch.multiply(x, y)


class Attention(torch.nn.Module):
    def forward(self, query, key, value):
        return torch.nn.functional.scaled_dot_product_attention(query, key, value)


def _operation_names(module: Operation) -> set[str]:
    names: set[str] = set()

    def visit(op: Operation) -> WalkResult:
        names.add(op.name)
        return WalkResult.ADVANCE

    module.walk(visit, WalkOrder.PRE_ORDER)
    return names


def _with_prefix(names: set[str], prefixes: list[str]) -> list[str]:
    return sorted(name for name in names if name.startswith(tuple(prefixes)))


@pytest.mark.parametrize(
    "model, args, torch_ops, decomposed_torch_ops, iree_ops, unwanted_iree_ops",
    [
        pytest.param(
            torch.nn.Linear(8, 8, bias=False),
            (torch.randn(1, 8, 8),),
            {"torch.aten.mm"},
            ["torch.aten.linear", "torch.aten.matmul"],
            {"linalg.matmul"},
            ["linalg.batch_matmul"],
            id="linear_no_bias",
        ),
        pytest.param(
            torch.nn.Linear(8, 8, bias=True),
            (torch.randn(1, 8, 8),),
            {"torch.aten.mm"},
            ["torch.aten.linear", "torch.aten.matmul"],
            {"linalg.matmul"},
            ["linalg.batch_matmul"],
            id="linear_with_bias",
        ),
        pytest.param(
            torch.nn.Conv1d(3, 16, kernel_size=3),
            (torch.randn(1, 3, 32),),
            {"torch.aten.convolution"},
            ["torch.aten.conv1d"],
            {"linalg.conv_1d_ncw_fcw"},
            [],
            id="conv1d",
        ),
        pytest.param(
            torch.nn.Conv2d(3, 16, kernel_size=3),
            (torch.randn(1, 3, 32, 32),),
            {"torch.aten.convolution"},
            ["torch.aten.conv2d"],
            {"linalg.conv_2d_nchw_fchw"},
            [],
            id="conv2d",
        ),
        pytest.param(
            torch.nn.Conv3d(3, 16, kernel_size=3),
            (torch.randn(1, 3, 8, 16, 16),),
            {"torch.aten.convolution"},
            ["torch.aten.conv3d"],
            {"linalg.conv_3d_ncdhw_fcdhw"},
            [],
            id="conv3d",
        ),
        pytest.param(
            torch.nn.Hardtanh(),
            (torch.randn(1, 8, 8),),
            {"torch.aten.clamp"},
            ["torch.aten.hardtanh"],
            {"linalg.generic"},
            [],
            id="hardtanh",
        ),
        pytest.param(
            Interpolate("bilinear"),
            (torch.randn(1, 8, 14, 14),),
            {"torch.aten.mul.Tensor", "torch.aten.sub.Tensor"},
            ["torch.aten.upsample_bilinear2d"],
            {"linalg.generic"},
            [],
            id="interpolate_bilinear",
        ),
        pytest.param(
            Interpolate("bicubic"),
            (torch.randn(1, 8, 14, 14),),
            {"torch.aten.mul.Tensor", "torch.aten.sub.Tensor"},
            ["torch.aten.upsample_bicubic2d"],
            {"linalg.generic"},
            [],
            id="interpolate_bicubic",
        ),
        pytest.param(
            torch.nn.LSTM(input_size=32, hidden_size=64, batch_first=True),
            (torch.randn(1, 10, 32),),
            {"torch.aten.mm"},
            ["torch.aten.lstm"],
            {"linalg.matmul", "linalg.generic"},
            [],
            id="lstm",
        ),
        pytest.param(
            torch.nn.GRU(input_size=32, hidden_size=64, batch_first=True),
            (torch.randn(1, 10, 32),),
            {"torch.aten.mm"},
            ["torch.aten.gru"],
            {"linalg.matmul", "linalg.generic"},
            [],
            id="gru",
        ),
        pytest.param(
            SafeSoftmax(),
            (torch.randn(1, 10, 32),),
            {"torch.aten.softmax.int"},
            ["torch.aten._safe_softmax"],
            {"linalg.generic"},
            [],
            id="safe_softmax",
        ),
        pytest.param(
            SplitLinear(),
            (torch.randn(1, 10, 16),),
            {"torch.aten.mm", "torch.aten.split_with_sizes"},
            # PyTorch's own decomposition of split_with_sizes uses as_strided,
            # which is imported as gathers instead of slices.
            ["torch.aten.index.Tensor", "torch.aten.as_strided"],
            {"linalg.matmul", "tensor.extract_slice"},
            [],
            id="split",
        ),
        pytest.param(
            WeightNormConv(),
            (torch.randn(1, 3, 8, 16),),
            {"torch.aten.mul.Tensor", "torch.aten.div.Tensor"},
            ["torch.aten._weight_norm", "torch.aten.norm_except_dim"],
            {"linalg.conv_2d_nchw_fchw", "linalg.generic"},
            [],
            id="weight_norm",
        ),
        pytest.param(
            # Only the first and last dimension go through _weight_norm_interface.
            torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(8, 8), dim=0),
            (torch.randn(1, 8),),
            {"torch.aten.mul.Tensor", "torch.aten.div.Tensor"},
            ["torch.aten._weight_norm", "torch.aten.norm_except_dim"],
            {"linalg.matmul", "linalg.generic"},
            [],
            id="weight_norm_first_dimension",
        ),
        pytest.param(
            Diff(),
            (
                torch.arange(100, dtype=torch.int64).unsqueeze(0),
                torch.zeros(1, 1, dtype=torch.int64),
            ),
            {"torch.aten.cat", "torch.aten.slice.Tensor", "torch.aten.sub.Tensor"},
            ["torch.aten.diff"],
            {"linalg.generic"},
            [],
            id="diff",
        ),
        pytest.param(
            Erfinv(),
            (torch.linspace(-0.99, 0.99, 16),),
            {"torch.aten.log", "torch.aten.sqrt", "torch.aten.where.self"},
            ["torch.aten.erfinv", "torch.prims.convert_element_type"],
            {"linalg.generic"},
            [],
            id="erfinv",
        ),
        pytest.param(
            # Computed in f32 and cast back, hence the conversions.
            Erfinv(),
            (torch.linspace(-0.99, 0.99, 16).to(torch.float16),),
            {"torch.prims.convert_element_type", "torch.aten.log"},
            ["torch.aten.erfinv"],
            {"linalg.generic"},
            [],
            id="erfinv_f16",
        ),
        pytest.param(
            Multiply(),
            (torch.randn(4, 8), torch.randn(4, 8)),
            {"torch.aten.mul.Tensor"},
            ["torch.aten.multiply"],
            {"linalg.generic"},
            [],
            id="multiply",
        ),
        pytest.param(
            Attention(),
            (
                torch.randn(1, 2, 3, 4),
                torch.randn(1, 2, 3, 4),
                torch.randn(1, 2, 3, 4),
            ),
            {"torch.aten.bmm", "torch.aten.softmax.int"},
            [
                "torch.aten.scaled_dot_product_attention",
                "torch.aten._scaled_dot_product",
            ],
            {"linalg.batch_matmul", "linalg.generic"},
            [],
            id="scaled_dot_product_attention",
        ),
    ],
)
def test_lowers_op(
    model, args, torch_ops, decomposed_torch_ops, iree_ops, unwanted_iree_ops
):
    output = import_programs({"main": torch.export.export(model.eval(), args)})

    names = _operation_names(output.mlir_module)
    assert torch_ops - names == set()
    # An op without a definition in torch-mlir is imported as a torch.operator.
    assert _with_prefix(names, [*decomposed_torch_ops, "torch.operator"]) == []

    output.lower_to_iree()

    names = _operation_names(output.mlir_module)
    assert iree_ops - names == set()
    assert _with_prefix(names, [*unwanted_iree_ops, "torch."]) == []
