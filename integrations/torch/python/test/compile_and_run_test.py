# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compares programs that are imported, compiled and run against PyTorch."""

import pytest
import torch
from compile_utils import compile_programs


@pytest.fixture(autouse=True)
def _seed_torch():
    torch.manual_seed(0)


class LinearRelu(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 8)

    def forward(self, x):
        return torch.relu(self.linear(x))


class Transpose(torch.nn.Module):
    def forward(self, x):
        return x.transpose(0, 1).permute(2, 0, 1) * 2.0


class MaskedScatter(torch.nn.Module):
    def forward(self, x, source):
        return x.masked_scatter(x > 0, source)


class MergeEmbeddings(torch.nn.Module):
    """Replaces the masked rows, as multimodal models do with image tokens."""

    def forward(self, embeddings, replacements, mask):
        mask = mask.unsqueeze(-1).expand_as(embeddings)
        return embeddings.masked_scatter(mask, replacements)


class Nonzero(torch.nn.Module):
    def forward(self, x):
        return torch.nonzero(x > 0)


class NegativePad(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.pad(x, (-1, 2, 1, -2))


class PadToLengthEight(torch.nn.Module):
    """Pads inputs that are shorter than eight and crops those that are longer.

    The amount depends on a dynamic dimension, so not even its sign is known at
    compile time.
    """

    def forward(self, x):
        return torch.nn.functional.pad(x, (8 - x.shape[-1], 0), value=0.0)


class SplitSymbolicSizes(torch.nn.Module):
    def forward(self, x):
        head, tail = torch.split(x, [x.shape[0] - 2, 2])
        return torch.cat([tail * 2.0, head])


class MatmulWithCacheSlice(torch.nn.Module):
    """Multiplies with a rank-reducing slice, as attention with a KV cache does."""

    def forward(self, cache, query):
        return torch.bmm(query, cache[0].transpose(-1, -2))


def _merge_embeddings_args(length):
    mask = torch.zeros(1, length, dtype=torch.bool)
    mask[:, :4] = True
    return torch.randn(1, length, 64), torch.randn(1, 4, 64), mask


@pytest.mark.parametrize(
    "model, make_args, dynamic_axes, sizes",
    [
        pytest.param(
            Transpose(),
            lambda n: (torch.randn(n, 5, 8),),
            {"x": 0},
            [4, 9],
            id="transpose",
        ),
        pytest.param(
            MaskedScatter(),
            lambda n: (torch.randn(n, 6), torch.randn(n, 6)),
            {"x": 0, "source": 0},
            [4, 9],
            id="masked_scatter",
        ),
        pytest.param(
            MergeEmbeddings(),
            _merge_embeddings_args,
            {"embeddings": 1, "replacements": None, "mask": 1},
            [8, 15, 25],
            id="merge_embeddings",
        ),
        pytest.param(
            Nonzero(),
            lambda n: (torch.randn(n, 4),),
            {"x": 0},
            [4, 9],
            id="nonzero",
        ),
        pytest.param(
            torch.nn.InstanceNorm2d(3, affine=True),
            lambda n: (torch.randn(2, 3, n, 7),),
            {"input": 2},
            [4, 9],
            id="instance_norm",
        ),
        pytest.param(
            NegativePad(),
            lambda n: (torch.randn(2, n, 9),),
            {"x": 1},
            [4, 9],
            id="negative_pad",
        ),
        pytest.param(
            PadToLengthEight(),
            lambda n: (torch.randn(3, n),),
            {"x": 1},
            [4, 6, 8, 12],
            id="pad_or_crop",
        ),
        pytest.param(
            SplitSymbolicSizes(),
            lambda n: (torch.randn(n, 5),),
            {"x": 0},
            [4, 9],
            id="split_symbolic_sizes",
        ),
        pytest.param(
            MatmulWithCacheSlice(),
            lambda n: (torch.randn(1, 12, n, 64), torch.randn(12, 1, 64)),
            {"cache": 2, "query": None},
            [4, 17, 128, 513],
            id="matmul_with_cache_slice",
        ),
    ],
)
def test_matches_torch_with_a_dynamic_dimension(model, make_args, dynamic_axes, sizes):
    model = model.eval()
    n = torch.export.Dim("n", min=4, max=2048)
    dynamic_shapes = {
        name: {} if axis is None else {axis: n} for name, axis in dynamic_axes.items()
    }
    program = torch.export.export(model, make_args(10), dynamic_shapes=dynamic_shapes)
    call = compile_programs({"main": program})

    for size in sizes:
        args = make_args(size)
        torch.testing.assert_close(
            call("main", *args),
            model(*args),
            rtol=1e-4,
            atol=1e-4,
            msg=lambda message, size=size: f"n={size}: {message}",
        )


def test_static_and_dynamic_functions_of_one_module_match_torch():
    model = LinearRelu().eval()
    call = compile_programs(
        {
            "static_batch": torch.export.export(model, (torch.randn(1, 3, 4),)),
            "dynamic_batch": torch.export.export(
                model,
                (torch.randn(2, 3, 4),),
                dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1)}},
            ),
        }
    )
    one = torch.randn(1, 3, 4)
    five = torch.randn(5, 3, 4)

    torch.testing.assert_close(call("static_batch", one), model(one).detach())
    torch.testing.assert_close(call("dynamic_batch", one), model(one).detach())
    torch.testing.assert_close(call("dynamic_batch", five), model(five).detach())
