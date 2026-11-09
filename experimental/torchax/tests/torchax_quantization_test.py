# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import re
import subprocess
import textwrap
import sys
import unittest

import jax
import numpy as np
import torch
import torchax

from iree.compiler import tools
from iree_torchax import torchax_quantization
from iree_torchax._torchax_runtime_assert import export_checked

from iree import runtime as iree_runtime

torchax_quantization.install()

_RNG = np.random.default_rng(7)
# Rounding ties for scale 0.25, signed zeros and saturating magnitudes.
_X = (
    np.concatenate(
        [
            _RNG.uniform(-40, 40, 18),
            np.array(
                [0.125, -0.125, 0.375, 0.625, 1e5, -1e5, 0.0, -0.0]
                + [31.875, -32.125, 63.5, 64.5]
            ),
        ]
    )
    .astype(np.float32)
    .reshape(5, 6)
)
_Y = _RNG.normal(0, 3, (4, 5, 3)).astype(np.float32)

_CASES = {
    "per_tensor_qint8_roundtrip": (
        lambda x: torch.quantize_per_tensor(x, 0.25, 3, torch.qint8).dequantize(),
        _X,
    ),
    "per_tensor_qint8_storage": (
        lambda x: torch.quantize_per_tensor(x, 0.25, 3, torch.qint8).int_repr(),
        _X,
    ),
    "per_tensor_quint8_roundtrip": (
        lambda x: torch.quantize_per_tensor(x, 0.3, 128, torch.quint8).dequantize(),
        _X,
    ),
    "per_tensor_quint8_storage": (
        lambda x: torch.quantize_per_tensor(x, 0.3, 128, torch.quint8).int_repr(),
        _X,
    ),
    "per_tensor_qint32_roundtrip": (
        lambda x: torch.quantize_per_tensor(x, 1e-3, -7, torch.qint32).dequantize(),
        _X,
    ),
    "per_channel_qint8_axis2": (
        lambda y: torch.quantize_per_channel(
            y,
            torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
            torch.tensor([0, 5, -9]),
            2,
            torch.qint8,
        ).dequantize(),
        _Y,
    ),
    "per_channel_quint8_axis1_storage": (
        lambda y: torch.quantize_per_channel(
            y,
            torch.tensor([0.05, 0.1, 0.2, 0.4, 0.8], dtype=torch.float64),
            torch.tensor([128, 120, 100, 7, 255]),
            1,
            torch.quint8,
        ).int_repr(),
        _Y,
    ),
    "dynamic_qint8": (
        lambda y: torch.quantize_per_tensor_dynamic(y, torch.qint8, False).dequantize(),
        _Y,
    ),
    "dynamic_quint8_reduce_range": (
        lambda y: torch.quantize_per_tensor_dynamic(y, torch.quint8, True).dequantize(),
        _Y,
    ),
    "dynamic_quint8_storage": (
        lambda y: torch.quantize_per_tensor_dynamic(y, torch.quint8, False).int_repr(),
        _Y,
    ),
    "dynamic_qint8_reduce_range_storage": (
        lambda y: torch.quantize_per_tensor_dynamic(y, torch.qint8, True).int_repr(),
        _Y,
    ),
}

_qd = torch.ops.quantized_decomposed
_S5 = torch.tensor([0.05, 0.1, 0.2, 0.4, 0.8])
_Z5 = torch.tensor([0, 3, -2, 7, -128])
_S3 = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
_Z3 = torch.tensor([0, 5, -9])

_PT2E_CASES = {
    "pt2e_int8_roundtrip": (
        lambda x: _qd.dequantize_per_tensor(
            _qd.quantize_per_tensor(x, 0.3, 3, -128, 127, torch.int8),
            0.3,
            3,
            -128,
            127,
            torch.int8,
        ),
        _X,
    ),
    "pt2e_uint8_narrow_range": (
        lambda x: _qd.quantize_per_tensor(x, 0.07, 128, 10, 250, torch.uint8),
        _X,
    ),
    "pt2e_int16": (
        lambda x: _qd.quantize_per_tensor(x, 1.7e-3, -11, -32768, 32767, torch.int16),
        _X,
    ),
    "pt2e_uint16": (
        lambda x: _qd.quantize_per_tensor(x, 2.3e-3, 30000, 0, 65535, torch.uint16),
        _X,
    ),
    "pt2e_int32_roundtrip": (
        lambda x: _qd.dequantize_per_tensor(
            _qd.quantize_per_tensor(x, 1e-3, 0, -(2**31), 2**31 - 1, torch.int32),
            1e-3,
            0,
            -(2**31),
            2**31 - 1,
            torch.int32,
        ),
        _X,
    ),
    "pt2e_tensor_qparams": (
        lambda x: _qd.quantize_per_tensor.tensor(
            x, torch.tensor(0.3), torch.tensor(-4), -128, 127, torch.int8
        ),
        _X,
    ),
    "pt2e_per_channel_f32": (
        lambda y: _qd.quantize_per_channel(y, _S5, _Z5, 1, -128, 127, torch.int8),
        _Y,
    ),
    "pt2e_per_channel_f64_roundtrip": (
        lambda y: _qd.dequantize_per_channel(
            _qd.quantize_per_channel(y, _S3, _Z3, 2, -128, 127, torch.int8),
            _S3,
            _Z3,
            2,
            -128,
            127,
            torch.int8,
        ),
        _Y,
    ),
    "pt2e_per_channel_symmetric_uint8": (
        lambda y: _qd.dequantize_per_channel(
            _qd.quantize_per_channel(
                y, _S5, torch.zeros(5, dtype=torch.int64), 1, 0, 255, torch.uint8
            ),
            _S5,
            None,
            1,
            0,
            255,
            torch.uint8,
        ),
        _Y,
    ),
    "pt2e_per_channel_bf16_out": (
        lambda y: _qd.dequantize_per_channel(
            _qd.quantize_per_channel(y, _S5, _Z5, 1, -128, 127, torch.int8),
            _S5,
            _Z5,
            1,
            -128,
            127,
            torch.int8,
            out_dtype=torch.bfloat16,
        ),
        _Y,
    ),
}

_PT2E_CASES.update(
    {
        "pt2e_uint16_roundtrip": (
            lambda x: _qd.dequantize_per_tensor(
                _qd.quantize_per_tensor(x, 2.3e-3, 30000, 0, 65535, torch.uint16),
                2.3e-3,
                30000,
                0,
                65535,
                torch.uint16,
            ),
            _X,
        ),
        "pt2e_dequantize_f64_default": (
            lambda x: _qd.dequantize_per_tensor.default(
                x, 0.1, 0, -(2**31), 2**31 - 1, torch.int32, out_dtype=torch.float64
            ),
            np.array([16777217, 2147483647], np.int32),
        ),
        "pt2e_dequantize_f64_tensor": (
            lambda x: _qd.dequantize_per_tensor.tensor(
                x,
                torch.tensor(0.1, dtype=torch.float64),
                torch.tensor(0),
                -(2**31),
                2**31 - 1,
                torch.int32,
                out_dtype=torch.float64,
            ),
            np.array([16777217, 2147483647], np.int32),
        ),
    }
)

# The overloads each PT2E case emits, and whether IREE specialises any of them:
# int32 storage and runtime-chosen parameters keep the decomposition.
_PT2E_EMITS = {
    "pt2e_int8_roundtrip": (
        ["quantize_per_tensor.default", "dequantize_per_tensor.default"],
        True,
    ),
    "pt2e_uint8_narrow_range": (["quantize_per_tensor.default"], True),
    "pt2e_int16": (["quantize_per_tensor.default"], True),
    "pt2e_uint16": (["quantize_per_tensor.default"], True),
    "pt2e_int32_roundtrip": (
        ["quantize_per_tensor.default", "dequantize_per_tensor.default"],
        False,
    ),
    "pt2e_tensor_qparams": (["quantize_per_tensor.tensor"], True),
    "pt2e_per_channel_f32": (["quantize_per_channel.default"], True),
    "pt2e_per_channel_f64_roundtrip": (
        ["quantize_per_channel.default", "dequantize_per_channel.default"],
        True,
    ),
    "pt2e_per_channel_symmetric_uint8": (
        ["quantize_per_channel.default", "dequantize_per_channel.default"],
        True,
    ),
    "pt2e_per_channel_bf16_out": (
        ["quantize_per_channel.default", "dequantize_per_channel.default"],
        True,
    ),
}

_PT2E_EMITS.update(
    {
        "pt2e_uint16_roundtrip": (
            ["quantize_per_tensor.default", "dequantize_per_tensor.default"],
            True,
        ),
        "pt2e_dequantize_f64_default": (["dequantize_per_tensor.default"], False),
        "pt2e_dequantize_f64_tensor": (["dequantize_per_tensor.tensor"], False),
    }
)

_EPS = torch.finfo(torch.float32).eps
# The min and max make (max - min) / 255 differ from (max - min) * f32(1 / 255).
_D = np.array(
    [[-5.303156, 0.75, 2.5, -1.125, 5.3735266], [0.0, -3.3, 4.1, -0.01, 1.9]],
    dtype=np.float32,
)


def _dynamic(d, dtype, quant_min, quant_max, symmetric=False, output="dequantized"):
    choose = (
        _qd.choose_qparams_symmetric.tensor if symmetric else _qd.choose_qparams.tensor
    )
    scale, zero_point = choose(d, quant_min, quant_max, _EPS, dtype)
    if output == "scale":
        return scale
    q = _qd.quantize_per_tensor.tensor(
        d, scale, zero_point, quant_min, quant_max, dtype
    )
    if output == "quantized":
        return q
    return _qd.dequantize_per_tensor.tensor(
        q, scale, zero_point, quant_min, quant_max, dtype
    )


_T5 = torch.full((5, 1), 0.25)
_ZT5 = torch.ones(5, 1, dtype=torch.int64)
_G = torch.tensor(
    [[0.05, 0.1, 0.2], [0.4, 0.8, 0.3], [0.25, 0.5, 1.0]] + [[0.7, 0.9, 1.1]] * 2
)
_ZG = torch.tensor([[0, 3, -2], [7, -128, 1], [1, 1, 1], [0, 0, 0], [5, -5, 2]])


def _token(x):
    return _qd.quantize_per_token(x, _T5, _ZT5, -128, 127, torch.int8)


def _group(x):
    return _qd.quantize_per_channel_group(x, _G, _ZG, -128, 127, torch.int8, 2)


_PT2E_CASES.update(
    {
        # Per token adds the zero point before rounding: 0.125 / 0.25 + 1 = 1.5
        # rounds to 2, where per tensor would give 1.
        "pt2e_per_token": (_token, _X),
        "pt2e_per_token_roundtrip": (
            lambda x: _qd.dequantize_per_token(
                _token(x), _T5, _ZT5, -128, 127, torch.int8, torch.float32
            ),
            _X,
        ),
        "pt2e_per_group_roundtrip": (
            lambda x: _qd.dequantize_per_channel_group(
                _group(x), _G, _ZG, -128, 127, torch.int8, 2, torch.float32
            ),
            _X,
        ),
        "pt2e_choose_per_token": (
            lambda x: _qd.choose_qparams_per_token(x, torch.int8)[0],
            _X,
        ),
        "pt2e_choose_per_token_asymmetric": (
            lambda x: _qd.choose_qparams_per_token_asymmetric(x, torch.int8)[1],
            _X,
        ),
        "pt2e_no_fuse": (
            lambda x: _qd.convert_element_type.no_fuse(x, torch.float16),
            _X,
        ),
    }
)
_PT2E_EMITS.update(
    {
        "pt2e_per_token": (["quantize_per_token.default"], False),
        "pt2e_per_token_roundtrip": (
            ["quantize_per_token.default", "dequantize_per_token.default"],
            False,
        ),
        "pt2e_per_group_roundtrip": (
            [
                "quantize_per_channel_group.default",
                "dequantize_per_channel_group.default",
            ],
            False,
        ),
        "pt2e_choose_per_token": (["choose_qparams_per_token.default"], False),
        "pt2e_choose_per_token_asymmetric": (
            ["choose_qparams_per_token_asymmetric.default"],
            False,
        ),
        "pt2e_no_fuse": (["convert_element_type.no_fuse"], False),
    }
)

_DYNAMIC = (["choose_qparams.tensor", "quantize_per_tensor.tensor"], False)
_PT2E_EMITS.update(
    {
        "pt2e_dynamic_int8": _DYNAMIC,
        "pt2e_dynamic_int8_scale": (["choose_qparams.tensor"], False),
        "pt2e_dynamic_uint8_quantized": _DYNAMIC,
        "pt2e_dynamic_symmetric_uint8": (
            ["choose_qparams_symmetric.tensor", "quantize_per_tensor.tensor"],
            False,
        ),
        "pt2e_dynamic_eps": _DYNAMIC,
    }
)
_PT2E_CASES.update(
    {
        "pt2e_dynamic_int8": (lambda d: _dynamic(d, torch.int8, -128, 127), _D),
        "pt2e_dynamic_int8_scale": (
            lambda d: _dynamic(d, torch.int8, -128, 127, output="scale"),
            _D,
        ),
        "pt2e_dynamic_uint8_quantized": (
            lambda d: _dynamic(d, torch.uint8, 0, 255, output="quantized"),
            _D,
        ),
        "pt2e_dynamic_symmetric_uint8": (
            lambda d: _dynamic(d, torch.uint8, 0, 255, symmetric=True),
            _D,
        ),
        "pt2e_dynamic_eps": (
            lambda d: _dynamic(d * 1e-9, torch.int8, -128, 127),
            _D,
        ),
    }
)


class _Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def _same_bits(actual, expected):
    actual = np.asarray(actual)
    return actual.shape == expected.shape and actual.tobytes() == expected.tobytes()


class TorchaxQuantizationTest(unittest.TestCase):
    def _check(self, fn, data, composites, profile, lowered):
        with torchax.disable_temporarily():
            expected = fn(torch.from_numpy(data))
        # numpy has no bfloat16; compare its bits.
        if expected.dtype == torch.bfloat16:
            expected = expected.view(torch.int16)
        expected = expected.numpy()
        weights, jax_fn = torchax.extract_jax(_Wrap(fn))
        args = (jax.numpy.asarray(data),)
        module = export_checked(jax.jit(jax_fn))(weights, args).mlir_module()
        for composite in composites:
            self.assertIn(f'stablehlo.composite "{composite}', module)
        if profile:
            self.assertIn(f'numerical_profile = "{profile}"', module)
        else:
            self.assertNotIn("numerical_profile", module)

        # XLA's CPU compiler turns division by a constant into an inexact
        # multiply, so the decomposition runs op by op.
        with jax.disable_jit():
            decomposed = jax_fn(weights, args)
        self.assertTrue(_same_bits(decomposed, expected), "decomposition")

        text = tools.compile_str(
            module,
            input_type="stablehlo",
            target_backends=["llvm-cpu"],
            extra_args=["--compile-to=input", "--iree-input-demote-f64-to-f32=false"],
        ).decode()
        self.assertNotIn("stablehlo.composite", text)
        if lowered:
            self.assertRegex(text, r"iree_linalg_ext\.quantize_affine")
        else:
            self.assertNotRegex(text, r"iree_linalg_ext\.(de)?quantize_affine")

        vmfb = tools.compile_str(
            module,
            input_type="stablehlo",
            target_backends=["llvm-cpu"],
            extra_args=[
                "--iree-llvmcpu-target-cpu=generic",
                "--iree-input-demote-f64-to-f32=false",
                "--iree-vm-target-extension-f64",
            ],
        )
        config = iree_runtime.Config("local-task")
        context = iree_runtime.SystemContext(config=config)
        vm_module = iree_runtime.VmModule.copy_buffer(config.vm_instance, vmfb)
        context.add_vm_module(vm_module)
        result = context.modules[vm_module.name].main(data).to_host()
        self.assertTrue(_same_bits(result, expected), "IREE CPU")


def _add_cases(cases, emits, profile):
    for name, (fn, data) in cases.items():
        composites, lowered = emits(name)
        setattr(
            TorchaxQuantizationTest,
            f"test_{name}",
            lambda self, fn=fn, data=data, composites=composites, lowered=lowered: (
                self._check(fn, data, composites, profile, lowered)
            ),
        )


_add_cases(_CASES, lambda name: (["torch."], True), torchax_quantization.PROFILE)
_add_cases(
    _PT2E_CASES,
    lambda name: (
        ["quantized_decomposed." + c + '"' for c in _PT2E_EMITS[name][0]],
        _PT2E_EMITS[name][1],
    ),
    None,
)

# A reference producer's composite for each overload, on the arguments of
# its integration tests. The pinned Torch version must retain this schema.
_EXPORTER = {
    "quantize_per_tensor.default": (
        '{dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64, '
        "scale = 7.000000e-02 : f64, zero_point = 2 : i64}",
        "(tensor<4x6xf32>) -> tensor<4x6xi8>",
    ),
    "quantize_per_tensor.tensor": (
        '{dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}',
        "(tensor<4x6xf32>, tensor<f32>, tensor<i64>) -> tensor<4x6xi8>",
    ),
    "quantize_per_tensor.tensor2": (
        '{dtype = "int8"}',
        "(tensor<4x6xf32>, tensor<f32>, tensor<i64>, tensor<i64>, tensor<i64>) "
        "-> tensor<4x6xi8>",
    ),
    "dequantize_per_tensor.default": (
        '{dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, '
        "quant_min = -128 : i64, scale = 7.000000e-02 : f64, zero_point = 2 : i64}",
        "(tensor<4x6xi8>) -> tensor<4x6xf32>",
    ),
    "dequantize_per_tensor.tensor": (
        '{dtype = "int8", out_dtype = "float32", quant_max = 127 : i64, '
        "quant_min = -128 : i64}",
        "(tensor<4x6xi8>, tensor<f32>, tensor<i64>) -> tensor<4x6xf32>",
    ),
    "dequantize_per_tensor.tensor2": (
        '{dtype = "int8", out_dtype = "float32"}',
        "(tensor<4x6xi8>, tensor<f32>, tensor<i64>, tensor<i64>, tensor<i64>) "
        "-> tensor<4x6xf32>",
    ),
    "quantize_per_channel.default": (
        '{axis = 1 : i64, dtype = "int8", quant_max = 127 : i64, '
        "quant_min = -128 : i64}",
        "(tensor<4x6xf32>, tensor<6xf32>, tensor<6xi64>) -> tensor<4x6xi8>",
    ),
    "dequantize_per_channel.default": (
        '{axis = 0 : i64, dtype = "int8", out_dtype = "float32", '
        "quant_max = 127 : i64, quant_min = -128 : i64}",
        "(tensor<4x6xi8>, tensor<4xf32>, tensor<4xi64>) -> tensor<4x6xf32>",
    ),
    "choose_qparams.tensor": (
        '{dtype = "int8", eps = 1.000000e-05 : f64, quant_max = 127 : i64, '
        "quant_min = -128 : i64}",
        "(tensor<4x6xf32>) -> (tensor<1xf64>, tensor<1xi64>)",
    ),
    "choose_qparams_symmetric.tensor": (
        '{dtype = "int8", eps = 1.000000e-05 : f64, quant_max = 127 : i64, '
        "quant_min = -128 : i64}",
        "(tensor<4x6xf32>) -> (tensor<1xf64>, tensor<1xi64>)",
    ),
    "quantize_per_token.default": (
        '{dtype = "int8", quant_max = 127 : i64, quant_min = -128 : i64}',
        "(tensor<4x6xf32>, tensor<4x1xf32>, tensor<4x1xi64>) -> tensor<4x6xi8>",
    ),
    "dequantize_per_token.default": (
        '{dtype = "int8", output_dtype = "float32", quant_max = 127 : i64, '
        "quant_min = -128 : i64}",
        "(tensor<4x6xi8>, tensor<4x1xf32>, tensor<4x1xi64>) -> tensor<4x6xf32>",
    ),
    "quantize_per_channel_group.default": (
        '{dtype = "int8", group_size = 2 : i64, quant_max = 127 : i64, '
        "quant_min = -128 : i64}",
        "(tensor<4x6xf32>, tensor<4x3xf32>, tensor<4x3xi64>) -> tensor<4x6xi8>",
    ),
    "dequantize_per_channel_group.default": (
        '{dtype = "int8", group_size = 2 : i64, output_dtype = "float32", '
        "quant_max = 127 : i64, quant_min = -128 : i64}",
        "(tensor<4x6xi8>, tensor<4x3xf32>, tensor<4x3xi64>) -> tensor<4x6xf32>",
    ),
    "choose_qparams_per_token.default": (
        '{dtype = "int8"}',
        "(tensor<4x6xf32>) -> (tensor<4x1xf32>, tensor<4x1xf32>)",
    ),
    "choose_qparams_per_token_asymmetric.default": (
        '{dtype = "int8"}',
        "(tensor<4x6xf32>) -> (tensor<4x1xf64>, tensor<4x1xi64>)",
    ),
    "convert_element_type.no_fuse": (
        '{dtype = "float32"}',
        "(tensor<4x6xf32>) -> tensor<4x6xf32>",
    ),
}


def _exporter_arguments(overload):
    """The arguments the exporter's test_qdq.py passes, for int8 and float32."""
    x = torch.zeros(4, 6)
    codes = torch.zeros(4, 6, dtype=torch.int8)
    scale, zero = torch.tensor(0.07), torch.tensor(2)
    bounds = (-128, 127, torch.int8)
    tensors = (torch.tensor(-128), torch.tensor(127), torch.int8)
    out = {"out_dtype": torch.float32}
    return {
        "quantize_per_tensor.default": ((x, 0.07, 2, *bounds), {}),
        "dequantize_per_tensor.default": ((codes, 0.07, 2, *bounds), out),
        "quantize_per_tensor.tensor": ((x, scale, zero, *bounds), {}),
        "dequantize_per_tensor.tensor": ((codes, scale, zero, *bounds), out),
        "quantize_per_tensor.tensor2": ((x, scale, zero, *tensors), {}),
        "dequantize_per_tensor.tensor2": ((codes, scale, zero, *tensors), out),
        "quantize_per_channel.default": (
            (x, torch.ones(6), torch.zeros(6, dtype=torch.int64), 1, *bounds),
            {},
        ),
        "dequantize_per_channel.default": (
            (codes, torch.ones(4), torch.zeros(4, dtype=torch.int64), 0, *bounds),
            out,
        ),
        "choose_qparams.tensor": ((x, -128, 127, 1e-5, torch.int8), {}),
        "choose_qparams_symmetric.tensor": ((x, -128, 127, 1e-5, torch.int8), {}),
        "quantize_per_token.default": (
            (x, torch.ones(4, 1), torch.zeros(4, 1, dtype=torch.int64), *bounds),
            {},
        ),
        "dequantize_per_token.default": (
            (
                codes,
                torch.ones(4, 1),
                torch.zeros(4, 1, dtype=torch.int64),
                *bounds,
                torch.float32,
            ),
            {},
        ),
        "quantize_per_channel_group.default": (
            (x, torch.ones(4, 3), torch.zeros(4, 3, dtype=torch.int64), *bounds, 2),
            {},
        ),
        "dequantize_per_channel_group.default": (
            (
                codes,
                torch.ones(4, 3),
                torch.zeros(4, 3, dtype=torch.int64),
                *bounds,
                2,
                torch.float32,
            ),
            {},
        ),
        "choose_qparams_per_token.default": ((x, torch.int8), {}),
        "choose_qparams_per_token_asymmetric.default": ((x, torch.int8), {}),
        "convert_element_type.no_fuse": ((x, torch.float32), {}),
    }[overload]


class _Called(torch.nn.Module):
    """One call of op whose tensor arguments are the module's inputs."""

    def __init__(self, op, arguments, keywords):
        super().__init__()
        self.op, self.arguments, self.keywords = op, arguments, keywords
        self.tensors = [
            i for i, a in enumerate(arguments) if isinstance(a, torch.Tensor)
        ]

    def forward(self, *tensors):
        arguments = list(self.arguments)
        for position, tensor in zip(self.tensors, tensors, strict=True):
            arguments[position] = tensor
        return self.op(*arguments, **self.keywords)


class ExporterSignatureTest(unittest.TestCase):
    def test_overloads_match_the_exporter(self):
        for overload, (attributes, signature) in _EXPORTER.items():
            with self.subTest(overload):
                name, _, kind = overload.partition(".")
                arguments, keywords = _exporter_arguments(overload)
                model = _Called(getattr(getattr(_qd, name), kind), arguments, keywords)
                # The exporter sees torch's int64; JAX keeps it only in x64 mode.
                with jax.enable_x64(True):
                    tensors = tuple(
                        jax.numpy.asarray(arguments[i].numpy()) for i in model.tensors
                    )
                    weights, jax_fn = torchax.extract_jax(model)
                    module = jax.jit(jax_fn).lower(weights, tensors).as_text()
                expected = (
                    f'stablehlo.composite "quantized_decomposed.{overload}" '
                    f".*composite_attributes = {re.escape(attributes)}, "
                    f"decomposition = @[^,]+, version = 1 : i32}} : "
                    f"{re.escape(signature)}"
                )
                self.assertRegex(module, expected)


class QuantizedTensorGuardTest(unittest.TestCase):
    def test_other_ops_reject_quantized_tensors(self):
        def fn(x):
            q = torch.quantize_per_tensor(x, 0.25, 3, torch.qint8)
            return q + q

        weights, jax_fn = torchax.extract_jax(_Wrap(fn))
        with self.assertRaisesRegex(NotImplementedError, "only dequantize"):
            jax.jit(jax_fn)(weights, (jax.numpy.asarray(_X),))


class PortableScalarProfileTest(unittest.TestCase):
    def _check_profile(self, implementation, name, arguments, attributes, expected):
        from iree_torchax import composite

        def check_values(actual):
            actual = actual if isinstance(actual, tuple) else (actual,)
            for value, reference in zip(actual, expected, strict=True):
                if hasattr(value, "to_host"):
                    value = value.to_host()
                self.assertEqual(np.asarray(value).dtype, reference.dtype)
                self.assertTrue(_same_bits(value, reference))

        with jax.enable_x64(True):
            args = tuple(jax.numpy.asarray(a) for a in arguments)
            with jax.disable_jit():
                check_values(implementation(*args, **attributes))
            # The two versions exercise specialization and the producer's
            # emitted reference under precisely the same compiler options.
            for version in (1, 2):
                with self.subTest(version=version):
                    emit = composite(implementation, name=name, version=version)
                    module = (
                        jax.jit(lambda *a: emit(*a, **attributes))
                        .lower(*args)
                        .as_text()
                    )
                    flags = [
                        "--iree-input-demote-f64-to-f32=false",
                        "--iree-vm-target-extension-f64",
                    ]
                    converted = tools.compile_str(
                        module,
                        input_type="stablehlo",
                        target_backends=["llvm-cpu"],
                        extra_args=["--compile-to=input", *flags],
                    ).decode()
                    self.assertEqual(
                        bool(
                            re.search(
                                r"iree_linalg_ext\.(de)?quantize_affine", converted
                            )
                        ),
                        version == 1,
                    )
                    vmfb = tools.compile_str(
                        module,
                        input_type="stablehlo",
                        target_backends=["llvm-cpu"],
                        extra_args=["--iree-llvmcpu-target-cpu=generic", *flags],
                    )
                    config = iree_runtime.Config("local-task")
                    vm_module = iree_runtime.VmModule.copy_buffer(
                        config.vm_instance, vmfb
                    )
                    context = iree_runtime.SystemContext(
                        vm_modules=[vm_module], config=config
                    )
                    check_values(context.modules[vm_module.name].main(*arguments))

    def test_qint32_per_tensor_difference(self):
        self._check_profile(
            torchax_quantization._dequantize_impl,
            "torch.dequantize",
            (
                np.array([16777217, 2147483647, -2147483648], np.int32),
                np.array(1.0, np.float64),
                np.array(1, np.int64),
            ),
            dict(storage_kind="qint32", numerical_profile=torchax_quantization.PROFILE),
            (np.array([16777216.0, 2147483648.0, -2147483648.0], np.float32),),
        )

    def test_qint32_per_channel_difference(self):
        self._check_profile(
            torchax_quantization._dequantize_impl,
            "torch.dequantize",
            (
                np.array([16777217, 2147483647, -2147483648], np.int32),
                np.ones(3, np.float64),
                np.ones(3, np.int64),
            ),
            dict(
                storage_kind="qint32",
                numerical_profile=torchax_quantization.PROFILE,
                axis=0,
            ),
            (np.array([16777216.0, 2147483648.0, -2147483648.0], np.float32),),
        )

    def test_qint32_endpoints_and_nan(self):
        self._check_profile(
            torchax_quantization._quantize_per_tensor_impl,
            "torch.quantize_per_tensor",
            (
                np.array(
                    [2**31, -(2**31), np.inf, -np.inf, np.nan, 2.5, -2.5], np.float32
                ),
                np.array(1.0, np.float64),
                np.array(0, np.int64),
            ),
            dict(storage_kind="qint32", numerical_profile=torchax_quantization.PROFILE),
            (
                np.array(
                    [
                        2147483647,
                        -2147483648,
                        2147483647,
                        -2147483648,
                        -2147483648,
                        2,
                        -2,
                    ],
                    np.int32,
                ),
            ),
        )

    def test_dynamic_reduced_range_payload(self):
        self._check_profile(
            torchax_quantization._quantize_dynamic_impl,
            "torch.quantize_per_tensor_dynamic",
            (np.array([-1.0, 1.0], np.float32),),
            dict(
                storage_kind="qint8",
                numerical_profile=torchax_quantization.PROFILE,
                effective_reduce_range=True,
            ),
            (
                np.array([-64, 64], np.int8),
                np.array(2.0 / 127.0, np.float64),
                np.array(0, np.int64),
            ),
        )

    def test_dynamic_small_scale(self):
        # The native chooser rounds the threshold to float before returning
        # it as double. Check the returned scale's bits, not only the codes.
        threshold = np.float64(np.float32(6.1e-5))
        self._check_profile(
            torchax_quantization._quantize_dynamic_impl,
            "torch.quantize_per_tensor_dynamic",
            (np.array([-1e-6, 1e-6], np.float32),),
            dict(
                storage_kind="qint8",
                numerical_profile=torchax_quantization.PROFILE,
                effective_reduce_range=False,
            ),
            (
                np.array([-1, -1], np.int8),
                np.array(threshold, np.float64),
                np.array(-1, np.int64),
            ),
        )


class QuantizationIntegrationTest(unittest.TestCase):
    def test_public_export_installs_pt2e_handlers(self):
        import iree_torchax

        def fn(x):
            return _qd.quantize_per_tensor.default(x, 0.25, 1, -128, 127, torch.int8)

        data = np.array([-0.625, 0.875], np.float32)
        exported = torch.export.export(_Wrap(fn), (torch.from_numpy(data),))
        program, artifact = iree_torchax.exported_program_to_stablehlo(exported)
        self.assertFalse(program.constant_names)
        self.assertFalse(program.mutable)
        module = artifact.mlir_module()
        self.assertIn(
            'stablehlo.composite "quantized_decomposed.quantize_per_tensor.default"',
            module,
        )
        vmfb = tools.compile_str(
            module,
            input_type="stablehlo",
            target_backends=["llvm-cpu"],
            extra_args=[
                "--iree-input-demote-f64-to-f32=false",
                "--iree-vm-target-extension-f64",
            ],
        )
        config = iree_runtime.Config("local-task")
        vm_module = iree_runtime.VmModule.copy_buffer(config.vm_instance, vmfb)
        context = iree_runtime.SystemContext(vm_modules=[vm_module], config=config)
        actual = context.modules[vm_module.name].main(data).to_host()
        np.testing.assert_array_equal(actual, np.array([-1, 5], np.int8))

    def test_interpreter_keeps_quantized_parameters(self):
        from iree_torchax import _torchax_registry, torchax_export

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        q = graph.call_function(
            torch.ops.aten.quantize_per_tensor.default, (x, 0.25, 3, torch.qint8)
        )
        result = graph.call_function(torch.ops.aten.dequantize.self, (q,))
        graph.output(result)
        env = torchax.tensor.Environment()
        _torchax_registry.install(env)
        interpreter = torchax_export._Interpreter(torch.fx.GraphModule({}, graph), env)
        actual = interpreter.run(jax.numpy.array([0.0, 0.5], jax.numpy.float32))
        np.testing.assert_array_equal(actual, np.array([0.0, 0.5], np.float32))

    def test_builtin_reservation_stays_lazy(self):
        source = textwrap.dedent(
            """
            import sys
            import torch
            import iree_torchax
            assert "torchax" not in sys.modules and "jax" not in sys.modules
            try:
                iree_torchax.register_composite(
                    torch.ops.aten.quantize_per_tensor.default,
                    lambda *args, **kwargs: None, provider="test.foreign")
            except ValueError as error:
                assert "iree.quantization" in str(error)
            else:
                raise AssertionError("built-in quantization key was not reserved")
            assert "torchax" not in sys.modules and "jax" not in sys.modules
        """
        )
        subprocess.run([sys.executable, "-c", source], check=True)

    def test_pt2e_static_configuration_guards(self):
        q = torchax_quantization
        with jax.enable_x64(True):
            with self.assertRaisesRegex(AssertionError, "expected int8 input"):
                q._dequantize_default(
                    jax.numpy.ones(2, jax.numpy.uint8),
                    scale=1.0,
                    zero_point=0,
                    quant_min=-128,
                    quant_max=127,
                    dtype="int8",
                )
            with self.assertRaisesRegex(ValueError, "axis is outside"):
                q._dequantize_channel(
                    jax.numpy.ones(2, jax.numpy.int8),
                    jax.numpy.ones(2),
                    axis=1,
                    quant_min=-128,
                    quant_max=127,
                    dtype="int8",
                )
            with self.assertRaisesRegex(AssertionError, "quant_min out of bounds"):
                q._quantize_channel(
                    jax.numpy.ones(2, jax.numpy.float32),
                    jax.numpy.ones(2),
                    jax.numpy.zeros(2, jax.numpy.int64),
                    axis=0,
                    quant_min=-129,
                    quant_max=127,
                    dtype="int8",
                )
            with self.assertRaisesRegex(AssertionError, "require f32 data"):
                q._quantize_default(
                    jax.numpy.ones(2, jax.numpy.float64),
                    scale=1.0,
                    zero_point=0,
                    quant_min=-128,
                    quant_max=127,
                    dtype="int8",
                )

    def test_profile_input_guards(self):
        def lower(fn, data):
            weights, call = torchax.extract_jax(_Wrap(fn))
            return jax.jit(call).lower(weights, (data,))

        with self.assertRaisesRegex(NotImplementedError, "requires f32 data"):
            lower(
                lambda x: torch.quantize_per_tensor(x, 0.25, 0, torch.qint8),
                jax.numpy.ones(2, jax.numpy.float16),
            )
        with (
            jax.enable_x64(True),
            self.assertRaisesRegex(NotImplementedError, "requires f32 data"),
        ):
            lower(
                lambda x: torch.quantize_per_tensor(x, 0.25, 0, torch.qint8),
                jax.numpy.ones(2, jax.numpy.float64),
            )
        with self.assertRaisesRegex(ValueError, "axis is outside"):
            lower(
                lambda x: torch.quantize_per_channel(
                    x, torch.ones(2), torch.zeros(2, dtype=torch.int64), -2, torch.qint8
                ),
                jax.numpy.ones(2, jax.numpy.float32),
            )
        with self.assertRaisesRegex(NotImplementedError, "integer zero points"):
            lower(
                lambda x: torch.quantize_per_channel(
                    x, torch.ones(2), torch.zeros(2), 0, torch.qint8
                ),
                jax.numpy.ones(2, jax.numpy.float32),
            )


class PT2ERuntimeValidationTest(unittest.TestCase):
    def _artifact(self, op, arguments):
        import iree_torchax

        model = _Called(op, arguments, {})
        inputs = tuple(arguments[i] for i in model.tensors)
        exported = torch.export.export(model, inputs)
        _, artifact = iree_torchax.exported_program_to_stablehlo(exported)
        module = artifact.mlir_module()
        self.assertIn("stablehlo.custom_call @iree.torch.assert", module)
        self.assertNotRegex(module, r"stablehlo.custom_call @[^\s(]*callback")
        return model, inputs, module

    def _check_rejection(
        self, op, arguments, position, invalid, message, exception_type
    ):
        model, inputs, module = self._artifact(op, arguments)
        bad = list(inputs)
        bad[model.tensors.index(position)] = invalid
        with torchax.disable_temporarily():
            expected = model(*inputs).numpy()
            with self.assertRaises(exception_type):
                model(*bad)
        weights, jax_fn = torchax.extract_jax(model)
        with jax.enable_x64(True), jax.disable_jit():
            bad_jax = tuple(jax.numpy.asarray(a.numpy()) for a in bad)
            with self.assertRaisesRegex(exception_type, message):
                jax_fn(weights, bad_jax)

        flags = [
            "--iree-input-demote-f64-to-f32=false",
            "--iree-vm-target-extension-f64",
        ]
        for version in (1, 2):
            with self.subTest(version=version):
                text = (
                    module
                    if version == 1
                    else module.replace("version = 1 : i32", "version = 2 : i32")
                )
                vmfb = tools.compile_str(
                    text,
                    input_type="stablehlo",
                    target_backends=["llvm-cpu"],
                    extra_args=flags,
                )
                config = iree_runtime.Config("local-task")
                vm_module = iree_runtime.VmModule.copy_buffer(config.vm_instance, vmfb)
                context = iree_runtime.SystemContext(
                    vm_modules=[vm_module], config=config
                )
                main = context.modules[vm_module.name].main
                valid_args = tuple(a.numpy() for a in inputs)
                np.testing.assert_array_equal(main(*valid_args).to_host(), expected)

    def test_tensor_zero_scale(self):
        self._check_rejection(
            _qd.quantize_per_tensor.tensor,
            (torch.ones(2), torch.tensor(1.0), torch.tensor(0), -128, 127, torch.int8),
            1,
            torch.tensor(0.0),
            "scale must be nonzero",
            ZeroDivisionError,
        )

    def test_tensor_lower_bound(self):
        self._check_rejection(
            _qd.quantize_per_tensor.tensor2,
            (
                torch.ones(2),
                torch.tensor(1.0),
                torch.tensor(0),
                torch.tensor(-128),
                torch.tensor(127),
                torch.int8,
            ),
            3,
            torch.tensor(-129),
            "quant_min out of bounds",
            AssertionError,
        )

    def test_tensor_upper_bound(self):
        self._check_rejection(
            _qd.quantize_per_tensor.tensor2,
            (
                torch.ones(2),
                torch.tensor(1.0),
                torch.tensor(0),
                torch.tensor(-128),
                torch.tensor(127),
                torch.int8,
            ),
            4,
            torch.tensor(128),
            "quant_max out of bounds",
            AssertionError,
        )

    def test_float32_tensor_bound(self):
        # A direct f32 comparison rounds INT_MAX to 2**31 and would accept the
        # invalid upper bound. The assertion's f64 requirement must survive.
        self._check_rejection(
            _qd.quantize_per_tensor.tensor2,
            (
                torch.ones(2),
                torch.tensor(1.0),
                torch.tensor(0),
                torch.tensor(-2147483648.0),
                torch.tensor(2147483520.0),
                torch.int32,
            ),
            4,
            torch.tensor(2147483648.0),
            "quant_max out of bounds",
            AssertionError,
        )

    def test_unsigned_tensor_bound(self):
        # Unsigned zero is above a negative storage minimum; conversion of
        # that minimum to the unsigned type must not wrap the comparison.
        self._check_rejection(
            _qd.quantize_per_tensor.tensor2,
            (
                torch.ones(2),
                torch.tensor(1.0),
                torch.tensor(0),
                torch.tensor(0, dtype=torch.uint64),
                torch.tensor(127, dtype=torch.uint64),
                torch.int8,
            ),
            4,
            torch.tensor(128, dtype=torch.uint64),
            "quant_max out of bounds",
            AssertionError,
        )

    def test_group_nan(self):
        self._check_rejection(
            _qd.quantize_per_channel_group.default,
            (
                torch.ones(2, 2),
                torch.ones(2, 1),
                torch.zeros(2, 1, dtype=torch.int64),
                -128,
                127,
                torch.int8,
                2,
            ),
            0,
            torch.tensor([[float("nan"), 1.0], [1.0, 1.0]]),
            "must not contain NaNs",
            AssertionError,
        )

    def test_floating_guard_rejects_demotion(self):
        _, _, module = self._artifact(
            _qd.quantize_per_tensor.tensor2,
            (
                torch.ones(2),
                torch.tensor(1.0),
                torch.tensor(0),
                torch.tensor(-2147483648.0),
                torch.tensor(2147483520.0),
                torch.int32,
            ),
        )
        # Neither int32 exporter version specializes; the independent assertion
        # still prevents f64 demotion from weakening its range comparison.
        for version in (1, 2):
            with (
                self.subTest(version=version),
                self.assertRaisesRegex(
                    tools.CompilerToolError, "requires f64 arithmetic"
                ),
            ):
                text = (
                    module
                    if version == 1
                    else module.replace("version = 1 : i32", "version = 2 : i32")
                )
                tools.compile_str(
                    text,
                    input_type="stablehlo",
                    target_backends=["llvm-cpu"],
                    extra_args=["--compile-to=input"],
                )

    def test_nested_symbolic_composite_keeps_unused_assertion(self):
        from iree_torchax import composite

        env = torchax.tensor.Environment()

        def decompose(x, scales, points):
            return torchax_quantization._qd_quantize_group(
                x, scales, points, -128, 127, torch.int8, 2, env=env
            )._elem

        outer = composite(decompose, name="example.outer_quantization")

        def fn(x, scales, points):
            outer(x, scales, points)  # The assertion is observable without the result.
            return x

        with jax.enable_x64(True):
            (batch,) = jax.export.symbolic_shape("b")
            shapes = (
                jax.ShapeDtypeStruct((batch, 2), np.float32),
                jax.ShapeDtypeStruct((batch, 1), np.float32),
                jax.ShapeDtypeStruct((batch, 1), np.int32),
            )
            module = export_checked(jax.jit(fn, keep_unused=True))(
                *shapes
            ).mlir_module()
        self.assertIn('stablehlo.composite "example.outer_quantization"', module)
        self.assertIn("stablehlo.custom_call @iree.torch.assert", module)
        vmfb = tools.compile_str(
            module,
            input_type="stablehlo",
            target_backends=["llvm-cpu"],
            extra_args=[
                "--iree-input-demote-f64-to-f32=false",
                "--iree-vm-target-extension-f64",
            ],
        )
        config = iree_runtime.Config("local-task")
        vm_module = iree_runtime.VmModule.copy_buffer(config.vm_instance, vmfb)
        context = iree_runtime.SystemContext(vm_modules=[vm_module], config=config)
        main = context.modules[vm_module.name].main
        for batch in (1, 3):
            data = np.ones((batch, 2), np.float32)
            scales, points = (
                np.ones((batch, 1), np.float32),
                np.zeros((batch, 1), np.int32),
            )
            np.testing.assert_array_equal(main(data, scales, points).to_host(), data)

    def test_ordered_composite_effects_are_rejected(self):
        from iree_torchax import composite

        def decompose(x):
            jax.debug.callback(lambda value: None, x, ordered=True)
            return x

        outer = composite(decompose, name="example.ordered")
        with self.assertRaisesRegex(
            NotImplementedError, "ordered effects require token threading"
        ):
            jax.jit(outer).lower(jax.numpy.ones(2))

    def test_native_jit_validation(self):
        source = textwrap.dedent(
            """
            import jax
            import jax.numpy as jnp
            import torch, torchax
            from iree_torchax import torchax_quantization as q
            q.install()
            class Model(torch.nn.Module):
                def forward(self, x, s, z):
                    return torch.ops.quantized_decomposed.quantize_per_tensor.tensor(x, s, z, -128, 127, torch.int8)
            weights, fn = torchax.extract_jax(Model())
            call = jax.jit(fn)
            call(weights, (jnp.ones(2), jnp.array(1.), jnp.array(0))).block_until_ready()
            try:
                call(weights, (jnp.ones(2), jnp.array(0.), jnp.array(0))).block_until_ready()
            except Exception as error:
                assert "scale must be nonzero" in str(error), str(error)
            else:
                raise AssertionError("native JAX lost the runtime check")
        """
        )
        subprocess.run(
            [sys.executable, "-c", source], check=True, capture_output=True, text=True
        )


if __name__ == "__main__":
    unittest.main()
