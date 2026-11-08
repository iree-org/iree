# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import dataclasses
import re
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

import numpy as np
import torch
import torchax

from iree_torchax import _torchax_registry
import iree_torchax


def _run_alone(script):
    """`script` in a fresh process, without the key preamble."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
    )


class TorchaxImportTest(unittest.TestCase):
    def test_import_loads_neither_torchax_nor_jax(self):
        result = _run_alone(
            """
            import sys
            import torch

            backend = torch._C._get_privateuse1_backend_name()
            import iree_torchax

            assert "torchax" not in sys.modules
            assert "jax" not in sys.modules
            assert torch._C._get_privateuse1_backend_name() == backend

            class Affine(torch.nn.Module):
                def forward(self, x):
                    return x * 2 + 1

            torch.export.export(Affine(), (torch.ones(3),), strict=True)
            iree_torchax.exported_program_to_jax
            assert "torchax" in sys.modules
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_child_export_preserves_parent_torch_state(self):
        result = _run_alone(
            """
            import pathlib
            import subprocess
            import sys
            import tempfile
            import torch

            class Affine(torch.nn.Module):
                def forward(self, x):
                    return x * 2 + 1

            backend = torch._C._get_privateuse1_backend_name()
            with tempfile.TemporaryDirectory() as directory:
                output = pathlib.Path(directory) / "model.mlir"
                child = (
                    "import pathlib, sys, torch, iree_torchax; "
                    "Affine = type('Affine', (torch.nn.Module,), "
                    "{'forward': lambda self, x: x * 2 + 1}); "
                    "exported = torch.export.export(Affine(), (torch.ones(3),)); "
                    "_, artifact = iree_torchax.exported_program_to_stablehlo(exported); "
                    "pathlib.Path(sys.argv[1]).write_text(str(artifact.mlir_module()))"
                )
                subprocess.run([sys.executable, "-c", child, str(output)], check=True)
                assert 'func.func public @main' in output.read_text()

            assert "torchax" not in sys.modules
            assert "jax" not in sys.modules
            assert torch._C._get_privateuse1_backend_name() == backend
            torch.export.export(Affine(), (torch.ones(3),), strict=True)
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_registration_loads_neither_torchax_nor_jax(self):
        result = _run_alone(
            """
            import sys
            import torch
            import iree_torchax

            @torch.library.custom_op("iree_lazy_test::twice", mutates_args=())
            def twice(x: torch.Tensor) -> torch.Tensor:
                return x * 2

            @twice.register_fake
            def _(x):
                return torch.empty_like(x)

            op = torch.ops.iree_lazy_test.twice.default
            iree_torchax.register_composite(
                op, lambda x, *, env: x, provider="example.lazy")
            iree_torchax.register_decomposition(
                torch.ops.aten.hardtanh.default, lambda x, lo, hi: x,
                provider="example.lazy")
            sdpa = torch.ops.aten.scaled_dot_product_attention.default
            try:
                iree_torchax.register_composite(
                    sdpa, lambda *a, env: a[0], provider="example.lazy")
            except ValueError as error:
                assert "iree.attention" in str(error), error
            else:
                raise AssertionError("an IREE built-in was replaced silently")
            assert "torchax" not in sys.modules
            assert "jax" not in sys.modules

            class Affine(torch.nn.Module):
                def forward(self, x):
                    return x * 2 + 1

            torch.export.export(Affine(), (torch.ones(3),), strict=True)
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)


_STATE = textwrap.dedent(
    """
    import jax
    import torch
    import torchax
    from torchax.ops import ops_registry
    import iree_torchax

    def state():
        return (
            bool(jax.config.jax_enable_x64),
            jax.config.jax_default_matmul_precision,
            dict(torchax.default_env()._ops),
            dict(ops_registry.all_aten_ops),
            dict(ops_registry.all_torch_functions),
            torch._C._is_torch_function_mode_enabled(),
        )

    class Attend(torch.nn.Module):
        def forward(self, q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    rows = tuple(torch.randn(1, 2, 3, 4) for _ in range(3))
    attend = torch.export.export(Attend(), rows)
    """
)


class TorchaxScopedExportTest(unittest.TestCase):
    def test_failed_export_restores_the_caller_state(self):
        result = _run_alone(
            _STATE
            + textwrap.dedent(
                """
            @torch.library.custom_op("iree_scope_test::fails", mutates_args=())
            def fails(x: torch.Tensor) -> torch.Tensor:
                return x

            @fails.register_fake
            def _(x):
                return torch.empty_like(x)

            def broken(x, *, env):
                raise RuntimeError("handler failed")

            iree_torchax.register_composite(
                torch.ops.iree_scope_test.fails.default, broken, provider="test")

            class Fails(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.iree_scope_test.fails(x)

            exported = torch.export.export(Fails(), (torch.ones(3),))
            before = state()
            try:
                iree_torchax.exported_program_to_stablehlo(exported)
            except RuntimeError as error:
                assert "handler failed" in str(error), error
            else:
                raise AssertionError("the export did not fail")
            assert state() == before
                """
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_export_restores_the_caller_state(self):
        result = _run_alone(
            _STATE
            + textwrap.dedent(
                """
            before = state()
            _, artifact = iree_torchax.exported_program_to_stablehlo(attend)
            text = str(artifact.mlir_module())
            assert 'composite "torch.scaled_dot_product_attention"' in text
            assert state() == before
                """
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_export_inside_an_environment_leaves_it_active(self):
        result = _run_alone(
            _STATE
            + textwrap.dedent(
                """
            caller = torchax.tensor.Environment()
            outside = state()
            with caller:
                inside = state()
                iree_torchax.exported_program_to_stablehlo(attend)
                assert state() == inside
                ones = torch.ones(2, device="jax")
                assert isinstance(ones + 1, torchax.tensor.Tensor)
            assert state() == outside
                """
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class TorchaxLegacyImportTest(unittest.TestCase):
    def test_export_keeps_default_environment_overrides(self):
        # Exporting through the family modules leaves the default environment
        # as the caller set it.
        result = _run_alone(
            """
            import torch
            aten = torch.ops.aten
            import torchax
            from iree_torchax import torchax_export
            env = torchax.default_env()
            sdpa = aten.scaled_dot_product_attention.default

            def mine(*args, **kwargs):
                raise AssertionError("not called")

            env.override_op_definition(sdpa, mine)

            class Attend(torch.nn.Module):
                def forward(self, q, k, v):
                    return torch.nn.functional.scaled_dot_product_attention(q, k, v)

            rows = tuple(torch.randn(1, 2, 3, 4) for _ in range(3))
            torchax_export.exported_program_to_jax(
                torch.export.export(Attend(), rows))
            assert env._ops[sdpa].func is mine
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class TorchaxExportBoundaryTest(unittest.TestCase):
    def test_export_with_dropout_diagnoses(self):
        result = _run_alone(
            """
            import torch
            import iree_torchax

            class AttendWithDropout(torch.nn.Module):
                def forward(self, query, key, value):
                    return torch.nn.functional.scaled_dot_product_attention(
                        query, key, value, dropout_p=0.5)

            rows = tuple(torch.randn(1, 2, 3, 4) for _ in range(3))
            exported = torch.export.export(AttendWithDropout(), rows)
            try:
                iree_torchax.exported_program_to_stablehlo(exported)
            except NotImplementedError as error:
                import re
                assert re.search("scaled_dot_product_attention.*dropout", str(error)), error
            else:
                raise AssertionError("dropout export did not fail")
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_non_jax_handler_export_enters_and_leaves_the_environment(self):
        # The quantization handlers take torchax tensors, so they run inside
        # the exporter's environment, which the export leaves.
        seen = []

        def record(handler):
            def recorded(*args, env, **kwargs):
                seen.append(env.enabled)
                return handler(*args, env=env, **kwargs)

            return recorded

        entries = tuple(
            dataclasses.replace(entry, handler=record(entry.handler))
            for entry in _torchax_registry.catalog()
        )
        x = torch.linspace(-1.0, 2.0, 12).reshape(3, 4)
        exported = torch.export.export(_ChooseThenQuantize(), (x,))
        with mock.patch.object(_torchax_registry, "catalog", return_value=entries):
            iree_torchax.exported_program_to_stablehlo(exported)
        self.assertTrue(seen)
        self.assertTrue(all(seen))
        self.assertFalse(torch._C._is_torch_function_mode_enabled())
        self.assertIsInstance(torch.ones(2) + 1, torch.Tensor)
        self.assertNotIsInstance(torch.ones(2) + 1, torchax.tensor.Tensor)


_KEYS = textwrap.dedent(
    """
    import torch
    import torch.ao.quantization.fx._decomposed
    aten = torch.ops.aten
    qd = torch.ops.quantized_decomposed
    KEYS = [
        torch.nn.functional.scaled_dot_product_attention,
        aten.scaled_dot_product_attention.default,
        aten.quantize_per_tensor.default,
        aten.quantize_per_tensor.tensor_qparams,
        aten.quantize_per_channel.default,
        aten.quantize_per_tensor_dynamic.default,
        aten.dequantize.self,
        aten.int_repr.default,
        qd.quantize_per_tensor.default,
        qd.quantize_per_tensor.tensor,
        qd.quantize_per_tensor.tensor2,
        qd.dequantize_per_tensor.default,
        qd.dequantize_per_tensor.tensor,
        qd.dequantize_per_tensor.tensor2,
        qd.quantize_per_channel.default,
        qd.dequantize_per_channel.default,
        qd.choose_qparams.tensor,
        qd.choose_qparams_symmetric.tensor,
        qd.quantize_per_token.default,
        qd.dequantize_per_token.default,
        qd.quantize_per_channel_group.default,
        qd.dequantize_per_channel_group.default,
        qd.choose_qparams_per_token.default,
        qd.choose_qparams_per_token_asymmetric.default,
        qd.convert_element_type.no_fuse,
    ]
    assert len(set(KEYS)) == 25

    def handler_module(op):
        func = getattr(op.func, "func", op.func)
        return func.__module__
    """
)


def _run(script):
    return subprocess.run(
        [sys.executable, "-c", _KEYS + textwrap.dedent(script)],
        capture_output=True,
        text=True,
    )


class TorchaxTest(unittest.TestCase):
    def test_install_brings_the_known_composites(self):
        result = _run(
            """
            import torchax
            import iree_torchax
            env = torchax.tensor.Environment()
            for key in KEYS:
                assert torchax.default_env()._ops.get(key) is None or not (
                    handler_module(torchax.default_env()._ops[key]).startswith(
                        "iree_torchax")), key
            iree_torchax.install(env)
            for key in KEYS:
                op = env._ops.get(key)
                assert op is not None and op.is_user_defined, key
                assert handler_module(op).startswith(
                    "iree_torchax"), (key, handler_module(op))
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_install_is_idempotent_and_keeps_user_overrides(self):
        result = _run(
            """
            import torchax
            import iree_torchax
            from iree_torchax import torchax_attention
            from iree_torchax import torchax_quantization
            env = torchax.tensor.Environment()
            sdpa = aten.scaled_dot_product_attention.default
            iree_torchax.install(env)
            installed = {key: env._ops[key] for key in KEYS}

            iree_torchax.install(env)
            torchax_attention.install(env)
            torchax_quantization.install(env)
            for key in KEYS:
                assert env._ops[key] is installed[key], key

            def mine(*args, **kwargs):
                raise AssertionError("not called")

            env.override_op_definition(sdpa, mine)
            torchax_attention.install(env)
            iree_torchax.install(env)
            assert env._ops[sdpa].func is mine

            iree_torchax.install(env, replace=True)
            replaced = env._ops[sdpa]
            assert handler_module(replaced).startswith("iree_torchax")
            iree_torchax.install(env, replace=True)
            assert env._ops[sdpa] is replaced
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)


def _qd():
    import torch.ao.quantization.fx._decomposed  # noqa: F401

    return torch.ops.quantized_decomposed


class _AttendThenQuantize(torch.nn.Module):
    def forward(self, query, key, value):
        qd = _qd()
        attended = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        # quant_max, the fifth argument, is nonzero.
        codes = qd.quantize_per_tensor.default(attended, 0.05, 3, -128, 127, torch.int8)
        return qd.dequantize_per_tensor.default(codes, 0.05, 3, -128, 127, torch.int8)


class _ChooseThenQuantize(torch.nn.Module):
    def forward(self, x):
        qd = _qd()
        scale, zero_point = qd.choose_qparams.tensor(x, -128, 127, 1e-5, torch.int8)
        codes = qd.quantize_per_tensor.tensor(
            x, scale, zero_point, -128, 127, torch.int8
        )
        return qd.dequantize_per_tensor.tensor(
            codes, scale, zero_point, -128, 127, torch.int8
        )


class _EagerQuantize(torch.nn.Module):
    def forward(self, x):
        return torch.dequantize(torch.quantize_per_tensor(x, 0.1, 7, torch.quint8))


def _composites(module_text):
    return set(re.findall(r'stablehlo\.composite "([^"]+)"', module_text))


class TorchaxExportTest(unittest.TestCase):
    def test_single_import_export_preserves_sdpa_and_qdq(self):
        rows = [torch.randn(1, 2, 3, 4) for _ in range(3)]
        exported = torch.export.export(_AttendThenQuantize(), tuple(rows))
        _, artifact = iree_torchax.exported_program_to_stablehlo(exported)
        self.assertLessEqual(
            {
                "torch.scaled_dot_product_attention",
                "quantized_decomposed.quantize_per_tensor.default",
                "quantized_decomposed.dequantize_per_tensor.default",
            },
            _composites(str(artifact.mlir_module())),
        )

    def test_single_import_qparams_tuple(self):
        x = torch.linspace(-1.0, 2.0, 12).reshape(3, 4)
        exported = torch.export.export(_ChooseThenQuantize(), (x,))
        program, artifact = iree_torchax.exported_program_to_stablehlo(exported)
        self.assertLessEqual(
            {
                "quantized_decomposed.choose_qparams.tensor",
                "quantized_decomposed.quantize_per_tensor.tensor",
                "quantized_decomposed.dequantize_per_tensor.tensor",
            },
            _composites(str(artifact.mlir_module())),
        )
        _, (result,) = program.func(program.constants, program.mutable, (x.numpy(),))
        with torch.no_grad():
            want = _ChooseThenQuantize()(x)
        np.testing.assert_allclose(np.asarray(result), want.numpy(), atol=1e-6)

    def test_single_import_eager_quantize_export(self):
        x = torch.linspace(-0.4, 0.7, 12).reshape(3, 4)
        exported = torch.export.export(_EagerQuantize(), (x,))
        _, artifact = iree_torchax.exported_program_to_stablehlo(exported)
        self.assertLessEqual(
            {"torch.quantize_per_tensor", "torch.dequantize"},
            _composites(str(artifact.mlir_module())),
        )


if __name__ == "__main__":
    unittest.main()
