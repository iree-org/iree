# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Runtime data assertions for native JAX execution and IREE exports.

Native JAX uses an I/O callback. Export emits a side-effecting custom call over
one scalar boolean; IREE treats the program as trusted input, assumes the
condition and erases the check. Assertions live outside pure quantization
composites, so specialization and reference fallback retain the same checks.
This uses private APIs from the pinned JAX version, as does the composite
lowering adapter.
"""

import dataclasses
import functools

import jax
import numpy as np
from jax._src import callback, core, effects
from jax._src.interpreters import batching, mlir
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import hlo

TARGET = "iree.torch.assert"


@dataclasses.dataclass(frozen=True)
class _AssertionEffect(effects.Effect):
    pass


_effect = _AssertionEffect()
effects.lowerable_effects.add_type(_AssertionEffect)
effects.control_flow_allowed_effects.add_type(_AssertionEffect)


def _raise_if_false(condition, *, message, exception_type, requires_f64):
    del requires_f64
    if not bool(condition):
        raise exception_type(message)
    return ()


def _abstract_assertion(condition, *, message, exception_type, requires_f64):
    if condition.shape != () or condition.dtype != np.dtype("bool"):
        raise TypeError("a runtime assertion requires a scalar boolean")
    return (), {_effect}


def _lower_assertion(ctx, condition, *, message, exception_type, requires_f64):
    if ctx.module_context.lowering_parameters.for_export:
        # The pinned convenience helper substitutes legacy metadata for a
        # Python dictionary. Construct the typed backend dictionary directly.
        return hlo.CustomCallOp(
            [],
            [condition],
            ir.StringAttr.get(TARGET),
            has_side_effect=ir.BoolAttr.get(True),
            api_version=mlir.i32_attr(4),
            backend_config=ir.DictAttr.get(
                {
                    "message": ir.StringAttr.get(message),
                    "requires_f64": ir.BoolAttr.get(requires_f64),
                }
            ),
        ).results
    return callback.io_callback_lowering(
        ctx,
        condition,
        callback=functools.partial(
            _raise_if_false,
            message=message,
            exception_type=exception_type,
            requires_f64=requires_f64,
        ),
        sharding=None,
        ordered=False,
        result_avals=(),
    )


_primitive = core.Primitive("iree_torch_runtime_assert")
_primitive.multiple_results = True
_primitive.def_impl(_raise_if_false)
_primitive.def_effectful_abstract_eval(_abstract_assertion)
mlir.register_lowering(_primitive, _lower_assertion, cacheable=False)


def _batch_assertion(arguments, dimensions, **params):
    (condition,) = arguments
    if dimensions[0] is not batching.not_mapped:
        condition = jax.numpy.all(condition)
    return _primitive.bind(condition, **params), ()


batching.primitive_batchers[_primitive] = _batch_assertion


def assert_condition(
    condition, message, *, exception_type=AssertionError, requires_f64=False
):
    """Raises on false; exported IREE calls assume the condition holds.

    requires_f64 records an arithmetic precision requirement of the predicate,
    allowing the input pipeline to reject conflicting demotion before lowering.
    """
    _primitive.bind(
        condition,
        message=message,
        exception_type=exception_type,
        requires_f64=requires_f64,
    )


def export_checked(function):
    """Exports a jitted function using IREE's named assertion contract.

    Exported MLIR contains no Python callbacks. Consumers need the registered
    assertion target in addition to the quantization reference arithmetic.
    """
    return jax.export.export(
        function, disabled_checks=(jax.export.DisabledSafetyCheck.custom_call(TARGET),)
    )
