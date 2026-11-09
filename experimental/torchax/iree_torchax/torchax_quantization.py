# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Torch quantization through torchax as StableHLO composites.

`install(env)` overrides torch.quantize_per_tensor,
torch.quantize_per_tensor_dynamic, torch.quantize_per_channel and
torch.dequantize on a torchax environment. Each emits a `stablehlo.composite`
named after the torch function, version 1, with the numerical profile
`fbgemm_scalar_f32_v1`. This portable scalar profile uses f32 data, positive
finite scales that stay positive and finite in f32, and integer zero points
on the selected storage grid. Quantization uses a reciprocal of the narrowed
scale, ties-to-even rounding before adding the zero point, exact integer
saturation, and maps NaN to the storage minimum. Dequantization subtracts in
wide signed integer arithmetic before conversion. Per-tensor products use
f32; per-channel products use f64 and then round to f32. Dynamic quantization
requires nonempty finite data and preserves its f64 scale. Reduced bounds
configure the chooser; payload conversion still uses the full storage range.
The profile does not promise native backend overflow or SIMD edge behaviour.

IREE lowers the composites to
`iree_linalg_ext.quantize_affine` and `dequantize_affine`. Other consumers
inline the decomposition, which states the same semantics in StableHLO.

Quantized tensors are `QuantizedTensor`s holding packed storage and their
parameters. `quint8` storage is `i8` holding unsigned bits, as the IREE
schema states; `int_repr` reinterprets it as `uint8`.

`install(env)` also overrides the PT2E `quantized_decomposed` overloads. Each
emits the composite `quantized_decomposed.<op>.<overload>`, version 1, with
its static arguments as attributes, its tensors as operands and a
decomposition stating the operation's arithmetic.

Exports through `iree_torchax` apply all of these in their own
environment; `install(env)` applies them to an eager environment.
Runtime PT2E checks are emitted separately from the pure composites. Native
JAX executes these through callbacks; IREE export uses a named assertion target.
"""

import dataclasses

import jax
import jax.numpy as jnp
import torch
import torchax

from iree_torchax import _torchax_registry
from iree_torchax._torchax_runtime_assert import assert_condition
from iree_torchax._torchax_composite import composite

__all__ = ["PROFILE", "QuantizedTensor", "install"]

PROFILE = "fbgemm_scalar_f32_v1"


@dataclasses.dataclass(frozen=True)
class _Storage:
    kind: str
    jax_type: jnp.dtype
    qmin: int
    qmax: int


_STORAGE = {
    torch.qint8: _Storage("qint8", jnp.int8, -128, 127),
    torch.quint8: _Storage("quint8", jnp.int8, 0, 255),
    torch.qint32: _Storage("qint32", jnp.int32, -(2**31), 2**31 - 1),
}
_STORAGE_BY_KIND = {storage.kind: storage for storage in _STORAGE.values()}
# torch's ChooseQuantizationParams widens smaller scales to this one.
# The native chooser stores this threshold in float before widening to double.
_SMALL_SCALE_THRESHOLD = 6.099999882280826568603515625e-5


def _storage_for(dtype):
    if dtype not in _STORAGE:
        raise NotImplementedError(f"unsupported quantized dtype {dtype}")
    return _STORAGE[dtype]


def _to_storage(values, storage):
    """Saturates integral f32 values to the exact packed integer range."""
    # Float-to-integer conversion outside the destination range is unspecified
    # in StableHLO. NaN has a defined profile result, and the f32 upper bound
    # for qint32 rounds to 2**31, so saturate once more after a safe i64 cast.
    values = jnp.where(jnp.isnan(values), storage.qmin, values)
    values = jnp.clip(values, storage.qmin, storage.qmax)
    if storage.kind == "qint32":
        values = jnp.clip(values.astype(jnp.int64), storage.qmin, storage.qmax)
    if storage.kind == "quint8":
        return jax.lax.bitcast_convert_type(values.astype(jnp.uint8), jnp.int8)
    return values.astype(storage.jax_type)


def _from_storage(packed, storage):
    """Widens packed integer codes without discarding low bits."""
    if storage.kind == "quint8":
        packed = jax.lax.bitcast_convert_type(packed, jnp.uint8)
    return packed.astype(jnp.int64)


def _broadcast_parameter(parameter, x, axis):
    if axis is None:
        return parameter
    shape = [1] * x.ndim
    shape[axis] = parameter.shape[0]
    return parameter.reshape(shape)


def _quantize_reference(x, scale, zero_point, storage, axis):
    # fbgemm: zero_point + nearbyint(x * (1.0f / (float)scale)), saturated.
    inverse = _broadcast_parameter(1.0 / scale.astype(jnp.float32), x, axis)
    shifted = jnp.round(x * inverse) + _broadcast_parameter(
        zero_point.astype(jnp.float32), x, axis
    )
    return _to_storage(shifted, storage)


def _dequantize_reference(packed, scale, zero_point, storage, axis):
    values = _from_storage(packed, storage)
    difference = values - _broadcast_parameter(zero_point, values, axis)
    if axis is None:
        return difference.astype(jnp.float32) * scale.astype(jnp.float32)
    product = difference.astype(jnp.float64) * _broadcast_parameter(scale, values, axis)
    return product.astype(jnp.float32)


def _choose_qparams(x, qmin, qmax):
    """torch's ChooseQuantizationParams for per-tensor dynamic quantization."""
    lo = jnp.minimum(jnp.min(x), 0.0).astype(jnp.float32)
    hi = jnp.maximum(jnp.max(x), 0.0).astype(jnp.float32)
    qrange = float(qmax - qmin)
    scale = (hi.astype(jnp.float64) - lo.astype(jnp.float64)) / qrange
    scale32 = scale.astype(jnp.float32)
    default = (scale32 == 0) | (1.0 / scale32 == jnp.inf)
    scale = jnp.where(default, jnp.float64(0.1), scale)
    small = scale < _SMALL_SCALE_THRESHOLD
    threshold32 = jnp.float32(_SMALL_SCALE_THRESHOLD)
    adjusted = threshold32 * jnp.float32(qrange)
    amplifier = threshold32 / scale.astype(jnp.float32)
    small_lo = jnp.where(lo == 0, lo, jnp.where(hi == 0, -adjusted, lo * amplifier))
    small_hi = jnp.where(lo == 0, adjusted, jnp.where(hi == 0, hi, hi * amplifier))
    lo = jnp.where(small, small_lo, lo)
    hi = jnp.where(small, small_hi, hi)
    scale = jnp.where(small, jnp.float64(_SMALL_SCALE_THRESHOLD), scale)
    lo_scaled = lo.astype(jnp.float64) / scale
    hi_scaled = hi.astype(jnp.float64) / scale
    from_lo = qmin - lo_scaled
    from_hi = qmax - hi_scaled
    use_lo = (abs(qmin) - jnp.abs(lo_scaled)) < (abs(qmax) - jnp.abs(hi_scaled))
    zero_point = jnp.clip(jnp.where(use_lo, from_lo, from_hi), qmin, qmax)
    return scale, jnp.round(zero_point).astype(jnp.int64)


def _quantize_per_tensor_impl(x, scale, zero_point, *, storage_kind, numerical_profile):
    storage = _STORAGE_BY_KIND[storage_kind]
    return _quantize_reference(x, scale, zero_point, storage, None)


def _quantize_per_channel_impl(
    x, scales, zero_points, *, storage_kind, numerical_profile, axis
):
    storage = _STORAGE_BY_KIND[storage_kind]
    return _quantize_reference(x, scales, zero_points, storage, axis)


def _dequantize_impl(
    packed, scale, zero_point, *, storage_kind, numerical_profile, axis=None
):
    storage = _STORAGE_BY_KIND[storage_kind]
    return _dequantize_reference(packed, scale, zero_point, storage, axis)


def _quantize_dynamic_impl(
    x, *, storage_kind, numerical_profile, effective_reduce_range
):
    storage = _STORAGE_BY_KIND[storage_kind]
    qmin, qmax = storage.qmin, storage.qmax
    if effective_reduce_range:
        # C++ integer division, which truncates toward zero. The reduced grid
        # selects the parameters but does not clip the resulting payload.
        qmin, qmax = int(qmin / 2), int(qmax / 2)
    scale, zero_point = _choose_qparams(x, qmin, qmax)
    packed = _quantize_reference(x, scale, zero_point, storage, None)
    return packed, scale, zero_point


_quantize_per_tensor = composite(
    _quantize_per_tensor_impl, name="torch.quantize_per_tensor", version=1
)
_quantize_per_channel = composite(
    _quantize_per_channel_impl, name="torch.quantize_per_channel", version=1
)
_dequantize = composite(_dequantize_impl, name="torch.dequantize", version=1)
_quantize_dynamic = composite(
    _quantize_dynamic_impl, name="torch.quantize_per_tensor_dynamic", version=1
)


# The PT2E quantized_decomposed overloads: one composite per overload, its
# static arguments as attributes and its tensors as operands.

# Each code dtype the overloads admit, with the range of its values.
_BOUNDS = {
    "uint8": (0, 255),
    "int8": (-128, 127),
    "uint16": (0, 65535),
    "int16": (-32768, 32767),
    "int32": (-(2**31), 2**31 - 1),
    "float8_e4m3fn": (-448, 448),
    "float8_e5m2": (-57344, 57344),
}
_FLOATING = ("float16", "bfloat16", "float32", "float64")
_INTEGRAL = ("uint8", "int8", "uint16", "int16", "int32", "int64")
_CODES = _INTEGRAL + ("float8_e4m3fn", "float8_e5m2")


def _name(dtype):
    return str(dtype).removeprefix("torch.")


def _bounded(quant_min, quant_max, dtype):
    """torch's check of a code range against its dtype's."""
    if dtype not in _BOUNDS:
        raise ValueError(f"Unsupported dtype: torch.{dtype}")
    low, high = _BOUNDS[dtype]
    if quant_min < low:
        raise AssertionError(
            "quant_min out of bounds for dtype, quant_min_lower_bound: "
            f"{low} quant_min: {quant_min}"
        )
    if quant_max > high:
        raise AssertionError(
            "quant_max out of bounds for dtype, quant_max_upper_bound: "
            f"{high} quant_max: {quant_max}"
        )


def _item(tensor, name):
    """A one-element tensor's value, as .item() gives it."""
    if tensor.size != 1:
        raise AssertionError(
            f"Expecting {name} tensor to be one element, but received : {tensor.size}"
        )
    return tensor.reshape(())


def _quantized(x):
    """x as torch quantizes it: half precision in float32."""
    if x.dtype in (jnp.float16, jnp.bfloat16):
        return x.astype(jnp.float32)
    if x.dtype != jnp.float32:
        raise AssertionError(
            "PT2E per-tensor and per-channel quantization require f32 data"
        )
    return x


def _along(vector, axis, rank):
    """A per-channel vector shaped to broadcast along axis."""
    if not -rank <= axis < rank:
        raise ValueError("per-channel quantization axis is outside the input rank")
    return vector.reshape([-1 if a == axis % rank else 1 for a in range(rank)])


def _quantize_default(x, *, scale, zero_point, quant_min, quant_max, dtype):
    _bounded(quant_min, quant_max, dtype)
    # Python's 1.0 / scale in double, rounded to f32 by the multiply.
    codes = jnp.round(_quantized(x) * (1.0 / scale)) + zero_point
    return jnp.clip(codes, quant_min, quant_max).astype(jnp.dtype(dtype))


def _quantize_tensor(x, scale, zero_point, *, quant_min, quant_max, dtype):
    _bounded(quant_min, quant_max, dtype)
    # .item()'s Python float, whose reciprocal Python takes in double.
    inverse = (1.0 / _item(scale, "scale").astype(jnp.float64)).astype(jnp.float32)
    zero = _item(zero_point, "zero_point").astype(jnp.float32)
    codes = jnp.round(_quantized(x) * inverse) + zero
    return jnp.clip(codes, quant_min, quant_max).astype(jnp.dtype(dtype))


def _quantize_tensor2(x, scale, zero_point, quant_min, quant_max, *, dtype):
    low = _item(quant_min, "quant_min").astype(jnp.float32)
    high = _item(quant_max, "quant_max").astype(jnp.float32)
    if dtype not in _BOUNDS:
        raise ValueError(f"Unsupported dtype: torch.{dtype}")
    inverse = (1.0 / _item(scale, "scale").astype(jnp.float64)).astype(jnp.float32)
    zero = _item(zero_point, "zero_point").astype(jnp.float32)
    codes = jnp.round(_quantized(x) * inverse) + zero
    return jnp.clip(codes, low, high).astype(jnp.dtype(dtype))


def _check_code_dtype(q, dtype):
    """Checks the PT2E dequantizer's storage dtype contract."""
    if dtype not in _BOUNDS:
        raise ValueError(f"unsupported dequantization dtype {dtype}")
    if str(q.dtype) != dtype:
        raise AssertionError(f"expected {dtype} input, got {q.dtype}")


def _dequantize_default(q, *, scale, zero_point, quant_min, quant_max, dtype, **out):
    _check_code_dtype(q, dtype)
    result_type = jnp.dtype(out.get("out_dtype", "float32"))
    shifted = q.astype(result_type) - zero_point
    # Half-precision products use f32 opmath; f64 products keep their precision.
    compute_type = jnp.float64 if result_type == jnp.float64 else jnp.float32
    return (shifted.astype(compute_type) * scale).astype(result_type)


def _dequantize_tensor(
    q, scale, zero_point, *ranges, quant_min=None, quant_max=None, dtype, **out
):
    # tensor2's range operands do not enter the arithmetic.
    _check_code_dtype(q, dtype)
    result_type = jnp.dtype(out.get("out_dtype", "float32"))
    compute_type = jnp.float64 if result_type == jnp.float64 else jnp.float32
    scale = _item(scale, "scale").astype(compute_type)
    zero = _item(zero_point, "zero_point").astype(result_type)
    shifted = q.astype(result_type) - zero
    return (shifted.astype(compute_type) * scale).astype(result_type)


def _quantize_channel(x, scales, zero_points, *, axis, quant_min, quant_max, dtype):
    _bounded(quant_min, quant_max, dtype)
    x = _quantized(x)
    scales = _along(scales, axis, x.ndim)
    zero_points = _along(zero_points, axis, x.ndim)
    codes = jnp.round(x * (1.0 / scales)) + zero_points
    return jnp.clip(codes, quant_min, quant_max).astype(jnp.dtype(dtype))


def _dequantize_channel(
    q, scales, *zero_points, axis, quant_min, quant_max, dtype, **out
):
    _bounded(quant_min, quant_max, dtype)
    _check_code_dtype(q, dtype)
    if zero_points:
        q = q - _along(zero_points[0], axis, q.ndim)
    result = q * _along(scales, axis, q.ndim)
    return result.astype(jnp.dtype(out.get("out_dtype", "float32")))


def _extremes(x):
    """x's least value, at most 0, and its greatest, at least 0."""
    if x.dtype not in (jnp.float32, jnp.float16, jnp.bfloat16):
        raise AssertionError(
            "Expecting input to have dtype torch.float32/16/b16, but got dtype: "
            f"torch.{x.dtype}"
        )
    return jnp.minimum(jnp.min(x), 0), jnp.maximum(jnp.max(x), 0)


def _choose(x, *, quant_min, quant_max, eps, dtype):
    """choose_qparams.tensor: determine_qparams's affine scheme."""
    if dtype not in _BOUNDS:
        raise AssertionError(f"Expecting target dtype, but got: {dtype}")
    low, high = _extremes(x)
    scale = (high - low) / float(quant_max - quant_min)
    # A scalar eps; an array would become a composite operand.
    scale = jnp.maximum(scale, jnp.float32(eps)).reshape(1)
    zero = quant_min - jnp.round(low / scale).astype(jnp.int32)
    zero = jnp.clip(zero, quant_min, quant_max)
    return scale.astype(jnp.float64), zero.astype(jnp.int64)


def _choose_symmetric(x, *, quant_min, quant_max, eps, dtype):
    """choose_qparams_symmetric.tensor: zero point 128 for uint8, else 0."""
    if dtype not in _BOUNDS:
        raise AssertionError(f"Expecting target dtype, but got: {dtype}")
    low, high = _extremes(x)
    scale = jnp.maximum(-low, high) / (float(quant_max - quant_min) / 2)
    scale = jnp.maximum(scale, jnp.float32(eps)).reshape(1)
    zero = jnp.full((1,), 128 if dtype == "uint8" else 0, jnp.int64)
    return scale.astype(jnp.float64), zero


def _tokens(x, scales, zero_points):
    """torch's check that scales and zero points are one per token."""
    count = 1
    for extent in x.shape[:-1]:
        count *= extent
    for name, value in (("scales", scales), ("zero_points", zero_points)):
        if value.size != count:
            raise AssertionError(f"num_tokens: {count} {name}: {list(value.shape)}")


def _quantize_token(x, scales, zero_points, *, quant_min, quant_max, dtype):
    _bounded(quant_min, quant_max, dtype)
    _tokens(x, scales, zero_points)
    # The zero point is added before rounding.
    codes = jnp.round(x * (1.0 / scales) + zero_points)
    return jnp.clip(codes, quant_min, quant_max).astype(jnp.dtype(dtype))


def _dequantize_token(
    q, scales, zero_points, *, quant_min, quant_max, dtype, output_dtype
):
    return ((q - zero_points) * scales).astype(jnp.dtype(output_dtype))


def _grouped(x, scales, group_size):
    """torch's checks of a group quantization, and its group size."""
    if group_size <= 1:
        raise AssertionError("group_size must be > 1")
    if group_size > x.shape[-1] and scales.shape[-1] == 1:
        group_size = x.shape[-1]
    if x.shape[-1] % group_size:
        raise AssertionError("input.shape[-1] must be divisible by group_size")
    if x.ndim != 2:
        raise AssertionError("input must be 2-dimensional")
    return group_size


def _quantize_group(x, scales, zero_points, *, quant_min, quant_max, dtype, group_size):
    groups = x.reshape(-1, _grouped(x, scales, group_size))
    codes = groups * (1.0 / scales.reshape(-1, 1)) + zero_points.reshape(-1, 1)
    codes = jnp.clip(jnp.round(codes), quant_min, quant_max)
    return codes.astype(jnp.dtype(dtype)).reshape(x.shape)


def _dequantize_group(
    q, scales, *zero_points, quant_min, quant_max, dtype, group_size, output_dtype
):
    groups = q.reshape(-1, _grouped(q, scales, group_size))
    zero = (
        jnp.zeros((), jnp.int32) if not zero_points else zero_points[0].reshape(-1, 1)
    )
    result = (groups - zero) * scales.reshape(-1, 1)
    return result.reshape(q.shape).astype(jnp.dtype(output_dtype))


def _choose_token(x, *, dtype):
    """choose_qparams_per_token: int8 only, symmetric."""
    if dtype != "int8":
        raise Exception(f"unsupported dtype in choose_qparams_per_token: torch.{dtype}")
    scales = jnp.max(jnp.abs(x), -1, keepdims=True)
    if scales.dtype == jnp.float16:
        scales = scales.astype(jnp.float32)
    scales = jnp.clip(scales, 1e-05) / 127
    return scales, jnp.zeros(scales.shape, scales.dtype)


def _choose_token_asymmetric(x, *, dtype):
    """choose_qparams_per_token_asymmetric: over [-128, 127], whatever dtype."""
    low = jnp.minimum(jnp.min(x, -1, keepdims=True), 0)
    high = jnp.maximum(jnp.max(x, -1, keepdims=True), 0)
    scale = jnp.clip((high - low) / 255.0, float(jnp.finfo(jnp.float32).eps))
    low, high = low / scale, high / scale
    zero = jnp.where((-128 + low) + (127 + high) > 0, -128 - low, 127 - high)
    zero = jnp.round(jnp.clip(zero, -128, 127))
    return scale.astype(jnp.float64), zero.astype(jnp.int64)


def _converted(x, *, dtype):
    return x.astype(jnp.dtype(dtype))


def _composite(fn, name):
    return composite(fn, name=f"quantized_decomposed.{name}", version=1)


_QD = {
    name: _composite(fn, name)
    for name, fn in (
        ("quantize_per_tensor.default", _quantize_default),
        ("quantize_per_tensor.tensor", _quantize_tensor),
        ("quantize_per_tensor.tensor2", _quantize_tensor2),
        ("dequantize_per_tensor.default", _dequantize_default),
        ("dequantize_per_tensor.tensor", _dequantize_tensor),
        ("dequantize_per_tensor.tensor2", _dequantize_tensor),
        ("quantize_per_channel.default", _quantize_channel),
        ("dequantize_per_channel.default", _dequantize_channel),
        ("choose_qparams.tensor", _choose),
        ("choose_qparams_symmetric.tensor", _choose_symmetric),
        ("quantize_per_token.default", _quantize_token),
        ("dequantize_per_token.default", _dequantize_token),
        ("quantize_per_channel_group.default", _quantize_group),
        ("dequantize_per_channel_group.default", _dequantize_group),
        ("choose_qparams_per_token.default", _choose_token),
        ("choose_qparams_per_token_asymmetric.default", _choose_token_asymmetric),
        ("convert_element_type.no_fuse", _converted),
    )
}


class QuantizedTensor(torchax.tensor.Tensor):
    """A torch quantized tensor: packed storage plus its parameters."""

    @staticmethod
    def __new__(cls, packed, scale, zero_point, axis, qdtype, env):
        return torch.Tensor._make_wrapper_subclass(
            cls, list(packed.shape), dtype=qdtype, device="meta"
        )

    def __init__(self, packed, scale, zero_point, axis, qdtype, env):
        torch.Tensor.__init__(self)
        self._env = env
        self.q_packed = packed
        self.q_scale_array = scale
        self.q_zero_point_array = zero_point
        self.q_axis = axis
        self.q_dtype = qdtype

    # Every other torchax op reads `_elem`; packed storage is not plain integer
    # data, so only the overridden quantization ops may read it.
    @property
    def _elem(self):
        raise NotImplementedError(
            f"{self.q_dtype} tensors support only dequantize and int_repr"
        )

    @property
    def shape(self):
        return torch.Size(self.q_packed.shape)

    @property
    def ndim(self):
        return len(self.q_packed.shape)

    @property
    def dtype(self):
        return self.q_dtype

    def __str__(self):
        return f"QuantizedTensor({self.q_dtype}, axis={self.q_axis}, {self.q_packed})"

    __repr__ = __str__


def _jax(value):
    if isinstance(value, torchax.tensor.Tensor):
        return value._elem
    if isinstance(value, torch.Tensor):
        return jnp.asarray(value.detach().cpu().numpy())
    return value


def _x64(fn, *args, **kwargs):
    # The composites carry f64 scales and i64 zero points; torchax runs JAX in
    # 32-bit mode.
    with jax.enable_x64(True):
        return fn(*args, **kwargs)


def _scalar_parameter(value, dtype):
    if isinstance(value, torch.Tensor):
        return _jax(value).astype(dtype).reshape(())
    return jnp.asarray(value, dtype=dtype)


def _check_tensor_bounds(value, bound, *, minimum):
    """Checks a scalar tensor bound with Python .item() comparison semantics."""
    scalar = _item(value, "quant_min" if minimum else "quant_max")
    floating = jnp.issubdtype(scalar.dtype, jnp.floating)
    if floating:
        # Bounds up to int32 need exact comparison, including f32(2**31).
        scalar = scalar.astype(jnp.float64)
    if jnp.issubdtype(scalar.dtype, jnp.unsignedinteger) and bound < 0:
        condition = jnp.array(True) if minimum else jnp.array(False)
    else:
        condition = ~(scalar < bound) if minimum else ~(scalar > bound)
    assert_condition(
        condition,
        (
            "quant_min out of bounds for dtype"
            if minimum
            else "quant_max out of bounds for dtype"
        ),
        requires_f64=floating,
    )


def _check_pt2e_operands(name, operands, attributes):
    """Preserves data-dependent Torch validation outside the pure composite."""
    if name in ("quantize_per_tensor.tensor", "quantize_per_tensor.tensor2"):
        scale = _item(operands[1], "scale")
        assert_condition(
            scale != 0,
            "PT2E quantization scale must be nonzero",
            exception_type=ZeroDivisionError,
            requires_f64=scale.dtype == jnp.float64,
        )
    if name == "quantize_per_tensor.tensor2":
        dtype = attributes["dtype"]
        if dtype not in _BOUNDS:
            raise ValueError(f"Unsupported dtype: torch.{dtype}")
        low, high = _BOUNDS[dtype]
        _check_tensor_bounds(operands[3], low, minimum=True)
        _check_tensor_bounds(operands[4], high, minimum=False)
    if name == "quantize_per_channel_group.default":
        _grouped(operands[0], operands[1], attributes["group_size"])
        assert_condition(
            ~jnp.any(jnp.isnan(operands[0])),
            "group quantization input must not contain NaNs",
        )


def _emit(env, name, admitted, *operands, **attributes):
    def build():
        # Inside x64 mode, so f64 and i64 operands keep their types.
        values = [_jax(operand) for operand in operands]
        if str(values[0].dtype) not in admitted:
            raise NotImplementedError(f"{name} of {values[0].dtype} input")
        _check_pt2e_operands(name, values, attributes)
        return _QD[name](*values, **attributes)

    results = _x64(build)
    if isinstance(results, tuple):
        return tuple(torchax.tensor.Tensor(r, env) for r in results)
    return torchax.tensor.Tensor(results, env)


def _out(out_dtype):
    # An omitted out_dtype is no attribute.
    return {} if out_dtype is None else {"out_dtype": _name(out_dtype)}


def _qd_quantize_default(x, scale, zero_point, quant_min, quant_max, dtype, *, env):
    return _emit(
        env,
        "quantize_per_tensor.default",
        _FLOATING,
        x,
        scale=float(scale),
        zero_point=int(zero_point),
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
    )


def _qd_quantize_tensor(x, scale, zero_point, quant_min, quant_max, dtype, *, env):
    return _emit(
        env,
        "quantize_per_tensor.tensor",
        _FLOATING,
        x,
        scale,
        zero_point,
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
    )


def _qd_quantize_tensor2(x, scale, zero_point, quant_min, quant_max, dtype, *, env):
    return _emit(
        env,
        "quantize_per_tensor.tensor2",
        _FLOATING,
        x,
        scale,
        zero_point,
        quant_min,
        quant_max,
        dtype=_name(dtype),
    )


def _qd_dequantize_default(
    q, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None, env
):
    return _emit(
        env,
        "dequantize_per_tensor.default",
        _CODES,
        q,
        scale=float(scale),
        zero_point=int(zero_point),
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
        **_out(out_dtype),
    )


def _qd_dequantize_tensor(
    q, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None, env
):
    return _emit(
        env,
        "dequantize_per_tensor.tensor",
        _CODES,
        q,
        scale,
        zero_point,
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
        **_out(out_dtype),
    )


def _qd_dequantize_tensor2(
    q, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None, env
):
    return _emit(
        env,
        "dequantize_per_tensor.tensor2",
        _CODES,
        q,
        scale,
        zero_point,
        quant_min,
        quant_max,
        dtype=_name(dtype),
        **_out(out_dtype),
    )


def _qd_quantize_channel(
    x, scales, zero_points, axis, quant_min, quant_max, dtype, *, env
):
    return _emit(
        env,
        "quantize_per_channel.default",
        _FLOATING,
        x,
        scales,
        zero_points,
        axis=int(axis),
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
    )


def _qd_dequantize_channel(
    q, scales, zero_points, axis, quant_min, quant_max, dtype, *, out_dtype=None, env
):
    # An omitted zero point is no operand.
    operands = [q, scales]
    if zero_points is not None:
        operands.append(zero_points)
    return _emit(
        env,
        "dequantize_per_channel.default",
        _INTEGRAL,
        *operands,
        axis=int(axis),
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
        **_out(out_dtype),
    )


def _qd_choose(name):
    def handler(x, quant_min, quant_max, eps, dtype, *, env):
        return _emit(
            env,
            name,
            _FLOATING,
            x,
            quant_min=int(quant_min),
            quant_max=int(quant_max),
            eps=float(eps),
            dtype=_name(dtype),
        )

    return handler


def _qd_quantize_token(x, scales, zero_points, quant_min, quant_max, dtype, *, env):
    return _emit(
        env,
        "quantize_per_token.default",
        _FLOATING,
        x,
        scales,
        zero_points,
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
    )


def _qd_dequantize_token(
    q, scales, zero_points, quant_min, quant_max, dtype, output_dtype, *, env
):
    return _emit(
        env,
        "dequantize_per_token.default",
        _INTEGRAL,
        q,
        scales,
        zero_points,
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
        output_dtype=_name(output_dtype),
    )


def _qd_quantize_group(
    x, scales, zero_points, quant_min, quant_max, dtype, group_size, *, env
):
    return _emit(
        env,
        "quantize_per_channel_group.default",
        _FLOATING,
        x,
        scales,
        zero_points,
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
        group_size=int(group_size),
    )


def _qd_dequantize_group(
    q,
    scales,
    zero_points,
    quant_min,
    quant_max,
    dtype,
    group_size,
    output_dtype,
    *,
    env,
):
    # An omitted zero point is no operand.
    operands = [q, scales]
    if zero_points is not None:
        operands.append(zero_points)
    return _emit(
        env,
        "dequantize_per_channel_group.default",
        _INTEGRAL,
        *operands,
        quant_min=int(quant_min),
        quant_max=int(quant_max),
        dtype=_name(dtype),
        group_size=int(group_size),
        output_dtype=_name(output_dtype),
    )


def _qd_unary(name, admitted):
    def handler(x, dtype, *, env):
        return _emit(env, name, admitted, x, dtype=_name(dtype))

    return handler


def _quantize_per_tensor_op(x, scale, zero_point, dtype, *, env):
    storage = _storage_for(dtype)
    if x.dtype != torch.float32:
        raise NotImplementedError("the scalar quantization profile requires f32 data")

    def build():
        s = _scalar_parameter(scale, jnp.float64)
        z = _scalar_parameter(zero_point, jnp.int64)
        packed = _quantize_per_tensor(
            _jax(x), s, z, storage_kind=storage.kind, numerical_profile=PROFILE
        )
        return packed, s, z

    packed, s, z = _x64(build)
    return QuantizedTensor(packed, s, z, None, dtype, env)


def _quantize_per_channel_op(x, scales, zero_points, axis, dtype, *, env):
    storage = _storage_for(dtype)
    if x.dtype != torch.float32:
        raise NotImplementedError("the scalar quantization profile requires f32 data")
    if not -x.ndim <= axis < x.ndim:
        raise ValueError("per-channel quantization axis is outside the input rank")
    if zero_points.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise NotImplementedError(
            "the scalar quantization profile requires integer zero points"
        )
    axis = axis + x.ndim if axis < 0 else axis

    def build():
        s = _jax(scales).astype(jnp.float64)
        z = _jax(zero_points).astype(jnp.int64)
        packed = _quantize_per_channel(
            _jax(x),
            s,
            z,
            storage_kind=storage.kind,
            numerical_profile=PROFILE,
            axis=axis,
        )
        return packed, s, z

    packed, s, z = _x64(build)
    return QuantizedTensor(packed, s, z, axis, dtype, env)


def _quantize_per_tensor_dynamic_op(x, dtype, reduce_range, *, env):
    storage = _storage_for(dtype)
    if x.dtype != torch.float32:
        raise NotImplementedError("the scalar quantization profile requires f32 data")
    if storage.kind == "qint32":
        raise NotImplementedError("dynamic quantization supports qint8 and quint8")
    packed, s, z = _x64(
        _quantize_dynamic,
        _jax(x),
        storage_kind=storage.kind,
        numerical_profile=PROFILE,
        effective_reduce_range=bool(reduce_range),
    )
    return QuantizedTensor(packed, s, z, None, dtype, env)


def _dequantize_op(q, *, env):
    if not isinstance(q, QuantizedTensor):
        return q
    storage = _storage_for(q.q_dtype)
    kwargs = {"storage_kind": storage.kind, "numerical_profile": PROFILE}
    if q.q_axis is not None:
        kwargs["axis"] = q.q_axis
    values = _x64(
        _dequantize, q.q_packed, q.q_scale_array, q.q_zero_point_array, **kwargs
    )
    return torchax.tensor.Tensor(values, env)


def _int_repr_op(q, *, env):
    packed = q.q_packed
    if q.q_dtype == torch.quint8:
        packed = jax.lax.bitcast_convert_type(packed, jnp.uint8)
    return torchax.tensor.Tensor(packed, env)


def entries():
    """The registrations of this family, for `_torchax_registry`, as (key,
    handler, is_function, export_handler)."""
    # Registers the quantized_decomposed library.
    import torch.ao.quantization.fx._decomposed  # noqa: F401

    aten = torch.ops.aten
    qd = torch.ops.quantized_decomposed
    return [
        (key, handler, False, None)
        for key, handler in (
            (aten.quantize_per_tensor.default, _quantize_per_tensor_op),
            (aten.quantize_per_tensor.tensor_qparams, _quantize_per_tensor_op),
            (aten.quantize_per_channel.default, _quantize_per_channel_op),
            (
                aten.quantize_per_tensor_dynamic.default,
                _quantize_per_tensor_dynamic_op,
            ),
            (aten.dequantize.self, _dequantize_op),
            (aten.int_repr.default, _int_repr_op),
            (qd.quantize_per_token.default, _qd_quantize_token),
            (qd.dequantize_per_token.default, _qd_dequantize_token),
            (qd.quantize_per_channel_group.default, _qd_quantize_group),
            (qd.dequantize_per_channel_group.default, _qd_dequantize_group),
            (
                qd.choose_qparams_per_token.default,
                _qd_unary("choose_qparams_per_token.default", _FLOATING),
            ),
            (
                qd.choose_qparams_per_token_asymmetric.default,
                _qd_unary("choose_qparams_per_token_asymmetric.default", _FLOATING),
            ),
            (
                qd.convert_element_type.no_fuse,
                _qd_unary("convert_element_type.no_fuse", _FLOATING + _CODES),
            ),
            (qd.quantize_per_tensor.default, _qd_quantize_default),
            (qd.quantize_per_tensor.tensor, _qd_quantize_tensor),
            (qd.quantize_per_tensor.tensor2, _qd_quantize_tensor2),
            (qd.dequantize_per_tensor.default, _qd_dequantize_default),
            (qd.dequantize_per_tensor.tensor, _qd_dequantize_tensor),
            (qd.dequantize_per_tensor.tensor2, _qd_dequantize_tensor2),
            (qd.quantize_per_channel.default, _qd_quantize_channel),
            (qd.dequantize_per_channel.default, _qd_dequantize_channel),
            (qd.choose_qparams.tensor, _qd_choose("choose_qparams.tensor")),
            (
                qd.choose_qparams_symmetric.tensor,
                _qd_choose("choose_qparams_symmetric.tensor"),
            ),
        )
    ]


def install(env=None):
    """Overrides the torch quantization ops on a torchax environment."""
    _torchax_registry.install(
        env or torchax.default_env(), provider="iree.quantization"
    )
