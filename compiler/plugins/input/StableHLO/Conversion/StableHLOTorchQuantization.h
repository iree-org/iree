// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOTORCHQUANTIZATION_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOTORCHQUANTIZATION_H_

#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::stablehlo {
class TargetRegistry;

// Registers version-1 Torch, PT2E, and exporter quantization composites.
// Unsupported schemas retain their reference decomposition. The torch.*
// composites below require numerical_profile = "fbgemm_scalar_f32_v1".
//
// Also registers the side-effecting typed-FFI call iree.torch.assert. It takes
// one unencoded rank-zero i1 tensor and has no results. Its backend_config is a
// dictionary with exactly two fields: nonempty string message and boolean
// requires_f64. It accepts no called computations, layout metadata or
// additional attributes. A false predicate fails the invocation with
// FailedPrecondition. requires_f64 is a precision requirement of the predicate
// computation; the input pipeline diagnoses conflicting demotion before
// lowering consumes it.
//
// Static quantizers take (f32 data, f64 scale, i64 zero_point) tensors and
// return an integer payload. Per-tensor parameters are rank zero; per-channel
// parameters are rank one with an integer axis attribute. Dequantize takes the
// same payload and parameters and returns f32 data; axis presence selects
// per-channel mode. Dynamic quantization takes f32 data and returns (payload,
// rank-zero f64 scale, rank-zero i64 zero_point), with effective_reduce_range
// explicitly specified. storage_kind is qint8, quint8, or qint32; dynamic
// quantization supports the first two. Payloads use signless i8/i32 with
// interpretation given by storage_kind.
//
// Quantizers narrow scale to f32 before reciprocal multiplication, round
// ties to even, add zero_point in f32, and clamp to full storage bounds.
// Returned dynamic scale retains the chooser's f64 precision. Dequantization
// subtracts the zero point in a signed integer type wide enough for the
// difference, then converts to the scale's arithmetic type. Per-tensor
// dequantization narrows scale to f32 before multiplication; per-channel keeps
// the f64 scale, multiplies in f64, then rounds to the f32 result type.
// Static scales must be finite and positive in both f64 and f32, and zero
// points must fit the storage range. Dynamic quantization requires nonempty
// finite data. Reference decompositions must agree within this profile domain.
// This portable scalar profile does not promise all eager backend edge cases.
// The input pipeline rejects f32 demotion for recognized schemas, and f64
// demotion where a chooser, reciprocal or per-channel product needs f64.
// Retained host scalar checks and chooser arithmetic also require the VM f64
// target extension (--iree-vm-target-extension-f64) for VM compilation.
//
// PT2E's dequantization range arguments are only retained as semantic range
// information when the input range is proven. They do not constrain arbitrary
// payload tensors. The explicit pt2e_decomposed_v1 profile requires zero points
// on the storage grid and per-channel integer subtraction without wrapping;
// narrower zero-point types retain the reference. i32 per-tensor dequantization
// requires a zero point of 0. The exporter overloads retain their reference for
// unsupported value schemas.
//
// Separately registers quantized_decomposed.{quantize,dequantize}_per_* with
// the pt2e_decomposed_v1 profile, and the supported exporter overloads (such as
// per_tensor.default and per_channel.default). These use their own schema and
// arithmetic checks; they do not inherit the explicit FBGEMM profile above.
LogicalResult populateTorchQuantizationTargetRegistry(TargetRegistry &registry);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOTORCHQUANTIZATION_H_
