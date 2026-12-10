// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_CODEGEN_LLVMCPU_LOWERCONTRACTTOSVEMMLA_H_
#define IREE_COMPILER_CODEGEN_LLVMCPU_LOWERCONTRACTTOSVEMMLA_H_

#include "mlir/IR/PatternMatch.h"

namespace mlir::iree_compiler {

/// Adds a pattern that lowers scalable `vector.contract`s to SVE MMLA
/// instructions (`smmla`/`ummla`/`usmmla` with `enableI8`, `bfmmla` with
/// `enableBf16`). It takes the same matmul contractions as the upstream ArmSVE
/// patterns, plus vecmats (M = 1), which it computes on two identical rows.
///
/// Unlike the upstream patterns, the conversion of the accumulator to and from
/// the 2x2 sub-tile layout of the MMLA instructions is wrapped in a pair of
/// `util.hoistable_conversion` ops, so that
/// `IREE::Util::eliminateHoistableConversions` can hoist it out of the
/// reduction loop that carries the accumulator.
void populateLowerContractToSVEMMLAPatterns(RewritePatternSet &patterns,
                                            bool enableI8, bool enableBf16,
                                            PatternBenefit benefit);

} // namespace mlir::iree_compiler

#endif // IREE_COMPILER_CODEGEN_LLVMCPU_LOWERCONTRACTTOSVEMMLA_H_
