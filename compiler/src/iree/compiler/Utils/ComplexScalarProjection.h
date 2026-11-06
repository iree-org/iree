// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_UTILS_COMPLEXSCALARPROJECTION_H_
#define IREE_COMPILER_UTILS_COMPLEXSCALARPROJECTION_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler {

// Verifies that scalar complex signatures are private and have only direct
// calls, including in nested modules. Indexed ABI metadata is unsupported and
// diagnosed before expansion; advisory slot attributes may be duplicated.
LogicalResult verifyComplexScalarSignatures(ModuleOp moduleOp);

// Adds function and direct-call signature conversions preserving advisory
// attributes through scalar complex expansion. Requires the preflight above
// and addComplexScalarProjection on the converter. Callers provide return and
// structural conversions and legality.
void populateComplexScalarSignatureConversionPatterns(
    const TypeConverter &converter, RewritePatternSet &patterns);

// Adds conversions mapping a scalar complex type to its real and imaginary
// components and every other type to itself.
void addComplexScalarProjection(TypeConverter &converter);

// Adds patterns projecting complex.create, complex.re, complex.im,
// complex.constant and selects of complex values onto the components. Callers
// keep their own legality, signature and structural conversions.
void populateComplexScalarProjectionPatterns(const TypeConverter &converter,
                                             RewritePatternSet &patterns);

} // namespace mlir::iree_compiler

#endif // IREE_COMPILER_UTILS_COMPLEXSCALARPROJECTION_H_
