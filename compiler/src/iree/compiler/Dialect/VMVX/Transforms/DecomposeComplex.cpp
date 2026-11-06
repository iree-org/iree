// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/VMVX/Transforms/DecomposeComplex.h"
#include "iree/compiler/Utils/ComplexScalarProjection.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler::IREE::VMVX {

LogicalResult decomposeComplexTypes(ModuleOp moduleOp) {
  TypeConverter converter;
  addComplexScalarProjection(converter);

  if (failed(verifyComplexScalarSignatures(moduleOp))) {
    return failure();
  }

  ConversionTarget target(*moduleOp.getContext());
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    return converter.isLegal(op) &&
           llvm::all_of(op->getRegions(), [&](Region &region) {
             return converter.isLegal(&region);
           });
  });
  target.addIllegalDialect<complex::ComplexDialect>();
  target.addIllegalOp<UnrealizedConversionCastOp>();
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    return converter.isSignatureLegal(op.getFunctionType()) &&
           converter.isLegal(&op.getBody());
  });

  RewritePatternSet patterns(moduleOp.getContext());
  populateComplexScalarProjectionPatterns(converter, patterns);
  populateComplexScalarSignatureConversionPatterns(converter, patterns);
  populateReturnOpTypeConversionPattern(patterns, converter);
  scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);
  cf::populateCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                     target);
  return applyFullConversion(moduleOp, target, std::move(patterns));
}
} // namespace mlir::iree_compiler::IREE::VMVX
