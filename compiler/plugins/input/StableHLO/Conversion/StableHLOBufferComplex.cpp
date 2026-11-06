// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOBufferComplex.h"
#include "iree/compiler/Utils/ComplexScalarProjection.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler::stablehlo {

LogicalResult decomposeStableHLOBufferComplexTypes(ModuleOp moduleOp) {
  RewritePatternSet arithmeticPatterns(moduleOp.getContext());
  populateComplexToStandardConversionPatterns(arithmeticPatterns);
  ConversionTarget arithmeticTarget(*moduleOp.getContext());
  arithmeticTarget.addLegalDialect<arith::ArithDialect, math::MathDialect>();
  arithmeticTarget
      .addLegalOp<complex::CreateOp, complex::ReOp, complex::ImOp>();
  if (failed(applyPartialConversion(moduleOp, arithmeticTarget,
                                    std::move(arithmeticPatterns)))) {
    return failure();
  }

  TypeConverter converter;
  addComplexScalarProjection(converter);

  ConversionTarget target(*moduleOp.getContext());
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    return converter.isLegal(op) &&
           llvm::all_of(op->getRegions(), [&](Region &region) {
             return converter.isLegal(&region);
           });
  });
  target.addIllegalDialect<complex::ComplexDialect>();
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
} // namespace mlir::iree_compiler::stablehlo
