// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Modules/Check/IR/CheckDialect.h"
#include "iree/compiler/Modules/Check/IR/CheckOps.h"
#include "iree/compiler/Modules/Check/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::IREE::Check {

#define GEN_PASS_DEF_EXPORTTENSOROPERANDSPASS
#include "iree/compiler/Modules/Check/Transforms/Passes.h.inc"

namespace {

struct ExportTensorOperandsPass final
    : impl::ExportTensorOperandsPassBase<ExportTensorOperandsPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    ExpectEqConstOp::getCanonicalizationPatterns(patterns, context);
    ExpectAlmostEqConstOp::getCanonicalizationPatterns(patterns, context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }

    auto bufferViewType = IREE::HAL::BufferViewType::get(context);
    getOperation()->walk([bufferViewType](Operation *op) {
      if (!isa<CheckDialect>(op->getDialect())) {
        return;
      }
      OpBuilder builder(op);
      for (OpOperand &operand : op->getOpOperands()) {
        auto tensorType = dyn_cast<RankedTensorType>(operand.get().getType());
        if (!tensorType) {
          continue;
        }
        operand.set(IREE::HAL::TensorExportOp::create(
            builder, op->getLoc(), bufferViewType, operand.get(),
            TypeAttr::get(tensorType), /*name=*/nullptr,
            /*affinity=*/nullptr));
      }
    });
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::Check
