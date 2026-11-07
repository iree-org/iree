// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"

#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/SourceMgr.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/InliningUtils.h"

namespace mlir::iree_compiler::IREE::Util {

// Used for custom printing support.
struct UtilOpAsmInterface : OpAsmDialectInterface {
  using OpAsmDialectInterface::OpAsmDialectInterface;
  /// Hooks for getting an alias identifier alias for a given symbol, that is
  /// not necessarily a part of this dialect. The identifier is used in place of
  /// the symbol when printing textual IR. These aliases must not contain `.` or
  /// end with a numeric digit([0-9]+). Returns success if an alias was
  /// provided, failure otherwise.
  AliasResult getAlias(Attribute attr, raw_ostream &os) const override {
    if (auto compositeAttr = dyn_cast<CompositeAttr>(attr)) {
      os << "composite_of_" << compositeAttr.getTotalLength() << "b";
      return AliasResult::OverridableAlias;
    }
    return AliasResult::NoAlias;
  }
};

// Used to control inlining behavior.
struct UtilInlinerInterface : DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation *call, Operation *callable,
                       bool wouldBeCloned) const final {
    // Check the inlining policy specified on the callable first.
    if (auto inliningPolicy =
            callable->getAttrOfType<IREE::Util::InliningPolicyAttrInterface>(
                "inlining_policy")) {
      if (!inliningPolicy.isLegalToInline(call, callable)) {
        return false;
      }
    }

    // Check any extended inlining policies that may come from dialect
    // attributes on both the callee and caller.
    for (auto attr : callable->getDialectAttrs()) {
      if (auto inliningPolicy =
              dyn_cast<IREE::Util::InliningPolicyAttrInterface>(
                  attr.getValue())) {
        if (!inliningPolicy.isLegalToInline(call, callable)) {
          return false;
        }
      }
    }

    // Sure!
    return true;
  }

  bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                       IRMapping &valueMapping) const final {
    // Sure!
    return true;
  }

  bool isLegalToInline(Operation *op, Region *dest, bool wouldBeCloned,
                       IRMapping &valueMapping) const final {
    // Sure!
    return true;
  }

  void handleTerminator(Operation *op, Block *newDest) const final {
    if (!op->hasTrait<OpTrait::ReturnLike>()) {
      return;
    }

    OpBuilder builder(op);
    if (auto returnOp = dyn_cast<IREE::Util::ReturnOp>(op)) {
      mlir::cf::BranchOp::create(builder, op->getLoc(), newDest,
                                 returnOp.getOperands());
    } else if (op->hasTrait<OpTrait::IREE::Util::UnreachableLike>()) {
      mlir::cf::BranchOp::create(builder, op->getLoc(), newDest, ValueRange{});
    }
    op->erase();
  }

  void handleTerminator(Operation *op, ValueRange valuesToReplace) const final {
    if (auto returnOp = dyn_cast<IREE::Util::ReturnOp>(op)) {
      // Replace return operands with their new values.
      assert(returnOp.getNumOperands() == valuesToReplace.size());
      for (const auto &it : llvm::enumerate(returnOp.getOperands())) {
        valuesToReplace[it.index()].replaceAllUsesWith(it.value());
      }
    } else if (op->hasTrait<OpTrait::IREE::Util::UnreachableLike>()) {
      // Unreachable ops have no operands to replace.
      assert(valuesToReplace.empty());
    }
  }

  Operation *materializeCallConversion(OpBuilder &builder, Value input,
                                       Type resultType,
                                       Location conversionLoc) const override {
    return nullptr;
  }
};

UtilDialect::UtilDialect(MLIRContext *context)
    : Dialect(getDialectNamespace(), context, TypeID::get<UtilDialect>()) {
  context->loadDialect<arith::ArithDialect>();
  context->loadDialect<scf::SCFDialect>();
  context->loadDialect<ub::UBDialect>();

  addInterfaces<UtilOpAsmInterface, UtilInlinerInterface>();

  registerAttributes();
  registerTypes();

#define GET_OP_LIST
  addOperations<
#include "iree/compiler/Dialect/Util/IR/UtilOps.cpp.inc"
      >();
}

LogicalResult UtilDialect::verifyOperationAttribute(Operation *op,
                                                    NamedAttribute attr) {
  if (attr.getName() != kPreserveF32ContractionInputsAttrName) {
    return success();
  }
  if (!isa<ModuleOp>(op) || !isa<UnitAttr>(attr.getValue())) {
    return op->emitOpError() << kPreserveF32ContractionInputsAttrName
                             << " requires a unit attribute on builtin.module";
  }
  return success();
}

Operation *UtilDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                            Type type, Location loc) {
  if (isa<IREE::Util::NullAttr>(value)) {
    return IREE::Util::NullOp::create(builder, loc, type);
  } else if (isa<IREE::Util::BufferType>(type)) {
    return IREE::Util::BufferConstantOp::create(builder, loc, value);
  } else if (arith::ConstantOp::isBuildableWith(value, type)) {
    return arith::ConstantOp::create(builder, loc, type,
                                     cast<TypedAttr>(value));
  }
  return nullptr;
}

template <typename DimOp>
struct FoldDimOp : OpRewritePattern<DimOp> {
  using OpRewritePattern<DimOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(DimOp op,
                                PatternRewriter &rewriter) const override {
    Value source = op.getSource();
    // Alignment assumptions and barriers keep their operand's shape.
    while (true) {
      if (auto assumeAlignmentOp =
              source.getDefiningOp<memref::AssumeAlignmentOp>()) {
        source = assumeAlignmentOp.getViewSource();
      } else if (auto barrierOp =
                     source.getDefiningOp<OptimizationBarrierOp>()) {
        source = barrierOp.getOperand(cast<OpResult>(source).getResultNumber());
      } else {
        break;
      }
    }
    auto shapeAwareOp =
        dyn_cast_if_present<ShapeAwareOpInterface>(source.getDefiningOp());
    if (!shapeAwareOp) {
      return failure();
    }

    // We only support static dimension indices today (as in general we only
    // support ranked shapes). If we find dynamic indices sneaking in we will
    // need to do something much more complex - or prevent them from sneaking
    // in.
    APInt index;
    if (!matchPattern(op.getIndex(), m_ConstantInt(&index))) {
      return rewriter.notifyMatchFailure(op,
                                         "non-constant dim index unsupported");
    }

    // If it's a static dim then just fold to that.
    auto type = cast<ShapedType>(source.getType());
    int64_t staticDim = type.getDimSize(index.getZExtValue());
    if (ShapedType::isStatic(staticDim)) {
      rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(op, staticDim);
      return success();
    }

    // Otherwise try to get the dynamic dimension cheaply without the need to
    // insert new IR.
    unsigned dynamicIdx = type.getDynamicDimIndex(index.getZExtValue());
    auto dynamicDims = shapeAwareOp.getResultDynamicDimsFromValue(source);
    rewriter.replaceOp(op, dynamicDims[dynamicIdx]);

    return success();
  }
};

void UtilDialect::getCanonicalizationPatterns(
    RewritePatternSet &results) const {
  results.insert<FoldDimOp<memref::DimOp>>(getContext());
  results.insert<FoldDimOp<tensor::DimOp>>(getContext());
}

} // namespace mlir::iree_compiler::IREE::Util
