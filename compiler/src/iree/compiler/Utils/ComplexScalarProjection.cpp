// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Utils/ComplexScalarProjection.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"

namespace mlir::iree_compiler {
namespace {

struct CreateOpConversion final : OpConversionPattern<complex::CreateOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(complex::CreateOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithMultiple(
        op, {{adaptor.getReal().front(), adaptor.getImaginary().front()}});
    return success();
  }
};

template <typename Op, unsigned component>
struct ComponentOpConversion final : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Op op,
                  typename OpConversionPattern<Op>::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getComplex()[component]);
    return success();
  }
};

struct ConstantOpConversion final : OpConversionPattern<complex::ConstantOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(complex::ConstantOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> components;
    for (Attribute value : op.getValue()) {
      components.push_back(arith::ConstantOp::create(rewriter, op.getLoc(),
                                                     cast<FloatAttr>(value)));
    }
    rewriter.replaceOpWithMultiple(op, {components});
    return success();
  }
};

struct SelectOpConversion final : OpConversionPattern<arith::SelectOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(arith::SelectOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<ComplexType>(op.getType())) {
      return rewriter.notifyMatchFailure(op, "requires a complex scalar");
    }
    SmallVector<Value> components;
    for (unsigned i = 0; i < 2; ++i) {
      components.push_back(arith::SelectOp::create(
          rewriter, op.getLoc(), adaptor.getCondition().front(),
          adaptor.getTrueValue()[i], adaptor.getFalseValue()[i]));
    }
    rewriter.replaceOpWithMultiple(op, {components});
    return success();
  }
};

static ArrayAttr expandSignatureAttributes(ArrayAttr attributes,
                                           TypeRange types) {
  if (!attributes) {
    return {};
  }
  SmallVector<Attribute> expanded;
  for (auto [type, attribute] : llvm::zip_equal(types, attributes)) {
    expanded.append(isa<ComplexType>(type) ? 2 : 1, attribute);
  }
  return ArrayAttr::get(attributes.getContext(), expanded);
}

struct FunctionOpConversion final : OpConversionPattern<func::FuncOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    auto type = op.getFunctionType();
    TypeConverter::SignatureConversion signature(type.getNumInputs());
    SmallVector<Type> results;
    if (failed(converter.convertSignatureArgs(type.getInputs(), signature)) ||
        failed(converter.convertTypes(type.getResults(), results))) {
      return failure();
    }
    auto argumentAttrs =
        expandSignatureAttributes(op.getAllArgAttrs(), type.getInputs());
    auto resultAttrs =
        expandSignatureAttributes(op.getAllResultAttrs(), type.getResults());
    // Branch arguments also need conversion when the public signature is legal.
    if (failed(rewriter.convertRegionTypes(&op.getBody(), converter,
                                           &signature))) {
      return failure();
    }
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(
          rewriter.getFunctionType(signature.getConvertedTypes(), results));
      if (argumentAttrs) {
        op.setAllArgAttrs(argumentAttrs);
      }
      if (resultAttrs) {
        op.setAllResultAttrs(resultAttrs);
      }
    });
    return success();
  }
};

// The private scalar projection preserves advisory attributes by duplicating
// them. ABI slot references need a component-level contract and are rejected
// before conversion rather than silently copied to the wrong slot.
static LogicalResult verifyComplexSignatureMetadata(Operation *op) {
  auto verifyAttrs = [op](DictionaryAttr attrs) -> LogicalResult {
    for (NamedAttribute attr : attrs) {
      StringRef name = attr.getName().getValue();
      if (name.starts_with("iree.abi.") || name == "tf.aliasing_output") {
        return op->emitError("ABI metadata on expanded complex signatures is "
                             "unsupported: ")
               << name;
      }
    }
    return success();
  };
  if (failed(verifyAttrs(op->getAttrDictionary()))) {
    return failure();
  }
  for (StringRef name : {"arg_attrs", "res_attrs"}) {
    auto attrs = op->getAttrOfType<ArrayAttr>(name);
    if (!attrs) {
      continue;
    }
    for (Attribute attr : attrs) {
      if (failed(verifyAttrs(cast<DictionaryAttr>(attr)))) {
        return failure();
      }
    }
  }
  return success();
}

struct CallOpConversion final : OpConversionPattern<func::CallOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(func::CallOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> results;
    SmallVector<int64_t> counts;
    for (Type type : op.getResultTypes()) {
      int64_t previousCount = results.size();
      if (failed(getTypeConverter()->convertType(type, results))) {
        return rewriter.notifyMatchFailure(op, "cannot project result types");
      }
      counts.push_back(results.size() - previousCount);
    }
    auto argAttrs =
        expandSignatureAttributes(op.getArgAttrsAttr(), op.getOperandTypes());
    auto resAttrs =
        expandSignatureAttributes(op.getResAttrsAttr(), op.getResultTypes());
    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    auto projected = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                          results, operands);
    projected->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    projected.setNoInlineAttr(op.getNoInlineAttr());
    projected.setArgAttrsAttr(argAttrs);
    projected.setResAttrsAttr(resAttrs);
    SmallVector<ValueRange> replacements;
    int64_t offset = 0;
    for (int64_t count : counts) {
      replacements.push_back(projected.getResults().slice(offset, count));
      offset += count;
    }
    rewriter.replaceOpWithMultiple(op, replacements);
    return success();
  }
};

} // namespace

LogicalResult verifyComplexScalarSignatures(ModuleOp moduleOp) {
  // Inspect nested modules too: conversion walks the entire operation tree.
  WalkResult result = moduleOp.walk([](func::FuncOp funcOp) -> WalkResult {
    auto hasComplex = [](TypeRange types) {
      return llvm::any_of(types,
                          [](Type type) { return isa<ComplexType>(type); });
    };
    auto type = funcOp.getFunctionType();
    if (!hasComplex(type.getInputs()) && !hasComplex(type.getResults())) {
      return WalkResult::advance();
    }
    if (funcOp.isExternal() || !funcOp.isPrivate()) {
      funcOp.emitError("cannot decompose an external complex scalar ABI");
      return WalkResult::interrupt();
    }
    if (failed(verifyComplexSignatureMetadata(funcOp))) {
      return WalkResult::interrupt();
    }
    auto uses = SymbolTable::getSymbolUses(funcOp, funcOp->getParentOp());
    if (!uses) {
      funcOp.emitError("cannot determine complex function uses");
      return WalkResult::interrupt();
    }
    for (const auto &use : *uses) {
      auto callOp = dyn_cast<func::CallOp>(use.getUser());
      if (!callOp || callOp.getCalleeAttr() != use.getSymbolRef()) {
        funcOp.emitError("complex function must have only direct calls");
        return WalkResult::interrupt();
      }
      if (failed(verifyComplexSignatureMetadata(callOp))) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

void populateComplexScalarSignatureConversionPatterns(
    const TypeConverter &converter, RewritePatternSet &patterns) {
  patterns.add<FunctionOpConversion, CallOpConversion>(converter,
                                                       patterns.getContext());
}

void addComplexScalarProjection(TypeConverter &converter) {
  converter.addConversion([](Type type) { return type; });
  converter.addConversion([](ComplexType type, SmallVectorImpl<Type> &types) {
    types.append(2, type.getElementType());
    return success();
  });
}

void populateComplexScalarProjectionPatterns(const TypeConverter &converter,
                                             RewritePatternSet &patterns) {
  patterns.add<CreateOpConversion, ComponentOpConversion<complex::ReOp, 0>,
               ComponentOpConversion<complex::ImOp, 1>, ConstantOpConversion,
               SelectOpConversion>(converter, patterns.getContext());
}

} // namespace mlir::iree_compiler
