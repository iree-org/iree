// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <optional>

namespace mlir::iree_compiler::stablehlo {
namespace {

static bool containsTensorTuple(Type type) {
  auto tupleType = dyn_cast<TupleType>(type);
  if (!tupleType) {
    return false;
  }
  for (Type elementType : tupleType.getTypes()) {
    if (isa<RankedTensorType>(elementType) ||
        containsTensorTuple(elementType)) {
      return true;
    }
  }
  return false;
}

static Value buildTuple(Type type, ValueRange leaves, unsigned &nextLeaf,
                        Location loc, OpBuilder &builder) {
  auto tupleType = cast<TupleType>(type);
  SmallVector<Value> elements;
  elements.reserve(tupleType.size());
  for (Type elementType : tupleType.getTypes()) {
    if (containsTensorTuple(elementType)) {
      auto nested = cast<TupleType>(elementType);
      elements.push_back(buildTuple(nested, leaves, nextLeaf, loc, builder));
    } else {
      elements.push_back(leaves[nextLeaf++]);
    }
  }
  return mlir::stablehlo::TupleOp::create(builder, loc, tupleType, elements);
}

static void extractTupleLeaves(Value value, SmallVectorImpl<Value> &leaves,
                               Location loc, OpBuilder &builder) {
  auto tupleType = cast<TupleType>(value.getType());
  for (auto [index, elementType] : llvm::enumerate(tupleType.getTypes())) {
    auto element = mlir::stablehlo::GetTupleElementOp::create(
        builder, loc, elementType, value, builder.getI32IntegerAttr(index));
    if (containsTensorTuple(elementType)) {
      extractTupleLeaves(element.getResult(), leaves, loc, builder);
    } else {
      leaves.push_back(element.getResult());
    }
  }
}

static FailureOr<size_t> getConvertedLeafCount(Type type,
                                               const TypeConverter &converter) {
  SmallVector<Type> converted;
  if (failed(converter.convertType(type, converted))) {
    return failure();
  }
  return converted.size();
}

static FailureOr<size_t> getInputLeafOffset(TypeRange inputTypes,
                                            unsigned inputIndex,
                                            const TypeConverter &converter) {
  if (inputIndex >= inputTypes.size()) {
    return failure();
  }
  size_t offset = 0;
  for (unsigned i = 0; i < inputIndex; ++i) {
    auto leafCount = getConvertedLeafCount(inputTypes[i], converter);
    if (failed(leafCount)) {
      return failure();
    }
    offset += *leafCount;
  }
  return offset;
}

static FailureOr<size_t> getDynamicDimCount(Type type) {
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    size_t count = 0;
    for (Type elementType : tupleType.getTypes()) {
      auto elementCount = getDynamicDimCount(elementType);
      if (failed(elementCount)) {
        return failure();
      }
      count += *elementCount;
    }
    return count;
  }
  if (auto shapedType = dyn_cast<ShapedType>(type)) {
    if (!shapedType.hasRank()) {
      return failure();
    }
    return shapedType.getNumDynamicDims();
  }
  return size_t{0};
}

static LogicalResult
validateResultDimsFunc(func::FuncOp funcOp,
                       SymbolTableCollection &symbolTables) {
  if (!funcOp->hasAttr("iree.abi.result_dims")) {
    return success();
  }
  auto resultDims =
      funcOp->getAttrOfType<SymbolRefAttr>("iree.abi.result_dims");
  if (!resultDims || !funcOp->getAttrOfType<UnitAttr>("iree.abi.streamable")) {
    return funcOp.emitOpError(
        "iree.abi.result_dims requires a symbol reference on a streamable "
        "function");
  }
  auto calculateFunc =
      symbolTables.lookupNearestSymbolFrom<func::FuncOp>(funcOp, resultDims);
  bool hasAllowedVisibility =
      calculateFunc &&
      (calculateFunc.isPrivate() ||
       calculateFunc.getVisibility() == SymbolTable::Visibility::Nested);
  if (!hasAllowedVisibility || calculateFunc.isExternal()) {
    return funcOp.emitOpError(
        "iree.abi.result_dims must reference a private defined function");
  }
  if (calculateFunc.getArgumentTypes() != funcOp.getArgumentTypes()) {
    return calculateFunc.emitOpError(
        "iree.abi.result_dims helper arguments must match the streamable "
        "function signature exactly");
  }
  size_t requiredResultDims = 0;
  for (Type resultType : funcOp.getResultTypes()) {
    auto resultDimsCount = getDynamicDimCount(resultType);
    if (failed(resultDimsCount)) {
      return funcOp.emitOpError(
          "cannot derive result dimensions from an unranked result");
    }
    requiredResultDims += *resultDimsCount;
  }
  if (calculateFunc.getNumResults() != requiredResultDims ||
      !llvm::all_of(calculateFunc.getResultTypes(),
                    [](Type type) { return type.isIndex(); })) {
    return calculateFunc.emitOpError()
           << "iree.abi.result_dims helper must return " << requiredResultDims
           << " index values in tensor leaf/dimension order";
  }
  return success();
}

static bool isSupportedTupleResultAttrs(DictionaryAttr attrs) {
  if (!attrs || attrs.empty()) {
    return true;
  }
  auto tied = attrs.getAs<IntegerAttr>("iree.abi.tied");
  return attrs.size() == 1 && tied && tied.getType().isSignlessInteger(64);
}

static LogicalResult validateTupleResultTie(func::FuncOp funcOp,
                                            unsigned resultIndex) {
  Type resultType = funcOp.getResultTypes()[resultIndex];
  DictionaryAttr attrs = funcOp.getResultAttrDict(resultIndex);
  auto tied = attrs ? attrs.getAs<IntegerAttr>("iree.abi.tied") : IntegerAttr{};
  if (containsTensorTuple(resultType) && !isSupportedTupleResultAttrs(attrs)) {
    return funcOp.emitError("unsupported attributes on tuple function result; "
                            "only iree.abi.tied is supported");
  }
  if (!tied) {
    return success();
  }
  if (!tied.getType().isSignlessInteger(64)) {
    return funcOp.emitError("iree.abi.tied must be an i64 attribute");
  }
  int64_t operandIndex = tied.getInt();
  if (operandIndex < 0 ||
      operandIndex >= static_cast<int64_t>(funcOp.getNumArguments()) ||
      funcOp.getArgumentTypes()[operandIndex] != resultType) {
    return funcOp.emitError("iree.abi.tied must reference an operand with the "
                            "same result type");
  }
  return success();
}

static FailureOr<ArrayAttr>
expandFuncResultAttrs(func::FuncOp funcOp, const TypeConverter &converter,
                      OpBuilder &builder) {
  SmallVector<Attribute> expanded;
  for (auto [resultIndex, type] : llvm::enumerate(funcOp.getResultTypes())) {
    DictionaryAttr attrs = funcOp.getResultAttrDict(resultIndex);
    auto leafCount = getConvertedLeafCount(type, converter);
    if (failed(leafCount)) {
      return failure();
    }
    if (!containsTensorTuple(type)) {
      if (attrs) {
        auto tied = attrs.getAs<IntegerAttr>("iree.abi.tied");
        if (tied) {
          auto offset = getInputLeafOffset(funcOp.getArgumentTypes(),
                                           tied.getInt(), converter);
          if (failed(offset)) {
            return failure();
          }
          NamedAttrList remapped(attrs);
          remapped.set("iree.abi.tied", builder.getI64IntegerAttr(*offset));
          attrs = DictionaryAttr::get(builder.getContext(), remapped);
        }
      }
      expanded.push_back(attrs ? attrs : builder.getDictionaryAttr({}));
      continue;
    }
    if (!attrs || attrs.empty()) {
      expanded.append(*leafCount, builder.getDictionaryAttr({}));
      continue;
    }
    auto tied = attrs.getAs<IntegerAttr>("iree.abi.tied");
    auto offset =
        getInputLeafOffset(funcOp.getArgumentTypes(), tied.getInt(), converter);
    if (failed(offset)) {
      return failure();
    }
    SmallVector<Type> leaves;
    if (failed(converter.convertType(type, leaves)) ||
        leaves.size() != *leafCount) {
      return failure();
    }
    for (size_t i = 0; i < *leafCount; ++i) {
      auto leafTied = builder.getI64IntegerAttr(*offset + i);
      expanded.push_back(builder.getDictionaryAttr(
          {builder.getNamedAttr("iree.abi.tied", leafTied)}));
    }
  }
  return builder.getArrayAttr(expanded);
}

static FailureOr<ArrayAttr> expandCallValueAttrs(ArrayAttr attrs,
                                                 TypeRange types,
                                                 const TypeConverter &converter,
                                                 MLIRContext *context) {
  if (!attrs) {
    return ArrayAttr{};
  }
  if (attrs.size() != types.size()) {
    return failure();
  }
  SmallVector<Attribute> expanded;
  for (auto [type, attribute] : llvm::zip_equal(types, attrs)) {
    auto dictionary = dyn_cast<DictionaryAttr>(attribute);
    if (!dictionary) {
      return failure();
    }
    auto leafCount = getConvertedLeafCount(type, converter);
    if (failed(leafCount) ||
        (containsTensorTuple(type) && !dictionary.empty())) {
      return failure();
    }
    expanded.append(*leafCount, dictionary);
  }
  return ArrayAttr::get(context, expanded);
}

static FailureOr<ArrayAttr> expandCallTies(func::CallOp callOp,
                                           func::FuncOp callee,
                                           const TypeConverter &converter,
                                           MLIRContext *context) {
  auto callTies = callOp->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  if (callOp->hasAttr("iree.abi.tied_operands") && !callTies) {
    return failure();
  }
  if (callTies && callTies.size() != callee.getNumResults()) {
    return failure();
  }
  SmallVector<Attribute> expanded;
  for (unsigned resultIndex = 0; resultIndex < callee.getNumResults();
       ++resultIndex) {
    Type resultType = callee.getResultTypes()[resultIndex];
    int64_t calleeTie = -1;
    if (auto tie = callee.getResultAttrOfType<IntegerAttr>(resultIndex,
                                                           "iree.abi.tied")) {
      calleeTie = tie.getInt();
    }
    int64_t callTie = calleeTie;
    if (callTies) {
      auto attr = dyn_cast<IntegerAttr>(callTies[resultIndex]);
      if (!attr || !attr.getType().isIndex()) {
        return failure();
      }
      callTie = attr.getInt();
      if (callTie != calleeTie) {
        return failure();
      }
    }
    if (callTie < -1 ||
        callTie >= static_cast<int64_t>(callOp.getNumOperands())) {
      return failure();
    }
    auto leafCount = getConvertedLeafCount(resultType, converter);
    if (failed(leafCount)) {
      return failure();
    }
    if (callTie < 0) {
      expanded.append(*leafCount,
                      IntegerAttr::get(IndexType::get(context), callTie));
      continue;
    }
    if (callTie >= static_cast<int64_t>(callOp.getNumOperands()) ||
        callOp.getOperand(callTie).getType() != resultType) {
      return failure();
    }
    auto offset =
        getInputLeafOffset(callOp.getOperandTypes(), callTie, converter);
    if (failed(offset)) {
      return failure();
    }
    if (containsTensorTuple(resultType)) {
      for (size_t i = 0; i < *leafCount; ++i) {
        expanded.push_back(
            IntegerAttr::get(IndexType::get(context), *offset + i));
      }
    } else {
      expanded.push_back(IntegerAttr::get(IndexType::get(context), *offset));
    }
  }
  if (!callTies && llvm::all_of(expanded, [](Attribute attr) {
        return cast<IntegerAttr>(attr).getInt() == -1;
      })) {
    return ArrayAttr{};
  }
  return ArrayAttr::get(context, expanded);
}

struct TupleOpConversion final : OpConversionPattern<mlir::stablehlo::TupleOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::TupleOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!containsTensorTuple(op.getType())) {
      return failure();
    }
    SmallVector<Value> leaves;
    for (ValueRange values : adaptor.getVal()) {
      llvm::append_range(leaves, values);
    }
    rewriter.replaceOpWithMultiple(op, {leaves});
    return success();
  }
};

struct GetTupleElementOpConversion final
    : OpConversionPattern<mlir::stablehlo::GetTupleElementOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::GetTupleElementOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tupleType = dyn_cast<TupleType>(op.getOperand().getType());
    if (!tupleType || !containsTensorTuple(tupleType)) {
      return failure();
    }
    const TypeConverter &converter = *getTypeConverter();
    size_t offset = 0;
    for (int64_t i = 0; i < op.getIndex(); ++i) {
      SmallVector<Type> converted;
      if (failed(converter.convertType(tupleType.getType(i), converted))) {
        return failure();
      }
      offset += converted.size();
    }
    SmallVector<Type> selectedTypes;
    if (failed(converter.convertType(tupleType.getType(op.getIndex()),
                                     selectedTypes))) {
      return failure();
    }
    ValueRange values = adaptor.getOperand();
    if (offset + selectedTypes.size() > values.size()) {
      return failure();
    }
    rewriter.replaceOpWithMultiple(
        op, {values.slice(offset, selectedTypes.size())});
    return success();
  }
};

struct CallOpConversion final : OpConversionPattern<func::CallOp> {
  using OpConversionPattern<func::CallOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    SmallVector<Type> resultTypes;
    SmallVector<size_t> resultCounts;
    size_t flattenedResultCount = 0;
    for (Type resultType : op.getResultTypes()) {
      if (failed(converter.convertTypes(resultType, resultTypes))) {
        return failure();
      }
      resultCounts.push_back(resultTypes.size() - flattenedResultCount);
      flattenedResultCount = resultTypes.size();
    }

    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    auto newOp = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                      resultTypes, operands);
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    if (auto argAttrs = op.getArgAttrsAttr()) {
      newOp.setArgAttrsAttr(argAttrs);
    }
    if (auto resAttrs = op.getResAttrsAttr()) {
      newOp.setResAttrsAttr(resAttrs);
    }
    if (auto noInline = op.getNoInlineAttr()) {
      newOp.setNoInlineAttr(noInline);
    }
    SmallVector<ValueRange> replacements;
    size_t offset = 0;
    for (size_t count : resultCounts) {
      replacements.push_back(newOp->getResults().slice(offset, count));
      offset += count;
    }
    rewriter.replaceOpWithMultiple(op, replacements);
    return success();
  }
};

static FailureOr<ArrayAttr>
expandEmptyTupleAttrs(ArrayAttr attributes, TypeRange types,
                      const TypeConverter &converter) {
  if (!attributes) {
    return ArrayAttr{};
  }
  SmallVector<Attribute> expanded;
  for (auto [type, attribute] : llvm::zip_equal(types, attributes)) {
    SmallVector<Type> converted;
    if (failed(converter.convertType(type, converted))) {
      return failure();
    }
    expanded.append(converted.size(), attribute);
  }
  return ArrayAttr::get(attributes.getContext(), expanded);
}

struct FuncOpConversion final : OpConversionPattern<func::FuncOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPrivate() &&
        op.getVisibility() != SymbolTable::Visibility::Nested) {
      return failure();
    }
    const TypeConverter &converter = *getTypeConverter();
    FunctionType type = op.getFunctionType();
    TypeConverter::SignatureConversion signature(type.getNumInputs());
    SmallVector<Type> results;
    if (failed(converter.convertSignatureArgs(type.getInputs(), signature)) ||
        failed(converter.convertTypes(type.getResults(), results))) {
      return failure();
    }
    auto argAttrs =
        expandEmptyTupleAttrs(op.getAllArgAttrs(), type.getInputs(), converter);
    auto resultAttrs = expandFuncResultAttrs(op, converter, rewriter);
    if (failed(argAttrs) || failed(resultAttrs) ||
        (!op.isExternal() && failed(rewriter.convertRegionTypes(
                                 &op.getBody(), converter, &signature)))) {
      return failure();
    }
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(
          rewriter.getFunctionType(signature.getConvertedTypes(), results));
      if (*argAttrs) {
        op.setAllArgAttrs(*argAttrs);
      }
      if (*resultAttrs) {
        op.setAllResultAttrs(*resultAttrs);
      }
    });
    return success();
  }
};

using SelectedFunctions = llvm::SmallDenseSet<Operation *>;

static bool isPrivateOrNested(func::FuncOp funcOp) {
  return funcOp.isPrivate() ||
         funcOp.getVisibility() == SymbolTable::Visibility::Nested;
}

static bool isConstructedTuple(Value value) {
  auto tupleType = dyn_cast<TupleType>(value.getType());
  if (!tupleType) {
    return true;
  }
  auto tupleOp = value.getDefiningOp<mlir::stablehlo::TupleOp>();
  if (!tupleOp || tupleOp.getNumOperands() != tupleType.size()) {
    return false;
  }
  return llvm::all_of(tupleOp.getOperands(), isConstructedTuple);
}

static SelectedFunctions
findSelectedFunctions(ModuleOp module, llvm::ArrayRef<std::string> names,
                      bool selectPlacedFunctions) {
  SelectedFunctions selected;
  if (names.empty() && !selectPlacedFunctions) {
    return selected;
  }
  SymbolTableCollection symbolTables;
  SmallVector<func::FuncOp> functions;
  module.walk([&](func::FuncOp funcOp) {
    functions.push_back(funcOp);
    // Placed functions are called no_inline, so their tuple boundaries stay.
    if (selectPlacedFunctions && funcOp->hasAttr("stream.affinity")) {
      selected.insert(funcOp.getOperation());
    }
    funcOp.walk([&](mlir::stablehlo::CustomCallOp callOp) {
      if (!llvm::is_contained(names, callOp.getCallTargetName())) {
        return;
      }
      selected.insert(funcOp.getOperation());
    });
  });

  auto getCalls = [&](func::FuncOp funcOp,
                      SmallVectorImpl<func::FuncOp> &callees) {
    funcOp.walk([&](func::CallOp callOp) {
      auto callee = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
          callOp, callOp.getCalleeAttr());
      if (callee) {
        callees.push_back(callee);
      }
    });
    if (auto resultDims =
            funcOp->getAttrOfType<SymbolRefAttr>("iree.abi.result_dims")) {
      auto calculateFunc = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
          funcOp, resultDims);
      if (calculateFunc) {
        callees.push_back(calculateFunc);
      }
    }
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (func::FuncOp funcOp : functions) {
      if (selected.contains(funcOp.getOperation())) {
        SmallVector<func::FuncOp> callees;
        getCalls(funcOp, callees);
        for (func::FuncOp callee : callees) {
          if (isPrivateOrNested(callee) &&
              selected.insert(callee.getOperation()).second) {
            changed = true;
          }
        }
        continue;
      }
      SmallVector<func::FuncOp> callees;
      getCalls(funcOp, callees);
      bool callsSelected = llvm::any_of(callees, [&](func::FuncOp callee) {
        return selected.contains(callee.getOperation());
      });
      if (callsSelected) {
        selected.insert(funcOp.getOperation());
        changed = true;
      }
    }
  }
  auto requiresNormalization = [&](func::FuncOp funcOp) {
    // Public tuple signatures define an external ABI. Keep them on the
    // existing target path; only a private tuple carrier can justify
    // normalizing its connected call component.
    if (!isPrivateOrNested(funcOp)) {
      return false;
    }
    auto hasTupleSignature = [&](TypeRange types) {
      return llvm::any_of(types, containsTensorTuple);
    };
    if (hasTupleSignature(funcOp.getFunctionType().getInputs()) ||
        hasTupleSignature(funcOp.getFunctionType().getResults())) {
      return true;
    }
    bool hasOpaqueTupleCarrier = false;
    funcOp.walk([&](Block *block) {
      for (BlockArgument arg : block->getArguments()) {
        hasOpaqueTupleCarrier |= containsTensorTuple(arg.getType());
      }
    });
    funcOp.walk([&](Operation *nestedOp) {
      if (isa<mlir::stablehlo::TupleOp>(nestedOp)) {
        return;
      }
      for (Value operand : nestedOp->getOperands()) {
        hasOpaqueTupleCarrier |= containsTensorTuple(operand.getType()) &&
                                 !isConstructedTuple(operand);
      }
      for (Value result : nestedOp->getResults()) {
        hasOpaqueTupleCarrier |= containsTensorTuple(result.getType());
      }
    });
    return hasOpaqueTupleCarrier;
  };
  if (!llvm::any_of(selected, [&](Operation *op) {
        return requiresNormalization(cast<func::FuncOp>(op));
      })) {
    selected.clear();
  }
  return selected;
}

static bool isInSelectedFunction(Operation *op,
                                 const SelectedFunctions &selected) {
  auto funcOp = op->getParentOfType<func::FuncOp>();
  return funcOp && selected.contains(funcOp.getOperation());
}

static LogicalResult preflight(ModuleOp module,
                               const SelectedFunctions &selected) {
  SymbolTableCollection symbolTables;
  WalkResult result = module.walk([&](func::FuncOp funcOp) {
    if (!selected.contains(funcOp.getOperation())) {
      return WalkResult::advance();
    }
    FunctionType type = funcOp.getFunctionType();
    bool hasTuple = llvm::any_of(type.getInputs(), containsTensorTuple) ||
                    llvm::any_of(type.getResults(), containsTensorTuple);
    if (!hasTuple) {
      return WalkResult::advance();
    }
    if (!isPrivateOrNested(funcOp) ||
        (funcOp.isExternal() &&
         !funcOp->getAttrOfType<UnitAttr>("iree.abi.streamable"))) {
      funcOp.emitError("tuple tensor values at public or external function "
                       "boundaries require a private streamable declaration");
      return WalkResult::interrupt();
    }
    for (auto [index, inputType] : llvm::enumerate(type.getInputs())) {
      DictionaryAttr attrs = funcOp.getArgAttrDict(index);
      if (containsTensorTuple(inputType) && attrs && !attrs.empty()) {
        funcOp.emitError("nonempty attributes on tuple function arguments are "
                         "unsupported");
        return WalkResult::interrupt();
      }
    }
    for (auto [index, resultType] : llvm::enumerate(type.getResults())) {
      if (failed(validateTupleResultTie(funcOp, index))) {
        return WalkResult::interrupt();
      }
    }
    if (failed(validateResultDimsFunc(funcOp, symbolTables))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  WalkResult resultDimsResult = module.walk([&](func::FuncOp funcOp) {
    if (!selected.contains(funcOp.getOperation()) ||
        !funcOp->hasAttr("iree.abi.result_dims")) {
      return WalkResult::advance();
    }
    if (failed(validateResultDimsFunc(funcOp, symbolTables))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (resultDimsResult.wasInterrupted()) {
    return failure();
  }
  WalkResult externalCallerResult = module.walk([&](func::CallOp callOp) {
    auto callee = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
        callOp, callOp.getCalleeAttr());
    if (!callee || !selected.contains(callee.getOperation()) ||
        isInSelectedFunction(callOp, selected)) {
      return WalkResult::advance();
    }
    FunctionType type = callee.getFunctionType();
    bool hasTuple = llvm::any_of(type.getInputs(), containsTensorTuple) ||
                    llvm::any_of(type.getResults(), containsTensorTuple);
    if (!hasTuple) {
      return WalkResult::advance();
    }
    callOp.emitError("tuple helper has a caller outside the private "
                     "normalization closure");
    return WalkResult::interrupt();
  });
  if (externalCallerResult.wasInterrupted()) {
    return failure();
  }
  WalkResult callResult = module.walk([&](func::CallOp callOp) {
    if (!isInSelectedFunction(callOp, selected)) {
      return WalkResult::advance();
    }
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        callOp, callOp.getCalleeAttr());
    if (!callee) {
      return WalkResult::advance();
    }
    if (!selected.contains(callee.getOperation())) {
      FunctionType type = callee.getFunctionType();
      bool hasTuple = llvm::any_of(type.getInputs(), containsTensorTuple) ||
                      llvm::any_of(type.getResults(), containsTensorTuple);
      if (!hasTuple) {
        return WalkResult::advance();
      }
      callOp.emitError("calls to public or external tuple function boundaries "
                       "are unsupported");
      return WalkResult::interrupt();
    }

    auto checkTupleAttrs = [&](ArrayAttr attrs, TypeRange types,
                               StringRef attrName) {
      if (!attrs) {
        return success();
      }
      if (attrs.size() != types.size()) {
        callOp.emitError() << attrName
                           << " count does not match the call signature";
        return failure();
      }
      for (auto [type, attr] : llvm::zip_equal(types, attrs)) {
        auto dictionary = dyn_cast<DictionaryAttr>(attr);
        if (!dictionary || (containsTensorTuple(type) && !dictionary.empty())) {
          callOp.emitError("nonempty attributes on tuple call values are "
                           "unsupported");
          return failure();
        }
      }
      return success();
    };
    if (failed(checkTupleAttrs(callOp.getArgAttrsAttr(),
                               callOp.getOperandTypes(), "arg_attrs")) ||
        failed(checkTupleAttrs(callOp.getResAttrsAttr(),
                               callOp.getResultTypes(), "res_attrs"))) {
      return WalkResult::interrupt();
    }
    auto callTies = callOp->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
    if (callOp->hasAttr("iree.abi.tied_operands") && !callTies) {
      callOp.emitError("iree.abi.tied_operands must be an IndexArrayAttr");
      return WalkResult::interrupt();
    }
    if (callTies && callTies.size() != callee.getNumResults()) {
      callOp.emitError("iree.abi.tied_operands count does not match the call "
                       "result count");
      return WalkResult::interrupt();
    }
    for (unsigned resultIndex = 0; resultIndex < callee.getNumResults();
         ++resultIndex) {
      int64_t calleeTie = -1;
      if (auto tie = callee.getResultAttrOfType<IntegerAttr>(resultIndex,
                                                             "iree.abi.tied")) {
        calleeTie = tie.getInt();
      }
      int64_t callTie = calleeTie;
      if (callTies) {
        auto attr = dyn_cast<IntegerAttr>(callTies[resultIndex]);
        if (!attr || !attr.getType().isIndex()) {
          callOp.emitError("iree.abi.tied_operands must be an IndexArrayAttr");
          return WalkResult::interrupt();
        }
        callTie = attr.getInt();
        if (callTie != calleeTie) {
          callOp.emitError("call tie does not match callee result tie");
          return WalkResult::interrupt();
        }
      }
      if (callTie < -1 ||
          callTie >= static_cast<int64_t>(callOp.getNumOperands())) {
        callOp.emitError("iree.abi.tied_operands contains an invalid operand "
                         "index");
        return WalkResult::interrupt();
      }
      Type resultType = callee.getResultTypes()[resultIndex];
      if (callTie >= 0 && callOp.getOperand(callTie).getType() != resultType) {
        callOp.emitError("tied result requires an operand with the same type");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (callResult.wasInterrupted()) {
    return failure();
  }
  return success();
}

class NormalizeStableHLOPrivateTuplesPass final
    : public PassWrapper<NormalizeStableHLOPrivateTuplesPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      NormalizeStableHLOPrivateTuplesPass)

  explicit NormalizeStableHLOPrivateTuplesPass(
      std::vector<std::string> targetNames)
      : targetNames(std::move(targetNames)) {}

  std::vector<std::string> targetNames;

  void getDependentDialects(DialectRegistry &registry) const override {
    registerStableHLOPrivateTupleDialects(registry);
  }

  void runOnOperation() override {
    if (failed(normalize(getOperation(), targetNames,
                         /*selectPlacedFunctions=*/false))) {
      signalPassFailure();
    }
  }

  static LogicalResult normalize(ModuleOp module,
                                 llvm::ArrayRef<std::string> targetNames,
                                 bool selectPlacedFunctions) {
    SelectedFunctions selected =
        findSelectedFunctions(module, targetNames, selectPlacedFunctions);
    if (selected.empty()) {
      return success();
    }
    if (failed(preflight(module, selected))) {
      return failure();
    }
    MLIRContext *context = module.getContext();

    TypeConverter converter;
    converter.addConversion([](Type type) { return type; });
    converter.addConversion(
        [&](TupleType type,
            SmallVectorImpl<Type> &converted) -> std::optional<LogicalResult> {
          if (!containsTensorTuple(type)) {
            return std::nullopt;
          }
          for (Type elementType : type.getTypes()) {
            if (failed(converter.convertType(elementType, converted))) {
              return failure();
            }
          }
          return success();
        });
    converter.addSourceMaterialization([&](OpBuilder &builder, Type resultType,
                                           ValueRange inputs,
                                           Location loc) -> Value {
      auto tupleType = dyn_cast<TupleType>(resultType);
      if (!tupleType || !containsTensorTuple(tupleType)) {
        return Value();
      }
      auto leafCount = getConvertedLeafCount(tupleType, converter);
      if (failed(leafCount) || inputs.size() != *leafCount) {
        return Value();
      }
      SmallVector<Type> convertedTypes;
      if (failed(converter.convertType(tupleType, convertedTypes))) {
        return Value();
      }
      for (auto [input, convertedType] :
           llvm::zip_equal(inputs, convertedTypes)) {
        if (input.getType() != convertedType) {
          return Value();
        }
      }
      unsigned next = 0;
      Value value = buildTuple(tupleType, inputs, next, loc, builder);
      return value;
    });
    converter.addTargetMaterialization(
        [&](OpBuilder &builder, TypeRange resultTypes, ValueRange inputs,
            Location loc, Type originalType) -> SmallVector<Value> {
          auto tupleType = dyn_cast<TupleType>(originalType);
          if (!tupleType || !containsTensorTuple(tupleType) ||
              inputs.size() != 1 || inputs.front().getType() != originalType) {
            return {};
          }
          SmallVector<Type> convertedTypes;
          if (failed(converter.convertType(originalType, convertedTypes))) {
            return {};
          }
          // Materialization requests should be exactly the converter's leaf
          // types; this catches malformed requests before emitting GTEs.
          if (!llvm::equal(resultTypes, convertedTypes)) {
            return {};
          }
          SmallVector<Value> leaves;
          extractTupleLeaves(inputs.front(), leaves, loc, builder);
          if (leaves.size() != resultTypes.size()) {
            return {};
          }
          for (auto [leaf, resultType] : llvm::zip_equal(leaves, resultTypes)) {
            if (leaf.getType() != resultType) {
              return {};
            }
          }
          return leaves;
        });

    struct CallAttrExpansion {
      func::CallOp callOp;
      ArrayAttr argAttrs;
      ArrayAttr resAttrs;
      ArrayAttr tiedOperands;
    };
    SmallVector<CallAttrExpansion> callAttrExpansions;
    bool callAttrExpansionFailed = false;
    module.walk([&](func::CallOp callOp) {
      if (!isInSelectedFunction(callOp, selected)) {
        return;
      }
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          callOp, callOp.getCalleeAttr());
      if (!callee || !selected.contains(callee.getOperation())) {
        return;
      }
      FunctionType calleeType = callee.getFunctionType();
      bool hasTuple =
          llvm::any_of(calleeType.getInputs(), containsTensorTuple) ||
          llvm::any_of(calleeType.getResults(), containsTensorTuple);
      if (!hasTuple) {
        return;
      }
      auto argAttrs =
          expandCallValueAttrs(callOp.getArgAttrsAttr(),
                               callOp.getOperandTypes(), converter, context);
      auto resAttrs =
          expandCallValueAttrs(callOp.getResAttrsAttr(),
                               callOp.getResultTypes(), converter, context);
      auto ties = expandCallTies(callOp, callee, converter, context);
      if (failed(argAttrs) || failed(resAttrs) || failed(ties)) {
        callOp.emitError("failed to expand tuple call metadata");
        callAttrExpansionFailed = true;
        return;
      }
      callAttrExpansions.push_back({callOp, *argAttrs, *resAttrs, *ties});
    });
    if (callAttrExpansionFailed) {
      return failure();
    }
    for (auto &expansion : callAttrExpansions) {
      if (expansion.argAttrs) {
        expansion.callOp->setAttr("arg_attrs", expansion.argAttrs);
      }
      if (expansion.resAttrs) {
        expansion.callOp->setAttr("res_attrs", expansion.resAttrs);
      }
      if (expansion.tiedOperands) {
        expansion.callOp->setAttr("iree.abi.tied_operands",
                                  expansion.tiedOperands);
      }
    }

    RewritePatternSet patterns(context);
    ConversionTarget target(*context);
    target.addLegalOp<mlir::stablehlo::CustomCallOp>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      if (!selected.contains(op.getOperation())) {
        return true;
      }
      return converter.isSignatureLegal(op.getFunctionType()) &&
             converter.isLegal(&op.getBody());
    });
    auto isOutsideOrLegal = [&](Operation *op) -> std::optional<bool> {
      if (!isInSelectedFunction(op, selected)) {
        return true;
      }
      return converter.isLegal(op);
    };
    target.addDynamicallyLegalOp<func::CallOp>(isOutsideOrLegal);
    target.addDynamicallyLegalOp<func::ReturnOp>(isOutsideOrLegal);
    target.addDynamicallyLegalOp<mlir::stablehlo::TupleOp>(isOutsideOrLegal);
    target.addDynamicallyLegalOp<mlir::stablehlo::GetTupleElementOp>(
        isOutsideOrLegal);
    target.addDynamicallyLegalDialect<cf::ControlFlowDialect>(isOutsideOrLegal);
    target.addDynamicallyLegalDialect<scf::SCFDialect>(isOutsideOrLegal);
    auto isOutsideOrRegionLegal = [&](Operation *op) -> std::optional<bool> {
      if (!isInSelectedFunction(op, selected)) {
        return true;
      }
      if (!converter.isLegal(op)) {
        return false;
      }
      return llvm::all_of(op->getRegions(), [&](Region &region) {
        return converter.isLegal(&region);
      });
    };
    target.addDynamicallyLegalOp<cf::BranchOp, cf::CondBranchOp, cf::SwitchOp>(
        isOutsideOrRegionLegal);
    target.addDynamicallyLegalOp<scf::ForOp, scf::IfOp, scf::IndexSwitchOp,
                                 scf::WhileOp, scf::ConditionOp, scf::YieldOp>(
        isOutsideOrRegionLegal);
    target.markUnknownOpDynamicallyLegal([&](Operation *op) {
      if (!isInSelectedFunction(op, selected)) {
        return true;
      }
      return converter.isLegal(op) &&
             llvm::all_of(op->getRegions(), [&](Region &region) {
               return converter.isLegal(&region);
             });
    });
    patterns.add<TupleOpConversion, GetTupleElementOpConversion,
                 FuncOpConversion, CallOpConversion>(converter, context);
    populateReturnOpTypeConversionPattern(patterns, converter);
    scf::populateSCFStructuralTypeConversions(converter, patterns);
    cf::populateCFStructuralTypeConversions(converter, patterns);
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      return failure();
    }
    return success();
  }
};

} // namespace

std::unique_ptr<Pass> createNormalizeStableHLOPrivateTuplesPass(
    std::vector<std::string> targetNames) {
  return std::make_unique<NormalizeStableHLOPrivateTuplesPass>(
      std::move(targetNames));
}

LogicalResult
normalizeStableHLOPrivateTuples(ModuleOp module,
                                llvm::ArrayRef<std::string> targetNames) {
  return NormalizeStableHLOPrivateTuplesPass::normalize(
      module, targetNames, /*selectPlacedFunctions=*/false);
}

LogicalResult normalizeStableHLOPlacedFunctionTuples(ModuleOp module) {
  return NormalizeStableHLOPrivateTuplesPass::normalize(
      module, /*targetNames=*/{}, /*selectPlacedFunctions=*/true);
}

void registerStableHLOPrivateTupleDialects(DialectRegistry &registry) {
  registry.insert<cf::ControlFlowDialect, func::FuncDialect, scf::SCFDialect,
                  mlir::stablehlo::StablehloDialect>();
}

namespace {

struct FlattenTupleOp final : OpConversionPattern<mlir::stablehlo::TupleOp> {
  FlattenTupleOp(const TypeConverter &converter, MLIRContext *context,
                 std::function<bool(Type)> flattens)
      : OpConversionPattern(converter, context), flattens(std::move(flattens)) {
  }
  LogicalResult
  matchAndRewrite(mlir::stablehlo::TupleOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!flattens(op.getType())) {
      return failure();
    }
    SmallVector<Value> values;
    for (ValueRange elements : adaptor.getVal()) {
      llvm::append_range(values, elements);
    }
    rewriter.replaceOpWithMultiple(op, {values});
    return success();
  }
  std::function<bool(Type)> flattens;
};

struct FlattenGetTupleElementOp final
    : OpConversionPattern<mlir::stablehlo::GetTupleElementOp> {
  FlattenGetTupleElementOp(const TypeConverter &converter, MLIRContext *context,
                           std::function<bool(Type)> flattens)
      : OpConversionPattern(converter, context), flattens(std::move(flattens)) {
  }
  LogicalResult
  matchAndRewrite(mlir::stablehlo::GetTupleElementOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tupleType = dyn_cast<TupleType>(op.getOperand().getType());
    if (!tupleType || !flattens(tupleType) || op.getIndex() < 0 ||
        op.getIndex() >= tupleType.size()) {
      return failure();
    }
    const TypeConverter &converter = *getTypeConverter();
    size_t offset = 0;
    SmallVector<Type> converted;
    for (int64_t i = 0; i < op.getIndex(); ++i) {
      converted.clear();
      if (failed(converter.convertType(tupleType.getType(i), converted))) {
        return failure();
      }
      offset += converted.size();
    }
    converted.clear();
    if (failed(converter.convertType(tupleType.getType(op.getIndex()),
                                     converted))) {
      return failure();
    }
    ValueRange values = adaptor.getOperand();
    if (offset + converted.size() > values.size()) {
      return failure();
    }
    rewriter.replaceOpWithMultiple(op,
                                   {values.slice(offset, converted.size())});
    return success();
  }
  std::function<bool(Type)> flattens;
};

struct ConvertFuncSignature final : OpConversionPattern<func::FuncOp> {
  ConvertFuncSignature(const TypeConverter &converter, MLIRContext *context,
                       SlotAttrConversion argAttrs,
                       SlotAttrConversion resultAttrs)
      : OpConversionPattern(converter, context), argAttrs(std::move(argAttrs)),
        resultAttrs(std::move(resultAttrs)) {}
  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    FunctionType type = op.getFunctionType();
    TypeConverter::SignatureConversion signature(type.getNumInputs());
    SmallVector<Type> results;
    if (failed(converter.convertSignatureArgs(type.getInputs(), signature)) ||
        failed(converter.convertTypes(type.getResults(), results))) {
      return failure();
    }
    FailureOr<ArrayAttr> newArgAttrs =
        argAttrs ? argAttrs(op, converter) : FailureOr<ArrayAttr>(ArrayAttr());
    FailureOr<ArrayAttr> newResultAttrs =
        resultAttrs ? resultAttrs(op, converter)
                    : FailureOr<ArrayAttr>(ArrayAttr());
    if (failed(newArgAttrs) || failed(newResultAttrs) ||
        (!op.isExternal() && failed(rewriter.convertRegionTypes(
                                 &op.getBody(), converter, &signature)))) {
      return failure();
    }
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(
          rewriter.getFunctionType(signature.getConvertedTypes(), results));
      if (*newArgAttrs) {
        op.setAllArgAttrs(*newArgAttrs);
      }
      if (*newResultAttrs) {
        op.setAllResultAttrs(*newResultAttrs);
      }
    });
    return success();
  }
  SlotAttrConversion argAttrs;
  SlotAttrConversion resultAttrs;
};

} // namespace

void populateTupleFlatteningPatterns(const TypeConverter &converter,
                                     RewritePatternSet &patterns,
                                     std::function<bool(Type)> flattens,
                                     SlotAttrConversion argAttrs,
                                     SlotAttrConversion resultAttrs) {
  MLIRContext *context = patterns.getContext();
  patterns.add<FlattenTupleOp>(converter, context, flattens);
  patterns.add<FlattenGetTupleElementOp>(converter, context, flattens);
  patterns.add<ConvertFuncSignature>(converter, context, std::move(argAttrs),
                                     std::move(resultAttrs));
}

Value buildTupleFromLeaves(Type type, ValueRange leaves, size_t &nextLeaf,
                           Location loc, OpBuilder &builder) {
  auto tupleType = dyn_cast<TupleType>(type);
  if (!tupleType) {
    return leaves[nextLeaf++];
  }
  SmallVector<Value> elements;
  elements.reserve(tupleType.size());
  for (Type elementType : tupleType.getTypes()) {
    elements.push_back(
        buildTupleFromLeaves(elementType, leaves, nextLeaf, loc, builder));
  }
  return mlir::stablehlo::TupleOp::create(builder, loc, tupleType, elements)
      .getResult();
}

} // namespace mlir::iree_compiler::stablehlo
