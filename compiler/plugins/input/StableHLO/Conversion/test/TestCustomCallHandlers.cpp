// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/test/TestCustomCallHandlers.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOCustomCallMetadata.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

namespace mlir::iree_compiler::stablehlo::test {

TargetRegistry::CustomCallHandler
makeEffectfulScalarHandler(std::string callee, bool returnsValue,
                           StringRef abiModel) {
  return [callee = std::move(callee), returnsValue, abiModel = abiModel.str()](
             mlir::stablehlo::CustomCallOp op,
             PatternRewriter &rewriter) -> LogicalResult {
    auto fail = [&](StringRef message) {
      return rewriter.notifyMatchFailure(op, message);
    };
    if (!op.getHasSideEffect() || !hasEmptyCustomCallMetadata(op) ||
        !op.getOutputOperandAliases().empty()) {
      return fail("unsupported effectful custom-call metadata");
    }
    auto scalarTensor = RankedTensorType::get({}, rewriter.getI32Type());
    if (op.getNumOperands() != 1 ||
        op.getOperand(0).getType() != scalarTensor ||
        (returnsValue ? (op.getNumResults() != 1 ||
                         op.getResult(0).getType() != scalarTensor)
                      : op.getNumResults() != 0)) {
      return fail("expected exact scalar i32 signature");
    }

    Operation *symbolTable = SymbolTable::getNearestSymbolTable(op);
    if (!symbolTable) {
      return fail("custom call is outside a symbol table");
    }
    Operation *existingSymbol =
        SymbolTable::lookupSymbolIn(symbolTable, callee);
    auto existing = dyn_cast_if_present<func::FuncOp>(existingSymbol);
    if (existingSymbol && !existing) {
      return fail("callee symbol conflicts with a non-function");
    }
    FunctionType functionType = rewriter.getFunctionType(
        {rewriter.getI32Type()},
        returnsValue ? TypeRange{rewriter.getI32Type()} : TypeRange{});
    if (existing &&
        (!existing.isDeclaration() || !existing.isPrivate() ||
         existing.getFunctionType() != functionType ||
         existing->hasAttr("iree.abi.streamable") ||
         existing->hasAttr("nosideeffects") ||
         existing->hasAttr("tied_operands") ||
         existing->hasAttr("iree.abi.tied") ||
         existing->getAttrOfType<StringAttr>("iree.abi.model") !=
             (abiModel.empty() ? StringAttr{}
                               : rewriter.getStringAttr(abiModel)))) {
      return fail("callee declaration has conflicting ABI or attributes");
    }
    if (existing) {
      if (existing->hasAttr("arg_attrs") || existing->hasAttr("res_attrs")) {
        return fail("callee declaration has argument or result attributes");
      }
    }

    if (!existing) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&symbolTable->getRegion(0).front());
      existing =
          func::FuncOp::create(rewriter, op.getLoc(), callee, functionType);
      existing.setPrivate();
      if (!abiModel.empty()) {
        existing->setAttr("iree.abi.model", rewriter.getStringAttr(abiModel));
      }
    }
    Value scalar = tensor::ExtractOp::create(rewriter, op.getLoc(),
                                             op.getOperand(0), ValueRange{});
    auto call = func::CallOp::create(
        rewriter, op.getLoc(), callee,
        returnsValue ? TypeRange{rewriter.getI32Type()} : TypeRange{},
        ValueRange{scalar});
    if (!returnsValue) {
      rewriter.eraseOp(op);
    } else {
      auto result = tensor::FromElementsOp::create(
          rewriter, op.getLoc(), scalarTensor, call.getResults());
      rewriter.replaceOp(op, result.getResult());
    }
    return success();
  };
}

FailureOr<NestedTokenAlias>
matchNestedTokenAlias(mlir::stablehlo::CustomCallOp op,
                      PatternRewriter &rewriter) {
  auto fail = [&](StringRef message) {
    return rewriter.notifyMatchFailure(op, message);
  };
  if (!op.getHasSideEffect() || op.getNumOperands() != 1 ||
      op.getNumResults() != 1 ||
      op.getOperand(0).getType() != op.getResult(0).getType()) {
    return fail("expected nested tuple token custom call");
  }
  if (!hasEmptyCustomCallMetadata(op)) {
    return fail("unsupported nested custom-call metadata");
  }
  auto packedType = dyn_cast<TupleType>(op.getOperand(0).getType());
  if (!packedType || packedType.size() != 2 ||
      !isa<RankedTensorType>(packedType.getType(0))) {
    return fail("expected nested tuple carrier");
  }
  auto innerType = dyn_cast<TupleType>(packedType.getType(1));
  if (!innerType || innerType.size() != 3 ||
      !isa<mlir::stablehlo::TokenType>(innerType.getType(0)) ||
      !isa<RankedTensorType>(innerType.getType(1))) {
    return fail("expected nested token and tensor leaves");
  }
  auto trailing = dyn_cast<TupleType>(innerType.getType(2));
  if (!trailing || trailing.size() != 0) {
    return fail("expected an empty trailing tuple");
  }
  auto aliases = op.getOutputOperandAliases();
  auto alias =
      aliases.size() == 1
          ? dyn_cast<mlir::stablehlo::OutputOperandAliasAttr>(aliases[0])
          : mlir::stablehlo::OutputOperandAliasAttr{};
  if (!alias || alias.getOperandIndex() != 0 ||
      alias.getOutputTupleIndices() != ArrayRef<int64_t>{1, 1} ||
      alias.getOperandTupleIndices() != ArrayRef<int64_t>{1, 1}) {
    return fail("expected nested alias path [1, 1]");
  }
  return NestedTokenAlias{packedType, innerType,
                          cast<RankedTensorType>(packedType.getType(0)),
                          cast<RankedTensorType>(innerType.getType(1))};
}

FailureOr<func::FuncOp> ensureCoarseFenceImport(
    mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter, StringRef name,
    FunctionType type, ArrayRef<int64_t> tiedOperands, bool awaitCompletion) {
  if (tiedOperands.size() != type.getNumResults()) {
    return rewriter.notifyMatchFailure(op, "result tie count does not match");
  }
  for (auto [result, operand] : llvm::enumerate(tiedOperands)) {
    if (operand < -1 || operand >= type.getNumInputs() ||
        (operand >= 0 && type.getInput(operand) != type.getResult(result))) {
      return rewriter.notifyMatchFailure(op, "invalid native result tie");
    }
  }
  auto module = op->getParentOfType<ModuleOp>();
  if (!module) {
    return rewriter.notifyMatchFailure(op, "custom call is outside a module");
  }
  Operation *symbol = module.lookupSymbol(name);
  auto import = dyn_cast_if_present<func::FuncOp>(symbol);
  if (symbol && !import) {
    return rewriter.notifyMatchFailure(op, "import conflicts with a symbol");
  }
  if (import) {
    auto model = import->getAttrOfType<StringAttr>("iree.abi.model");
    Attribute await = import->getAttr("iree.abi.await_completion");
    if (!import.isDeclaration() || !import.isPrivate() ||
        import.getFunctionType() != type || !model ||
        model.getValue() != "coarse-fences" ||
        (awaitCompletion ? !isa_and_present<UnitAttr>(await) : bool(await))) {
      return rewriter.notifyMatchFailure(op, "incompatible native import");
    }
    for (auto [result, operand] : llvm::enumerate(tiedOperands)) {
      DictionaryAttr attrs = import.getResultAttrDict(result);
      auto tie =
          attrs ? attrs.getAs<IntegerAttr>("iree.abi.tied") : IntegerAttr{};
      if (operand < 0
              ? (attrs && !attrs.empty())
              : (!attrs || attrs.size() != 1 || !tie ||
                 !tie.getType().isInteger(64) || tie.getInt() != operand)) {
        return rewriter.notifyMatchFailure(
            op, "incompatible native result attributes");
      }
    }
    // All other slot and function attributes may carry unhandled ABI semantics.
    ArrayAttr args = import.getArgAttrsAttr();
    if ((args &&
         !llvm::all_of(args.getAsRange<DictionaryAttr>(),
                       [](DictionaryAttr attrs) { return attrs.empty(); })) ||
        llvm::any_of(import->getDiscardableAttrs(), [](NamedAttribute attr) {
          return attr.getName() != "iree.abi.model" &&
                 attr.getName() != "iree.abi.await_completion";
        })) {
      return rewriter.notifyMatchFailure(op, "unsupported import attributes");
    }
    return import;
  }
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  import = func::FuncOp::create(rewriter, op.getLoc(), name, type);
  import.setPrivate();
  import->setAttr("iree.abi.model", rewriter.getStringAttr("coarse-fences"));
  if (awaitCompletion) {
    import->setAttr("iree.abi.await_completion", rewriter.getUnitAttr());
  }
  for (auto [result, operand] : llvm::enumerate(tiedOperands)) {
    if (operand >= 0) {
      import.setResultAttr(result, "iree.abi.tied",
                           rewriter.getI64IntegerAttr(operand));
    }
  }
  return import;
}

TargetRegistry::CustomCallHandler
makeNestedNativeAliasHandler(std::string callee) {
  return [callee =
              std::move(callee)](mlir::stablehlo::CustomCallOp op,
                                 PatternRewriter &rewriter) -> LogicalResult {
    FailureOr<NestedTokenAlias> match = matchNestedTokenAlias(op, rewriter);
    if (failed(match)) {
      return failure();
    }
    RankedTensorType payloadType = match->payloadType;
    if (payloadType != RankedTensorType::get({1, 4}, rewriter.getI32Type())) {
      return rewriter.notifyMatchFailure(op,
                                         "expected tensor<1x4xi32> payload");
    }
    FunctionType type = rewriter.getFunctionType({payloadType}, {payloadType});
    if (failed(ensureCoarseFenceImport(op, rewriter, callee, type,
                                       /*tiedOperands=*/{0},
                                       /*awaitCompletion=*/true))) {
      return failure();
    }
    Location loc = op.getLoc();
    auto element = [&](Value tuple, int64_t index) -> Value {
      return mlir::stablehlo::GetTupleElementOp::create(rewriter, loc, tuple,
                                                        index);
    };
    Value packed = op.getOperand(0);
    Value readonly = element(packed, 0);
    Value inner = element(packed, 1);
    Value token = element(inner, 0);
    Value payload = element(inner, 1);
    Value trailing = element(inner, 2);
    auto call = func::CallOp::create(
        rewriter, loc, callee, TypeRange{payloadType}, ValueRange{payload});
    call->setAttr("iree.abi.tied_operands", rewriter.getIndexArrayAttr({0}));
    Value newInner = mlir::stablehlo::TupleOp::create(
        rewriter, loc, match->innerType,
        ValueRange{token, call.getResult(0), trailing});
    Value newPacked = mlir::stablehlo::TupleOp::create(
        rewriter, loc, match->packedType, ValueRange{readonly, newInner});
    rewriter.replaceOp(op, newPacked);
    return success();
  };
}

} // namespace mlir::iree_compiler::stablehlo::test
