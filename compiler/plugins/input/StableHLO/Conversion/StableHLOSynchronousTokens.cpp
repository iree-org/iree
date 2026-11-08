// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOCustomCallMetadata.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSignatureMetadata.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

static bool containsStableHLOToken(Type type) {
  bool hasToken = false;
  type.walk([&](Type nestedType) {
    if (isa<mlir::stablehlo::TokenType>(nestedType)) {
      hasToken = true;
    }
  });
  return hasToken;
}

static bool containsStableHLOToken(Attribute attr) {
  if (!attr) {
    return false;
  }
  if (auto typeAttr = dyn_cast<TypeAttr>(attr)) {
    return containsStableHLOToken(typeAttr.getValue());
  }
  if (auto arrayAttr = dyn_cast<ArrayAttr>(attr)) {
    return llvm::any_of(arrayAttr, [](Attribute element) {
      return containsStableHLOToken(element);
    });
  }
  if (auto dictionaryAttr = dyn_cast<DictionaryAttr>(attr)) {
    return llvm::any_of(dictionaryAttr, [](NamedAttribute namedAttr) {
      return containsStableHLOToken(namedAttr.getValue());
    });
  }
  return false;
}

static bool isTokenType(Type type) {
  return isa<mlir::stablehlo::TokenType>(type);
}

static bool isSupportedTokenCarrierType(Type type) {
  if (isTokenType(type)) {
    return true;
  }
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    return llvm::all_of(tupleType.getTypes(), isSupportedTokenCarrierType);
  }
  return !containsStableHLOToken(type);
}

static bool hasRuntimeLeaf(Type type) {
  if (isTokenType(type)) {
    return false;
  }
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    return llvm::any_of(tupleType.getTypes(), hasRuntimeLeaf);
  }
  return true;
}

static bool isRegisteredTarget(StringRef name, ArrayRef<std::string> targets) {
  return llvm::is_contained(targets, name);
}

static Type getAliasLeafType(Type type, ArrayRef<int64_t> indices) {
  for (int64_t index : indices) {
    auto tupleType = dyn_cast<TupleType>(type);
    if (!tupleType || index < 0 || index >= tupleType.size()) {
      return {};
    }
    type = tupleType.getType(index);
  }
  return type;
}

bool hasStableHLOTokenTypes(Operation *op) {
  if (llvm::any_of(op->getOperandTypes(),
                   [](Type type) { return containsStableHLOToken(type); }) ||
      llvm::any_of(op->getResultTypes(),
                   [](Type type) { return containsStableHLOToken(type); }) ||
      llvm::any_of(op->getAttrs(),
                   [](NamedAttribute attr) {
                     return containsStableHLOToken(attr.getValue());
                   }) ||
      containsStableHLOToken(op->getPropertiesAsAttribute())) {
    return true;
  }
  if (auto function = dyn_cast<FunctionOpInterface>(op)) {
    if (llvm::any_of(function.getArgumentTypes(),
                     [](Type type) { return containsStableHLOToken(type); }) ||
        llvm::any_of(function.getResultTypes(),
                     [](Type type) { return containsStableHLOToken(type); })) {
      return true;
    }
  }
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      if (llvm::any_of(block.getArgumentTypes(), [](Type type) {
            return containsStableHLOToken(type);
          })) {
        return true;
      }
    }
  }
  return false;
}

bool hasStableHLOTokenTypes(ModuleOp module) {
  bool hasToken = false;
  module.walk([&](Operation *op) {
    if (hasStableHLOTokenTypes(op)) {
      hasToken = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return hasToken;
}

std::optional<std::string>
getUnsupportedAliasReason(mlir::stablehlo::CustomCallOp callOp,
                          bool allowTensorAliases, bool allowBufferAliases) {
  if (callOp.getOutputOperandAliases().empty()) {
    return std::nullopt;
  }
  if (!allowTensorAliases && !allowBufferAliases) {
    return "handler does not support aliases";
  }
  if (callOp.getNumResults() == 0) {
    return "aliased call has no results";
  }
  Type outputRoot =
      callOp.getNumResults() == 1
          ? callOp.getResult(0).getType()
          : TupleType::get(callOp.getContext(), callOp.getResultTypes());
  SmallVector<mlir::stablehlo::OutputOperandAliasAttr> seen;
  for (Attribute attr : callOp.getOutputOperandAliases()) {
    auto alias = dyn_cast<mlir::stablehlo::OutputOperandAliasAttr>(attr);
    if (!alias || alias.getOperandIndex() < 0 ||
        alias.getOperandIndex() >=
            static_cast<int64_t>(callOp.getNumOperands())) {
      return "alias operand index is out of bounds";
    }
    Type inputLeaf =
        getAliasLeafType(callOp.getOperand(alias.getOperandIndex()).getType(),
                         alias.getOperandTupleIndices());
    Type outputLeaf =
        getAliasLeafType(outputRoot, alias.getOutputTupleIndices());
    if (!inputLeaf || !outputLeaf) {
      return "alias path does not resolve to a leaf";
    }
    if (isa<TupleType>(inputLeaf) || isa<TupleType>(outputLeaf)) {
      return "alias names a whole tuple";
    }
    if (containsStableHLOToken(inputLeaf) ||
        containsStableHLOToken(outputLeaf)) {
      return "alias leaf is a token";
    }
    if (llvm::any_of(seen, [&](mlir::stablehlo::OutputOperandAliasAttr other) {
          return other.getOutputTupleIndices() ==
                     alias.getOutputTupleIndices() &&
                 other != alias;
        })) {
      return "output leaf is aliased to different operands";
    }
    seen.push_back(alias);
    auto inputTensor = dyn_cast<RankedTensorType>(inputLeaf);
    auto outputTensor = dyn_cast<RankedTensorType>(outputLeaf);
    if (allowTensorAliases && inputTensor && outputTensor) {
      if (inputTensor.getEncoding() || outputTensor.getEncoding()) {
        return "tensor leaf has an encoding";
      }
      if (inputTensor != outputTensor) {
        return "leaf types differ";
      }
      continue;
    }
    auto inputMemRef = dyn_cast<MemRefType>(inputLeaf);
    auto outputMemRef = dyn_cast<MemRefType>(outputLeaf);
    if (allowBufferAliases && inputMemRef && outputMemRef) {
      if (inputMemRef != outputMemRef) {
        return "memref leaves differ";
      }
      continue;
    }
    if (allowTensorAliases && allowBufferAliases) {
      return "only ranked tensor or memref leaves may alias";
    }
    return allowBufferAliases ? "only memref leaves may alias"
                              : "only ranked tensor leaves may alias";
  }
  return std::nullopt;
}

bool hasCompatibleCustomCallAliases(mlir::stablehlo::CustomCallOp callOp,
                                    bool allowTensorAliases,
                                    bool allowBufferAliases) {
  return !getUnsupportedAliasReason(callOp, allowTensorAliases,
                                    allowBufferAliases);
}

bool isStableHLOHostStreamingOp(Operation *op) {
  if (isa<mlir::stablehlo::InfeedOp, mlir::stablehlo::OutfeedOp>(op)) {
    return true;
  }
  if (auto send = dyn_cast<mlir::stablehlo::SendOp>(op)) {
    return send.getIsHostTransfer();
  }
  if (auto recv = dyn_cast<mlir::stablehlo::RecvOp>(op)) {
    return recv.getIsHostTransfer();
  }
  return false;
}

bool hasStableHLOHostStreamingOps(ModuleOp module) {
  return module
      .walk([](Operation *op) {
        return isStableHLOHostStreamingOp(op) ? WalkResult::interrupt()
                                              : WalkResult::advance();
      })
      .wasInterrupted();
}

// Returns whether `root` or a function it calls holds a token-bearing
// synchronous target.
static bool reachesSynchronousTarget(func::FuncOp root,
                                     ArrayRef<std::string> synchronousTargets,
                                     SymbolTableCollection &symbolTables) {
  SmallVector<func::FuncOp> worklist = {root};
  llvm::SmallPtrSet<Operation *, 8> visited;
  while (!worklist.empty()) {
    func::FuncOp funcOp = worklist.pop_back_val();
    if (!visited.insert(funcOp).second) {
      continue;
    }
    WalkResult result = funcOp.walk([&](Operation *op) {
      if (auto customCall = dyn_cast<mlir::stablehlo::CustomCallOp>(op)) {
        if (hasStableHLOTokenTypes(op) &&
            isRegisteredTarget(customCall.getCallTargetName(),
                               synchronousTargets)) {
          return WalkResult::interrupt();
        }
      } else if (auto callOp = dyn_cast<func::CallOp>(op)) {
        auto callee = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
            callOp, callOp.getCalleeAttr());
        if (callee && !callee.isExternal()) {
          worklist.push_back(callee);
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return true;
    }
  }
  return false;
}

// Projects result attributes for an outlined entry, retaining data metadata
// and translating ties to arguments that remain after token projection.
static FailureOr<SmallVector<DictionaryAttr>>
getOutlinedTokenEntryResultAttrs(func::FuncOp entry) {
  FunctionType type = entry.getFunctionType();
  SmallVector<int64_t> argumentIndices(type.getNumInputs(), -1);
  int64_t nextArgument = 0;
  for (auto [index, argType] : llvm::enumerate(type.getInputs())) {
    if (!isTokenType(argType)) {
      argumentIndices[index] = nextArgument++;
    }
  }
  SmallVector<DictionaryAttr> resultAttrs;
  for (auto [index, resultType] : llvm::enumerate(type.getResults())) {
    NamedAttrList attrs(entry.getResultAttrDict(index));
    if (!isTokenType(resultType)) {
      if (Attribute attr = attrs.get("iree.abi.tied")) {
        auto tie = dyn_cast<IntegerAttr>(attr);
        if (!tie || !tie.getType().isSignlessInteger(64) || tie.getInt() < -1 ||
            tie.getInt() >= static_cast<int64_t>(argumentIndices.size()) ||
            (tie.getInt() >= 0 && argumentIndices[tie.getInt()] < 0)) {
          return failure();
        }
        int64_t mapped = tie.getInt() < 0 ? -1 : argumentIndices[tie.getInt()];
        attrs.set("iree.abi.tied", IntegerAttr::get(tie.getType(), mapped));
      }
    }
    resultAttrs.push_back(attrs.getDictionary(entry.getContext()));
  }
  return resultAttrs;
}

LogicalResult
outlinePublicTokenEntries(ModuleOp module,
                          ArrayRef<std::string> synchronousTargets) {
  SymbolTable symbolTable(module);
  SymbolTableCollection symbolTables;
  SmallVector<func::FuncOp> entries;
  for (auto funcOp : module.getOps<func::FuncOp>()) {
    FunctionType type = funcOp.getFunctionType();
    if (funcOp.isPrivate() || funcOp.isExternal() ||
        (llvm::none_of(type.getInputs(), isTokenType) &&
         llvm::none_of(type.getResults(), isTokenType)) ||
        !reachesSynchronousTarget(funcOp, synchronousTargets, symbolTables)) {
      continue;
    }
    entries.push_back(funcOp);
  }

  for (func::FuncOp entry : entries) {
    FunctionType type = entry.getFunctionType();
    llvm::BitVector tokenArgs(type.getNumInputs());
    for (auto [i, argType] : llvm::enumerate(type.getInputs())) {
      tokenArgs[i] = isTokenType(argType);
    }
    llvm::BitVector tokenResults(type.getNumResults());
    for (auto [i, resultType] : llvm::enumerate(type.getResults())) {
      tokenResults[i] = isTokenType(resultType);
    }

    // Keep data-slot metadata on the private body, remapping ties around the
    // removed token arguments. Token-slot metadata stays on the public ABI.
    if (entry->hasAttr("iree.abi.result_dims")) {
      return entry.emitError(
          "result_dims helpers on public token signatures are unsupported");
    }
    auto resultAttrs = getOutlinedTokenEntryResultAttrs(entry);
    if (failed(resultAttrs)) {
      return entry.emitError(
          "data result ties must reference retained data arguments");
    }

    SmallVector<Attribute> argumentAttrs;
    for (auto [index, argType] : llvm::enumerate(type.getInputs())) {
      auto attrs = entry.getArgAttrDict(index);
      argumentAttrs.push_back(isTokenType(argType) || !attrs
                                  ? DictionaryAttr::get(entry.getContext())
                                  : attrs);
    }
    TypeConverter converter;
    converter.addConversion([](Type type, SmallVectorImpl<Type> &types) {
      if (!isTokenType(type)) {
        types.push_back(type);
      }
      return success();
    });
    auto metadata = remapSignatureMetadata(
        entry, type,
        {ArrayAttr::get(entry.getContext(), argumentAttrs), {}, {}}, converter);
    if (failed(metadata)) {
      return failure();
    }

    // The private body orders its effects from tokens it creates itself.
    func::FuncOp impl = entry.clone();
    impl.setPrivate();
    impl.setAllResultAttrs(*resultAttrs);
    symbolTable.insert(impl, std::next(entry->getIterator()));
    Block &implEntry = impl.getBody().front();
    auto implBuilder = OpBuilder::atBlockBegin(&implEntry);
    for (unsigned i : tokenArgs.set_bits()) {
      implEntry.getArgument(i).replaceAllUsesWith(
          mlir::stablehlo::CreateTokenOp::create(implBuilder, impl.getLoc()));
    }
    impl.walk([&](func::ReturnOp returnOp) {
      returnOp->eraseOperands(tokenResults);
    });
    if (failed(impl.eraseArguments(tokenArgs)) ||
        failed(impl.eraseResults(tokenResults))) {
      return entry->emitError("cannot outline public token slots");
    }
    impl.setAllArgAttrs(metadata->argAttrs);

    Region &body = entry.getBody();
    body.dropAllReferences();
    body.getBlocks().clear();
    Block *block = entry.addEntryBlock();
    auto builder = OpBuilder::atBlockBegin(block);
    SmallVector<Value> operands;
    for (BlockArgument arg : block->getArguments()) {
      if (!tokenArgs.test(arg.getArgNumber())) {
        operands.push_back(arg);
      }
    }
    auto call = func::CallOp::create(builder, entry.getLoc(), impl, operands);
    SmallVector<Value> results;
    auto callResults = call.getResults().begin();
    Value reached;
    for (Type resultType : type.getResults()) {
      if (!isTokenType(resultType)) {
        results.push_back(*callResults++);
        continue;
      }
      if (!reached) {
        reached =
            mlir::stablehlo::CreateTokenOp::create(builder, entry.getLoc());
      }
      results.push_back(reached);
    }
    func::ReturnOp::create(builder, entry.getLoc(), results);
    if (tokenArgs.any()) {
      SmallVector<int64_t> indices;
      for (unsigned index : tokenArgs.set_bits()) {
        indices.push_back(index);
      }
      entry->setAttr(kAwaitTokenArgumentsAttr,
                     builder.getDenseI64ArrayAttr(indices));
    }
  }
  return success();
}

static bool hasTokenSignature(func::FuncOp funcOp) {
  return llvm::any_of(funcOp.getArgumentTypes(),
                      [](Type type) { return containsStableHLOToken(type); }) ||
         llvm::any_of(funcOp.getResultTypes(),
                      [](Type type) { return containsStableHLOToken(type); });
}
static bool functionContainsToken(func::FuncOp funcOp) {
  bool containsToken = false;
  funcOp.walk([&](Operation *op) {
    if (op != funcOp.getOperation() &&
        op->getParentOfType<func::FuncOp>() != funcOp) {
      return WalkResult::advance();
    }
    if (hasStableHLOTokenTypes(op)) {
      containsToken = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return containsToken;
}

static void collectTokenCallees(func::FuncOp funcOp,
                                SymbolTableCollection &symbolTables,
                                SmallVectorImpl<func::FuncOp> &callees) {
  funcOp.walk([&](func::CallOp callOp) {
    if (callOp->getParentOfType<func::FuncOp>() != funcOp) {
      return;
    }
    auto callee = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
        callOp, callOp.getCalleeAttr());
    if (callee) {
      callees.push_back(callee);
    }
  });
}

static bool isSupportedStructuredTokenRegion(Operation *op,
                                             func::FuncOp funcOp) {
  for (Operation *parent = op->getParentOp(); parent && parent != funcOp;
       parent = parent->getParentOp()) {
    if (!isa<mlir::stablehlo::IfOp, mlir::stablehlo::CaseOp,
             mlir::stablehlo::WhileOp>(parent)) {
      return false;
    }
  }
  return op->getParentOfType<func::FuncOp>() == funcOp;
}

// Owns graph containers and borrows function operations for this read-only
// preflight. Edge order and duplicates match each function's operation walk.
struct TokenCallGraph {
  SmallVector<func::FuncOp> functions;
  llvm::DenseMap<Operation *, SmallVector<func::FuncOp>> calleesOf;
  llvm::DenseMap<Operation *, SmallVector<func::FuncOp>> callersOf;
};

struct TokenValidationContext {
  ArrayRef<std::string> synchronousTargets;
  ArrayRef<std::string> tensorAliasTargets;
  ArrayRef<std::string> bufferAliasTargets;
  SymbolTableCollection &symbolTables;
  const llvm::SmallDenseSet<Operation *> &selected;
  llvm::SmallDenseSet<Operation *> &transferFunctions;
  bool valid = true;
};

static LogicalResult selectSynchronousTokenClosure(
    ModuleOp module, ArrayRef<std::string> registeredTargets,
    SymbolTableCollection &symbolTables, TokenCallGraph &graph,
    llvm::SmallDenseSet<Operation *> &selected) {
  bool valid = true;
  auto &functions = graph.functions;
  auto &calleesOf = graph.calleesOf;
  auto &callersOf = graph.callersOf;
  module.walk([&](mlir::stablehlo::CustomCallOp callOp) {
    const bool hasToken = hasStableHLOTokenTypes(callOp.getOperation());
    if (!hasToken ||
        !isRegisteredTarget(callOp.getCallTargetName(), registeredTargets)) {
      return;
    }
    auto parent = callOp->getParentOfType<func::FuncOp>();
    if (!parent) {
      callOp->emitError("token custom call is outside func.func");
      valid = false;
      return;
    }
    selected.insert(parent.getOperation());
  });
  if (!valid) {
    return failure();
  }

  // Select the direct-call closure around each opted-in target. Visibility
  // is checked later, after selection has completed. This
  // includes every caller whose call signature must be projected. Each
  // function enters the worklist once, when it is selected.
  for (func::FuncOp funcOp : functions) {
    SmallVector<func::FuncOp> &callees = calleesOf[funcOp.getOperation()];
    collectTokenCallees(funcOp, symbolTables, callees);
    for (func::FuncOp callee : callees) {
      callersOf[callee.getOperation()].push_back(funcOp);
    }
  }
  SmallVector<func::FuncOp> worklist;
  for (func::FuncOp funcOp : functions) {
    if (selected.contains(funcOp.getOperation())) {
      worklist.push_back(funcOp);
    }
  }
  auto select = [&](func::FuncOp funcOp) {
    if (selected.insert(funcOp.getOperation()).second) {
      worklist.push_back(funcOp);
    }
  };
  while (!worklist.empty()) {
    func::FuncOp funcOp = worklist.pop_back_val();
    if (hasTokenSignature(funcOp)) {
      for (func::FuncOp caller : callersOf.lookup(funcOp.getOperation())) {
        select(caller);
      }
    }
    for (func::FuncOp callee : calleesOf.lookup(funcOp.getOperation())) {
      if (!callee.isExternal() &&
          (hasTokenSignature(callee) || functionContainsToken(callee))) {
        select(callee);
      }
    }
  }
  return success();
}

static void validateErasedTokenSlotAttributes(Operation *op, ArrayAttr attrs,
                                              TypeRange types, StringRef kind,
                                              StringRef slotPrefix,
                                              bool &valid) {
  if (!attrs) {
    return;
  }
  if (attrs.size() != types.size()) {
    op->emitError(Twine(kind) + " count mismatch");
    valid = false;
    return;
  }
  for (auto [type, attr] : llvm::zip_equal(types, attrs)) {
    if (!containsStableHLOToken(type)) {
      continue;
    }
    auto dict = dyn_cast<DictionaryAttr>(attr);
    if (!dict || !dict.empty()) {
      op->emitError(Twine(slotPrefix) + kind + " slot");
      valid = false;
    }
  }
}

static void validateTokenResultAttributes(func::FuncOp funcOp, bool &valid) {
  ArrayAttr functionResultAttrs = funcOp.getAllResultAttrs();
  if (functionResultAttrs &&
      functionResultAttrs.size() == funcOp.getNumResults()) {
    for (auto [index, attr] : llvm::enumerate(functionResultAttrs)) {
      auto dictionary = dyn_cast<DictionaryAttr>(attr);
      if (!dictionary) {
        funcOp->emitError("invalid function result attributes");
        valid = false;
        break;
      }
      auto tie = dictionary.getAs<IntegerAttr>("iree.abi.tied");
      Type resultType = funcOp.getResultTypes()[index];
      if ((containsStableHLOToken(resultType) || !hasRuntimeLeaf(resultType)) &&
          !dictionary.empty() &&
          (dictionary.size() != 1 || !tie ||
           !tie.getType().isSignlessInteger(64) || tie.getInt() < 0 ||
           tie.getInt() >= static_cast<int64_t>(funcOp.getNumArguments()) ||
           funcOp.getArgumentTypes()[tie.getInt()] != resultType)) {
        funcOp->emitError(
            "erased results only support exact-type tied metadata");
        valid = false;
        break;
      }
      if (!tie) {
        continue;
      }
      if (!tie.getType().isSignlessInteger(64) || tie.getInt() < -1 ||
          tie.getInt() >= static_cast<int64_t>(funcOp.getNumArguments())) {
        funcOp->emitError(
            "iree.abi.tied cannot reference an erased token argument");
        valid = false;
        break;
      }
      if (tie.getInt() >= 0 &&
          containsStableHLOToken(funcOp.getArgumentTypes()[tie.getInt()]) &&
          funcOp.getArgumentTypes()[tie.getInt()] != resultType) {
        funcOp->emitError(
            "result ties cannot reference erased token arguments");
        valid = false;
        break;
      }
    }
  }
}

// Returns whether the body can be checked, independently of ABI errors already
// reported. External and multi-block token functions skip body validation.
static bool validateTokenFunctionContract(func::FuncOp funcOp,
                                          SymbolUserMap &userMap, bool &valid) {
  if (hasTokenSignature(funcOp) &&
      ((!funcOp.isPrivate() &&
        funcOp.getVisibility() != SymbolTable::Visibility::Nested) ||
       funcOp.isExternal())) {
    funcOp->emitError(
        "token function slots require a private defined function");
    valid = false;
  }
  if (!llvm::all_of(funcOp.getArgumentTypes(), isSupportedTokenCarrierType) ||
      !llvm::all_of(funcOp.getResultTypes(), isSupportedTokenCarrierType)) {
    funcOp->emitError("unsupported nested token signature type");
    valid = false;
  }
  if (funcOp.isExternal()) {
    if (hasTokenSignature(funcOp)) {
      funcOp->emitError("external token function boundaries are unsupported");
      valid = false;
    }
    return false;
  }
  if (funcOp->hasAttr("iree.abi.result_dims") && hasTokenSignature(funcOp)) {
    funcOp->emitError(
        "result_dims helpers on token signatures are unsupported");
    valid = false;
  }
  validateErasedTokenSlotAttributes(
      funcOp, funcOp.getAllArgAttrs(), funcOp.getArgumentTypes(),
      "argument attributes", "nonempty attributes on erased token ", valid);
  validateTokenResultAttributes(funcOp, valid);
  if (hasTokenSignature(funcOp)) {
    if (llvm::any_of(userMap.getUsers(funcOp), [](Operation *user) {
          return !isa<func::CallOp>(user);
        })) {
      funcOp->emitError("token functions must have only direct call users");
      valid = false;
    }
  }
  if (functionContainsToken(funcOp) && !funcOp.getBody().hasOneBlock()) {
    funcOp->emitError("token call closure requires single-block functions");
    valid = false;
    return false;
  }
  return true;
}

static void validateTokenWhile(Operation *op, bool &valid) {
  for (auto [regionIndex, region] : llvm::enumerate(op->getRegions())) {
    if (!region.hasOneBlock()) {
      op->emitError("while regions must have one block");
      valid = false;
      continue;
    }
    auto argumentTypes = region.front().getArgumentTypes();
    if (argumentTypes.size() != op->getNumOperands() ||
        !llvm::equal(argumentTypes, op->getOperandTypes())) {
      op->emitError("while region arguments must match loop state");
      valid = false;
    }
    auto terminator =
        dyn_cast<mlir::stablehlo::ReturnOp>(region.front().getTerminator());
    if (!terminator) {
      op->emitError("while regions must return StableHLO values");
      valid = false;
      continue;
    }
    if (regionIndex == 0) {
      auto conditionType =
          terminator.getNumOperands() == 1
              ? dyn_cast<ShapedType>(terminator.getOperand(0).getType())
              : ShapedType();
      if (!conditionType || !conditionType.getElementType().isInteger(1)) {
        op->emitError("while condition must return one i1 tensor");
        valid = false;
      }
    } else if (terminator.getNumOperands() != op->getNumResults() ||
               !llvm::equal(terminator.getOperandTypes(),
                            op->getResultTypes())) {
      op->emitError("while body return must match loop results");
      valid = false;
    }
  }
}

static void validateTokenBranches(Operation *op, bool &valid) {
  if (llvm::any_of(op->getOperandTypes(), isTokenType)) {
    op->emitError(
        "structured token control flow requires direct token results");
    valid = false;
  }
  for (Region &region : op->getRegions()) {
    if (!region.hasOneBlock() ||
        llvm::any_of(region.front().getArgumentTypes(),
                     [](Type type) { return containsStableHLOToken(type); })) {
      op->emitError(
          "structured token regions cannot have token block arguments");
      valid = false;
    }
    auto terminator =
        dyn_cast<mlir::stablehlo::ReturnOp>(region.front().getTerminator());
    if (!terminator || terminator.getNumOperands() != op->getNumResults()) {
      op->emitError("structured token region returns must match results");
      valid = false;
    }
  }
}

static void validateTokenCallTies(func::CallOp callOp, func::FuncOp callee,
                                  bool &valid) {
  Operation *op = callOp;
  ArrayAttr ties = callOp->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
  if (callOp->hasAttr("iree.abi.tied_operands") && !ties) {
    op->emitError("call ties must be an IndexArrayAttr");
    valid = false;
  } else if (ties) {
    if (ties.size() != callOp.getNumResults()) {
      op->emitError("call tie count mismatch");
      valid = false;
    } else {
      for (auto [index, attr] : llvm::enumerate(ties)) {
        auto tie = dyn_cast<IntegerAttr>(attr);
        if (!tie || !tie.getType().isIndex()) {
          op->emitError("call ties must be an IndexArrayAttr");
          valid = false;
          break;
        }
        if (tie.getInt() < -1) {
          op->emitError("call ties cannot be less than -1");
          valid = false;
          break;
        }
        int64_t calleeTie = -1;
        if (auto resultTie = callee.getResultAttrOfType<IntegerAttr>(
                index, "iree.abi.tied")) {
          if (!resultTie.getType().isSignlessInteger(64)) {
            op->emitError("callee result tie must be a signless i64");
            valid = false;
            break;
          }
          calleeTie = resultTie.getInt();
        }
        if (tie.getInt() != calleeTie) {
          op->emitError("call tie does not match callee result tie");
          valid = false;
          break;
        }
        if (tie.getInt() >= 0 &&
            (static_cast<size_t>(tie.getInt()) >= callOp.getNumOperands() ||
             callOp.getOperand(tie.getInt()).getType() !=
                 callOp.getResultTypes()[index])) {
          op->emitError("call ties must reference an exactly matching type");
          valid = false;
          break;
        }
      }
    }
  }
}

static void validateTokenDirectCall(func::CallOp callOp,
                                    TokenValidationContext &context) {
  Operation *op = callOp;
  bool &valid = context.valid;
  auto &symbolTables = context.symbolTables;
  const auto &selected = context.selected;
  auto callee = symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
      callOp, callOp.getCalleeAttr());
  if ((!callee || !selected.contains(callee.getOperation())) &&
      (hasStableHLOTokenTypes(callOp.getOperation()) ||
       (callee && hasTokenSignature(callee)))) {
    op->emitError("token call must resolve within the selected call closure");
    valid = false;
  }
  if (callee && selected.contains(callee.getOperation())) {
    validateErasedTokenSlotAttributes(
        callOp, callOp.getArgAttrsAttr(), callOp.getOperandTypes(),
        "argument attributes", "nonempty attributes on erased token call ",
        valid);
    validateErasedTokenSlotAttributes(
        callOp, callOp.getResAttrsAttr(), callOp.getResultTypes(),
        "result attributes", "nonempty attributes on erased token call ",
        valid);
    validateTokenCallTies(callOp, callee, valid);
  }
}

static void validateTokenOperation(Operation *op, func::FuncOp funcOp,
                                   TokenValidationContext &context) {
  bool &valid = context.valid;
  auto synchronousTargets = context.synchronousTargets;
  auto tensorAliasTargets = context.tensorAliasTargets;
  auto bufferAliasTargets = context.bufferAliasTargets;
  auto &transferFunctions = context.transferFunctions;
  if (op == funcOp.getOperation()) {
    return;
  }
  if (op->getParentOfType<func::FuncOp>() != funcOp) {
    return;
  }
  if (!hasStableHLOTokenTypes(op)) {
    return;
  }
  auto hasUnsupportedTokenContainer = [](TypeRange types) {
    return llvm::any_of(
        types, [](Type type) { return !isSupportedTokenCarrierType(type); });
  };
  if (hasUnsupportedTokenContainer(op->getOperandTypes()) ||
      hasUnsupportedTokenContainer(op->getResultTypes())) {
    op->emitError("unsupported nested token container");
    valid = false;
    return;
  }
  if (op->getBlock() != &funcOp.getBody().front() &&
      !isSupportedStructuredTokenRegion(op, funcOp)) {
    op->emitError("token operations must be in the function entry block");
    valid = false;
    return;
  }
  if (isa<mlir::stablehlo::CreateTokenOp>(op)) {
    if (op->getNumOperands() != 0 || op->getNumResults() != 1 ||
        !isTokenType(op->getResult(0).getType())) {
      op->emitError("expected a direct StableHLO create_token");
      valid = false;
    }
    return;
  }
  if (isa<mlir::stablehlo::TupleOp, mlir::stablehlo::GetTupleElementOp>(op)) {
    return;
  }
  if (isa<mlir::stablehlo::AfterAllOp>(op)) {
    if (op->getNumResults() != 1 || !isTokenType(op->getResult(0).getType()) ||
        !llvm::all_of(op->getOperandTypes(), isTokenType)) {
      op->emitError("expected a direct StableHLO after_all");
      valid = false;
    }
    return;
  }
  if (isa<mlir::stablehlo::WhileOp>(op)) {
    validateTokenWhile(op, valid);
    return;
  }
  if (isa<mlir::stablehlo::IfOp, mlir::stablehlo::CaseOp>(op)) {
    validateTokenBranches(op, valid);
    return;
  }
  if (isStableHLOHostStreamingOp(op)) {
    // Tokens that cross the function's boundary are erased, so the
    // ordering they carry would be lost.
    if (hasTokenSignature(funcOp)) {
      op->emitError("host transfers cannot share a function that has "
                    "token arguments or results with a synchronous "
                    "token custom call");
      valid = false;
    } else {
      transferFunctions.insert(funcOp.getOperation());
    }
    return;
  }
  if (auto callOp = dyn_cast<mlir::stablehlo::CustomCallOp>(op)) {
    const bool allowTensorAliases =
        isRegisteredTarget(callOp.getCallTargetName(), tensorAliasTargets);
    const bool allowBufferAliases =
        isRegisteredTarget(callOp.getCallTargetName(), bufferAliasTargets);
    if (!isRegisteredTarget(callOp.getCallTargetName(), synchronousTargets) ||
        !callOp.getHasSideEffect() || !hasEmptyCustomCallMetadata(callOp) ||
        !hasCompatibleCustomCallAliases(callOp, allowTensorAliases,
                                        allowBufferAliases)) {
      op->emitError(
          "expected an opted-in synchronous custom call with supported "
          "direct token and data slots");
      valid = false;
    }
    return;
  }
  if (auto callOp = dyn_cast<func::CallOp>(op)) {
    validateTokenDirectCall(callOp, context);
    return;
  }
  if (isa<func::ReturnOp>(op)) {
    return;
  }
  if (isa<mlir::stablehlo::ReturnOp>(op)) {
    if (!isa_and_nonnull<mlir::stablehlo::IfOp, mlir::stablehlo::CaseOp,
                         mlir::stablehlo::WhileOp>(op->getParentOp())) {
      op->emitError(
          "token stablehlo.return must terminate if/case/while region");
      valid = false;
    }
    return;
  }
  op->emitError("unsupported operation in token call closure");
  valid = false;
}

static void
validateTokenCallGraph(const TokenCallGraph &graph,
                       const llvm::SmallDenseSet<Operation *> &selected,
                       bool &valid) {
  const auto &calleesOf = graph.calleesOf;
  // Depth-first search with an explicit stack, so a long call chain costs no
  // C++ stack frames.
  llvm::DenseMap<Operation *, unsigned> colors;
  struct Frame {
    func::FuncOp funcOp;
    SmallVector<func::FuncOp> callees;
    size_t next = 0;
  };
  auto visit = [&](func::FuncOp root) {
    SmallVector<Frame> stack;
    // Returns false once a token-bearing cycle stops the search.
    auto enter = [&](func::FuncOp funcOp) {
      Operation *operation = funcOp.getOperation();
      unsigned color = colors.lookup(operation);
      if (color == 1) {
        auto cycleStart = llvm::find_if(stack, [&](Frame &frame) {
          return frame.funcOp.getOperation() == operation;
        });
        bool affectsTokenGraph = llvm::any_of(
            llvm::make_range(cycleStart, stack.end()), [&](Frame &frame) {
              return hasTokenSignature(frame.funcOp) ||
                     functionContainsToken(frame.funcOp);
            });
        if (affectsTokenGraph) {
          funcOp->emitError("recursive token call graphs are unsupported");
          valid = false;
          return false;
        }
        return true;
      }
      if (color == 2) {
        return true;
      }
      colors[operation] = 1;
      stack.push_back({funcOp, calleesOf.lookup(operation), 0});
      return true;
    };
    if (!enter(root)) {
      return;
    }
    while (!stack.empty()) {
      Frame &frame = stack.back();
      if (frame.next == frame.callees.size()) {
        colors[frame.funcOp.getOperation()] = 2;
        stack.pop_back();
        continue;
      }
      func::FuncOp callee = frame.callees[frame.next++];
      // Token-free public functions can still connect a token-bearing helper
      // to a recursive cycle, so SCC detection follows every defined callee.
      if (!callee.isExternal() && !enter(callee)) {
        return;
      }
    }
  };
  for (Operation *operation : selected) {
    if (auto funcOp = dyn_cast<func::FuncOp>(operation)) {
      visit(funcOp);
    }
  }
}

static void validateTransferTokenCalls(
    const llvm::SmallDenseSet<Operation *> &transferFunctions, bool &valid) {
  // The tokens of a transfer function are kept, so a call that hands them to
  // a function whose tokens are erased would drop their ordering.
  for (Operation *operation : transferFunctions) {
    operation->walk([&](func::CallOp callOp) {
      if (hasStableHLOTokenTypes(callOp.getOperation())) {
        callOp->emitError("host transfers cannot share a function with a "
                          "call that passes tokens within a synchronous "
                          "token closure");
        valid = false;
      }
    });
  }
}

LogicalResult preflightSynchronousTokenGraph(
    ModuleOp module, ArrayRef<std::string> registeredTargets,
    ArrayRef<std::string> synchronousTargets,
    ArrayRef<std::string> tensorAliasTargets,
    ArrayRef<std::string> bufferAliasTargets,
    llvm::SmallDenseSet<Operation *> &selected,
    llvm::SmallDenseSet<Operation *> &transferFunctions) {
  selected.clear();
  transferFunctions.clear();
  TokenCallGraph graph;
  module.walk([&](func::FuncOp funcOp) { graph.functions.push_back(funcOp); });
  SymbolTableCollection symbolTables;
  if (failed(selectSynchronousTokenClosure(module, registeredTargets,
                                           symbolTables, graph, selected))) {
    return failure();
  }

  TokenValidationContext context{synchronousTargets, tensorAliasTargets,
                                 bufferAliasTargets, symbolTables,
                                 selected,           transferFunctions};
  // Build users once, then validate each function and its body before the next
  // function. Keep reporting independent errors, including transfer-call
  // errors.
  SymbolUserMap userMap(symbolTables, module);
  for (func::FuncOp funcOp : graph.functions) {
    if (!selected.contains(funcOp.getOperation()) ||
        !validateTokenFunctionContract(funcOp, userMap, context.valid)) {
      continue;
    }
    funcOp.walk(
        [&](Operation *op) { validateTokenOperation(op, funcOp, context); });
  }
  validateTokenCallGraph(graph, selected, context.valid);
  validateTransferTokenCalls(transferFunctions, context.valid);
  return success(context.valid);
}

static bool
isSelectedFunction(Operation *op,
                   const llvm::SmallDenseSet<Operation *> &selected) {
  auto funcOp = op->getParentOfType<func::FuncOp>();
  return funcOp && selected.contains(funcOp.getOperation());
}

// Converts |types| into |converted| and records how many types each one
// becomes in |counts|.
static LogicalResult convertResultTypes(const TypeConverter &converter,
                                        TypeRange types,
                                        SmallVectorImpl<Type> &converted,
                                        SmallVectorImpl<size_t> &counts) {
  for (Type type : types) {
    size_t start = converted.size();
    if (failed(converter.convertType(type, converted))) {
      return failure();
    }
    counts.push_back(converted.size() - start);
  }
  return success();
}

// Splits |results| into one range per original result of |counts| values.
static SmallVector<ValueRange> splitResults(ValueRange results,
                                            ArrayRef<size_t> counts) {
  SmallVector<ValueRange> ranges;
  size_t offset = 0;
  for (size_t count : counts) {
    ranges.push_back(results.slice(offset, count));
    offset += count;
  }
  return ranges;
}

static FailureOr<size_t>
getConvertedValueCount(Type type, const TypeConverter &converter) {
  SmallVector<Type> converted;
  if (failed(converter.convertType(type, converted))) {
    return failure();
  }
  return converted.size();
}

static FailureOr<SmallVector<int64_t>>
getTiedLeafIndices(Type type, int64_t baseIndex,
                   const TypeConverter &converter) {
  SmallVector<Type> converted;
  if (failed(converter.convertType(type, converted))) {
    return failure();
  }
  SmallVector<int64_t> indices;
  indices.reserve(converted.size());
  for (size_t i = 0; i < converted.size(); ++i) {
    indices.push_back(baseIndex + i);
  }
  return indices;
}

static FailureOr<ArrayAttr>
filterFunctionResultAttrs(func::FuncOp funcOp, const TypeConverter &converter) {
  ArrayAttr attrs = funcOp.getAllResultAttrs();
  if (!attrs) {
    return ArrayAttr{};
  }
  TypeRange resultTypes = funcOp.getResultTypes();
  TypeRange inputTypes = funcOp.getArgumentTypes();
  if (attrs.size() != resultTypes.size()) {
    return failure();
  }
  SmallVector<Attribute> filtered;
  for (auto [type, attr] : llvm::zip_equal(resultTypes, attrs)) {
    SmallVector<Type> converted;
    if (failed(converter.convertType(type, converted))) {
      return failure();
    }
    auto dictionary = dyn_cast<DictionaryAttr>(attr);
    if (converted.empty()) {
      if (!dictionary) {
        return failure();
      }
      if (dictionary.empty()) {
        continue;
      }
      auto tie = dictionary.getAs<IntegerAttr>("iree.abi.tied");
      if (!tie || dictionary.size() != 1 ||
          !tie.getType().isSignlessInteger(64) || tie.getInt() < 0 ||
          static_cast<size_t>(tie.getInt()) >= inputTypes.size() ||
          inputTypes[tie.getInt()] != type) {
        return failure();
      }
      continue;
    }
    if (!dictionary) {
      return failure();
    }
    auto tie = dictionary.getAs<IntegerAttr>("iree.abi.tied");
    if (tie) {
      if (converted.empty() ||
          (converted.size() > 1 &&
           (dictionary.size() != 1 || !isa<TupleType>(type)))) {
        return failure();
      }
      if (!tie.getType().isSignlessInteger(64) || tie.getInt() < -1 ||
          (tie.getInt() >= 0 &&
           static_cast<size_t>(tie.getInt()) >= inputTypes.size())) {
        return failure();
      }
      if (tie.getInt() == -1) {
        filtered.append(converted.size(), dictionary);
        continue;
      }
      Type inputType = inputTypes[tie.getInt()];
      if (inputType != type) {
        return failure();
      }
      int64_t baseIndex = 0;
      for (int64_t i = 0; i < tie.getInt(); ++i) {
        auto count = getConvertedValueCount(inputTypes[i], converter);
        if (failed(count)) {
          return failure();
        }
        baseIndex += *count;
      }
      auto indices = getTiedLeafIndices(type, baseIndex, converter);
      if (failed(indices) || indices->size() != converted.size()) {
        return failure();
      }
      for (int64_t index : *indices) {
        NamedAttrList remapped(dictionary);
        remapped.set("iree.abi.tied", IntegerAttr::get(tie.getType(), index));
        filtered.push_back(remapped.getDictionary(funcOp.getContext()));
      }
      continue;
    }
    if (converted.size() > 1 && !dictionary.empty()) {
      return failure();
    }
    if (converted.empty() && !dictionary.empty()) {
      return failure();
    }
    filtered.append(converted.size(), dictionary);
  }
  return ArrayAttr::get(funcOp.getContext(), filtered);
}

namespace {

struct TokenCallOpConversion final : OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(func::CallOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    SmallVector<Type> resultTypes;
    SmallVector<size_t> resultCounts;
    if (failed(convertResultTypes(converter, op.getResultTypes(), resultTypes,
                                  resultCounts))) {
      return failure();
    }
    SmallVector<Value> operands;
    SmallVector<int64_t> operandOffsets;
    for (auto [index, values] : llvm::enumerate(adaptor.getOperands())) {
      operandOffsets.push_back(operands.size());
      llvm::append_range(operands, values);
    }
    auto metadata = remapSignatureMetadata(
        op, rewriter.getFunctionType(op.getOperandTypes(), op.getResultTypes()),
        {op.getArgAttrsAttr(), op.getResAttrsAttr(), {}}, converter);
    if (failed(metadata)) {
      return failure();
    }

    ArrayAttr ties = op->getAttrOfType<ArrayAttr>("iree.abi.tied_operands");
    SmallVector<Attribute> convertedTies;
    if (ties) {
      if (ties.size() != op.getNumResults()) {
        return failure();
      }
      for (auto [resultIndex, tieAttr] : llvm::enumerate(ties)) {
        auto tie = dyn_cast<IntegerAttr>(tieAttr);
        if (!tie || !tie.getType().isIndex()) {
          return failure();
        }
        int64_t index = tie.getInt();
        if (index >= 0) {
          if (static_cast<size_t>(index) >= operandOffsets.size()) {
            return failure();
          }
          if (op.getOperand(index).getType() !=
              op.getResult(resultIndex).getType()) {
            return failure();
          }
        }
        for (size_t i = 0; i < resultCounts[resultIndex]; ++i) {
          int64_t convertedIndex =
              index < 0 ? index : operandOffsets[index] + i;
          convertedTies.push_back(
              IntegerAttr::get(tie.getType(), convertedIndex));
        }
      }
    }

    auto newOp = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                      resultTypes, operands);
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    if (metadata->argAttrs) {
      newOp.setArgAttrsAttr(metadata->argAttrs);
    }
    if (metadata->resultAttrs) {
      newOp.setResAttrsAttr(metadata->resultAttrs);
    }
    if (auto noInline = op.getNoInlineAttr()) {
      newOp.setNoInlineAttr(noInline);
    }
    if (ties) {
      newOp->setAttr("iree.abi.tied_operands",
                     ArrayAttr::get(rewriter.getContext(), convertedTies));
    }
    rewriter.replaceOpWithMultiple(
        op, splitResults(newOp->getResults(), resultCounts));
    return success();
  }
};

template <typename OpTy>
struct EraseTokenOp final : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(OpTy op, typename OpConversionPattern<OpTy>::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<ValueRange> replacements(1, ValueRange{});
    rewriter.replaceOpWithMultiple(op, replacements);
    return success();
  }
};

template <typename OpTy>
struct StructuredTokenResultConversion final : OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OneToNOpAdaptor = typename OpConversionPattern<OpTy>::OneToNOpAdaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *this->getTypeConverter();
    SmallVector<Type> convertedResults;
    SmallVector<size_t> resultCounts;
    if (failed(convertResultTypes(converter, op->getResultTypes(),
                                  convertedResults, resultCounts))) {
      return failure();
    }
    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    OperationState state(op.getLoc(), op->getName(), operands, convertedResults,
                         op->getAttrs());
    for (size_t i = 0; i < op->getNumRegions(); ++i) {
      state.addRegion();
    }
    Operation *replacement = rewriter.create(state);
    for (size_t i = 0; i < op->getNumRegions(); ++i) {
      rewriter.inlineRegionBefore(op->getRegion(i), replacement->getRegion(i),
                                  replacement->getRegion(i).end());
    }
    rewriter.replaceOpWithMultiple(
        op, splitResults(replacement->getResults(), resultCounts));
    return success();
  }
};

struct StableHLORegionReturnConversion final
    : OpConversionPattern<mlir::stablehlo::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::ReturnOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    OperationState state(op.getLoc(), op->getName());
    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    state.addOperands(operands);
    state.addAttributes(op->getAttrs());
    rewriter.create(state);
    rewriter.eraseOp(op);
    return success();
  }
};

struct WhileTokenStateConversion final
    : OpConversionPattern<mlir::stablehlo::WhileOp> {
  using Base::Base;
  using OneToNOpAdaptor = Base::OneToNOpAdaptor;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::WhileOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    TypeConverter::SignatureConversion signature(op.getNumOperands());
    SmallVector<Type> resultTypes;
    SmallVector<size_t> resultCounts;
    if (failed(
            converter.convertSignatureArgs(op.getOperandTypes(), signature)) ||
        failed(convertResultTypes(converter, op.getResultTypes(), resultTypes,
                                  resultCounts))) {
      return failure();
    }
    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    OperationState state(op.getLoc(), op->getName(), operands, resultTypes,
                         op->getAttrs());
    for (size_t i = 0; i < op->getNumRegions(); ++i) {
      state.addRegion();
    }
    Operation *replacement = rewriter.create(state);
    for (size_t i = 0; i < op->getNumRegions(); ++i) {
      rewriter.inlineRegionBefore(op->getRegion(i), replacement->getRegion(i),
                                  replacement->getRegion(i).end());
      if (failed(rewriter.convertRegionTypes(&replacement->getRegion(i),
                                             converter, &signature))) {
        return failure();
      }
    }
    rewriter.replaceOpWithMultiple(
        op, splitResults(replacement->getResults(), resultCounts));
    return success();
  }
};

} // namespace

LogicalResult normalizeSynchronousTokenFunctions(
    ModuleOp module, const llvm::SmallDenseSet<Operation *> &selected) {
  if (selected.empty()) {
    return success();
  }
  MLIRContext *context = module.getContext();
  TypeConverter converter;
  converter.addConversion([&](Type type, SmallVectorImpl<Type> &results) {
    if (isTokenType(type)) {
      return success();
    }
    if (auto tupleType = dyn_cast<TupleType>(type)) {
      for (Type elementType : tupleType.getTypes()) {
        if (failed(converter.convertType(elementType, results))) {
          return failure();
        }
      }
      return success();
    }
    results.push_back(type);
    return success();
  });

  RewritePatternSet patterns(context);
  populateTupleFlatteningPatterns(
      converter, patterns, [](Type) { return true; },
      [](func::FuncOp op,
         const TypeConverter &converter) -> FailureOr<ArrayAttr> {
        auto metadata = remapSignatureMetadata(
            op, op.getFunctionType(), {op.getAllArgAttrs(), {}, {}}, converter);
        if (failed(metadata)) {
          return failure();
        }
        return metadata->argAttrs;
      },
      [](func::FuncOp op, const TypeConverter &converter) {
        return filterFunctionResultAttrs(op, converter);
      });
  patterns
      .add<TokenCallOpConversion, EraseTokenOp<mlir::stablehlo::CreateTokenOp>,
           EraseTokenOp<mlir::stablehlo::AfterAllOp>,
           StructuredTokenResultConversion<mlir::stablehlo::IfOp>,
           StructuredTokenResultConversion<mlir::stablehlo::CaseOp>,
           WhileTokenStateConversion, StableHLORegionReturnConversion>(
          converter, context);
  populateReturnOpTypeConversionPattern(patterns, converter);

  ConversionTarget target(*context);
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    if (!selected.contains(op.getOperation())) {
      return true;
    }
    return converter.isSignatureLegal(op.getFunctionType()) &&
           converter.isLegal(&op.getBody());
  });
  auto isOutsideOrLegal = [&](Operation *op) -> std::optional<bool> {
    if (!isSelectedFunction(op, selected)) {
      return true;
    }
    return converter.isLegal(op);
  };
  target.addDynamicallyLegalOp<func::CallOp>(isOutsideOrLegal);
  target.addDynamicallyLegalOp<func::ReturnOp>(isOutsideOrLegal);
  target.addDynamicallyLegalOp<mlir::stablehlo::TupleOp,
                               mlir::stablehlo::GetTupleElementOp>(
      isOutsideOrLegal);
  target.addDynamicallyLegalOp<mlir::stablehlo::CreateTokenOp,
                               mlir::stablehlo::AfterAllOp>(isOutsideOrLegal);
  target.addDynamicallyLegalOp<mlir::stablehlo::IfOp, mlir::stablehlo::CaseOp,
                               mlir::stablehlo::WhileOp,
                               mlir::stablehlo::ReturnOp>(isOutsideOrLegal);
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    if (!isSelectedFunction(op, selected)) {
      return true;
    }
    return converter.isLegal(op) &&
           llvm::all_of(op->getRegions(), [&](Region &region) {
             return converter.isLegal(&region);
           });
  });
  return applyPartialConversion(module, target, std::move(patterns));
}

LogicalResult
eraseDeadStableHLOTokenOps(ModuleOp module,
                           const llvm::SmallDenseSet<Operation *> &selected) {
  SmallVector<Operation *> tokenOps;
  for (Operation *function : selected) {
    function->walk([&](Operation *op) {
      if (op != function && op->getParentOfType<func::FuncOp>() != function) {
        return;
      }
      if (isa<mlir::stablehlo::CreateTokenOp, mlir::stablehlo::AfterAllOp>(
              op)) {
        tokenOps.push_back(op);
      }
    });
  }
  for (Operation *op : llvm::reverse(tokenOps)) {
    if (!op->use_empty()) {
      return op->emitError(
          "token remains live after synchronous custom-call rewrites");
    }
    op->erase();
  }
  for (Operation *function : selected) {
    bool remains = false;
    function->walk([&](Operation *op) {
      if (op != function && op->getParentOfType<func::FuncOp>() != function) {
        return WalkResult::advance();
      }
      if (hasStableHLOTokenTypes(op)) {
        remains = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (remains) {
      function->emitError(
          "StableHLO token types remain after synchronous rewrites");
      return failure();
    }
  }
  return success();
}

bool isCoarseFenceImport(Operation *callee) {
  auto funcOp = dyn_cast_if_present<func::FuncOp>(callee);
  auto model =
      funcOp ? funcOp->getAttrOfType<StringAttr>("iree.abi.model") : nullptr;
  return funcOp && funcOp.isExternal() && model &&
         model.getValue() == "coarse-fences";
}

LogicalResult carrySynchronousCallWaits(ModuleOp module,
                                        ArrayRef<Operation *> waitingCalls) {
  MLIRContext *context = module.getContext();
  Type tokenType = mlir::stablehlo::TokenType::get(context);
  SymbolTableCollection symbols;
  llvm::SetVector<Operation *> imports;
  for (Operation *call : waitingCalls) {
    auto callOp = cast<func::CallOp>(call);
    auto import = symbols.lookupNearestSymbolFrom<func::FuncOp>(
        callOp, callOp.getCalleeAttr());
    if (!import) {
      return callOp.emitError("cannot resolve the synchronous token import");
    }
    imports.insert(import);
  }
  llvm::SmallPtrSet<Operation *, 4> waiting(llvm::from_range, waitingCalls);
  for (Operation *operation : imports) {
    auto import = cast<func::FuncOp>(operation);
    auto marker = DictionaryAttr::get(
        context, NamedAttribute(StringAttr::get(context, kWaitArgumentAttr),
                                UnitAttr::get(context)));
    if (failed(import.insertArgument(import.getNumArguments(), tokenType,
                                     marker, import.getLoc()))) {
      return failure();
    }
    // A nested import and its consumers belong to that symbol table, even
    // when another import has the same name in the enclosing module.
    std::optional<SymbolTable::UseRange> uses =
        import.getSymbolUses(import->getParentOp());
    if (!uses) {
      return import.emitError("cannot find every call of this import");
    }
    for (const SymbolTable::SymbolUse &use : *uses) {
      auto callOp = dyn_cast<func::CallOp>(use.getUser());
      if (!callOp) {
        return use.getUser()->emitError(
            "a synchronous token call's import must only be called");
      }
      if (waiting.contains(callOp)) {
        continue;
      }
      OpBuilder builder(callOp);
      Value reached = mlir::stablehlo::CreateTokenOp::create(
          builder, callOp.getLoc(), tokenType);
      callOp->insertOperands(callOp->getNumOperands(), reached);
    }
  }
  return success();
}

} // namespace mlir::iree_compiler::stablehlo
