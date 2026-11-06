// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Bindings/Native/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::iree_compiler::IREE::ABI {

#define GEN_PASS_DEF_WRAPENTRYPOINTSPASS
#include "iree/compiler/Bindings/Native/Transforms/Passes.h.inc"

// Returns the invocation model specified on |op| or the |defaultModel|.
static IREE::ABI::InvocationModel
getInvocationModel(Operation *op, IREE::ABI::InvocationModel defaultModel) {
  auto modelAttr = op->getAttrOfType<StringAttr>("iree.abi.model");
  if (!modelAttr) {
    return defaultModel;
  } else if (modelAttr == "coarse-fences") {
    return IREE::ABI::InvocationModel::CoarseFences;
  } else {
    return IREE::ABI::InvocationModel::Sync;
  }
}

// Maps a source type to the native ABI type.
static Type mapToABIType(Type type) {
  if (isa<TensorType>(type)) {
    return IREE::HAL::BufferViewType::get(type.getContext());
  }
  return type;
}

// Verifies that |funcOp| does not contain unsupported unranked tensors.
static LogicalResult verifyABISignature(FunctionOpInterface funcOp) {
  auto hasUnrankedTensor = [](TypeRange types) {
    return llvm::any_of(types, llvm::IsaPred<UnrankedTensorType>);
  };
  if (hasUnrankedTensor(funcOp.getArgumentTypes()) ||
      hasUnrankedTensor(funcOp.getResultTypes())) {
    return funcOp.emitError()
           << "unranked tensor types are not supported in native ABI "
              "function signatures";
  }
  return success();
}

// Returns tied tensor input indices for the narrow native completion profile.
static FailureOr<llvm::SmallDenseSet<unsigned>>
validatePrepareWriteOperands(IREE::Util::FuncOp importOp) {
  llvm::SmallDenseSet<unsigned> operandIndices;
  auto functionType = cast<FunctionType>(importOp.getFunctionType());
  SmallVector<DictionaryAttr> resultAttrs;
  importOp.getAllResultAttrs(resultAttrs);
  auto tiedIndices = importOp.getTiedOperandsAttr();
  if (tiedIndices && !tiedIndices.empty() &&
      tiedIndices.size() != functionType.getNumResults()) {
    importOp.emitError("tied_operands count must match function results");
    return failure();
  }
  for (auto [resultIndex, resultAttr] : llvm::enumerate(resultAttrs)) {
    int64_t tiedIndex = IREE::Util::TiedOpInterface::kUntiedIndex;
    if (tiedIndices && !tiedIndices.empty()) {
      auto tiedIndexAttr = dyn_cast<IntegerAttr>(tiedIndices[resultIndex]);
      if (!tiedIndexAttr || !tiedIndexAttr.getType().isIndex()) {
        importOp.emitError("tied_operands must contain index attributes");
        return failure();
      }
      tiedIndex = tiedIndexAttr.getInt();
    }
    if (auto legacyTiedAttr = resultAttr.get("iree.abi.tied")) {
      auto legacyTiedIndex = dyn_cast<IntegerAttr>(legacyTiedAttr);
      if (!legacyTiedIndex || !legacyTiedIndex.getType().isInteger(64) ||
          tiedIndex < 0 || legacyTiedIndex.getInt() != tiedIndex) {
        importOp.emitError("tied result metadata must match tied_operands "
                           "before native wrapping");
        return failure();
      }
    }
    if (tiedIndex == IREE::Util::TiedOpInterface::kUntiedIndex) {
      continue;
    }
    if (tiedIndex < 0 || tiedIndex >= functionType.getNumInputs()) {
      importOp.emitError("tied result has an invalid operand index");
      return failure();
    }
    auto inputType = functionType.getInput(tiedIndex);
    auto resultType =
        dyn_cast<RankedTensorType>(functionType.getResult(resultIndex));
    auto rankedInputType = dyn_cast<RankedTensorType>(inputType);
    if (!resultType || !rankedInputType || resultType != rankedInputType ||
        resultType.getEncoding() || rankedInputType.getEncoding()) {
      importOp.emitError("prepare_write requires tied ranked unencoded tensors "
                         "with the exact input type");
      return failure();
    }
    if (!importOp.isPrivate() ||
        importOp.getArgAttr(tiedIndex, "iree.abi.encoding") ||
        importOp.getResultAttr(resultIndex, "iree.abi.encoding")) {
      importOp.emitError(
          "prepare_write requires private imports with unencoded tied tensors");
      return failure();
    }
    operandIndices.insert(tiedIndex);
  }
  return operandIndices;
}

// An export's internal dependency and completion fences: the wrapper supplies
// the first and consumes the second, and neither is part of the public ABI.
static constexpr StringLiteral kInvocationWaitAttr = "iree.abi.invocation_wait";
static constexpr StringLiteral kCompletionAttr = "iree.abi.completion";
// Marks a !hal.fence argument of a coarse-fences import that the import's
// wait fence includes; the native import does not take it.
static constexpr StringLiteral kWaitAttr = "iree.abi.wait";

// Returns the arguments of |op| marked with kWaitAttr.
static llvm::SmallDenseSet<unsigned> getWaitArgIndices(FunctionOpInterface op) {
  llvm::SmallDenseSet<unsigned> indices;
  for (unsigned i = 0, e = op.getNumArguments(); i < e; ++i) {
    if (op.getArgAttr(i, kWaitAttr)) {
      indices.insert(i);
    }
  }
  return indices;
}

static std::optional<unsigned> findHiddenArg(FunctionOpInterface op) {
  for (unsigned i = 0, e = op.getNumArguments(); i < e; ++i) {
    if (op.getArgAttr(i, kInvocationWaitAttr)) {
      return i;
    }
  }
  return std::nullopt;
}

static std::optional<unsigned> findHiddenResult(FunctionOpInterface op) {
  for (unsigned i = 0, e = op.getNumResults(); i < e; ++i) {
    if (op.getResultAttr(i, kCompletionAttr)) {
      return i;
    }
  }
  return std::nullopt;
}

static LogicalResult verifyHiddenFences(FunctionOpInterface op) {
  unsigned waits = 0;
  for (unsigned i = 0, e = op.getNumArguments(); i < e; ++i) {
    Attribute marker = op.getArgAttr(i, kInvocationWaitAttr);
    if (!marker) {
      continue;
    }
    ++waits;
    if (!isa<UnitAttr>(marker)) {
      return op.emitError()
             << "iree.abi.invocation_wait must be a unit attribute";
    }
    if (!isa<IREE::HAL::FenceType>(op.getArgumentTypes()[i])) {
      return op.emitError()
             << "iree.abi.invocation_wait requires a !hal.fence argument";
    }
  }
  unsigned completions = 0;
  for (unsigned i = 0, e = op.getNumResults(); i < e; ++i) {
    Attribute marker = op.getResultAttr(i, kCompletionAttr);
    if (!marker) {
      continue;
    }
    ++completions;
    if (!isa<UnitAttr>(marker)) {
      return op.emitError() << "iree.abi.completion must be a unit attribute";
    }
    if (!isa<IREE::HAL::FenceType>(op.getResultTypes()[i])) {
      return op.emitError()
             << "iree.abi.completion requires a !hal.fence result";
    }
  }
  if (!waits && !completions) {
    return success();
  }
  if (op.isExternal() || !op.isPublic()) {
    return op.emitError() << "iree.abi.completion and "
                             "iree.abi.invocation_wait are only valid on "
                             "exports";
  }
  if (waits > 1) {
    return op.emitError()
           << "only one argument may carry iree.abi.invocation_wait";
  }
  if (completions > 1) {
    return op.emitError() << "only one result may carry iree.abi.completion";
  }
  // The wrapper has no public value for a hidden fence, so no other ABI
  // metadata may claim one.
  if (std::optional<unsigned> wait = findHiddenArg(op)) {
    if (*wait != op.getNumArguments() - 1) {
      return op.emitError()
             << "iree.abi.invocation_wait must mark the last argument";
    }
    for (StringRef name :
         {"iree.abi.output", "iree.abi.transients", "iree.abi.encoding"}) {
      if (op.getArgAttr(*wait, name)) {
        return op.emitError()
               << "the iree.abi.invocation_wait argument cannot carry " << name;
      }
    }
  }
  if (std::optional<unsigned> completion = findHiddenResult(op)) {
    if (*completion != op.getNumResults() - 1) {
      return op.emitError() << "iree.abi.completion must mark the last result";
    }
    if (op.getResultAttr(*completion, "iree.abi.encoding")) {
      return op.emitError() << "the iree.abi.completion result cannot carry "
                               "iree.abi.encoding";
    }
    for (unsigned i = 0, e = op.getNumArguments(); i < e; ++i) {
      auto outputAttr = op.getArgAttrOfType<IntegerAttr>(i, "iree.abi.output");
      if (outputAttr && outputAttr.getInt() == *completion) {
        return op.emitError() << "iree.abi.output of argument " << i
                              << " names the iree.abi.completion result";
      }
    }
  }
  return success();
}

// Returns true if the given |attr| is a known ABI attribute that is only used
// by this pass.
static bool isABIAttr(NamedAttribute attr) {
  return attr.getName() == "iree.abi.affinity" ||
         attr.getName() == "iree.abi.encoding" ||
         attr.getName() == "iree.abi.model" ||
         attr.getName() == "iree.abi.await_completion" ||
         attr.getName() == "iree.abi.output" ||
         attr.getName() == "iree.abi.transients" ||
         attr.getName() == kCompletionAttr ||
         attr.getName() == kInvocationWaitAttr || attr.getName() == kWaitAttr;
}

// Removes all ABI attrs handled by this pass from all dictionaries.
static void stripABIAttrs(SmallVectorImpl<DictionaryAttr> &allAttrs) {
  for (auto &attrDict : allAttrs) {
    SmallVector<NamedAttribute> attrs;
    attrs.reserve(attrDict.size());
    for (auto attr : attrDict) {
      if (!isABIAttr(attr)) {
        attrs.push_back(attr);
      }
    }
    attrDict = DictionaryAttr::get(attrDict.getContext(), attrs);
  }
}

// Removes all ABI attrs from the |op| and its args/results.
static void stripABIAttrs(FunctionOpInterface op) {
  NamedAttrList attrs;
  for (auto attr : op->getAttrs()) {
    if (!isABIAttr(attr)) {
      attrs.push_back(attr);
    }
  }
  op->setAttrs(attrs);

  SmallVector<DictionaryAttr> argAttrs;
  op.getAllArgAttrs(argAttrs);
  stripABIAttrs(argAttrs);
  op.setAllArgAttrs(argAttrs);
  SmallVector<DictionaryAttr> resultAttrs;
  op.getAllResultAttrs(resultAttrs);
  stripABIAttrs(resultAttrs);
  op.setAllResultAttrs(resultAttrs);
}

template <typename T>
static T fallback(T optionalValue, T defaultValue) {
  return optionalValue ? optionalValue : defaultValue;
}

static Value resolveDevice(Location loc, Attribute affinityAttr,
                           OpBuilder &builder) {
  // TODO(benvanik): support other affinity types.
  if (auto deviceAffinityAttr =
          dyn_cast_if_present<IREE::HAL::DeviceAffinityAttr>(affinityAttr)) {
    return IREE::HAL::DeviceResolveOp::create(
               builder, loc, builder.getType<IREE::HAL::DeviceType>(),
               deviceAffinityAttr)
        .getResult(0);
  }
  // HACK: if no devices are available we get the first one available at
  // runtime. This is suboptimal but we expect most usage to have affinities
  // assigned prior to ABI conversion.
  return IREE::HAL::DeviceType::resolveAny(loc, builder);
}

// Represents another view of an already imported owned allocation using the
// same tensor value, so copy-on-write can see the aliases. Dynamic native views
// may reshape the allocation; explicit result placement may require a transfer.
static Value buildAliasedTensorResult(Location loc, Value imported,
                                      Value returnedView,
                                      Attribute importedAffinity,
                                      Attribute resultAffinity,
                                      OpBuilder &builder) {
  auto type = cast<RankedTensorType>(imported.getType());
  Value result = imported;
  if (!type.hasStaticShape()) {
    SmallVector<Value> resultDims;
    for (int64_t axis = 0; axis < type.getRank(); ++axis) {
      if (type.isDynamicDim(axis)) {
        resultDims.push_back(IREE::HAL::BufferViewDimOp::create(
            builder, loc, builder.getIndexType(), returnedView,
            builder.getIndexAttr(axis)));
      }
    }
    result = IREE::Flow::TensorReshapeOp::create(builder, loc, type, imported,
                                                 resultDims);
  }
  if (resultAffinity && resultAffinity != importedAffinity) {
    result = IREE::Flow::TensorTransferOp::create(builder, loc, result,
                                                  resultAffinity);
  }
  return result;
}

// Creates the corresponding wrapper function for the given import function.
static IREE::Util::FuncOp createImportWrapperFunc(
    IREE::ABI::InvocationModel invocationModel, FunctionOpInterface importOp,
    FunctionType oldImportType, FunctionType newImportType,
    StringRef privateName,
    const llvm::SmallDenseSet<unsigned> &prepareWriteOperands) {
  // A tied result returns storage created privately for this invocation.
  // Record this before wait arguments are removed from the native signature.
  SmallVector<int64_t> resultToPreparedOperand(oldImportType.getNumResults(),
                                               -1);
  if (!prepareWriteOperands.empty()) {
    auto import = cast<IREE::Util::FuncOp>(importOp.getOperation());
    for (auto [index, tie] : llvm::enumerate(
             import.getTiedOperandsAttr().getAsRange<IntegerAttr>())) {
      if (prepareWriteOperands.contains(tie.getInt())) {
        resultToPreparedOperand[index] = tie.getInt();
      }
    }
  }
  // Create the internal wrapper function with the original import signature.
  auto wrapperOp =
      IREE::Util::FuncOp::create(importOp.getLoc(), privateName, oldImportType);
  wrapperOp.setPrivate();

  // Copy arg/result attrs from the import op to the wrapper function.
  // We may want to remove them from the import but would need to filter.
  SmallVector<DictionaryAttr> argAttrDict;
  importOp.getAllArgAttrs(argAttrDict);
  // Read by the marshalling below, indexed like the original arguments.
  SmallVector<DictionaryAttr> originalArgAttrs(argAttrDict);
  stripABIAttrs(argAttrDict);
  wrapperOp.setAllArgAttrs(argAttrDict);
  SmallVector<DictionaryAttr> resultAttrDict;
  importOp.getAllResultAttrs(resultAttrDict);
  stripABIAttrs(resultAttrDict);
  wrapperOp.setAllResultAttrs(resultAttrDict);
  if (auto utilFunc = dyn_cast<IREE::Util::FuncOp>(importOp.getOperation())) {
    wrapperOp.setTiedOperandsAttr(utilFunc.getTiedOperandsAttr());
  }
  llvm::SmallDenseSet<unsigned> waitArgIndices = getWaitArgIndices(importOp);
  SmallVector<DictionaryAttr> importArgAttrs;
  for (auto [argIndex, attrs] : llvm::enumerate(originalArgAttrs)) {
    if (!waitArgIndices.contains(argIndex)) {
      importArgAttrs.push_back(attrs);
    }
  }
  switch (invocationModel) {
  default:
  case IREE::ABI::InvocationModel::Sync:
    break;
  case IREE::ABI::InvocationModel::CoarseFences:
    importArgAttrs.push_back(nullptr); // wait
    importArgAttrs.push_back(nullptr); // signal
    break;
  }
  importOp.setType(newImportType);
  importOp.setAllArgAttrs(importArgAttrs);
  // Ties of the native import count only the arguments it still takes.
  auto utilImport = dyn_cast<IREE::Util::FuncOp>(importOp.getOperation());
  if (utilImport && utilImport.getTiedOperandsAttr() &&
      !waitArgIndices.empty()) {
    SmallVector<int64_t> ties;
    for (APInt value :
         utilImport.getTiedOperandsAttr().getAsValueRange<IntegerAttr>()) {
      int64_t tie = value.getSExtValue();
      if (tie >= 0) {
        tie -= llvm::count_if(waitArgIndices,
                              [&](unsigned index) { return index < tie; });
      }
      ties.push_back(tie);
    }
    utilImport.setTiedOperandsAttr(OpBuilder(importOp).getIndexArrayAttr(ties));
    for (auto [index, tie] : llvm::enumerate(ties)) {
      if (auto legacy = utilImport.getResultAttrOfType<IntegerAttr>(
              index, "iree.abi.tied")) {
        utilImport.setResultAttr(index, "iree.abi.tied",
                                 IntegerAttr::get(legacy.getType(), tie));
      }
    }
  }

  auto *entryBlock = wrapperOp.addEntryBlock();
  auto entryBuilder = OpBuilder::atBlockBegin(entryBlock);

  // Gather tensor arguments we may need to handle specially.
  SmallVector<Value> entryArgs = {entryBlock->getArguments().begin(),
                                  entryBlock->getArguments().end()};
  SmallVector<Value> waitArgs;
  for (unsigned argIndex : llvm::seq<unsigned>(entryArgs.size())) {
    if (waitArgIndices.contains(argIndex)) {
      waitArgs.push_back(entryArgs[argIndex]);
    }
  }
  SmallVector<size_t> tensorArgIndices;
  SmallVector<Value> tensorArgs;
  for (unsigned argIndex : llvm::seq<unsigned>(entryArgs.size())) {
    if (!prepareWriteOperands.contains(argIndex)) {
      continue;
    }
    Value arg = entryArgs[argIndex];
    auto dynamicDims = IREE::Util::buildDynamicDimsForValue(importOp.getLoc(),
                                                            arg, entryBuilder);
    auto prepareWrite = IREE::HAL::TensorPrepareWriteOp::create(
        entryBuilder, importOp.getLoc(), arg.getType(), arg, dynamicDims);
    entryArgs[argIndex] = prepareWrite.getResult();
  }
  for (auto [argIndex, arg] : llvm::enumerate(entryArgs)) {
    auto oldType = oldImportType.getInput(argIndex);
    if (isa<TensorType>(oldType)) {
      tensorArgIndices.push_back(argIndex);
      tensorArgs.push_back(arg);
    }
  }

  // Side-effecting imports need a host wait when they have no tensor results.
  // An explicit completion contract also requests a wait.
  // We could add more configuration options here but for now we require that
  // users mark their functions 'nosideeffects' to avoid the host wait.
  const bool hasSideEffects = !importOp->hasAttr("nosideeffects");
  const bool explicitAwait = importOp->hasAttr("iree.abi.await_completion");

  // Fetch and normalize any explicitly assigned affinity.
  auto defaultAffinityAttr = importOp->getAttr("iree.abi.affinity");
  if (defaultAffinityAttr) {
    importOp->setAttr("stream.affinity", defaultAffinityAttr);
  }

  // When running async we insert a barrier on tensor arguments and attach that
  // to the fence we pass to the import for waiting. We'll also allocate the
  // signal fence that the import must signal when the returned tensors are
  // ready.
  Value waitFence;
  Value signalFence;
  switch (invocationModel) {
  default:
  case IREE::ABI::InvocationModel::Sync:
    // No fences.
    break;
  case IREE::ABI::InvocationModel::CoarseFences: {
    Value device =
        resolveDevice(importOp.getLoc(), defaultAffinityAttr, entryBuilder);

    // When exporting a fence we need to put a barrier between the rest of the
    // program and the tensors consumed by the import.
    if (tensorArgs.empty() && waitArgs.empty()) {
      // No tensors passed to the import - pass in an immediate signal.
      waitFence = IREE::Util::NullOp::create(
          entryBuilder, importOp.getLoc(),
          entryBuilder.getType<IREE::HAL::FenceType>());
    } else if (!tensorArgs.empty()) {
      waitFence = IREE::HAL::FenceCreateOp::create(
          entryBuilder, importOp.getLoc(),
          entryBuilder.getType<IREE::HAL::FenceType>(), device,
          IREE::HAL::FenceFlagBitfield::None);
      auto barrierOp = IREE::HAL::TensorBarrierOp::create(
          entryBuilder, importOp.getLoc(), tensorArgs, waitFence);
      for (auto [argIndex, readyArg] :
           llvm::zip_equal(tensorArgIndices, barrierOp.getResults())) {
        entryArgs[argIndex] = readyArg;
      }
    }
    // The import also waits on the fences the caller marked.
    if (!waitArgs.empty()) {
      SmallVector<Value> fences(waitArgs);
      if (waitFence) {
        fences.push_back(waitFence);
      }
      waitFence = fences.size() == 1
                      ? fences.front()
                      : IREE::HAL::FenceJoinOp::create(
                            entryBuilder, importOp.getLoc(),
                            entryBuilder.getType<IREE::HAL::FenceType>(),
                            IREE::HAL::FenceFlagBitfield::None, fences)
                            .getResult();
    }

    // When the import produces resources we need to pass in a fence it can
    // signal when execution is ready.
    // TODO(benvanik): always pass in a signal fence? could be useful if we
    // want to allow for async work using fences that's not device-related.
    const bool haveTensorResults =
        llvm::any_of(oldImportType.getResults(), llvm::IsaPred<TensorType>);
    if (!haveTensorResults && !hasSideEffects && !explicitAwait) {
      // No tensors returned from import - pass in an immediate signal.
      signalFence = IREE::Util::NullOp::create(
          entryBuilder, importOp.getLoc(),
          entryBuilder.getType<IREE::HAL::FenceType>());
    } else {
      signalFence = IREE::HAL::FenceCreateOp::create(
          entryBuilder, importOp.getLoc(),
          entryBuilder.getType<IREE::HAL::FenceType>(), device,
          IREE::HAL::FenceFlagBitfield::None);
    }
    break;
  }
  }

  // Marshal arguments.
  SmallVector<Value> arguments;
  for (auto [argIndex, arg] : llvm::enumerate(entryArgs)) {
    if (waitArgIndices.contains(argIndex)) {
      continue;
    }
    auto oldType = oldImportType.getInput(argIndex);
    auto newType = newImportType.getInput(arguments.size());
    if (isa<TensorType>(oldType)) {
      // This is where we could perform type casting or in-place storage binding
      // if the user had any attrs specifying it.
      // NOTE: we insert a barrier on this above if needed so that the wait
      // fence will be signaled when the tensor is ready for consumption by the
      // import.
      DictionaryAttr argAttrs = originalArgAttrs[argIndex];
      auto encodingAttr =
          argAttrs ? argAttrs.getAs<TypeAttr>("iree.abi.encoding") : TypeAttr();
      auto tensorExportOp = IREE::HAL::TensorExportOp::create(
          entryBuilder, arg.getLoc(), newType, arg,
          fallback(encodingAttr, TypeAttr::get(oldType)),
          /*name=*/nullptr,
          fallback(argAttrs ? argAttrs.get("iree.abi.affinity") : Attribute(),
                   defaultAffinityAttr));
      arguments.push_back(tensorExportOp.getTarget());
    } else {
      arguments.push_back(arg);
    }
  }
  if (waitFence) {
    arguments.push_back(waitFence);
  }
  if (signalFence) {
    arguments.push_back(signalFence);
  }

  // Make the call with the updated types.
  auto utilImportOp = dyn_cast<IREE::Util::FuncOp>(importOp.getOperation());
  auto tiedOperandsAttr =
      utilImportOp ? utilImportOp.getTiedOperandsAttr() : ArrayAttr();
  auto callOp = IREE::Util::CallOp::create(
      entryBuilder, importOp.getLoc(), importOp, arguments, tiedOperandsAttr);

  // An explicit completion contract waits even when tensor results could
  // otherwise carry the signal fence. Side effects without tensor results
  // also require a host wait because no result can carry their completion.
  const bool haveTensorResults =
      llvm::any_of(oldImportType.getResults(), llvm::IsaPred<TensorType>);
  const bool mustAwait =
      signalFence && (explicitAwait || (hasSideEffects && !haveTensorResults));
  if (mustAwait) {
    // Imports using coarse fences must wait on the incoming fence before
    // accessing tensor arguments, then signal this fence only after their
    // results and side effects are complete. Asynchronous failures must be
    // reflected by the signal fence so this host wait can propagate them.
    auto timeoutMillis =
        arith::ConstantIntOp::create(entryBuilder, importOp.getLoc(), -1, 32);
    auto awaitOp = IREE::HAL::FenceAwaitOp::create(
        entryBuilder, importOp.getLoc(), entryBuilder.getI32Type(),
        timeoutMillis, IREE::HAL::WaitFlagBitfield::None, signalFence);
    IREE::Util::StatusCheckOkOp::create(entryBuilder, importOp.getLoc(),
                                        awaitOp.getStatus(),
                                        "failed to await native import");
  }

  // Marshal results. Import each owned allocation once, retaining a common
  // tensor source for aliased results even when their views have other shapes.
  struct ImportedResult {
    Value tensor;
    Attribute affinity;
  };
  DenseMap<int64_t, ImportedResult> preparedOperandToResult;
  SmallVector<Value> results;
  for (auto [resultIndex, result] : llvm::enumerate(callOp.getResults())) {
    auto oldType = oldImportType.getResult(resultIndex);
    if (isa<TensorType>(oldType)) {
      // NOTE: we set the import pending on the signal fence from the import
      // indicating when the returned tensor is ready for consumption by the
      // program.
      auto encodingAttr = importOp.getResultAttrOfType<TypeAttr>(
          resultIndex, "iree.abi.encoding");
      auto consumeAttr = importOp.getResultAttrOfType<UnitAttr>(
          resultIndex, "iree.abi.consume");
      auto affinityAttr =
          importOp.getResultAttr(resultIndex, "iree.abi.affinity");
      Attribute resultAffinity = fallback(affinityAttr, defaultAffinityAttr);
      int64_t preparedOperand = resultToPreparedOperand[resultIndex];
      auto existing = preparedOperandToResult.find(preparedOperand);
      if (preparedOperand >= 0 && existing != preparedOperandToResult.end()) {
        results.push_back(buildAliasedTensorResult(
            importOp.getLoc(), existing->second.tensor, result,
            existing->second.affinity, resultAffinity, entryBuilder));
        continue;
      }
      auto tensorImportOp = IREE::HAL::TensorImportOp::create(
          entryBuilder, importOp.getLoc(), oldType, result,
          fallback(encodingAttr, TypeAttr::get(oldType)),
          static_cast<bool>(consumeAttr) || preparedOperand >= 0, signalFence,
          /*name=*/nullptr, fallback(affinityAttr, defaultAffinityAttr));
      results.push_back(tensorImportOp);
      if (preparedOperand >= 0) {
        preparedOperandToResult.try_emplace(
            preparedOperand, ImportedResult{tensorImportOp, resultAffinity});
      }
    } else {
      results.push_back(result);
    }
  }

  IREE::Util::ReturnOp::create(entryBuilder, importOp.getLoc(), results);

  stripABIAttrs(importOp);

  // Set the HAL ABI convention attribute on the import wrapper.
  // If we awaited then the wrapper is synchronous regardless of invocation
  // model. Otherwise, follow the module's invocation model.
  IREE::HAL::ExecutionModel executionModel;
  if (mustAwait) {
    executionModel = IREE::HAL::ExecutionModel::Synchronous;
  } else {
    executionModel = invocationModel == IREE::ABI::InvocationModel::CoarseFences
                         ? IREE::HAL::ExecutionModel::CoarseFences
                         : IREE::HAL::ExecutionModel::Synchronous;
  }
  IREE::HAL::ABIConventionAttr::setExecutionModel(wrapperOp, executionModel);

  return wrapperOp;
}

// Updates |importOp| to use the native ABI and creates a wrapper function that
// preserves the original behavior. All callers will be updated to point at the
// new wrapper function.
static LogicalResult
wrapImportFunc(IREE::ABI::InvocationModel invocationModel,
               mlir::ModuleOp moduleOp, FunctionOpInterface importOp,
               SymbolTable &symbolTable,
               const llvm::SmallDenseSet<unsigned> &prepareWriteOperands) {
  // Replace all existing calls to the import to instead call the wrapper.
  auto publicName = importOp.getName().str();
  auto privateName = "_" + publicName;
  auto privateNameAttr =
      mlir::StringAttr::get(importOp.getContext(), privateName);
  if (failed(symbolTable.replaceAllSymbolUses(importOp, privateNameAttr,
                                              moduleOp))) {
    return importOp.emitError() << "unknown symbol table op encountered; "
                                   "cannot fix up symbol names";
  }

  // Convert import signature types to those required by the binding ABI.
  llvm::SmallDenseSet<unsigned> waitArgIndices = getWaitArgIndices(importOp);
  SmallVector<Type> inputTypes;
  for (auto [argIndex, oldType] :
       llvm::enumerate(importOp.getArgumentTypes())) {
    if (!waitArgIndices.contains(argIndex)) {
      inputTypes.push_back(mapToABIType(oldType));
    }
  }
  auto fenceType = IREE::HAL::FenceType::get(importOp.getContext());
  switch (invocationModel) {
  default:
  case IREE::ABI::InvocationModel::Sync:
    break;
  case IREE::ABI::InvocationModel::CoarseFences:
    inputTypes.push_back(fenceType); // wait
    inputTypes.push_back(fenceType); // signal
    break;
  }
  SmallVector<Type> resultTypes;
  for (auto oldType : importOp.getResultTypes()) {
    resultTypes.push_back(mapToABIType(oldType));
  }
  auto newImportType =
      FunctionType::get(importOp.getContext(), inputTypes, resultTypes);

  // Create the wrapper function that matches the original internal types but
  // calls out to the updated import using ABI types.
  auto wrapperOp = createImportWrapperFunc(
      invocationModel, importOp, cast<FunctionType>(importOp.getFunctionType()),
      newImportType, privateName, prepareWriteOperands);
  if (!wrapperOp) {
    return failure();
  }
  moduleOp.insert(++Block::iterator(importOp), wrapperOp);

  // Update the import to the new type and mark it as being converted so we
  // don't try to convert it again.
  importOp->setAttr("iree.abi.stub", UnitAttr::get(importOp.getContext()));

  return success();
}

static StringAttr getNameFromDictAttr(DictionaryAttr attr) {
  return attr ? attr.getAs<StringAttr>("iree.abi.name") : nullptr;
}

static StringAttr inferArgumentName(MLIRContext *context, int index,
                                    DictionaryAttr attrs) {
  if (auto attrName = getNameFromDictAttr(attrs)) {
    return attrName;
  }
  return StringAttr::get(context, "input" + std::to_string(index));
}

static StringAttr inferResultName(MLIRContext *context, int index,
                                  DictionaryAttr attrs) {
  if (auto attrName = getNameFromDictAttr(attrs)) {
    return attrName;
  }
  return StringAttr::get(context, "output" + std::to_string(index));
}

static DictionaryAttr getIOAttr(ArrayAttr allAttrs, unsigned i) {
  if (!allAttrs) {
    return nullptr;
  }
  return cast_or_null<DictionaryAttr>(allAttrs.getValue()[i]);
}

static void formatIOAttr(DictionaryAttr attrs, llvm::raw_ostream &os) {
  if (!attrs || attrs.empty()) {
    return;
  }
  auto shouldIncludeAttr = [](const NamedAttribute &attr) {
    return attr.getName().getValue() != "iree.abi.name";
  };
  if (llvm::none_of(attrs, shouldIncludeAttr)) {
    return;
  }
  os << " {";
  llvm::interleaveComma(llvm::make_filter_range(attrs, shouldIncludeAttr), os,
                        [&](auto argAttr) {
                          os << argAttr.getName().getValue();
                          os << " = ";
                          os << argAttr.getValue();
                        });
  os << "}";
}

// Returns a string representing the |exportOp| in a human-friendly way.
// This doesn't have to match the exact MLIR (though could) as the intent is for
// it to be helpful instead of something a user could compile. This means we
// want to bake away argument/result attributes if we can do something
// meaningful with them (like names).
StringAttr formatSourceDeclaration(IREE::ABI::InvocationModel invocationModel,
                                   FunctionOpInterface exportOp,
                                   StringRef publicName, ArrayAttr allArgAttrs,
                                   ArrayAttr allResultAttrs,
                                   function_ref<Type(Type)> mapType) {
  std::optional<unsigned> hiddenArg = findHiddenArg(exportOp);
  std::optional<unsigned> hiddenResult = findHiddenResult(exportOp);
  std::string decl;
  llvm::raw_string_ostream os(decl);
  switch (invocationModel) {
  default:
    assert(false && "unhandled invocation model");
    break;
  case IREE::ABI::InvocationModel::Sync:
    os << "sync ";
    break;
  case IREE::ABI::InvocationModel::CoarseFences:
    os << "async ";
    break;
  }
  os << "func @" << publicName;
  os << "(";
  unsigned publicIndex = 0;
  for (auto arg : exportOp.getArguments()) {
    if (arg.getArgNumber() == hiddenArg) {
      continue;
    }
    if (publicIndex > 0) {
      os << ", ";
    }
    os << "%";
    os << inferArgumentName(exportOp.getContext(), publicIndex++,
                            getIOAttr(allArgAttrs, arg.getArgNumber()))
              .getValue();
    os << ": " << (mapType ? mapType(arg.getType()) : arg.getType());
    if (auto argAttrs = getIOAttr(allArgAttrs, arg.getArgNumber())) {
      formatIOAttr(argAttrs, os);
    }
  }
  os << ") -> (";
  publicIndex = 0;
  for (auto [resultNumber, resultType] :
       llvm::enumerate(exportOp.getResultTypes())) {
    if (resultNumber == hiddenResult) {
      continue;
    }
    if (publicIndex > 0) {
      os << ", ";
    }
    os << "%";
    os << inferResultName(exportOp.getContext(), publicIndex++,
                          getIOAttr(allResultAttrs, resultNumber))
              .getValue();
    os << ": " << (mapType ? mapType(resultType) : resultType);
    if (auto resultAttrs = getIOAttr(allResultAttrs, resultNumber)) {
      formatIOAttr(resultAttrs, os);
    }
  }
  os << ")";
  return StringAttr::get(exportOp.getContext(), decl);
}

// Populates attributes on |wrapperOp| to support runtime reflection.
// These are attached to the exported function and can be queried at runtime
// with iree_vm_function_lookup_attr_by_name.
static void populateReflectionAttrs(IREE::ABI::InvocationModel invocationModel,
                                    FunctionOpInterface exportOp,
                                    IREE::Util::FuncOp wrapperOp) {
  auto *context = exportOp.getContext();
  SmallVector<NamedAttribute> attrs;

  if (auto reflectionAttr =
          exportOp->getAttrOfType<DictionaryAttr>("iree.reflection")) {
    llvm::append_range(attrs, reflectionAttr.getValue());
  }

  if (auto abiAttr = exportOp->getAttr("iree.abi")) {
    attrs.emplace_back("iree.abi", abiAttr);
  }

  switch (invocationModel) {
  default:
  case IREE::ABI::InvocationModel::Sync:
    break;
  case IREE::ABI::InvocationModel::CoarseFences:
    attrs.emplace_back("iree.abi.model",
                       StringAttr::get(context, "coarse-fences"));
    break;
  }

  // If not provided by the user add the source declaration as the MLIR type.
  // Users in source frontends can override this with something more natural
  // (python/whatever).
  if (auto declAttr = exportOp->getAttr("iree.abi.declaration")) {
    attrs.emplace_back("iree.abi.declaration", declAttr);
  } else {
    attrs.emplace_back("iree.abi.declaration",
                       formatSourceDeclaration(invocationModel, exportOp,
                                               wrapperOp.getName(),
                                               exportOp.getAllArgAttrs(),
                                               exportOp.getAllResultAttrs()));
  }

  if (!attrs.empty()) {
    auto reflectionAttr = DictionaryAttr::get(context, attrs);
    wrapperOp->setAttr("iree.reflection", reflectionAttr);
  }
}

// Creates the corresponding wrapper function for the given export function.
static IREE::Util::FuncOp
createExportWrapperFunc(IREE::ABI::InvocationModel invocationModel,
                        FunctionOpInterface exportOp, StringRef publicName) {
  // Copy arg/result attrs from the export op to the wrapper function.
  // We may want to remove them from the export but would need to filter.
  SmallVector<DictionaryAttr> argAttrDict;
  exportOp.getAllArgAttrs(argAttrDict);
  stripABIAttrs(argAttrDict);
  SmallVector<DictionaryAttr> resultAttrDict;
  exportOp.getAllResultAttrs(resultAttrDict);
  stripABIAttrs(resultAttrDict);
  std::optional<unsigned> invocationWaitIndex = findHiddenArg(exportOp);
  std::optional<unsigned> completionIndex = findHiddenResult(exportOp);
  if (invocationWaitIndex) {
    argAttrDict.erase(argAttrDict.begin() + *invocationWaitIndex);
  }
  if (completionIndex) {
    resultAttrDict.erase(resultAttrDict.begin() + *completionIndex);
  }
  // The wrapper's argument for export argument |i|.
  auto wrapperArgIndex = [&](unsigned i) {
    return invocationWaitIndex && i > *invocationWaitIndex ? i - 1 : i;
  };

  // Convert argument types to those required by the binding ABI.
  //
  // NOTE: this is where we could change our signature to provide additional
  // values from the runtime bindings as may be required - like semaphores for
  // async behavior or cancellation.
  SmallVector<Type> inputTypes;
  for (auto [i, oldType] : llvm::enumerate(exportOp.getArgumentTypes())) {
    if (i != invocationWaitIndex) {
      inputTypes.push_back(mapToABIType(oldType));
    }
  }
  auto fenceType = IREE::HAL::FenceType::get(exportOp.getContext());
  switch (invocationModel) {
  default:
  case IREE::ABI::InvocationModel::Sync:
    break;
  case IREE::ABI::InvocationModel::CoarseFences:
    inputTypes.push_back(fenceType); // wait
    inputTypes.push_back(fenceType); // signal
    argAttrDict.push_back(nullptr);  // wait
    argAttrDict.push_back(nullptr);  // signal
    break;
  }
  SmallVector<Type> resultTypes;
  for (auto [i, oldType] : llvm::enumerate(exportOp.getResultTypes())) {
    if (i != completionIndex) {
      resultTypes.push_back(mapToABIType(oldType));
    }
  }
  auto newExportType =
      FunctionType::get(exportOp.getContext(), inputTypes, resultTypes);

  // Update the import to the new type and mark it as being converted so we
  // don't try to convert it again.
  auto wrapperOp =
      IREE::Util::FuncOp::create(exportOp.getLoc(), publicName, newExportType);
  wrapperOp.setPublic();
  wrapperOp->setAttr("iree.abi.stub", UnitAttr::get(exportOp.getContext()));
  wrapperOp.setAllArgAttrs(argAttrDict);
  wrapperOp.setAllResultAttrs(resultAttrDict);

  // Populate the reflection attrs based on the original types.
  populateReflectionAttrs(invocationModel, exportOp, wrapperOp);
  exportOp->removeAttr("iree.reflection");

  // Fetch and normalize any explicitly assigned affinity.
  auto defaultAffinityAttr = exportOp->getAttr("iree.abi.affinity");
  if (defaultAffinityAttr) {
    exportOp->setAttr("stream.affinity", defaultAffinityAttr);
  }

  auto *entryBlock = wrapperOp.addEntryBlock();
  auto entryBuilder = OpBuilder::atBlockBegin(entryBlock);

  // Build a map of result value to the argument that has its backing storage.
  SmallVector<Value> resultStorages;
  resultStorages.resize(exportOp.getNumResults());
  for (unsigned i = 0; i < exportOp.getNumArguments(); ++i) {
    auto outputAttr =
        exportOp.getArgAttrOfType<IntegerAttr>(i, "iree.abi.output");
    if (!outputAttr) {
      continue;
    }
    // Today all outputs need to be a !hal.buffer - we could change this
    // in the future to be something more generalized.
    auto storageArg = entryBlock->getArgument(wrapperArgIndex(i));
    if (!isa<IREE::HAL::BufferType>(storageArg.getType()) &&
        !isa<IREE::HAL::BufferViewType>(storageArg.getType())) {
      exportOp.emitError() << "storage argument " << i
                           << " has an invalid type " << storageArg.getType()
                           << "; must be a !hal.buffer";
      return {};
    }
    resultStorages[outputAttr.getInt()] = storageArg;
  }

  // Find the transient storage buffer if provided.
  Value transientStorage;
  for (unsigned i = 0; i < exportOp.getNumArguments(); ++i) {
    if (exportOp.getArgAttrOfType<UnitAttr>(i, "iree.abi.transients")) {
      auto storageArg = entryBlock->getArgument(wrapperArgIndex(i));
      if (!llvm::isa<IREE::HAL::BufferType>(storageArg.getType()) &&
          !llvm::isa<IREE::HAL::BufferViewType>(storageArg.getType())) {
        exportOp.emitError() << "transient storage argument " << i
                             << " has an invalid type " << storageArg.getType()
                             << "; must be a !hal.buffer or !hal.buffer_view";
        return {};
      }
      if (transientStorage) {
        exportOp.emitError()
            << "only one argument may have the iree.abi.transients attribute";
        return {};
      }
      transientStorage = storageArg;
    }
  }

  // Build a map of each I/O argument to the fence that covers them.
  // TODO(benvanik): actually support a map; for now we just handle the 1:M
  // coarse mode where all inputs are covered by a single wait fence and all
  // outputs are covered by a single signal fence.
  Value waitFence;
  Value signalFence;
  switch (invocationModel) {
  default:
  case IREE::ABI::InvocationModel::Sync:
    break;
  case IREE::ABI::InvocationModel::CoarseFences:
    waitFence = entryBlock->getArgument(entryBlock->getNumArguments() - 2);
    signalFence = entryBlock->getArgument(entryBlock->getNumArguments() - 1);
    break;
  }

  // Marshal arguments.
  auto oldExportType = cast<FunctionType>(exportOp.getFunctionType());
  SmallVector<Value> arguments;
  for (unsigned argIndex = 0; argIndex < oldExportType.getNumInputs();
       ++argIndex) {
    auto oldType = oldExportType.getInput(argIndex);
    if (argIndex == invocationWaitIndex) {
      // Without a caller fence the body may start at once.
      arguments.push_back(waitFence
                              ? waitFence
                              : IREE::Util::NullOp::create(
                                    entryBuilder, exportOp.getLoc(), fenceType)
                                    .getResult());
      continue;
    }
    Value arg = entryBlock->getArgument(wrapperArgIndex(argIndex));
    if (isa<TensorType>(oldType)) {
      auto encodingAttr =
          exportOp.getArgAttrOfType<TypeAttr>(argIndex, "iree.abi.encoding");
      auto consumeAttr =
          exportOp.getArgAttrOfType<UnitAttr>(argIndex, "iree.abi.consume");
      auto outputAttr =
          exportOp.getArgAttrOfType<IntegerAttr>(argIndex, "iree.abi.output");
      auto affinityAttr = exportOp.getArgAttr(argIndex, "iree.abi.affinity");
      auto argName = inferArgumentName(entryBuilder.getContext(), argIndex,
                                       exportOp.getArgAttrDict(argIndex));
      auto tensorImportOp = IREE::HAL::TensorImportOp::create(
          entryBuilder, arg.getLoc(), oldType, arg,
          fallback(encodingAttr, TypeAttr::get(oldType)),
          /*consume=*/consumeAttr || outputAttr, waitFence, argName,
          fallback(affinityAttr, defaultAffinityAttr));
      arguments.push_back(tensorImportOp.getTarget());
    } else {
      arguments.push_back(arg);
    }
  }

  // Make the call with the original types.
  auto callOp = IREE::Util::CallOp::create(entryBuilder, exportOp.getLoc(),
                                           exportOp, arguments);
  auto asyncResults = llvm::to_vector(callOp.getResults());

  // Alias results to storage buffers if provided.
  for (unsigned resultIndex = 0; resultIndex < asyncResults.size();
       ++resultIndex) {
    if (!resultStorages[resultIndex]) {
      continue;
    }
    auto source = asyncResults[resultIndex];
    auto sourceDims = IREE::Util::buildDynamicDimsForValue(
        exportOp.getLoc(), source, entryBuilder);
    auto aliasOp = IREE::HAL::TensorAliasOp::create(
        entryBuilder, exportOp.getLoc(), source.getType(), source, sourceDims,
        resultStorages[resultIndex], waitFence,
        fallback(exportOp.getResultAttr(resultIndex, "iree.abi.affinity"),
                 defaultAffinityAttr));
    asyncResults[resultIndex] = cast<OpResult>(aliasOp.getResult());
  }

  // Annotate transient storage on produced results, if provided.
  // The op indicates "any transient memory used for producing this value should
  // be allocated from this storage."
  if (transientStorage) {
    for (auto [resultIndex, result] : llvm::enumerate(asyncResults)) {
      if (llvm::isa<TensorType>(result.getType())) {
        auto sourceDims = IREE::Util::buildDynamicDimsForValue(
            exportOp.getLoc(), result, entryBuilder);
        auto transientsOp = IREE::HAL::TensorTransientsOp::create(
            entryBuilder, exportOp.getLoc(), result.getType(), result,
            sourceDims, transientStorage,
            fallback(exportOp.getResultAttr(resultIndex, "iree.abi.affinity"),
                     defaultAffinityAttr));
        asyncResults[resultIndex] = cast<OpResult>(transientsOp.getResult());
      }
    }
  }

  Value completion = completionIndex ? asyncResults[*completionIndex] : Value();

  // Insert a barrier if requested - all tensors will be calculated and the
  // fence will be signaled. Note that even if there are no tensor results we
  // need to signal the fence.
  if (signalFence) {
    SmallVector<Value> asyncTensors;
    SmallVector<unsigned> asyncTensorIndices;
    for (auto [resultIndex, result] : llvm::enumerate(asyncResults)) {
      if (isa<TensorType>(result.getType())) {
        asyncTensors.push_back(result);
        asyncTensorIndices.push_back(resultIndex);
      }
    }
    // The caller's fence waits on the body's effects as well as its tensors.
    Value readyFence = completion ? Value() : signalFence;
    if (!asyncTensors.empty()) {
      if (!readyFence) {
        readyFence = IREE::HAL::FenceCreateOp::create(
            entryBuilder, exportOp.getLoc(), fenceType,
            resolveDevice(exportOp.getLoc(), defaultAffinityAttr, entryBuilder),
            IREE::HAL::FenceFlagBitfield::None);
      }
      auto barrierOp = IREE::HAL::TensorBarrierOp::create(
          entryBuilder, exportOp.getLoc(), asyncTensors, readyFence);
      for (auto [resultIndex, ready] :
           llvm::zip_equal(asyncTensorIndices, barrierOp.getResults())) {
        asyncResults[resultIndex] = ready;
      }
    }
    if (completion) {
      Value barrierWait = completion;
      if (readyFence) {
        barrierWait = IREE::HAL::FenceJoinOp::create(
            entryBuilder, exportOp.getLoc(), fenceType,
            IREE::HAL::FenceFlagBitfield::None,
            ValueRange{readyFence, completion});
      }
      Value queueAffinity =
          arith::ConstantIntOp::create(entryBuilder, exportOp.getLoc(), -1, 64);
      IREE::HAL::DeviceQueueBarrierOp::create(
          entryBuilder, exportOp.getLoc(),
          resolveDevice(exportOp.getLoc(), defaultAffinityAttr, entryBuilder),
          queueAffinity, barrierWait, signalFence,
          IREE::HAL::ExecuteFlagBitfield::None);
    } else if (asyncTensors.empty()) {
      // TODO(benvanik): maybe use a global timeline? global stores may not
      // have completed by now in cases where the user wants to loop back.
      IREE::HAL::FenceSignalOp::create(entryBuilder, exportOp.getLoc(),
                                       signalFence);
    }
  } else if (completion) {
    auto timeoutMillis =
        arith::ConstantIntOp::create(entryBuilder, exportOp.getLoc(), -1, 32);
    auto awaitOp = IREE::HAL::FenceAwaitOp::create(
        entryBuilder, exportOp.getLoc(), entryBuilder.getI32Type(),
        timeoutMillis, IREE::HAL::WaitFlagBitfield::None, completion);
    IREE::Util::StatusCheckOkOp::create(entryBuilder, exportOp.getLoc(),
                                        awaitOp.getStatus(),
                                        "failed to complete the invocation");
  }

  // Marshal results.
  SmallVector<Value> results;
  for (auto [resultIndex, result] : llvm::enumerate(asyncResults)) {
    if (resultIndex == completionIndex) {
      continue;
    }
    auto oldType = oldExportType.getResult(resultIndex);
    auto newType = newExportType.getResult(results.size());
    if (isa<TensorType>(oldType)) {
      auto encodingAttr = exportOp.getResultAttrOfType<TypeAttr>(
          resultIndex, "iree.abi.encoding");
      auto affinityAttr =
          exportOp.getResultAttr(resultIndex, "iree.abi.affinity");
      auto resultName =
          inferResultName(entryBuilder.getContext(), resultIndex,
                          exportOp.getResultAttrDict(resultIndex));
      auto dynamicDims = IREE::Util::buildDynamicDimsForValue(
          result.getLoc(), result, entryBuilder);
      auto tensorExportOp = IREE::HAL::TensorExportOp::create(
          entryBuilder, result.getLoc(), newType, result,
          fallback(encodingAttr, TypeAttr::get(result.getType())), dynamicDims,
          resultName, fallback(affinityAttr, defaultAffinityAttr));
      results.push_back(tensorExportOp);
    } else {
      results.push_back(result);
    }
  }

  stripABIAttrs(exportOp);

  // Set the HAL ABI convention attribute on the export wrapper.
  IREE::HAL::ABIConventionAttr::setExecutionModel(
      exportOp, invocationModel == IREE::ABI::InvocationModel::CoarseFences
                    ? IREE::HAL::ExecutionModel::CoarseFences
                    : IREE::HAL::ExecutionModel::Synchronous);

  IREE::Util::ReturnOp::create(entryBuilder, exportOp.getLoc(), results);
  return wrapperOp;
}

// A tied export result would claim the caller's argument storage, which the
// native ABI expresses only through iree.abi.output.
static LogicalResult verifyUntiedExport(IREE::Util::FuncOp exportOp) {
  ArrayAttr ties = exportOp.getTiedOperandsAttr();
  for (unsigned i = 0, e = exportOp.getNumResults(); i < e; ++i) {
    bool tied = static_cast<bool>(exportOp.getResultAttr(i, "iree.abi.tied"));
    if (!tied && ties && i < ties.size()) {
      auto tie = dyn_cast<IntegerAttr>(ties[i]);
      tied = tie && tie.getInt() != IREE::Util::TiedOpInterface::kUntiedIndex;
    }
    if (tied) {
      return exportOp.emitError()
             << "native ABI exports do not support tied results; use "
                "iree.abi.output on an argument to provide result storage "
                "(result "
             << i << ")";
    }
  }
  return success();
}

// Replaces |exportOp| with a wrapper function that exports the native ABI.
// The original function will be made private and be renamed.
// This allows us to support multiple binding schemes as transforms from other
// bindings can also perform their own equivalent wrapping.
static LogicalResult wrapExportFunc(IREE::ABI::InvocationModel invocationModel,
                                    mlir::ModuleOp moduleOp,
                                    FunctionOpInterface exportOp,
                                    SymbolTable &symbolTable) {
  // Rename the original function so that our wrapper can use the original
  // name in its public definition.
  auto publicName = exportOp.getName().str();
  auto privateName = "_" + publicName;
  if (failed(symbolTable.rename(exportOp, privateName))) {
    return exportOp.emitError() << "unknown symbol table op encountered; "
                                   "cannot fix up symbol names";
  }
  exportOp.setPrivate();

  // Create the wrapper function that conforms to the IREE native ABI and
  // marshals arguments/results to the original function.
  auto wrapperOp =
      createExportWrapperFunc(invocationModel, exportOp, publicName);
  if (!wrapperOp) {
    return failure();
  }
  symbolTable.insert(wrapperOp, Block::iterator(exportOp));

  return success();
}

// Wraps all entry points in a function that is compatible with the
// expected invocation semantics of bindings following the native IREE ABI.
// Imports are also handled as they are entry points in another module.
class WrapEntryPointsPass final
    : public impl::WrapEntryPointsPassBase<WrapEntryPointsPass> {
public:
  using Base::Base;

  WrapEntryPointsPass(IREE::ABI::InvocationModel invocationModel) {
    this->invocationModel = invocationModel;
  }

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();

    // Gather functions that need wrapping.
    SmallVector<FunctionOpInterface> importOps;
    SmallVector<FunctionOpInterface> exportOps;
    for (auto funcOp : moduleOp.getOps<IREE::Util::FuncOp>()) {
      // Ignore functions already marked as having their ABI goo handled.
      if (funcOp->hasAttr("iree.abi.stub")) {
        continue;
      }
      if (!funcOp.isExternal() && !funcOp.isPublic()) {
        continue;
      }
      if (failed(verifyABISignature(funcOp))) {
        return signalPassFailure();
      }
      if (funcOp.isExternal()) {
        // Imported function.
        importOps.push_back(funcOp);
      } else {
        // Exported function.
        exportOps.push_back(funcOp);
      }
    }

    // Validate wait arguments before wrapping any function.
    for (auto funcOp : moduleOp.getOps<IREE::Util::FuncOp>()) {
      for (unsigned argIndex : getWaitArgIndices(funcOp)) {
        if (!isa<UnitAttr>(funcOp.getArgAttr(argIndex, kWaitAttr))) {
          funcOp.emitError("iree.abi.wait must be a unit attribute");
          return signalPassFailure();
        }
        if (!funcOp.isExternal()) {
          funcOp.emitError("iree.abi.wait is only valid on imports");
          return signalPassFailure();
        }
        if (!isa<IREE::HAL::FenceType>(funcOp.getArgumentTypes()[argIndex])) {
          funcOp.emitError(
              "iree.abi.wait is only valid on !hal.fence arguments");
          return signalPassFailure();
        }
        if (getInvocationModel(funcOp, invocationModel) !=
            IREE::ABI::InvocationModel::CoarseFences) {
          funcOp.emitError("iree.abi.wait requires a coarse-fences import");
          return signalPassFailure();
        }
      }
    }

    DenseMap<Operation *, llvm::SmallDenseSet<unsigned>>
        prepareWriteOperandsByImport;
    // Validate explicit completion contracts before wrapping any function so
    // a later invalid import cannot leave earlier imports rewritten.
    for (auto funcOp : moduleOp.getOps<IREE::Util::FuncOp>()) {
      auto awaitAttr = funcOp->getAttr("iree.abi.await_completion");
      if (!awaitAttr) {
        continue;
      }
      if (!isa<UnitAttr>(awaitAttr)) {
        funcOp.emitError("iree.abi.await_completion must be a unit attribute");
        return signalPassFailure();
      }
      if (!funcOp.isExternal()) {
        funcOp.emitError("iree.abi.await_completion is only valid on imports");
        return signalPassFailure();
      }
      auto modelAttr = funcOp->getAttr("iree.abi.model");
      if (modelAttr && !isa<StringAttr>(modelAttr)) {
        funcOp.emitError("iree.abi.model must be a string attribute when "
                         "iree.abi.await_completion is set");
        return signalPassFailure();
      }
      if (getInvocationModel(funcOp, invocationModel) !=
          IREE::ABI::InvocationModel::CoarseFences) {
        funcOp.emitError("iree.abi.await_completion requires coarse-fences "
                         "invocation model");
        return signalPassFailure();
      }
      auto operands = validatePrepareWriteOperands(funcOp);
      if (failed(operands)) {
        return signalPassFailure();
      }
      prepareWriteOperandsByImport[funcOp] = std::move(*operands);
    }
    for (auto exportOp : exportOps) {
      if (failed(verifyUntiedExport(cast<IREE::Util::FuncOp>(exportOp)))) {
        return signalPassFailure();
      }
    }
    for (auto funcOp : moduleOp.getOps<IREE::Util::FuncOp>()) {
      if (failed(verifyHiddenFences(funcOp))) {
        return signalPassFailure();
      }
    }
    if (importOps.empty() && exportOps.empty()) {
      return; // no-op
    }

    SymbolTable symbolTable(moduleOp);

    // Create a wrapper function for each imported function.
    // This will preserve the internal types (tensors/etc) but change the
    // import to taking the ABI types and rewrite calls.
    for (auto importOp : importOps) {
      if (failed(wrapImportFunc(getInvocationModel(importOp, invocationModel),
                                moduleOp, importOp, symbolTable,
                                prepareWriteOperandsByImport[importOp]))) {
        return signalPassFailure();
      }
    }

    // Create a wrapper function for each exported function.
    // This will change the export to taking the ABI types and preserve the
    // internal types.
    for (auto exportOp : exportOps) {
      if (failed(wrapExportFunc(getInvocationModel(exportOp, invocationModel),
                                moduleOp, exportOp, symbolTable))) {
        return signalPassFailure();
      }
    }
  }
};

} // namespace mlir::iree_compiler::IREE::ABI
