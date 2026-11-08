// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "compiler/plugins/input/StableHLO/Conversion/CompositePlacement.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOCustomCallMetadata.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOPrivateTuples.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_REWRITEREGISTEREDCUSTOMCALLSANDCOMPOSITESPASS
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistryPasses.h.inc"

namespace {

struct TensorLeafPath {
  Type type;
  SmallVector<int64_t> path;
};

static void flattenTensorLeafTypes(Type type, SmallVector<int64_t> &path,
                                   SmallVectorImpl<TensorLeafPath> &leaves) {
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    for (auto [index, elementType] : llvm::enumerate(tupleType.getTypes())) {
      path.push_back(index);
      flattenTensorLeafTypes(elementType, path, leaves);
      path.pop_back();
    }
    return;
  }
  leaves.push_back({type, path});
}

static int64_t findTensorLeaf(ArrayRef<TensorLeafPath> leaves,
                              ArrayRef<int64_t> path) {
  for (auto [index, leaf] : llvm::enumerate(leaves)) {
    if (leaf.path == path) {
      return static_cast<int64_t>(index);
    }
  }
  return -1;
}

static bool flattenTensorValue(Value value, SmallVectorImpl<Value> &leaves) {
  auto tupleType = dyn_cast<TupleType>(value.getType());
  if (!tupleType) {
    leaves.push_back(value);
    return true;
  }
  auto tupleOp = value.getDefiningOp<mlir::stablehlo::TupleOp>();
  if (!tupleOp || tupleOp.getNumOperands() != tupleType.size()) {
    return false;
  }
  for (auto [index, elementType] : llvm::enumerate(tupleType.getTypes())) {
    Value element = tupleOp.getOperand(index);
    if (element.getType() != elementType ||
        !flattenTensorValue(element, leaves)) {
      return false;
    }
  }
  return true;
}

} // namespace

DictionaryAttr
getCompositeSpecializationAttributes(mlir::stablehlo::CompositeOp op) {
  DictionaryAttr attributes = op.getCompositeAttributes();
  if (!attributes.contains(kCompositeAffinityName)) {
    return attributes;
  }
  NamedAttrList specializationAttributes(attributes);
  specializationAttributes.erase(kCompositeAffinityName);
  return specializationAttributes.getDictionary(op.getContext());
}

LogicalResult
TargetRegistry::addCustomCall(StringRef name, CustomCallHandler handler,
                              DialectRegistration registerDialects,
                              AliasSupport aliases) {
  if (name.empty() || !handler) {
    return failure();
  }
  auto guardedHandler = [handler = std::move(handler),
                         aliases](mlir::stablehlo::CustomCallOp op,
                                  PatternRewriter &rewriter) -> LogicalResult {
    if (std::optional<std::string> reason =
            getUnsupportedAliasReason(op, aliases == AliasSupport::Tensor,
                                      aliases == AliasSupport::Buffer)) {
      return rewriter.notifyMatchFailure(op, *reason);
    }
    return handler(op, rewriter);
  };
  if (!customCalls
           .try_emplace(name,
                        Entry<CustomCallHandler>{std::move(guardedHandler),
                                                 std::move(registerDialects)})
           .second) {
    return failure();
  }
  customCallNames.push_back(name.str());
  if (aliases == AliasSupport::Tensor) {
    tensorAliasCustomCallNames.push_back(name.str());
  } else if (aliases == AliasSupport::Buffer) {
    bufferAliasCustomCallNames.push_back(name.str());
  }
  return success();
}

LogicalResult TargetRegistry::addSynchronousTokenCustomCall(
    StringRef name, CustomCallHandler handler,
    DialectRegistration registerDialects, AliasSupport aliases) {
  if (!handler) {
    return failure();
  }
  auto synchronousHandler =
      [handler = std::move(handler)](mlir::stablehlo::CustomCallOp op,
                                     PatternRewriter &rewriter) {
        if (!op.getHasSideEffect() ||
            op.getApiVersion() !=
                mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI) {
          return rewriter.notifyMatchFailure(
              op, "expected a side-effecting typed-FFI call");
        }
        return handler(op, rewriter);
      };
  if (failed(addCustomCall(name, std::move(synchronousHandler),
                           std::move(registerDialects), aliases))) {
    return failure();
  }
  synchronousTokenCustomCallNames.push_back(name.str());
  return success();
}

LogicalResult TargetRegistry::addPureStreamableCustomCall(StringRef name,
                                                          StringRef callee) {
  if (name.empty() || callee.empty()) {
    return failure();
  }
  auto handler = [callee = callee.str()](mlir::stablehlo::CustomCallOp op,
                                         PatternRewriter &rewriter) {
    auto fail = [&](const Twine &message) {
      return rewriter.notifyMatchFailure(op, message);
    };
    if (!op.getNumOperands() || !op.getNumResults()) {
      return fail("expected at least one operand and result");
    }
    if (op.getHasSideEffect() || !hasEmptyCustomCallMetadata(op)) {
      return fail("expected a side-effect-free typed-FFI custom call with "
                  "empty metadata");
    }
    if (op.getOutputOperandAliases().empty()) {
      return fail("expected at least one output-operand alias");
    }

    SmallVector<TensorLeafPath> operandLeaves;
    SmallVector<int64_t> path;
    SmallVector<size_t> operandLeafOffsets;
    for (Value operand : op.getOperands()) {
      operandLeafOffsets.push_back(operandLeaves.size());
      flattenTensorLeafTypes(operand.getType(), path, operandLeaves);
    }

    SmallVector<Type> resultTypes(op.getResultTypes());
    Type outputRoot = op.getNumResults() == 1
                          ? op.getResult(0).getType()
                          : TupleType::get(op.getContext(), resultTypes);
    SmallVector<TensorLeafPath> outputLeaves;
    flattenTensorLeafTypes(outputRoot, path, outputLeaves);
    if (operandLeaves.empty() || outputLeaves.empty()) {
      return fail("expected nonempty tensor leaves");
    }
    SmallVector<Type> flatInputTypes;
    SmallVector<Type> flatOutputTypes;
    auto appendSupportedTypes = [&](ArrayRef<TensorLeafPath> leaves,
                                    SmallVectorImpl<Type> &types) {
      for (const TensorLeafPath &leaf : leaves) {
        auto tensorType = dyn_cast<RankedTensorType>(leaf.type);
        if (!tensorType || tensorType.getEncoding()) {
          return false;
        }
        types.push_back(leaf.type);
      }
      return true;
    };
    if (!appendSupportedTypes(operandLeaves, flatInputTypes) ||
        !appendSupportedTypes(outputLeaves, flatOutputTypes)) {
      return fail("expected ranked tensor leaves without encodings");
    }
    SmallVector<Value> flatInputs;
    for (Value operand : op.getOperands()) {
      if (!flattenTensorValue(operand, flatInputs)) {
        return fail("tuple operands must be constructed by stablehlo.tuple");
      }
    }

    SmallVector<int64_t> tiedInputIndices(outputLeaves.size(), -1);
    SmallVector<SmallVector<int64_t>> mappedOutputPaths;
    SmallVector<int64_t> mappedOperandIndices;
    SmallVector<SmallVector<int64_t>> mappedOperandPaths;
    for (Attribute attr : op.getOutputOperandAliases()) {
      auto alias = cast<mlir::stablehlo::OutputOperandAliasAttr>(attr);
      int64_t operandIndex = alias.getOperandIndex();
      if (operandIndex < 0 ||
          operandIndex >= static_cast<int64_t>(op.getNumOperands())) {
        return fail("alias operand index is out of bounds");
      }
      size_t operandIndexSize = static_cast<size_t>(operandIndex);
      int64_t outputLeafIndex =
          findTensorLeaf(outputLeaves, alias.getOutputTupleIndices());
      size_t operandBegin = operandLeafOffsets[operandIndexSize];
      size_t operandEnd = operandIndexSize + 1 < operandLeafOffsets.size()
                              ? operandLeafOffsets[operandIndexSize + 1]
                              : operandLeaves.size();
      int64_t operandLeafIndex =
          findTensorLeaf(ArrayRef<TensorLeafPath>(operandLeaves)
                             .slice(operandBegin, operandEnd - operandBegin),
                         alias.getOperandTupleIndices());
      if (outputLeafIndex < 0 || operandLeafIndex < 0) {
        return fail("alias path does not resolve to a tensor leaf");
      }
      operandLeafIndex += static_cast<int64_t>(operandBegin);
      if (flatInputTypes[operandLeafIndex] !=
          flatOutputTypes[outputLeafIndex]) {
        return fail("aliased tensor leaves must have identical types");
      }
      auto *existingOutput =
          llvm::find(mappedOutputPaths, alias.getOutputTupleIndices());
      if (existingOutput != mappedOutputPaths.end()) {
        size_t mappingIndex = existingOutput - mappedOutputPaths.begin();
        if (mappedOperandIndices[mappingIndex] != operandIndex ||
            mappedOperandPaths[mappingIndex] !=
                alias.getOperandTupleIndices()) {
          return fail("an output leaf cannot alias multiple input leaves");
        }
        continue;
      }
      mappedOutputPaths.emplace_back(alias.getOutputTupleIndices());
      mappedOperandIndices.push_back(operandIndex);
      mappedOperandPaths.emplace_back(alias.getOperandTupleIndices());
      tiedInputIndices[outputLeafIndex] = operandLeafIndex;
    }
    for (auto [index, outputType] : llvm::enumerate(flatOutputTypes)) {
      if (tiedInputIndices[index] >= 0) {
        continue;
      }
      auto tensorType = cast<RankedTensorType>(outputType);
      if (!tensorType.hasStaticShape()) {
        return fail("untied dynamic tensor results are unsupported");
      }
    }

    Operation *symbolTable = SymbolTable::getNearestSymbolTable(op);
    if (!symbolTable) {
      return fail("custom call is outside a symbol table");
    }
    Operation *existingSymbol =
        SymbolTable::lookupSymbolIn(symbolTable, callee);
    auto existing = dyn_cast_if_present<func::FuncOp>(existingSymbol);
    if (existingSymbol && !existing) {
      return fail("native target symbol conflicts with a non-function");
    }
    if (existing) {
      if (!existing.isExternal() || !existing.isPrivate() ||
          existing.getFunctionType() != FunctionType::get(op.getContext(),
                                                          flatInputTypes,
                                                          flatOutputTypes) ||
          !existing->getAttrOfType<UnitAttr>("iree.abi.streamable")) {
        return fail("existing native target declaration has a conflicting ABI");
      }
      for (auto [index, tiedInputIndex] : llvm::enumerate(tiedInputIndices)) {
        auto resultAttrs = existing.getResultAttrDict(index);
        if (tiedInputIndex >= 0) {
          auto tied =
              existing.getResultAttrOfType<IntegerAttr>(index, "iree.abi.tied");
          if (!tied || tied.getInt() != tiedInputIndex || !resultAttrs ||
              resultAttrs.size() != 1) {
            return fail(
                "existing native target declaration has a conflicting ABI");
          }
        } else if (resultAttrs && !resultAttrs.empty()) {
          return fail(
              "existing native target declaration has extra result attrs");
        }
      }
      for (size_t index = 0; index < flatInputTypes.size(); ++index) {
        auto attrs = existing.getArgAttrDict(index);
        if (attrs && !attrs.empty()) {
          return fail("existing native target declaration has extra arg attrs");
        }
      }
      for (NamedAttribute attr : existing->getDiscardableAttrs()) {
        if (attr.getName() != "iree.abi.streamable") {
          return fail(
              "existing native target declaration has extra attributes");
        }
      }
    }

    if (!existing) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&symbolTable->getRegion(0).front());
      auto functionType =
          rewriter.getFunctionType(flatInputTypes, flatOutputTypes);
      existing =
          func::FuncOp::create(rewriter, op.getLoc(), callee, functionType);
      existing.setPrivate();
      existing->setAttr("iree.abi.streamable", rewriter.getUnitAttr());
      SmallVector<Attribute> resultAttrDicts;
      for (int64_t tiedInputIndex : tiedInputIndices) {
        if (tiedInputIndex >= 0) {
          auto tiedAttr = rewriter.getI64IntegerAttr(tiedInputIndex);
          resultAttrDicts.push_back(rewriter.getDictionaryAttr(
              {rewriter.getNamedAttr("iree.abi.tied", tiedAttr)}));
        } else {
          resultAttrDicts.push_back(rewriter.getDictionaryAttr({}));
        }
      }
      auto resultAttrs = rewriter.getArrayAttr(resultAttrDicts);
      existing.setAllResultAttrs(resultAttrs);
    }
    auto call = func::CallOp::create(
        rewriter, op.getLoc(), FlatSymbolRefAttr::get(op.getContext(), callee),
        flatOutputTypes, flatInputs);
    call->setAttr("iree.abi.tied_operands",
                  rewriter.getIndexArrayAttr(tiedInputIndices));
    SmallVector<Value> replacementResults;
    auto flatResults = call.getResults();
    size_t flatResultIndex = 0;
    for (Type resultType : op.getResultTypes()) {
      replacementResults.push_back(buildTupleFromLeaves(
          resultType, flatResults, flatResultIndex, op.getLoc(), rewriter));
    }
    rewriter.replaceOp(op, replacementResults);
    return success();
  };
  bool inserted = customCalls
                      .try_emplace(name,
                                   Entry<CustomCallHandler>{
                                       std::move(handler),
                                       [](DialectRegistry &registry) {
                                         registry.insert<func::FuncDialect>();
                                       }})
                      .second;
  if (inserted) {
    pureStreamableCustomCallNames.push_back(name.str());
  }
  return success(inserted);
}

LogicalResult
TargetRegistry::addComposite(StringRef name, int32_t version,
                             CompositeHandler handler,
                             DialectRegistration registerDialects) {
  if (name.empty() || !handler) {
    return failure();
  }
  return success(
      composites[name]
          .emplace(version,
                   Entry<CompositeHandler>{std::move(handler),
                                           std::move(registerDialects)})
          .second);
}

const TargetRegistry::CustomCallHandler *
TargetRegistry::lookupCustomCall(StringRef name) const {
  auto it = customCalls.find(name);
  return it == customCalls.end() ? nullptr : &it->second.handler;
}

const TargetRegistry::CompositeHandler *
TargetRegistry::lookupComposite(StringRef name, int32_t version) const {
  auto versions = composites.find(name);
  if (versions == composites.end()) {
    return nullptr;
  }
  auto it = versions->second.find(version);
  return it == versions->second.end() ? nullptr : &it->second.handler;
}

bool TargetRegistry::isSynchronousTokenCustomCall(StringRef name) const {
  return llvm::is_contained(synchronousTokenCustomCallNames, name);
}

void TargetRegistry::registerDependentDialects(
    DialectRegistry &dialects) const {
  for (const auto &customCall : customCalls) {
    if (customCall.second.registerDialects) {
      customCall.second.registerDialects(dialects);
    }
  }
  for (const auto &versions : composites) {
    for (const auto &[version, entry] : versions.second) {
      if (entry.registerDialects) {
        entry.registerDialects(dialects);
      }
    }
  }
}

namespace {
using RegistrySnapshot = std::shared_ptr<const TargetRegistry>;

// Functions whose tokens are kept for their host transfers, and the
// coarse-fences import calls that wait on tokens in them.
struct SynchronousCallWaits {
  llvm::SmallDenseSet<Operation *> transferFunctions;
  SmallVector<Operation *> calls;
  bool invalid = false;
};

struct CustomCallDispatch final
    : OpRewritePattern<mlir::stablehlo::CustomCallOp> {
  CustomCallDispatch(MLIRContext *context, RegistrySnapshot registry,
                     bool allowSynchronousTokenCalls,
                     std::shared_ptr<SynchronousCallWaits> waits)
      : OpRewritePattern(context), registry(std::move(registry)),
        allowSynchronousTokenCalls(allowSynchronousTokenCalls),
        waits(std::move(waits)) {}
  LogicalResult matchAndRewrite(mlir::stablehlo::CustomCallOp op,
                                PatternRewriter &rewriter) const override {
    // Calls with tokens require graph preflight to preserve ordering and
    // completion, even when the tokens are nested in tuples or other types.
    bool hasTokens = hasStableHLOTokenTypes(op.getOperation());
    if (hasTokens && !allowSynchronousTokenCalls) {
      return rewriter.notifyMatchFailure(
          op, "token custom calls require whole-module preflight");
    }
    auto *handler = registry->lookupCustomCall(op.getCallTargetName());
    if (!handler) {
      return failure();
    }
    SmallVector<Value> tokens(
        llvm::make_filter_range(op.getInputs(), [](Value value) {
          return isa<mlir::stablehlo::TokenType>(value.getType());
        }));
    if (!waits || tokens.empty() ||
        !waits->transferFunctions.contains(
            op->getParentOfType<func::FuncOp>())) {
      return (*handler)(op, rewriter);
    }
    Location loc = op.getLoc();
    std::string target = op.getCallTargetName().str();
    OpBuilder::Listener *listener = rewriter.getListener();
    CallRecorder recorder(listener);
    rewriter.setListener(&recorder);
    LogicalResult result = (*handler)(op, rewriter);
    rewriter.setListener(listener);
    if (failed(result)) {
      return failure();
    }
    SmallVector<func::CallOp> imports;
    for (Operation *call : recorder.calls) {
      auto callOp = cast<func::CallOp>(call);
      if (isCoarseFenceImport(SymbolTable::lookupNearestSymbolFrom(
              callOp, callOp.getCalleeAttr()))) {
        imports.push_back(callOp);
      }
    }
    // The tokens' transfers are pending when the call is submitted, so only an
    // import that takes a wait fence can order it after them.
    if (imports.size() != 1) {
      mlir::emitError(loc) << "synchronous token custom call '" << target
                           << "' cannot wait on host transfers: its handler "
                              "must call one coarse-fences import";
      waits->invalid = true;
      return success();
    }
    func::CallOp call = imports.front();
    rewriter.setInsertionPoint(call);
    Value wait = tokens.size() == 1
                     ? tokens.front()
                     : mlir::stablehlo::AfterAllOp::create(
                           rewriter, loc, tokens.front().getType(), tokens)
                           .getResult();
    rewriter.modifyOpInPlace(
        call, [&] { call->insertOperands(call->getNumOperands(), wait); });
    waits->calls.push_back(call);
    return success();
  }

  // Collects the func.call ops a handler creates and keeps.
  struct CallRecorder final : RewriterBase::ForwardingListener {
    using ForwardingListener::ForwardingListener;
    void notifyOperationInserted(Operation *op,
                                 OpBuilder::InsertPoint previous) override {
      op->walk([&](func::CallOp call) { calls.insert(call); });
      ForwardingListener::notifyOperationInserted(op, previous);
    }
    void notifyOperationErased(Operation *op) override {
      op->walk([&](func::CallOp call) { calls.remove(call); });
      ForwardingListener::notifyOperationErased(op);
    }
    llvm::SetVector<Operation *> calls;
  };
  RegistrySnapshot registry;
  bool allowSynchronousTokenCalls;
  std::shared_ptr<SynchronousCallWaits> waits;
};

static bool hasRegisteredTokenCustomCall(ModuleOp module,
                                         const TargetRegistry &registry) {
  bool found = false;
  module.walk([&](mlir::stablehlo::CustomCallOp op) {
    if (registry.lookupCustomCall(op.getCallTargetName()) &&
        hasStableHLOTokenTypes(op.getOperation())) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

// Composites whose placement strict policy rejected, diagnosed once each.
using RejectedPlacements = std::shared_ptr<llvm::DenseSet<Operation *>>;

// The resolution of each placed composite, computed once before rewriting, and
// the module's symbols, which name the wrappers.
struct PlacementState {
  llvm::DenseMap<Operation *, CompositePlacementResolution> resolutions;
  // Tables of the modules holding placed composites, nested ones included.
  std::unique_ptr<SymbolTableCollection> symbolTables;
};

// Names the composite, its request and the requested devices that are absent.
static InFlightDiagnostic
describePlacement(InFlightDiagnostic diagnostic,
                  mlir::stablehlo::CompositeOp op,
                  IREE::Stream::AffinityAttr requested,
                  ArrayRef<IREE::Stream::AffinityAttr> missing) {
  diagnostic << "composite '" << op.getName() << "' version " << op.getVersion()
             << " requested " << requested << "; missing ";
  llvm::interleaveComma(missing, diagnostic,
                        [&](Attribute leaf) { diagnostic << leaf; });
  return diagnostic;
}

// Replaces a placed composite by a call to a private wrapper holding it under
// the available part of its `stream.affinity`. When no requested device is
// available it becomes a call to its decomposition, or under strict policy an
// error. The wrapper's composite is then rewritten like any other.
static LogicalResult placeComposite(mlir::stablehlo::CompositeOp op,
                                    PatternRewriter &rewriter,
                                    PlacementPolicy policy,
                                    const RejectedPlacements &rejected,
                                    bool hasHandler, PlacementState &state) {
  if (rejected->contains(op)) {
    return failure();
  }
  FailureOr<IREE::Stream::AffinityAttr> affinity =
      parseAndVerifyCompositeAffinity(op);
  auto resolution = state.resolutions.find(op);
  if (failed(affinity) || resolution == state.resolutions.end() ||
      !state.symbolTables) {
    rejected->insert(op);
    return failure();
  }
  auto module = op->getParentOfType<ModuleOp>();
  if (!resolution->second.affinity) {
    if (policy == PlacementPolicy::Strict) {
      describePlacement(op.emitError(), op, *affinity,
                        resolution->second.missing)
          << "; no requested device is available and '" << kPlacementPolicyName
          << "' is \"strict\"";
      rejected->insert(op);
      return failure();
    }
    InFlightDiagnostic remark =
        describePlacement(op.emitRemark(), op, *affinity,
                          resolution->second.missing)
        << "; decomposing in the enclosing placement context";
    if (hasHandler) {
      remark << ", registered specialization bypassed";
    }
    rewriter.replaceOpWithNewOp<func::CallOp>(
        op, op.getDecompositionAttr(), op.getResultTypes(), op.getOperands());
    return success();
  }
  if (!resolution->second.missing.empty()) {
    describePlacement(op.emitRemark(), op, *affinity,
                      resolution->second.missing)
        << "; retained " << resolution->second.affinity;
  }

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(module.getBody());
  auto wrapper = func::FuncOp::create(
      rewriter, op.getLoc(), ("placed." + op.getName()).str(),
      rewriter.getFunctionType(op.getOperandTypes(), op.getResultTypes()));
  // Renames the wrapper if the name is taken in its module.
  state.symbolTables->getSymbolTable(module).insert(wrapper);
  wrapper.setPrivate();
  wrapper->setAttr("stream.affinity", resolution->second.affinity);
  Block *body = wrapper.addEntryBlock();
  rewriter.setInsertionPointToStart(body);
  IRMapping mapping;
  mapping.map(op.getOperands(), body->getArguments());
  auto placed =
      cast<mlir::stablehlo::CompositeOp>(rewriter.clone(*op, mapping));
  placed.setCompositeAttributesAttr(getCompositeSpecializationAttributes(op));
  func::ReturnOp::create(rewriter, op.getLoc(), placed.getResults());

  rewriter.setInsertionPoint(op);
  auto call =
      rewriter.replaceOpWithNewOp<func::CallOp>(op, wrapper, op.getOperands());
  call.setNoInline(true);
  return success();
}

struct CompositeDispatch final
    : OpRewritePattern<mlir::stablehlo::CompositeOp> {
  CompositeDispatch(MLIRContext *context, RegistrySnapshot registry,
                    bool placeComposites, PlacementPolicy policy,
                    RejectedPlacements rejected,
                    std::shared_ptr<PlacementState> placement)
      : OpRewritePattern(context), registry(std::move(registry)),
        placeComposites(placeComposites), policy(policy),
        rejected(std::move(rejected)), placement(std::move(placement)) {}
  LogicalResult matchAndRewrite(mlir::stablehlo::CompositeOp op,
                                PatternRewriter &rewriter) const override {
    auto *handler = registry->lookupComposite(op.getName(), op.getVersion());
    if (op.getCompositeAttributes().contains(kCompositeAffinityName)) {
      // Only the module pass may create wrapper functions.
      return placeComposites && placement
                 ? placeComposite(op, rewriter, policy, rejected,
                                  handler != nullptr, *placement)
                 : failure();
    }
    if (!handler) {
      return failure();
    }
    // Ops the handler creates carry the composite's name and numerical profile
    // so later diagnostics can name their origin.
    std::string provenance = ("composite " + op.getName()).str();
    if (auto profile = op.getCompositeAttributes().getAs<StringAttr>(
            "numerical_profile")) {
      provenance += (" (" + profile.getValue() + ")").str();
    }
    OpBuilder::Listener *listener = rewriter.getListener();
    ProvenanceListener provenanceListener(listener,
                                          rewriter.getStringAttr(provenance));
    rewriter.setListener(&provenanceListener);
    LogicalResult result = (*handler)(op, rewriter);
    rewriter.setListener(listener);
    return result;
  }

  // Adds the composite's name to the locations of newly inserted operations.
  // Handlers must use the supplied rewriter: a separate builder would bypass
  // both this listener and the greedy rewrite driver.
  struct ProvenanceListener final : RewriterBase::ForwardingListener {
    ProvenanceListener(OpBuilder::Listener *listener, StringAttr provenance)
        : ForwardingListener(listener), provenance(provenance) {}
    void notifyOperationInserted(Operation *op,
                                 OpBuilder::InsertPoint previous) override {
      // A moved op keeps its location.
      if (!previous.isSet()) {
        op->setLoc(NameLoc::get(provenance, op->getLoc()));
      }
      ForwardingListener::notifyOperationInserted(op, previous);
    }
    StringAttr provenance;
  };
  RegistrySnapshot registry;
  bool placeComposites;
  PlacementPolicy policy;
  RejectedPlacements rejected;
  std::shared_ptr<PlacementState> placement;
};

static void
populatePatterns(RewritePatternSet &patterns, RegistrySnapshot registry,
                 bool allowSynchronousTokenCalls, bool placeComposites,
                 PlacementPolicy policy = PlacementPolicy::Fallback,
                 RejectedPlacements rejected =
                     std::make_shared<llvm::DenseSet<Operation *>>(),
                 std::shared_ptr<PlacementState> placement = nullptr,
                 std::shared_ptr<SynchronousCallWaits> waits = nullptr) {
  patterns.add<CustomCallDispatch>(patterns.getContext(), registry,
                                   allowSynchronousTokenCalls,
                                   std::move(waits));
  patterns.add<CompositeDispatch>(patterns.getContext(), registry,
                                  placeComposites, policy, std::move(rejected),
                                  std::move(placement));
}

class RewriteRegisteredCustomCallsAndCompositesPass final
    : public impl::RewriteRegisteredCustomCallsAndCompositesPassBase<
          RewriteRegisteredCustomCallsAndCompositesPass> {
public:
  explicit RewriteRegisteredCustomCallsAndCompositesPass(
      const TargetRegistry &registry)
      : registry(std::make_shared<const TargetRegistry>(registry)) {}
  RewriteRegisteredCustomCallsAndCompositesPass(
      const RewriteRegisteredCustomCallsAndCompositesPass &) = default;

  void getDependentDialects(DialectRegistry &dialects) const override {
    Base::getDependentDialects(dialects);
    registry->registerDependentDialects(dialects);
  }
  void runOnOperation() override {
    FailureOr<PlacementPolicy> policy =
        parseAndVerifyPlacementPolicy(getOperation());
    if (failed(policy)) {
      return signalPassFailure();
    }
    auto rewriteModule =
        [this, &policy](ModuleOp module, bool allowSynchronousTokenCalls,
                        std::shared_ptr<SynchronousCallWaits> waits =
                            nullptr) -> LogicalResult {
      SmallVector<std::string> tupleTargetNames;
      auto pureNames = registry->getPureStreamableCustomCallNames();
      auto tensorAliasNames = registry->getTensorAliasCustomCallNames();
      tupleTargetNames.append(pureNames.begin(), pureNames.end());
      tupleTargetNames.append(tensorAliasNames.begin(), tensorAliasNames.end());
      if (failed(normalizeStableHLOPrivateTuples(module, tupleTargetNames))) {
        return failure();
      }
      // Placements are resolved once, before any rewrite, so one bad member
      // is diagnosed once.
      auto placement = std::make_shared<PlacementState>();
      llvm::DenseMap<Operation *, llvm::StringSet<>> targetNamesByModule;
      SymbolTableCollection symbols;
      WalkResult valid = module.walk([&](mlir::stablehlo::CompositeOp op) {
        FailureOr<IREE::Stream::AffinityAttr> affinity =
            parseAndVerifyCompositeAffinity(op);
        if (failed(affinity)) {
          return WalkResult::interrupt();
        }
        if (!*affinity) {
          return WalkResult::advance();
        }
        ModuleOp owner = op->getParentOfType<ModuleOp>();
        auto targetNames = targetNamesByModule.find(owner);
        if (targetNames == targetNamesByModule.end()) {
          FailureOr<llvm::StringSet<>> names =
              collectAndVerifyCompositeTargetNames(owner);
          if (failed(names)) {
            return WalkResult::interrupt();
          }
          targetNames =
              targetNamesByModule.try_emplace(owner, std::move(*names)).first;
        }
        FailureOr<CompositePlacementResolution> resolution =
            resolveCompositePlacement(owner, *affinity, targetNames->second,
                                      symbols);
        if (failed(resolution)) {
          return WalkResult::interrupt();
        }
        placement->resolutions[op] = std::move(*resolution);
        return WalkResult::advance();
      });
      if (valid.wasInterrupted()) {
        return failure();
      }
      placement->symbolTables = std::make_unique<SymbolTableCollection>();
      RewritePatternSet patterns(&getContext());
      auto rejected = std::make_shared<llvm::DenseSet<Operation *>>();
      populatePatterns(patterns, registry, allowSynchronousTokenCalls,
                       /*placeComposites=*/true, *policy, rejected, placement,
                       waits);
      if (failed(applyPatternsGreedily(module, std::move(patterns))) ||
          (waits && waits->invalid)) {
        return failure();
      }
      bool unplaced = !rejected->empty();
      module.walk([&](mlir::stablehlo::CompositeOp op) {
        if (op.getCompositeAttributes().contains(kCompositeAffinityName) &&
            !rejected->contains(op)) {
          op.emitOpError() << "kept its '" << kCompositeAffinityName
                           << "' after target rewriting";
          unplaced = true;
        }
      });
      return failure(unplaced);
    };

    ModuleOp module = getOperation();
    if (!hasRegisteredTokenCustomCall(module, *registry)) {
      if (failed(rewriteModule(module, /*allowSynchronousTokenCalls=*/false))) {
        signalPassFailure();
      }
      return;
    }

    // Handlers can decline after preflight. Run them on a clone so a failed
    // token conversion cannot leave a partially rewritten module behind.
    // Handlers should only construct IR; effects outside the module cannot be
    // rolled back.
    OwningOpRef<ModuleOp> clone(cast<ModuleOp>(module->clone()));
    llvm::SmallDenseSet<Operation *> selectedClone;
    auto waits = std::make_shared<SynchronousCallWaits>();
    if (failed(outlinePublicTokenEntries(
            *clone, registry->getSynchronousTokenCustomCallNames())) ||
        failed(preflightSynchronousTokenGraph(
            *clone, registry->getCustomCallNames(),
            registry->getSynchronousTokenCustomCallNames(),
            registry->getTensorAliasCustomCallNames(),
            registry->getBufferAliasCustomCallNames(), selectedClone,
            waits->transferFunctions))) {
      return signalPassFailure();
    }
    // Host transfers lower their tokens later, so their functions keep them.
    llvm::SmallDenseSet<Operation *> erased;
    for (Operation *function : selectedClone) {
      if (!waits->transferFunctions.contains(function)) {
        erased.insert(function);
      }
    }
    if (failed(rewriteModule(*clone, /*allowSynchronousTokenCalls=*/true,
                             waits)) ||
        failed(normalizeSynchronousTokenFunctions(*clone, erased)) ||
        failed(eraseDeadStableHLOTokenOps(*clone, erased)) ||
        failed(carrySynchronousCallWaits(*clone, waits->calls)) ||
        failed(verify(*clone))) {
      signalPassFailure();
      return;
    }

    // Commit the verified clone, including any module attributes changed by
    // the preprocessing pipeline.
    module->copyProperties(clone->getOperation()->getPropertiesStorage());
    module->setAttrs(clone->getOperation()->getAttrDictionary());
    module->getRegion(0).takeBody(clone->getOperation()->getRegion(0));
  }

private:
  RegistrySnapshot registry;
};
} // namespace

void populateTargetRewritePatterns(RewritePatternSet &patterns,
                                   const TargetRegistry &registry) {
  populatePatterns(patterns, std::make_shared<const TargetRegistry>(registry),
                   /*allowSynchronousTokenCalls=*/false,
                   /*placeComposites=*/false);
}

std::unique_ptr<Pass> createRewriteRegisteredCustomCallsAndCompositesPass(
    const TargetRegistry &registry) {
  return std::make_unique<RewriteRegisteredCustomCallsAndCompositesPass>(
      registry);
}

TargetRegistry::CustomCallHandler
withBuiltinCustomCallProfile(StringRef target,
                             TargetRegistry::CustomCallHandler handler) {
  return [target = target.str(), handler = std::move(handler)](
             mlir::stablehlo::CustomCallOp op,
             PatternRewriter &rewriter) -> LogicalResult {
    auto hasFuture = [](Type type) {
      // Built-in handlers do not support futures. Check nested tuple elements
      // too, since a future there still carries an asynchronous result.
      SmallVector<Type> leaves;
      if (auto tuple = dyn_cast<TupleType>(type)) {
        tuple.getFlattenedTypes(leaves);
      } else {
        leaves.push_back(type);
      }
      return llvm::any_of(leaves, llvm::IsaPred<mlir::stablehlo::FutureType>);
    };
    if (llvm::any_of(op.getOperandTypes(), hasFuture) ||
        llvm::any_of(op.getResultTypes(), hasFuture)) {
      return rewriter.notifyMatchFailure(op, Twine(target) +
                                                 " does not accept futures");
    }
    if (op.getResultTilings() && !op.getResultTilings()->empty()) {
      return rewriter.notifyMatchFailure(
          op, Twine(target) + " does not accept result_tilings");
    }
    return handler(op, rewriter);
  };
}

} // namespace mlir::iree_compiler::stablehlo
