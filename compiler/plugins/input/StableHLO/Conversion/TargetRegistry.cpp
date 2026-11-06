// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "compiler/plugins/input/StableHLO/Conversion/CompositePlacement.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_REWRITEREGISTEREDCUSTOMCALLSANDCOMPOSITESPASS
#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistryPasses.h.inc"

LogicalResult
TargetRegistry::addCustomCall(StringRef name, CustomCallHandler handler,
                              DialectRegistration registerDialects) {
  if (name.empty() || !handler) {
    return failure();
  }
  auto guardedHandler = [handler = std::move(handler)](
                            mlir::stablehlo::CustomCallOp op,
                            PatternRewriter &rewriter) -> LogicalResult {
    // Tokens and futures can occur inside tuples. Check every leaf so nested
    // values cannot bypass the ordering and completion restrictions below.
    auto hasOrderingType = [](Type type) {
      SmallVector<Type> leaves;
      if (auto tuple = dyn_cast<TupleType>(type)) {
        tuple.getFlattenedTypes(leaves);
      } else {
        leaves.push_back(type);
      }
      return llvm::any_of(leaves, [](Type leaf) {
        return isa<mlir::stablehlo::TokenType, mlir::stablehlo::FutureType>(
            leaf);
      });
    };
    // Registered dispatch supports pure value rewrites. Effects and
    // asynchronous completion need ordering guarantees; aliases need storage
    // identity. These contracts are outside this registry, so leave such calls
    // unchanged.
    if (op.getHasSideEffect() || !op.getOutputOperandAliases().empty() ||
        llvm::any_of(op.getOperandTypes(), hasOrderingType) ||
        llvm::any_of(op.getResultTypes(), hasOrderingType)) {
      return failure();
    }
    return handler(op, rewriter);
  };
  return success(
      customCalls
          .try_emplace(name,
                       Entry<CustomCallHandler>{std::move(guardedHandler),
                                                std::move(registerDialects)})
          .second);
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

struct CustomCallDispatch final
    : OpRewritePattern<mlir::stablehlo::CustomCallOp> {
  CustomCallDispatch(MLIRContext *context, RegistrySnapshot registry)
      : OpRewritePattern(context), registry(std::move(registry)) {}
  LogicalResult matchAndRewrite(mlir::stablehlo::CustomCallOp op,
                                PatternRewriter &rewriter) const override {
    auto *handler = registry->lookupCustomCall(op.getCallTargetName());
    return handler ? (*handler)(op, rewriter) : failure();
  }
  RegistrySnapshot registry;
};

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
  NamedAttrList attributes(op.getCompositeAttributes());
  attributes.erase(kCompositeAffinityName);
  placed.setCompositeAttributesAttr(attributes.getDictionary(op.getContext()));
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
                 bool placeComposites,
                 PlacementPolicy policy = PlacementPolicy::Fallback,
                 RejectedPlacements rejected =
                     std::make_shared<llvm::DenseSet<Operation *>>(),
                 std::shared_ptr<PlacementState> placement = nullptr) {
  patterns.add<CustomCallDispatch>(patterns.getContext(), registry);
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
    ModuleOp module = getOperation();
    FailureOr<PlacementPolicy> policy = parseAndVerifyPlacementPolicy(module);
    if (failed(policy)) {
      return signalPassFailure();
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
      return signalPassFailure();
    }
    placement->symbolTables = std::make_unique<SymbolTableCollection>();
    RewritePatternSet patterns(&getContext());
    auto rejected = std::make_shared<llvm::DenseSet<Operation *>>();
    populatePatterns(patterns, registry, /*placeComposites=*/true, *policy,
                     rejected, placement);
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      return signalPassFailure();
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
    if (unplaced) {
      signalPassFailure();
    }
  }

private:
  RegistrySnapshot registry;
};
} // namespace

void populateTargetRewritePatterns(RewritePatternSet &patterns,
                                   const TargetRegistry &registry) {
  populatePatterns(patterns, std::make_shared<const TargetRegistry>(registry),
                   /*placeComposites=*/false);
}

std::unique_ptr<Pass> createRewriteRegisteredCustomCallsAndCompositesPass(
    const TargetRegistry &registry) {
  return std::make_unique<RewriteRegisteredCustomCallsAndCompositesPass>(
      registry);
}

} // namespace mlir::iree_compiler::stablehlo
