// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/CarriedFenceAnalysis.h"

#include <memory>

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

static bool isFenceOrTimepoint(Type type) {
  return isa<IREE::HAL::FenceType, IREE::Flow::TimepointType>(type);
}

// A monotone symbolic summary over a function's formal arguments. Provenance
// propagates both input holds and input growth. Growth marks dependencies which
// are combined inside this function. Constant unknown facts cover unsupported
// producers independently of formal arguments. Bottom is not proven fresh.
struct FenceSummary {
  bool initialized = false;
  llvm::SmallBitVector provenance;
  llvm::SmallBitVector growth;
  bool unknownHolds = false;
  bool unknownGrows = false;

  static FenceSummary fresh() {
    FenceSummary result;
    result.initialized = true;
    return result;
  }
  static FenceSummary unknown() {
    auto result = fresh();
    result.unknownHolds = result.unknownGrows = true;
    return result;
  }
  static FenceSummary parameter(unsigned index, unsigned count) {
    auto result = fresh();
    result.provenance.resize(count);
    result.provenance.set(index);
    return result;
  }
  static void unionBits(llvm::SmallBitVector &into,
                        const llvm::SmallBitVector &from) {
    into.resize(std::max(into.size(), from.size()));
    auto extended = from;
    extended.resize(into.size());
    into |= extended;
  }
  static FenceSummary join(const FenceSummary &lhs, const FenceSummary &rhs) {
    FenceSummary result = lhs;
    result.initialized |= rhs.initialized;
    unionBits(result.provenance, rhs.provenance);
    unionBits(result.growth, rhs.growth);
    result.unknownHolds |= rhs.unknownHolds;
    result.unknownGrows |= rhs.unknownGrows;
    return result;
  }
  void addGrowth() {
    unionBits(growth, provenance);
    unknownGrows |= unknownHolds;
  }
  bool operator==(const FenceSummary &rhs) const {
    return initialized == rhs.initialized && provenance == rhs.provenance &&
           growth == rhs.growth && unknownHolds == rhs.unknownHolds &&
           unknownGrows == rhs.unknownGrows;
  }
  void print(llvm::raw_ostream &os) const {
    os << (initialized ? "initialized" : "bottom")
       << " holds=" << provenance.count() << '+' << unknownHolds
       << " grows=" << growth.count() << '+' << unknownGrows;
  }
};

using FenceLattice = dataflow::Lattice<FenceSummary>;
using HelperSummaries = DenseMap<Operation *, SmallVector<FenceSummary>>;

// Supply unknown conditions to dead-code analysis without speculative folding
// or source mutation. Every possible CFG/region successor participates; this
// analysis is about fence storage, not proving branches unreachable.
class FenceControlFlowConditions final
    : public dataflow::SparseConstantPropagation {
public:
  using SparseConstantPropagation::SparseConstantPropagation;
  LogicalResult visitOperation(
      Operation *, ArrayRef<const dataflow::Lattice<dataflow::ConstantValue> *>,
      ArrayRef<dataflow::Lattice<dataflow::ConstantValue> *> results) override {
    setAllToEntryStates(results);
    return success();
  }
};

static FenceSummary
instantiateSummary(const FenceSummary &summary,
                   ArrayRef<const FenceLattice *> arguments) {
  if (!summary.initialized) {
    return FenceSummary::unknown();
  }
  auto result = FenceSummary::fresh();
  result.unknownHolds = summary.unknownHolds;
  result.unknownGrows = summary.unknownGrows;
  for (unsigned index : summary.provenance.set_bits()) {
    if (index >= arguments.size()) {
      return FenceSummary::unknown();
    }
    result = FenceSummary::join(result, arguments[index]->getValue());
  }
  for (unsigned index : summary.growth.set_bits()) {
    if (index >= arguments.size()) {
      return FenceSummary::unknown();
    }
    auto contribution = arguments[index]->getValue();
    contribution.addGrowth();
    result = FenceSummary::join(result, contribution);
  }
  return result;
}

class CarriedFenceSummaryAnalysis final
    : public dataflow::SparseForwardDataFlowAnalysis<FenceLattice> {
public:
  CarriedFenceSummaryAnalysis(DataFlowSolver &solver,
                              FunctionOpInterface function,
                              const HelperSummaries &helpers,
                              Block *carriedBody,
                              CarriedFenceAnalysisStats *stats)
      : SparseForwardDataFlowAnalysis(solver), function(function),
        helpers(helpers), carriedBody(carriedBody), stats(stats) {}

  LogicalResult visitOperation(Operation *op,
                               ArrayRef<const FenceLattice *> operands,
                               ArrayRef<FenceLattice *> results) override {
    if (stats) {
      ++stats->operationVisits;
    }
    for (auto [index, lattice] : llvm::enumerate(results)) {
      FenceSummary result;
      if (!isFenceOrTimepoint(lattice->getAnchor().getType()) ||
          isa<IREE::HAL::FenceCreateOp, IREE::Util::NullOp,
              IREE::Flow::CollectiveSendRecvOp>(op)) {
        result = FenceSummary::fresh();
      } else if (auto join = dyn_cast<IREE::HAL::FenceJoinOp>(op)) {
        unsigned contributing = 0;
        result = FenceSummary::fresh();
        for (auto [fence, operand] :
             llvm::zip_equal(join.getFences(), operands)) {
          if (fence.getDefiningOp<IREE::Util::NullOp>()) {
            continue;
          }
          ++contributing;
          result = FenceSummary::join(result, operand->getValue());
        }
        if (contributing > 1) {
          result.addGrowth();
        }
      } else if (isa<arith::SelectOp>(op)) {
        result = FenceSummary::join(operands[1]->getValue(),
                                    operands[2]->getValue());
      } else if (isa<IREE::Flow::TimepointImportOp,
                     IREE::Flow::TimepointExportOp>(op)) {
        result = FenceSummary::fresh();
        for (auto *operand : operands) {
          result = FenceSummary::join(result, operand->getValue());
        }
      } else if (isa<IREE::Util::OptimizationBarrierOp>(op)) {
        result = operands[index]->getValue();
      } else {
        result = FenceSummary::unknown();
      }
      update(lattice, result);
    }
    return success();
  }

  void visitExternalCall(CallOpInterface call,
                         ArrayRef<const FenceLattice *> arguments,
                         ArrayRef<FenceLattice *> results) override {
    if (stats) {
      ++stats->callInstantiations;
    }
    auto helper = helpers.find(call.resolveCallable());
    auto combined = FenceSummary::fresh();
    for (auto *argument : arguments) {
      combined = FenceSummary::join(combined, argument->getValue());
    }
    combined.addGrowth();
    for (auto [index, lattice] : llvm::enumerate(results)) {
      auto result = FenceSummary::fresh();
      if (isFenceOrTimepoint(lattice->getAnchor().getType())) {
        if (helper != helpers.end() && index < helper->second.size()) {
          result = instantiateSummary(helper->second[index], arguments);
        } else {
          result = FenceSummary::join(combined, FenceSummary::unknown());
        }
      }
      update(lattice, result);
    }
  }

  void setToEntryState(FenceLattice *lattice) override {
    Value value = lattice->getAnchor();
    auto argument = dyn_cast<BlockArgument>(value);
    FenceSummary result;
    // Sparse initialization seeds top-level arguments before invoking the
    // callable hook. Apply the formal-parameter model here as well, so an
    // initial pessimistic fact cannot poison a precise symbolic summary.
    if (argument &&
        argument.getOwner() == &function.getFunctionBody().front()) {
      result = !carriedBody && isFenceOrTimepoint(value.getType())
                   ? FenceSummary::parameter(argument.getArgNumber(),
                                             function.getNumArguments())
                   : FenceSummary::fresh();
    } else {
      result = isFenceOrTimepoint(value.getType()) ? FenceSummary::unknown()
                                                   : FenceSummary::fresh();
    }
    update(lattice, result);
  }

protected:
  void visitCallableOperation(
      CallableOpInterface,
      ArrayRef<dataflow::AbstractSparseLattice *> arguments) override {
    for (auto *argument : arguments) {
      setToEntryState(static_cast<FenceLattice *>(argument));
    }
  }

  void visitRegionSuccessors(
      ProgramPoint *point, RegionBranchOpInterface branch,
      RegionSuccessor successor,
      ArrayRef<dataflow::AbstractSparseLattice *> lattices) override {
    if (stats) {
      ++stats->regionVisits;
    }
    Region *region = successor.getSuccessor();
    if (region && !region->empty() && &region->front() == carriedBody) {
      for (auto *abstract : lattices) {
        auto *lattice = static_cast<FenceLattice *>(abstract);
        auto result = FenceSummary::fresh();
        result.unknownHolds =
            isa<IREE::HAL::FenceType>(lattice->getAnchor().getType());
        update(lattice, result);
      }
      return;
    }
    // Preserve the nested-loop boundary: arguments start at init values, not
    // the growing backedge which that loop's own consolidation will bound.
    if (region) {
      if (auto forOp = dyn_cast<scf::ForOp>(branch.getOperation())) {
        for (auto *abstract : lattices) {
          auto *lattice = static_cast<FenceLattice *>(abstract);
          auto argument = cast<BlockArgument>(lattice->getAnchor());
          auto *init = forOp.getTiedLoopInit(argument);
          if (init) {
            joinFromValue(point, lattice, init->get());
          } else {
            update(lattice, FenceSummary::fresh());
          }
        }
        return;
      }
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(branch.getOperation())) {
      ValueRange sources = region == &whileOp.getBefore()
                               ? whileOp.getInits()
                               : whileOp.getConditionOp().getArgs();
      for (auto [abstract, source] : llvm::zip_equal(lattices, sources)) {
        joinFromValue(point, static_cast<FenceLattice *>(abstract), source);
      }
      return;
    }
    propagateRegionMappings(point, branch, successor, lattices);
  }

private:
  // Use the interface's exact successor-input mapping, including partial
  // mappings. Unmapped internally produced inputs are pessimistic, never fresh
  // fences. SparseAnalysis's standard CFG handling similarly uses
  // BranchOpInterface successor operands for non-entry block arguments.
  void propagateRegionMappings(
      ProgramPoint *point, RegionBranchOpInterface branch,
      RegionSuccessor successor,
      ArrayRef<dataflow::AbstractSparseLattice *> lattices) {
    const auto *predecessors =
        getOrCreateFor<dataflow::PredecessorState>(point, point);
    if (!predecessors->allPredecessorsKnown()) {
      for (auto *lattice : lattices) {
        setToEntryState(static_cast<FenceLattice *>(lattice));
      }
      return;
    }
    for (Operation *predecessor : predecessors->getKnownPredecessors()) {
      std::optional<OperandRange> operands;
      if (predecessor == branch.getOperation()) {
        operands = branch.getEntrySuccessorOperands(successor);
      } else if (auto terminator =
                     dyn_cast<RegionBranchTerminatorOpInterface>(predecessor)) {
        operands = terminator.getSuccessorOperands(successor);
      }
      ValueRange inputs = predecessors->getSuccessorInputs(predecessor);
      DenseMap<Value, Value> sources;
      if (operands && operands->size() == inputs.size()) {
        for (auto [input, source] : llvm::zip_equal(inputs, *operands)) {
          sources[input] = source;
        }
      }
      for (auto *abstract : lattices) {
        auto *lattice = static_cast<FenceLattice *>(abstract);
        auto source = sources.find(lattice->getAnchor());
        if (source == sources.end()) {
          setToEntryState(lattice);
          continue;
        }
        joinFromValue(point, lattice, source->second);
      }
    }
  }

  void update(FenceLattice *lattice, const FenceSummary &summary) {
    ChangeResult change = lattice->join(summary);
    if (stats && change == ChangeResult::Change) {
      ++stats->latticeUpdates;
    }
    propagateIfChanged(lattice, change);
  }

  void joinFromValue(ProgramPoint *point, FenceLattice *into, Value source) {
    update(into, getLatticeElementFor(point, source)->getValue());
  }
  FunctionOpInterface function;
  const HelperSummaries &helpers;
  Block *carriedBody;
  CarriedFenceAnalysisStats *stats;
};

static LogicalResult
solveFenceFacts(DataFlowSolver &solver, FunctionOpInterface function,
                const HelperSummaries &helpers, Block *carriedBody = nullptr,
                CarriedFenceAnalysisStats *stats = nullptr) {
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<FenceControlFlowConditions>();
  solver.load<CarriedFenceSummaryAnalysis>(function, helpers, carriedBody,
                                           stats);
  return solver.initializeAndRun(function);
}

static FenceSummary lookupSummary(DataFlowSolver &solver, Value value) {
  auto *lattice = solver.lookupState<FenceLattice>(value);
  return lattice && lattice->getValue().initialized ? lattice->getValue()
                                                    : FenceSummary::unknown();
}

struct HelperNode {
  FunctionOpInterface function;
  SmallVector<HelperNode *> callees;
};
struct HelperGraphTraits {
  using NodeRef = HelperNode *;
  using ChildIteratorType = SmallVectorImpl<HelperNode *>::iterator;
  static NodeRef getEntryNode(NodeRef node) { return node; }
  static ChildIteratorType child_begin(NodeRef node) {
    return node->callees.begin();
  }
  static ChildIteratorType child_end(NodeRef node) {
    return node->callees.end();
  }
};

// Index reachable helper bodies once. Stable node ownership and LLVM's explicit
// SCC stack avoid recursion proportional to the number of helper calls.
static HelperNode
buildHelperGraph(FunctionOpInterface root,
                 DenseMap<Operation *, std::unique_ptr<HelperNode>> &nodes,
                 CarriedFenceAnalysisStats *stats) {
  HelperNode entry;
  SmallVector<HelperNode *> pending;
  auto indexCalls = [&](FunctionOpInterface function, HelperNode &node) {
    function.walk([&](CallOpInterface call) {
      if (stats) {
        ++stats->helperCallEdges;
      }
      auto callee =
          dyn_cast_if_present<FunctionOpInterface>(call.resolveCallable());
      if (!callee || callee.isExternal()) {
        return;
      }
      auto &owned = nodes[callee.getOperation()];
      if (!owned) {
        owned = std::make_unique<HelperNode>();
        owned->function = callee;
        pending.push_back(owned.get());
      }
      node.callees.push_back(owned.get());
    });
  };
  indexCalls(root, entry);
  for (size_t next = 0; next < pending.size(); ++next) {
    indexCalls(pending[next]->function, *pending[next]);
  }
  return entry;
}

static SmallVector<FenceSummary>
conservativeHelper(FunctionOpInterface function) {
  auto summary = FenceSummary::fresh();
  for (auto [index, type] : llvm::enumerate(function.getArgumentTypes())) {
    if (isFenceOrTimepoint(type)) {
      summary = FenceSummary::join(
          summary, FenceSummary::parameter(index, function.getNumArguments()));
    }
  }
  summary.addGrowth();
  SmallVector<FenceSummary> results;
  for (Type type : function.getResultTypes()) {
    results.push_back(isFenceOrTimepoint(type) ? summary
                                               : FenceSummary::fresh());
  }
  return results;
}

static LogicalResult buildHelperSummaries(FunctionOpInterface root,
                                          HelperSummaries &helpers,
                                          CarriedFenceAnalysisStats *stats) {
  DenseMap<Operation *, std::unique_ptr<HelperNode>> nodes;
  HelperNode entry = buildHelperGraph(root, nodes, stats);
  using SCCIterator = llvm::scc_iterator<HelperNode *, HelperGraphTraits>;
  for (auto it = SCCIterator::begin(&entry); !it.isAtEnd(); ++it) {
    // Seed the entire SCC before solving any member. Recursive calls may
    // combine their operands; acyclic calls use already solved summaries.
    for (HelperNode *node : *it) {
      if (node->function) {
        helpers[node->function] = conservativeHelper(node->function);
      }
    }
    for (HelperNode *node : *it) {
      if (!node->function) {
        continue;
      }
      DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
      if (failed(solveFenceFacts(solver, node->function, helpers, nullptr,
                                 stats))) {
        return failure();
      }
      SmallVector<FenceSummary> results(node->function.getNumResults(),
                                        FenceSummary::fresh());
      node->function.walk([&](Operation *op) {
        if (!op->hasTrait<OpTrait::ReturnLike>() ||
            op->getParentOp() != node->function.getOperation()) {
          return;
        }
        for (auto [result, operand] :
             llvm::zip_equal(results, op->getOperands())) {
          result = FenceSummary::join(result, lookupSummary(solver, operand));
        }
      });
      helpers[node->function] = std::move(results);
      if (stats) {
        ++stats->helperSummaries;
      }
    }
  }
  return success();
}

} // namespace

FailureOr<llvm::DenseMap<Value, CarriedFenceFacts>>
analyzeLoopCarriedFences(Block &body, ValueRange values,
                         CarriedFenceAnalysisStats *stats) {
  if (stats) {
    *stats = {};
  }
  auto function = body.getParentOp()->getParentOfType<FunctionOpInterface>();
  if (!function) {
    return body.getParentOp()->emitError(
        "loop fence analysis requires a function");
  }
  HelperSummaries helpers;
  if (failed(buildHelperSummaries(function, helpers, stats))) {
    return function.emitError(
        "failed to analyze carried-fence helper summaries");
  }
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  if (failed(solveFenceFacts(solver, function, helpers, &body, stats))) {
    return function.emitError("failed to analyze loop-carried fence values");
  }
  llvm::DenseMap<Value, CarriedFenceFacts> facts;
  for (Value value : values) {
    auto summary = lookupSummary(solver, value);
    facts[value] = {summary.unknownHolds || summary.provenance.any(),
                    summary.unknownGrows || summary.growth.any()};
  }
  return facts;
}

} // namespace mlir::iree_compiler::stablehlo
