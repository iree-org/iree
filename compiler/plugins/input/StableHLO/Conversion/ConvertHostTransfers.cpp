// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Lowers infeed, outfeed and host send/recv to the asynchronous
// `stablehlo_io` imports. Each transfer waits on its token and signals a new
// fence that becomes its token result. Every transfer also reaches the
// completion of its function, so effects whose tokens are dropped still finish
// and report failure before the invocation does.

#include "compiler/plugins/input/StableHLO/Conversion/CarriedFenceAnalysis.h"
#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOHALUtils.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

namespace {

constexpr StringLiteral kInvocationWaitAttr = "iree.abi.invocation_wait";
constexpr StringLiteral kCompletionAttr = "iree.abi.completion";

//===----------------------------------------------------------------------===//
// Completion threading, on tokens
//===----------------------------------------------------------------------===//

// Computes membership only. The temporary reverse edges die before threading
// changes any function signature or call site.
static llvm::DenseSet<Operation *>
collectHostEffectClosure(ModuleOp module, SymbolTableCollection &symbols,
                         HostTransferCompletionStats *stats) {
  if (stats) {
    *stats = {};
  }
  llvm::DenseSet<Operation *> effectful;
  // Index defined functions in every nested module. Symbol resolution keeps
  // identically named helpers in distinct symbol tables separate.
  llvm::DenseMap<Operation *, SmallVector<func::FuncOp>> callers;
  SmallVector<func::FuncOp> worklist;
  SmallVector<func::FuncOp> functions;
  module.walk(
      [&functions](func::FuncOp function) { functions.push_back(function); });
  for (func::FuncOp funcOp : functions) {
    if (funcOp.isExternal()) {
      continue;
    }
    if (stats) {
      ++stats->functionBodies;
    }
    bool hasTransfer = false;
    funcOp.walk([&](Operation *op) {
      hasTransfer |= isStableHLOHostStreamingOp(op);
      if (auto call = dyn_cast<func::CallOp>(op)) {
        if (stats) {
          ++stats->callEdges;
        }
        auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (callee) {
          callers[callee.getOperation()].push_back(funcOp);
        }
      }
    });
    if (hasTransfer && effectful.insert(funcOp).second) {
      worklist.push_back(funcOp);
    }
  }
  // A function enters the FIFO once. Recursive components propagate effects
  // from a seed without repeated whole-module scans or call-stack recursion.
  for (size_t next = 0; next < worklist.size(); ++next) {
    for (func::FuncOp caller : callers.lookup(worklist[next].getOperation())) {
      if (stats) {
        ++stats->propagatedEdges;
      }
      if (effectful.insert(caller).second) {
        worklist.push_back(caller);
      }
    }
  }
  return effectful;
}

// Existing slots retain their dictionaries; the appended completion slot has
// no per-value metadata. An absent array remains absent.
static ArrayAttr appendEmptySlotAttrs(ArrayAttr attrs) {
  if (!attrs) {
    return {};
  }
  SmallVector<Attribute> extended(attrs.begin(), attrs.end());
  extended.push_back(DictionaryAttr::get(attrs.getContext()));
  return ArrayAttr::get(attrs.getContext(), extended);
}

// Threads an entry token into the host transfers of functions and a summary
// token of their completion out of them.
class CompletionThreader {
public:
  CompletionThreader(ModuleOp module, SymbolTableCollection &symbols,
                     HostTransferCompletionStats *stats)
      : symbols(symbols),
        effectful(collectHostEffectClosure(module, symbols, stats)) {}

  // Adds a trailing entry argument and completion result to every function
  // with effects. Public functions mark them for the ABI wrapper.
  LogicalResult run(ModuleOp module) {
    if (effectful.empty()) {
      return success();
    }
    // Only now is the StableHLO dialect known to be loaded.
    tokenType = mlir::stablehlo::TokenType::get(module.getContext());
    SmallVector<func::FuncOp> functions;
    module.walk(
        [&functions](func::FuncOp function) { functions.push_back(function); });
    if (failed(validateConsumers(module, functions))) {
      return failure();
    }
    for (func::FuncOp funcOp : functions) {
      if (!effectful.contains(funcOp)) {
        continue;
      }
      if (!funcOp.getBody().hasOneBlock()) {
        return funcOp.emitOpError()
               << "host transfers need a function with one block";
      }
      MLIRContext *context = funcOp.getContext();
      auto markIfPublic = [&](StringRef name) {
        return funcOp.isPublic()
                   ? DictionaryAttr::get(
                         context, NamedAttribute(StringAttr::get(context, name),
                                                 UnitAttr::get(context)))
                   : DictionaryAttr::get(context);
      };
      unsigned argIndex = funcOp.getNumArguments();
      if (failed(funcOp.insertArgument(argIndex, tokenType,
                                       markIfPublic(kInvocationWaitAttr),
                                       funcOp.getLoc()))) {
        return failure();
      }
      Block &body = funcOp.front();
      Value entry = body.getArgument(argIndex);
      covered.insert(entry);
      FailureOr<Value> summary = threadBlock(body, entry);
      if (failed(summary)) {
        return failure();
      }
      Operation *terminator = body.getTerminator();
      Value done = *summary;
      if (!done) {
        OpBuilder builder(terminator);
        done = mlir::stablehlo::CreateTokenOp::create(builder, funcOp.getLoc(),
                                                      tokenType);
      }
      if (failed(funcOp.insertResult(funcOp.getNumResults(), tokenType,
                                     markIfPublic(kCompletionAttr)))) {
        return failure();
      }
      terminator->insertOperands(terminator->getNumOperands(), done);
    }
    return success();
  }

private:
  // Validate signature consumers before adding any completion slots. A
  // symbolic function value cannot be retargeted by direct-call threading.
  LogicalResult validateConsumers(ModuleOp module,
                                  ArrayRef<func::FuncOp> functions) {
    SymbolUserMap users(symbols, module);
    for (func::FuncOp function : functions) {
      if (!effectful.contains(function)) {
        continue;
      }
      if (llvm::any_of(users.getUsers(function), [](Operation *user) {
            return !isa<func::CallOp>(user);
          })) {
        return function.emitError(
            "host-transfer functions require only direct call users");
      }
      WalkResult invalid = function.walk([&](func::CallOp call) {
        auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee || !callee.isExternal()) {
          return WalkResult::advance();
        }
        for (unsigned index = 0; index < callee.getNumArguments(); ++index) {
          Attribute wait = callee.getArgAttr(index, kWaitArgumentAttr);
          if (wait &&
              (!isa<UnitAttr>(wait) || !isa<mlir::stablehlo::TokenType>(
                                           callee.getArgumentTypes()[index]))) {
            call.emitError("host-transfer waits require unit attributes "
                           "on direct token arguments");
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      if (invalid.wasInterrupted()) {
        return failure();
      }
    }
    return success();
  }

  bool isEffectfulCall(func::CallOp callOp) {
    auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
        callOp, callOp.getCalleeAttr());
    return callee && effectful.contains(callee);
  }

  bool holdsEffects(Operation *op) {
    return op
        ->walk([&](Operation *nested) {
          if (isStableHLOHostStreamingOp(nested)) {
            return WalkResult::interrupt();
          }
          auto callOp = dyn_cast<func::CallOp>(nested);
          return callOp && isEffectfulCall(callOp) ? WalkResult::interrupt()
                                                   : WalkResult::advance();
        })
        .wasInterrupted();
  }

  // Returns |token| ordered after |entry|.
  Value gate(OpBuilder &builder, Location loc, Value token, Value entry) {
    if (covered.contains(token)) {
      return token;
    }
    Operation *producer = token.getDefiningOp();
    if (isa_and_present<mlir::stablehlo::CreateTokenOp>(producer) ||
        (isa_and_present<mlir::stablehlo::AfterAllOp>(producer) &&
         producer->getNumOperands() == 0)) {
      return entry;
    }
    Value joined = mlir::stablehlo::AfterAllOp::create(
        builder, loc, tokenType, ValueRange{token, entry});
    covered.insert(joined);
    return joined;
  }

  // Orders the tokens an import waits on, through its kWaitArgumentAttr
  // arguments, after |entry|.
  void gateWaitArguments(func::CallOp callOp, Value entry) {
    auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
        callOp, callOp.getCalleeAttr());
    if (!callee || !callee.isExternal()) {
      return;
    }
    for (unsigned i = 0, e = callee.getNumArguments(); i < e; ++i) {
      if (callee.getArgAttr(i, kWaitArgumentAttr)) {
        OpBuilder builder(callOp);
        OpOperand &wait = callOp->getOpOperand(i);
        wait.set(gate(builder, callOp.getLoc(), wait.get(), entry));
      }
    }
  }

  // Joins |tokens| before |terminator|; null when there are none.
  Value summarize(ArrayRef<Value> tokens, Operation *terminator) {
    if (tokens.empty()) {
      return {};
    }
    if (tokens.size() == 1) {
      return tokens.front();
    }
    OpBuilder builder(terminator);
    return mlir::stablehlo::AfterAllOp::create(builder, terminator->getLoc(),
                                               tokenType, tokens);
  }

  // Appends the summary of |block| to its terminator, or a token that is
  // already reached when it has none.
  LogicalResult yieldSummary(Block &block, Value entry, Value carried) {
    FailureOr<Value> summary = threadBlock(block, entry);
    if (failed(summary)) {
      return failure();
    }
    Operation *terminator = block.getTerminator();
    OpBuilder builder(terminator);
    Value yielded = *summary;
    if (carried) {
      yielded = yielded ? mlir::stablehlo::AfterAllOp::create(
                              builder, terminator->getLoc(), tokenType,
                              ValueRange{carried, yielded})
                              .getResult()
                        : carried;
    } else if (!yielded) {
      yielded = mlir::stablehlo::CreateTokenOp::create(
          builder, terminator->getLoc(), tokenType);
    }
    terminator->insertOperands(terminator->getNumOperands(), yielded);
    return success();
  }

  // Gates the effects of |block| on |entry| and returns the token of their
  // completion, or null when the block has none.
  FailureOr<Value> threadBlock(Block &block, Value entry) {
    SmallVector<Value> pending;
    for (Operation &op : llvm::make_early_inc_range(block)) {
      if (op.hasTrait<OpTrait::IsTerminator>()) {
        break;
      }
      if (!holdsEffects(&op)) {
        if (auto join = dyn_cast<mlir::stablehlo::AfterAllOp>(op)) {
          if (llvm::any_of(join.getInputs(),
                           [&](Value v) { return covered.contains(v); })) {
            covered.insert(join.getResult());
          }
        }
        op.walk([&](func::CallOp callOp) { gateWaitArguments(callOp, entry); });
        continue;
      }
      // A transfer's signal fails or completes after its wait, so it covers a
      // pending token it waits on.
      if (isStableHLOHostStreamingOp(&op)) {
        llvm::erase(pending, op.getOperand(op.getNumOperands() - 1));
      }
      FailureOr<Value> done = threadOp(op, entry);
      if (failed(done)) {
        return failure();
      }
      covered.insert(*done);
      pending.push_back(*done);
    }
    return summarize(pending, block.getTerminator());
  }

  // Appends the completion argument and result without moving existing slots
  // or losing call metadata. The completion result is untied.
  Value threadCall(func::CallOp call, Value entry) {
    OpBuilder builder(call);
    SmallVector<Value> operands(call.getOperands());
    operands.push_back(entry);
    SmallVector<Type> resultTypes(call.getResultTypes());
    resultTypes.push_back(tokenType);
    auto newCall = func::CallOp::create(
        builder, call.getLoc(), call.getCalleeAttr(), resultTypes, operands);
    newCall->setDiscardableAttrs(call->getDiscardableAttrDictionary());
    newCall.setArgAttrsAttr(appendEmptySlotAttrs(call.getArgAttrsAttr()));
    newCall.setResAttrsAttr(appendEmptySlotAttrs(call.getResAttrsAttr()));
    newCall.setNoInline(call.getNoInline());
    if (auto ties = call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands")) {
      SmallVector<Attribute> extended(ties.begin(), ties.end());
      extended.push_back(builder.getIndexAttr(-1));
      newCall->setAttr("iree.abi.tied_operands",
                       builder.getArrayAttr(extended));
    }
    call.replaceAllUsesWith(newCall.getResults().drop_back());
    call.erase();
    return newCall.getResults().back();
  }

  // Threads one op holding effects and returns its completion token.
  FailureOr<Value> threadOp(Operation &op, Value entry) {
    OpBuilder builder(&op);
    Location loc = op.getLoc();
    if (isStableHLOHostStreamingOp(&op)) {
      OpOperand &token = op.getOpOperand(op.getNumOperands() - 1);
      token.set(gate(builder, loc, token.get(), entry));
      return op.getResult(op.getNumResults() - 1);
    }
    if (auto callOp = dyn_cast<func::CallOp>(op)) {
      return threadCall(callOp, entry);
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      SmallVector<Type> resultTypes(ifOp.getResultTypes());
      resultTypes.push_back(tokenType);
      auto newIf = scf::IfOp::create(builder, loc, resultTypes,
                                     ifOp.getCondition(), /*withElse=*/false);
      newIf.getThenRegion().takeBody(ifOp.getThenRegion());
      if (ifOp.getElseRegion().empty()) {
        OpBuilder::InsertionGuard guard(builder);
        builder.createBlock(&newIf.getElseRegion());
        scf::YieldOp::create(builder, loc);
      } else {
        newIf.getElseRegion().takeBody(ifOp.getElseRegion());
      }
      for (Region *region : {&newIf.getThenRegion(), &newIf.getElseRegion()}) {
        if (failed(yieldSummary(region->front(), entry, /*carried=*/{}))) {
          return failure();
        }
      }
      ifOp.replaceAllUsesWith(newIf.getResults().drop_back());
      ifOp.erase();
      return newIf.getResults().back();
    }
    if (auto switchOp = dyn_cast<scf::IndexSwitchOp>(op)) {
      SmallVector<Type> resultTypes(switchOp.getResultTypes());
      resultTypes.push_back(tokenType);
      auto newSwitch = scf::IndexSwitchOp::create(
          builder, loc, resultTypes, switchOp.getArg(), switchOp.getCasesAttr(),
          switchOp.getNumCases());
      newSwitch.getDefaultRegion().takeBody(switchOp.getDefaultRegion());
      for (auto [to, from] : llvm::zip_equal(newSwitch.getCaseRegions(),
                                             switchOp.getCaseRegions())) {
        to.takeBody(from);
      }
      for (Region &region : newSwitch->getRegions()) {
        if (failed(yieldSummary(region.front(), entry, /*carried=*/{}))) {
          return failure();
        }
      }
      switchOp.replaceAllUsesWith(newSwitch.getResults().drop_back());
      switchOp.erase();
      return newSwitch.getResults().back();
    }
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      SmallVector<Value> inits(forOp.getInitArgs());
      inits.push_back(
          mlir::stablehlo::CreateTokenOp::create(builder, loc, tokenType));
      auto newFor =
          scf::ForOp::create(builder, loc, forOp.getLowerBound(),
                             forOp.getUpperBound(), forOp.getStep(), inits,
                             /*bodyBuilder=*/nullptr, forOp.getUnsignedCmp());
      newFor.getRegion().takeBody(forOp.getRegion());
      Block &body = *newFor.getBody();
      Value carried = body.addArgument(tokenType, loc);
      if (failed(yieldSummary(body, entry, carried))) {
        return failure();
      }
      forOp.replaceAllUsesWith(newFor.getResults().drop_back());
      forOp.erase();
      return newFor.getResults().back();
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
      SmallVector<Value> inits(whileOp.getInits());
      inits.push_back(
          mlir::stablehlo::CreateTokenOp::create(builder, loc, tokenType));
      SmallVector<Type> resultTypes(whileOp.getResultTypes());
      resultTypes.push_back(tokenType);
      auto newWhile = scf::WhileOp::create(builder, loc, resultTypes, inits,
                                           /*beforeBuilder=*/nullptr,
                                           /*afterBuilder=*/nullptr);
      newWhile.getBefore().takeBody(whileOp.getBefore());
      newWhile.getAfter().takeBody(whileOp.getAfter());
      Block &before = newWhile.getBefore().front();
      Block &after = newWhile.getAfter().front();
      Value beforeCarried = before.addArgument(tokenType, loc);
      Value afterCarried = after.addArgument(tokenType, loc);
      if (failed(yieldSummary(before, entry, beforeCarried)) ||
          failed(yieldSummary(after, entry, afterCarried))) {
        return failure();
      }
      whileOp.replaceAllUsesWith(newWhile.getResults().drop_back());
      whileOp.erase();
      return newWhile.getResults().back();
    }
    return op.emitOpError()
           << "cannot carry the completion of a host transfer out of this op";
  }

  SymbolTableCollection &symbols;
  Type tokenType;
  llvm::DenseSet<Operation *> effectful;
  // Tokens already ordered after the entry of their function.
  llvm::DenseSet<Value> covered;
};

//===----------------------------------------------------------------------===//
// Conversion to the asynchronous imports, on fences
//===----------------------------------------------------------------------===//

static IREE::Util::ListType getBufferViewListType(MLIRContext *context) {
  return IREE::Util::ListType::get(IREE::Util::VariantType::get(context));
}

// A new pending fence on the device of |op|.
static Value createFence(Operation *op, OpBuilder &builder) {
  DeviceValues device = resolveDevice(op, builder);
  return IREE::HAL::FenceCreateOp::create(
      builder, op->getLoc(), builder.getType<IREE::HAL::FenceType>(),
      device.device, IREE::HAL::FenceFlagBitfield::None);
}

enum class HostTransferDirection { Send, Receive };

// The fixed native ABI and an optional existing declaration, validated before
// transfer arguments, fences, or tensor exports are built.
struct AsyncImportPlan {
  ModuleOp module;
  StringAttr name;
  FunctionType type;
  func::FuncOp existing;
};

// These reserved imports already use the native reference ABI. Require the
// stub marker so entry-point wrapping cannot reinterpret their completion
// slots.
static bool matchesNativeImport(func::FuncOp import, FunctionType type) {
  if (!import || !import.isPrivate() || !import.isExternal() ||
      import.getFunctionType() != type ||
      !import->getAttrOfType<UnitAttr>("iree.abi.stub")) {
    return false;
  }
  for (ArrayAttr slots : {import.getArgAttrsAttr(), import.getResAttrsAttr()}) {
    if (slots &&
        !llvm::all_of(slots.getAsRange<DictionaryAttr>(),
                      [](DictionaryAttr attrs) { return attrs.empty(); })) {
      return false;
    }
  }
  return llvm::all_of(import->getDiscardableAttrs(), [](NamedAttribute attr) {
    return attr.getName() == "iree.abi.stub";
  });
}

static FailureOr<AsyncImportPlan>
validateAsyncImport(Operation *op, StringRef name, TypeRange prefixTypes,
                    HostTransferDirection direction,
                    ConversionPatternRewriter &rewriter) {
  MLIRContext *context = rewriter.getContext();
  Type fenceType = rewriter.getType<IREE::HAL::FenceType>();
  Type listType = getBufferViewListType(context);
  SmallVector<Type> argumentTypes(prefixTypes);
  SmallVector<Type> resultTypes;
  if (direction == HostTransferDirection::Send) {
    argumentTypes.push_back(listType);
  } else {
    resultTypes.push_back(listType);
  }
  argumentTypes.append({fenceType, fenceType});
  FunctionType type = rewriter.getFunctionType(argumentTypes, resultTypes);
  auto module = op->getParentOfType<ModuleOp>();
  Operation *symbol = module.lookupSymbol(name);
  auto import = dyn_cast_if_present<func::FuncOp>(symbol);
  if (symbol && !matchesNativeImport(import, type)) {
    return rewriter.notifyMatchFailure(op, "conflicting stablehlo_io import");
  }
  return AsyncImportPlan{module, rewriter.getStringAttr(name), type, import};
}

// Calls a validated native-form import, declaring it on first use. The stub
// marker keeps the ABI wrapper from wrapping a new declaration again.
static func::CallOp createAsyncImportCall(Operation *op,
                                          const AsyncImportPlan &plan,
                                          ValueRange arguments,
                                          PatternRewriter &rewriter) {
  func::FuncOp import = plan.existing;
  if (!import) {
    OpBuilder::InsertionGuard guard(rewriter);
    ModuleOp module = plan.module;
    rewriter.setInsertionPointToStart(module.getBody());
    import = func::FuncOp::create(rewriter, op->getLoc(), plan.name.getValue(),
                                  plan.type);
    import.setPrivate();
    import->setAttr("iree.abi.stub", rewriter.getUnitAttr());
  }
  return func::CallOp::create(rewriter, op->getLoc(), import, arguments);
}

// Submits |inputs| to the validated import after |arguments|. The provider
// reads them once |token| and their producers are reached. Returns the signal.
static Value sendToHost(Operation *op, const AsyncImportPlan &plan,
                        SmallVector<Value> arguments, ValueRange inputs,
                        Value token, PatternRewriter &rewriter) {
  Location loc = op->getLoc();
  Type fenceType = rewriter.getType<IREE::HAL::FenceType>();
  Value wait = token;
  SmallVector<Value> ready(inputs);
  if (!inputs.empty()) {
    Value readyFence = createFence(op, rewriter);
    ready =
        IREE::HAL::TensorBarrierOp::create(rewriter, loc, inputs, readyFence)
            .getResults();
    wait = IREE::HAL::FenceJoinOp::create(rewriter, loc, fenceType,
                                          IREE::HAL::FenceFlagBitfield::None,
                                          ValueRange{token, readyFence});
  }
  auto viewType = rewriter.getType<IREE::HAL::BufferViewType>();
  Value count = arith::ConstantIndexOp::create(rewriter, loc, ready.size());
  Value list = IREE::Util::ListCreateOp::create(
      rewriter, loc, getBufferViewListType(rewriter.getContext()), count);
  IREE::Util::ListResizeOp::create(rewriter, loc, list, count);
  for (auto [index, input] : llvm::enumerate(ready)) {
    Value view = IREE::HAL::TensorExportOp::create(
        rewriter, loc, viewType, input, TypeAttr::get(input.getType()),
        /*name=*/nullptr, /*affinity=*/nullptr);
    IREE::Util::ListSetOp::create(
        rewriter, loc, list,
        arith::ConstantIndexOp::create(rewriter, loc, index), view);
  }
  Value signal = createFence(op, rewriter);
  arguments.append({list, wait, signal});
  createAsyncImportCall(op, plan, arguments, rewriter);
  return signal;
}

// Submits the validated receive after |token| and imports the views of the list
// it returns as |resultTypes|, each ready once the signal is. Returns the
// tensors and then the signal.
static SmallVector<Value> receiveFromHost(Operation *op,
                                          const AsyncImportPlan &plan,
                                          SmallVector<Value> arguments,
                                          TypeRange resultTypes, Value token,
                                          PatternRewriter &rewriter) {
  Location loc = op->getLoc();
  Value signal = createFence(op, rewriter);
  arguments.append({token, signal});
  func::CallOp call = createAsyncImportCall(op, plan, arguments, rewriter);
  Value list = call.getResult(0);
  // The provider returns one view per result; their types and shapes are
  // checked by the imports.
  auto viewType = rewriter.getType<IREE::HAL::BufferViewType>();
  SmallVector<Value> results;
  for (auto [index, resultType] : llvm::enumerate(resultTypes)) {
    Value view = IREE::Util::ListGetOp::create(
        rewriter, loc, viewType, list,
        arith::ConstantIndexOp::create(rewriter, loc, index));
    results.push_back(IREE::HAL::TensorImportOp::create(
        rewriter, loc, resultType, view, TypeAttr::get(resultType),
        /*consume=*/false, signal, /*name=*/nullptr, /*affinity=*/nullptr));
  }
  results.push_back(signal);
  return results;
}

static SmallVector<Value>
buildChannelArguments(mlir::stablehlo::ChannelHandleAttr handle, Location loc,
                      PatternRewriter &rewriter) {
  return {arith::ConstantIntOp::create(rewriter, loc, handle.getHandle(), 64),
          arith::ConstantIntOp::create(rewriter, loc, handle.getType(), 64)};
}

struct InfeedOpConversion final
    : OpConversionPattern<mlir::stablehlo::InfeedOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::InfeedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(
            TypeRange(op->getResultTypes()).drop_back(), resultTypes))) {
      return rewriter.notifyMatchFailure(op, "unsupported result types");
    }
    auto plan = validateAsyncImport(
        op, "stablehlo_io.infeed_async",
        TypeRange{rewriter.getType<IREE::Util::BufferType>()},
        HostTransferDirection::Receive, rewriter);
    if (failed(plan)) {
      return failure();
    }
    Value config = IREE::Util::BufferConstantOp::create(rewriter, op.getLoc(),
                                                        op.getInfeedConfig());
    SmallVector<Value> results = receiveFromHost(
        op, *plan, {config}, resultTypes, adaptor.getToken(), rewriter);
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct OutfeedOpConversion final
    : OpConversionPattern<mlir::stablehlo::OutfeedOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::OutfeedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto plan = validateAsyncImport(
        op, "stablehlo_io.outfeed_async",
        TypeRange{rewriter.getType<IREE::Util::BufferType>()},
        HostTransferDirection::Send, rewriter);
    if (failed(plan)) {
      return failure();
    }
    Value config = IREE::Util::BufferConstantOp::create(rewriter, op.getLoc(),
                                                        op.getOutfeedConfig());
    Value signal = sendToHost(op, *plan, {config}, adaptor.getInputs(),
                              adaptor.getToken(), rewriter);
    rewriter.replaceOp(op, signal);
    return success();
  }
};

struct HostSendOpConversion final
    : OpConversionPattern<mlir::stablehlo::SendOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::SendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getIsHostTransfer()) {
      return rewriter.notifyMatchFailure(op, "not a host transfer");
    }
    auto plan = validateAsyncImport(
        op, "stablehlo_io.send_async",
        TypeRange{rewriter.getI64Type(), rewriter.getI64Type()},
        HostTransferDirection::Send, rewriter);
    if (failed(plan)) {
      return failure();
    }
    Value signal = sendToHost(
        op, *plan,
        buildChannelArguments(op.getChannelHandle(), op.getLoc(), rewriter),
        adaptor.getInputs(), adaptor.getToken(), rewriter);
    rewriter.replaceOp(op, signal);
    return success();
  }
};

struct HostRecvOpConversion final
    : OpConversionPattern<mlir::stablehlo::RecvOp> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(mlir::stablehlo::RecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getIsHostTransfer()) {
      return rewriter.notifyMatchFailure(op, "not a host transfer");
    }
    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(
            TypeRange(op->getResultTypes()).drop_back(), resultTypes))) {
      return rewriter.notifyMatchFailure(op, "unsupported result types");
    }
    auto plan = validateAsyncImport(
        op, "stablehlo_io.recv_async",
        TypeRange{rewriter.getI64Type(), rewriter.getI64Type()},
        HostTransferDirection::Receive, rewriter);
    if (failed(plan)) {
      return failure();
    }
    SmallVector<Value> results = receiveFromHost(
        op, *plan,
        buildChannelArguments(op.getChannelHandle(), op.getLoc(), rewriter),
        resultTypes, adaptor.getToken(), rewriter);
    rewriter.replaceOp(op, results);
    return success();
  }
};

// Declares the native-form import |name| of |type| in |module| on first use.
static FailureOr<func::FuncOp> ensureNativeImport(ModuleOp module,
                                                  OpBuilder &builder,
                                                  StringRef name,
                                                  FunctionType type) {
  Operation *symbol = module.lookupSymbol(name);
  auto import = dyn_cast_if_present<func::FuncOp>(symbol);
  if (symbol) {
    if (!matchesNativeImport(import, type)) {
      return module.emitError() << "conflicting " << name << " import";
    }
    return import;
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  import = func::FuncOp::create(builder, module.getLoc(), name, type);
  import.setPrivate();
  import->setAttr("iree.abi.stub", builder.getUnitAttr());
  return import;
}

// Returns a fence the provider signals once |wait| is reached; admitting it
// holds an entry of the bounded queues until then.
static FailureOr<Value> consolidate(Operation *loop, OpBuilder &builder,
                                    Value wait) {
  Location loc = loop->getLoc();
  Type fenceType = builder.getType<IREE::HAL::FenceType>();
  FailureOr<func::FuncOp> import =
      ensureNativeImport(loop->getParentOfType<ModuleOp>(), builder,
                         "stablehlo_io.consolidate_async",
                         builder.getFunctionType({fenceType, fenceType}, {}));
  if (failed(import)) {
    return failure();
  }
  DeviceValues device = resolveDevice(loop, builder);
  Value signal =
      IREE::HAL::FenceCreateOp::create(builder, loc, fenceType, device.device,
                                       IREE::HAL::FenceFlagBitfield::None);
  func::CallOp::create(builder, loc, *import, ValueRange{wait, signal});
  return signal;
}

// Returns whether every fence in |fences| has been reached successfully; a
// null fence has. Never waits.
static Value buildFencesReachedCondition(OpBuilder &builder, Location loc,
                                         ValueRange fences) {
  Value all = arith::ConstantIntOp::create(builder, loc, 1, 1);
  for (Value fence : fences) {
    Value null = IREE::Util::NullOp::create(builder, loc, fence.getType());
    Value isNull = IREE::Util::CmpEQOp::create(builder, loc, fence, null);
    auto ifOp = scf::IfOp::create(builder, loc, builder.getI1Type(), isNull,
                                  /*withElseRegion=*/true);
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(ifOp.thenBlock());
      scf::YieldOp::create(
          builder, loc,
          ValueRange{arith::ConstantIntOp::create(builder, loc, 1, 1)});
      builder.setInsertionPointToStart(ifOp.elseBlock());
      Value status = IREE::HAL::FenceQueryOp::create(
          builder, loc, builder.getI32Type(), fence);
      Value ok = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::eq, status,
          arith::ConstantIntOp::create(builder, loc, 0, 32));
      scf::YieldOp::create(builder, loc, ValueRange{ok});
    }
    all = arith::AndIOp::create(builder, loc, all, ifOp.getResult(0));
  }
  return all;
}

struct ConsolidationDecision {
  OpOperand *operand;
  Value value;
  IREE::HAL::FenceJoinOp join;
  SmallVector<Value> carried;
  SmallVector<Value> current;
  bool fastPath;
};

// Plan every query before imports, replacement, or join erasure can invalidate
// the dataflow snapshot. Decisions borrow IR only for this loop's emission.
static FailureOr<SmallVector<ConsolidationDecision>>
planCarriedFenceConsolidation(Operation *terminator, Block &body) {
  SmallVector<Value> queriedValues;
  for (Value value : terminator->getOperands()) {
    if (!isa<IREE::HAL::FenceType>(value.getType())) {
      continue;
    }
    queriedValues.push_back(value);
    auto join = value.getDefiningOp<IREE::HAL::FenceJoinOp>();
    if (join && join->getBlock() == &body) {
      llvm::append_range(queriedValues, join.getFences());
    }
  }
  if (queriedValues.empty()) {
    return SmallVector<ConsolidationDecision>{};
  }
  auto facts = analyzeLoopCarriedFences(body, queriedValues);
  if (failed(facts)) {
    return failure();
  }
  SmallVector<ConsolidationDecision> decisions;
  for (OpOperand &operand : terminator->getOpOperands()) {
    Value value = operand.get();
    if (!isa<IREE::HAL::FenceType>(value.getType()) ||
        !facts->lookup(value).grows) {
      continue;
    }
    ConsolidationDecision decision{
        &operand, value, value.getDefiningOp<IREE::HAL::FenceJoinOp>(),
        {},       {},    false};
    if (decision.join && decision.join->getBlock() == &body) {
      for (Value fence : decision.join.getFences()) {
        auto arg = dyn_cast<BlockArgument>(fence);
        if (arg && arg.getOwner() == &body) {
          decision.carried.push_back(fence);
        } else if (!fence.getDefiningOp<IREE::Util::NullOp>()) {
          decision.current.push_back(fence);
        }
      }
    }
    decision.fastPath = !decision.carried.empty() &&
                        llvm::none_of(decision.current, [&](Value fence) {
                          return facts->lookup(fence).holds;
                        });
    decisions.push_back(std::move(decision));
  }
  return decisions;
}

// Bound the next iteration's fence storage. A direct carried/current join can
// skip admission once every carried fence has reached successfully.
static LogicalResult
emitFenceConsolidation(Operation *loop, Operation *terminator,
                       const ConsolidationDecision &decision) {
  OpBuilder builder(terminator);
  Location loc = loop->getLoc();
  Value value = decision.value;
  auto join = decision.join;
  const auto &carried = decision.carried;
  const auto &current = decision.current;
  if (!decision.fastPath) {
    FailureOr<Value> next = consolidate(loop, builder, value);
    if (failed(next)) {
      return failure();
    }
    decision.operand->set(*next);
    return success();
  }
  Type fenceType = value.getType();
  Value now;
  if (current.empty()) {
    now = IREE::Util::NullOp::create(builder, loc, fenceType);
  } else if (current.size() == 1) {
    now = current.front();
  } else {
    now = IREE::HAL::FenceJoinOp::create(
        builder, loc, fenceType, IREE::HAL::FenceFlagBitfield::None, current);
  }
  Value reached = buildFencesReachedCondition(builder, loc, carried);
  auto ifOp = scf::IfOp::create(builder, loc, fenceType, reached,
                                /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(ifOp.thenBlock());
    scf::YieldOp::create(builder, loc, ValueRange{now});
    builder.setInsertionPointToStart(ifOp.elseBlock());
    SmallVector<Value> all(carried);
    if (!current.empty()) {
      all.push_back(now);
    }
    Value wait = all.size() == 1 ? all.front()
                                 : IREE::HAL::FenceJoinOp::create(
                                       builder, loc, fenceType,
                                       IREE::HAL::FenceFlagBitfield::None, all)
                                       .getResult();
    FailureOr<Value> next = consolidate(loop, builder, wait);
    if (failed(next)) {
      return failure();
    }
    scf::YieldOp::create(builder, loc, ValueRange{*next});
  }
  decision.operand->set(ifOp.getResult(0));
  if (join->use_empty()) {
    join->erase();
  }
  return success();
}

static LogicalResult
consolidateCarriedFences(Operation *loop, Operation *terminator, Block &body) {
  auto decisions = planCarriedFenceConsolidation(terminator, body);
  if (failed(decisions)) {
    return failure();
  }
  for (const auto &decision : *decisions) {
    if (failed(emitFenceConsolidation(loop, terminator, decision))) {
      return failure();
    }
  }
  return success();
}

} // namespace

LogicalResult threadHostTransferCompletion(ModuleOp module,
                                           HostTransferCompletionStats *stats) {
  SymbolTableCollection symbols;
  CompletionThreader threader(module, symbols, stats);
  return threader.run(module);
}

LogicalResult consolidateLoopCarriedFences(Operation *root) {
  WalkResult result = root->walk([](Operation *op) {
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      Block &body = *forOp.getBody();
      return failed(consolidateCarriedFences(op, body.getTerminator(), body))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
      Block &before = whileOp.getBefore().front();
      Block &after = whileOp.getAfter().front();
      return failed(consolidateCarriedFences(op, before.getTerminator(),
                                             before)) ||
                     failed(consolidateCarriedFences(op, after.getTerminator(),
                                                     after))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

void populateStableHloHostTransferConversionPatterns(
    MLIRContext *context, TypeConverter &typeConverter,
    RewritePatternSet *patterns) {
  patterns->add<HostRecvOpConversion, HostSendOpConversion, InfeedOpConversion,
                OutfeedOpConversion>(typeConverter, context);
}

} // namespace mlir::iree_compiler::stablehlo
