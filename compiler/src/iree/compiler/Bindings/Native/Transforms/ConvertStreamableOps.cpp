// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Bindings/Native/Transforms/Passes.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Util/Conversion/FuncToUtil/Patterns.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::iree_compiler::IREE::ABI {

#define GEN_PASS_DEF_CONVERTSTREAMABLEOPSPASS
#include "iree/compiler/Bindings/Native/Transforms/Passes.h.inc"

static constexpr int64_t kUnspecifiedDim = -1;
static constexpr int64_t kTiedDim = -2;

struct StreamableFunc {
  // Converted func op.
  IREE::Flow::FuncOp funcOp;
  // Parsed tied operand indices.
  SmallVector<int64_t> tiedOperands;
  // Total number of dynamic result dims required.
  int requiredResultDims = 0;
  // Optional custom shape calculation function.
  SymbolRefAttr resultDimsFunc;
  // For each result specifies which call arguments the dynamic dimensions are
  // sourced from. For example, if a result with tensor<?xf32> takes its dim[0]
  // from call arg 2. Only valid if there's no shape calculation function.
  // May contain values of kTiedDim if the dimension matches the equivalent
  // rank dimension of a tied operand.
  SmallVector<SmallVector<int64_t>> resultDimArgs;
};

struct LiftedResultDimsHelpers {
  DenseMap<Operation *, FlatSymbolRefAttr> targetRefs;
};

static LogicalResult
verifyResultDimsFunc(FunctionType functionType, int requiredResultDims,
                     mlir::FunctionOpInterface calculateFuncOp);

static int64_t getRequiredResultDims(FunctionType functionType) {
  int64_t count = 0;
  for (Type resultType : functionType.getResults()) {
    if (auto shapedType = dyn_cast<ShapedType>(resultType)) {
      count += shapedType.getNumDynamicDims();
    }
  }
  return count;
}

static LogicalResult
collectResultDimsHelperClosure(Operation *functionOp, Operation *rootFunctionOp,
                               SymbolTableCollection &symbolTables,
                               DenseSet<Operation *> &closure,
                               SmallVectorImpl<Operation *> &functions) {
  struct Frame {
    Operation *functionOp;
    SmallVector<SymbolTable::SymbolUse> uses;
    size_t nextUse = 0;
  };
  SmallVector<Frame> stack;
  auto enterHelper = [&](Operation *candidate) -> LogicalResult {
    auto function = dyn_cast<FunctionOpInterface>(candidate);
    auto symbol = dyn_cast<SymbolOpInterface>(candidate);
    // Admission precedes membership: a previous root may be an invalid
    // dependency of this root even though its body was already collected.
    if (!function || function.isExternal() || !symbol ||
        (candidate != rootFunctionOp &&
         symbol.getVisibility() != SymbolTable::Visibility::Private)) {
      return candidate->emitError(
          "result-dimension helper closure requires private defined functions");
    }
    if (!closure.insert(candidate).second) {
      return success();
    }
    functions.push_back(candidate);
    auto uses = SymbolTable::getSymbolUses(&candidate->getRegion(0));
    if (!uses) {
      return candidate->emitError(
          "cannot safely inspect result-dimension helper symbol uses");
    }
    // Own each frame's sequence. Neither temporary ranges nor stack growth
    // can invalidate an outstanding symbol-use iterator.
    stack.push_back({candidate, llvm::to_vector(*uses), 0});
    return success();
  };
  if (failed(enterHelper(functionOp))) {
    return failure();
  }
  while (!stack.empty()) {
    Frame &frame = stack.back();
    if (frame.nextUse == frame.uses.size()) {
      stack.pop_back();
      continue;
    }
    auto use = frame.uses[frame.nextUse++];
    auto callOp = dyn_cast<CallOpInterface>(use.getUser());
    auto callable = callOp
                        ? dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee())
                        : SymbolRefAttr{};
    if (!callable || callable != use.getSymbolRef()) {
      return use.getUser()->emitError(
          "result-dimension helper closure contains a non-call symbol use");
    }
    Operation *callee =
        symbolTables.lookupNearestSymbolFrom(use.getUser(), use.getSymbolRef());
    if (!callee) {
      return use.getUser()->emitError(
          "cannot resolve a result-dimension helper dependency");
    }
    if (failed(enterHelper(callee))) {
      return failure();
    }
  }
  return success();
}

static LogicalResult planAndLiftNestedResultDimsHelpers(
    ModuleOp moduleOp, ArrayRef<IREE::Util::FuncOp> streamableFuncs,
    SymbolTable &symbolTable, LiftedResultDimsHelpers &liftedHelpers) {
  SymbolTableCollection symbolTables;
  DenseSet<Operation *> closure;
  SmallVector<Operation *> closureFunctions;
  DenseMap<Operation *, Operation *> targetHelpers;

  // Resolve and validate every helper before inserting clones or converting
  // any streamable declarations.
  for (auto funcOp : streamableFuncs) {
    auto helperRef =
        funcOp->getAttrOfType<SymbolRefAttr>("iree.abi.result_dims");
    if (!helperRef || helperRef.getNestedReferences().empty()) {
      continue;
    }
    auto helper = symbolTables.lookupNearestSymbolFrom<FunctionOpInterface>(
        funcOp, helperRef);
    if (!helper) {
      return funcOp.emitOpError()
             << "cannot find the referenced result shape calculation function "
             << helperRef;
    }
    auto helperSymbol = dyn_cast<SymbolOpInterface>(helper.getOperation());
    if (!helperSymbol ||
        helperSymbol.getVisibility() != SymbolTable::Visibility::Nested) {
      return funcOp.emitOpError()
             << "cross-scope result-dimension helpers must use nested "
                "visibility: "
             << helperRef;
    }
    if (failed(verifyResultDimsFunc(
            funcOp.getFunctionType(),
            getRequiredResultDims(funcOp.getFunctionType()), helper))) {
      return failure();
    }
    targetHelpers[funcOp.getOperation()] = helper.getOperation();
    if (failed(collectResultDimsHelperClosure(
            helper.getOperation(), helper.getOperation(), symbolTables, closure,
            closureFunctions))) {
      return failure();
    }
  }

  // Reserve names for the full dependency closure before cloning so recursive
  // calls can be remapped without depending on insertion order.
  llvm::StringSet<> reservedNames;
  for (Operation *functionOp : closureFunctions) {
    StringRef baseName = SymbolTable::getSymbolName(functionOp).getValue();
    std::string name;
    unsigned suffix = 0;
    do {
      name = (Twine("__iree_result_dims_") + baseName + "_" + Twine(suffix++))
                 .str();
    } while (symbolTable.lookup(name) || reservedNames.contains(name));
    FlatSymbolRefAttr flatName =
        FlatSymbolRefAttr::get(moduleOp.getContext(), name);
    reservedNames.insert(name);
    liftedHelpers.targetRefs[functionOp] = flatName;
  }

  OwningOpRef<ModuleOp> conversionModule = ModuleOp::create(moduleOp.getLoc());
  SymbolTable conversionSymbolTable(*conversionModule);
  for (Operation *functionOp : closureFunctions) {
    auto clone = functionOp->clone();
    FlatSymbolRefAttr name = liftedHelpers.targetRefs.lookup(functionOp);
    SymbolTable::setSymbolName(clone, name.getValue());
    SymbolTable::setSymbolVisibility(clone, SymbolTable::Visibility::Private);
    conversionSymbolTable.insert(clone);

    SmallVector<CallOpInterface> originalCalls;
    SmallVector<CallOpInterface> clonedCalls;
    functionOp->walk(
        [&](CallOpInterface callOp) { originalCalls.push_back(callOp); });
    clone->walk([&](CallOpInterface callOp) { clonedCalls.push_back(callOp); });
    assert(originalCalls.size() == clonedCalls.size() &&
           "cloning a function must preserve its calls");
    for (auto [originalCall, clonedCall] :
         llvm::zip_equal(originalCalls, clonedCalls)) {
      auto originalCalleeRef =
          dyn_cast<SymbolRefAttr>(originalCall.getCallableForCallee());
      Operation *originalCallee =
          originalCalleeRef
              ? symbolTables.lookupNearestSymbolFrom(
                    originalCall.getOperation(), originalCalleeRef)
              : nullptr;
      auto liftedCallee = liftedHelpers.targetRefs.find(originalCallee);
      if (liftedCallee != liftedHelpers.targetRefs.end()) {
        clonedCall.setCalleeFromCallable(liftedCallee->second);
      }
    }
  }

  // The nested helper closure is lifted out of its input module. Convert the
  // clones in isolation so Native calls can target Util functions without
  // changing the original helpers or partially mutating the host module.
  ConversionTarget conversionTarget(*moduleOp.getContext());
  conversionTarget.addLegalDialect<IREE::Util::UtilDialect>();
  TypeConverter typeConverter;
  typeConverter.addConversion([](Type type) { return type; });
  conversionTarget.markUnknownOpDynamicallyLegal(
      [&](Operation *op) { return typeConverter.isLegal(op); });
  RewritePatternSet patterns(moduleOp.getContext());
  populateFuncToUtilPatterns(moduleOp.getContext(), conversionTarget,
                             typeConverter, patterns, *conversionModule);
  if (failed(applyPartialConversion(*conversionModule, conversionTarget,
                                    std::move(patterns)))) {
    return moduleOp.emitError(
        "failed to convert lifted result-dimension helper closure");
  }
  if (failed(verify(*conversionModule))) {
    return moduleOp.emitError(
        "converted result-dimension helper closure is invalid");
  }

  for (Operation &op : conversionModule->getBody()->getOperations()) {
    auto symbol = dyn_cast<SymbolOpInterface>(&op);
    if (!symbol) {
      return op.emitError("converted result-dimension helper is not a symbol");
    }
    symbolTable.insert(op.clone());
  }

  for (auto [targetOp, helperOp] : targetHelpers) {
    liftedHelpers.targetRefs[targetOp] =
        liftedHelpers.targetRefs.lookup(helperOp);
  }
  return success();
}

// Verifies that a result-dimension helper takes the import operands and returns
// exactly its dynamic dimensions as index values.
static LogicalResult
verifyResultDimsFunc(FunctionType functionType, int requiredResultDims,
                     mlir::FunctionOpInterface calculateFuncOp) {
  // Check arguments match the function exactly.
  if (functionType.getNumInputs() != calculateFuncOp.getNumArguments()) {
    return calculateFuncOp.emitOpError()
           << "must match the signature of the function using it exactly; "
              "argument count mismatch";
  }
  for (auto [callerType, calleeType] : llvm::zip_equal(
           functionType.getInputs(), calculateFuncOp.getArgumentTypes())) {
    if (callerType != calleeType) {
      return calculateFuncOp.emitOpError()
             << "must match the signature of the function using it exactly; "
                "argument type mismatch (expected "
             << callerType << ", have " << calleeType << ")";
    }
  }

  // We only need dynamic dimensions.
  if (calculateFuncOp.getNumResults() != requiredResultDims) {
    return calculateFuncOp.emitOpError()
           << "must return the exact number of dynamic tensor dimensions as "
              "the function using it (expected "
           << requiredResultDims << ", have " << calculateFuncOp.getNumResults()
           << ")";
  }
  if (!llvm::all_of(calculateFuncOp.getResultTypes(),
                    [](Type type) { return type.isIndex(); })) {
    return calculateFuncOp.emitOpError()
           << "must return only index types matching the dynamic tensor "
              "dimensions";
  }

  return success();
}

// Checks streamable and result-shape metadata before declarations or helper
// clones change.
static LogicalResult
verifyStreamableFunctionMetadata(IREE::Util::FuncOp function) {
  if (!function->getAttrOfType<UnitAttr>("iree.abi.streamable")) {
    return function.emitOpError("iree.abi.streamable must be a unit attribute");
  }
  if (Attribute helper = function->getAttr("iree.abi.result_dims");
      helper && !isa<SymbolRefAttr>(helper)) {
    return function.emitOpError(
        "iree.abi.result_dims must be a symbol reference");
  }
  for (auto [resultIndex, resultType] :
       llvm::enumerate(function.getResultTypes())) {
    auto shaped = dyn_cast<ShapedType>(resultType);
    if (shaped && !shaped.hasRank()) {
      return function.emitOpError("streamable results must have ranked shapes");
    }
    Attribute attribute = function.getResultAttr(resultIndex, "iree.abi.dims");
    if (!attribute) {
      continue;
    }
    auto indices = dyn_cast<ArrayAttr>(attribute);
    if (!indices || !shaped || indices.size() != shaped.getNumDynamicDims()) {
      return function.emitOpError("iree.abi.dims must supply one argument "
                                  "index per dynamic result dimension");
    }
    for (Attribute value : indices) {
      auto index = dyn_cast<IntegerAttr>(value);
      if (!index || !index.getValue().isSignedIntN(64)) {
        return function.emitOpError(
            "iree.abi.dims must contain valid argument indices");
      }
      int64_t argument = index.getInt();
      if (argument < 0 || argument >= function.getNumArguments() ||
          !function.getArgumentTypes()[argument].isIndex()) {
        return function.emitOpError(
            "iree.abi.dims must reference index arguments");
      }
    }
  }
  return success();
}

// Converts an external util.func with iree.abi.streamable into a flow.func.
// Calls are converted after all declarations have been validated and replaced.
static std::optional<StreamableFunc>
convertStreamableFunc(mlir::ModuleOp moduleOp, IREE::Util::FuncOp funcOp,
                      SymbolTable &symbolTable,
                      SymbolRefAttr liftedResultDimsFunc = {}) {
  OpBuilder moduleBuilder(funcOp);
  auto functionType = funcOp.getFunctionType();

  StreamableFunc streamableFunc;

  // Because streamable ops are asynchronous they must be able to declare their
  // result shapes before they execute so memory can be allocated.
  streamableFunc.requiredResultDims = getRequiredResultDims(functionType);

  // Check to see if there's a custom result shape calculation function. This
  // will override any of the logic we try to do for dimension setting.
  streamableFunc.resultDimsFunc =
      liftedResultDimsFunc
          ? liftedResultDimsFunc
          : funcOp->getAttrOfType<SymbolRefAttr>("iree.abi.result_dims");
  if (streamableFunc.resultDimsFunc) {
    auto calculateFuncOp =
        symbolTable.lookupNearestSymbolFrom<mlir::FunctionOpInterface>(
            funcOp, streamableFunc.resultDimsFunc);
    if (!calculateFuncOp) {
      funcOp.emitOpError()
          << "cannot find the referenced result shape calculation function "
          << streamableFunc.resultDimsFunc;
      return std::nullopt;
    }
    if (failed(verifyResultDimsFunc(functionType,
                                    streamableFunc.requiredResultDims,
                                    calculateFuncOp))) {
      return std::nullopt;
    }
  }

  // Exclude the attrs used by this pass but leave the rest. Later stages of
  // lowering may have some of their own they need to pass-through.
  SmallVector<NamedAttribute> funcAttrs;
  for (auto attr : funcOp->getDialectAttrs()) {
    if (attr.getName() == "iree.abi.streamable" ||
        attr.getName() == "iree.abi.result_dims") {
      continue;
    }
    funcAttrs.push_back(attr);
  }

  SmallVector<DictionaryAttr> funcArgAttrs;
  for (auto [i, argType] : llvm::enumerate(functionType.getInputs())) {
    // No arg attrs today, just pass-through. Note that we have to handle null.
    if (auto oldArgAttrs = funcOp.getArgAttrDict(i)) {
      funcArgAttrs.push_back(oldArgAttrs);
    } else {
      funcArgAttrs.push_back(moduleBuilder.getDictionaryAttr({}));
    }
  }

  bool anyTiedOperands = false;
  streamableFunc.tiedOperands.resize(functionType.getNumResults(),
                                     IREE::Util::TiedOpInterface::kUntiedIndex);
  if (auto tiedOperandsAttr = funcOp.getTiedOperandsAttr()) {
    for (auto [resultIndex, tiedAttr] : llvm::enumerate(
             funcOp.getTiedOperandsAttr().getAsRange<IntegerAttr>())) {
      if (tiedAttr.getInt() != IREE::Util::TiedOpInterface::kUntiedIndex) {
        streamableFunc.tiedOperands[resultIndex] = tiedAttr.getInt();
        anyTiedOperands = true;
      }
    }
  }
  SmallVector<DictionaryAttr> funcResAttrs;
  for (auto [i, resultType] : llvm::enumerate(functionType.getResults())) {
    // Tensor results need to have their dynamic dimensions specified.
    // If the result is tied we can default to using the operand dims and
    // otherwise require the user to specify where the dims are. This could get
    // arbitrarily complex (up to and including calling a function to compute
    // dims).
    SmallVector<int64_t> dynamicDimArgs;
    auto shapedType = dyn_cast<ShapedType>(resultType);
    if (shapedType) {
      // Initialize dynamic dim args - we'll verify that they all get covered.
      dynamicDimArgs.resize(shapedType.getNumDynamicDims(), kUnspecifiedDim);
      // First check if the result is tied to an argument.
      // We can use this to source the initial set of dynamic dimensions.
      int64_t tiedIndex = streamableFunc.tiedOperands[i];
      if (!streamableFunc.resultDimsFunc &&
          tiedIndex != IREE::Util::TiedOpInterface::kUntiedIndex &&
          tiedIndex >= 0 &&
          tiedIndex < static_cast<int64_t>(functionType.getNumInputs()) &&
          shapedType ==
              functionType.getInput(static_cast<unsigned>(tiedIndex))) {
        // Tied types match and we can infer the shape from that. This may
        // have false positives (e.g. in the case of ?x? that gets transposed)
        // but in the more common case of read/write in-place operations this
        // makes this much easier.
        dynamicDimArgs.assign(shapedType.getNumDynamicDims(), kTiedDim);
      }
    }

    SmallVector<NamedAttribute> newResAttrs;
    if (auto oldResAttrs = funcOp.getResultAttrDict(i)) {
      // If the user has manually specified the dimensions then override the
      // tied dims (if they were set at all).
      if (auto dimsAttr = oldResAttrs.getAs<ArrayAttr>("iree.abi.dims")) {
        if (streamableFunc.resultDimsFunc) {
          funcOp.emitOpError()
              << "cannot have both an explicit result shape "
                 "calculation function and arg dims reference (on result "
              << i << ")";
          return std::nullopt;
        }
        if (dimsAttr.size() != shapedType.getNumDynamicDims()) {
          funcOp.emitOpError()
              << "result " << i
              << " dynamic dimension mismatch; attribute specifies "
              << dimsAttr.size() << " dimensions but tensor has "
              << shapedType.getNumDynamicDims() << " dynamic dimensions";
          return std::nullopt;
        }
        for (auto [j, value] :
             llvm::enumerate(dimsAttr.getAsValueRange<IntegerAttr>())) {
          dynamicDimArgs[j] = value.getSExtValue();
        }
      }

      // Pass-through all other attrs we don't care about.
      for (auto resAttr : oldResAttrs) {
        if (resAttr.getName() == "iree.abi.dims") {
          continue;
        }
        newResAttrs.push_back(resAttr);
      }
    }
    funcResAttrs.push_back(moduleBuilder.getDictionaryAttr(newResAttrs));

    // Ensure all result dims are set or we have a calculation function that can
    // set them.
    if (!streamableFunc.resultDimsFunc) {
      for (auto dim : dynamicDimArgs) {
        if (dim == kUnspecifiedDim) {
          funcOp.emitOpError()
              << "missing dynamic dimensions on result " << i
              << "; must provide via iree.abi.dims, a matching typed tied "
                 "operand, or with a custom result shape calculation function";
          return std::nullopt;
        }
      }
    }
    streamableFunc.resultDimArgs.push_back(std::move(dynamicDimArgs));
  }

  // Create the new streamable flow.func op at the same place as the original.
  auto tiedOperandsAttr =
      anyTiedOperands
          ? moduleBuilder.getIndexArrayAttr(streamableFunc.tiedOperands)
          : ArrayAttr{};
  streamableFunc.funcOp = IREE::Flow::FuncOp::create(
      moduleBuilder, funcOp.getLoc(), funcOp.getName(), functionType,
      tiedOperandsAttr, funcAttrs, funcArgAttrs, funcResAttrs);

  // Swap out the symbol in the symbol table.
  symbolTable.erase(funcOp);
  symbolTable.insert(streamableFunc.funcOp);

  return streamableFunc;
}

static LogicalResult convertStreamableCall(StreamableFunc &streamableFunc,
                                           IREE::Util::CallOp callOp) {
  OpBuilder builder(callOp);

  // Capture all argument dynamic dimensions.
  SmallVector<Value> argDims;
  for (auto arg : callOp.getOperands()) {
    if (isa<ShapedType>(arg.getType())) {
      llvm::append_range(argDims, IREE::Util::buildDynamicDimsForValue(
                                      callOp.getLoc(), arg, builder));
    }
  }

  // Capture all result dynamic dimensions.
  SmallVector<Value> resultDims;
  if (streamableFunc.resultDimsFunc) {
    // Call the custom shape calculation function, if specified.
    // It should return the required number of dynamic dimensions.
    SmallVector<Type> resultDimTypes(streamableFunc.requiredResultDims,
                                     builder.getIndexType());
    auto calculateCallOp = IREE::Util::CallOp::create(
        builder, callOp.getLoc(), resultDimTypes,
        streamableFunc.resultDimsFunc.getLeafReference().getValue(),
        callOp.getOperands(), /*tied_operands=*/ArrayAttr{},
        /*arg_attrs=*/ArrayAttr{}, /*res_attrs=*/ArrayAttr{});
    llvm::append_range(resultDims, calculateCallOp.getResults());
  } else {
    // Get the shape dimensions from existing call arguments or tied operands.
    for (auto [i, resultType] : llvm::enumerate(callOp.getResultTypes())) {
      if (auto shapedType = dyn_cast<ShapedType>(resultType)) {
        const auto &resultDimArgs = streamableFunc.resultDimArgs[i];
        if (resultDimArgs.empty()) {
          continue;
        }
        if (resultDimArgs.front() == kTiedDim) {
          // Source from a tied operand. Types must match exactly.
          assert(streamableFunc.tiedOperands[i] !=
                     IREE::Util::TiedOpInterface::kUntiedIndex &&
                 "tied dims must be from tied operands");
          auto sourceArg = callOp.getOperand(streamableFunc.tiedOperands[i]);
          assert(sourceArg.getType() == resultType &&
                 "only valid to infer result shapes from identically typed "
                 "tied operands");
          llvm::append_range(resultDims,
                             IREE::Util::buildDynamicDimsForValue(
                                 callOp.getLoc(), sourceArg, builder));
        } else {
          // Source from call arguments.
          for (int64_t j : resultDimArgs) {
            resultDims.push_back(callOp.getOperand(j));
          }
        }
      }
    }
  }

  // Replace the original func.call with the new flow.call.
  auto streamableCallOp = IREE::Flow::CallOp::create(
      builder, callOp.getLoc(), callOp.getCalleeAttr(), callOp.getResultTypes(),
      resultDims, callOp.getOperands(), argDims,
      streamableFunc.funcOp.getTiedOperandsAttr());
  // Slot metadata belongs to the native payload call, whose argument/result
  // slots are unchanged. The shape helper returns index dimensions instead.
  streamableCallOp.setArgAttrsAttr(callOp.getArgAttrsAttr());
  streamableCallOp.setResAttrsAttr(callOp.getResAttrsAttr());
  streamableCallOp->setDialectAttrs(callOp->getDialectAttrs());
  callOp.replaceAllUsesWith(streamableCallOp.getResults());
  callOp.erase();

  return success();
}

static LogicalResult
convertStreamableCalls(mlir::ModuleOp moduleOp,
                       DenseMap<StringRef, StreamableFunc> &streamableFuncs) {
  auto walkResult = moduleOp.walk([&](IREE::Util::CallOp callOp) {
    auto it = streamableFuncs.find(callOp.getCallee());
    if (it != streamableFuncs.end()) {
      if (failed(convertStreamableCall(it->second, callOp))) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return walkResult.wasInterrupted() ? failure() : success();
}

class ConvertStreamableOpsPass final
    : public impl::ConvertStreamableOpsPassBase<ConvertStreamableOpsPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();

    // Gather functions that need wrapping.
    SmallVector<IREE::Util::FuncOp> originalFuncOps;
    for (auto funcOp : moduleOp.getOps<IREE::Util::FuncOp>()) {
      // Ignore functions already marked as having their ABI goo handled.
      if (funcOp->hasAttr("iree.abi.streamable")) {
        if (!funcOp.isExternal()) {
          funcOp.emitOpError()
              << "only external streamable calls are supported today";
          return signalPassFailure();
        }
        if (failed(verifyStreamableFunctionMetadata(funcOp))) {
          return signalPassFailure();
        }
        originalFuncOps.push_back(funcOp);
      }
    }

    SymbolTable symbolTable(moduleOp);
    LiftedResultDimsHelpers liftedHelpers;
    if (failed(planAndLiftNestedResultDimsHelpers(
            moduleOp, originalFuncOps, symbolTable, liftedHelpers))) {
      return signalPassFailure();
    }

    DenseMap<StringRef, StreamableFunc> streamableFuncs;

    // Convert all function declarations identified as streamable.
    for (auto originalFuncOp : originalFuncOps) {
      auto streamableFuncOr = convertStreamableFunc(
          moduleOp, originalFuncOp, symbolTable,
          liftedHelpers.targetRefs.lookup(originalFuncOp.getOperation()));
      if (!streamableFuncOr.has_value()) {
        return signalPassFailure();
      }
      auto streamableFunc = std::move(streamableFuncOr).value();
      streamableFuncs[streamableFunc.funcOp.getName()] =
          std::move(streamableFunc);
    }

    // Convert all calls to those streamable func ops.
    if (failed(convertStreamableCalls(moduleOp, streamableFuncs))) {
      return signalPassFailure();
    }
  }
};

} // namespace mlir::iree_compiler::IREE::ABI
