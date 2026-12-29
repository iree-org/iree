// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Encoding/IR/EncodingDialect.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Stream/IR/StreamInterfaces.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamTypes.h"
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h"
#include "iree/compiler/Dialect/Stream/Transforms/Utils.h"
#include "iree/compiler/Dialect/Util/Analysis/Explorer.h"
#include "iree/compiler/Dialect/Util/Analysis/GlobalTable.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::Stream {

#define DEBUG_TYPE "iree-stream-unify-encoding-for-globals"

#define GEN_PASS_DEF_UNIFYENCODINGFORGLOBALSPASS
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Analysis.
//===----------------------------------------------------------------------===//

// Information about an encoded global and its relationship to its source.
struct EncodedGlobalInfo {
  // The destination global for the final encoded data.
  IREE::Util::GlobalOpInterface encodedGlobal;
  Attribute encodingAttr;
  IREE::Stream::TensorSizeOfOp sizeofOp;
  IREE::Stream::TensorEncodeOp encodeOp;
};

// Result of tracing from an encode op's source back to its origin.
struct SourceTraceResult {
  // The source global, if found (may be null if the source is from
  // parameterAttr). If there are multiple source globals chain, it is the
  // topmost one.
  IREE::Util::GlobalOpInterface sourceGlobal;
  // The named parameter attribute, if the source is a TensorConstantOp with
  // a NamedParameterAttr value.
  IREE::Stream::NamedParameterAttr parameterAttr;

  // Returns true if we found a valid source (either global or parameter).
  explicit operator bool() const { return sourceGlobal || parameterAttr; }

  // Returns a unique key identifying this source. Prioritizes the parameter
  // over the global name since parameters represent the actual data identity.
  std::string getSourceKey() {
    if (parameterAttr) {
      // The whole attribute, as shards of one parameter share its scope and key
      // and differ only in the offset and length of their config.
      std::string key;
      llvm::raw_string_ostream(key) << parameterAttr;
      return key;
    }
    if (sourceGlobal) {
      return sourceGlobal.getGlobalName().str();
    }
    return {};
  }
};

// Information about a source and all its encoded versions.
struct SourceGlobalInfo {
  SourceTraceResult source;
  SmallVector<EncodedGlobalInfo> encodedVersions;
};

// Returns the global store op that uses the given value, traversing through
// passthrough ops like clone. Returns nullptr if not found or multiple users.
static IREE::Util::GlobalStoreOpInterface findStoreOp(Value value) {
  if (!llvm::hasSingleElement(value.getUsers())) {
    return nullptr;
  }
  Operation *user = *value.getUsers().begin();
  if (auto store = dyn_cast<IREE::Util::GlobalStoreOpInterface>(user)) {
    return store;
  }
  if (auto cloneOp = dyn_cast<IREE::Stream::AsyncCloneOp>(user)) {
    return findStoreOp(cloneOp.getResult());
  }
  return nullptr;
}

// Analyzes a module to find immutable globals that have multiple encoded
// versions, and computes unified encodings for them using the layout resolver
// from the dialect interface. Use run() to perform analysis, then query results
// with getSourcesWithMultipleEncodings(), getSourceInfo(), or
// getUnifiedEncoding().
class GlobalEncodingAnalyzer {
public:
  explicit GlobalEncodingAnalyzer(ModuleOp moduleOp)
      : moduleOp(moduleOp), symbolTable(moduleOp), globalTable(moduleOp) {}

  // Runs the full analysis: sets up resolver, collects encodings, and computes
  // unified encodings.
  LogicalResult run();

  // Returns all source keys that have multiple distinct encodings.
  SmallVector<StringRef> getSourcesWithMultipleEncodings() const {
    SmallVector<StringRef> result;
    for (const auto &[name, info] : sourceGlobals) {
      llvm::SmallDenseSet<Attribute, 4> uniqueEncodings;
      for (const EncodedGlobalInfo &encoded : info.encodedVersions) {
        uniqueEncodings.insert(encoded.encodingAttr);
      }
      if (uniqueEncodings.size() > 1) {
        result.push_back(name);
      }
    }
    return result;
  }

  // Returns the SourceGlobalInfo for the given source key. There is a copy in
  // the call, so it is not a cheap call.
  SourceGlobalInfo getSourceInfo(StringRef key) {
    return sourceGlobals.at(key);
  }

  // Returns the unified encoding for the given source key, or nullptr if its
  // encodings are kept as they are.
  Attribute getUnifiedEncoding(StringRef key) const {
    return unifiedEncodings.lookup(key);
  }

private:
  // Sets up the layout resolver from dialect interfaces.
  LogicalResult setupLayoutResolver();

  // Walks all initializers to find encoding patterns and populates
  // sourceGlobals map. Looks for patterns like:
  //   %source = util.global.load @source_global
  //   %encoded = stream.tensor.encode %source ...
  //   util.global.store %encoded, @encoded_global
  // Only considers immutable source and encoded globals.
  LogicalResult collectGlobalEncodings();

  // Computes unified encodings for all source globals with multiple encodings.
  LogicalResult computeUnifiedEncodings();

  // Traces from encode op's source operand back to its source.
  // Returns an empty SourceTraceResult if tracing fails or source is mutable.
  SourceTraceResult traceToSource(Value value);

  // Returns true if the type has a recognized encoding attribute.
  bool hasRecognizedEncoding(Type type) const;

  ModuleOp moduleOp;
  SymbolTable symbolTable;
  IREE::Util::GlobalTable globalTable;

  // Layout resolver function from dialect interface.
  IREE::Stream::ResolveLayoutAttrFn resolveLayoutAttr;

  // Maps source key to its info. Populated by run(). The key is generated from
  // either the NamedParameterAttr (prioritized) or the global name.
  llvm::StringMap<SourceGlobalInfo> sourceGlobals;

  // Maps source global name to its unified encoding. Populated by run().
  llvm::StringMap<Attribute> unifiedEncodings;
};

LogicalResult GlobalEncodingAnalyzer::run() {
  LDBG() << "=== GlobalEncodingAnalyzer::run() ===";
  if (failed(setupLayoutResolver())) {
    return failure();
  }
  globalTable.rebuild();
  if (failed(collectGlobalEncodings())) {
    return failure();
  }
  LDBG_OS([&](llvm::raw_ostream &os) {
    os << "Analysis complete:\n";
    os << "  Source globals: " << sourceGlobals.size() << "\n";
    for (const auto &[name, info] : sourceGlobals) {
      os << "    " << name << ": " << info.encodedVersions.size()
         << " encoded versions\n";
    }
  });

  if (failed(computeUnifiedEncodings())) {
    return failure();
  }

  return success();
}

LogicalResult GlobalEncodingAnalyzer::setupLayoutResolver() {
  auto usedDialects = gatherUsedDialectInterfaces<
      IREE::Stream::AffinityAnalysisDialectInterface>(moduleOp);
  if (usedDialects.size() != 1) {
    LDBG() << "Expected only one dialect implementing "
              "AffinityAnalysisDialectInterface";
    return failure();
  }
  resolveLayoutAttr = usedDialects[0]->makeLayoutAttrResolver(moduleOp);
  return success();
}

LogicalResult GlobalEncodingAnalyzer::computeUnifiedEncodings() {
  SmallVector<StringRef> candidates = getSourcesWithMultipleEncodings();
  if (candidates.empty()) {
    LDBG() << "No source globals with multiple encodings found.";
    return success();
  }

  // Build queries for layout resolution.
  SmallVector<IREE::Stream::AffinityAndOpPair> queries;
  for (StringRef sourceName : candidates) {
    SourceGlobalInfo sourceInfo = getSourceInfo(sourceName);
    for (EncodedGlobalInfo &encodedInfo : sourceInfo.encodedVersions) {
      queries.push_back(
          {encodedInfo.encodeOp.getAffinityAttr(), encodedInfo.encodedGlobal});
    }
  }

  // Resolve layout attributes for all queries.
  llvm::DenseMap<IREE::Stream::AffinityAndOpPair, SetVector<Attribute>>
      cachedLayoutAttrs;
  if (failed(resolveLayoutAttr(queries, cachedLayoutAttrs))) {
    LDBG() << "Failed to resolve layouts for a query";
    return failure();
  }

  // Compute unified encoding for each source global.
  MLIRContext *ctx = moduleOp.getContext();
  for (StringRef sourceName : candidates) {
    SetVector<Attribute> layoutResolvers;
    SmallVector<Attribute> encodingAttrVersions;
    SourceGlobalInfo sourceInfo = getSourceInfo(sourceName);
    for (EncodedGlobalInfo &encodedInfo : sourceInfo.encodedVersions) {
      const SetVector<Attribute> &resolvers =
          cachedLayoutAttrs[IREE::Stream::AffinityAndOpPair(
              encodedInfo.encodeOp.getAffinityAttr(),
              encodedInfo.encodedGlobal)];
      layoutResolvers.insert(resolvers.begin(), resolvers.end());
      encodingAttrVersions.push_back(encodedInfo.encodingAttr);
    }

    // Policy: without a single layout resolver there is nothing to ask, so all
    // uses fall back to the identity encoding and share one copy. A resolver
    // that declines to unify keeps each use's encoding and copy, see below.
    // TODO: It is not clear which encoding to pick when there are multiple
    // layout resolvers. A minor improvement can be checking if all the
    // resolvers return the identical unified encoding and use that.
    if (layoutResolvers.size() != 1) {
      unifiedEncodings[sourceName] = IREE::Encoding::IdentityAttr::get(ctx);
      continue;
    }

    // Invalid layout resolver, use identity encoding.
    IREE::Encoding::LayoutResolverAttr layoutResolver =
        dyn_cast<IREE::Encoding::LayoutResolverAttr>(layoutResolvers[0]);
    if (!layoutResolver) {
      unifiedEncodings[sourceName] = IREE::Encoding::IdentityAttr::get(ctx);
      continue;
    }

    LDBG() << "Use encoding resolver " << layoutResolver
           << " to unify encodings for source global: " << sourceName;
    // A resolver that cannot unify keeps every use's own encoding: falling back
    // to the identity encoding would give up data tiling for all of them.
    if (Attribute unifiedEncoding =
            layoutResolver.getUnifiedEncoding(encodingAttrVersions)) {
      unifiedEncodings[sourceName] = unifiedEncoding;
    } else {
      LDBG() << "  Skipping: resolver keeps the encodings of " << sourceName;
    }
  }

  return success();
}

bool GlobalEncodingAnalyzer::hasRecognizedEncoding(Type type) const {
  auto rankedTensorType = dyn_cast<RankedTensorType>(type);
  if (!rankedTensorType) {
    return false;
  }
  auto encoding = rankedTensorType.getEncoding();
  if (!encoding) {
    return false;
  }
  return isa<IREE::Encoding::SerializableAttr>(encoding);
}

LogicalResult GlobalEncodingAnalyzer::collectGlobalEncodings() {
  LDBG() << "--- collectGlobalEncodings ---";
  // Walk all initializers to find encoding patterns:
  //   %source = util.global.load @source_global (or stream.tensor.constant)
  //   %encoded = stream.tensor.encode %source ...
  //   util.global.store %encoded, @encoded_global
  for (auto initOp : moduleOp.getOps<IREE::Util::InitializerOp>()) {
    initOp.walk([&](IREE::Stream::TensorEncodeOp encodeOp) {
      LDBG() << "  Found TensorEncodeOp: " << encodeOp;
      Type resultType = encodeOp.getResultEncoding();
      if (!hasRecognizedEncoding(resultType)) {
        LDBG() << "    Skipping: no recognized encoding";
        return;
      }

      auto storeOp = findStoreOp(encodeOp.getResult());
      if (!storeOp) {
        LDBG() << "    Skipping: no store found";
        return;
      }
      StringRef encodedGlobalName = storeOp.getGlobalName();
      auto encodedGlobalOp =
          symbolTable.lookup<IREE::Util::GlobalOpInterface>(encodedGlobalName);
      if (!encodedGlobalOp) {
        LDBG() << "    Skipping: encoded global not found";
        return;
      }
      if (encodedGlobalOp.isGlobalMutable()) {
        LDBG() << "    Skipping: mutable encoded global";
        return;
      }
      SourceTraceResult traceResult = traceToSource(encodeOp.getSource());
      if (!traceResult) {
        LDBG() << "    Skipping: failed to trace to source";
        return;
      }

      std::string sourceKey = traceResult.getSourceKey();
      LDBG() << "    Source: " << sourceKey;

      EncodedGlobalInfo encodedInfo;
      encodedInfo.encodedGlobal = encodedGlobalOp;
      encodedInfo.encodeOp = encodeOp;
      encodedInfo.encodingAttr =
          cast<RankedTensorType>(resultType).getEncoding();
      encodedInfo.sizeofOp = encodeOp.getResultSize()
                                 .getDefiningOp<IREE::Stream::TensorSizeOfOp>();
      if (!encodedInfo.sizeofOp) {
        LDBG() << "    Skipping: no sizeof op found for result size, can't "
                  "update corresponding size computations later";
        return;
      }
      SourceGlobalInfo &sourceInfo = sourceGlobals[sourceKey];
      // Store the trace result if not already set.
      if (!sourceInfo.source) {
        sourceInfo.source = traceResult;
      }
      sourceInfo.encodedVersions.push_back(encodedInfo);
    });
  }
  return success();
}

SourceTraceResult GlobalEncodingAnalyzer::traceToSource(Value value) {
  SourceTraceResult result;
  bool shouldContinue = true;
  while (shouldContinue) {
    Operation *defOp = value.getDefiningOp();
    if (!defOp) {
      LDBG() << "      Bail: block argument";
      return {};
    }
    shouldContinue = false;
    bool isValid =
        llvm::TypeSwitch<Operation *, bool>(defOp)
            .Case([&](IREE::Util::GlobalLoadOpInterface loadOp) {
              StringRef globalName = loadOp.getGlobalName();
              auto globalOp =
                  symbolTable.lookup<IREE::Util::GlobalOpInterface>(globalName);
              if (!globalOp) {
                LDBG() << "      Bail: global not found: " << globalName;
                return false;
              }
              if (globalOp.isGlobalMutable()) {
                LDBG() << "      Bail: mutable source global";
                return false;
              }
              // It is okay to trace through globalOp because data is unchanged.
              // I.e., there are no tensor dispatch ops in the chain.
              result.sourceGlobal = globalOp;
              // Has inline initial value, done tracing.
              if (globalOp.getGlobalInitialValue()) {
                return true;
              }
              auto &global = globalTable.lookup(globalName);
              if (global.storeOps.size() != 1) {
                LDBG() << "      Bail: expected immutable global is only "
                          "initialized once";
                return false;
              }
              // Continue tracing the source of the store op.
              value = global.storeOps[0].getStoredGlobalValue();
              shouldContinue = true;
              return true;
            })
            .Case([&](IREE::Stream::TensorConstantOp constantOp) {
              // Constant is a valid leaf source. Extract NamedParameterAttr if
              // present.
              if (auto namedParam = dyn_cast<IREE::Stream::NamedParameterAttr>(
                      constantOp.getValue())) {
                result.parameterAttr = namedParam;
              }
              return true;
            })
            .Case([&](IREE::Stream::AsyncCloneOp cloneOp) {
              // Clone is a passthrough op, continue tracing through its source.
              value = cloneOp.getSource();
              shouldContinue = true;
              return true;
            })
            .Default([&](Operation *op) {
              LDBG() << "      Bail: unknown op " << op->getName();
              return false;
            });
    if (!isValid) {
      return {};
    }
  }
  return result;
}

// Maps a tensor op to a set of (operand index -> new encoding).
using OperandEncodingUpdates = llvm::DenseMap<unsigned, Attribute>;
using TensorEncodingUpdates =
    llvm::DenseMap<Operation *, OperandEncodingUpdates>;

// Updates encoding attributes for a TensorDispatchOp.
static void updateTensorDispatchOp(TensorDispatchOp dispatchOp,
                                   const OperandEncodingUpdates &operandUpdates,
                                   IRRewriter &rewriter) {
  // Update operand encodings.
  // The operand_encodings attribute has the same length as getMixedOperands().
  // For non-affinity types (e.g., index), the encoding is just the type.
  // For affinity types, the encoding is a RankedTensorType with encoding attr.
  SmallVector<Attribute> newOperandEncodings;
  for (auto [idx, operand, typeAttr] :
       llvm::enumerate(dispatchOp.getMixedOperands(),
                       dispatchOp.getOperandEncodings().getValue())) {
    Type type = cast<TypeAttr>(typeAttr).getValue();
    if (!isa<IREE::Stream::AffinityTypeInterface>(type)) {
      newOperandEncodings.push_back(typeAttr);
      continue;
    }
    if (!operandUpdates.contains(idx)) {
      newOperandEncodings.push_back(typeAttr);
      continue;
    }
    Attribute newEncoding = operandUpdates.lookup(idx);
    auto tensorType = cast<RankedTensorType>(type);
    newOperandEncodings.push_back(
        TypeAttr::get(tensorType.cloneWithEncoding(newEncoding)));
    LDBG() << "  Updated dispatch operand encoding at index " << idx << " to "
           << newEncoding;
  }
  dispatchOp.setOperandEncodingsAttr(
      ArrayAttr::get(dispatchOp.getContext(), newOperandEncodings));

  // Update result encodings for tied operands and track which results need
  // re-encoding for downstream users.
  //
  // NOTE: This is a rare case that exists primarily for correctness as a safe
  // fallback. In practice, tied operands with encodings that need unification
  // are uncommon. The re-encode op inserted here ensures downstream users see
  // the original encoding they expect, even though the dispatch internally
  // uses the unified encoding.
  auto tiedOp = cast<IREE::Util::TiedOpInterface>(dispatchOp.getOperation());

  // Collect old encodings and build new result encodings.
  SmallVector<Type> newResultEncodings;
  SmallVector<std::pair<OpResult, RankedTensorType>> resultsToReencode;
  for (auto [result, typeAttr] :
       llvm::zip_equal(dispatchOp.getResults(),
                       dispatchOp.getResultEncodings().getValue())) {
    Type type = cast<TypeAttr>(typeAttr).getValue();
    if (!isa<IREE::Stream::ResourceType>(result.getType())) {
      newResultEncodings.push_back(type);
      continue;
    }
    OpOperand *tiedOperand = tiedOp.getTiedResultOpOperand(result);
    if (!tiedOperand) {
      newResultEncodings.push_back(type);
      continue;
    }
    if (!operandUpdates.contains(tiedOperand->getOperandNumber())) {
      newResultEncodings.push_back(type);
      continue;
    }
    // Track old encoding for re-encode op insertion.
    auto rankedTensorType = cast<RankedTensorType>(type);
    resultsToReencode.push_back({result, rankedTensorType});
    newResultEncodings.push_back(rankedTensorType.cloneWithEncoding(
        operandUpdates.lookup(tiedOperand->getOperandNumber())));
  }
  dispatchOp.setResultEncodingsAttr(
      rewriter.getTypeArrayAttr(newResultEncodings));

  // Insert re-encode ops after the dispatch for results that were updated.
  // This converts results back to the original encoding for downstream users.
  if (resultsToReencode.empty()) {
    return;
  }

  // Build a map from result index to its encoding dims by iterating through
  // the flattened result_encoding_dims list.
  SmallVector<ValueRange> resultEncodingDimsMap(newResultEncodings.size());
  ValueRange remainingDims = dispatchOp.getResultEncodingDims();
  for (auto [idx, encodingType] : llvm::enumerate(newResultEncodings)) {
    auto shapedType = cast<ShapedType>(encodingType);
    int64_t dynamicDimCount = shapedType.getNumDynamicDims();
    resultEncodingDimsMap[idx] = remainingDims.take_front(dynamicDimCount);
    remainingDims = remainingDims.drop_front(dynamicDimCount);
  }

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(dispatchOp);
  for (auto [result, oldType] : resultsToReencode) {
    unsigned resultIdx = result.getResultNumber();
    Value resultSize = dispatchOp.getResultSize(resultIdx);
    auto newType = cast<RankedTensorType>(newResultEncodings[resultIdx]);
    ValueRange encodingDims = resultEncodingDimsMap[resultIdx];
    Value oldSize = TensorSizeOfOp::create(
        rewriter, dispatchOp.getLoc(), rewriter.getIndexType(),
        TypeAttr::get(oldType), encodingDims, dispatchOp.getAffinityAttr());
    auto reencodeOp =
        TensorEncodeOp::create(rewriter, dispatchOp.getLoc(), result.getType(),
                               result, TypeAttr::get(newType),
                               /*source_encoding_dims=*/encodingDims,
                               resultSize, TypeAttr::get(oldType),
                               /*result_encoding_dims=*/encodingDims, oldSize,
                               dispatchOp.getAffinityAttr());
    rewriter.replaceAllUsesExcept(result, reencodeOp.getResult(), reencodeOp);
    LDBG() << "  Inserted re-encode op for result " << resultIdx << ": "
           << reencodeOp;
  }
}

// Inserts a re-encode op before the given op if the source encoding doesn't
// match the new (unified) encoding. Returns the re-encoded value, or the
// original source if no re-encoding is needed.
static Value maybeInsertReencode(IRRewriter &rewriter, Operation *op,
                                 Value source, Type sourceEncodingType,
                                 ValueRange sourceEncodingDims,
                                 Value sourceSize, Attribute newEncoding,
                                 AffinityAttr affinityAttr) {
  auto expectedType = cast<RankedTensorType>(sourceEncodingType);
  Attribute expectedEncoding = expectedType.getEncoding();

  // No re-encode needed if encodings match.
  if (expectedEncoding == newEncoding) {
    return source;
  }

  LDBG() << "  Inserting re-encode: " << newEncoding << " -> "
         << expectedEncoding;

  // Build the source type (with unified encoding).
  RankedTensorType unifiedType = expectedType.cloneWithEncoding(newEncoding);

  // Compute sizes for unified encoding.
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  Value unifiedSize = TensorSizeOfOp::create(
      rewriter, op->getLoc(), rewriter.getIndexType(),
      TypeAttr::get(unifiedType), sourceEncodingDims, affinityAttr);

  // Insert the re-encode op: unified -> expected.
  auto reencodeOp = TensorEncodeOp::create(
      rewriter, op->getLoc(), source.getType(), source,
      TypeAttr::get(unifiedType),
      /*source_encoding_dims=*/sourceEncodingDims, unifiedSize,
      TypeAttr::get(expectedType),
      /*result_encoding_dims=*/sourceEncodingDims, sourceSize, affinityAttr);

  LDBG() << "    Created: " << reencodeOp;
  return reencodeOp.getResult();
}

// Updates TensorCloneOp by inserting re-encode if needed.
static void updateTensorCloneOp(TensorCloneOp cloneOp,
                                const OperandEncodingUpdates &operandUpdates,
                                IRRewriter &rewriter) {
  int operandNumber = cloneOp.getSourceMutable().getOperandNumber();
  if (!operandUpdates.contains(operandNumber)) {
    return;
  }
  Attribute newEncoding = operandUpdates.lookup(operandNumber);
  Value reencoded = maybeInsertReencode(
      rewriter, cloneOp, cloneOp.getSource(), cloneOp.getSourceEncoding(),
      cloneOp.getSourceEncodingDims(), cloneOp.getSourceSize(), newEncoding,
      cloneOp.getAffinityAttr());
  if (reencoded != cloneOp.getSource()) {
    rewriter.modifyOpInPlace(
        cloneOp, [&] { cloneOp.getSourceMutable().set(reencoded); });
  }
}

// Updates TensorEncodeOp by updating the source_encoding attribute.
static void updateTensorEncodeOp(TensorEncodeOp encodeOp,
                                 const OperandEncodingUpdates &operandUpdates,
                                 IRRewriter &rewriter) {
  int operandNumber = encodeOp.getSourceMutable().getOperandNumber();
  if (!operandUpdates.contains(operandNumber)) {
    return;
  }
  Attribute newEncoding = operandUpdates.lookup(operandNumber);
  auto oldSourceType = cast<RankedTensorType>(encodeOp.getSourceEncoding());
  RankedTensorType newSourceType = oldSourceType.cloneWithEncoding(newEncoding);
  rewriter.modifyOpInPlace(encodeOp, [&] {
    encodeOp.setSourceEncodingAttr(TypeAttr::get(newSourceType));
  });
  LDBG() << "  Updated TensorEncodeOp source encoding to " << newEncoding;
}

// Updates TensorUpdateOp by inserting re-encode if needed.
static void updateTensorUpdateOp(TensorUpdateOp updateOp,
                                 const OperandEncodingUpdates &operandUpdates,
                                 IRRewriter &rewriter) {
  // Handle target operand.
  int targetOperandNum = updateOp.getTargetMutable().getOperandNumber();
  if (operandUpdates.contains(targetOperandNum)) {
    Attribute newEncoding = operandUpdates.lookup(targetOperandNum);
    Value reencoded = maybeInsertReencode(
        rewriter, updateOp, updateOp.getTarget(), updateOp.getTargetEncoding(),
        updateOp.getTargetEncodingDims(), updateOp.getTargetSize(), newEncoding,
        updateOp.getAffinityAttr());
    if (reencoded != updateOp.getTarget()) {
      rewriter.modifyOpInPlace(
          updateOp, [&] { updateOp.getTargetMutable().set(reencoded); });
    }
  }

  // Handle update operand.
  unsigned updateOperandNum = updateOp.getUpdateMutable().getOperandNumber();
  if (operandUpdates.contains(updateOperandNum)) {
    Attribute newEncoding = operandUpdates.lookup(updateOperandNum);
    Value reencoded = maybeInsertReencode(
        rewriter, updateOp, updateOp.getUpdate(), updateOp.getUpdateEncoding(),
        updateOp.getUpdateEncodingDims(), updateOp.getUpdateSize(), newEncoding,
        updateOp.getAffinityAttr());
    if (reencoded != updateOp.getUpdate()) {
      rewriter.modifyOpInPlace(
          updateOp, [&] { updateOp.getUpdateMutable().set(reencoded); });
    }
  }
}

// Applies all cached encoding updates to tensor ops.
static void applyTensorEncodingUpdates(TensorEncodingUpdates &updates) {
  for (auto &[op, operandUpdates] : updates) {
    // Copy to local variable to allow capture in C++17 lambdas.
    const OperandEncodingUpdates &opUpdates = operandUpdates;
    IRRewriter rewriter(op->getContext());
    TypeSwitch<Operation *>(op)
        .Case([&](TensorDispatchOp dispatchOp) {
          updateTensorDispatchOp(dispatchOp, opUpdates, rewriter);
        })
        .Case([&](TensorCloneOp cloneOp) {
          updateTensorCloneOp(cloneOp, opUpdates, rewriter);
        })
        .Case([&](TensorEncodeOp encodeOp) {
          updateTensorEncodeOp(encodeOp, opUpdates, rewriter);
        })
        .Case([&](TensorUpdateOp updateOp) {
          updateTensorUpdateOp(updateOp, opUpdates, rewriter);
        })
        .Case<TensorSizeOfOp, TensorEmptyOp, TensorConstantOp, TensorSplatOp,
              TensorFillOp, TensorSliceOp, TensorLoadOp, TensorStoreOp>(
            [&](auto) {
              assert(false && "unexpected tensor op needing encoding update");
            })
        .Default([](Operation *op) {
          LDBG() << "  Unhandled op: " << op->getName()
                 << ", maybe it is a new tensor op?";
          assert(false);
        });
  }
}

// Collects updates for stream tensor ops by walking from global loads. Fixup
// should be applied to all stream tensor ops that use the encoded global's
// data.
static void collectUpdatesForStreamTensorOps(Explorer &explorer,
                                             EncodedGlobalInfo &encodedInfo,
                                             Attribute newEncoding,
                                             TensorEncodingUpdates &updates) {
  StringRef globalName = encodedInfo.encodedGlobal.getGlobalName();
  LDBG() << "  Collecting updates for global: " << globalName;

  // Get loads from the explorer's global info.
  const Explorer::GlobalInfo *globalInfo =
      explorer.queryGlobalInfoFrom(globalName, encodedInfo.encodedGlobal);
  assert(globalInfo &&
         "expected global info to be present in explorer for encoded global");
  SmallVector<Value> worklist;
  for (auto loadOp : globalInfo->getLoads()) {
    worklist.push_back(loadOp.getLoadedGlobalValue());
  }

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    explorer.walkTransitiveUses(value, [&](OpOperand &operand) {
      Operation *user = operand.getOwner();
      if (auto cloneOp = dyn_cast<AsyncCloneOp>(user)) {
        LDBG() << "      Following clone: " << cloneOp;
        worklist.push_back(cloneOp.getResult());
        return WalkResult::advance();
      }

      // Only stream tensor ops need to be updated. Skip other operations.
      if (!user->hasTrait<OpTrait::IREE::Stream::TensorPhaseOp>()) {
        return WalkResult::advance();
      }

      // Do not continue walking past these ops because this is the end point.
      // The fixup will be applied directly to these ops, so updates are not
      // needed for their users.
      TypeSwitch<Operation *>(user)
          .Case([&](TensorDispatchOp dispatchOp) {
            // The operand number is the index in the full operand list
            // (including workload). We need the index in getMixedOperands() for
            // encoding lookup.
            unsigned mixedOperandIdx =
                operand.getOperandNumber() - dispatchOp.getWorkload().size();
            LDBG() << "      Found TensorDispatchOp operand "
                   << mixedOperandIdx;
            updates[user][mixedOperandIdx] = newEncoding;
          })
          .Case<TensorCloneOp, TensorEncodeOp, TensorUpdateOp>([&](auto op) {
            updates[user][operand.getOperandNumber()] = newEncoding;
          })
          .Default([](Operation *op) {});
      return WalkResult::advance();
    });
  }
}

// Returns true if |lhs| and |rhs| encode the same data the same way, given that
// they encode the same source.
static bool isSameEncode(TensorEncodeOp lhs, TensorEncodeOp rhs) {
  return lhs.getAffinityAttr() == rhs.getAffinityAttr() &&
         lhs.getSourceEncoding() == rhs.getSourceEncoding() &&
         lhs.getResultEncoding() == rhs.getResultEncoding() &&
         lhs.getSourceEncodingDims().empty() &&
         rhs.getSourceEncodingDims().empty() &&
         lhs.getResultEncodingDims().empty() &&
         rhs.getResultEncodingDims().empty();
}

// Makes every encoded global of |sourceInfo| that is encoded like the first one
// in its block store the first one's value, so FuseGlobals keeps one copy.
static void storeFirstEncodedVersion(StringRef sourceName,
                                     SourceGlobalInfo sourceInfo) {
  SmallVector<std::pair<IREE::Util::GlobalStoreOpInterface, TensorEncodeOp>>
      versions;
  for (EncodedGlobalInfo &encodedInfo : sourceInfo.encodedVersions) {
    IREE::Util::GlobalStoreOpInterface storeOp =
        findStoreOp(encodedInfo.encodeOp.getResult());
    if (!storeOp) {
      LDBG() << "Skipping store merge for " << sourceName
             << ": no store found for " << encodedInfo.encodeOp;
      return;
    }
    versions.push_back({storeOp, encodedInfo.encodeOp});
  }
  // The first value dominates the later stores only within one block.
  Block *block = versions.front().first->getBlock();
  if (llvm::any_of(versions, [&](auto version) {
        return version.first->getBlock() != block;
      })) {
    LDBG() << "Skipping store merge for " << sourceName
           << ": stores are in different blocks";
    return;
  }
  llvm::sort(versions, [](auto lhs, auto rhs) {
    return lhs.first->isBeforeInBlock(rhs.first);
  });
  auto [firstStoreOp, firstEncodeOp] = versions.front();
  Value firstValue = firstStoreOp.getStoredGlobalValue();
  // The stored value may be a clone of the encoded result placed elsewhere.
  auto getPlacement = [](Value value) -> Attribute {
    auto affinityOp = value.getDefiningOp<IREE::Stream::AffinityOpInterface>();
    return affinityOp ? affinityOp.getAffinityAttr() : Attribute();
  };
  for (auto [storeOp, encodeOp] : llvm::drop_begin(versions)) {
    Value value = storeOp.getStoredGlobalValue();
    if (!isSameEncode(encodeOp, firstEncodeOp)) {
      LDBG() << "Keeping the value of @" << storeOp.getGlobalName()
             << ": encoded differently than @" << firstStoreOp.getGlobalName();
      continue;
    }
    if (value.getType() != firstValue.getType() ||
        getPlacement(value) != getPlacement(firstValue)) {
      LDBG() << "Keeping the value of @" << storeOp.getGlobalName()
             << ": stored type or placement differs from @"
             << firstStoreOp.getGlobalName();
      continue;
    }
    storeOp.setStoredGlobalValue(firstValue);
  }
}

struct UnifyEncodingForGlobalsPass
    : impl::UnifyEncodingForGlobalsPassBase<UnifyEncodingForGlobalsPass> {
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    GlobalEncodingAnalyzer analyzer(moduleOp);
    if (failed(analyzer.run())) {
      LDBG() << "Analysis failed, skipping.";
      return;
    }
    SmallVector<StringRef> candidates =
        analyzer.getSourcesWithMultipleEncodings();
    if (candidates.empty()) {
      LDBG() << "No source globals with multiple encodings found.";
      return;
    }

    // Unify encodings for each source global with multiple encodings, and cache
    // the updates.
    Explorer explorer(moduleOp, TraversalAction::RECURSE);
    explorer.setOpAction<IREE::Stream::ExecutableOp>(TraversalAction::IGNORE);
    explorer.initialize();
    TensorEncodingUpdates tensorEncodingUpdates;
    for (StringRef sourceName : candidates) {
      SourceGlobalInfo sourceInfo = analyzer.getSourceInfo(sourceName);
      // Update each encode op to use the unified encoding.
      Attribute unifiedEncoding = analyzer.getUnifiedEncoding(sourceName);
      if (!unifiedEncoding) {
        continue;
      }
      LDBG() << "Unifying encodings for source global: " << sourceName << " to "
             << unifiedEncoding;
      for (EncodedGlobalInfo &encodedInfo : sourceInfo.encodedVersions) {
        auto encodeOp = encodedInfo.encodeOp;
        auto oldResultType =
            cast<RankedTensorType>(encodeOp.getResultEncoding());
        RankedTensorType newResultType =
            oldResultType.cloneWithEncoding(unifiedEncoding);
        encodeOp.setResultEncodingAttr(TypeAttr::get(newResultType));
        LDBG() << "  Updated encode op: " << encodeOp;
        encodedInfo.sizeofOp.setEncodingAttr(TypeAttr::get(newResultType));
        LDBG() << "  Updated sizeof op: " << encodedInfo.sizeofOp;
        collectUpdatesForStreamTensorOps(explorer, encodedInfo, unifiedEncoding,
                                         tensorEncodingUpdates);
      }
    }

    // Apply all tensor encoding updates in one shot.
    applyTensorEncodingUpdates(tensorEncodingUpdates);

    // The encoded versions of a source now hold the same contents; keep one.
    for (StringRef sourceName : candidates) {
      if (analyzer.getUnifiedEncoding(sourceName)) {
        storeFirstEncodedVersion(sourceName,
                                 analyzer.getSourceInfo(sourceName));
      }
    }

    // Collect dispatch ops that need executable updates. Only include those
    // with recognizable entry points (executable exists with proper binding
    // subspans).
    // TODO(hanchung): This currently does not work with if export op is not
    // Stream op. E.g., it could be authored by external users. We need to
    // filter such global out or re-encode before the dispatch op properly.
    SymbolTable symbolTable(moduleOp);
    SmallVector<TensorDispatchOp> dispatchOpsForExecutableUpdate;
    for (auto &[op, operandUpdates] : tensorEncodingUpdates) {
      auto dispatchOp = dyn_cast<TensorDispatchOp>(op);
      if (!dispatchOp) {
        continue;
      }
      if (!recognizeDispatchEntryPoints(moduleOp, symbolTable, dispatchOp)) {
        LDBG() << "  Skipping executable update for dispatch (entry points not "
                  "recognized): "
               << dispatchOp;
        continue;
      }
      dispatchOpsForExecutableUpdate.push_back(dispatchOp);
    }

    // Sort by affinity string for deterministic executable duplication order.
    llvm::sort(dispatchOpsForExecutableUpdate,
               [](TensorDispatchOp a, TensorDispatchOp b) {
                 std::string aStr, bStr;
                 llvm::raw_string_ostream aStream(aStr), bStream(bStr);
                 if (auto aAffinity = a.getAffinityAttr()) {
                   aStream << aAffinity;
                 }
                 if (auto bAffinity = b.getAffinityAttr()) {
                   bStream << bAffinity;
                 }
                 return aStr < bStr;
               });

    // Duplicate executables for dispatch ops that have different binding
    // layouts. This handles the case where the same executable is used by
    // dispatch sites with different unified encodings (e.g., multi-device).
    if (!dispatchOpsForExecutableUpdate.empty()) {
      if (failed(duplicateExecutablesPerLayoutVariant(
              moduleOp, symbolTable, dispatchOpsForExecutableUpdate))) {
        moduleOp.emitError("failed to duplicate executables for unified "
                           "encoding variants");
        return signalPassFailure();
      }
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::Stream
