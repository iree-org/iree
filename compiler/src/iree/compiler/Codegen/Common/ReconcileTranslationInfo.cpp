// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//=== ReconcileTranslationInfo.cpp ---------------------------------------===//
//
// While lowering executable target, the pipelines used are run at a
// func-like op granularity. Each of these func-like operations set the
// workgroup size, and subgroup size as required (as part of the
// `TranslationInfo`). This pass reconciles those values and creates a
// `iree_codegen.dispatch_config` op per entry-point function capturing
// the reconciled workgroup_size and subgroup_size. In case of
// inconsistencies, this pass will throw an error.
//===---------------------------------------------------------------------===//

#include <algorithm>
#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Transforms/Transforms.h"
#include "iree/compiler/Codegen/Utils/GPUUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/Repeated.h"
#include "llvm/Support/Casting.h"
#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler {

#define DEBUG_TYPE "iree-codegen-reconcile-translation-info"

#define GEN_PASS_DEF_RECONCILETRANSLATIONINFOPASS
#include "iree/compiler/Codegen/Common/Passes.h.inc"

namespace {

class ReconcileTranslationInfoPass final
    : public impl::ReconcileTranslationInfoPassBase<
          ReconcileTranslationInfoPass> {
public:
  using Base::Base;
  void runOnOperation() override;
};
} // namespace

//===---------------------------------------------------------------------===//
// Resolve `scf.forall` operations
//===---------------------------------------------------------------------===//

/// Verify that the mapping attribute provided is of the right form.
static FailureOr<SmallVector<IREE::Codegen::WorkgroupMappingAttr>>
verifyWorkgroupMappingAttrArray(scf::ForallOp forallOp) {
  std::optional<ArrayAttr> mappingAttr = forallOp.getMapping();
  if (!mappingAttr) {
    return forallOp.emitOpError("expected mapped for all op");
  }
  if (mappingAttr.value().empty()) {
    return forallOp.emitOpError("mapping attribute cannot be empty");
  }
  if (failed(IREE::Codegen::WorkgroupMappingAttr::verifyAttrList(
          forallOp.getContext(), forallOp.getLoc(), mappingAttr->getValue()))) {
    return failure();
  }
  SmallVector<IREE::Codegen::WorkgroupMappingAttr> workgroupMappingAttrs =
      llvm::map_to_vector(mappingAttr.value(),
                          llvm::CastTo<IREE::Codegen::WorkgroupMappingAttr>);
  return workgroupMappingAttrs;
}

/// Get the permutation that represents the mapping of loop dimensions to
/// process dimensions. The mapping list is expected to contain a set of
/// mappings with consecutive mapping IDs (i.e., all mapping IDs between the
/// highest and lowest mapping ID in the set must be present in the list). So,
/// the mapping `[x, z]` would not be legal, but the mappings `[x, z, y]` or
/// `[y, z]` would both be legal. The resulting permutation will permute the
/// list of mapping IDs into descending order by mapping ID. For example:
///
/// [#iree_codegen.workgroup_mapping<z>,
///  #iree_codegen.workgroup_mapping<x>,
///  #iree_codegen.workgroup_mapping<y>]
///
/// Would result in a permutation of [0, 2, 1], and:
///
/// [#iree_codegen.workgroup_mapping<x>,
///  #iree_codegen.workgroup_mapping<y>]
///
/// Would result in a permutation of [1, 0].
template <typename MappingAttrType>
SmallVector<int64_t> getMappingPermutation(ArrayRef<MappingAttrType> mapping) {
  int64_t mappingBase =
      std::min_element(mapping.begin(), mapping.end(), [](auto a, auto b) {
        return a.getMappingId() < b.getMappingId();
      })->getMappingId();
  return llvm::map_to_vector(mapping, [&](auto a) {
    int64_t normalizedMappingId = a.getMappingId() - mappingBase;
    return static_cast<int64_t>(mapping.size() - 1) - normalizedMappingId;
  });
}

/// Returns the inverse of `getMappingPermutation`.
template <typename MappingAttrType>
SmallVector<int64_t>
getInvertedMappingPermutation(ArrayRef<MappingAttrType> mapping) {
  return invertPermutationVector(
      getMappingPermutation<MappingAttrType>(mapping));
}

/// Resolve the `forallOp` by mapping the loop induction variables to
/// processor IDs. Expected `procIds` and `nProcs` to match the number
/// of induction variables of the loop.
static LogicalResult resolveForAll(RewriterBase &rewriter,
                                   scf::ForallOp forallOp,
                                   ArrayRef<OpFoldResult> procIds,
                                   ArrayRef<OpFoldResult> nProcs,
                                   ArrayRef<bool> generateLoopNest) {
  assert(generateLoopNest.size() == forallOp.getRank());

  SmallVector<Value> loopNestIvs;
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(forallOp);

  SmallVector<OpFoldResult> mixedLbs = forallOp.getMixedLowerBound();
  SmallVector<OpFoldResult> mixedUbs = forallOp.getMixedUpperBound();
  SmallVector<OpFoldResult> mixedSteps = forallOp.getMixedStep();
  assert(mixedLbs.size() == procIds.size());
  assert(mixedLbs.size() == nProcs.size());
  Location loc = forallOp.getLoc();
  Operation *bodyInsertionPoint = forallOp;
  for (auto [index, lb] : llvm::enumerate(mixedLbs)) {
    OpFoldResult ub = mixedUbs[index], step = mixedSteps[index],
                 numProc = nProcs[index], procId = procIds[index];
    Value forLb = getValueOrCreateConstantIndexOp(
        rewriter, loc,
        IREE::LinalgExt::mulAddOfrs(rewriter, loc, procId, step, lb));
    if (!generateLoopNest[index]) {
      loopNestIvs.push_back(forLb);
      continue;
    }

    Value forUb = getValueOrCreateConstantIndexOp(rewriter, loc, ub);
    Value forStep = getValueOrCreateConstantIndexOp(
        rewriter, loc, IREE::LinalgExt::mulOfrs(rewriter, loc, numProc, step));
    auto loop = scf::ForOp::create(rewriter, loc, forLb, forUb, forStep);
    loopNestIvs.push_back(loop.getInductionVar());
    bodyInsertionPoint = loop.getBody()->getTerminator();
    rewriter.setInsertionPointToStart(loop.getBody());
  }
  Block *forAllBody = forallOp.getBody();
  rewriter.eraseOp(forAllBody->getTerminator());
  rewriter.inlineBlockBefore(forAllBody, bodyInsertionPoint, loopNestIvs);
  rewriter.eraseOp(forallOp);
  return success();
}

/// Collapse all the dimensions of the `scf.forall` that have mapping ID
/// "greater" than `delinearizeFrom` into a single dimension. This dimension
/// is placed at the same place as the position of `delinearizeFrom` in the
/// original loop.
static scf::ForallOp
collapseForAllOpDimensions(RewriterBase &rewriter, scf::ForallOp forallOp,
                           IREE::Codegen::WorkgroupId delinearizeFrom) {
  SmallVector<OpFoldResult> mixedLbs = forallOp.getMixedLowerBound();
  SmallVector<OpFoldResult> mixedUbs = forallOp.getMixedUpperBound();
  SmallVector<OpFoldResult> mixedSteps = forallOp.getMixedStep();
  auto mapping =
      llvm::map_to_vector(forallOp.getMapping()->getValue(),
                          llvm::CastTo<IREE::Codegen::WorkgroupMappingAttr>);

  // Collect all dimensions that are to be collapsed.
  auto delinearizeFromAttr = IREE::Codegen::WorkgroupMappingAttr::get(
      rewriter.getContext(), delinearizeFrom);
  SmallVector<int64_t> collapsedDims;
  SmallVector<IREE::Codegen::WorkgroupMappingAttr> collapsedAttrs;
  for (auto [index, mappingAttr] : llvm::enumerate(mapping)) {
    if (mappingAttr < delinearizeFromAttr) {
      continue;
    }
    collapsedDims.push_back(index);
    collapsedAttrs.push_back(mappingAttr);
  }

  AffineExpr s0, s1, s2;
  bindSymbols(rewriter.getContext(), s0, s1, s2);
  AffineExpr nIterExpr = (s1 - s0).ceilDiv(s2);
  Location loc = forallOp.getLoc();
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(forallOp);

  SmallVector<OpFoldResult> nIters =
      llvm::map_to_vector(collapsedDims, [&](int64_t index) {
        return affine::makeComposedFoldedAffineApply(
            rewriter, loc, nIterExpr,
            {mixedLbs[index], mixedUbs[index], mixedSteps[index]});
      });

  OpFoldResult one = rewriter.getIndexAttr(1);
  OpFoldResult combinedNIters = one;
  // The reverse below is just to preserve some lit-test behavior.
  for (auto nIter : llvm::reverse(nIters)) {
    combinedNIters =
        IREE::LinalgExt::mulOfrs(rewriter, loc, combinedNIters, nIter);
  }

  // Create the collapsed forall op.
  SmallVector<OpFoldResult> newLbs, newUbs, newSteps;
  SmallVector<Attribute> newMapping;
  OpFoldResult zero = rewriter.getIndexAttr(0);
  std::optional<int> delinearizedFromIndex;
  for (auto [index, mappingAttr] : llvm::enumerate(mapping)) {
    if (mappingAttr < delinearizeFromAttr) {
      newLbs.push_back(mixedLbs[index]);
      newUbs.push_back(mixedUbs[index]);
      newSteps.push_back(mixedSteps[index]);
      newMapping.push_back(mappingAttr);
      continue;
    }
    if (mappingAttr == delinearizeFromAttr) {
      newLbs.push_back(zero);
      newUbs.push_back(combinedNIters);
      newSteps.push_back(one);
      newMapping.push_back(mappingAttr);
      delinearizedFromIndex = newMapping.size() - 1;
    }
  }

  scf::ForallOp newForOp = scf::ForallOp::create(
      rewriter, loc, newLbs, newUbs, newSteps,
      /*outputs = */ ValueRange{}, rewriter.getArrayAttr(newMapping));

  Block *newForallBody = newForOp.getBody();
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(newForallBody->getTerminator());
    SmallVector<int64_t> invertPermutation =
        getInvertedMappingPermutation<IREE::Codegen::WorkgroupMappingAttr>(
            collapsedAttrs);
    applyPermutationToVector(nIters, invertPermutation);
    SmallVector<OpFoldResult> basis = llvm::to_vector(nIters);
    // An empty dimension keeps combinedNIters zero, so no iteration executes.
    // Its unused index calculation still needs verifier-valid positive bases.
    for (OpFoldResult &dim : basis) {
      if (isZeroInteger(dim)) {
        dim = one;
      }
    }

    std::optional<SmallVector<Value>> ivs = newForOp.getLoopInductionVars();
    auto delinearizeOp = affine::AffineDelinearizeIndexOp::create(
        rewriter, loc, ivs.value()[delinearizedFromIndex.value()], basis);
    auto replacementIvs = llvm::to_vector(delinearizeOp.getResults());
    applyPermutationToVector(replacementIvs,
                             invertPermutationVector(invertPermutation));
    int replacementIvIndex = 0;
    SmallVector<Value> remappedIvs;
    unsigned nonLinearizedIVIdx = 0;
    for (auto [index, mappingAttr] : llvm::enumerate(mapping)) {
      if (mappingAttr < delinearizeFromAttr) {
        remappedIvs.push_back((*ivs)[nonLinearizedIVIdx++]);
        continue;
      }
      if (mappingAttr == delinearizeFromAttr) {
        nonLinearizedIVIdx++;
      }
      OpFoldResult remappedIv = IREE::LinalgExt::mulAddOfrs(
          rewriter, loc, replacementIvs[replacementIvIndex++],
          mixedSteps[index], mixedLbs[index]);
      remappedIvs.push_back(
          getValueOrCreateConstantIndexOp(rewriter, loc, remappedIv));
    }
    Block *forallBody = forallOp.getBody();
    rewriter.eraseOp(forallBody->getTerminator());
    rewriter.inlineBlockBefore(forallBody, newForallBody->getTerminator(),
                               remappedIvs);
  }
  rewriter.eraseOp(forallOp);
  return newForOp;
}

/// Resolve scf.forall operation by using the workgroup ID and counts.
static FailureOr<SmallVector<OpFoldResult>>
resolveWorkgroupForAll(RewriterBase &rewriter, scf::ForallOp forallOp,
                       IREE::Codegen::WorkgroupId delinearizeFrom,
                       bool multiForall) {
  if (forallOp->getNumResults() != 0) {
    return forallOp.emitOpError(
        "cannot resolve for all ops with return values");
  }
  if (forallOp.getRank() > llvm::to_underlying(delinearizeFrom) + 1) {
    forallOp = collapseForAllOpDimensions(rewriter, forallOp, delinearizeFrom);
  }
  assert(forallOp.getRank() <= llvm::to_underlying(delinearizeFrom) + 1);
  SmallVector<OpFoldResult> mixedLowerBound = forallOp.getMixedLowerBound();
  SmallVector<OpFoldResult> mixedUpperBound = forallOp.getMixedUpperBound();
  SmallVector<OpFoldResult> mixedStep = forallOp.getMixedStep();
  FailureOr<SmallVector<IREE::Codegen::WorkgroupMappingAttr>> workgroupMapping =
      verifyWorkgroupMappingAttrArray(forallOp);
  if (failed(workgroupMapping)) {
    return failure();
  }
  if (workgroupMapping->size() != mixedLowerBound.size()) {
    return forallOp.emitOpError(
        "expected as many workgroup mapping attributes as number of loops");
  }

  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(forallOp);
  Location loc = forallOp.getLoc();

  std::array<int64_t, 3> maxWorkgroupCountArray =
      getMaxWorkgroupCount(forallOp);
  SmallVector<int64_t> maxWorkgroupCount =
      llvm::to_vector(maxWorkgroupCountArray);
  maxWorkgroupCount.resize(forallOp.getRank(), ShapedType::kDynamic);

  AffineExpr s0, s1, s2;
  bindSymbols(rewriter.getContext(), s0, s1, s2);
  AffineExpr nItersExpr = (s1 - s0).ceilDiv(s2);

  SmallVector<OpFoldResult> numWorkgroupsList, mappedProcIds, mappedNProcs;
  SmallVector<bool> generateLoopNest(forallOp.getRank(), true);
  numWorkgroupsList.resize(forallOp.getRank());
  for (auto [index, mapping] : llvm::enumerate(workgroupMapping.value())) {
    int64_t mappingID = mapping.getMappingId();
    OpFoldResult procId = IREE::HAL::InterfaceWorkgroupIDOp::create(
                              rewriter, loc, static_cast<unsigned>(mappingID))
                              .getResult();
    OpFoldResult nprocs = IREE::HAL::InterfaceWorkgroupCountOp::create(
                              rewriter, loc, static_cast<unsigned>(mappingID))
                              .getResult();

    mappedProcIds.push_back(procId);
    mappedNProcs.push_back(nprocs);

    OpFoldResult &numWorkgroups =
        numWorkgroupsList[numWorkgroupsList.size() - 1 - mappingID];
    numWorkgroups = affine::makeComposedFoldedAffineApply(
        rewriter, loc, nItersExpr,
        {mixedLowerBound[index], mixedUpperBound[index], mixedStep[index]});

    int64_t maxCount = maxWorkgroupCount[mappingID];
    if (!multiForall) {
      if (ShapedType::isDynamic(maxCount)) {
        // Dynamic value indicates there is no limit.
        generateLoopNest[index] = false;
        continue;
      }
      if (std::optional<int64_t> numWorkgroupsStatic =
              getConstantIntValue(numWorkgroups)) {
        if (numWorkgroupsStatic.value() <= maxCount) {
          generateLoopNest[index] = false;
        }
        continue;
      }
    }

    if (!ShapedType::isDynamic(maxCount)) {
      OpFoldResult boundedNumWorkgroups = affine::makeComposedFoldedAffineMin(
          rewriter, loc,
          AffineMap::get(
              0, 1,
              {s0, getAffineConstantExpr(maxCount, rewriter.getContext())},
              rewriter.getContext()),
          numWorkgroups);
      numWorkgroups = boundedNumWorkgroups;
    }
  }
  if (failed(resolveForAll(rewriter, forallOp, mappedProcIds, mappedNProcs,
                           generateLoopNest))) {
    return forallOp.emitOpError("failed to resolve scf.forall op");
  }
  return numWorkgroupsList;
}

static bool hasWorkgroupMapping(scf::ForallOp loop) {
  std::optional<ArrayAttr> mapping = loop.getMapping();
  return mapping &&
         llvm::all_of(*mapping,
                      llvm::IsaPred<IREE::Codegen::WorkgroupMappingAttr>);
}

static SmallVector<scf::ForallOp>
collectWorkgroupForalls(FunctionOpInterface function) {
  SmallVector<scf::ForallOp> loops;
  function.walk([&loops](scf::ForallOp loop) {
    if (hasWorkgroupMapping(loop)) {
      loops.push_back(loop);
    }
  });
  return loops;
}

// Test the bound difference without constructing IR. Composing affine.apply
// producers also recognises bounds computed by distinct but equivalent ops.
static bool hasEmptyLoopBounds(OpFoldResult lower, OpFoldResult upper,
                               MLIRContext *context) {
  if (lower == upper) {
    return true;
  }
  std::optional<int64_t> lowerConstant = getConstantIntValue(lower);
  std::optional<int64_t> upperConstant = getConstantIntValue(upper);
  if (lowerConstant && upperConstant) {
    return *lowerConstant >= *upperConstant;
  }
  SmallVector<Value> operands;
  auto addBound = [&operands, context](OpFoldResult bound) -> AffineExpr {
    if (auto constant = getConstantIntValue(bound)) {
      return getAffineConstantExpr(*constant, context);
    }
    operands.push_back(cast<Value>(bound));
    return getAffineSymbolExpr(operands.size() - 1, context);
  };
  AffineExpr lowerExpr = addBound(lower);
  AffineExpr upperExpr = addBound(upper);
  AffineMap difference =
      AffineMap::get(0, operands.size(), upperExpr - lowerExpr);
  affine::fullyComposeAffineMapAndOperands(&difference, &operands);
  affine::canonicalizeMapAndOperands(&difference, &operands);
  difference = simplifyAffineMap(difference);
  auto constant = dyn_cast<AffineConstantExpr>(difference.getResult(0));
  return constant && constant.getValue() <= 0;
}

// Remove empty workgroup loops before collecting descendant loops or their
// counts. Erasing them later could invalidate a count computed inside the
// removed body. An empty loop must never supply a zero delinearization basis.
static bool eraseEmptyWorkgroupForalls(RewriterBase &rewriter,
                                       FunctionOpInterface function) {
  bool erasedLoop = false;
  function.walk<WalkOrder::PreOrder>([&](scf::ForallOp loop) {
    if (loop.getNumResults() != 0 || !hasWorkgroupMapping(loop)) {
      return WalkResult::advance();
    }
    for (auto [lower, upper] : llvm::zip_equal(loop.getMixedLowerBound(),
                                               loop.getMixedUpperBound())) {
      if (hasEmptyLoopBounds(lower, upper, loop.getContext())) {
        rewriter.eraseOp(loop);
        erasedLoop = true;
        return WalkResult::skip();
      }
    }
    return WalkResult::advance();
  });
  return erasedLoop;
}

/// Resolve all `scf.forall`s within a given `funcOp`. If there are multiple
/// `scf.forall`s they all are resolved to use the same number of workgroups.
static LogicalResult
resolveWorkgroupForAll(RewriterBase &rewriter, FunctionOpInterface funcOp,
                       IREE::Codegen::WorkgroupId deLinearizeFrom) {
  Region &body = funcOp.getFunctionBody();

  if (body.empty()) {
    return success();
  }

  bool hadEmptyLoop = false;
  if (llvm::hasSingleElement(body)) {
    hadEmptyLoop = eraseEmptyWorkgroupForalls(rewriter, funcOp);
  }
  SmallVector<scf::ForallOp> workgroupForAllOps =
      collectWorkgroupForalls(funcOp);

  if (workgroupForAllOps.empty()) {
    if (hadEmptyLoop) {
      rewriter.setInsertionPoint(body.front().getTerminator());
      return createWorkgroupCountHint(rewriter, funcOp.getLoc(),
                                      {rewriter.getIndexAttr(0)}, 1,
                                      /*reverse=*/true);
    }
    // Without any workgroup loops, the default workgroup count is {1, 1, 1}.
    return success();
  }

  if (!llvm::hasSingleElement(body)) {
    return funcOp.emitOpError("unhandled function with multiple blocks");
  }

  // Multiple forall ops share workgroup X, including when some of those
  // loops were removed as empty.
  bool multiForall = hadEmptyLoop || workgroupForAllOps.size() > 1;
  if (multiForall) {
    deLinearizeFrom = IREE::Codegen::WorkgroupId::IdX;
  }
  SmallVector<SmallVector<OpFoldResult>> numWorkgroupsLists;
  rewriter.setInsertionPointAfter(workgroupForAllOps.back());
  for (auto [idx, forallOp] : llvm::enumerate(workgroupForAllOps)) {
    // Generate a loop nest when there are multiple foralls, because the
    // workgroup counts might not match between foralls.
    FailureOr<SmallVector<OpFoldResult>> numWorkgroups =
        resolveWorkgroupForAll(rewriter, forallOp, deLinearizeFrom,
                               /*multiForall =*/multiForall);

    if (failed(numWorkgroups)) {
      return failure();
    }
    numWorkgroupsLists.push_back(numWorkgroups.value());
  }
  // For the first loop resolve the number of workgroups
  SmallVector<OpFoldResult> maxNumWorkgroups =
      numWorkgroupsLists.pop_back_val();
  Location loc = funcOp.getLoc();
  auto asValue = [&](OpFoldResult ofr) {
    return getValueOrCreateConstantIndexOp(rewriter, loc, ofr);
  };
  for (SmallVector<OpFoldResult> numWorkgroupsList : numWorkgroupsLists) {
    for (auto [idx, numWorkgroups] : llvm::enumerate(numWorkgroupsList)) {
      maxNumWorkgroups[idx] =
          arith::MaxUIOp::create(rewriter, loc, asValue(numWorkgroups),
                                 asValue(maxNumWorkgroups[idx]))
              .getResult();
    }
  }

  if (failed(createWorkgroupCountHint(rewriter, loc, maxNumWorkgroups,
                                      llvm::to_underlying(deLinearizeFrom) + 1,
                                      /*reverse=*/true))) {
    return failure();
  }
  return success();
}

/// If the dispatch was formed by splitting long running reductions, the
/// workgroup count needs to be modified to account for the parallel partial
/// reductions to be done. This typically means multiplying the number of
/// workgroups currently used by the number of tiles used for the split
/// reduction.
static LogicalResult
lowerSplitReductionModifierOp(RewriterBase &rewriter,
                              FunctionOpInterface entryPointFn,
                              IREE::Codegen::WorkgroupId delinearizeFrom,
                              OpFoldResult splitReductionFactor,
                              IREE::Codegen::DispatchConfigOp configOp) {
  if (!configOp) {
    return success();
  }
  Block &body = configOp.getBody().front();
  auto splitReduceModifiers = body.getOps<
      IREE::TensorExt::DispatchWorkgroupCountSplitReductionModifierOp>();
  if (splitReduceModifiers.empty()) {
    // Nothing to do.
    return success();
  }
  if (!llvm::hasSingleElement(splitReduceModifiers)) {
    return configOp->emitOpError(
        "unexpected multiple "
        "iree_tensor_ext.dispatch.workgroup.splitk_modifier");
  }
  IREE::TensorExt::DispatchWorkgroupCountSplitReductionModifierOp
      splitReduceModifier = *splitReduceModifiers.begin();
  Location loc = splitReduceModifier->getLoc();

  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(splitReduceModifier);
  FailureOr<SmallVector<OpFoldResult>> materializedWorkgroupCount =
      materializeWorkgroupCountComputation(rewriter, entryPointFn,
                                           splitReductionFactor,
                                           splitReduceModifier.getWorkload());
  if (failed(materializedWorkgroupCount)) {
    return splitReduceModifier->emitOpError(
        "failed to materialize workgroup count computation");
  }

  SmallVector<OpFoldResult> replacement =
      llvm::map_to_vector(splitReduceModifier.getSourceWorkgroupCount(),
                          llvm::StaticCastTo<OpFoldResult>);
  replacement[static_cast<uint64_t>(delinearizeFrom)] =
      IREE::LinalgExt::mulOfrs(
          rewriter, splitReduceModifier.getLoc(),
          replacement[static_cast<uint64_t>(delinearizeFrom)],
          materializedWorkgroupCount->front());

  SmallVector<Value> replacementVals =
      getValueOrCreateConstantIndexOp(rewriter, loc, replacement);
  rewriter.replaceOp(splitReduceModifier, replacementVals);
  return success();
}

/// Resolve scf.forall introduced by split reductions. The expectation is that
/// there is a single such loop and its the "outermost" `scf.forall`, and this
/// is distribute along grid axis `k`.
///
/// ```mlir
/// scf.forall (%iv) = %lb to %ub step %s {
///   ... = hal.interface.workgroup.id[k]
/// }
/// ```
///
/// `k` is assumed to be the "highest" dimension of the grid used (so has to be
/// <= 3). To resolve the `scf.forall` the number of workgroups along `k` is
/// increased by a factor of `%nsplit = ceildiv(%ub - %lb, %s)`. In addition
///
/// - All uses of `hal.interface.workgroup.id[k]` within `scf.forall` is
///   replaced by `hal.interface.workgroup.id[k] % %orig_numworkgroups`, where
///   `%orig_numworkgroups` is the number of workgroups along `k` that were used
///   before the resolution of the split reduction `scf.forall`. This is same as
///   `hal.interface.workgroup.count[k] / %nsplit`.
/// - All uses of `%iv` is replaced by `hal.interface.workgroup.id[k] /
///   %nsplit`.
/// ```
static LogicalResult
resolveSplitReduceForAll(RewriterBase &rewriter, FunctionOpInterface funcOp,
                         IREE::Codegen::WorkgroupId delinearizeFrom,
                         IREE::Codegen::DispatchConfigOp configOp) {
  Region &body = funcOp.getFunctionBody();
  if (body.empty()) {
    return success();
  }

  SmallVector<scf::ForallOp> splitReductionForAllOps;
  funcOp.walk([&](scf::ForallOp forAllOp) {
    auto mapping = forAllOp.getMapping();
    if (!mapping) {
      return;
    }
    if (failed(IREE::LinalgExt::SplitReductionMappingAttr::verifyAttrList(
            rewriter.getContext(), forAllOp.getLoc(), mapping->getValue(),
            /*emitDiagnosticsErrs =*/false))) {
      return;
    }
    splitReductionForAllOps.push_back(forAllOp);
  });

  if (splitReductionForAllOps.empty()) {
    return lowerSplitReductionModifierOp(rewriter, funcOp, delinearizeFrom,
                                         rewriter.getIndexAttr(1), configOp);
  }

  // For now support only a single split-reduction forall.
  if (splitReductionForAllOps.size() != 1) {
    return funcOp->emitOpError(
        "failed to resolve multiple split-reduction loops");
  }

  scf::ForallOp forallOp = splitReductionForAllOps.front();
  if (forallOp->getNumResults() != 0) {
    return forallOp.emitOpError(
        "cannot resolve for all ops with return values");
  }

  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(forallOp);
  Location loc = forallOp.getLoc();

  // Compute the number of iterations of the split-reduction loop.
  // Since the split-reduction loop will be mapped with one iteration
  // per workgroup, the product of number of iterations for all the ranks
  // is also the number of processors used for split-reduction mapping.
  SmallVector<OpFoldResult> lbs = forallOp.getMixedLowerBound();
  SmallVector<OpFoldResult> ubs = forallOp.getMixedUpperBound();
  SmallVector<OpFoldResult> steps = forallOp.getMixedStep();
  AffineExpr s0, s1, s2;
  bindSymbols(rewriter.getContext(), s0, s1, s2);
  AffineExpr numItersExpr = (s1 - s0).ceilDiv(s2);
  auto numIters =
      llvm::map_to_vector(llvm::zip_equal(lbs, ubs, steps), [&](auto it) {
        OpFoldResult lb = std::get<0>(it), ub = std::get<1>(it),
                     step = std::get<2>(it);
        return affine::makeComposedFoldedAffineApply(
            rewriter, loc, numItersExpr, {lb, ub, step});
      });
  AffineExpr linearizeExpr = s0;
  for (unsigned i = 1, e = lbs.size(); i < e; ++i) {
    AffineExpr s = rewriter.getAffineSymbolExpr(i);
    linearizeExpr = linearizeExpr * s;
  }
  OpFoldResult nSplitProcs = affine::makeComposedFoldedAffineApply(
      rewriter, loc, linearizeExpr, numIters);

  // Lower the splitk-modifier op in the dispatch_config op.
  if (failed(lowerSplitReductionModifierOp(rewriter, funcOp, delinearizeFrom,
                                           nSplitProcs, configOp))) {
    return forallOp->emitOpError("failed to lower split reduction modifier op");
  }

  auto procIdOp = IREE::HAL::InterfaceWorkgroupIDOp::create(
      rewriter, loc, static_cast<unsigned>(delinearizeFrom));
  auto nTotalProcsOp = IREE::HAL::InterfaceWorkgroupCountOp::create(
      rewriter, loc, static_cast<unsigned>(delinearizeFrom));
  OpFoldResult nTotalProcs = nTotalProcsOp.getResult();
  OpFoldResult origNProcs = affine::makeComposedFoldedAffineApply(
      rewriter, loc, s0.floorDiv(s1), {nTotalProcs, nSplitProcs});
  SmallVector<OpFoldResult> basis = numIters;
  basis.push_back(origNProcs);
  auto delinearizeOp = affine::AffineDelinearizeIndexOp::create(
      rewriter, loc, procIdOp.getResult(), basis);

  Value workgroupIdReplacement = delinearizeOp.getResults().back();

  // Check that all uses of `hal.interface.workgroup.id[delinearizeFrom]` are
  // within the `scf.forall` operation.
  auto walkResult = funcOp.walk(
      [&](IREE::HAL::InterfaceWorkgroupIDOp workgroupIdOp) -> WalkResult {
        if (workgroupIdOp.getDimension().getZExtValue() !=
            llvm::to_underlying(delinearizeFrom)) {
          return WalkResult::advance();
        }
        if (workgroupIdOp == procIdOp) {
          return WalkResult::advance();
        }
        for (Operation *user : workgroupIdOp->getUsers()) {
          auto parentForallOp = user->getParentOfType<scf::ForallOp>();
          if (parentForallOp != forallOp) {
            return user->emitOpError("expected all users of `workgroup.id` to "
                                     "be within split reduction scf.forall op");
          }
        }
        rewriter.replaceAllUsesWith(workgroupIdOp, workgroupIdReplacement);
        return WalkResult::advance();
      });
  if (walkResult.wasInterrupted()) {
    return failure();
  }

  auto splitReduceOpProcIds = llvm::map_to_vector(
      delinearizeOp.getResults().drop_back(), llvm::StaticCastTo<OpFoldResult>);
  auto splitReduceMapping = llvm::map_to_vector(
      forallOp.getMapping()->getValue(),
      llvm::CastTo<IREE::LinalgExt::SplitReductionMappingAttr>);

  SmallVector<int64_t> mappingPermutation =
      getMappingPermutation<IREE::LinalgExt::SplitReductionMappingAttr>(
          splitReduceMapping);
  applyPermutationToVector(splitReduceOpProcIds, mappingPermutation);
  applyPermutationToVector(numIters, mappingPermutation);
  SmallVector<bool> generateLoopNests(forallOp.getRank(), false);
  return resolveForAll(rewriter, forallOp, splitReduceOpProcIds, numIters,
                       generateLoopNests);
}

//===---------------------------------------------------------------------===//
// End Resolve `scf.forall` operations
//===---------------------------------------------------------------------===//

// Reconcile workgroup sizes across all translation infos.
static FailureOr<SmallVector<int64_t>> reconcileWorkgroupSize(
    ArrayRef<IREE::Codegen::TranslationInfoAttr> translationInfos) {
  if (translationInfos.empty()) {
    return SmallVector<int64_t>{};
  }
  SmallVector<int64_t> reconciledWorkgroupSize =
      llvm::to_vector(translationInfos.front().getWorkgroupSize());
  for (auto translationInfo : translationInfos.drop_front()) {
    auto workGroupSize = llvm::to_vector(translationInfo.getWorkgroupSize());
    if (workGroupSize != reconciledWorkgroupSize) {
      return failure();
    }
  }
  return reconciledWorkgroupSize;
}

// Reconcile subgroup size across all translation infos.
static FailureOr<int64_t> reconcileSubgroupSize(
    ArrayRef<IREE::Codegen::TranslationInfoAttr> translationInfos) {
  if (translationInfos.empty()) {
    return 0;
  }
  int64_t subgroupSize = translationInfos.front().getSubgroupSize();
  for (auto translationInfo : translationInfos.drop_front()) {
    if (subgroupSize != translationInfo.getSubgroupSize()) {
      return failure();
    }
  }
  return subgroupSize;
}

/// Helper function to retrieve the target-func-attrs value from translation
/// info.
template <typename ConcreteTy>
static ConcreteTy
getTranslationInfoAttrs(IREE::Codegen::TranslationInfoAttr translationInfo,
                        StringRef key) {
  auto translationConfig = translationInfo.getConfiguration();
  if (!translationConfig) {
    return nullptr;
  }
  auto attr = translationConfig.getAs<ConcreteTy>(key);
  if (!attr) {
    return nullptr;
  }
  return attr;
}

void ReconcileTranslationInfoPass::runOnOperation() {
  ModuleOp innerModuleOp = getOperation();

  RewritePatternSet foldLoopPattern(&getContext());
  populateFoldSplitReductionAndWorkgroupMappingLoops(foldLoopPattern);
  if (failed(
          applyPatternsGreedily(innerModuleOp, std::move(foldLoopPattern)))) {
    innerModuleOp.emitOpError(
        "failed to fold split-reduction loop and workgroup mapping loop");
    return signalPassFailure();
  }

  // Get the symbol table of the inner module to lookup exported functions.
  SymbolTable symbolTable(innerModuleOp);

  // Construct the call-graph for the inner module. We traverse this when
  // reconciling translation info.
  CallGraph callGraph(innerModuleOp);

  IRRewriter rewriter(&getContext());

  // Build a map from function name to existing dispatch_config ops.
  DenseMap<StringRef, IREE::Codegen::DispatchConfigOp> configMap;
  for (auto configOp :
       innerModuleOp.getOps<IREE::Codegen::DispatchConfigOp>()) {
    configMap[configOp.getFunctionRef()] = configOp;
  }

  // Collect entry-point functions: public, non-external FunctionOpInterface
  // ops. Collect first to avoid iterator invalidation when we append
  // dispatch_config ops to the module body.
  SmallVector<FunctionOpInterface> rootFuncs;
  for (Operation &op : *innerModuleOp.getBody()) {
    auto funcOp = dyn_cast<FunctionOpInterface>(&op);
    if (!funcOp || funcOp.isExternal()) {
      continue;
    }
    if (funcOp.getVisibility() != SymbolTable::Visibility::Public) {
      continue;
    }
    rootFuncs.push_back(funcOp);
  }

  for (FunctionOpInterface rootFuncOp : rootFuncs) {
    SmallVector<IREE::Codegen::TranslationInfoAttr> translationInfos;
    std::queue<FunctionOpInterface> nodeQueue;
    nodeQueue.push(rootFuncOp);

    llvm::SmallDenseSet<FunctionOpInterface> visitedFunctions;

    // Walk the callgraph from the export root to find all translation info
    // attributes and determine whether they are consistent.
    while (!nodeQueue.empty()) {
      FunctionOpInterface funcOp = nodeQueue.front();
      if (!visitedFunctions.insert(funcOp).second) {
        rootFuncOp.emitOpError(
            "recursive function call in translation info reconciliation");
        return signalPassFailure();
      }

      if (CallGraphNode *node =
              callGraph.lookupNode(&funcOp.getFunctionBody())) {
        for (CallGraphNode::Edge callEdge : *node) {
          if (callEdge.getTarget()->isExternal()) {
            // Skip external calls.
            continue;
          }
          auto calledFunc = callEdge.getTarget()
                                ->getCallableRegion()
                                ->getParentOfType<FunctionOpInterface>();
          nodeQueue.push(calledFunc);
        }
      }
      nodeQueue.pop();

      auto translationInfo = getTranslationInfo(funcOp);
      if (!translationInfo) {
        // No translation info means nothing to reconcile.
        continue;
      }
      translationInfos.push_back(translationInfo);

      // The following is moving the target-func-attrs specification from
      // translation info into the func-like op. This is not the best
      // place to do this, but the intent is after this pass all the
      // lowering configs and translation infos will be deleted.
      auto targetFuncAttrs = getTranslationInfoAttrs<DictionaryAttr>(
          translationInfo, "llvm_func_attrs");
      if (targetFuncAttrs) {
        funcOp->setAttr("llvm_func_attrs", targetFuncAttrs);
      }
      if (auto denormalAttr =
              getTranslationInfoAttrs<IREE::Codegen::DenormalFpMathAttr>(
                  translationInfo,
                  IREE::Codegen::DenormalFpMathAttr::getFP32DictKeyName())) {
        funcOp->setAttr(IREE::Codegen::DenormalFpMathAttr::getFP32DictKeyName(),
                        denormalAttr);
      }
    }

    // A public function with no translation info of its own and no existing
    // dispatch_config is a non-entry-point helper.
    if (!getTranslationInfo(rootFuncOp) &&
        !configMap.contains(rootFuncOp.getName())) {
      continue;
    }

    // Reconcile workgroup sizes.
    FailureOr<SmallVector<int64_t>> reconciledWorkgroupSize =
        reconcileWorkgroupSize(translationInfos);
    if (failed(reconciledWorkgroupSize)) {
      rootFuncOp.emitOpError("failed to reconcile workgroup sizes");
      return signalPassFailure();
    }

    if (reconciledWorkgroupSize->size() > 3) {
      rootFuncOp.emitOpError(
          "reconciled workgroup size is greater than 3 (illegal)");
      return signalPassFailure();
    }

    // Pad workgroup size to 3 dimensions.
    std::array<int64_t, 3> workgroupSize = {1, 1, 1};
    for (auto [index, size] :
         llvm::enumerate(reconciledWorkgroupSize.value())) {
      workgroupSize[index] = size;
    }

    // Reconcile subgroup sizes.
    FailureOr<int64_t> reconciledSubgroupSize =
        reconcileSubgroupSize(translationInfos);
    if (failed(reconciledSubgroupSize)) {
      rootFuncOp.emitOpError("failed to reconcile subgroup size");
      return signalPassFailure();
    }

    int64_t subgroupSize = *reconciledSubgroupSize;
    IntegerAttr subgroupSizeAttr;
    if (subgroupSize != 0) {
      subgroupSizeAttr =
          rewriter.getIntegerAttr(rewriter.getI64Type(), subgroupSize);
    }

    // Find the existing dispatch_config for this function and update its
    // workgroup_size and subgroup_size from the reconciled TranslationInfo.
    // If no dispatch_config exists (e.g. the export had no count region),
    // create one with a stub body to carry the attributes.
    IREE::Codegen::DispatchConfigOp configOp;
    if (configMap.contains(rootFuncOp.getName())) {
      configOp = configMap[rootFuncOp.getName()];
    }

    // If no DispatchConfigOp exists, create one with a body holding a
    // `workgroup_count_from_slice` placeholder.
    if (!configOp) {
      int64_t numWorkloads = 0;
      rootFuncOp.walk([&](IREE::TensorExt::DispatchWorkloadOrdinalOp ord) {
        numWorkloads =
            std::max(numWorkloads, ord.getOrdinal().getSExtValue() + 1);
      });
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointAfter(rootFuncOp);
      Location loc = rootFuncOp.getLoc();
      configOp = IREE::Codegen::DispatchConfigOp::create(
          rewriter, loc, FlatSymbolRefAttr::get(rootFuncOp.getNameAttr()));
      IndexType indexType = rewriter.getIndexType();
      llvm::Repeated<Type> argTypes(numWorkloads, indexType);
      SmallVector<Location> argLocs(numWorkloads, loc);
      Block *block = rewriter.createBlock(&configOp.getBody(), /*insertPt=*/{},
                                          argTypes, argLocs);
      rewriter.setInsertionPointToStart(block);
      auto fromSlice =
          IREE::TensorExt::DispatchWorkgroupCountFromSliceOp::create(
              rewriter, loc, block->getArguments());
      IREE::Codegen::YieldOp::create(rewriter, loc, fromSlice.getResults());
    }
    configOp.setWorkgroupSizeAttr(rewriter.getDenseI64ArrayAttr(workgroupSize));
    if (subgroupSizeAttr) {
      configOp.setSubgroupSizeAttr(subgroupSizeAttr);
    }

    // Resolve workgroup distribution related `scf.forall` ops.
    if (failed(resolveWorkgroupForAll(rewriter, rootFuncOp, distributeAlong))) {
      rootFuncOp.emitOpError(
          "failed to resolve workgroup distribution forall ops");
      return signalPassFailure();
    }

    if (failed(resolveSplitReduceForAll(rewriter, rootFuncOp, distributeAlong,
                                        configOp))) {
      rootFuncOp.emitOpError("failed to resolve split reduction forall ops");
      return signalPassFailure();
    }
  }

  // Erase all the lowering configs and translation infos after we have finished
  // processing all exported functions.
  innerModuleOp->walk([](Operation *op) {
    if (auto funcOp = dyn_cast<FunctionOpInterface>(op)) {
      eraseTranslationInfo(funcOp);
    }
    eraseLoweringConfig(op);
  });
}

} // namespace mlir::iree_compiler
