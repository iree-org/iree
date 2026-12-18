// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===--- ElementwiseOpFusion.cpp --- Pass to fuse elementwise ops --------===//
//
// This pass applies the elementwise operation fusion transformation in Linalg
// with a IREE-custom cost function.
//
//===----------------------------------------------------------------------===//

#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Transforms.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/DispatchCreation/FusionUtils.h"
#include "iree/compiler/DispatchCreation/Passes.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-dispatch-creation-elementwise-op-fusion"

namespace mlir::iree_compiler::DispatchCreation {

#define GEN_PASS_DEF_ELEMENTWISEOPFUSIONPASS
#include "iree/compiler/DispatchCreation/Passes.h.inc"

namespace {
struct ElementwiseOpFusionPass final
    : impl::ElementwiseOpFusionPassBase<ElementwiseOpFusionPass> {
  using Base::Base;
  void runOnOperation() override;
};

struct FuseIntoSplitReduction final : OpRewritePattern<linalg::GenericOp> {
  FuseIntoSplitReduction(MLIRContext *context,
                         linalg::ControlFusionFn controlFn)
      : OpRewritePattern(context), controlFn(std::move(controlFn)) {}

  LogicalResult matchAndRewrite(linalg::GenericOp consumer,
                                PatternRewriter &rewriter) const override {
    auto splitSizes = IREE::LinalgExt::getSplitReductionSizes(consumer);
    if (!splitSizes) {
      return failure();
    }
    for (OpOperand *operand : consumer.getDpsInputOperands()) {
      if (!linalg::areElementwiseOpsFusable(operand) || !controlFn(operand)) {
        continue;
      }
      // Partial reduction tiling needs every output to be a reduction result.
      auto producer = operand->get().getDefiningOp<linalg::GenericOp>();
      if (!linalg::getPreservedProducerResults(producer, consumer, operand)
               .empty()) {
        continue;
      }
      FailureOr<linalg::ElementwiseOpFusionResult> result =
          linalg::fuseElementwiseOps(rewriter, operand);
      if (failed(result)) {
        return failure();
      }
      // The fused op retains the consumer's loop order.
      IREE::LinalgExt::setSplitReductionAttribute(result->fusedOp, *splitSizes);
      rewriter.replaceOp(consumer, result->fusedOp->getResults());
      return success();
    }
    return failure();
  }

private:
  linalg::ControlFusionFn controlFn;
};
} // namespace

template <typename T>
static SmallVector<T> applyProjectedPermutation(const SmallVectorImpl<T> &input,
                                                ArrayRef<int64_t> projPerm) {
  SmallVector<T> result;
  result.reserve(projPerm.size());
  for (int64_t idx : projPerm) {
    result.push_back(input[idx]);
  }
  return result;
}

static bool wouldBroadcastAwayAttentionDimGroup(OpOperand *fusedOperand) {
  Operation *consumer = fusedOperand->getOwner();
  FailureOr<IREE::LinalgExt::AttentionOpDetail> maybeOpInfo =
      TypeSwitch<Operation *, FailureOr<IREE::LinalgExt::AttentionOpDetail>>(
          consumer)
          .Case<IREE::LinalgExt::AttentionOp,
                IREE::LinalgExt::OnlineAttentionOp>([](auto attentionOp) {
            return IREE::LinalgExt::AttentionOpDetail::get(
                attentionOp.getQueryMap(), attentionOp.getKeyMap(),
                attentionOp.getValueMap(), attentionOp.getOutputMap());
          })
          .Default({});
  if (failed(maybeOpInfo)) {
    return false;
  }
  IREE::LinalgExt::AttentionOpDetail opInfo = std::move(*maybeOpInfo);

  auto producer = dyn_cast_if_present<linalg::LinalgOp>(
      fusedOperand->get().getDefiningOp());
  if (!producer || !IREE::LinalgExt::isBroadcastingOp(producer)) {
    return false;
  }

  AffineMap producerInputMap =
      producer.getMatchingIndexingMap(producer.getDpsInputOperand(0));
  AffineMap producerResultMap =
      producer.getMatchingIndexingMap(producer.getDpsInitOperand(0));
  AffineMap consumerInputMap =
      cast<IREE::LinalgExt::LinalgFusionOpInterface>(consumer)
          .getMatchingIndexingMap(fusedOperand);
  AffineMap fusedInputMap =
      producerInputMap.compose(inversePermutation(producerResultMap))
          .compose(consumerInputMap);

  auto broadcastsAwayDimGroup = [&](ArrayRef<int64_t> dims) {
    auto usesAnyDim = [](AffineMap map, ArrayRef<int64_t> dims) {
      return llvm::any_of(map.getResults(), [&](AffineExpr expr) {
        auto dimExpr = dyn_cast<AffineDimExpr>(expr);
        return dimExpr && llvm::any_of(dims, [&](int64_t dim) {
                 return dimExpr.getPosition() == dim;
               });
      });
    };
    return !dims.empty() && usesAnyDim(consumerInputMap, dims) &&
           !usesAnyDim(fusedInputMap, dims);
  };

  SmallVector<ArrayRef<int64_t>> importantDimGroups = {
      opInfo.getBatchDims(), opInfo.getMDims(), opInfo.getK1Dims(),
      opInfo.getK2Dims(), opInfo.getNDims()};
  return llvm::any_of(importantDimGroups, broadcastsAwayDimGroup);
}

//===----------------------------------------------------------------------===//
// GatherFusionPattern
//===----------------------------------------------------------------------===//

// Specific case. The linalg generic implementation of "gather"
// cannot be fused because it there is no producer-consumer
// relationship between the two generics. This is because the indexing
// is not affine (index values come from a tensor).
namespace {
struct GatherFusionPattern final : OpRewritePattern<tensor::ExtractOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(tensor::ExtractOp extractOp,
                                PatternRewriter &rewriter) const override {
    // Check if extractOp is inside a generic op.
    auto consumerOp =
        dyn_cast_if_present<linalg::GenericOp>(extractOp->getParentOp());
    if (!consumerOp) {
      return rewriter.notifyMatchFailure(
          extractOp, "expected extract op to be inside a generic op");
    }

    auto producerOp = extractOp.getTensor().getDefiningOp<linalg::GenericOp>();
    if (!producerOp) {
      return rewriter.notifyMatchFailure(
          consumerOp, "expected extract operand to be a generic op");
    }

    // Check if the producerOp is fusible.
    // Allow bit extend ops or transpose ops.
    bool isBitExtend = IREE::LinalgExt::isBitExtendOp(producerOp);
    bool isTranspose = IREE::LinalgExt::isaTransposeOpInterface(producerOp);
    if (producerOp.getNumResults() != 1 || !isElementwise(producerOp) ||
        (!isBitExtend && !isTranspose)) {
      return rewriter.notifyMatchFailure(producerOp,
                                         "producer op is not fusible");
    }

    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(extractOp);

    auto result = cast<OpResult>(extractOp.getTensor());
    auto resultMap = producerOp.getIndexingMapMatchingResult(result);
    SmallVector<Value> extractOps;
    for (OpOperand &operand : producerOp->getOpOperands()) {
      // A scalar operand is invariant over the iteration space, so there is no
      // index to permute and nothing to extract: the body sees the value
      // itself. Bit width classification ignores non-tensor inputs, so a
      // producer that qualifies here can still have them.
      if (!isa<RankedTensorType>(operand.get().getType())) {
        extractOps.push_back(operand.get());
        continue;
      }
      auto inputMap = producerOp.getMatchingIndexingMap(&operand);
      auto composedMap = inputMap.compose(inversePermutation(resultMap));
      auto perm = llvm::map_to_vector<4>(
          composedMap.getResults(), [](AffineExpr expr) -> int64_t {
            return cast<AffineDimExpr>(expr).getPosition();
          });
      SmallVector<Value, 4> indices = extractOp.getIndices();
      indices = applyProjectedPermutation(indices, perm);
      auto newExtract = tensor::ExtractOp::create(rewriter, extractOp.getLoc(),
                                                  operand.get(), indices);
      extractOps.push_back(newExtract);
    }
    rewriter.cloneRegionBefore(producerOp.getRegion(), consumerOp.getRegion(),
                               consumerOp.getRegion().begin());
    Block &clonedBlock = consumerOp.getRegion().front();

    // Replace `linalg.index` ops with the value of the index from `indices`.
    SmallVector<Value, 4> indices = extractOp.getIndices();
    indices = applyPermutationMap(resultMap, ArrayRef(indices));
    SmallVector<linalg::IndexOp> indexOps(
        clonedBlock.getOps<linalg::IndexOp>());
    for (linalg::IndexOp indexOp : indexOps) {
      rewriter.replaceOp(indexOp, indices[indexOp.getDim()]);
    }
    auto producerTermOp = clonedBlock.getTerminator();

    rewriter.inlineBlockBefore(&clonedBlock, extractOp->getNextNode(),
                               extractOps);

    // Replace the the all references to the original extract result with the
    // result from the inlined producerOp.
    extractOp.getResult().replaceAllUsesWith(producerTermOp->getOperand(0));
    rewriter.eraseOp(producerTermOp);
    rewriter.eraseOp(extractOp);

    return success();
  }
};
} // namespace

void ElementwiseOpFusionPass::runOnOperation() {
  MLIRContext *context = &getContext();

  // Only fuse operations where all uses of the producer are generic
  // operations. If an operation is used in a named op, it will be computed
  // anyway, so the consumers can just use that value.
  linalg::ControlFusionFn fuseElementwiseOpsControlFn =
      [&](OpOperand *fusedOperand) {
        Operation *producer = fusedOperand->get().getDefiningOp();
        Operation *consumer = fusedOperand->getOwner();
        if (!producer || !consumer) {
          return false;
        }

        // If `intraDispatch` is false, make sure that the producer and consumer
        // are outside dispatch.
        if (!intraDispatch &&
            !IREE::Flow::isNonNullAndOutsideDispatch({producer, consumer})) {
          return false;
        }

        // Limit the number of operands to avoid exceeding backend binding
        // limits.
        DenseSet<Value> operands;
        operands.insert(producer->operand_begin(), producer->operand_end());
        operands.insert(consumer->operand_begin(),
                        std::next(consumer->operand_begin(),
                                  fusedOperand->getOperandNumber()));
        operands.insert(std::next(consumer->operand_begin(),
                                  fusedOperand->getOperandNumber() + 1),
                        consumer->operand_end());
        if (operands.size() >= kIreeMaxOperandCount) {
          return false;
        }
        // Likewise for the bytes a dispatch binds. Fusion within a dispatch
        // does not change what the dispatch binds.
        if (!intraDispatch) {
          IREE::Flow::CloneableIntoDispatchOptions cloneOptions;
          cloneOptions.maxDispatchBindingSize = maxDispatchBindingSize;
          if (IREE::Flow::wouldFusionExceedMaxDispatchBindingSize(
                  consumer, producer, cloneOptions)) {
            return false;
          }
        }

        ElementwiseOpsFusabilityOptions options;
        options.fuseMultiReduction = fuseMultiReduction;
        options.fuseTruncateOps = fuseTruncateOps;
        options.fuseBroadcastConsumers = fuseBroadcastOps;
        return areFusableAsElementwiseOps(context, fusedOperand, options);
      };

  RewritePatternSet linalgFusionPatterns(context);
  linalgFusionPatterns.insert<GatherFusionPattern>(context);
  // The intra-dispatch pass runs after split reduction hints are consumed.
  if (!intraDispatch) {
    linalgFusionPatterns.insert<FuseIntoSplitReduction>(
        context, fuseElementwiseOpsControlFn);
  }
  linalg::populateElementwiseOpsFusionPatterns(
      linalgFusionPatterns, [&](OpOperand *operand) {
        return (intraDispatch || !IREE::LinalgExt::getSplitReductionSizes(
                                     operand->getOwner())) &&
               fuseElementwiseOpsControlFn(operand);
      });

  GreedyRewriteConfig rewriteConfig;
  rewriteConfig.setMaxIterations(GreedyRewriteConfig::kNoLimit);
  if (failed(applyPatternsGreedily(
          getOperation(), std::move(linalgFusionPatterns), rewriteConfig))) {
    getOperation()->emitOpError(
        "Failed to fuse elementwise ops with upstream patterns.");
    return signalPassFailure();
  }

  // Try fuse with linalgExt patterns.
  linalg::ControlFusionFn foldTransposeControlFn = [](OpOperand *fusedOperand) {
    Operation *producer = fusedOperand->get().getDefiningOp();
    Operation *consumer = fusedOperand->getOwner();

    if (!IREE::Flow::isNonNullAndOutsideDispatch({producer, consumer})) {
      return false;
    }
    if (wouldBroadcastAwayAttentionDimGroup(fusedOperand)) {
      return false;
    }
    return true;
  };
  RewritePatternSet linalgExtFusionPatterns(context);
  IREE::LinalgExt::populateFuseLinalgExtOpsWithTransposes(
      linalgExtFusionPatterns, foldTransposeControlFn);
  if (failed(applyPatternsGreedily(
          getOperation(), std::move(linalgExtFusionPatterns), rewriteConfig))) {
    getOperation()->emitOpError(
        "Failed to fuse elementwise ops with linalgExt patterns.");
    return signalPassFailure();
  }
}

} // namespace mlir::iree_compiler::DispatchCreation
