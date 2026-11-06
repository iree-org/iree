// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h"
#include "mlir/IR/Builders.h"

namespace mlir::iree_compiler::IREE::Stream {

#define GEN_PASS_DEF_STAGETRANSFERSPASS
#include "iree/compiler/Dialect/Stream/Transforms/Passes.h.inc"

namespace {

// Replaces |transferOp| with a leg into staging owned by |stagingAffinity| and
// a leg out of it, each executing where both of its ends are reachable.
static void stageTransfer(IREE::Stream::AsyncTransferOp transferOp,
                          IREE::Stream::AffinityAttr stagingAffinity) {
  OpBuilder builder(transferOp);
  Location loc = transferOp.getLoc();
  IREE::Stream::AffinityAttr sourceAffinity =
      transferOp.getSourceAffinityAttr();
  IREE::Stream::AffinityAttr targetAffinity =
      transferOp.getTargetAffinityAttr();
  auto stagingType = IREE::Stream::ResourceType::get(
      builder.getContext(), IREE::Stream::Lifetime::Staging);
  auto intoStaging = IREE::Stream::AsyncTransferOp::create(
      builder, loc, stagingType, transferOp.getSource(),
      transferOp.getSourceSize(), transferOp.getSourceSize(), sourceAffinity,
      stagingAffinity);
  intoStaging.setExecutionAffinityAttr(sourceAffinity);
  auto outOfStaging = IREE::Stream::AsyncTransferOp::create(
      builder, loc, transferOp.getResult().getType(), intoStaging.getResult(),
      transferOp.getSourceSize(), transferOp.getResultSize(), stagingAffinity,
      targetAffinity);
  outOfStaging.setExecutionAffinityAttr(targetAffinity);
  transferOp.getResult().replaceAllUsesWith(outOfStaging.getResult());
  transferOp.erase();
}

struct StageTransfersPass final
    : IREE::Stream::impl::StageTransfersPassBase<StageTransfersPass> {
  void runOnOperation() override {
    SmallVector<
        std::pair<IREE::Stream::AsyncTransferOp, IREE::Stream::AffinityAttr>>
        stagedTransfers;
    getOperation().walk([&](IREE::Stream::AsyncTransferOp transferOp) {
      IREE::Stream::AffinityAttr sourceAffinity =
          transferOp.getSourceAffinityAttr();
      IREE::Stream::AffinityAttr targetAffinity =
          transferOp.getTargetAffinityAttr();
      if (transferOp.getExecutionAffinityAttr() || !sourceAffinity ||
          !targetAffinity) {
        return;
      }
      if (IREE::Stream::AffinityAttr stagingAffinity =
              sourceAffinity.getTransferStagingAffinity(targetAffinity,
                                                        transferOp)) {
        stagedTransfers.emplace_back(transferOp, stagingAffinity);
      }
    });
    for (auto [transferOp, stagingAffinity] : stagedTransfers) {
      stageTransfer(transferOp, stagingAffinity);
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler::IREE::Stream
