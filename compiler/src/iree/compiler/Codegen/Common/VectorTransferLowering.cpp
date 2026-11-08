// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <utility>

#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Encoding/Utils/ElementPackingUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/DataLayout.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-codegen-vector-transfer-lowering"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_VECTORTRANSFERLOWERINGPASS
#include "iree/compiler/Codegen/Common/Passes.h.inc"

namespace {
class VectorTransferLoweringPass final
    : public impl::VectorTransferLoweringPassBase<VectorTransferLoweringPass> {
public:
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }
  void runOnOperation() override;
};

static bool isPackedSubByteMemRef(Type type) {
  return isa<MemRefType>(type) &&
         getPackedElementsPerByte(cast<ShapedType>(type)).has_value();
}

static bool hasPackedSubByteMemRefs(FunctionOpInterface funcOp) {
  WalkResult result = funcOp.walk([](Operation *op) {
    if (llvm::any_of(op->getOperandTypes(), isPackedSubByteMemRef) ||
        llvm::any_of(op->getResultTypes(), isPackedSubByteMemRef)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted() ||
         llvm::any_of(funcOp.getArgumentTypes(), isPackedSubByteMemRef);
}

// The conjunction of two leading-box masks is the box of the per-dimension
// minimum bounds; one create_mask keeps the mask readable by narrow-type
// emulation.
struct ComposeCreateMaskAnd final : OpRewritePattern<arith::AndIOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(arith::AndIOp op,
                                PatternRewriter &rewriter) const override {
    auto lhs = op.getLhs().getDefiningOp<vector::CreateMaskOp>();
    auto rhs = op.getRhs().getDefiningOp<vector::CreateMaskOp>();
    if (!lhs || !rhs) {
      return rewriter.notifyMatchFailure(op, "expected two leading-box masks");
    }
    SmallVector<Value> bounds;
    for (auto [a, b] : llvm::zip_equal(lhs.getOperands(), rhs.getOperands())) {
      bounds.push_back(
          rewriter.createOrFold<arith::MinSIOp>(op.getLoc(), a, b));
    }
    rewriter.replaceOpWithNewOp<vector::CreateMaskOp>(op, lhs.getType(),
                                                      bounds);
    return success();
  }
};

// Materializes the masks of out-of-bounds transfers without lowering any
// create_mask: the patterns see only the transfers that exist now.
static LogicalResult materializeTransferMasks(FunctionOpInterface funcOp) {
  SmallVector<Operation *> transfers;
  funcOp.walk([&](VectorTransferOpInterface op) {
    transfers.push_back(op.getOperation());
  });
  MLIRContext *ctx = funcOp.getContext();
  {
    RewritePatternSet patterns(ctx);
    vector::populateVectorMaskMaterializationPatterns(
        patterns, /*force32BitVectorIndices=*/true);
    if (failed(applyOpPatternsGreedily(
            transfers, std::move(patterns),
            GreedyRewriteConfig().setStrictness(
                GreedyRewriteStrictness::ExistingOps)))) {
      return failure();
    }
  }
  RewritePatternSet patterns(ctx);
  patterns.add<ComposeCreateMaskAnd>(ctx);
  return applyPatternsGreedily(funcOp, std::move(patterns));
}

// Returns true if narrow-type emulation can compress `mask` to whole bytes.
static bool isCompressibleMask(Value mask) {
  Operation *op = mask.getDefiningOp();
  while (auto extractOp = dyn_cast_if_present<vector::ExtractOp>(op)) {
    op = extractOp.getSource().getDefiningOp();
  }
  return isa_and_present<vector::CreateMaskOp, vector::ConstantMaskOp,
                         arith::ConstantOp>(op);
}

void VectorTransferLoweringPass::runOnOperation() {
  MLIRContext *ctx = &getContext();
  mlir::FunctionOpInterface funcOp = getOperation();

  // Flatten contiguous trailing dims of multi-dim transfers when the trailing
  // dim is narrower than the target's natural word (the pointer size), so a
  // packed `<16x2xbf16>` (32-bit innermost) lowers to one wide load instead
  // of 16 narrow loads the rank reduction below would reassemble with a
  // chain of shuffles. Sub-word loads in bulk are uniformly pathological;
  // word-and-up loads (`<2xf32>` ... `<16xf32>`) are already fine and
  // flattening *them* fuses register-sized rows into an oversized 1-D
  // transfer + a `vector.shape_cast` re-split (extracts), regressing whole-
  // model .vmfb size for no benefit. This is *not* `native_vector_size`:
  // that is the *widest* useful vector, not the smallest non-pathological
  // load.
  unsigned pointerBits = 64;
  if (auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(funcOp)) {
    if (auto attr =
            targetAttr.getConfiguration().getAs<StringAttr>("data_layout")) {
      if (!attr.getValue().empty()) {
        pointerBits = llvm::DataLayout(attr.getValue()).getPointerSizeInBits();
      }
    }
  }
  {
    RewritePatternSet patterns(ctx);
    vector::populateFlattenVectorTransferPatterns(patterns, pointerBits);
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      return signalPassFailure();
    }
  }

  // Masks on packed sub-byte memrefs stay structured so narrow-type emulation
  // can compress them to whole bytes.
  bool lowerCreateMask =
      !(preserveSubByteMasks && hasPackedSubByteMemRefs(funcOp));
  if (!lowerCreateMask) {
    if (failed(materializeTransferMasks(funcOp))) {
      return signalPassFailure();
    }
  }

  RewritePatternSet patterns(ctx);
  if (lowerCreateMask) {
    // Explicitly materialize the mask on transfer_read/transfer_write.
    // Assume we don't have 4 GB vectors.
    vector::populateVectorMaskMaterializationPatterns(
        patterns, /*force32BitVectorIndices=*/true);
  }
  vector::populateVectorTransferLoweringPatterns(patterns,
                                                 /*maxTransferRank=*/1);
  auto vectorTransferToSCFOptions =
      VectorTransferToSCFOptions().enableFullUnroll();
  if (enableScalableLowerings) {
    vectorTransferToSCFOptions.enableLowerScalable();
  }

  populateVectorToSCFConversionPatterns(patterns, vectorTransferToSCFOptions);
  if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
    return signalPassFailure();
  }
  if (lowerCreateMask) {
    return;
  }

  // Unrolling leaves 1-D transfers past the end of a row; they take masks and
  // lower like the transfers that existed before.
  if (failed(materializeTransferMasks(funcOp))) {
    return signalPassFailure();
  }
  {
    RewritePatternSet transferPatterns(ctx);
    vector::populateVectorTransferLoweringPatterns(transferPatterns,
                                                   /*maxTransferRank=*/1);
    if (failed(applyPatternsGreedily(funcOp, std::move(transferPatterns)))) {
      return signalPassFailure();
    }
  }

  // Masked accesses to packed sub-byte memrefs whose mask narrow-type
  // emulation cannot compress are done lane by lane.
  SmallVector<Operation *> laneByLane;
  funcOp.walk([&](Operation *op) {
    auto [base, mask] =
        TypeSwitch<Operation *, std::pair<Value, Value>>(op)
            .Case<vector::MaskedLoadOp, vector::MaskedStoreOp>(
                [](auto maskedOp) {
                  return std::make_pair(maskedOp.getBase(), maskedOp.getMask());
                })
            .Default(
                [](Operation *) { return std::make_pair(Value(), Value()); });
    if (base && isPackedSubByteMemRef(base.getType()) &&
        !isCompressibleMask(mask)) {
      laneByLane.push_back(op);
    }
  });
  if (laneByLane.empty()) {
    return;
  }
  RewritePatternSet lanePatterns(ctx);
  vector::populateVectorMaskedLoadStoreEmulationPatterns(lanePatterns);
  if (failed(
          applyOpPatternsGreedily(laneByLane, std::move(lanePatterns),
                                  GreedyRewriteConfig().setStrictness(
                                      GreedyRewriteStrictness::ExistingOps)))) {
    signalPassFailure();
  }
}
} // namespace
} // namespace mlir::iree_compiler
