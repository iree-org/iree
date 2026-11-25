// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Dialect/Codegen/Transforms/Transforms.h"
#include "iree/compiler/Codegen/Dialect/VectorExt/IR/VectorExtOps.h"
#include "iree/compiler/Codegen/Dialect/VectorExt/Transforms/Transforms.h"
#include "iree/compiler/Codegen/LLVMCPU/LowerContractToSVEMMLA.h"
#include "iree/compiler/Codegen/LLVMCPU/Passes.h"
#include "iree/compiler/Codegen/LLVMCPU/Utils.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ArmNeon/ArmNeonDialect.h"
#include "mlir/Dialect/ArmNeon/Transforms.h"
#include "mlir/Dialect/ArmSVE/IR/ArmSVEDialect.h"
#include "mlir/Dialect/ArmSVE/Transforms/Passes.h"
#include "mlir/Dialect/ArmSVE/Transforms/Transforms.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-llvmcpu-virtual-vector-lowering"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_LLVMCPUVIRTUALVECTORLOWERINGPASS
#include "iree/compiler/Codegen/LLVMCPU/Passes.h.inc"

namespace {

// Returns true if `type` is a row-major contiguous memref. For such memrefs the
// per-dimension form `[i0, ..., i_{k-1} + idx]` and the linearize/delinearize
// form address the same byte for each lane. Identity-layout memrefs (with
// static or dynamic shape) qualify by construction; an explicit strided layout
// qualifies only when its strides form the row-major contiguous sequence,
// which currently requires a static shape.
static bool isRowMajorContiguousMemRef(MemRefType type) {
  if (type.getLayout().isIdentity()) {
    return true;
  }
  return memref::isStaticShapeAndContiguousRowMajor(type);
}

// IREE-local override of upstream `Gather1DToConditionalLoads` (in
// mlir/lib/Dialect/Vector/Transforms/LowerVectorGather.cpp). Registered with
// higher benefit alongside the upstream pattern so that this version takes
// precedence on its target case (a rank > 1 row-major contiguous memref base)
// and the upstream pattern handles every other case.
//
// Upstream emits, per lane, a
// `delinearize(linearize(offsets, shape) + idx, shape)` to produce N-D load
// indices. It recovers the flatten index behavior from vectorization, which
// corrects the indices for strided memrefs. Because the "OOB access" needs to
// take strides into account, and it recovers the logical indices. It is a
// correct form for loading ops. However, it adds additional computation, which
// is not easy to remove, when it is a contiguous memref. For such cases, the
// vector.load -> LLVM dialect lowering linearizes the indices based on the
// strides, which results in the same physical address. Thus, the correction is
// not needed, because we rely on the vector -> LLVM lowering for the fixup.
// From the upstream doc, the value is target specific, so it is hard to
// upstream this "optimization".
// The root cause is the flatten index behavior of vectorization, and it is not
// an easy fix today.
struct ContiguousMemrefGather1DToConditionalLoads
    : OpRewritePattern<vector::GatherOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::GatherOp op,
                                PatternRewriter &rewriter) const override {
    VectorType resultTy = op.getType();
    if (resultTy.getRank() != 1) {
      return rewriter.notifyMatchFailure(op, "unsupported rank");
    }
    if (resultTy.isScalable()) {
      return rewriter.notifyMatchFailure(op, "not a fixed-width vector");
    }

    auto memType = dyn_cast<MemRefType>(op.getBase().getType());
    if (!memType) {
      return rewriter.notifyMatchFailure(op, "non-memref base");
    }
    if (memType.getRank() <= 1) {
      return rewriter.notifyMatchFailure(op, "rank-1 memref handled upstream");
    }
    if (!isRowMajorContiguousMemRef(memType)) {
      return rewriter.notifyMatchFailure(op, "not row-major contiguous");
    }

    Location loc = op.getLoc();
    Type elemTy = resultTy.getElementType();
    VectorType elemVecTy = VectorType::get({1}, elemTy);

    Value condMask = op.getMask();
    Value base = op.getBase();
    Value indexVec = rewriter.createOrFold<arith::IndexCastOp>(
        loc, op.getIndexVectorType().clone(rewriter.getIndexType()),
        op.getIndices());
    auto loadOffsets = llvm::to_vector(op.getOffsets());
    Value lastLoadOffset = loadOffsets.back();

    Value result = op.getPassThru();
    BoolAttr nontemporalAttr = nullptr;
    IntegerAttr alignmentAttr = op.getAlignmentAttr();

    for (int64_t i = 0, e = resultTy.getNumElements(); i < e; ++i) {
      int64_t thisIdx[1] = {i};
      Value condition =
          vector::ExtractOp::create(rewriter, loc, condMask, thisIdx);
      Value index = vector::ExtractOp::create(rewriter, loc, indexVec, thisIdx);
      loadOffsets.back() =
          rewriter.createOrFold<arith::AddIOp>(loc, lastLoadOffset, index);

      auto loadBuilder = [&](OpBuilder &b, Location loc) {
        Value load =
            vector::LoadOp::create(b, loc, elemVecTy, base, loadOffsets,
                                   nontemporalAttr, alignmentAttr);
        int64_t zeroIdx[1] = {0};
        Value extracted = vector::ExtractOp::create(b, loc, load, zeroIdx);
        Value newResult =
            vector::InsertOp::create(b, loc, extracted, result, thisIdx);
        scf::YieldOp::create(b, loc, newResult);
      };
      auto passThruBuilder = [result](OpBuilder &b, Location loc) {
        scf::YieldOp::create(b, loc, result);
      };

      result = scf::IfOp::create(rewriter, loc, condition,
                                 /*thenBuilder=*/loadBuilder,
                                 /*elseBuilder=*/passThruBuilder)
                   .getResult(0);
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};

// Rewrites a scalable vecmat (M = 1) into a 2-row matmul so that the SVE MMLA
// contraction patterns, which need an even M, can lower it: the LHS row and the
// accumulator are broadcast to 2 rows, the contraction is computed on 2 rows,
// and row 0 is kept. This mirrors how the NEON i8mm lowering pads M = 1
// internally. Only the operand types that the enabled MMLA patterns accept are
// rewritten: i8 x i8 -> i32 with K = 8 (`smmla` and friends) and
// bf16 x bf16 -> f32 with K = 4 (`bfmmla`), with an even N of at least 2.
// TODO: Move this into the upstream ArmSVE contraction patterns.
struct PadScalableVecmatForSVEMMLA final
    : OpRewritePattern<vector::ContractionOp> {
  PadScalableVecmatForSVEMMLA(MLIRContext *ctx, bool enableI8, bool enableBf16,
                              PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), enableI8(enableI8),
        enableBf16(enableBf16) {}

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rewriter) const override {
    // The rewrite creates several ops, which a vector.mask region cannot hold.
    if (op.isMasked()) {
      return rewriter.notifyMatchFailure(op, "masked contraction");
    }
    if (op.getKind() != vector::CombiningKind::ADD) {
      return rewriter.notifyMatchFailure(op, "combining kind is not add");
    }
    // The verifier guarantees equal LHS and RHS element types and matching
    // contracted dims.
    VectorType lhsType = op.getLhsType();
    VectorType rhsType = op.getRhsType();
    auto accType = dyn_cast<VectorType>(op.getAccType());
    if (!accType || lhsType.getRank() != 1 || rhsType.getRank() != 2 ||
        accType.getRank() != 1) {
      return rewriter.notifyMatchFailure(op, "not a vecmat");
    }
    if (lhsType.isScalable() || !rhsType.getScalableDims()[0] ||
        rhsType.getScalableDims()[1] || !accType.getScalableDims()[0]) {
      return rewriter.notifyMatchFailure(op, "not a scalable [N]xK RHS");
    }
    MLIRContext *ctx = op.getContext();
    AffineExpr d0, d1;
    bindDims(ctx, d0, d1);
    SmallVector<AffineMap> vecmatMaps = {AffineMap::get(2, 0, {d1}, ctx),
                                         AffineMap::get(2, 0, {d0, d1}, ctx),
                                         AffineMap::get(2, 0, {d0}, ctx)};
    if (op.getIndexingMapsArray() != ArrayRef<AffineMap>(vecmatMaps)) {
      return rewriter.notifyMatchFailure(op, "non-matching indexing maps");
    }
    // The MMLA patterns need an even N of at least 2.
    int64_t n = rhsType.getDimSize(0);
    if (n < 2 || n % 2 != 0) {
      return rewriter.notifyMatchFailure(op, "N is not even");
    }
    Type lhsElt = lhsType.getElementType();
    Type accElt = accType.getElementType();
    int64_t k = lhsType.getDimSize(0);
    bool isI8 = enableI8 && lhsElt.isSignlessInteger(8) &&
                accElt.isSignlessInteger(32) && k == 8;
    bool isBf16 = enableBf16 && lhsElt.isBF16() && accElt.isF32() && k == 4;
    if (!isI8 && !isBf16) {
      return rewriter.notifyMatchFailure(op, "not an MMLA element type or K");
    }

    Location loc = op.getLoc();
    auto lhs2Type = VectorType::get({2, k}, lhsElt);
    auto acc2Type =
        VectorType::get({2, accType.getDimSize(0)}, accElt, {false, true});
    Value lhs2 =
        vector::BroadcastOp::create(rewriter, loc, lhs2Type, op.getLhs());
    Value acc2 =
        vector::BroadcastOp::create(rewriter, loc, acc2Type, op.getAcc());
    AffineExpr m, nd, kd;
    bindDims(ctx, m, nd, kd);
    SmallVector<AffineMap> maps = {AffineMap::get(3, 0, {m, kd}, ctx),
                                   AffineMap::get(3, 0, {nd, kd}, ctx),
                                   AffineMap::get(3, 0, {m, nd}, ctx)};
    auto parallel =
        vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel);
    auto reduction =
        vector::IteratorTypeAttr::get(ctx, vector::IteratorType::reduction);
    auto contract = vector::ContractionOp::create(
        rewriter, loc, lhs2, op.getRhs(), acc2,
        rewriter.getAffineMapArrayAttr(maps),
        rewriter.getArrayAttr({parallel, parallel, reduction}), op.getKind());
    rewriter.replaceOpWithNewOp<vector::ExtractOp>(op, contract.getResult(),
                                                   ArrayRef<int64_t>{0});
    return success();
  }

private:
  bool enableI8;
  bool enableBf16;
};

// Moves an integer extension of a vector below the vector.extract ops that
// read single elements from it, when those extracts are its only users:
//
//   %e = arith.extsi %v : vector<7xi8> to vector<7xi32>
//   %s = vector.extract %e[3] : i32 from vector<7xi32>
// ->
//   %x = vector.extract %v[3] : i8 from vector<7xi8>
//   %s = arith.extsi %x : i8 to i32
//
// The outer-product lowering of an i8 x i8 -> i32 vector.contract extends the
// whole LHS column to i32 and then broadcasts one element per row. On RVV,
// LLVM keeps that LHS in a vector register and rebuilds each broadcast with
// `vrgather.vi`, and it extends the RHS with `vsext.vf4` and accumulates with
// `vmacc.vv` on i32. With the extension moved to the scalars, the LHS
// transfer_read is scalarized into narrow scalar loads, and LLVM folds
// `splat(sext(i8)) * sext(rhs) + acc` into `vsext.vf2` and `vwmacc.vx`
// (i8 -> i16 extension, widening multiply-accumulate into i32).
template <typename ExtOpTy>
struct SinkIntExtBelowScalarExtracts : OpRewritePattern<ExtOpTy> {
  using OpRewritePattern<ExtOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(ExtOpTy extOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<VectorType>(extOp.getIn().getType())) {
      return rewriter.notifyMatchFailure(extOp, "not a vector extension");
    }
    if (extOp->use_empty()) {
      return rewriter.notifyMatchFailure(extOp, "no users");
    }
    SmallVector<vector::ExtractOp> extracts;
    for (Operation *user : extOp->getUsers()) {
      // The extension has a vector result, which can only be the source of a
      // vector.extract (its only vector operand).
      auto extractOp = dyn_cast<vector::ExtractOp>(user);
      if (!extractOp || extractOp.hasDynamicPosition() ||
          isa<VectorType>(extractOp.getType())) {
        return rewriter.notifyMatchFailure(
            extOp, "a user is not a static scalar vector.extract");
      }
      extracts.push_back(extractOp);
    }
    for (vector::ExtractOp extractOp : extracts) {
      rewriter.setInsertionPoint(extractOp);
      Value element =
          vector::ExtractOp::create(rewriter, extractOp.getLoc(), extOp.getIn(),
                                    extractOp.getStaticPosition());
      rewriter.replaceOpWithNewOp<ExtOpTy>(
          extractOp, TypeRange{extractOp.getType()}, ValueRange{element},
          extOp.getProperties(),
          extOp->getDiscardableAttrDictionary().getValue());
    }
    rewriter.eraseOp(extOp);
    return success();
  }
};

// Rewrites a static scalar vector.extract of an unmasked, in-bounds,
// minor-identity vector.transfer_read whose users are all vector.extract ops
// into a scalar load (memref.load or
// tensor.extract) placed at the transfer_read:
//
//   %v = vector.transfer_read %m[%i], %pad {in_bounds = [true]}
//       : memref<?xi8>, vector<7xi8>
//   memref.store %x, %m[%j] : memref<?xi8>
//   %e = vector.extract %v[3] : i8 from vector<7xi8>
// ->
//   %e = memref.load %m[%i + 3] : memref<?xi8>
//   memref.store %x, %m[%j] : memref<?xi8>
//
// This is the upstream RewriteScalarExtractOfTransferRead, except that the
// upstream pattern creates the load at the extract, which observes writes
// between the transfer_read and the extract. SinkIntExtBelowScalarExtracts
// creates such extracts at the users of the extension, so a load must stay at
// the transfer_read, as upstream already does for vector.load
// (ExtractOpFromLoad). Registered with a higher benefit than the upstream
// pattern, which still handles the cases declined here (dynamic positions,
// and memrefs whose element type differs from the extracted scalar type).
struct ScalarExtractOfTransferReadAtRead : OpRewritePattern<vector::ExtractOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(vector::ExtractOp extractOp,
                                PatternRewriter &rewriter) const override {
    auto xferOp = extractOp.getSource().getDefiningOp<vector::TransferReadOp>();
    if (!xferOp) {
      return rewriter.notifyMatchFailure(extractOp, "not a transfer_read");
    }
    if (isa<VectorType>(extractOp.getType()) ||
        extractOp.hasDynamicPosition()) {
      return rewriter.notifyMatchFailure(extractOp,
                                         "not a static scalar extract");
    }
    if (!llvm::all_of(xferOp->getUsers(), [](Operation *user) {
          return isa<vector::ExtractOp>(user);
        })) {
      return rewriter.notifyMatchFailure(extractOp, "non-extract user");
    }
    if (xferOp.getMask() || !xferOp.getPermutationMap().isMinorIdentity() ||
        xferOp.hasOutOfBoundsDim()) {
      return rewriter.notifyMatchFailure(
          extractOp, "masked, permuted or out-of-bounds transfer");
    }
    auto baseType = cast<ShapedType>(xferOp.getBase().getType());
    if (baseType.getElementType() != extractOp.getType()) {
      return rewriter.notifyMatchFailure(
          extractOp, "base element type differs from the extracted type");
    }

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(xferOp);
    Location loc = xferOp.getLoc();
    SmallVector<Value> indices(xferOp.getIndices());
    ArrayRef<int64_t> position = extractOp.getStaticPosition();
    int64_t rankOffset = indices.size() - position.size();
    for (auto [i, offset] : llvm::enumerate(position)) {
      if (offset == 0) {
        continue;
      }
      Value &index = indices[rankOffset + i];
      OpFoldResult newIndex = affine::makeComposedFoldedAffineApply(
          rewriter, loc, rewriter.getAffineSymbolExpr(0) + offset, {index});
      if (auto value = dyn_cast<Value>(newIndex)) {
        index = value;
      } else {
        index = arith::ConstantIndexOp::create(rewriter, loc,
                                               *getConstantIntValue(newIndex));
      }
    }
    Value scalar;
    if (isa<MemRefType>(baseType)) {
      scalar = memref::LoadOp::create(rewriter, loc, xferOp.getBase(), indices);
    } else {
      scalar =
          tensor::ExtractOp::create(rewriter, loc, xferOp.getBase(), indices);
    }
    rewriter.replaceOp(extractOp, scalar);
    return success();
  }
};

class LLVMCPUVirtualVectorLoweringPass
    : public impl::LLVMCPUVirtualVectorLoweringPassBase<
          LLVMCPUVirtualVectorLoweringPass> {
public:
  using Base::Base;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<
        affine::AffineDialect, arith::ArithDialect, linalg::LinalgDialect,
        memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect,
        vector::VectorDialect, arm_neon::ArmNeonDialect, arm_sve::ArmSVEDialect,
        LLVM::LLVMDialect, IREE::Util::UtilDialect>();
  }
  void runOnOperation() override;
};

void LLVMCPUVirtualVectorLoweringPass::runOnOperation() {
  MLIRContext *ctx = &getContext();
  mlir::FunctionOpInterface funcOp = getOperation();

  auto vectorMultiReductionLowering =
      vector::VectorMultiReductionLowering::InnerReduction;
  auto vectorContractLowering = vector::VectorContractLowering::OuterProduct;
  auto vectorTransferSplit =
      llvm::StringSwitch<vector::VectorTransferSplit>(
          splitVectorTransfersTo.getValue())
          .Case("none", vector::VectorTransferSplit::None)
          .Case("linalg-copy", vector::VectorTransferSplit::MemRefCopy)
          .Case("vector-transfers", vector::VectorTransferSplit::VectorTransfer)
          .Default(vector::VectorTransferSplit::None);

  auto vectorTransformOptions =
      vector::VectorTransformsOptions()
          .setVectorTransformsOptions(vectorContractLowering)
          .setVectorMultiReductionLowering(vectorMultiReductionLowering)
          .setVectorTransferSplit(vectorTransferSplit);

  DictionaryAttr targetConfig;
  if (auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(funcOp)) {
    targetConfig = targetAttr.getConfiguration();
  }

  // Target-dependent patterns that run before the vector lowering.
  if (enableArmI8mm || enableArmBf16) {
    // Classic SVE instructions such as smmla and bfmmla are illegal in
    // streaming mode unless the target has FEAT_SME_FA64. With
    // --iree-llvmcpu-force-arm-streaming, every function with scalable
    // vectors runs in streaming mode, so the SVE patterns are not used.
    bool enableSVE = !(targetConfig && isAArch64(targetConfig) &&
                       hasSMEFeature(targetConfig) && isArmStreamingForced() &&
                       !hasFeature(targetConfig, "+sme-fa64"));
    bool enableSVEI8mm = enableArmI8mm && enableSVE;
    bool enableSVEBf16 = enableArmBf16 && enableSVE;

    RewritePatternSet patterns(ctx);
    // The NEON patterns reject scalable vectors and the SVE patterns require
    // them, so both sets can be applied together.
    if (enableArmI8mm) {
      arm_neon::populateLowerContractionToNeonI8MMPatterns(patterns);
    }
    if (enableArmBf16) {
      // Used regardless of --iree-llvmcpu-reassociate-fp-reductions: bfmmla
      // sums the (exact) bf16 products in a different order than a sequential
      // f32 accumulation. The default bf16 mmt4d ukernel also uses bfmmla.
      arm_neon::populateLowerContractionToNeonBFMMLAPatterns(patterns);
    }
    if (enableSVEI8mm) {
      arm_sve::populateLowerContractionToSVEI8MMPatterns(patterns);
    }
    if (enableSVEBf16) {
      // bfmmla numerics: see the NEON bfmmla note above.
      arm_sve::populateLowerContractionToSVEBFMMLAPatterns(patterns);
    }
    if (enableSVEI8mm || enableSVEBf16) {
      patterns.add<PadScalableVecmatForSVEMMLA>(ctx, enableSVEI8mm,
                                                enableSVEBf16,
                                                /*benefit=*/3);
      // Preferred over the upstream SVE patterns and the vecmat padding above:
      // the same SVE MMLA lowering, but with the accumulator layout conversion
      // in hoistable conversions that are lifted out of the reduction loop
      // below. It takes every contraction that the upstream SVE patterns or
      // the padding pattern accept (vecmats directly), so those only remain
      // as a fallback. The NEON patterns handle fixed-width contractions.
      populateLowerContractToSVEMMLAPatterns(patterns, enableSVEI8mm,
                                             enableSVEBf16, /*benefit=*/4);
    }
    // The MMLA patterns replace a contraction with several ops, which a
    // vector.mask region cannot hold. Only rewrite unmasked contractions (and
    // the ops the patterns create); masked ones keep the generic, mask-aware
    // lowering below.
    SmallVector<Operation *> contracts;
    funcOp.walk([&](vector::ContractionOp op) {
      if (!op.isMasked()) {
        contracts.push_back(op);
      }
    });
    (void)applyOpPatternsGreedily(
        contracts, std::move(patterns),
        GreedyRewriteConfig().setStrictness(
            GreedyRewriteStrictness::ExistingAndNewOps));

    if (enableSVEI8mm || enableSVEBf16) {
      // The SVE MMLA lowering reads the RHS as e.g. vector<[8]x8xi8>, whose
      // scalable dim is not trailing and has no LLVM type. Collapse such reads
      // into a 1-D scalable vector (vector<[64]xi8>) followed by a shape_cast,
      // and fold the shape_casts that the MMLA lowering inserts.
      RewritePatternSet storagePatterns(ctx);
      arm_sve::populateLegalizeVectorStoragePatterns(storagePatterns);
      vector::ShapeCastOp::getCanonicalizationPatterns(storagePatterns, ctx);
      (void)applyPatternsGreedily(funcOp, std::move(storagePatterns));
    }
  }

  // Vector lowering: mostly target-independent patterns, plus target-specific
  // patterns that have to interleave with them.
  {
    RewritePatternSet patterns(ctx);
    vector::populateVectorToVectorCanonicalizationPatterns(patterns);

    // Unroll ND transfer_gather/scatter to rank 1, lower contiguous ones to
    // vector.transfer_read/write, lower rank-1 non-contiguous ones to
    // vector.gather/scatter.
    IREE::VectorExt::populateVectorTransferGatherScatterLoweringPatterns(
        patterns);
    IREE::VectorExt::TransferGatherOp::getCanonicalizationPatterns(patterns,
                                                                   ctx);
    IREE::VectorExt::TransferScatterOp::getCanonicalizationPatterns(patterns,
                                                                    ctx);
    IREE::VectorExt::populateLowerTransferGatherScatterToVectorPatterns(
        patterns);

    bool hasRVVVectorExt =
        targetConfig && isRISCV(targetConfig) && hasAnyVFeature(targetConfig);
    // i8 x i8 -> i32 contractions on RVV: the outer-product lowering
    // (populateVectorContractLoweringPatterns below) extends the LHS column and
    // extracts one element per row; SinkIntExtBelowScalarExtracts moves the
    // extension to those elements, and the transfer scalarization
    // (populateScalarVectorTransferLoweringPatterns below, with
    // ScalarExtractOfTransferReadAtRead taking precedence) turns them into
    // scalar loads. The rewrites feed each other, so they share this greedy
    // set; in the target-dependent set above, the extracts would not exist yet.
    if (hasRVVVectorExt) {
      patterns.add<SinkIntExtBelowScalarExtracts<arith::ExtSIOp>,
                   SinkIntExtBelowScalarExtracts<arith::ExtUIOp>>(ctx);
      patterns.add<ScalarExtractOfTransferReadAtRead>(ctx, /*benefit=*/2);
    }

    // RVV should be able to lower most of the gather / scatter with indexed
    // load / store.
    if (!hasRVVVectorExt) {
      vector::populateVectorGatherToConditionalLoadPatterns(patterns);
      // Higher benefit so this takes precedence over the upstream
      // `Gather1DToConditionalLoads` on the contiguous-memref case it targets;
      // upstream still owns every other case (rank-1, scalable, tensor base,
      // non-row-major-contiguous memref).
      patterns.add<ContiguousMemrefGather1DToConditionalLoads>(ctx,
                                                               /*benefit=*/100);
    }
    vector::populateVectorGatherLoweringPatterns(patterns);
    vector::populateVectorContractLoweringPatterns(
        patterns, vectorTransformOptions.vectorContractLowering,
        /*benefit=*/1,
        /*disableOuterProductLowering=*/false);
    // This pattern will transform vector loads whose elements are used in a
    // scalar fashion into scalar loads. This will let scalar loads to be folded
    // into broadcast/arithmetic operations and reduce register pressure.
    vector::populateScalarVectorTransferLoweringPatterns(
        patterns, /*benefit=*/1,
        /*allowMultipleUses=*/!(targetConfig && isAArch64(targetConfig)));
    vector::populateVectorTransferPermutationMapLoweringPatterns(patterns);
    vector::populateVectorMultiReductionReorderPatterns(
        patterns, vectorMultiReductionLowering);
    vector::populateVectorMultiReductionFlatteningPatterns(
        patterns, vectorMultiReductionLowering);
    vector::populateVectorMultiReductionUnrollingPatterns(
        patterns, vectorMultiReductionLowering);
    populateVectorTransferFullPartialPatterns(patterns, vectorTransformOptions);

    // Lower vector-semantics `iree_codegen.inner_tiled` ops (e.g. data-tiled
    // matmul on CPU) the same way we lower other high-level vector ops: unroll
    // any non-unit iter dim, drop the (now-unit) iter domain, then replace the
    // op with the per-intrinsic ops emitted by its kind's
    // `buildUnderlyingOperations` (`llvm.call_intrinsic` for CPU's
    // `IREE::CPU::DataTiledMMAAttr`). Note that the preceding
    // `DropVectorUnitDimsPass` only handles `vector.*` ops; the op-specific
    // `populateDropInnerTiledUnitDimsPatterns` here handles the iter
    // dimensions of `inner_tiled` itself, so they don't conflict.
    IREE::Codegen::populateUnrollInnerTiledPatterns(patterns);
    IREE::Codegen::populateDropInnerTiledUnitDimsPatterns(patterns);
    IREE::Codegen::populateLowerInnerTiledPatterns(patterns,
                                                   skipIntermediateRoundings);

    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }

  // The `inner_tiled` lowering patterns and the SVE MMLA lowering above wrap
  // their per-intrinsic ACC distribute/reassemble in
  // `IREE::Util::HoistableConversionOp` pairs so those conversions can
  // sink/hoist out of any reduction loop wrapping the intrinsic. Hoist them,
  // cancel inverse pairs that meet (e.g. between chained contractions), and
  // inline the conversions that remain, e.g. those of a contraction outside
  // any loop.
  if (failed(IREE::Util::eliminateHoistableConversions(funcOp))) {
    return signalPassFailure();
  }
}
} // namespace
} // namespace mlir::iree_compiler
