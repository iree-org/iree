// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/LLVMCPU/LowerContractToSVEMMLA.h"

#include <numeric>
#include <optional>
#include <string>

#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ArmSVE/IR/ArmSVEDialect.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"

namespace mlir::iree_compiler {

namespace {

// Returns the i8 value that `v` extends to i32 with an `Op` (`arith.extsi` or
// `arith.extui`). A plain i8 value counts as an implicit sign extension, as in
// `vector.contract`.
template <typename Op>
static std::optional<Value> getI8ExtOperand(Value v) {
  static_assert(llvm::is_one_of<Op, arith::ExtSIOp, arith::ExtUIOp>::value,
                "expected arith.extsi or arith.extui");
  auto extOp = v.getDefiningOp<Op>();
  if (!extOp) {
    if constexpr (std::is_same_v<Op, arith::ExtSIOp>) {
      if (getElementTypeOrSelf(v.getType()).isSignlessInteger(8)) {
        return v;
      }
    }
    return std::nullopt;
  }
  if (!getElementTypeOrSelf(extOp.getIn().getType()).isSignlessInteger(8) ||
      !getElementTypeOrSelf(extOp.getType()).isSignlessInteger(32)) {
    return std::nullopt;
  }
  return extOp.getIn();
}

enum class MMLAKind { SignedInt, UnsignedInt, MixedInt, Bfloat };

/// Lowers a scalable contraction to SVE MMLA instructions. This is a port of
/// the upstream ArmSVE `vector.contract` to MMLA lowering
/// (mlir/lib/Dialect/ArmSVE/Transforms/LowerContractToSVEPatterns.cpp), with
/// two differences:
///
/// 1. The accumulator conversion is wrapped in `util.hoistable_conversion`
///    ops. The MMLA instructions use an accumulator layout in which each
///    128-bit segment holds a 2x2 sub-tile, while `vector.contract` uses a
///    row-major `vector<Mx[N]>`. Converting into that layout (interleave of row
///    pairs) and back (deinterleave) on every reduction step costs about one
///    permute per MMLA. With the conversions marked as mutual inverses,
///    `eliminateHoistableConversions` moves them out of the loop that carries
///    the accumulator, which then carries the MMLA sub-tiles directly, as the
///    hand-written NEON ukernels do.
/// 2. Vecmats (M = 1, as in decode) are accepted directly and computed on two
///    identical rows, so their accumulator conversion is hoistable too.
///
/// Matched contractions (kind add), with K = 8 for i8 and K = 4 for bf16:
///   matmul: (m, k), (n, k) -> (m, n): vector<MxK>, vector<[N]xK>,
///           vector<Mx[N]>, with M and N even;
///   vecmat: (k), (n, k) -> (n): vector<K>, vector<[N]xK>, vector<[N]>,
///           with N even.
/// i8 operands may be sign- or zero-extended to i32 (`smmla`, `ummla`,
/// `usmmla`); bf16 operands accumulate into f32 (`bfmmla`).
class LowerContractToSVEMMLAPattern final
    : public OpRewritePattern<vector::ContractionOp> {
public:
  LowerContractToSVEMMLAPattern(MLIRContext *ctx, bool enableI8,
                                bool enableBf16, PatternBenefit benefit)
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
    MLIRContext *ctx = op.getContext();
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    bool isVecmat = false;
    if (maps == SmallVector<AffineMap>{
                    AffineMap::getMultiDimMapWithTargets(3, {0, 2}, ctx),
                    AffineMap::getMultiDimMapWithTargets(3, {1, 2}, ctx),
                    AffineMap::getMultiDimMapWithTargets(3, {0, 1}, ctx)}) {
      isVecmat = false;
    } else if (maps == SmallVector<AffineMap>{
                           AffineMap::getMultiDimMapWithTargets(2, {1}, ctx),
                           AffineMap::getMultiDimMapWithTargets(2, {0, 1}, ctx),
                           AffineMap::getMultiDimMapWithTargets(2, {0}, ctx)}) {
      isVecmat = true;
    } else {
      return rewriter.notifyMatchFailure(op, "not a matmul or vecmat");
    }

    // Check the shapes: a fixed MxK (or K) LHS, a scalable [N]xK RHS and a
    // Mx[N] (or [N]) accumulator.
    VectorType lhsType = op.getLhsType();
    VectorType rhsType = op.getRhsType();
    auto accType = dyn_cast<VectorType>(op.getAccType());
    if (!accType || lhsType.isScalable() || rhsType.getRank() != 2 ||
        !rhsType.getScalableDims()[0] || rhsType.getScalableDims()[1]) {
      return rewriter.notifyMatchFailure(op, "not a scalable [N]xK RHS");
    }
    // The replacement accumulator is built with a scalable N dim, so the
    // accumulator must have one too.
    SmallVector<bool> accScalableDims =
        isVecmat ? SmallVector<bool>{true} : SmallVector<bool>{false, true};
    if (ArrayRef<bool>(accType.getScalableDims()) !=
        ArrayRef<bool>(accScalableDims)) {
      return rewriter.notifyMatchFailure(op, "accumulator N is not scalable");
    }
    int64_t m = isVecmat ? 1 : lhsType.getDimSize(0);
    int64_t n = rhsType.getDimSize(0);
    int64_t k = rhsType.getDimSize(1);
    if (lhsType.getShape().back() != k || n % 2 != 0 ||
        (!isVecmat && m % 2 != 0)) {
      return rewriter.notifyMatchFailure(op, "M or N is odd");
    }

    // Check the element types and pick the MMLA instruction.
    Type accElemType = accType.getElementType();
    MMLAKind kind;
    bool swapOperands = false;
    Value lhs, rhs;
    if (enableI8 && k == 8 && accElemType.isSignlessInteger(32)) {
      kind = MMLAKind::SignedInt;
      std::optional<Value> maybeLhs =
          getI8ExtOperand<arith::ExtSIOp>(op.getLhs());
      if (!maybeLhs) {
        kind = MMLAKind::UnsignedInt;
        maybeLhs = getI8ExtOperand<arith::ExtUIOp>(op.getLhs());
      }
      if (!maybeLhs) {
        return rewriter.notifyMatchFailure(op, "LHS is not an extended i8");
      }
      std::optional<Value> maybeRhs =
          getI8ExtOperand<arith::ExtSIOp>(op.getRhs());
      if (maybeRhs) {
        if (kind == MMLAKind::UnsignedInt) {
          kind = MMLAKind::MixedInt;
        }
      } else {
        // There is no "summla": swap the operands of `usmmla` and transpose
        // the 2x2 accumulator sub-tiles instead.
        if (kind == MMLAKind::SignedInt) {
          kind = MMLAKind::MixedInt;
          swapOperands = true;
        }
        maybeRhs = getI8ExtOperand<arith::ExtUIOp>(op.getRhs());
      }
      if (!maybeRhs) {
        return rewriter.notifyMatchFailure(op, "RHS is not an extended i8");
      }
      lhs = *maybeLhs;
      rhs = *maybeRhs;
    } else if (enableBf16 && k == 4 && accElemType.isF32() &&
               lhsType.getElementType().isBF16() &&
               rhsType.getElementType().isBF16()) {
      kind = MMLAKind::Bfloat;
      lhs = op.getLhs();
      rhs = op.getRhs();
    } else {
      return rewriter.notifyMatchFailure(op, "not an MMLA element type or K");
    }

    Location loc = op.getLoc();
    Type operandElemType = getElementTypeOrSelf(lhs.getType());
    int64_t numOperandSubTileElts =
        128 / operandElemType.getIntOrFloatBitWidth();
    auto flatOperandType =
        VectorType::get({numOperandSubTileElts}, operandElemType, {true});

    // LHS: one <2xK> sub-tile per pair of rows, replicated to fill a scalable
    // vector. A vecmat uses its single row twice.
    SmallVector<Value> lhsTiles;
    SmallVector<int64_t> lhsShuffleIdx(2 * k);
    std::iota(lhsShuffleIdx.begin(), lhsShuffleIdx.end(), 0);
    for (int64_t i = 0; i < std::max<int64_t>(m, 2); i += 2) {
      Value r0 = lhs;
      Value r1 = lhs;
      if (!isVecmat) {
        r0 = vector::ExtractOp::create(rewriter, loc, lhs, i);
        r1 = vector::ExtractOp::create(rewriter, loc, lhs, i + 1);
      }
      Value t = vector::ShuffleOp::create(rewriter, loc, r0, r1, lhsShuffleIdx);
      Value s = vector::ScalableInsertOp::create(
          rewriter, loc, t,
          ub::PoisonOp::create(rewriter, loc, flatOperandType), 0);
      lhsTiles.push_back(arm_sve::DupQLaneOp::create(rewriter, loc, s, 0));
    }

    // RHS: flatten <[N]xK> to <[N*K]> and take the <Kx[2]> sub-tiles.
    auto flatRhsTileType =
        VectorType::get({n * k}, operandElemType, /*scalableDims=*/{true});
    Value flatRhs =
        vector::ShapeCastOp::create(rewriter, loc, flatRhsTileType, rhs);
    SmallVector<Value> rhsTiles;
    for (int64_t j = 0; j < n; j += 2) {
      rhsTiles.push_back(vector::ScalableExtractOp::create(
          rewriter, loc, flatOperandType, flatRhs, j * k));
    }

    // ACC: convert to the MMLA sub-tile layout and back inside a pair of
    // hoistable conversions. The layout depends on whether the sub-tiles are
    // transposed (swapped operands) and on whether the accumulator is a vecmat
    // row, so each variant has its own pair of tags.
    //
    // The vecmat conversions are only inverses on the tiles this pattern
    // produces: to_tiles duplicates the accumulator row into both rows of each
    // sub-tile, and from_tiles keeps row 0 and drops row 1. Since the LHS row
    // is duplicated too, both rows of every vecmat tile stay equal through
    // any chain of MMLAs, so a from_tiles/to_tiles pair that is cancelled
    // between two contractions or across loop iterations loses nothing.
    std::string tagBase = "sve_mmla_acc";
    if (swapOperands) {
      tagBase += "_transposed";
    }
    if (isVecmat) {
      tagBase += "_vecmat";
    }
    std::string toTilesTag = tagBase + "_to_tiles";
    std::string fromTilesTag = tagBase + "_from_tiles";

    int64_t numRowPairs = std::max<int64_t>(m, 2) / 2;
    auto subTileAccType = VectorType::get({4}, accElemType, {true});
    auto accRowType = VectorType::get({n}, accElemType, {true});
    auto accRowX2Type = VectorType::get({2 * n}, accElemType, {true});
    auto accRowI64Type =
        VectorType::get({n / 2}, rewriter.getI64Type(), {true});
    auto accRowX2I64Type = VectorType::get({n}, rewriter.getI64Type(), {true});

    auto toTiles = IREE::Util::HoistableConversionOp::create(
        rewriter, loc, toTilesTag, fromTilesTag, ValueRange{op.getAcc()},
        [&](OpBuilder &b, Location loc, ValueRange args) {
          SmallVector<Value> tiles;
          for (int64_t i = 0; i < numRowPairs; ++i) {
            Value r0 = args[0];
            Value r1 = args[0];
            if (!isVecmat) {
              r0 = vector::ExtractOp::create(b, loc, args[0], 2 * i);
              r1 = vector::ExtractOp::create(b, loc, args[0], 2 * i + 1);
            }
            Value rowPair;
            if (swapOperands) {
              // Interleave elements: each 2x2 sub-tile is transposed.
              rowPair = vector::InterleaveOp::create(b, loc, r0, r1);
            } else {
              // Interleave pairs of elements: each 2x2 sub-tile becomes 4
              // consecutive elements.
              Value r0I64 =
                  vector::BitCastOp::create(b, loc, accRowI64Type, r0);
              Value r1I64 =
                  vector::BitCastOp::create(b, loc, accRowI64Type, r1);
              Value interleaved =
                  vector::InterleaveOp::create(b, loc, r0I64, r1I64);
              rowPair =
                  vector::BitCastOp::create(b, loc, accRowX2Type, interleaved);
            }
            for (int64_t j = 0; j < n; j += 2) {
              tiles.push_back(vector::ScalableExtractOp::create(
                  b, loc, subTileAccType, rowPair, j * 2));
            }
          }
          return tiles;
        });

    SmallVector<Value> outTiles;
    for (int64_t i = 0; i < numRowPairs; ++i) {
      for (int64_t j = 0; j < n / 2; ++j) {
        Value acc = toTiles.getResult(i * n / 2 + j);
        Value lhsTile = lhsTiles[i];
        Value rhsTile = rhsTiles[j];
        if (swapOperands) {
          std::swap(lhsTile, rhsTile);
        }
        outTiles.push_back(
            createMMLA(rewriter, loc, kind, acc, lhsTile, rhsTile));
      }
    }

    auto fromTiles = IREE::Util::HoistableConversionOp::create(
        rewriter, loc, fromTilesTag, toTilesTag, outTiles,
        [&](OpBuilder &b, Location loc, ValueRange args) {
          Value result;
          if (!isVecmat) {
            result = ub::PoisonOp::create(b, loc, accType);
          }
          for (int64_t i = 0; i < numRowPairs; ++i) {
            Value rowPair = ub::PoisonOp::create(b, loc, accRowX2Type);
            for (int64_t j = 0; j < n / 2; ++j) {
              rowPair = vector::ScalableInsertOp::create(
                  b, loc, args[i * n / 2 + j], rowPair, j * 4);
            }
            Value out0, out1;
            if (swapOperands) {
              auto deinterleaved =
                  vector::DeinterleaveOp::create(b, loc, rowPair);
              out0 = deinterleaved.getResultEven();
              out1 = deinterleaved.getResultOdd();
            } else {
              Value rowPairI64 =
                  vector::BitCastOp::create(b, loc, accRowX2I64Type, rowPair);
              auto deinterleaved =
                  vector::DeinterleaveOp::create(b, loc, rowPairI64);
              out0 = vector::BitCastOp::create(b, loc, accRowType,
                                               deinterleaved.getResultEven());
              if (!isVecmat) {
                out1 = vector::BitCastOp::create(b, loc, accRowType,
                                                 deinterleaved.getResultOdd());
              }
            }
            if (isVecmat) {
              // Both rows hold the same values; keep row 0.
              result = out0;
              break;
            }
            result = vector::InsertOp::create(b, loc, out0, result, 2 * i);
            result = vector::InsertOp::create(b, loc, out1, result, 2 * i + 1);
          }
          return SmallVector<Value>{result};
        });

    rewriter.replaceOp(op, fromTiles.getResults());
    return success();
  }

private:
  static Value createMMLA(OpBuilder &b, Location loc, MMLAKind kind, Value acc,
                          Value lhs, Value rhs) {
    Type resultType = acc.getType();
    switch (kind) {
    case MMLAKind::SignedInt:
      return arm_sve::SmmlaOp::create(b, loc, resultType, acc, lhs, rhs);
    case MMLAKind::UnsignedInt:
      return arm_sve::UmmlaOp::create(b, loc, resultType, acc, lhs, rhs);
    case MMLAKind::MixedInt:
      return arm_sve::UsmmlaOp::create(b, loc, resultType, acc, lhs, rhs);
    case MMLAKind::Bfloat:
      return arm_sve::BfmmlaOp::create(b, loc, resultType, acc, lhs, rhs);
    }
    llvm_unreachable("unhandled MMLA kind");
  }

  bool enableI8;
  bool enableBf16;
};

} // namespace

void populateLowerContractToSVEMMLAPatterns(RewritePatternSet &patterns,
                                            bool enableI8, bool enableBf16,
                                            PatternBenefit benefit) {
  if (!enableI8 && !enableBf16) {
    return;
  }
  patterns.add<LowerContractToSVEMMLAPattern>(patterns.getContext(), enableI8,
                                              enableBf16, benefit);
}

} // namespace mlir::iree_compiler
