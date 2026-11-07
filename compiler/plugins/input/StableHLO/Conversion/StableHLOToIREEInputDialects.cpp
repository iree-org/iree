// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Implements IREE-specific logic for lowering StableHLO dialect to
// IREE dialects: Linalg, Arith, Math, Tensor, Util, ML Program, etc.

#include <type_traits>

#include "compiler/plugins/input/StableHLO/Conversion/LegalizeToLinalgUtils.h"
#include "compiler/plugins/input/StableHLO/Conversion/PassDetail.h"
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/Rewriters.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOHALUtils.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSignatureMetadata.h"
#include "compiler/plugins/input/StableHLO/Conversion/StableHLOSynchronousTokens.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Utils/ConversionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MLProgram/IR/MLProgram.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/conversions/linalg/transforms/LegalizeToLinalgUtils.h"
#include "stablehlo/conversions/linalg/transforms/Rewriters.h"
#include "stablehlo/conversions/linalg/transforms/TypeConversion.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_CONVERTSTABLEHLOTOIREEINPUTDIALECTS
#include "compiler/plugins/input/StableHLO/Conversion/Passes.h.inc"

namespace {

// Keep low-precision dot inputs in their storage type, accumulate in f32, and
// round only the completed contraction. Rounding every partial sum to the
// result type loses contributions before cancellation, including with HIGHEST
// precision. Explicit algorithms own their accumulation contract and are
// handled separately. For example: dot(bf16, bf16) -> bf16 becomes
// convert(dot(bf16, bf16) -> f32).
template <typename DotOpTy>
struct WidenDotAccumulation final : OpConversionPattern<DotOpTy> {
  using OpConversionPattern<DotOpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(DotOpTy op, typename DotOpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType || !(resultType.getElementType().isF16() ||
                         resultType.getElementType().isBF16())) {
      return rewriter.notifyMatchFailure(op, "expected f16 or bf16 result");
    }
    if constexpr (std::is_same_v<DotOpTy, mlir::stablehlo::DotGeneralOp>) {
      if (op.getAlgorithm()) {
        return rewriter.notifyMatchFailure(op,
                                           "explicit accumulation algorithm");
      }
    }
    auto wideType = resultType.clone(rewriter.getF32Type());
    auto wideDot = DotOpTy::create(
        rewriter, op.getLoc(), TypeRange{wideType}, adaptor.getOperands(),
        op.getProperties(), op->getDiscardableAttrDictionary().getValue());
    rewriter.replaceOpWithNewOp<mlir::stablehlo::ConvertOp>(
        op, resultType, wideDot.getResult());
    return success();
  }
};

/// Converts stablehlo.concatenate operation to extract_slice ops + insert_slice
/// ops. mlir::stablehlo::populateStablehloToLinalgConversionPatterns provides a
/// lowering to linalg using SCF that has numerics issues when run through IREE,
/// so we use this lowering instead with a higher pattern benefit.
struct ConcatenateOpConversion final
    : OpConversionPattern<mlir::stablehlo::ConcatenateOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::ConcatenateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "expected ranked output");
    }

    Location loc = op.getLoc();
    uint64_t dim = op.getDimension();
    int64_t rank = resultType.getRank();
    SmallVector<Value, 3> offsets;
    SmallVector<Value, 3> sizes;
    SmallVector<Value, 3> strides;

    for (int64_t i = 0; i < rank; ++i) {
      offsets.push_back(arith::ConstantIndexOp::create(rewriter, loc, 0));
      sizes.push_back(rewriter.createOrFold<tensor::DimOp>(
          loc, adaptor.getOperands()[0], i));
      strides.push_back(arith::ConstantIndexOp::create(rewriter, loc, 1));
    }

    Value resultDimSize = arith::ConstantIndexOp::create(rewriter, loc, 0);
    for (Value arg : adaptor.getOperands()) {
      auto size = rewriter.createOrFold<tensor::DimOp>(loc, arg, dim);
      resultDimSize =
          rewriter.createOrFold<arith::AddIOp>(loc, resultDimSize, size);
    }
    sizes[dim] = resultDimSize;

    SmallVector<Value> dynamicSizes;
    for (int64_t i = 0; i < rank; ++i) {
      if (resultType.isDynamicDim(i)) {
        dynamicSizes.push_back(sizes[i]);
      }
    }
    Value result =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);

    auto toOpFoldResult = [](Value v) -> OpFoldResult {
      auto op = v.getDefiningOp<arith::ConstantIndexOp>();
      if (!op) {
        return v;
      }
      return op.getValue();
    };

    Value accBound = arith::ConstantIndexOp::create(rewriter, loc, 0);
    for (Value arg : adaptor.getOperands()) {
      offsets[dim] = accBound;
      // An operand may be static where another is dynamic.
      for (int64_t i = 0; i < rank; ++i) {
        sizes[i] = rewriter.createOrFold<tensor::DimOp>(loc, arg, i);
      }
      result = tensor::InsertSliceOp::create(
          rewriter, loc, arg, result,
          llvm::map_to_vector(offsets, toOpFoldResult),
          llvm::map_to_vector(sizes, toOpFoldResult),
          llvm::map_to_vector(strides, toOpFoldResult));
      accBound = arith::AddIOp::create(rewriter, loc, accBound, sizes[dim]);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Creates coefficients based on DFT definition, see
/// https://en.wikipedia.org/wiki/Discrete_Fourier_transform.
Value getDFTMatmulCoeff(OpBuilder b, Location loc, RankedTensorType matrixType,
                        bool isRealPart) {
  // scale = 2 * pi / N
  double scale = 2 * M_PI / matrixType.getDimSize(0);

  SmallVector<Attribute> values;
  assert(matrixType.getRank() == 2 && "expected 2D matrix");
  for (auto i : llvm::seq<unsigned>(0, matrixType.getDimSize(0))) {
    for (auto j : llvm::seq<unsigned>(0, matrixType.getDimSize(1))) {
      double v = scale * i * j;
      if (isRealPart) {
        v = cos(v);
      } else {
        v = -sin(v);
      }
      values.push_back(b.getF32FloatAttr(v));
    }
  }
  return arith::ConstantOp::create(
      b, loc, matrixType, DenseFPElementsAttr::get(matrixType, values));
}

Value createLinalgMatmulOnTensors(OpBuilder b, Location loc,
                                  RankedTensorType resultType, Value lhs,
                                  Value rhs) {
  Value zero = arith::ConstantOp::create(
      b, loc, b.getZeroAttr(resultType.getElementType()));
  Value emptyTensor = mlir::tensor::EmptyOp::create(
      b, loc, resultType.getShape(), resultType.getElementType(),
      /*dyn_size=*/ValueRange{});
  Value zeroTensor =
      linalg::FillOp::create(b, loc, zero, emptyTensor).getResult(0);

  switch (cast<RankedTensorType>(lhs.getType()).getRank()) {
  case 1:
    return linalg::VecmatOp::create(b, loc, TypeRange{resultType},
                                    ValueRange{lhs, rhs},
                                    ValueRange{zeroTensor})
        .getResult(0);
  case 2:
    return linalg::MatmulOp::create(b, loc, TypeRange{resultType},
                                    ValueRange{lhs, rhs},
                                    ValueRange{zeroTensor})
        .getResult(0);
  default:
    assert(false && "unhandled matmul type");
    return Value();
  }
}

/// Converts stablehlo.fft operation to Linalg ops.
struct FftOpConversion final : OpConversionPattern<mlir::stablehlo::FftOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::FftOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getFftType() != mlir::stablehlo::FftType::RFFT) {
      return rewriter.notifyMatchFailure(op,
                                         "non RFFT types are supported yet");
    }

    auto inputType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
    if (!inputType || !inputType.hasStaticShape() || inputType.getRank() > 2) {
      return rewriter.notifyMatchFailure(op, "only static 1D or 2D dft ops");
    }

    int64_t rank = inputType.getRank();
    int64_t n = inputType.getDimSize(rank - 1);
    int64_t fftLength = op.getFftLength().front() / 2 + 1;

    Location loc = op.getLoc();
    auto matrixType =
        RankedTensorType::get({n, fftLength}, inputType.getElementType());
    auto resultType =
        RankedTensorType::get(cast<RankedTensorType>(op.getType()).getShape(),
                              inputType.getElementType());

    Value realMatrix =
        getDFTMatmulCoeff(rewriter, loc, matrixType, /*isRealPart=*/true);
    Value real = createLinalgMatmulOnTensors(rewriter, loc, resultType,
                                             adaptor.getOperand(), realMatrix);

    Value imagMatrix =
        getDFTMatmulCoeff(rewriter, loc, matrixType, /*isRealPart=*/false);
    Value imag = createLinalgMatmulOnTensors(rewriter, loc, resultType,
                                             adaptor.getOperand(), imagMatrix);

    // Pack the results back to mlir::stablehlo::ComplexOp.
    rewriter.replaceOpWithNewOp<mlir::stablehlo::ComplexOp>(op, op.getType(),
                                                            real, imag);
    return success();
  }
};

static bool isSupportedLowPrecisionDotAlgorithm(
    mlir::stablehlo::DotAlgorithmAttr algorithm) {
  Type lhsPrecision = algorithm.getLhsPrecisionType();
  Type rhsPrecision = algorithm.getRhsPrecisionType();
  auto isF8 = [](Type type) {
    auto floatType = dyn_cast<FloatType>(type);
    return floatType && floatType.getWidth() == 8;
  };
  // Any two f8 types may allow imprecise accumulation, which exact f32
  // accumulation satisfies; f16 and bf16 must match and accumulate exactly.
  bool f8Inputs = isF8(lhsPrecision) && isF8(rhsPrecision);
  bool halfInputs = isa<Float16Type, BFloat16Type>(lhsPrecision) &&
                    rhsPrecision == lhsPrecision;
  return (f8Inputs || halfInputs) && algorithm.getAccumulationType().isF32() &&
         algorithm.getLhsComponentCount() == 1 &&
         algorithm.getRhsComponentCount() == 1 &&
         algorithm.getNumPrimitiveOperations() == 1 &&
         (!algorithm.getAllowImpreciseAccumulation() || f8Inputs);
}

// StableHLO orders the result axes as batch, lhs free, then rhs free axes.
// Contraction axes follow the result axes in the Linalg iteration space.
static AffineMap computeDotOperandIndexingMap(MLIRContext *context,
                                              int64_t rank,
                                              ArrayRef<int64_t> batchingDims,
                                              ArrayRef<int64_t> contractingDims,
                                              int64_t resultRank,
                                              int64_t firstFreeDim) {
  SmallVector<AffineExpr> indices(rank);
  for (auto [i, dim] : llvm::enumerate(batchingDims)) {
    indices[dim] = getAffineDimExpr(i, context);
  }
  for (auto [i, dim] : llvm::enumerate(contractingDims)) {
    indices[dim] = getAffineDimExpr(i + resultRank, context);
  }
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (!indices[dim]) {
      indices[dim] = getAffineDimExpr(firstFreeDim++, context);
    }
  }
  return AffineMap::get(resultRank + contractingDims.size(), 0, indices,
                        context);
}

static SmallVector<AffineMap, 3>
computeDotIndexingMaps(mlir::stablehlo::DotGeneralOp op, int64_t lhsRank,
                       int64_t rhsRank, int64_t resultRank) {
  auto dims = op.getDotDimensionNumbers();
  auto lhsBatching = dims.getLhsBatchingDimensions();
  auto rhsBatching = dims.getRhsBatchingDimensions();
  auto lhsContracting = dims.getLhsContractingDimensions();
  auto rhsContracting = dims.getRhsContractingDimensions();
  int64_t lhsFreeDims = lhsRank - lhsBatching.size() - lhsContracting.size();
  MLIRContext *context = op->getContext();
  SmallVector<AffineMap, 3> maps{
      computeDotOperandIndexingMap(context, lhsRank, lhsBatching,
                                   lhsContracting, resultRank,
                                   lhsBatching.size()),
      computeDotOperandIndexingMap(context, rhsRank, rhsBatching,
                                   rhsContracting, resultRank,
                                   rhsBatching.size() + lhsFreeDims)};
  SmallVector<AffineExpr> outputIndices;
  for (int64_t i = 0; i < resultRank; ++i) {
    outputIndices.push_back(getAffineDimExpr(i, context));
  }
  maps.push_back(AffineMap::get(resultRank + lhsContracting.size(), 0,
                                outputIndices, context));
  return maps;
}

// Lowers supported low-precision dot algorithms with explicit F32 accumulation.
// For example, a BF16 dot_general with F32 accumulation and a BF16 result
// becomes a linalg.matmul with an F32 output followed by:
//   arith.truncf %accum : tensor<3x7xf32> to tensor<3x7xbf16>
// Thus the final result rounds once, after the full contraction.
struct LowPrecisionF32AccumDotGeneralOpConversion final
    : OpConversionPattern<mlir::stablehlo::DotGeneralOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::DotGeneralOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto algorithm = op.getAlgorithm();
    if (!algorithm) {
      return failure();
    }
    auto algorithmAttr = *algorithm;
    Type f32 = rewriter.getF32Type();
    Type lhsPrecision = algorithmAttr.getLhsPrecisionType();
    Type rhsPrecision = algorithmAttr.getRhsPrecisionType();
    if (!isSupportedLowPrecisionDotAlgorithm(algorithmAttr)) {
      return rewriter.notifyMatchFailure(op, "unsupported dot algorithm");
    }

    auto lhsType = dyn_cast<RankedTensorType>(adaptor.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(adaptor.getRhs().getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getType());
    if (!lhsType || !rhsType || !resultType ||
        lhsType.getElementType() != lhsPrecision ||
        rhsType.getElementType() != rhsPrecision ||
        (resultType.getElementType() != f32 &&
         (lhsPrecision != rhsPrecision ||
          resultType.getElementType() != lhsPrecision))) {
      return rewriter.notifyMatchFailure(
          op, "expected operands of the precision types and an F32 result, or "
              "a result of their shared type");
    }

    auto dims = op.getDotDimensionNumbers();
    auto lhsBatching = dims.getLhsBatchingDimensions();
    auto rhsBatching = dims.getRhsBatchingDimensions();
    auto lhsContracting = dims.getLhsContractingDimensions();
    auto rhsContracting = dims.getRhsContractingDimensions();

    Location loc = op.getLoc();
    auto accumType = RankedTensorType::get(resultType.getShape(), f32,
                                           resultType.getEncoding());
    Value empty = mlir::stablehlo::getEmptyTensorFor(rewriter, loc, accumType,
                                                     op, adaptor.getOperands());
    Value zero = arith::ConstantOp::create(rewriter, loc,
                                           rewriter.getFloatAttr(f32, 0.0));
    Value init =
        linalg::FillOp::create(rewriter, loc, zero, empty).getResult(0);

    Value accum;
    // Preserve the named matmul fast path for the common unbatched layout.
    if (lhsType.getRank() == 2 && rhsType.getRank() == 2 &&
        lhsBatching.empty() && rhsBatching.empty() &&
        lhsContracting.size() == 1 && lhsContracting.front() == 1 &&
        rhsContracting.size() == 1 && rhsContracting.front() == 0) {
      accum =
          linalg::MatmulOp::create(
              rewriter, loc, TypeRange{accumType},
              ValueRange{adaptor.getLhs(), adaptor.getRhs()}, ValueRange{init})
              .getResult(0);
    } else {
      int64_t numContracting = lhsContracting.size();
      int64_t targetRank = accumType.getRank();
      int64_t totalLoopCount = numContracting + targetRank;
      auto indexingMaps = computeDotIndexingMaps(op, lhsType.getRank(),
                                                 rhsType.getRank(), targetRank);

      Operation *generic = linalg::GenericOp::create(
          rewriter, loc, TypeRange{accumType},
          ValueRange{adaptor.getLhs(), adaptor.getRhs()}, ValueRange{init},
          indexingMaps,
          getParallelAndReductionIterators(totalLoopCount, numContracting),
          [](OpBuilder &b, Location loc, ValueRange) {
            ImplicitLocOpBuilder builder(loc, b);
            linalg::MatmulOp::regionBuilder(builder, *b.getInsertionBlock(), {},
                                            /*emitError=*/{});
          });
      accum = generic->getResult(0);
    }
    Value result = accum;
    if (resultType.getElementType() != f32) {
      result = arith::TruncFOp::create(rewriter, loc, resultType, result);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct OptimizationBarrierOpConversion final
    : OpConversionPattern<mlir::stablehlo::OptimizationBarrierOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::OptimizationBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> outputs;
    for (Value operand : adaptor.getOperands()) {
      outputs.push_back(IREE::Util::OptimizationBarrierOp::create(
                            rewriter, op.getLoc(), operand)
                            .getResult(0));
    }
    rewriter.replaceOp(op, outputs);
    return success();
  }
};

// A token orders effects and carries no data; IREE orders work with fences. A
// null fence is already reached.
struct CreateTokenOpConversion final
    : OpConversionPattern<mlir::stablehlo::CreateTokenOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::CreateTokenOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<IREE::Util::NullOp>(
        op, rewriter.getType<IREE::HAL::FenceType>());
    return success();
  }
};

struct AfterAllOpConversion final
    : OpConversionPattern<mlir::stablehlo::AfterAllOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::AfterAllOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto fenceType = rewriter.getType<IREE::HAL::FenceType>();
    if (adaptor.getInputs().empty()) {
      rewriter.replaceOpWithNewOp<IREE::Util::NullOp>(op, fenceType);
      return success();
    }
    rewriter.replaceOpWithNewOp<IREE::HAL::FenceJoinOp>(
        op, fenceType, IREE::HAL::FenceFlagBitfield::None, adaptor.getInputs());
    return success();
  }
};

// Returns true if all attributes in the given dictionary are valid for IREE
// input dialects.
static bool isValidFuncAttr(DictionaryAttr attrs) {
  // TODO: switch to using a dialect-based exclusion list or some other way that
  // is not a big string table.
  for (auto attr : attrs) {
    if (attr.getName() == "tf.aliasing_output") {
      return false;
    }
  }
  return true;
}

// Adds iree.abi.encoding attributes for arguments and results whose type
// changed during conversion, except tokens, whose fence is their ABI type.
// Records the original type of each value converted one-to-one; values
// converted to several, such as private futures, carry no ABI encoding.
static void setFuncEncodings(func::FuncOp funcOp, FunctionType oldFuncType,
                             FunctionType newFuncType,
                             const TypeConverter::SignatureConversion &inputs,
                             ArrayRef<unsigned> resultCounts) {
  auto encodingName = StringAttr::get(funcOp.getContext(), "iree.abi.encoding");
  // A fence is itself the ABI type of a token.
  auto needsEncoding = [](Type oldType, Type newType) {
    return oldType != newType && !isa<mlir::stablehlo::TokenType>(oldType);
  };
  for (auto [i, oldType] : llvm::enumerate(oldFuncType.getInputs())) {
    auto mapping = inputs.getInputMapping(i);
    if (!mapping || mapping->size != 1) {
      continue;
    }
    if (needsEncoding(oldType, newFuncType.getInput(mapping->inputNo))) {
      funcOp.setArgAttr(mapping->inputNo, encodingName, TypeAttr::get(oldType));
    }
  }
  unsigned offset = 0;
  for (auto [oldType, count] :
       llvm::zip_equal(oldFuncType.getResults(), resultCounts)) {
    if (count == 1 && needsEncoding(oldType, newFuncType.getResult(offset))) {
      funcOp.setResultAttr(offset, encodingName, TypeAttr::get(oldType));
    }
    offset += count;
  }
}

// Rewrites attributes on the function from ones coming from HLO-based frontends
// to the IREE supported versions.
static void rewriteFuncAttrs(func::FuncOp funcOp) {
  auto *context = funcOp.getContext();
  auto indexType = IndexType::get(context);
  auto abiOutputName = StringAttr::get(context, "iree.abi.output");
  auto aliasingOutputName = StringAttr::get(context, "tf.aliasing_output");
  auto rewriteAttrs = [&](DictionaryAttr &allAttrs) {
    SmallVector<NamedAttribute> newAttrs;
    newAttrs.reserve(allAttrs.size());
    for (auto attr : allAttrs) {
      if (attr.getName() == aliasingOutputName) {
        newAttrs.push_back({
            abiOutputName,
            IntegerAttr::get(indexType,
                             cast<IntegerAttr>(attr.getValue()).getInt()),
        });
      } else {
        newAttrs.push_back(attr);
      }
    }
    allAttrs = DictionaryAttr::get(context, newAttrs);
  };
  SmallVector<DictionaryAttr> argAttrs;
  funcOp.getAllArgAttrs(argAttrs);
  llvm::for_each(argAttrs, rewriteAttrs);
  funcOp.setAllArgAttrs(argAttrs);
  SmallVector<DictionaryAttr> resultAttrs;
  funcOp.getAllResultAttrs(resultAttrs);
  llvm::for_each(resultAttrs, rewriteAttrs);
  funcOp.setAllResultAttrs(resultAttrs);
}

struct BlockSignaturePlan {
  Block *block;
  TypeConverter::SignatureConversion conversion;
};

// Convert every block signature before modifying a function. Applying the
// resulting plans is non-failing; no partially changed signature is exposed
// by a later type-conversion refusal.
static FailureOr<SmallVector<BlockSignaturePlan, 0>>
buildBodySignaturePlan(func::FuncOp function, const TypeConverter &converter,
                       const TypeConverter::SignatureConversion &entry) {
  SmallVector<BlockSignaturePlan, 0> plans;
  for (Block &block : function.getBody()) {
    if (&block == &function.front()) {
      plans.push_back({&block, entry});
      continue;
    }
    auto converted = converter.convertBlockSignature(&block);
    if (!converted) {
      return failure();
    }
    plans.push_back({&block, std::move(*converted)});
  }
  return plans;
}

// We need to convert func ops in order to convert types.
struct BuiltinFuncOpPattern final : OpConversionPattern<func::FuncOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(func::FuncOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FunctionType srcFuncType = srcOp.getFunctionType();
    TypeConverter::SignatureConversion signatureConversion(
        srcOp.getNumArguments());

    // Convert function arguments.
    for (auto [idx, inputTy] : llvm::enumerate(srcFuncType.getInputs())) {
      if (failed(getTypeConverter()->convertSignatureArg(
              idx, inputTy, signatureConversion))) {
        return rewriter.notifyMatchFailure(srcOp, "argument failed to convert");
      }
    }

    // Convert function results.
    SmallVector<Type> convertedResultTypes;
    SmallVector<unsigned> resultCounts;
    for (Type type : srcFuncType.getResults()) {
      size_t before = convertedResultTypes.size();
      if (failed(getTypeConverter()->convertType(type, convertedResultTypes))) {
        return rewriter.notifyMatchFailure(srcOp, "results failed to convert");
      }
      resultCounts.push_back(convertedResultTypes.size() - before);
    }

    // Create new function with converted argument and result types.
    auto oldFuncType = srcOp.getFunctionType();
    auto newFuncType = mlir::FunctionType::get(
        srcOp.getContext(), signatureConversion.getConvertedTypes(),
        convertedResultTypes);

    auto metadata = remapSignatureMetadata(
        srcOp, srcFuncType,
        {srcOp.getAllArgAttrs(), srcOp.getAllResultAttrs(), {}},
        *getTypeConverter());
    if (failed(metadata)) {
      return failure();
    }

    auto body =
        buildBodySignaturePlan(srcOp, *getTypeConverter(), signatureConversion);
    if (failed(body)) {
      return rewriter.notifyMatchFailure(srcOp,
                                         "block arguments failed to convert");
    }
    for (BlockSignaturePlan &plan : *body) {
      rewriter.applySignatureConversion(plan.block, plan.conversion,
                                        getTypeConverter());
    }
    // Metadata follows the original values and refers to their converted slots.
    rewriter.startOpModification(srcOp);
    srcOp.setType(newFuncType);
    srcOp.setArgAttrsAttr(metadata->argAttrs);
    srcOp.setResAttrsAttr(metadata->resultAttrs);
    rewriteFuncAttrs(srcOp);
    setFuncEncodings(srcOp, oldFuncType, newFuncType, signatureConversion,
                     resultCounts);

    rewriter.finalizeOpModification(srcOp);
    return success();
  }
};

// The generic func conversion rebuilds calls without retaining metadata. Keep
// per-value attributes, no_inline, discardable attributes and remapped ties on
// the call that produces the converted payload and completion parts.
struct CallOpTypeConversion final : OpConversionPattern<func::CallOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(func::CallOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    SmallVector<int64_t> resultCounts;
    for (Type type : op.getResultTypes()) {
      int64_t before = resultTypes.size();
      if (failed(getTypeConverter()->convertType(type, resultTypes))) {
        return rewriter.notifyMatchFailure(op, "result type conversion failed");
      }
      resultCounts.push_back(resultTypes.size() - before);
    }
    auto metadata = remapSignatureMetadata(
        op, op.getCalleeType(),
        {op.getArgAttrsAttr(), op.getResAttrsAttr(),
         op->getAttrOfType<ArrayAttr>("iree.abi.tied_operands")},
        *getTypeConverter());
    if (failed(metadata)) {
      return failure();
    }
    SmallVector<Value> operands;
    for (ValueRange values : adaptor.getOperands()) {
      llvm::append_range(operands, values);
    }
    auto call = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                     resultTypes, operands);
    call->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    call.setArgAttrsAttr(metadata->argAttrs);
    call.setResAttrsAttr(metadata->resultAttrs);
    call.setNoInline(op.getNoInline());
    if (metadata->tiedOperands) {
      call->setAttr("iree.abi.tied_operands", metadata->tiedOperands);
    }
    SmallVector<ValueRange> replacements;
    int64_t offset = 0;
    for (int64_t count : resultCounts) {
      replacements.push_back(call.getResults().slice(offset, count));
      offset += count;
    }
    rewriter.replaceOpWithMultiple(op, replacements);
    return success();
  }
};

struct TensorEmptyPattern final : OpConversionPattern<tensor::EmptyOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(tensor::EmptyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto oldType = cast<ShapedType>(op.getType());
    auto newType = getTypeConverter()->convertType(oldType);
    if (newType == oldType) {
      return failure();
    }

    if (!newType) {
      return rewriter.notifyMatchFailure(op, "result type conversion failed");
    }

    rewriter.replaceOpWithNewOp<tensor::EmptyOp>(
        op, oldType.getShape(),
        getTypeConverter()->convertType(oldType.getElementType()),
        op.getDynamicSizes());
    return success();
  }
};

struct GlobalOpPattern final : OpConversionPattern<ml_program::GlobalOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(ml_program::GlobalOp globalOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type oldType = globalOp.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (newType == oldType) {
      return failure();
    }
    if (!newType) {
      return rewriter.notifyMatchFailure(globalOp,
                                         "result type conversion failed");
    }
    rewriter.modifyOpInPlace(globalOp, [&]() {
      globalOp.setType(newType);
      if (Attribute oldValue = globalOp.getValueAttr()) {
        globalOp.setValueAttr(
            convertAttribute(globalOp.getLoc(), oldValue, *getTypeConverter()));
      }
    });
    return success();
  }
};

template <typename T>
struct GenericTypeConvert final : ConversionPattern {
  GenericTypeConvert(StringRef rootName, TypeConverter &converter,
                     MLIRContext *context, PatternBenefit benefit = 0)
      : ConversionPattern(converter, rootName, benefit, context) {}

  GenericTypeConvert(TypeConverter &converter, MLIRContext *context,
                     PatternBenefit benefit = 0)
      : ConversionPattern(converter, T::getOperationName(), benefit, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> operands,
                  ConversionPatternRewriter &rewriter) const override {
    llvm::SmallVector<Type> newResults;
    llvm::SmallVector<unsigned> resultCounts;
    for (Type type : op->getResultTypes()) {
      size_t before = newResults.size();
      if (failed(getTypeConverter()->convertType(type, newResults))) {
        return rewriter.notifyMatchFailure(op, "result type conversion failed");
      }
      resultCounts.push_back(newResults.size() - before);
    }
    // A value that converts to several, as a future does to its payload and
    // fence, is left to the structural patterns.
    if (llvm::any_of(resultCounts, [](unsigned count) { return count != 1; }) ||
        llvm::any_of(operands,
                     [](ValueRange range) { return range.size() != 1; })) {
      return rewriter.notifyMatchFailure(op, "one-to-many conversion");
    }

    Operation *newOp = op->clone(
        Operation::CloneOptions().withResultTypes(llvm::to_vector(newResults)));
    SmallVector<Value> flatOperands;
    for (ValueRange range : operands) {
      llvm::append_range(flatOperands, range);
    }
    newOp->setOperands(flatOperands);
    rewriter.insert(newOp);
    SmallVector<SmallVector<Value>> replacements;
    unsigned offset = 0;
    for (unsigned count : resultCounts) {
      replacements.emplace_back(
          ValueRange(newOp->getResults().slice(offset, count)));
      offset += count;
    }
    rewriter.replaceOpWithMultiple(op, std::move(replacements));
    return success();
  }
};

// Selects each part of values converted one-to-many, such as futures.
struct SelectPartsPattern final : OpConversionPattern<arith::SelectOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange condition = adaptor.getCondition();
    ValueRange onTrue = adaptor.getTrueValue();
    ValueRange onFalse = adaptor.getFalseValue();
    if (condition.size() != 1 || onTrue.size() < 2 ||
        onTrue.size() != onFalse.size()) {
      return rewriter.notifyMatchFailure(op, "not a one-to-many select");
    }
    SmallVector<Value> parts;
    for (auto [lhs, rhs] : llvm::zip_equal(onTrue, onFalse)) {
      parts.push_back(arith::SelectOp::create(rewriter, op.getLoc(),
                                              condition.front(), lhs, rhs));
    }
    rewriter.replaceOpWithMultiple(op, {parts});
    return success();
  }
};

Value scalarToTensor(OpBuilder &builder, Type /*type*/, ValueRange inputs,
                     Location loc) {
  assert(inputs.size() == 1);
  if (isa<ShapedType>(inputs.front().getType())) {
    return Value();
  }
  return tensor::FromElementsOp::create(
             builder, loc, RankedTensorType::get({}, inputs.front().getType()),
             inputs.front())
      .getResult();
}

// Strips attributes from common StableHLO frontends (JAX, TF, etc) that are not
// used after conversion into the IREE input dialects. Leaving these attributes
// is confusing as they can become inconsistent during subsequent conversions or
// leak frontend details lower into the pipeline than should be allowed.
static void stripFrontendAttrs(mlir::ModuleOp moduleOp) {
  auto isAttrFiltered = [](NamedAttribute attr) {
    auto fullName = attr.getName().getValue();
    return fullName.starts_with("mhlo.") || fullName.starts_with("jax.") ||
           fullName.starts_with("tf.");
  };
  auto filterOpAttrs = [&](Operation *op) {
    SmallVector<NamedAttribute> newAttrs;
    for (auto attr : op->getDialectAttrs()) {
      if (!isAttrFiltered(attr)) {
        newAttrs.push_back(attr);
      }
    }
    op->setDialectAttrs(newAttrs);
  };
  auto filterAttrDicts = [&](ArrayAttr allOldAttrs,
                             SmallVectorImpl<DictionaryAttr> &newAttrs) {
    if (!allOldAttrs) {
      return false;
    }
    for (auto oldAttrs : allOldAttrs.getAsRange<DictionaryAttr>()) {
      SmallVector<NamedAttribute> preservedAttrs;
      preservedAttrs.reserve(oldAttrs.size());
      for (auto attr : oldAttrs) {
        if (!isAttrFiltered(attr)) {
          preservedAttrs.push_back(attr);
        }
      }
      newAttrs.push_back(
          DictionaryAttr::get(allOldAttrs.getContext(), preservedAttrs));
    }
    return true;
  };
  filterOpAttrs(moduleOp);
  for (auto callableOp : moduleOp.getOps<mlir::CallableOpInterface>()) {
    filterOpAttrs(callableOp);
    if (auto funcOp = dyn_cast<func::FuncOp>(callableOp.getOperation())) {
      SmallVector<DictionaryAttr> newArgAttrs;
      if (filterAttrDicts(funcOp.getAllArgAttrs(), newArgAttrs)) {
        funcOp.setAllArgAttrs(newArgAttrs);
      }
      SmallVector<DictionaryAttr> newResultAttrs;
      if (filterAttrDicts(funcOp.getAllResultAttrs(), newResultAttrs)) {
        funcOp.setAllResultAttrs(newResultAttrs);
      }
    }
  }
}

// Producer-specific and shape-assertion rewrites run before final conversion.
// Report every remaining target before conversion can erase dead calls or
// replace their operands, obscuring the unsupported producer contract.
static LogicalResult verifyCustomCallsAreResolved(ModuleOp module) {
  bool hasUnresolvedCustomCalls = false;
  module.walk([&hasUnresolvedCustomCalls](mlir::stablehlo::CustomCallOp call) {
    call.emitOpError() << "no applicable lowering for custom call target '"
                       << call.getCallTargetName() << "'";
    hasUnresolvedCustomCalls = true;
  });
  return failure(hasUnresolvedCustomCalls);
}

// Returns whether nothing orders on |fence|, directly or through joins.
static bool isUnorderedFence(Value fence) {
  SmallVector<Value> worklist{fence};
  llvm::SmallDenseSet<Value> visited{fence};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    for (Operation *user : current.getUsers()) {
      auto join = dyn_cast<IREE::HAL::FenceJoinOp>(user);
      if (!join) {
        return false;
      }
      if (visited.insert(join.getResult()).second) {
        worklist.push_back(join.getResult());
      }
    }
  }
  return true;
}

// A peer transfer whose token and payload are both dropped still has to
// finish, and report failure, before its function returns.
static void awaitDroppedTransfers(Operation *root) {
  SmallVector<IREE::Flow::CollectiveSendRecvOp> dropped;
  root->walk([&](IREE::Flow::CollectiveSendRecvOp op) {
    Value completion = op.getResultTimepoint();
    if (!completion || !op.getResult().use_empty()) {
      return;
    }
    bool unordered = llvm::all_of(completion.getUsers(), [](Operation *user) {
      auto exportOp = dyn_cast<IREE::Flow::TimepointExportOp>(user);
      return exportOp && llvm::all_of(exportOp->getResults(), isUnorderedFence);
    });
    if (unordered) {
      dropped.push_back(op);
    }
  });
  for (IREE::Flow::CollectiveSendRecvOp op : dropped) {
    OpBuilder builder(op);
    builder.setInsertionPointAfter(op);
    Region *body = op->getParentRegion();
    if (isa<FunctionOpInterface>(body->getParentOp()) && body->hasOneBlock()) {
      builder.setInsertionPoint(body->front().getTerminator());
    }
    Value fence = IREE::Flow::TimepointExportOp::create(
                      builder, op.getLoc(),
                      TypeRange{builder.getType<IREE::HAL::FenceType>()},
                      op.getResultTimepoint())
                      .getResult(0);
    awaitFence(op.getLoc(), fence, "peer transfer failed", builder);
  }
}

// Await only the projected token arguments. Other fence arguments are data
// values and may remain pending while this invocation runs.
static void awaitTokenArguments(ModuleOp module) {
  module.walk([](func::FuncOp function) {
    auto indices =
        function->getAttrOfType<DenseI64ArrayAttr>(kAwaitTokenArgumentsAttr);
    if (!indices) {
      return;
    }
    function->removeAttr(kAwaitTokenArgumentsAttr);
    if (indices.empty()) {
      return;
    }
    SmallVector<Value> fences;
    for (int64_t index : indices.asArrayRef()) {
      fences.push_back(function.getArgument(index));
    }
    auto builder = OpBuilder::atBlockBegin(&function.getBody().front());
    Value fence = fences.front();
    if (fences.size() > 1) {
      fence = IREE::HAL::FenceJoinOp::create(
          builder, function.getLoc(), builder.getType<IREE::HAL::FenceType>(),
          IREE::HAL::FenceFlagBitfield::None, fences);
    }
    awaitFence(function.getLoc(), fence, "failed to wait on token arguments",
               builder);
  });
}

static LogicalResult verifyTokenArgumentWaits(func::FuncOp function) {
  Attribute marker = function->getAttr(kAwaitTokenArgumentsAttr);
  if (!marker) {
    return success();
  }
  auto indices = dyn_cast<DenseI64ArrayAttr>(marker);
  if (!indices || !function.isPublic() || function.isExternal()) {
    return function.emitError(
        "await_token_arguments requires token argument indices on a public "
        "defined function");
  }
  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t index : indices.asArrayRef()) {
    if (index < 0 || index >= function.getNumArguments() ||
        !isa<mlir::stablehlo::TokenType>(function.getArgumentTypes()[index]) ||
        !seen.insert(index).second) {
      return function.emitError(
          "await_token_arguments must name distinct direct token arguments");
    }
  }
  return success();
}

static bool isHostTransferValue(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return isa<mlir::stablehlo::TokenType>(type) ||
         (tensorType &&
          !isa<quant::QuantizedType>(tensorType.getElementType()));
}

static LogicalResult validateInputHostTransfer(Operation *op) {
  auto infeed = dyn_cast<mlir::stablehlo::InfeedOp>(op);
  if ((infeed && infeed.getLayout()) ||
      !llvm::all_of(op->getOperandTypes(), isHostTransferValue) ||
      !llvm::all_of(op->getResultTypes(), isHostTransferValue)) {
    return op->emitError("host transfers support unquantized ranked tensors "
                         "and no infeed layout");
  }
  return success();
}

// Validate function boundaries and metadata before completion threading or type
// conversion changes the signature.
static LogicalResult validateInputFunction(func::FuncOp function,
                                           const TypeConverter &converter) {
  if (failed(verifyTokenArgumentWaits(function))) {
    return failure();
  }
  FunctionType type = function.getFunctionType();
  if ((function.isPublic() || function.isExternal()) &&
      llvm::any_of(
          llvm::concat<const Type>(type.getInputs(), type.getResults()),
          llvm::IsaPred<mlir::stablehlo::FutureType>)) {
    return function.emitOpError(
        "futures cannot cross a public function boundary");
  }
  return success(succeeded(remapSignatureMetadata(
      function, type,
      {function.getAllArgAttrs(), function.getAllResultAttrs(), {}},
      converter)));
}

struct ConvertStableHloToIreeInputDialects final
    : impl::ConvertStableHloToIreeInputDialectsBase<
          ConvertStableHloToIreeInputDialects> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Flow::FlowDialect, IREE::HAL::HALDialect,
                    IREE::Stream::StreamDialect, IREE::Util::UtilDialect,
                    linalg::LinalgDialect, arith::ArithDialect,
                    tensor::TensorDialect, shape::ShapeDialect,
                    math::MathDialect, memref::MemRefDialect,
                    complex::ComplexDialect, scf::SCFDialect>();
  }

  // Returns whether `funcOp` has only valid argument and result attributes
  // and legal argument, result and block argument types.
  static bool isLegalFunction(func::FuncOp funcOp,
                              const TypeConverter &typeConverter) {
    auto hasValidAttrs = [](ArrayAttr attrs) {
      return !attrs ||
             llvm::all_of(attrs.getAsRange<DictionaryAttr>(), isValidFuncAttr);
    };
    auto isLegal = [&](Type type) { return typeConverter.isLegal(type); };
    if (!hasValidAttrs(funcOp.getAllArgAttrs()) ||
        !hasValidAttrs(funcOp.getAllResultAttrs()) ||
        !llvm::all_of(funcOp.getFunctionType().getInputs(), isLegal) ||
        !llvm::all_of(funcOp.getFunctionType().getResults(), isLegal)) {
      return false;
    }
    return llvm::all_of(funcOp.getFunctionBody(), [&](Block &block) {
      return llvm::all_of(block.getArgumentTypes(), isLegal);
    });
  }

  void runOnOperation() override {
    if (failed(verifyCustomCallsAreResolved(getOperation()))) {
      return signalPassFailure();
    }
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);

    std::unique_ptr<TypeConverter> typeConverter =
        std::make_unique<::mlir::stablehlo::LinalgTypeConverter>();
    typeConverter->addSourceMaterialization(scalarToTensor);
    typeConverter->addTargetMaterialization(scalarToTensor);
    typeConverter->addConversion([](mlir::stablehlo::TokenType type) {
      return IREE::HAL::FenceType::get(type.getContext());
    });
    TypeConverter *converter = typeConverter.get();
    typeConverter->addConversion([converter](mlir::stablehlo::FutureType type,
                                             SmallVectorImpl<Type> &results)
                                     -> std::optional<LogicalResult> {
      if (failed(converter->convertTypes(type.getTypes(), results))) {
        return failure();
      }
      results.push_back(IREE::HAL::FenceType::get(type.getContext()));
      return success();
    });
    WalkResult algorithms =
        getOperation()->walk([](mlir::stablehlo::DotGeneralOp op) {
          auto algorithm = op.getAlgorithm();
          if (algorithm && !isSupportedLowPrecisionDotAlgorithm(*algorithm)) {
            op.emitError() << "unsupported dot algorithm " << *algorithm;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
    if (algorithms.wasInterrupted()) {
      return signalPassFailure();
    }
    WalkResult signatureValidation = getOperation()->walk([&typeConverter](
                                                              Operation *op) {
      if (auto function = dyn_cast<func::FuncOp>(op)) {
        return failed(validateInputFunction(function, *typeConverter))
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      }
      if (auto call = dyn_cast<func::CallOp>(op)) {
        return failed(remapSignatureMetadata(
                   call, call.getCalleeType(),
                   {call.getArgAttrsAttr(), call.getResAttrsAttr(),
                    call->getAttrOfType<ArrayAttr>("iree.abi.tied_operands")},
                   *typeConverter))
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      }
      return WalkResult::advance();
    });
    if (signatureValidation.wasInterrupted()) {
      return signalPassFailure();
    }
    // A required transfer must fail before any conversion changes its payload
    // or signature. Host transfers have a separate lowering contract.
    bool hasHostTransfers = false;
    WalkResult transferValidation =
        getOperation()->walk([&hasHostTransfers](Operation *op) {
          auto send = dyn_cast<mlir::stablehlo::SendOp>(op);
          auto recv = dyn_cast<mlir::stablehlo::RecvOp>(op);
          if (isStableHLOHostStreamingOp(op)) {
            hasHostTransfers = true;
            return failed(validateInputHostTransfer(op))
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          }
          if (!send && !recv) {
            return WalkResult::advance();
          }
          return failed(verifyPeerTransfer(op)) ? WalkResult::interrupt()
                                                : WalkResult::advance();
        });
    if (transferValidation.wasInterrupted() ||
        failed(flattenMeshAxesReplicaGroups(getOperation()))) {
      return signalPassFailure();
    }

    if (failed(threadHostTransferCompletion(getOperation()))) {
      return signalPassFailure();
    }

    // Run stablehlo canonicalization patterns with a high benefit to avoid some
    // expensive expansions.
    populateCanonicalizationPatterns(context, &patterns, /*benefit=*/1024,
                                     /*reorderElementwiseAndShape=*/false);

    // Run custom patterns with a high benefit to override stablehlo patterns.
    patterns.add<AfterAllOpConversion, CreateTokenOpConversion,
                 WidenDotAccumulation<mlir::stablehlo::DotOp>,
                 WidenDotAccumulation<mlir::stablehlo::DotGeneralOp>,
                 ConcatenateOpConversion, FftOpConversion,
                 OptimizationBarrierOpConversion>(*typeConverter, context,
                                                  PatternBenefit{1000});
    patterns.add<LowPrecisionF32AccumDotGeneralOpConversion>(
        *typeConverter, context, PatternBenefit{1000});
    populateDynamicShapeConversionPatterns(context, *typeConverter, &patterns);

    // Run upstream stablehlo patterns with a default benefit.
    ::mlir::stablehlo::populateStablehloToLinalgConversionPatterns(
        context, *typeConverter, &patterns, /*enablePrimitiveOps=*/false,
        /*enableSparseOps=*/false, /*captureScalarInputs=*/true);

    // Lowerings using IREE-specific operators (and not just common dialects
    // like linalg, scf, arith, etc.).
    populateStableHloCollectivesConversionPatterns(context, *typeConverter,
                                                   &patterns);
    populateStableHloAsyncConversionPatterns(context, *typeConverter,
                                             &patterns);
    populateStableHloHostTransferConversionPatterns(context, *typeConverter,
                                                    &patterns);
    // TODO(#12678): Handle remaining complex ops.
    // TODO(*): expose patterns that do this much better from
    //          iree/compiler/Dialect/Util/Transforms/ConvertPrimitiveType.cpp
    // Structural patterns (functions, cfg, terminators).
    patterns.add<BuiltinFuncOpPattern, CallOpTypeConversion>(*typeConverter,
                                                             context);
    patterns.add<GlobalOpPattern, TensorEmptyPattern>(*typeConverter, context);

    patterns.add<GenericTypeConvert<ml_program::GlobalLoadOp>,
                 GenericTypeConvert<ml_program::GlobalLoadConstOp>,
                 GenericTypeConvert<ml_program::GlobalStoreOp>,
                 GenericTypeConvert<IREE::Flow::TensorTieShapeOp>,
                 GenericTypeConvert<tensor::DimOp>,
                 GenericTypeConvert<tensor::FromElementsOp>,
                 GenericTypeConvert<tensor::ExtractOp>,
                 GenericTypeConvert<tensor::CollapseShapeOp>,
                 GenericTypeConvert<tensor::ExpandShapeOp>,
                 GenericTypeConvert<arith::IndexCastUIOp>,
                 GenericTypeConvert<arith::SelectOp>>(*typeConverter, context,
                                                      PatternBenefit(1));
    cf::populateCFStructuralTypeConversions(*typeConverter, patterns);
    scf::populateSCFStructuralTypeConversions(*typeConverter, patterns);
    populateReturnOpTypeConversionPattern(patterns, *typeConverter);
    patterns.add<SelectPartsPattern>(*typeConverter, context);

    ConversionTarget target(*context);
    auto isIllegalType = [&](Type t) { return !typeConverter->isLegal(t); };
    auto isLegallyTypedOp = [&](Operation *op) -> bool {
      for (Type type : op->getResultTypes()) {
        if (isIllegalType(type)) {
          return false;
        }
      }
      for (Type type : op->getOperandTypes()) {
        if (isIllegalType(type)) {
          return false;
        }
      }
      return true;
    };

    target.addIllegalDialect<mlir::chlo::ChloDialect>();
    target.addIllegalDialect<mlir::stablehlo::StablehloDialect>();

    // Functions must have legal types.
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp funcOp) {
      return isLegalFunction(funcOp, *typeConverter);
    });
    target.addDynamicallyLegalOp<ml_program::GlobalOp>(
        [&](ml_program::GlobalOp op) {
          return typeConverter->isLegal(op.getType());
        });

    target.addDynamicallyLegalOp<tensor::EmptyOp>([&](tensor::EmptyOp op) {
      return typeConverter->isLegal(op.getType());
    });

    // Let the rest fall through.
    target.addLegalDialect<BuiltinDialect>();
    target.addLegalDialect<IREE::LinalgExt::IREELinalgExtDialect>();
    target.markUnknownOpDynamicallyLegal(isLegallyTypedOp);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      return signalPassFailure();
    }

    {
      // Apply the patterns to remove unused operands and results.
      RewritePatternSet removeUnusedOperandsResultsPatterns(context);
      linalg::populateEraseUnusedOperandsAndResultsPatterns(
          removeUnusedOperandsResultsPatterns);
      if (failed(applyPatternsGreedily(
              getOperation(),
              std::move(removeUnusedOperandsResultsPatterns)))) {
        return signalPassFailure();
      }
    }

    awaitTokenArguments(getOperation());
    awaitDroppedTransfers(getOperation());
    // The optional host-I/O provider must not become a dependency of programs
    // that only carry ordinary asynchronous fences.
    if (hasHostTransfers &&
        failed(consolidateLoopCarriedFences(getOperation()))) {
      return signalPassFailure();
    }

    // Drop module/function attributes now that they are no longer required.
    stripFrontendAttrs(getOperation());
  }
};

} // namespace

} // namespace mlir::iree_compiler::stablehlo
