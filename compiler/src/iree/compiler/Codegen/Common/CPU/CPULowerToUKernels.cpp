// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/builtins/ukernel/exported_bits.h"
#include "iree/compiler/Codegen/Common/CPU/Passes.h"
#include "iree/compiler/Codegen/Common/EncodingUtils.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/UKernelOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/Utils/Utils.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingOps.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Encoding/Utils/Utils.h"
#include "llvm/ADT/Repeated.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_CPULOWERTOUKERNELSPASS
#include "iree/compiler/Codegen/Common/CPU/Passes.h.inc"

// Returns the CastOpInterface op of the body, if
//   - the `genericOp` is element-wise with identity maps, and
//   - it has only a  CastOpInterface op.
// Returns std::nullopt, otherwise.
static std::optional<CastOpInterface>
getCastOpOfElementWiseCast(linalg::GenericOp genericOp) {
  if (!genericOp || genericOp.getNumDpsInputs() != 1 ||
      genericOp.getNumDpsInits() != 1 ||
      genericOp.getBody()->getOperations().size() != 2 ||
      !isElementwise(genericOp)) {
    return std::nullopt;
  }
  auto yieldOp = cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
  auto castOp = yieldOp->getOperand(0).getDefiningOp<CastOpInterface>();
  if (!castOp) {
    return std::nullopt;
  }
  Value castIn = castOp->getOperand(0);
  if (auto blockArg = dyn_cast<BlockArgument>(castIn)) {
    if (blockArg.getArgNumber() != 0) {
      return std::nullopt;
    }
  }
  return castOp;
}

namespace {
class CPULowerToUKernelsPass
    : public impl::CPULowerToUKernelsPassBase<CPULowerToUKernelsPass> {
public:
  using Base::Base;
  explicit CPULowerToUKernelsPass(bool skipIntermediateRoundings) {
    this->skipIntermediateRoundings = skipIntermediateRoundings;
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<IREE::Codegen::IREECodegenDialect>();
  }

  void runOnOperation() override;
};
} // namespace

/// Returns `true` if an `outsOperand` value is initialized to zero.
static bool isInitializedToZero(Value outsOperand) {
  auto fillOp = outsOperand.getDefiningOp<linalg::FillOp>();
  if (!fillOp) {
    return false;
  }
  Value fillVal = fillOp.getDpsInputOperand(0)->get();
  return matchPattern(fillVal, m_Zero()) ||
         matchPattern(fillVal, m_AnyZeroFloat());
}

/// Holds a function name and attributes.
struct FnNameAndDefAttrs {
  std::string name;
  SmallVector<NamedAttribute> defAttrs;
};

/// Returns the function name and attributes to use for a ukernel with given
/// `ukernelName` on the target described by `targetAttr`.
static FnNameAndDefAttrs
getFnNameAndDefAttrs(const char *ukernelName, RewriterBase &rewriter,
                     IREE::HAL::ExecutableTargetAttr targetAttr) {
  FnNameAndDefAttrs result;
  if (isVMVXBackend(targetAttr)) {
    result.name = std::string("vmvx.") + ukernelName;
    // TODO(#12327): Based on description in the issue, add an attribute
    // `vm.import.module` and set it to `vmvx`. This only works on `vmvx`
    // backend (obviously), but is enough to unblock while the proper fix
    // lands. For now there are a bunch of attributes set on the function, but
    // this should be made more controllable based on the backend.
    result.defAttrs.emplace_back(rewriter.getStringAttr("vm.import.module"),
                                 rewriter.getStringAttr("vmvx"));
  } else {
    result.name = std::string("iree_uk_") + ukernelName;
    result.defAttrs.emplace_back(
        rewriter.getStringAttr("hal.import.fields"),
        rewriter.getArrayAttr({rewriter.getStringAttr("processor_data")}));
    result.defAttrs.emplace_back(rewriter.getStringAttr("hal.import.bitcode"),
                                 rewriter.getBoolAttr(true));
  }
  return result;
}

// If the defining op of `input` is an element-wise cast, return the input to
// the casting `linalg.generic` op. Otherwise, return `input`.
static Value getInputForUKernel(Value input) {
  auto genericOp = input.getDefiningOp<linalg::GenericOp>();
  std::optional<CastOpInterface> castOp = getCastOpOfElementWiseCast(genericOp);
  if (!castOp) {
    return input;
  }
  return genericOp->getOperand(0);
}

// If the defining op of `input` is an element-wise cast, return the element
// type of the cast source with explicit signedness. Otherwise, return the
// element type of `input`.
static Type getElementTypeForUKernel(Value input) {
  auto genericOp = input.getDefiningOp<linalg::GenericOp>();
  std::optional<CastOpInterface> castOp = getCastOpOfElementWiseCast(genericOp);
  if (!castOp) {
    return cast<ShapedType>(input.getType()).getElementType();
  }
  Type castOpSrcType = castOp.value()->getOperand(0).getType();
  if (isa<arith::ExtUIOp>(*castOp)) {
    return IntegerType::get(castOp->getContext(),
                            castOpSrcType.getIntOrFloatBitWidth(),
                            IntegerType::SignednessSemantics::Unsigned);
  }
  return castOpSrcType;
}

static SmallVector<Type>
getUKernelGenericReturnTypes(IREE::HAL::ExecutableTargetAttr targetAttr,
                             Type outType) {
  SmallVector<Type> returnTypes{outType};
  if (!isVMVXBackend(targetAttr)) {
    // Hack to avoid issues with void-returning functions in llvm-cpu.
    // Note that the first return value, of tensor type, disappears in
    // bufferization.
    returnTypes.push_back(IntegerType::get(outType.getContext(), 32));
  }
  return returnTypes;
}

/// Matches an (linalg.fill -> )? linalg.mmt4d operation sequence and converts
/// it into a iree_codegen.ukernel.mmt4d operation, that is later lowered
/// into a call to the microkernel.
static FailureOr<IREE::Codegen::UKernelOpInterface>
matchDAGForUKernel(RewriterBase &rewriter, linalg::Mmt4DOp op,
                   bool skipIntermediateRoundings) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  const char ukernelName[] = "mmt4d";
  if (!targetAttr || !hasUkernel(targetAttr.getConfiguration(), ukernelName)) {
    return failure();
  }
  Value lhs = getInputForUKernel(op.getDpsInputOperand(0)->get());
  Value rhs = getInputForUKernel(op.getDpsInputOperand(1)->get());
  Value out = op.getDpsInitOperand(0)->get();
  auto outType = cast<ShapedType>(out.getType());
  Type lhsElemType = getElementTypeForUKernel(op.getDpsInputOperand(0)->get());
  Type rhsElemType = getElementTypeForUKernel(op.getDpsInputOperand(1)->get());
  Type outElemType = outType.getElementType();
  uint32_t flags = 0;
  if (lhsElemType.isSignlessInteger(8) && rhsElemType.isSignlessInteger(8) &&
      outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_S8S8S32;
  } else if (lhsElemType.isSignlessInteger(8) &&
             rhsElemType.isSignlessInteger(4) &&
             outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_S8S4S32;
  } else if (lhsElemType.isSignlessInteger(16) &&
             rhsElemType.isSignlessInteger(16) &&
             outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_S16S16S32;
  } else if (lhsElemType.isSignlessInteger(16) &&
             rhsElemType.isUnsignedInteger(4) &&
             outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_S16U4S32;
  } else if (lhsElemType.isSignlessInteger(16) &&
             rhsElemType.isSignlessInteger(8) &&
             outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_S16S8S32;
  } else if (lhsElemType.isF32() && rhsElemType.isF32() &&
             outElemType.isF32()) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_F32F32F32;
  } else if (lhsElemType.isF16() && rhsElemType.isF16() &&
             outElemType.isF32()) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_F16F16F32;
  } else if (lhsElemType.isF16() && rhsElemType.isF16() &&
             outElemType.isF16()) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_F16F16F16;
  } else if (lhsElemType.isBF16() && rhsElemType.isBF16() &&
             outElemType.isF32()) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_BF16BF16F32;
  } else if (lhsElemType.isBF16() && rhsElemType.isBF16() &&
             outElemType.isBF16()) {
    flags = IREE_UK_FLAG_MMT4D_TYPE_BF16BF16BF16;
  } else {
    return rewriter.notifyMatchFailure(
        op, "unsupported combination of element types");
  }

  // Check if the accumulator is zero-filled.
  if (isInitializedToZero(out)) {
    // Not setting flags |= IREE_UK_FLAG_MMT4D_ACCUMULATE, so the mmt4d op won't
    // read the existing accumulator, so its defining op can be discarded.
    if (auto fillOp = out.getDefiningOp<linalg::FillOp>()) {
      out = fillOp.getDpsInitOperand(0)->get();
    }
  } else {
    // Tell the mmt4d op to read the existing accumulator.
    flags |= IREE_UK_FLAG_MMT4D_ACCUMULATE;
  }

  if (skipIntermediateRoundings) {
    flags |= IREE_UK_FLAG_MMT4D_SKIP_INTERMEDIATE_ROUNDINGS;
  }

  // TODO(#15784): drop the fallback flag, instead create a iree_uk_mmt4d_info
  // ukernel op to query whether the ukernel has fast code for this case, and
  // preserve the original `linalg.mmt4d` as a fallback in the `else` branch.
  flags |= IREE_UK_FLAG_MMT4D_ALLOW_GENERIC_FALLBACK_TILE_FUNCTION;

  Location loc = op.getLoc();
  Value m = tensor::DimOp::create(rewriter, loc, lhs, 0);
  Value n = tensor::DimOp::create(rewriter, loc, rhs, 0);
  Value k = tensor::DimOp::create(rewriter, loc, rhs, 1);

  auto getDimAsI32 = [](RewriterBase &rewriter, Location loc, Value value,
                        int dim) -> Value {
    return arith::IndexCastOp::create(
        rewriter, loc, rewriter.getI32Type(),
        tensor::DimOp::create(rewriter, loc, value, dim));
  };
  Value m0 = getDimAsI32(rewriter, loc, lhs, 2);
  Value n0 = getDimAsI32(rewriter, loc, rhs, 2);
  Value k0 = getDimAsI32(rewriter, loc, rhs, 3);
  Value flagsVal = arith::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(flags));
  auto fn = getFnNameAndDefAttrs(ukernelName, rewriter, targetAttr);
  SmallVector<Type> returnTypes =
      getUKernelGenericReturnTypes(targetAttr, outType);
  auto genericMicroKernelOp = IREE::Codegen::UKernelGenericOp::create(
      rewriter, loc, returnTypes, fn.name, ValueRange{lhs, rhs}, out,
      ValueRange{m, n, k, m0, n0, k0, flagsVal},
      /*fn_def_attrs=*/rewriter.getDictionaryAttr(fn.defAttrs),
      /*num_strided_outer_dims=*/1);
  return cast<IREE::Codegen::UKernelOpInterface>(
      genericMicroKernelOp.getOperation());
}

/// Matches a 9D data-tiled conv generic op and rewrites it to a call to
/// iree_uk_conv_nchwc, that is later lowered into a call to the
/// microkernel.
static FailureOr<IREE::Codegen::UKernelOpInterface>
matchDAGForUKernel(RewriterBase &rewriter, linalg::GenericOp op,
                   bool /*skipIntermediateRoundings*/) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  const char ukernelName[] = "conv_nchwc";
  if (!targetAttr || !hasUkernel(targetAttr.getConfiguration(), ukernelName)) {
    return failure();
  }
  std::optional<IREE::Codegen::ConvFilterInnerBlock> filterInnerBlock =
      IREE::Codegen::getDataTiledConvFilterInnerBlock(op);
  if (!filterInnerBlock) {
    return rewriter.notifyMatchFailure(op, "not a data-tiled conv generic");
  }
  Value input = op.getDpsInputOperand(0)->get();
  Value filter = op.getDpsInputOperand(1)->get();
  Value output = op.getDpsInitOperand(0)->get();
  auto inputType = cast<RankedTensorType>(input.getType());
  auto filterType = cast<RankedTensorType>(filter.getType());
  auto outputType = cast<RankedTensorType>(output.getType());

  Type inElem = inputType.getElementType();
  Type filterElem = filterType.getElementType();
  Type outElem = outputType.getElementType();
  // Each ukernel type reads the filter with one inner block order (see
  // conv_nchwc_internal.h).
  uint32_t flags = 0;
  IREE::Codegen::ConvFilterInnerBlock ukernelFilterInnerBlock;
  if (inElem.isF32() && filterElem.isF32() && outElem.isF32()) {
    flags = IREE_UK_FLAG_CONV_NCHWC_TYPE_F32F32F32;
    ukernelFilterInnerBlock = IREE::Codegen::ConvFilterInnerBlock::C0K0;
  } else if (inElem.isSignlessInteger(8) && filterElem.isSignlessInteger(8) &&
             outElem.isSignlessInteger(32)) {
    // The data-tiled conv generic matcher guarantees a sign-extending body.
    flags = IREE_UK_FLAG_CONV_NCHWC_TYPE_S8S8S32;
    ukernelFilterInnerBlock = IREE::Codegen::ConvFilterInnerBlock::K0C0;
  } else {
    return rewriter.notifyMatchFailure(op,
                                       "unsupported conv_nchwc element types");
  }
  if (*filterInnerBlock != ukernelFilterInnerBlock) {
    return rewriter.notifyMatchFailure(
        op, "filter inner block does not match the conv_nchwc ukernel");
  }

  auto cDims = linalg::inferConvolutionDims(op);
  if (failed(cDims) || cDims->strides.size() != 2 ||
      cDims->dilations.size() != 2) {
    return rewriter.notifyMatchFailure(op, "failed to infer conv dims");
  }
  // TODO(#24760): plumb dilation_h/w as ukernel operands and honor them
  // in the ukernels (window expression currently assumes unit dilation).
  if (cDims->dilations[0] != 1 || cDims->dilations[1] != 1) {
    return rewriter.notifyMatchFailure(op, "only dilation=1 supported for now");
  }
  int64_t strideH = cDims->strides[0];
  int64_t strideW = cDims->strides[1];

  if (isInitializedToZero(output)) {
    // Not setting flags |= IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE, so the conv op
    // won't read the existing accumulator, so its defining op can be discarded.
    if (auto fillOp = output.getDefiningOp<linalg::FillOp>()) {
      output = fillOp.getDpsInitOperand(0)->get();
    }
  } else {
    // Tell the conv op to read the existing accumulator.
    flags |= IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE;
  }

  flags |= IREE_UK_FLAG_CONV_NCHWC_ALLOW_GENERIC_FALLBACK_TILE_FUNCTION;

  Location loc = op.getLoc();

  auto dimAsIndex = [&](Value v, int64_t d) -> Value {
    return tensor::DimOp::create(rewriter, loc, v, d);
  };

  // The data-tiled conv generic matcher guarantees the canonical operand
  // layouts. k0 and c0 are read from the output and the input, where their
  // position does not depend on the filter inner block.
  Value n = dimAsIndex(input, 0);
  Value icOuter = dimAsIndex(input, 1);
  Value ocOuter = dimAsIndex(filter, 0);
  Value fh = dimAsIndex(filter, 2);
  Value fw = dimAsIndex(filter, 3);
  Value k0 = arith::IndexCastOp::create(rewriter, loc, rewriter.getI32Type(),
                                        dimAsIndex(output, 4));
  Value c0 = arith::IndexCastOp::create(rewriter, loc, rewriter.getI32Type(),
                                        dimAsIndex(input, 4));
  Value oh = dimAsIndex(output, 2);
  Value ow = dimAsIndex(output, 3);

  Value strideHVal = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(strideH));
  Value strideWVal = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(strideW));
  Value flagsVal = arith::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(flags));

  auto fn = getFnNameAndDefAttrs(ukernelName, rewriter, targetAttr);
  SmallVector<Type> returnTypes =
      getUKernelGenericReturnTypes(targetAttr, outputType);

  // Ukernel signature order: (N, OC_outer, OH, OW, IC_outer, FH, FW, k0, c0,
  // stride_h, stride_w, flags).
  SmallVector<Value> otherOperands{n,       ocOuter,    oh,         ow,
                                   icOuter, fh,         fw,         k0,
                                   c0,      strideHVal, strideWVal, flagsVal};
  // Per operand, the strides of the outer dims are passed to the ukernel. These
  // operands are views of large packed tensors (via tensor.extract_slice), so
  // each outer dim's stride comes from the parent layout and can't be assumed
  // from the slice shape. We only block input/output channels, so the inner
  // block dims (c0, k0) are contiguous and walked with compile-time strides and
  // they don't require runtime strides; the remaining iterated dims need one.
  //   input  [N, IC/c0, H, W, c0]:                 strides of dims 0, 1, 2 ->
  //     (input_stride_n, input_stride_ic_outer, input_stride_h)
  //   filter [OC/k0, IC/c0, FH, FW, inner block]:  strides of dims 0, 1, 2 ->
  //     (filter_stride_oc_outer, filter_stride_ic_outer, filter_stride_fh)
  //   output [N, OC/k0, OH, OW, k0]:               strides of dims 0, 1, 2 ->
  //     (output_stride_n, output_stride_oc_outer, output_stride_oh)
  SmallVector<SmallVector<int64_t>> stridedDims = {
      {0, 1, 2}, {0, 1, 2}, {0, 1, 2}};
  auto genericMicroKernelOp = IREE::Codegen::UKernelGenericOp::create(
      rewriter, loc, returnTypes, fn.name, ValueRange{input, filter}, output,
      otherOperands,
      /*fn_def_attrs=*/rewriter.getDictionaryAttr(fn.defAttrs), stridedDims);
  return cast<IREE::Codegen::UKernelOpInterface>(
      genericMicroKernelOp.getOperation());
}

static FailureOr<IREE::Codegen::UKernelOpInterface>
matchDAGForUKernel(RewriterBase &rewriter, linalg::PackOp op,
                   bool /*skipIntermediateRoundings*/) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  const char ukernelName[] = "pack";
  if (!targetAttr || !hasUkernel(targetAttr.getConfiguration(), ukernelName)) {
    return failure();
  }
  Value in = op.getSource();
  Value out = op.getDest();
  auto inType = cast<ShapedType>(in.getType());
  auto outType = cast<ShapedType>(out.getType());
  Type inElemType = inType.getElementType();
  Type outElemType = outType.getElementType();
  uint32_t flags = 0;
  if (inElemType.isSignlessInteger(8) && outElemType.isSignlessInteger(8)) {
    flags = IREE_UK_FLAG_PACK_TYPE_I8I8;
  } else if (inElemType.isSignlessInteger(32) &&
             outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_PACK_TYPE_I32I32;
  } else if (inElemType.isF32() && outElemType.isF32()) {
    flags = IREE_UK_FLAG_PACK_TYPE_F32F32;
  } else if (inElemType.isF16() && outElemType.isF16()) {
    flags = IREE_UK_FLAG_PACK_TYPE_F16F16;
  } else if (inElemType.isBF16() && outElemType.isBF16()) {
    flags = IREE_UK_FLAG_PACK_TYPE_BF16BF16;
  } else {
    return rewriter.notifyMatchFailure(
        op, "unsupported combination of element types");
  }

  if (inType.getRank() != 2) {
    return rewriter.notifyMatchFailure(op, "expected input to be 2D");
  }

  if (outType.getRank() != 4) {
    return rewriter.notifyMatchFailure(op, "expected output to be 4D");
  }

  int64_t innerDimsPos[2] = {0, 1};
  ArrayRef<int64_t> innerDimsPosArr = op.getInnerDimsPos();
  if (!innerDimsPosArr.empty()) {
    innerDimsPos[0] = innerDimsPosArr[0];
    innerDimsPos[1] = innerDimsPosArr[1];
  }

  int64_t outerDimsPerm[2] = {0, 1};
  ArrayRef<int64_t> outerDimsPosArr = op.getOuterDimsPerm();
  if (!outerDimsPosArr.empty()) {
    outerDimsPerm[0] = outerDimsPosArr[0];
    outerDimsPerm[1] = outerDimsPosArr[1];
  }

  if (innerDimsPos[0] == 0 && innerDimsPos[1] == 1) {
    // nothing to do
  } else if (innerDimsPos[0] == 1 && innerDimsPos[1] == 0) {
    flags |= IREE_UK_FLAG_PACK_TRANSPOSE_INNER;
  } else {
    return rewriter.notifyMatchFailure(op, "unsupported inner_dims_pos");
  }

  if (outerDimsPerm[0] == 0 && outerDimsPerm[1] == 1) {
    // nothing to do
  } else if (outerDimsPerm[0] == 1 && outerDimsPerm[1] == 0) {
    flags |= IREE_UK_FLAG_PACK_TRANSPOSE_OUTER;
  } else {
    return rewriter.notifyMatchFailure(op, "unsupported outer_dims_perm");
  }

  Location loc = op.getLoc();
  Type i64 = rewriter.getI64Type();

  // The ukernel requires a padding value of type i64. When the element type is
  // a narrower N-bit type, only the least significant N bits of the i64 padding
  // value are used.
  Value paddingVal = op.getPaddingValue();
  // If the pack op didn't have a padding_value attribute, default to 0.
  if (!paddingVal) {
    paddingVal = arith::ConstantOp::create(rewriter, loc, i64,
                                           rewriter.getZeroAttr(i64));
  }
  int paddingValBitWidth = paddingVal.getType().getIntOrFloatBitWidth();
  // Non-integer element types get bitcast to integer of same bit width.
  if (!paddingVal.getType().isSignlessInteger()) {
    Type sameWidthIntType = rewriter.getIntegerType(paddingValBitWidth);
    if (!sameWidthIntType) {
      return rewriter.notifyMatchFailure(op, "no integer type with this width");
    }
    paddingVal =
        arith::BitcastOp::create(rewriter, loc, sameWidthIntType, paddingVal);
  }
  // Element types > 64bits could be supported, when the padding value is a
  // repeating 64-bit pattern. For now, we leave this as not-yet-implemented.
  if (paddingValBitWidth > 64) {
    return rewriter.notifyMatchFailure(op,
                                       "unsupported padding_value bit width");
  }
  // Integers narrower than 64 bit get extended to 64 bits, it doesn't matter
  // how, as the high bits are unused.
  if (paddingValBitWidth < 64) {
    paddingVal = arith::ExtUIOp::create(rewriter, loc, i64, paddingVal);
  }
  Value inSize0 = tensor::DimOp::create(rewriter, loc, in, 0);
  Value inSize1 = tensor::DimOp::create(rewriter, loc, in, 1);
  Value outSize0 = tensor::DimOp::create(rewriter, loc, out, 0);
  Value outSize1 = tensor::DimOp::create(rewriter, loc, out, 1);
  Value outSize2 = tensor::DimOp::create(rewriter, loc, out, 2);
  Value outSize3 = tensor::DimOp::create(rewriter, loc, out, 3);
  Value flagsVal = arith::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(flags));
  auto fn = getFnNameAndDefAttrs(ukernelName, rewriter, targetAttr);
  SmallVector<Type> returnTypes =
      getUKernelGenericReturnTypes(targetAttr, outType);
  auto genericMicroKernelOp = IREE::Codegen::UKernelGenericOp::create(
      rewriter, loc, returnTypes, fn.name, in, out,
      ValueRange{inSize0, inSize1, outSize0, outSize1, outSize2, outSize3,
                 paddingVal, flagsVal},
      /*fn_def_attrs=*/rewriter.getDictionaryAttr(fn.defAttrs),
      /*num_strided_outer_dims=*/2);
  return cast<IREE::Codegen::UKernelOpInterface>(
      genericMicroKernelOp.getOperation());
}

static FailureOr<IREE::Codegen::UKernelOpInterface>
matchDAGForUKernel(RewriterBase &rewriter, linalg::UnPackOp op,
                   bool /*skipIntermediateRoundings*/) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  const char ukernelName[] = "unpack";
  if (!targetAttr || !hasUkernel(targetAttr.getConfiguration(), ukernelName)) {
    return failure();
  }
  Value in = op.getSource();
  Value out = op.getDest();
  auto inType = cast<ShapedType>(in.getType());
  auto outType = cast<ShapedType>(out.getType());
  Type inElemType = inType.getElementType();
  Type outElemType = outType.getElementType();
  uint32_t flags = 0;
  if (inElemType.isSignlessInteger(32) && outElemType.isSignlessInteger(32)) {
    flags = IREE_UK_FLAG_UNPACK_TYPE_I32I32;
  } else if (inElemType.isF32() && outElemType.isF32()) {
    flags = IREE_UK_FLAG_UNPACK_TYPE_F32F32;
  } else if (inElemType.isF16() && outElemType.isF16()) {
    flags = IREE_UK_FLAG_UNPACK_TYPE_F16F16;
  } else if (inElemType.isBF16() && outElemType.isBF16()) {
    flags = IREE_UK_FLAG_UNPACK_TYPE_BF16BF16;
  } else {
    return rewriter.notifyMatchFailure(
        op, "unsupported combination of element types");
  }

  if (inType.getRank() != 4) {
    return rewriter.notifyMatchFailure(op, "expected input to be 4D");
  }

  if (outType.getRank() != 2) {
    return rewriter.notifyMatchFailure(op, "expected output to be 2D");
  }

  int64_t innerDimsPos[2] = {0, 1};
  ArrayRef<int64_t> innerDimsPosArr = op.getInnerDimsPos();
  if (!innerDimsPosArr.empty()) {
    innerDimsPos[0] = innerDimsPosArr[0];
    innerDimsPos[1] = innerDimsPosArr[1];
  }

  int64_t outerDimsPerm[2] = {0, 1};
  ArrayRef<int64_t> outerDimsPosArr = op.getOuterDimsPerm();
  if (!outerDimsPosArr.empty()) {
    outerDimsPerm[0] = outerDimsPosArr[0];
    outerDimsPerm[1] = outerDimsPosArr[1];
  }

  if (innerDimsPos[0] == 0 && innerDimsPos[1] == 1) {
    // nothing to do
  } else if (innerDimsPos[0] == 1 && innerDimsPos[1] == 0) {
    flags |= IREE_UK_FLAG_UNPACK_TRANSPOSE_INNER;
  } else {
    return rewriter.notifyMatchFailure(op, "unsupported inner_dims_pos");
  }

  if (outerDimsPerm[0] == 0 && outerDimsPerm[1] == 1) {
    // nothing to do
  } else if (outerDimsPerm[0] == 1 && outerDimsPerm[1] == 0) {
    flags |= IREE_UK_FLAG_UNPACK_TRANSPOSE_OUTER;
  } else {
    return rewriter.notifyMatchFailure(op, "unsupported outer_dims_perm");
  }

  Location loc = op.getLoc();
  Value inSize0 = tensor::DimOp::create(rewriter, loc, in, 0);
  Value inSize1 = tensor::DimOp::create(rewriter, loc, in, 1);
  Value inSize2 = tensor::DimOp::create(rewriter, loc, in, 2);
  Value inSize3 = tensor::DimOp::create(rewriter, loc, in, 3);
  Value outSize0 = tensor::DimOp::create(rewriter, loc, out, 0);
  Value outSize1 = tensor::DimOp::create(rewriter, loc, out, 1);
  Value flagsVal = arith::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(flags));
  auto fn = getFnNameAndDefAttrs(ukernelName, rewriter, targetAttr);
  SmallVector<Type> returnTypes =
      getUKernelGenericReturnTypes(targetAttr, outType);
  auto genericMicroKernelOp = IREE::Codegen::UKernelGenericOp::create(
      rewriter, loc, returnTypes, fn.name, in, out,
      ValueRange{inSize0, inSize1, inSize2, inSize3, outSize0, outSize1,
                 flagsVal},
      /*fn_def_attrs=*/rewriter.getDictionaryAttr(fn.defAttrs),
      /*num_strided_outer_dims=*/2);
  return cast<IREE::Codegen::UKernelOpInterface>(
      genericMicroKernelOp.getOperation());
}

static uint32_t
getFlagForUserAndOperandTypes(IREE::Encoding::EncodingAttr encoding,
                              ArrayRef<Type> operandTypes) {
  // There are currently no batch_mmt4d ukernels, so check for no batch
  // dimension.
  auto cDims = IREE::Encoding::getEncodingContractionDims(encoding);
  if (succeeded(cDims) && (!cDims->batch.empty() || operandTypes.size() != 3)) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_NONE;
  }

  Type lhs = operandTypes[0];
  Type rhs = operandTypes[1];
  Type out = operandTypes[2];

  if (lhs.isF32() && rhs.isF32() && out.isF32()) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_MATMUL_F32F32F32;
  } else if (lhs.isF16() && rhs.isF16() && out.isF32()) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_MATMUL_F16F16F32;
  } else if (lhs.isF16() && rhs.isF16() && out.isF16()) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_MATMUL_F16F16F16;
  } else if (lhs.isBF16() && rhs.isBF16() && out.isF32()) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_MATMUL_BF16BF16F32;
  } else if (lhs.isBF16() && rhs.isBF16() && out.isBF16()) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_MATMUL_BF16BF16BF16;
  } else if (lhs.isSignlessInteger(8) && rhs.isSignlessInteger(8) &&
             out.isSignlessInteger(32)) {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_MATMUL_I8I8I32;
  } else {
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERATION_NONE;
  }
}

static uint32_t getFlagForIndex(int64_t operandIndex) {
  switch (operandIndex) {
  case IREE::Encoding::MATMUL_LHS:
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERAND_ROLE_LHS;
  case IREE::Encoding::MATMUL_RHS:
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERAND_ROLE_RHS;
  case IREE::Encoding::MATMUL_RESULT:
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERAND_ROLE_RESULT;
  default:
    return IREE_UK_FLAG_QUERY_TILE_SIZES_OPERAND_ROLE_NONE;
  }
}

static FailureOr<IREE::Codegen::UKernelOpInterface>
matchDAGForUKernel(RewriterBase &rewriter, IREE::Codegen::QueryTileSizesOp op,
                   bool /*skipIntermediateRoundings*/) {
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(op);
  const char ukernelName[] = "query_tile_sizes.2d";
  if (!targetAttr || !hasUkernel(targetAttr.getConfiguration(), ukernelName)) {
    return failure();
  }
  auto tensorType = dyn_cast<RankedTensorType>(op.getTensorType());
  if (!tensorType) {
    return rewriter.notifyMatchFailure(op,
                                       "need a ranked tensor type attribute");
  }
  if (tensorType.getRank() != 2) {
    return rewriter.notifyMatchFailure(op, "only the 2D case is implemented");
  }
  Attribute tensorEncoding = tensorType.getEncoding();
  if (!tensorEncoding) {
    return rewriter.notifyMatchFailure(op,
                                       "tensorType does not have encodings");
  }
  IREE::Encoding::EncodingAttr encoding;
  if (auto encodingAttr =
          dyn_cast<IREE::Encoding::EncodingAttr>(tensorEncoding)) {
    encoding = encodingAttr;
  } else if (auto layoutAttr =
                 dyn_cast<IREE::Encoding::LayoutAttr>(tensorEncoding)) {
    if (layoutAttr.getLayouts().size() != 1) {
      return rewriter.notifyMatchFailure(op, "only single layout is handled");
    }
    auto encodingLayoutAttr = dyn_cast<IREE::CPU::VMVXEncodingResolverAttr>(
        layoutAttr.getLayouts().getValue()[0]);
    if (!encodingLayoutAttr || !encodingLayoutAttr.getConfiguration()) {
      return rewriter.notifyMatchFailure(
          op, "only VMVX encoding resolver with a configuration is handled");
    }

    DictionaryAttr dictAttr = encodingLayoutAttr.getConfiguration();
    std::optional<NamedAttribute> maybeEncodingAttr =
        dictAttr.getNamed("encoding_attr");
    if (!maybeEncodingAttr ||
        !isa<IREE::Encoding::EncodingAttr>(maybeEncodingAttr->getValue())) {
      return rewriter.notifyMatchFailure(op, "EncodingAttr is not found");
    }
    encoding =
        cast<IREE::Encoding::EncodingAttr>(maybeEncodingAttr->getValue());
  }
  if (!encoding) {
    return rewriter.notifyMatchFailure(op, "no encoding attribute");
  }

  llvm::Repeated<Type> resultTypes(tensorType.getRank(),
                                   rewriter.getIndexType());
  SmallVector<Value> inputValues;
  Location loc = op.getLoc();
  for (int64_t i : tensorType.getShape()) {
    inputValues.push_back(arith::ConstantIndexOp::create(rewriter, loc, i));
  }
  uint32_t flagForUserAndOperandTypes =
      getFlagForUserAndOperandTypes(encoding, encoding.getElementTypesArray());
  uint32_t flagForIndex =
      getFlagForIndex(encoding.getOperandIndex().getValue().getZExtValue());
  if (!flagForUserAndOperandTypes || !flagForIndex) {
    return rewriter.notifyMatchFailure(op, "unhandled encoding");
  }
  inputValues.push_back(arith::ConstantIntOp::create(
      rewriter, loc, flagForUserAndOperandTypes | flagForIndex, 32));
  auto fn = getFnNameAndDefAttrs(ukernelName, rewriter, targetAttr);
  auto genericMicroKernelOp = IREE::Codegen::UKernelGenericOp::create(
      rewriter, loc, resultTypes, fn.name, inputValues, /*outs=*/ValueRange{},
      /*other_operands=*/ValueRange{},
      /*fn_def_attrs=*/rewriter.getDictionaryAttr(fn.defAttrs),
      /*strided_dims=*/nullptr);
  return cast<IREE::Codegen::UKernelOpInterface>(
      genericMicroKernelOp.getOperation());
}

namespace {

using TargetPredicate = std::function<bool(IREE::HAL::ExecutableTargetAttr)>;

template <typename OpType>
struct LowerToUKernelPattern : OpRewritePattern<OpType> {
  LowerToUKernelPattern(MLIRContext *context, TargetPredicate targetPredicate,
                        bool skipIntermediateRoundings = false)
      : OpRewritePattern<OpType>(context), targetPredicate(targetPredicate),
        skipIntermediateRoundings(skipIntermediateRoundings) {}

  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    if (targetPredicate &&
        !targetPredicate(IREE::HAL::ExecutableTargetAttr::lookup(op))) {
      return failure();
    }
    FailureOr<IREE::Codegen::UKernelOpInterface> ukernelOp =
        matchDAGForUKernel(rewriter, op, skipIntermediateRoundings);
    if (failed(ukernelOp)) {
      return rewriter.notifyMatchFailure(
          op, "failed to find microkernel op to replace with");
    }
    SmallVector<Value> results = ukernelOp.value()->getResults();
    results.truncate(op->getNumResults());
    rewriter.replaceOp(op, results);
    return success();
  }

  TargetPredicate targetPredicate;
  bool skipIntermediateRoundings;
};

} // namespace

void CPULowerToUKernelsPass::runOnOperation() {
  MLIRContext *context = &getContext();
  RewritePatternSet patterns(context);
  // Enabling a lowering of an op to a microkernel is a trade-off between the
  // potential performance advantage of a microkernel over pure code generation
  // for that op, and the potential benefits of fusions. Indeed, once an op
  // lowered into a microkernel, it will never be fused at any MLIR level.
  // Since microkernels are linked as bitcode, they will still undergo LTO-like
  // optimization in their calling contexts, but we shouldn't expect this to
  // achieve similar results as fusing structured ops.

  // These patterns are unconditionally enabled, because we have strong evidence
  // that it is difficult for codegen to consistently approach microkernels
  // performance, and that consideration overrides the benefit of fusions for
  // these ops.
  auto allTargets = [](auto target) { return true; };
  patterns.insert<LowerToUKernelPattern<linalg::Mmt4DOp>,
                  LowerToUKernelPattern<linalg::PackOp>,
                  LowerToUKernelPattern<linalg::UnPackOp>,
                  LowerToUKernelPattern<linalg::GenericOp>>(
      context, allTargets, skipIntermediateRoundings);
  // These patterns are inherently specific to the VMVX backend.
  patterns.insert<LowerToUKernelPattern<IREE::Codegen::QueryTileSizesOp>>(
      context, isVMVXBackend);
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
    return signalPassFailure();
  }
}

std::unique_ptr<OperationPass<>>
createCPULowerToUKernelsPass(bool skipIntermediateRoundings) {
  return std::make_unique<CPULowerToUKernelsPass>(skipIntermediateRoundings);
}

} // namespace mlir::iree_compiler
