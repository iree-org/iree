// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Utils/Utils.h"

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenOps.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/UKernelOps.h"
#include "iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUDialect.h"
#include "iree/compiler/Codegen/Interfaces/ProcessorOpInterfaces.h"
#include "iree/compiler/Codegen/Interfaces/UKernelOpInterface.h"
#include "iree/compiler/Codegen/Utils/CPUUtils.h"
#include "iree/compiler/Codegen/Utils/SliceUtils.h"
#include "iree/compiler/Dialect/Encoding/Utils/ElementPackingUtils.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExprVisitor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#define DEBUG_TYPE "iree-codegen-utils"

constexpr char kCpuFeaturesAttrName[] = "cpu_features";
constexpr char kDataLayoutAttrName[] = "data_layout";
constexpr char kTargetInfoAttrName[] = "iree_codegen.target_info";
constexpr char kTargetTripleAttrName[] = "target_triple";
// For optimal performance we always want to copy 128 bits
constexpr int64_t kPreferredCopyNumBits = 128;

namespace mlir::iree_compiler {

//===----------------------------------------------------------------------===//
// Utility functions to get entry points
//===----------------------------------------------------------------------===//

std::optional<IREE::HAL::ExecutableExportOp>
getEntryPoint(mlir::FunctionOpInterface funcOp) {
  auto variantOp = funcOp->getParentOfType<IREE::HAL::ExecutableVariantOp>();
  if (!variantOp) {
    return std::nullopt;
  }

  for (auto op : variantOp.getExportOps()) {
    if (op.getSymName() == funcOp.getName()) {
      return op;
    }
  }
  return std::nullopt;
}

IREE::Codegen::DispatchConfigOp
getDispatchConfigOp(mlir::FunctionOpInterface funcOp) {
  auto moduleOp = funcOp->getParentOfType<ModuleOp>();
  if (!moduleOp) {
    return {};
  }
  for (auto configOp : moduleOp.getOps<IREE::Codegen::DispatchConfigOp>()) {
    if (configOp.getFunctionRef() == funcOp.getName()) {
      return configOp;
    }
  }
  return {};
}

bool isEntryPoint(mlir::FunctionOpInterface func) {
  return func.isPublic() && getEntryPoint(func);
}

FailureOr<int64_t>
getStaticShapeSizeInBits(ShapedType shapedType,
                         llvm::function_ref<int64_t(Type)> getElementBitWidth) {
  int64_t size = 1;
  for (int64_t dimSize : shapedType.getShape()) {
    if (ShapedType::isDynamic(dimSize)) {
      continue;
    }
    if (llvm::MulOverflow(size, dimSize, size)) {
      return failure();
    }
  }
  Type elementType = shapedType.getElementType();
  if (auto shapedElementType = dyn_cast<ShapedType>(elementType)) {
    FailureOr<int64_t> elementBits =
        getStaticShapeSizeInBits(shapedElementType, getElementBitWidth);
    if (failed(elementBits) || llvm::MulOverflow(size, *elementBits, size)) {
      return failure();
    }
  } else if (llvm::MulOverflow(size, getElementBitWidth(elementType), size)) {
    return failure();
  }
  return size;
}

std::optional<StringRef> getConfigCpuFeatures(DictionaryAttr targetConfig) {
  auto attr = targetConfig.getAs<StringAttr>(kCpuFeaturesAttrName);
  if (attr) {
    return attr.getValue();
  }
  return std::nullopt;
}
void addConfigCpuFeatures(MLIRContext *context, StringRef cpuFeaturesStr,
                          SmallVectorImpl<NamedAttribute> &config) {
  config.emplace_back(StringAttr::get(context, kCpuFeaturesAttrName),
                      StringAttr::get(context, cpuFeaturesStr));
}

std::optional<StringRef> getConfigDataLayout(DictionaryAttr targetConfig) {
  auto attr = targetConfig.getAs<StringAttr>(kDataLayoutAttrName);
  if (attr) {
    return attr.getValue();
  }
  return std::nullopt;
}
void addConfigDataLayout(MLIRContext *context, StringRef dataLayoutStr,
                         SmallVectorImpl<NamedAttribute> &config) {
  config.emplace_back(StringAttr::get(context, kDataLayoutAttrName),
                      StringAttr::get(context, dataLayoutStr));
}

IREE::Codegen::TargetInfoAttrInterface
getConfigTargetInfo(DictionaryAttr targetConfig) {
  return targetConfig.getAs<IREE::Codegen::TargetInfoAttrInterface>(
      kTargetInfoAttrName);
}
void addConfigTargetInfo(MLIRContext *context,
                         IREE::Codegen::TargetInfoAttrInterface targetAttr,
                         SmallVectorImpl<NamedAttribute> &config) {
  config.emplace_back(StringAttr::get(context, kTargetInfoAttrName),
                      targetAttr);
}

std::optional<StringRef> getConfigTargetTriple(DictionaryAttr targetConfig) {
  auto attr = targetConfig.getAs<StringAttr>(kTargetTripleAttrName);
  if (attr) {
    return attr.getValue();
  }
  return std::nullopt;
}
void addConfigTargetTriple(MLIRContext *context, StringRef targetTripleStr,
                           SmallVectorImpl<NamedAttribute> &config) {
  config.emplace_back(StringAttr::get(context, kTargetTripleAttrName),
                      StringAttr::get(context, targetTripleStr));
}

std::optional<llvm::Triple> getTargetTriple(DictionaryAttr attr) {
  auto triple = getConfigTargetTriple(attr);
  if (!triple) {
    return std::nullopt;
  }
  return llvm::Triple(triple.value().str());
}

const char *getIreeArchNameForTargetTriple(llvm::Triple triple) {
  if (triple.isX86()) {
    return triple.isArch64Bit() ? "x86_64" : "x86_32";
  }
  if (triple.isWasm()) {
    return triple.isArch64Bit() ? "wasm_64" : "wasm_32";
  }
  if (triple.isAArch64()) {
    return "arm_64";
  }
  if (triple.isARM()) {
    return "arm_32";
  }
  if (triple.isRISCV64()) {
    return "riscv_64";
  }
  if (triple.isRISCV32()) {
    return "riscv_32";
  }
  return "unknown";
}

bool isLLVMCPUBackend(IREE::HAL::ExecutableTargetAttr targetAttr) {
  return targetAttr && targetAttr.getBackend().getValue() == "llvm-cpu";
}

bool isVMVXBackend(IREE::HAL::ExecutableTargetAttr targetAttr) {
  return targetAttr && targetAttr.getBackend().getValue().starts_with("vmvx");
}

bool isROCMBackend(IREE::HAL::ExecutableTargetAttr targetAttr) {
  return targetAttr && targetAttr.getBackend().getValue().starts_with("rocm");
}

bool isWebGPUBackend(IREE::HAL::ExecutableTargetAttr targetAttr) {
  return targetAttr && targetAttr.getBackend().getValue().starts_with("webgpu");
}

bool isGPUBackend(IREE::HAL::ExecutableTargetAttr targetAttr) {
  if (!targetAttr) {
    return false;
  }
  StringRef backend = targetAttr.getBackend().getValue();
  return backend.starts_with("rocm") || backend.starts_with("cuda") ||
         backend.starts_with("vulkan") || backend.starts_with("metal") ||
         backend.starts_with("webgpu");
}

static const char *getDefaultEnabledUkernels(DictionaryAttr targetConfig) {
  const char *kNone = "none";
  if (isX86_64(targetConfig)) {
    return "mmt4d";
  }
  if (isAArch64(targetConfig)) {
    return "mmt4d";
  }
  // Auto-enable mmt4d for IME-capable RISC-V targets so callers do not need
  // --iree-llvmcpu-enable-ukernels=mmt4d explicitly. Plain +v targets are
  // unaffected; they still require the explicit flag.
  if (isRISCV64(targetConfig) && hasFeature(targetConfig, "+xsmtvdot")) {
    return "mmt4d";
  }
  return kNone;
}

bool hasUkernel(DictionaryAttr targetConfig, StringRef ukernelName) {
  auto enabledUkernels = targetConfig.getAs<StringAttr>("ukernels");

  StringRef enabledUkernelsStr;
  if (enabledUkernels) {
    enabledUkernelsStr = enabledUkernels.getValue();
  } else {
    enabledUkernelsStr = "default";
  }
  // Resolve `default`.
  if (enabledUkernelsStr == "default") {
    enabledUkernelsStr = getDefaultEnabledUkernels(targetConfig);
  }
  // Resolve `none`.
  if (enabledUkernelsStr == "none") {
    return false;
  }
  // Resolve `all`.
  if (enabledUkernelsStr == "all") {
    return true;
  }
  // If `ukernelName` is empty, the question is "are ukernels enabled at all?"
  // At this point, we already know that enabledUkernelsStr != "none".
  if (ukernelName.empty()) {
    return !enabledUkernelsStr.empty();
  }
  while (!enabledUkernelsStr.empty()) {
    auto split = enabledUkernelsStr.split(',');
    if (split.first == ukernelName) {
      return true;
    }
    enabledUkernelsStr = split.second;
  }
  return false;
}

bool hasLlvmUkernel(DictionaryAttr targetConfig, StringRef ukernelCategory) {
  auto enabled = targetConfig.getAs<StringAttr>("llvm_ukernels");
  StringRef enabledStr = enabled ? enabled.getValue() : StringRef{};
  // No `default`/`none`/`all` resolution: empty means off, anything else is
  // a comma-separated list of categories. If the caller passes an empty
  // `ukernelCategory`, the question is "is any LLVM-ukernel category
  // enabled?".
  if (enabledStr.empty()) {
    return false;
  }
  if (ukernelCategory.empty()) {
    return true;
  }
  while (!enabledStr.empty()) {
    auto split = enabledStr.split(',');
    if (split.first == ukernelCategory) {
      return true;
    }
    enabledStr = split.second;
  }
  return false;
}

// TODO(dcaballe): If we have to check for a significantly large number of
// features in the future, we may want to consider a persistent state to carry
// over processed HAL information or keeping the TTI instance alive and query
// subtarget features data structure.
bool hasFeature(DictionaryAttr targetConfig, StringRef feature) {
  std::optional<StringRef> features = getConfigCpuFeatures(targetConfig);
  if (!features) {
    return false;
  }

  // Find feature string in list of features, making sure that we don't match a
  // sub-string.
  std::stringstream sstream(features->str());
  std::string str;
  while (std::getline(sstream, str, ',')) {
    if (str == feature) {
      return true;
    }
  }

  return false;
}

bool isInnerTiledEnabled(DictionaryAttr targetConfig) {
  auto enabled = dyn_cast_if_present<BoolAttr>(
      targetConfig ? targetConfig.get("enable_inner_tiled") : Attribute());
  return enabled && enabled.getValue();
}

bool isX86(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().isX86();
}

bool isX86_64(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().getArch() == llvm::Triple::x86_64;
}

bool isAArch64(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().isAArch64();
}

bool isRISCV(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().isRISCV();
}

bool isRISCV32(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().isRISCV32();
}

bool isRISCV64(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().isRISCV64();
}

bool isWasm(DictionaryAttr targetConfig) {
  std::optional<llvm::Triple> triple = getTargetTriple(targetConfig);
  return triple && triple.value().isWasm();
}

std::array<int64_t, 3> getMaxWorkgroupCount(DictionaryAttr targetConfig) {
  // TODO(MaheshRavishankar): For now the target info is only available for
  // GPUs, and is recorded in the configuration with the name `iree.gpu.target`.
  // Fix this to be `iree.codegen.target`.
  IREE::Codegen::TargetInfoAttrInterface targetInfo =
      getConfigTargetInfo(targetConfig);
  if (!targetInfo) {
    return {ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic};
  }
  return targetInfo.getMaximumWorkgroupCount();
}
std::array<int64_t, 3> getMaxWorkgroupCount(Operation *op) {
  if (auto target = IREE::HAL::ExecutableTargetAttr::lookup(op)) {
    return getMaxWorkgroupCount(target.getConfiguration());
  }
  return {ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic};
}

bool isReadOnly(Value v) {
  Operation *definingOp = v.getDefiningOp();
  if (!definingOp) {
    return false;
  }
  return TypeSwitch<Operation *, bool>(definingOp)
      .Case([&](arith::ConstantOp constantOp) { return true; })
      .Case<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(
          [&](auto op) { return isReadOnly(op.getSrc()); })
      .Case<tensor::CastOp, tensor::ExtractSliceOp>(
          [&](auto op) { return isReadOnly(op.getSource()); })
      .Case([&](IREE::TensorExt::DispatchTensorLoadOp loadOp) {
        return cast<IREE::TensorExt::DispatchTensorType>(
                   loadOp.getSource().getType())
                   .getAccess() == IREE::TensorExt::TensorAccess::ReadOnly;
      })
      .Default(false);
}

LogicalResult duplicateTensorEmptyOps(OpBuilder &b, tensor::EmptyOp emptyOp) {
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPoint(emptyOp);
  SmallVector<OpOperand *> uses = llvm::map_to_vector(
      emptyOp->getUses(), [](OpOperand &use) { return &use; });
  // Keep the original op for the first use; clone for the rest. If the empty
  // op has zero or one uses there's nothing to duplicate, and `std::next` on
  // an empty vector's begin is past-end UB.
  if (uses.size() < 2) {
    return success();
  }
  for (auto use : llvm::make_range(std::next(uses.begin()), uses.end())) {
    auto newOp = cast<tensor::EmptyOp>(b.clone(*emptyOp.getOperation()));
    Operation *user = use->getOwner();
    user->setOperand(use->getOperandNumber(), newOp);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Setting CustomOp Lowering config.
//===----------------------------------------------------------------------===//

static std::tuple<SmallVector<Operation *>, SetVector<Value>>
getNonConstantValuesDefinedFromAbove(Region &region) {
  llvm::SetVector<Value> valuesDefinedFromAbove;
  mlir::getUsedValuesDefinedAbove(region, valuesDefinedFromAbove);
  SmallVector<Operation *> constants;
  SetVector<Value> erasedVals;
  for (auto value : valuesDefinedFromAbove) {
    Attribute constVal;
    if (!matchPattern(value, m_Constant(&constVal))) {
      continue;
    }
    if (!isa<IntegerAttr, FloatAttr>(constVal)) {
      continue;
    }
    constants.push_back(value.getDefiningOp());
    erasedVals.insert(value);
  }
  valuesDefinedFromAbove.set_subtract(erasedVals);
  return {constants, valuesDefinedFromAbove};
}

/// Listener to track mapping from operations in the body of a cloned custom op
/// back to the original operations in the body of the original custom op.
class CustomOpConfigListener : public RewriterBase::Listener {
public:
  CustomOpConfigListener(IREE::LinalgExt::CustomOp origCustomOp,
                         IREE::LinalgExt::CustomOp clonedCustomOp) {
    for (auto [origOp, clonedOp] :
         llvm::zip_equal(origCustomOp.getBody()->without_terminator(),
                         clonedCustomOp.getBody()->without_terminator())) {
      clonedOpToOrigOp[&clonedOp] = &origOp;
    }
  }
  void notifyOperationErased(Operation *op) override {
    clonedOpToOrigOp.erase(op);
  }
  void notifyOperationReplaced(Operation *op, Operation *replacement) override {
    auto it = clonedOpToOrigOp.find(op);
    if (it != clonedOpToOrigOp.end()) {
      Operation *origOp = it->second;
      clonedOpToOrigOp.erase(it);
      clonedOpToOrigOp[replacement] = origOp;
    }
  }
  void notifyOperationReplaced(Operation *op,
                               ValueRange replacements) override {
    Operation *replacementOp = nullptr;
    for (auto val : replacements) {
      Operation *definingOp = getDefiningOp(val);
      if (!definingOp) {
        // One of the replacements is definitely not from an op. Bail
        // immediately.
        return;
      }
      if (replacementOp) {
        if (definingOp != replacementOp) {
          // No consistent replacementOp. Bail.
          return;
        }
      } else {
        replacementOp = definingOp;
      }
    }
    if (replacementOp && replacementOp->getName() == op->getName()) {
      notifyOperationReplaced(op, replacementOp);
    }
  }

  // Helper methods to get back the orig op for the cloned op.
  std::optional<Operation *> getOrigOp(Operation *clonedOp) {
    auto it = clonedOpToOrigOp.find(clonedOp);
    if (it == clonedOpToOrigOp.end()) {
      return std::nullopt;
    }
    return it->second;
  }

private:
  llvm::MapVector<Operation *, Operation *> clonedOpToOrigOp;

  /// On cast propagation, the replacement value used is not the
  /// actual op that is used for replacement. Walk back the replacement
  /// value use-def chain to get to the real replacement. This is a
  /// bit of a hack, but the lowering config propagation is really
  /// best effort, so not incorrect.
  Operation *getDefiningOp(Value v) {
    Operation *definingOp = v.getDefiningOp();
    while (definingOp) {
      if (auto castOp = dyn_cast<tensor::CastOp>(definingOp)) {
        definingOp = castOp.getSource().getDefiningOp();
        continue;
      }
      // Default is to break out of the loop.
      break;
    }
    return definingOp;
  }
};

LogicalResult setDefaultCustomOpLoweringConfig(
    FunctionOpInterface funcOp, IREE::LinalgExt::CustomOp customOp,
    std::function<LogicalResult(FunctionOpInterface)> configFn) {

  MLIRContext *context = funcOp.getContext();
  IRRewriter rewriter(context);
  rewriter.setInsertionPoint(funcOp);

  // 1. Get values captured from above in the custom op region.
  llvm::SetVector<Value> valuesDefinedAbove;
  SmallVector<Operation *> constantOps;
  std::tie(constantOps, valuesDefinedAbove) =
      getNonConstantValuesDefinedFromAbove(customOp.getRegion());

  // 2. Create an empty function with arguments being the operands of the custom
  // op and values captured from above in the custom op.
  auto operandTypes = llvm::to_vector(customOp->getOperandTypes());
  auto valuesDefinedAboveTypes =
      llvm::map_range(valuesDefinedAbove, [](Value v) { return v.getType(); });
  operandTypes.append(valuesDefinedAboveTypes.begin(),
                      valuesDefinedAboveTypes.end());
  auto dummyFuncType =
      FunctionType::get(context, operandTypes, customOp->getResultTypes());
  std::string dummyFuncName =
      std::string("__") + funcOp.getName().str() + "_config_setting__";
  auto dummyFuncOp = func::FuncOp::create(rewriter, customOp.getLoc(),
                                          dummyFuncName, dummyFuncType);
  auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(funcOp);
  if (targetAttr) {
    dummyFuncOp->setAttr(IREE::HAL::ExecutableTargetAttr::name, targetAttr);
  }

  // 3. Clone the custom op into the function
  SmallVector<Location> locs = llvm::map_to_vector(
      customOp->getOperands(), [](Value v) { return v.getLoc(); });
  auto valuesDefinedAboveLocs =
      llvm::map_range(valuesDefinedAbove, [](Value v) { return v.getLoc(); });
  locs.append(valuesDefinedAboveLocs.begin(), valuesDefinedAboveLocs.end());
  Block *body =
      rewriter.createBlock(&dummyFuncOp.getRegion(),
                           dummyFuncOp.getRegion().begin(), operandTypes, locs);
  rewriter.setInsertionPointToStart(body);
  IRMapping map;
  map.map(customOp.getOperands(),
          body->getArguments().take_front(customOp.getNumOperands()));
  map.map(valuesDefinedAbove.getArrayRef(),
          body->getArguments().take_back(valuesDefinedAbove.size()));
  for (auto op : constantOps) {
    rewriter.clone(*op, map);
  }
  auto clonedCustomOp = cast<IREE::LinalgExt::CustomOp>(
      rewriter.clone(*customOp.getOperation(), map));
  func::ReturnOp::create(rewriter, customOp.getLoc(),
                         clonedCustomOp->getResults());
  CustomOpConfigListener customOpConfigListener(customOp, clonedCustomOp);

  // 4. Inline the cloned custom op.
  rewriter.setInsertionPoint(clonedCustomOp);
  FailureOr<SmallVector<Value>> replacements =
      clonedCustomOp.decomposeOperation(rewriter);
  if (failed(replacements)) {
    return customOp.emitOpError(
        "failed to decompose op during custom op configuration setting");
  }
  rewriter.replaceOp(clonedCustomOp, replacements.value());

  // 5. Run canonicalizations on the created function to constant propagate the
  // shape.
  RewritePatternSet patterns(context);
  auto addCanonicalizationPatterns = [&context,
                                      &patterns](StringRef dialectName) {
    context->getLoadedDialect(dialectName)
        ->getCanonicalizationPatterns(patterns);
  };
  addCanonicalizationPatterns(linalg::LinalgDialect::getDialectNamespace());
  addCanonicalizationPatterns(
      IREE::LinalgExt::IREELinalgExtDialect::getDialectNamespace());
  tensor::CastOp::getCanonicalizationPatterns(patterns, context);
  addCanonicalizationPatterns(tensor::TensorDialect::getDialectNamespace());
  memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
  GreedyRewriteConfig config;
  config.setListener(&customOpConfigListener);
  if (failed(applyPatternsGreedily(dummyFuncOp, std::move(patterns), config))) {
    return customOp.emitOpError(
        "failed to canonicalize during custom op configuration setting");
  }

  // 6. Run set configuration on the new dummy function.
  if (failed(configFn(dummyFuncOp))) {
    return customOp.emitOpError("failed to set configuration for custom op");
  }

  // 7. Set translation info and lowering config for the custom op.
  IREE::Codegen::TranslationInfoAttr translationInfo =
      getTranslationInfo(dummyFuncOp);
  // Move lowering config from ops in the cloned function to the ops
  // within the body of the custom op.
  // TODO: This logic needs to be made more robust (by account for indexing maps
  // specified for operands on the custom op and the indexing maps of the
  // operations within the region of the custom op). For now, just use the first
  // operation with lowering config.
  std::optional<SmallVector<int64_t>> workgroupTileSizes;
  std::optional<SmallVector<int64_t>> workgroupInterchange;
  for (Operation &op : dummyFuncOp.getBody().front()) {
    auto currLoweringConfig =
        getLoweringConfig<IREE::Codegen::LoweringConfigAttrInterface>(&op);
    if (!currLoweringConfig) {
      continue;
    }

    // Translate the lowering config to the original operation.
    if (std::optional<Operation *> originalOperation =
            customOpConfigListener.getOrigOp(&op)) {
      setLoweringConfig(originalOperation.value(), currLoweringConfig);
    }

    auto currWorkgroupTileSizes = currLoweringConfig.getWorkgroupTileSizes();
    if (currWorkgroupTileSizes.empty()) {
      continue;
    }
    workgroupTileSizes = currWorkgroupTileSizes;
    workgroupInterchange = currLoweringConfig.getWorkgroupInterchange();
  }
  IREE::Codegen::LoweringConfigAttr loweringConfig;
  if (workgroupTileSizes) {
    loweringConfig = IREE::Codegen::LoweringConfigAttr::get(
        context, workgroupTileSizes.value_or(SmallVector<int64_t>{}),
        workgroupInterchange.value_or(SmallVector<int64_t>{}));
  }
  if (failed(setOpConfigAndEntryPointFnTranslation(
          funcOp, customOp, loweringConfig, translationInfo))) {
    return funcOp.emitOpError("failed to set custom op configuration");
  }
  rewriter.eraseOp(dummyFuncOp);
  return success();
}

//===----------------------------------------------------------------------===//
// Utility functions to set configurations
//===----------------------------------------------------------------------===//

/// Returns the first of `exprs` which is of the type `T`.
template <typename T>
static AffineExpr getAffineExprOfType(ArrayRef<AffineExpr> exprs) {
  if (auto it = llvm::find_if(exprs, llvm::IsaPred<T>); it != exprs.end()) {
    return *it;
  }
  return nullptr;
}

/// Returns a Value that represents the value for symbol or dim expr for the map
/// in the `applyOp`.
static Value getValueForDimOrSymbol(affine::AffineApplyOp applyOp,
                                    AffineExpr expr) {
  unsigned numDims = applyOp.getAffineMap().getNumDims();
  if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
    return applyOp.getOperand(dimExpr.getPosition());
  }
  if (auto symbolExpr = dyn_cast<AffineSymbolExpr>(expr)) {
    return applyOp.getOperand(numDims + symbolExpr.getPosition());
  }
  return nullptr;
}
static SmallVector<Value>
getValuesForDimsOrSymbols(affine::AffineApplyOp applyOp,
                          ArrayRef<AffineExpr> exprs) {
  SmallVector<Value> vals;
  for (auto expr : exprs) {
    vals.push_back(getValueForDimOrSymbol(applyOp, expr));
  }
  return vals;
}

/// Returns the dimension for any operation that implements processor op
/// interfaces.
template <typename T>
static std::optional<unsigned> getDimension(Operation *op) {
  if (auto tOp = dyn_cast<T>(op)) {
    return tOp.getDimIndex();
  }
  return std::nullopt;
}
template <typename T1, typename T2, typename... T3>
static std::optional<unsigned> getDimension(Operation *op) {
  if (!op) {
    return std::nullopt;
  }
  if (auto dimension = getDimension<T1>(op)) {
    return dimension;
  }
  return getDimension<T2, T3...>(op);
}

/// Checks that all `vals` are defined by some processor id/count/size ops using
/// the same `dimension`. If any element of `vals` is not defined by one of
/// these ops, or the dimensions dont match, returns std::nullopt; oterhwise,
/// returns the dimension.  If `refDimension` is passed checks if the dimension
/// matches the given value.
template <typename... T>
static std::optional<unsigned>
checkDimensions(ArrayRef<Value> vals,
                std::optional<unsigned> refDimension = std::nullopt) {
  for (auto v : vals) {
    auto currDimension = getDimension<T...>(v.getDefiningOp());
    if (!currDimension) {
      return std::nullopt;
    }
    if (refDimension) {
      if (refDimension.value() != currDimension.value()) {
        return std::nullopt;
      }
    } else {
      refDimension = currDimension.value();
    }
  }
  return refDimension;
}

namespace {
/// Visitor to walk `lb` of a distributed loop. Expected the expression to be of
/// the form `a + b * c`, where `a` is the original `lb` and `b`, `c` are either
/// hal.interface.workgroup.id or hal.interface.workgroup.size.
class LowerBoundExprVisitor
    : public AffineExprVisitor<LowerBoundExprVisitor, LogicalResult> {
public:
  LowerBoundExprVisitor(affine::AffineApplyOp applyOp,
                        LoopTilingAndDistributionInfo &loopInfo)
      : applyOp(applyOp), loopInfo(loopInfo) {}

  LogicalResult visitSymbolExpr(AffineSymbolExpr /*expr*/) { return failure(); }
  LogicalResult visitDimExpr(AffineDimExpr /*expr*/) { return failure(); }
  LogicalResult visitConstantExpr(AffineConstantExpr /*expr*/) {
    return failure();
  }
  LogicalResult visitAffineBinaryOpExpr(AffineBinaryOpExpr /*expr*/) {
    return failure();
  }

  LogicalResult visitAddExpr(AffineBinaryOpExpr expr) {
    AffineExpr offsetExpr =
        getAffineExprOfType<AffineBinaryOpExpr>({expr.getLHS(), expr.getRHS()});
    if (!offsetExpr) {
      // One of the expressions has to be a binary op expr.
      return failure();
    }
    // The other expression must be the undistributed `lb`.
    AffineExpr lbExpr =
        (offsetExpr == expr.getLHS() ? expr.getRHS() : expr.getLHS());
    if (isa<AffineDimExpr, AffineSymbolExpr>(lbExpr)) {
      Value v = getValueForDimOrSymbol(applyOp, lbExpr);
      if (!v) {
        return failure();
      }
      loopInfo.untiledLowerBound = getAsOpFoldResult(v);
    } else if (auto constExpr = dyn_cast<AffineConstantExpr>(lbExpr)) {
      loopInfo.untiledLowerBound = IntegerAttr::get(
          IndexType::get(applyOp.getContext()), constExpr.getValue());
    } else {
      return failure();
    }
    return visit(offsetExpr);
  }

  LogicalResult visitMulExpr(AffineBinaryOpExpr expr) {
    SmallVector<Value> vals;
    std::optional<unsigned> dimension;
    // workgroupSizeOp may have been folded into a constant expression.
    if (auto wgSize = dyn_cast<AffineConstantExpr>(expr.getRHS())) {
      vals = getValuesForDimsOrSymbols(applyOp, {expr.getLHS()});
      if (vals.size() != 1 || !vals[0]) {
        return failure();
      }
      loopInfo.tileSize = wgSize.getValue();
      dimension = checkDimensions<ProcessorIDInterface>(vals);
    } else {
      vals = getValuesForDimsOrSymbols(applyOp, {expr.getLHS(), expr.getRHS()});
      if (vals.size() != 2 || !vals[0] || !vals[1]) {
        return failure();
      }
      IntegerAttr tileSizeAttr;
      if (matchPattern(vals[1], m_Constant(&tileSizeAttr))) {
        loopInfo.tileSize = tileSizeAttr.getInt();
        dimension = checkDimensions<ProcessorIDInterface>(vals[0]);
      } else {
        dimension =
            checkDimensions<ProcessorIDInterface, ProcessorTileSizeInterface>(
                vals);
      }
    }
    if (!dimension) {
      return failure();
    }
    loopInfo.processorDistributionDim = dimension.value();
    if (!loopInfo.untiledLowerBound) {
      loopInfo.untiledLowerBound =
          IntegerAttr::get(IndexType::get(applyOp.getContext()), 0);
    }
    return success();
  }

private:
  affine::AffineApplyOp applyOp;
  LoopTilingAndDistributionInfo &loopInfo;
};

/// Visitor to walk the `step` of a distributed loop. Expected the expression to
/// be of the form `a * b * c`, where they could be the dynamic `step` or
/// defined by `hal.interface.workgroup.size`/`hal.interface.workgroup.count`
/// operation.
class StepExprVisitor
    : public AffineExprVisitor<StepExprVisitor, LogicalResult> {
public:
  StepExprVisitor(affine::AffineApplyOp applyOp,
                  LoopTilingAndDistributionInfo &loopInfo)
      : applyOp(applyOp), loopInfo(loopInfo) {}

  LogicalResult visitSymbolExpr(AffineSymbolExpr /*expr*/) { return failure(); }
  LogicalResult visitDimExpr(AffineDimExpr /*expr*/) { return failure(); }
  LogicalResult visitConstantExpr(AffineConstantExpr /*expr*/) {
    return failure();
  }
  LogicalResult visitAffineBinaryOpExpr(AffineBinaryOpExpr /*expr*/) {
    return failure();
  }

  LogicalResult visitMulExpr(AffineBinaryOpExpr expr) {
    // Check if one of the operands is a binary op expr.
    SmallVector<AffineExpr> sentinels;
    if (auto e = getAffineExprOfType<AffineBinaryOpExpr>(
            {expr.getLHS(), expr.getRHS()})) {
      AffineExpr otherExpr =
          (e == expr.getLHS() ? expr.getRHS() : expr.getLHS());
      if (failed(processSentinel(otherExpr, sentinels))) {
        return failure();
      }
      expr = cast<AffineBinaryOpExpr>(e);
    } else {
      // Check if the workgroup tile size is folded into the affine map itself.
      if (loopInfo.tileSize) {
        if (auto stepCst = dyn_cast<AffineConstantExpr>(expr.getRHS())) {
          loopInfo.untiledStep =
              IntegerAttr::get(IndexType::get(applyOp.getContext()),
                               stepCst.getValue() / *loopInfo.tileSize);
        } else {
          auto stepValue = getValueForDimOrSymbol(applyOp, expr.getRHS());
          IntegerAttr tileSizeAttr;
          if (stepValue && matchPattern(stepValue, m_Constant(&tileSizeAttr))) {
            loopInfo.untiledStep =
                IntegerAttr::get(IndexType::get(applyOp.getContext()),
                                 tileSizeAttr.getInt() / *loopInfo.tileSize);
          }
        }
      } else {
        loopInfo.untiledStep =
            IntegerAttr::get(IndexType::get(applyOp.getContext()), 1);
      }
    }

    if (failed(processSentinel(expr.getLHS(), sentinels)) ||
        (!loopInfo.tileSize &&
         failed(processSentinel(expr.getRHS(), sentinels)))) {
      return failure();
    }
    // Either there are 3 sentinels and step isnt set, or there are two
    // sentinels and the step is set.
    if (sentinels.size() == 3) {
      if (loopInfo.untiledStep) {
        return failure();
      }
      auto it = sentinels.begin();
      for (auto ie = sentinels.end(); it != ie; ++it) {
        Value v = getValueForDimOrSymbol(applyOp, *it);
        if (!v.getDefiningOp<IREE::HAL::InterfaceWorkgroupSizeOp>() &&
            !v.getDefiningOp<IREE::HAL::InterfaceWorkgroupCountOp>()) {
          loopInfo.untiledStep = getAsOpFoldResult(v);
          break;
        }
      }
      if (it != sentinels.end()) {
        sentinels.erase(it);
      }
    }

    if ((sentinels.size() != 2 || !loopInfo.untiledStep) &&
        (sentinels.size() != 1 || !loopInfo.tileSize)) {
      return failure();
    }
    SmallVector<Value> vals = getValuesForDimsOrSymbols(applyOp, sentinels);

    if ((loopInfo.tileSize && !checkDimensions<ProcessorCountInterface>(
                                  vals, loopInfo.processorDistributionDim)) ||
        (!loopInfo.tileSize &&
         !checkDimensions<ProcessorCountInterface, ProcessorTileSizeInterface>(
             vals, loopInfo.processorDistributionDim))) {
      return failure();
    }
    return success();
  }

private:
  LogicalResult processSentinel(AffineExpr e,
                                SmallVectorImpl<AffineExpr> &sentinels) {
    if (isa<AffineDimExpr, AffineSymbolExpr>(e)) {
      sentinels.push_back(e);
      return success();
    } else if (auto constExpr = dyn_cast<AffineConstantExpr>(e)) {
      if (loopInfo.untiledStep) {
        return failure();
      }
      loopInfo.untiledStep = IntegerAttr::get(
          IndexType::get(applyOp.getContext()), constExpr.getValue());
      return success();
    }
    return failure();
  }

  affine::AffineApplyOp applyOp;
  LoopTilingAndDistributionInfo &loopInfo;
};
} // namespace

template <typename OpTy>
static std::optional<unsigned> getInterfaceWorkgroupOpDim(Value value) {
  if (auto op = value.getDefiningOp<OpTy>()) {
    return op.getDimension().getZExtValue();
  }
  return std::nullopt;
}

/// Checks if the `forOp` is a tiled + distributed op. Looks for the op of this
/// form
/// ```
///   %dim = arith.constant ... : index
///   %id = stream.dispatch.workgroup.id[%dim]
///   %count = stream.dispatch.workgroup.count[%dim]
///   %size = stream.dispatch.workgroup.size[%dim]
///   %offset = affine.apply
///     affine_map<(d0)[s0, s1] -> (d0 + s0 * s1)>(%lb)[%id, %size]
///   %new_step = affine.apply
///     affine_map<(d0)[s0, s1] -> (d0 * s0 * s1)>(%step)[%id, %size]
///   scf.for %iv = %offset to %ub step %new_step { ... }
/// ```
std::optional<LoopTilingAndDistributionInfo>
isTiledAndDistributedLoop(scf::ForOp forOp) {
  LoopTilingAndDistributionInfo loopInfo;
  loopInfo.loop = forOp;
  loopInfo.untiledUpperBound = getAsOpFoldResult(forOp.getUpperBound());

  auto lbApplyOp = forOp.getLowerBound().getDefiningOp<affine::AffineApplyOp>();
  auto stepApplyOp = forOp.getStep().getDefiningOp<affine::AffineApplyOp>();

  if (!lbApplyOp || !stepApplyOp) {
    // Try to see if this is a special case where we have:
    //   scf.for %iv = %id to %ub step %count
    std::optional<unsigned> idDim;
    if (auto ifx = dyn_cast_if_present<ProcessorIDInterface>(
            forOp.getLowerBound().getDefiningOp())) {
      idDim = ifx.getDimIndex();
    }

    std::optional<unsigned> countDim;
    if (auto ifx = dyn_cast_if_present<ProcessorCountInterface>(
            forOp.getStep().getDefiningOp())) {
      countDim = ifx.getDimIndex();
    }

    if (!idDim || !countDim) {
      return std::nullopt;
    }

    Builder b(forOp.getContext());
    loopInfo.untiledLowerBound = b.getIndexAttr(0);
    loopInfo.untiledStep = b.getIndexAttr(1);
    loopInfo.processorDistributionDim = idDim.value();
    // For such special case, the tile size is 1.
    loopInfo.tileSize = 1;
    return loopInfo;
  }

  LowerBoundExprVisitor lbVisitor(lbApplyOp, loopInfo);
  StepExprVisitor stepVisitor(stepApplyOp, loopInfo);

  if (failed(lbVisitor.visit(lbApplyOp.getAffineMap().getResults()[0]))) {
    return std::nullopt;
  }
  if (failed(stepVisitor.visit(stepApplyOp.getAffineMap().getResults()[0]))) {
    return std::nullopt;
  }
  if (!loopInfo.untiledLowerBound || !loopInfo.untiledStep) {
    return std::nullopt;
  }
  return loopInfo;
}

bool isComputeOp(Operation *op) {
  return isa<TilingInterface, IREE::Codegen::UKernelOpInterface>(op);
}

SmallVector<Operation *> getComputeOps(Operation *containingOp) {
  if (containingOp->getNumRegions() == 0) {
    return {};
  }
  assert(containingOp->getNumRegions() == 1 &&
         "expected op with a single region");
  SmallVector<Operation *> computeOps;
  containingOp->getRegion(0).walk([&](Operation *op) {
    if (isComputeOp(op)) {
      computeOps.push_back(op);
    }
  });
  return computeOps;
}

SmallVector<LoopTilingAndDistributionInfo>
getTiledAndDistributedLoopInfo(mlir::FunctionOpInterface funcOp) {
  SmallVector<LoopTilingAndDistributionInfo> info;
  funcOp.walk([&](scf::ForOp forOp) {
    if (auto tiledLoopInfo = isTiledAndDistributedLoop(forOp)) {
      info.emplace_back(std::move(tiledLoopInfo.value()));
    }
  });
  return info;
}

void setSCFTileSizes(scf::SCFTilingOptions &options, TilingInterface op,
                     ArrayRef<int64_t> tileSizes,
                     ArrayRef<bool> tileScalableFlags) {
  // scf::tileUsingSCFForOp expects the num of tile sizes = num of loops.
  int numLoops = op.getLoopIteratorTypes().size();
  SmallVector<int64_t> fixedTileSizes(tileSizes);
  fixedTileSizes.resize(numLoops, /*default=*/0);
  SmallVector<bool> fixedTileScalableFlags(tileScalableFlags);
  fixedTileScalableFlags.resize(numLoops, /*default=*/false);
  if (!llvm::is_contained(fixedTileScalableFlags, true)) {
    // Non-scalable case: All constant tile sizes.
    options.setTileSizes(
        getAsIndexOpFoldResult(op.getContext(), fixedTileSizes));
  } else {
    // Scalable case: Multiply scalable tile sizes by a vector.vscale op.
    options.setTileSizeComputationFunction(
        [=](OpBuilder &b, Operation *op) -> SmallVector<OpFoldResult> {
          auto loc = op->getLoc();
          return llvm::map_to_vector(
              llvm::zip(fixedTileSizes, fixedTileScalableFlags),
              [&](auto pair) -> OpFoldResult {
                auto [t, isScalable] = pair;
                Value size = arith::ConstantIndexOp::create(b, loc, t);
                if (isScalable) {
                  Value vscale = vector::VectorScaleOp::create(b, loc);
                  size = arith::MulIOp::create(b, loc, size, vscale);
                }
                return size;
              });
        });
  }
}

template <typename OpTy>
static Value buildHALWorkgroupInfoOp(OpBuilder &b, unsigned dim) {
  return OpTy::create(b, b.getInsertionPoint()->getLoc(), dim);
}

linalg::LinalgLoopDistributionOptions getIREELinalgLoopDistributionOptions(
    linalg::DistributionMethod distributionMethod,
    int32_t maxWorkgroupParallelDims) {
  return {[distributionMethod,
           maxWorkgroupParallelDims](OpBuilder &builder, Location loc,
                                     ArrayRef<Range> parallelLoopRanges) {
    auto numParallelDims = parallelLoopRanges.size();

    SmallVector<linalg::ProcInfo, 3> procInfo(numParallelDims);
    std::optional<Value> splitDim;
    SmallVector<OpFoldResult> splitNumTiles;
    for (size_t dim = 0; dim < numParallelDims; ++dim) {
      if (numParallelDims > maxWorkgroupParallelDims &&
          dim >= maxWorkgroupParallelDims - 1) {
        if (!splitDim) {
          splitDim = buildHALWorkgroupInfoOp<IREE::HAL::InterfaceWorkgroupIDOp>(
              builder, maxWorkgroupParallelDims - 1);
        }
        OpFoldResult size = parallelLoopRanges[numParallelDims - dim - 1].size;
        OpFoldResult offset =
            parallelLoopRanges[numParallelDims - dim - 1].offset;
        OpFoldResult step =
            parallelLoopRanges[numParallelDims - dim - 1].stride;
        AffineExpr d0, d1, d2;
        bindSymbols(builder.getContext(), d0, d1, d2);
        OpFoldResult numTiles = affine::makeComposedFoldedAffineApply(
            builder, loc, (d1 - d0).ceilDiv(d2), {offset, size, step});
        splitNumTiles.push_back(numTiles);
        continue;
      }
      procInfo[numParallelDims - dim - 1] = {
          buildHALWorkgroupInfoOp<IREE::HAL::InterfaceWorkgroupIDOp>(builder,
                                                                     dim),
          buildHALWorkgroupInfoOp<IREE::HAL::InterfaceWorkgroupCountOp>(builder,
                                                                        dim),
          distributionMethod};
    }
    if (splitDim) {
      std::reverse(splitNumTiles.begin(), splitNumTiles.end());
      auto delinearized = affine::AffineDelinearizeIndexOp::create(
          builder, loc, *splitDim, splitNumTiles, /*hasOuterBound=*/true);
      for (auto [i, id, numTiles] :
           llvm::enumerate(delinearized.getResults(), splitNumTiles)) {
        // We iterate the delinearize results from slowest up to fastest, and
        // we know that these are all the highest values of dimension. That is,
        // `i = 0` corresponds to the `numParallelDims - 1`-th dimension.
        procInfo[i] = {id,
                       getValueOrCreateConstantIndexOp(builder, loc, numTiles),
                       distributionMethod};
      }
    }
    return procInfo;
  }};
}

static constexpr char pipeliningDepthName[] = "pipeline_depth";
static constexpr char pipeliningStageName[] = "store_stage";

DictionaryAttr
getSoftwarePipeliningAttrDict(MLIRContext *context,
                              unsigned softwarePipelineDepth,
                              unsigned softwarePipelineStoreStage) {
  SmallVector<NamedAttribute> attrs;
  attrs.push_back(
      {StringAttr::get(context, pipeliningDepthName),
       IntegerAttr::get(IntegerType::get(context, 64), softwarePipelineDepth)});
  attrs.push_back({StringAttr::get(context, pipeliningStageName),
                   IntegerAttr::get(IntegerType::get(context, 64),
                                    softwarePipelineStoreStage)});
  return DictionaryAttr::get(context, attrs);
}

FailureOr<int64_t> getSoftwarePipelineDepth(DictionaryAttr config) {
  if (!config) {
    return failure();
  }
  Attribute depth = config.get(pipeliningDepthName);
  if (!depth) {
    return failure();
  }
  return cast<IntegerAttr>(depth).getInt();
}

FailureOr<int64_t> getSoftwarePipelineStoreStage(DictionaryAttr config) {
  if (!config) {
    return failure();
  }
  Attribute stage = config.get(pipeliningStageName);
  if (!stage) {
    return failure();
  }
  return cast<IntegerAttr>(stage).getInt();
}

/// Returns a small tiling factor for the given reduction `dimSize`.
/// Returns 0 to avoid tiling.
int getReductionTilingFactor(int64_t dimSize) {
  if (dimSize % 4 == 0) {
    return 4;
  }

  // Try to find the smallest prime factor as the tiling factor. As a trade off
  // between generated code size and compilation time, only look at prime
  // numbers less than 50 right now.
  static constexpr std::array<int, 15> primeNumbers = {
      2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
  for (int n : primeNumbers) {
    if (dimSize % n == 0) {
      return n;
    }
  }

  return 1; // Otherwise just tile with size 1.
}

int64_t getMinElementBitwidth(linalg::LinalgOp linalgOp) {
  unsigned bitwidth = std::numeric_limits<unsigned>::max();
  for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
    unsigned b =
        IREE::Util::getTypeBitWidth(getElementTypeOrSelf(operand->get()));
    bitwidth = std::min(bitwidth, b);
  }
  for (Value result : linalgOp.getDpsInits()) {
    unsigned b = IREE::Util::getTypeBitWidth(getElementTypeOrSelf(result));
    bitwidth = std::min(bitwidth, b);
  }
  return bitwidth;
};

//===---------------------------------------------------------------------===//
// Integer range analysis utility functions
//===---------------------------------------------------------------------===//

FailureOr<int64_t> getDynamicUpperBound(Value value,
                                        const DataFlowSolver &solver) {
  // First try IntegerRangeAnalysis (cached, efficient).
  if (auto *maybeRange =
          solver.lookupState<dataflow::IntegerValueRangeLattice>(value)) {
    IntegerValueRange range = maybeRange->getValue();
    if (!range.isUninitialized() &&
        range.getValue().smax() !=
            IntegerValueRange::getMaxRange(value).getValue().smax()) {
      return range.getValue().smax().getSExtValue();
    }
  }
  // Fallback to ValueBoundsConstraintSet for complex cases.
  auto ub = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::UB, {value, std::nullopt},
      /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
  if (succeeded(ub)) {
    return ub.value();
  }
  return failure();
}

//===---------------------------------------------------------------------===//
// Bufferization utility functions
//===---------------------------------------------------------------------===//

std::optional<IREE::HAL::InterfaceBindingSubspanOp>
getSourceSubspanMemref(TypedValue<MemRefType> buffer) {
  Operation *currentOp = buffer.getDefiningOp();
  while (currentOp) {
    if (auto subspanOp =
            dyn_cast<IREE::HAL::InterfaceBindingSubspanOp>(currentOp)) {
      return subspanOp;
    }
    // There is expected to be only a single memref source for a given memref
    // OpResult, because producers of memref Values are expected to be
    // view-like or cast-like operations. Bail if there are multiple memref
    // operands, since we don't know which one to use as the source.
    if (llvm::count_if(currentOp->getOperandTypes(),
                       llvm::IsaPred<MemRefType>) != 1) {
      return std::nullopt;
    }
    // Otherwise, follow the memref operand to find the source buffer.
    for (Value operand : currentOp->getOperands()) {
      if (isa<MemRefType>(operand.getType())) {
        currentOp = operand.getDefiningOp();
        break;
      }
    }
  }
  return std::nullopt;
}

/// Get strides for row-major ordering of a tensor with the given `shape`.
static SmallVector<int64_t> getStridesFromShape(ArrayRef<int64_t> shape) {
  if (shape.empty()) {
    return {};
  }
  SmallVector<int64_t> strides(shape.size(), ShapedType::kDynamic);
  strides.back() = 1;
  for (int i = strides.size() - 1; i > 0; --i) {
    if (ShapedType::isDynamic(shape[i])) {
      break;
    }
    strides[i - 1] = strides[i] * shape[i];
  }
  return strides;
}

Value findOrCreateSubspanBuffer(
    RewriterBase &rewriter, IREE::HAL::InterfaceBindingSubspanOp subspanOp) {
  auto shapedType = dyn_cast<IREE::TensorExt::DispatchTensorType>(
      subspanOp.getResult().getType());
  assert((shapedType && shapedType.hasRank()) &&
         "expected the result of subspanOp is DispatchTensorType");

  Value byteOffset = subspanOp.getByteOffset();
  MemRefLayoutAttrInterface layoutAttr = {};
  if (byteOffset && !matchPattern(byteOffset, m_Zero())) {
    // Using buffer resources on AMDGPU will require buffers to be relocated to
    // offset 0, so any static offset we can compute here might change.
    // Therefore, always use a ? for the offset field unless it's known to be 0.
    auto tensorType = cast<RankedTensorType>(shapedType.getBoundType());
    SmallVector<int64_t> strides = getStridesFromShape(tensorType.getShape());
    layoutAttr = StridedLayoutAttr::get(rewriter.getContext(),
                                        ShapedType::kDynamic, strides);
  }
  bool useRocdlBuffers = false;
  if (auto *ireeGpuDialect =
          rewriter.getContext()
              ->getLoadedDialect<IREE::GPU::IREEGPUDialect>()) {
    useRocdlBuffers =
        ireeGpuDialect->getUseRocdlBufferInstructionsAttrHelper().isAttrPresent(
            subspanOp);
  }
  Attribute memorySpace = rewriter.getAttr<IREE::HAL::DescriptorTypeAttr>(
      subspanOp.getDescriptorType());
  auto memRefType =
      MemRefType::get(shapedType.getShape(), shapedType.getBoundElementType(),
                      layoutAttr, memorySpace);

  // Look for an existing op.
  Block *block = subspanOp->getBlock();
  for (Operation &op : *block) {
    if (&op == subspanOp.getOperation()) {
      break;
    }
    auto bufferSubspanOp = dyn_cast<IREE::HAL::InterfaceBindingSubspanOp>(&op);
    if (!bufferSubspanOp) {
      continue;
    }

    auto bufferMemrefType =
        dyn_cast<MemRefType>(bufferSubspanOp.getResult().getType());
    if (!bufferMemrefType) {
      continue;
    }

    if (bufferSubspanOp.getBinding() != subspanOp.getBinding() ||
        bufferSubspanOp.getDescriptorType() != subspanOp.getDescriptorType() ||
        bufferSubspanOp.getByteOffset() != subspanOp.getByteOffset() ||
        !llvm::equal(bufferSubspanOp.getDynamicDims(),
                     subspanOp.getDynamicDims()) ||
        bufferSubspanOp.getAlignment() != subspanOp.getAlignment() ||
        memRefType != bufferMemrefType) {
      continue;
    }

    if (useRocdlBuffers && bufferSubspanOp->hasOneUse()) {
      auto castOp = dyn_cast<amdgpu::FatRawBufferCastOp>(
          *bufferSubspanOp->getUsers().begin());
      if (!castOp) {
        continue;
      }
      return castOp.getResult();
    }
    return bufferSubspanOp.getResult();
  }

  // None found, create a new op.
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(subspanOp);
  // Just change the result type of the InterfaceBindingSubspanOp.
  Value buffer = IREE::HAL::InterfaceBindingSubspanOp::create(
      rewriter, subspanOp->getLoc(), memRefType, subspanOp.getLayout(),
      subspanOp.getBinding(), subspanOp.getByteOffset(),
      subspanOp.getDynamicDims(), subspanOp.getAlignmentAttr(),
      subspanOp.getDescriptorFlagsAttr());
  if (useRocdlBuffers) {
    buffer = amdgpu::FatRawBufferCastOp::create(
        rewriter, subspanOp->getLoc(), buffer, /*validBytes=*/Value{},
        /*cacheSwizzleStride=*/Value{}, /*boundsCheck=*/true,
        /*resetOffset=*/true);
  }
  return buffer;
}

//===---------------------------------------------------------------------===//
// Misc. utility functions
//===---------------------------------------------------------------------===//

Operation *setInsertionPointAfterLastValue(OpBuilder &builder,
                                           ArrayRef<Value> values) {
  DominanceInfo domInfo;
  Operation *lastOp = nullptr;
  bool setInsertionPointBefore = false;
  for (auto val : values) {
    auto definingOp = val.getDefiningOp();
    if (!definingOp) {
      definingOp =
          &cast<BlockArgument>(val).getOwner()->getOperations().front();
    }
    if (!definingOp) {
      continue;
    }
    if (lastOp && definingOp == lastOp) {
      // Combine 'setInsertionPointBefore' by ANDing because we only want to set
      // the insertion point before the last op if all values this operation is
      // derived from are block arguments.
      setInsertionPointBefore &= isa<BlockArgument>(val);
      continue;
    }
    if (lastOp && domInfo.dominates(definingOp, lastOp)) {
      continue;
    }
    lastOp = definingOp;

    // For block arguments we want the insertion point to be at the start of
    // the block, so we need to set the insertion point before the first op
    // in the block.
    setInsertionPointBefore = isa<BlockArgument>(val);
  }
  if (setInsertionPointBefore) {
    builder.setInsertionPoint(lastOp);
  } else {
    builder.setInsertionPointAfter(lastOp);
  }
  return lastOp;
}

Operation *
setInsertionPointAfterLastNeededValue(OpBuilder &builder,
                                      SubsetInsertionOpInterface subsetOp) {
  return setInsertionPointAfterLastValue(
      builder, subsetOp.getValuesNeededToBuildSubsetExtraction());
}

void moveOpAfterLastOperand(RewriterBase &rewriter, DominanceInfo &domInfo,
                            Operation *op) {
  auto getDefiningOrContainingOp = [](Value v) -> Operation * {
    return isa<BlockArgument>(v)
               ? cast<BlockArgument>(v).getOwner()->getParentOp()
               : v.getDefiningOp();
  };
  Value lastOperand = op->getOperand(0);
  for (Value operand : op->getOperands()) {
    Operation *operandDefiningOp = getDefiningOrContainingOp(operand);
    Operation *lastValueDefiningOp = getDefiningOrContainingOp(lastOperand);
    if (domInfo.dominates(lastValueDefiningOp, operandDefiningOp)) {
      lastOperand = operand;
    }
  }
  if (auto blockArg = dyn_cast<BlockArgument>(lastOperand)) {
    rewriter.moveOpBefore(op, &blockArg.getOwner()->front());
    return;
  }
  rewriter.moveOpAfter(op, lastOperand.getDefiningOp());
}

bool equalTensorShape(RankedTensorType tensorType, ValueRange tensorDynSizes,
                      IREE::TensorExt::DispatchTensorType dispatchTensorType,
                      ValueRange dispatchTensorDynSizes) {
  return llvm::equal(tensorType.getShape(), dispatchTensorType.getShape()) &&
         tensorDynSizes.size() == dispatchTensorDynSizes.size() &&
         llvm::equal(tensorDynSizes, dispatchTensorDynSizes);
}

OpFoldResult convertByteOffsetToElementOffset(RewriterBase &rewriter,
                                              Location loc,
                                              OpFoldResult byteOffset,
                                              Type elementType) {
  if (isa<ComplexType, FloatType, IntegerType, VectorType>(elementType)) {
    unsigned typeBitWidth = IREE::Util::getTypeBitWidth(elementType);
    assert(llvm::isPowerOf2_32(typeBitWidth) &&
           "unhandled non powers of 2 bit width while converting byte offset "
           "to element offset");
    AffineExpr s0, s1;
    bindSymbols(rewriter.getContext(), s0, s1);
    return affine::makeComposedFoldedAffineApply(
        rewriter, loc, (s0 * 8).floorDiv(typeBitWidth),
        {byteOffset, rewriter.getIndexAttr(typeBitWidth)});
  } else {
    OpFoldResult elementByteSize =
        IREE::Util::SizeOfOp::create(rewriter, loc, elementType).getResult();
    AffineExpr s0, s1;
    bindSymbols(rewriter.getContext(), s0, s1);
    return affine::makeComposedFoldedAffineApply(rewriter, loc, s0.floorDiv(s1),
                                                 {byteOffset, elementByteSize});
  }
}

Operation *dropEncodingAndCloneOp(OpBuilder &builder, Operation *op,
                                  ValueRange convertedInputOperands,
                                  ValueRange convertedOutputOperands) {
  SmallVector<Value> operands;
  operands.append(convertedInputOperands.begin(), convertedInputOperands.end());
  operands.append(convertedOutputOperands.begin(),
                  convertedOutputOperands.end());
  return mlir::clone(
      builder, op,
      {cast<RankedTensorType>(convertedOutputOperands[0].getType())
           .dropEncoding()},
      operands);
}

IREE::Codegen::DenormalFpMathAttr
getConfigDenormalFpMathF32Attr(DictionaryAttr targetConfig) {
  if (!targetConfig) {
    return {};
  }

  return targetConfig.getAs<IREE::Codegen::DenormalFpMathAttr>(
      IREE::Codegen::DenormalFpMathAttr::getFP32DictKeyName());
}
std::optional<IREE::Codegen::DenormalFpMath>
getConfigDenormalFpMathF32(DictionaryAttr targetConfig) {
  IREE::Codegen::DenormalFpMathAttr attr =
      getConfigDenormalFpMathF32Attr(targetConfig);
  if (!attr) {
    return std::nullopt;
  }
  return attr.getValue();
}
void addConfigDenormalFpMathF32(MLIRContext *context,
                                IREE::Codegen::DenormalFpMath mode,
                                SmallVectorImpl<NamedAttribute> &config) {
  config.emplace_back(IREE::Codegen::DenormalFpMathAttr::getFP32DictKeyName(),
                      IREE::Codegen::DenormalFpMathAttr::get(context, mode));
}

//===---------------------------------------------------------------------===//
// Replace Memref users (transitively)
//===---------------------------------------------------------------------===//

/// Computes the result types for a non-trivial use replacement. This function
/// determines what the new result types should be when replacing a memref
/// operand with one of a different type.
///
/// Returns nullopt if:
/// - The operation is not one of the supported types (CastOp, SubViewOp,
///   ExpandShapeOp, CollapseShapeOp)
/// - The replacement type computation fails (e.g., for ExpandShapeOp or
///   CollapseShapeOp with incompatible layouts)
static std::optional<SmallVector<Type>>
computeNonTrivialReplacementResultTypes(OpOperand &use, Type replacementType) {
  Operation *user = use.getOwner();
  auto newSourceType = cast<MemRefType>(replacementType);
  return llvm::TypeSwitch<Operation *, std::optional<SmallVector<Type>>>(user)
      .Case([&](memref::CastOp castOp) {
        auto currentResultType = cast<MemRefType>(castOp.getResult().getType());
        auto newResultType = MemRefType::get(
            currentResultType.getShape(), currentResultType.getElementType(),
            newSourceType.getLayout(), newSourceType.getMemorySpace());
        return SmallVector<Type>{newResultType};
      })
      .Case([&](memref::SubViewOp subviewOp) {
        auto currResultType = cast<MemRefType>(subviewOp.getResult().getType());
        SmallVector<OpFoldResult> offsets = subviewOp.getMixedOffsets();
        SmallVector<OpFoldResult> sizes = subviewOp.getMixedSizes();
        SmallVector<OpFoldResult> strides = subviewOp.getMixedStrides();
        // Use rank-reduced inference if the result rank differs from source,
        // otherwise use regular inference.
        MemRefType newResultType =
            (currResultType.getRank() != newSourceType.getRank()
                 ? cast<MemRefType>(
                       memref::SubViewOp::inferRankReducedResultType(
                           currResultType.getShape(), newSourceType, offsets,
                           sizes, strides))
                 : cast<MemRefType>(memref::SubViewOp::inferResultType(
                       newSourceType, offsets, sizes, strides)));
        return SmallVector<Type>{newResultType};
      })
      .Case([&](memref::ExpandShapeOp expandOp)
                -> std::optional<SmallVector<Type>> {
        auto currResultType = cast<MemRefType>(expandOp.getResult().getType());
        FailureOr<MemRefType> newResultType =
            memref::ExpandShapeOp::computeExpandedType(
                newSourceType, currResultType.getShape(),
                expandOp.getReassociationIndices());
        if (failed(newResultType)) {
          return std::nullopt;
        }
        return SmallVector<Type>{*newResultType};
      })
      .Case([&](memref::CollapseShapeOp collapseOp)
                -> std::optional<SmallVector<Type>> {
        // Check if the collapse would be valid before computing the type.
        // computeCollapsedType has an internal assertion that fires on invalid
        // layouts, so we must check validity first.
        if (!memref::CollapseShapeOp::isGuaranteedCollapsible(
                newSourceType, collapseOp.getReassociationIndices())) {
          return std::nullopt;
        }
        MemRefType newResultType =
            memref::CollapseShapeOp::computeCollapsedType(
                newSourceType, collapseOp.getReassociationIndices());
        return SmallVector<Type>{newResultType};
      })
      .Default([](Operation *) { return std::nullopt; });
}

/// Checks whether a non-trivial replacement would be needed for this operation.
/// Returns true if the operation is one of the known memref reshaping
/// operations (CastOp, SubViewOp, ExpandShapeOp, CollapseShapeOp) that requires
/// result type propagation when the source type changes.
static bool isNonTrivialMemrefReshapeOp(Operation *op) {
  return isa<memref::CastOp, memref::SubViewOp, memref::ExpandShapeOp,
             memref::CollapseShapeOp>(op);
}

/// Replaces a `use` with the `replacement` for cases where a simple
/// substitution might lead to verification errors. Clones the operation
/// with the new operand and computed result types.
static std::optional<SmallVector<Value>>
replaceNonTrivialUse(RewriterBase &rewriter, OpOperand &use,
                     Value replacement) {
  Operation *user = use.getOwner();
  std::optional<SmallVector<Type>> resultTypes =
      computeNonTrivialReplacementResultTypes(use, replacement.getType());
  if (!resultTypes) {
    return std::nullopt;
  }

  // For memref.cast, we can fold the operation if the types now match, since
  // the cast would become trivial.
  if (llvm::equal(user->getResultTypes(), *resultTypes) &&
      isa<memref::CastOp>(user)) {
    LDBG() << "\t\tReplacing no-op memref.cast : " << *user;
    return SmallVector<Value>({replacement});
  }

  LDBG() << "\tReplacing in user by creating new user : " << *user;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(user);
  SmallVector<Value> newOperands = llvm::to_vector(user->getOperands());
  newOperands[use.getOperandNumber()] = replacement;
  Operation *newOp =
      mlir::clone(rewriter, user, llvm::to_vector(*resultTypes), newOperands);
  LDBG() << "\t\tNew user : " << *newOp;
  return llvm::to_vector_of<Value>(newOp->getResults());
}

LogicalResult canReplaceMemrefUsesAndPropagateType(Value origValue,
                                                   Type replacementType) {
  SmallVector<std::pair<Value, Type>> worklist = {{origValue, replacementType}};
  while (!worklist.empty()) {
    auto [original, newType] = worklist.pop_back_val();
    if (original.getType() == newType) {
      continue;
    }
    for (OpOperand &use : original.getUses()) {
      // ReturnLike operations cannot have their operand types changed.
      // If we can't replace the user, we can't cleanly propagate the type.
      Operation *user = use.getOwner();
      if (user->hasTrait<OpTrait::ReturnLike>()) {
        LDBG() << "canReplaceMemrefUsesAndPropagateType: cannot replace "
                  "return-like op: "
               << *user;
        return failure();
      }
      // Non-reshape operations can accept the new operand type directly.
      if (!isNonTrivialMemrefReshapeOp(user)) {
        continue;
      }

      std::optional<SmallVector<Type>> resultTypes =
          computeNonTrivialReplacementResultTypes(use, newType);
      if (!resultTypes) {
        LDBG() << "canReplaceMemrefUsesAndPropagateType: failed to compute "
                  "result types for: "
               << *user;
        return failure();
      }
      for (auto [result, resultType] :
           llvm::zip_equal(user->getResults(), *resultTypes)) {
        worklist.push_back({result, resultType});
      }
    }
  }
  return success();
}

void replaceMemrefUsesAndPropagateType(RewriterBase &rewriter, Location loc,
                                       Value origValue,
                                       Value replacementValue) {
  SmallVector<std::pair<Value, Value>> worklist;
  SmallVector<Operation *> toDeleteUsers;
  worklist.push_back({origValue, replacementValue});

  while (!worklist.empty()) {
    auto [original, replacement] = worklist.pop_back_val();
    LDBG() << "//===------------------------------------------===//";
    LDBG() << "Replacing : " << original;

    llvm::SmallDenseSet<OpOperand *> preservedUses;
    if (original.getType() != replacement.getType()) {
      for (OpOperand &use : original.getUses()) {
        Operation *user = use.getOwner();
        // Some uses cannot be replaced.
        if (user->hasTrait<OpTrait::ReturnLike>()) {
          LDBG() << "\tUnhandled user : " << *user;
          preservedUses.insert(&use);
          continue;
        }

        // Some uses might be replace-able but require creating new versions
        // of the users to pass verification.
        std::optional<SmallVector<Value>> nonTrivialUse =
            replaceNonTrivialUse(rewriter, use, replacement);
        if (nonTrivialUse) {
          // Add the results of the new users created as replacements
          // for the old users. Push this back on the to worklist.
          preservedUses.insert(&use);
          for (auto [v1, v2] :
               llvm::zip_equal(user->getResults(), nonTrivialUse.value())) {
            worklist.push_back({v1, v2});
          }
          toDeleteUsers.push_back(user);
          continue;
        }
      }
    }

    // Replace all non-preserved uses.
    rewriter.replaceUsesWithIf(original, replacement, [&](OpOperand &use) {
      if (!preservedUses.count(&use)) {
        LDBG() << "\t\tReplacing use in :" << *use.getOwner();
        return true;
      }
      return false;
    });
  }

  // Iterate over delete-able operations in reverse and delete if
  // there are no users.
  for (auto deleteOp : llvm::reverse(toDeleteUsers)) {
    if (deleteOp->use_empty()) {
      rewriter.eraseOp(deleteOp);
    }
  }
}

void sinkOpsInCFG(const SmallVector<Operation *> &allocs,
                  DominanceInfo &dominators) {
  for (Operation *sinkOp : allocs) {
    Block *dom = nullptr;
    for (Operation *user : sinkOp->getUsers()) {
      if (!dom) {
        dom = user->getBlock();
        // Find the block in the same region.
        while (dom->getParent() != sinkOp->getParentRegion()) {
          dom = dom->getParentOp()->getBlock();
        }
        continue;
      }
      dom = dominators.findNearestCommonDominator(dom, user->getBlock());
    }
    llvm::SmallDenseSet<Operation *> users;
    for (Operation *user : sinkOp->getUsers()) {
      while (user->getParentRegion() != sinkOp->getParentRegion()) {
        user = user->getParentOp();
      }
      users.insert(user);
    }
    Operation *firstUse = dom->getTerminator();
    for (Operation &op : dom->getOperations()) {
      if (users.count(&op)) {
        firstUse = &op;
        break;
      }
    }
    sinkOp->moveBefore(firstUse);
  }
}

/// Infer the number of workgroups from exportOp.
SmallVector<int64_t> getStaticNumWorkgroups(mlir::FunctionOpInterface funcOp) {
  SmallVector<int64_t> result;
  std::optional<IREE::HAL::ExecutableExportOp> exportOp = getEntryPoint(funcOp);
  if (!exportOp) {
    return result;
  }

  Block *body = exportOp->getWorkgroupCountBody();
  if (!body) {
    return result;
  }

  auto returnOp = cast<IREE::HAL::ReturnOp>(body->getTerminator());
  assert(returnOp.getNumOperands() == 3);

  for (unsigned i = 0; i < 3; ++i) {
    Operation *defOp = returnOp.getOperand(i).getDefiningOp();
    if (auto indexOp = dyn_cast_if_present<arith::ConstantIndexOp>(defOp)) {
      result.push_back(indexOp.value());
    } else {
      result.push_back(ShapedType::kDynamic);
    }
  }

  return result;
}

bool hasFusedLeadingOp(linalg::LinalgOp rootOp) {
  assert(rootOp.getNumDpsInputs() == 2 && "rootOp expected to have two inputs");

  BackwardSliceOptions options;
  options.inclusive = true;

  // Get the backward slice of each input operand and take the union.
  SetVector<Operation *> backwardSlice;
  for (OpOperand *operand : rootOp.getDpsInputOperands()) {
    SetVector<Operation *> tmpBackwardSlice;
    [[maybe_unused]] LogicalResult result =
        getBackwardSlice(operand->get(), &tmpBackwardSlice, options);
    assert(result.succeeded());
    backwardSlice.set_union(tmpBackwardSlice);
  }

  return llvm::any_of(backwardSlice, llvm::IsaPred<linalg::LinalgOp>);
}

std::optional<SizesAndScalableFlags>
getScalableTileSizesAndFlags(ArrayRef<OpFoldResult> mixedInnerTiles) {
  SmallVector<int64_t> tileSizes(mixedInnerTiles.size(), 0);
  IREE::Codegen::ScalableTileFlags scalableFlags(mixedInnerTiles.size(), false);
  for (unsigned pos = 0; pos < mixedInnerTiles.size(); ++pos) {
    // Check if we have SSA values that represent the inner tile sizes.
    // This is the case for scalable tile sizes.
    if (auto innerTileVal = dyn_cast<Value>(mixedInnerTiles[pos])) {
      std::optional<int64_t> innerTile =
          vector::getConstantVscaleMultiplier(innerTileVal);
      if (!innerTile) {
        LDBG() << "Found non-scalable dynamic inner tile!";
        return std::nullopt;
      }
      tileSizes[pos] = innerTile.value();
      scalableFlags[pos] = true;
      continue;
    }
    // Check if we have integer attributes that represent the inner tile sizes.
    // This is the case for static tile sizes.
    std::optional<int64_t> innerTile =
        getConstantIntValue(mixedInnerTiles[pos]);
    if (!innerTile.has_value()) {
      LDBG() << "Error while inferring static inner tile size!";
      return std::nullopt;
    }
    tileSizes[pos] = innerTile.value();
  }
  return SizesAndScalableFlags{tileSizes, scalableFlags};
}

FailureOr<DimBoundSize>
computeDimUpperBound(Value shapedValue, unsigned dimNum,
                     std::optional<vector::VscaleRange> vscaleRange,
                     RoundUpVscaleMultiple roundUp) {
  if (!vscaleRange.has_value()) {
    FailureOr<int64_t> maybeDimBoundSize =
        ValueBoundsConstraintSet::computeConstantBound(
            presburger::BoundType::UB, {shapedValue, dimNum},
            /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
    if (succeeded(maybeDimBoundSize)) {
      return DimBoundSize{/*baseSize=*/*maybeDimBoundSize,
                          /*scalable=*/false};
    }
    return failure();
  }
  FailureOr<DimBound> maybeDimBound =
      vector::ScalableValueBoundsConstraintSet::computeScalableBound(
          shapedValue, dimNum,
          /*vscaleMin=*/vscaleRange->vscaleMin,
          /*vscaleMax=*/vscaleRange->vscaleMax, presburger::BoundType::UB);
  if (failed(maybeDimBound)) {
    return failure();
  }
  auto boundSize = maybeDimBound->getSize();
  if (succeeded(boundSize)) {
    return boundSize;
  }
  if (roundUp == RoundUpVscaleMultiple::No) {
    return failure();
  }
  // If the upper bound map is of the form `add(subExpr, cst)` (cst <= 0),
  // round it up to `subExpr` (and try matching the bound again).
  auto binOp = dyn_cast<AffineBinaryOpExpr>(maybeDimBound->map.getResult(0));
  if (!binOp || binOp.getKind() != AffineExprKind::Add) {
    return failure();
  }
  auto cst = dyn_cast<AffineConstantExpr>(binOp.getRHS());
  if (!cst || cst.getValue() > 0) {
    return failure();
  }
  DimBound roundedDimBound{AffineMap::get(maybeDimBound->map.getNumDims(),
                                          maybeDimBound->map.getNumSymbols(),
                                          binOp.getLHS())};
  return roundedDimBound.getSize();
}

static bool isFullSlice(ArrayRef<OpFoldResult> mixedOffsets,
                        ArrayRef<OpFoldResult> mixedSizes,
                        ArrayRef<OpFoldResult> mixedStrides,
                        IREE::TensorExt::DispatchTensorType tensorType,
                        ValueRange dynamicDims) {
  OpBuilder builder(tensorType.getContext());
  SmallVector<int64_t> tensorShape = llvm::to_vector(tensorType.getShape());
  SmallVector<OpFoldResult> mixedTensorShape =
      mlir::getMixedValues(tensorShape, dynamicDims, builder);
  return areAllConstantIntValue(mixedOffsets, 0) &&
         areAllConstantIntValue(mixedStrides, 1) &&
         mixedTensorShape == mixedSizes;
}

bool isFullSlice(OffsetSizeAndStrideOpInterface sliceLoadStoreOp,
                 IREE::TensorExt::DispatchTensorType tensorType,
                 ValueRange dynamicDims) {
  return isFullSlice(
      sliceLoadStoreOp.getMixedOffsets(), sliceLoadStoreOp.getMixedSizes(),
      sliceLoadStoreOp.getMixedStrides(), tensorType, dynamicDims);
}

//===----------------------------------------------------------------------===//
// Utility functions for vector size inference for dynamic shapes
//===----------------------------------------------------------------------===//

std::optional<VectorizationTileSizes> inferSizesFromIR(scf::ForOp forOp,
                                                       OpResult opResult) {
  LDBG() << "Inferring sizes for: " << forOp;
  unsigned resultNumber = opResult.getResultNumber();
  LDBG() << " where OpResult.resultNumber = " << resultNumber;
  return inferSizesFromIR(forOp.getInitsMutable()[resultNumber].get());
}

std::optional<VectorizationTileSizes>
inferSizesFromIR(linalg::LinalgOp linalgOp, std::optional<OpResult> opResult) {
  LDBG() << "Inferring sizes for: " << linalgOp;
  if (opResult) {
    LDBG() << " where OpResult.resultNumber = " << opResult->getResultNumber();
  }

  std::optional<vector::VscaleRange> vscaleRange;
  if (!opResult) {
    // Note: Inferring scalable sizes is not supported is `opResult` is set
    // (which is used to compute sizes for linalg.pack/unpack).
    auto targetAttr = IREE::HAL::ExecutableTargetAttr::lookup(linalgOp);
    vscaleRange = getVscaleRange(targetAttr);
  }

  VectorizationTileSizes result;
  unsigned numDims = linalgOp.getNumLoops();
  for (int dim = 0; dim < numDims; ++dim) {
    // Map dimension `dim` to an operand dimension that we will use to
    // traverse the U-D chain to get `dim` vector size information.
    SmallVector<std::pair<Value, unsigned>> operandDimPairs;
    linalgOp.mapIterationSpaceDimToAllOperandDims(dim, operandDimPairs);
    if (operandDimPairs.empty()) {
      return std::nullopt;
    }

    Value firstOperand = operandDimPairs[0].first;
    unsigned firstOperandDim = operandDimPairs[0].second;

    // Trivial case: `dim` size is available in the operand type.
    int64_t dimSize =
        cast<ShapedType>(firstOperand.getType()).getShape()[firstOperandDim];
    bool dimScalable = false;
    if (ShapedType::isStatic(dimSize)) {
      result.vectorSizes.push_back(dimSize);
      result.vectorScalableFlags.push_back(dimScalable);
      LDBG() << "Inferred iteration size '" << dimSize << "' for dimension '"
             << dim << "'";
      continue;
    }

    // Use ValueBounds analysis to infer `dim` size upper bound.
    FailureOr<DimBoundSize> maybeDimBound;
    for (auto operandDimPair : operandDimPairs) {
      Value operand = operandDimPair.first;
      unsigned operandDim = operandDimPair.second;
      maybeDimBound = computeDimUpperBound(operand, operandDim, vscaleRange,
                                           RoundUpVscaleMultiple::Yes);
      if (succeeded(maybeDimBound)) {
        break;
      }
    }

    if (failed(maybeDimBound)) {
      return std::nullopt;
    }

    dimSize = maybeDimBound->baseSize;
    dimScalable = maybeDimBound->scalable;
    result.vectorSizes.push_back(dimSize);
    result.vectorScalableFlags.push_back(dimScalable);
    LDBG() << "Inferred iteration size '" << dimSize
           << (dimScalable ? " x vscale" : "") << "' for dimension '" << dim
           << "'";
  }

  if (opResult) {
    assert(!llvm::is_contained(result.vectorScalableFlags, true) &&
           "inferring scalable bounds with `opResult` not supported!");
    result.destShape = linalgOp.getIndexingMapMatchingResult(opResult.value())
                           .compose(result.vectorSizes);
  }

  return result;
}

std::optional<VectorizationTileSizes> inferSizesFromIR(linalg::PackOp op) {
  LDBG() << "Inferring dest sizes for: " << op;
  if (llvm::any_of(op.getInnerTiles(), [](OpFoldResult v) {
        return !getConstantIntValue(v).has_value();
      })) {
    LDBG() << "skip, because inner_tiles are not all constant";
    return std::nullopt;
  }

  VectorizationTileSizes result;
  std::optional<VectorizationTileSizes> inferred =
      inferSizesFromIR(op.getSource());
  if (!inferred) {
    return std::nullopt;
  }
  result.vectorSizes = inferred.value().destShape;

  for (auto [dimPos, tileSize] :
       llvm::zip_equal(op.getInnerDimsPos(), op.getStaticInnerTiles())) {
    if (result.vectorSizes[dimPos] % tileSize != 0) {
      return std::nullopt;
    }
    result.vectorSizes[dimPos] /= tileSize;
  }
  auto outerDimsPerm = op.getOuterDimsPerm();
  if (!outerDimsPerm.empty()) {
    applyPermutationToVector(result.vectorSizes, outerDimsPerm);
  }
  llvm::append_range(result.vectorSizes, op.getStaticInnerTiles());

  LLVM_DEBUG({
    LDBG() << "After adjustment with inner tiles and outer_dims_perm:";
    for (auto [idx, val] : llvm::enumerate(result.vectorSizes)) {
      LDBG() << "Dim #" << idx << ": " << val;
    }
  });
  result.destShape = result.vectorSizes;

  return result;
}

std::optional<SizesAndScalableFlags>
getVectorInputSizesFromUnpackedDomain(linalg::PackOp op,
                                      ArrayRef<int64_t> readVectorSizes,
                                      ArrayRef<bool> scalableFlags) {
  assert(readVectorSizes.size() == op.getSourceRank());
  if (llvm::any_of(scalableFlags, [](bool val) { return val; })) {
    return std::nullopt;
  }
  // TODO: Infer scalable sizes.
  if (llvm::any_of(op.getStaticInnerTiles(), ShapedType::isDynamic)) {
    return std::nullopt;
  }

  SmallVector<int64_t> writeSizes(readVectorSizes);
  SmallVector<bool> writeScalableFlags(scalableFlags);
  for (int64_t innerTileSize : op.getStaticInnerTiles()) {
    writeSizes.push_back(innerTileSize);
    writeScalableFlags.push_back(false);
  }

  return SizesAndScalableFlags{writeSizes, writeScalableFlags};
}

std::optional<SizesAndScalableFlags>
getVectorInputSizesFromDestTiles(linalg::UnPackOp op,
                                 ArrayRef<int64_t> writeVectorSizes,
                                 ArrayRef<bool> scalableFlags) {
  assert(writeVectorSizes.size() == op.getDestRank());
  if (llvm::any_of(scalableFlags, [](bool val) { return val == true; })) {
    return std::nullopt;
  }

  ArrayRef<int64_t> innerDimPos = op.getInnerDimsPos();
  ArrayRef<int64_t> innerTiles = op.getStaticInnerTiles();
  ArrayRef<int64_t> sourceShape = op.getSourceType().getShape();
  ArrayRef<int64_t> outerDimsPerm = op.getOuterDimsPerm();

  // readVectorSizes is the size of tensor used to read and apply mask. It is
  // set like this: Let's say the vectorSize (VS) array is size 'N' and
  // the sourceShape(SS) is 'M' where M >= N and InnerTileSizes (IT) of
  // size M-N
  // Thus:
  // - initially: readVectorSizes = vectorInputSizes
  // - Divide all the readMaskShape locations pointed by innerDimPos
  //   by the innerTileSize attribute value.
  // - if outer_dims_perms is present: do that permutation on readVectorSizes.
  // - Append the remaining shape from SS
  // E.g. let's say let's say unpackTensorType.getShape() = <8x8x32x16>
  // inner Dim Pos = [0, 1] and Inner Tiles = [32, 16], vector_sizes are [512,
  // 128] and outer_dims_perm is [1, 0] then read shape is:
  //   ReadVectorSizes(initial): [512, 128]
  //   Final Value(after innerDim Adjustment): [512/32, 128/16]
  //                                           = [16, 8]
  //   After applying outer_dims_perm: [8, 16]
  //   After appending the rest of the sourceShape: [8, 16, 32, 16]
  SmallVector<int64_t> vectorSizes(writeVectorSizes);
  for (auto [index, size] : enumerate(innerTiles)) {
    vectorSizes[innerDimPos[index]] =
        llvm::divideCeil(vectorSizes[innerDimPos[index]], size);
  }
  if (!outerDimsPerm.empty()) {
    applyPermutationToVector(vectorSizes, outerDimsPerm);
  }
  vectorSizes.append(sourceShape.begin() + vectorSizes.size(),
                     sourceShape.end());

  SizesAndScalableFlags result;
  result.first.assign(vectorSizes.begin(), vectorSizes.end());
  result.second.resize(result.first.size(), false);

  return result;
}

std::optional<VectorizationTileSizes> inferSizesFromIR(linalg::UnPackOp op) {
  LDBG() << "Inferring dest sizes for: " << op;

  if (llvm::any_of(op.getInnerTiles(), [](OpFoldResult v) {
        return !getConstantIntValue(v).has_value();
      })) {
    LDBG() << "failed on inference because inner_tiles are not all constant";
    return std::nullopt;
  }

  VectorizationTileSizes result;
  std::optional<VectorizationTileSizes> inferred =
      inferSizesFromIR(op.getSource());
  if (!inferred) {
    return std::nullopt;
  }
  result.vectorSizes = inferred.value().destShape;

  result.vectorSizes.resize(op.getDestType().getRank());
  auto outerDimsPerm = op.getOuterDimsPerm();
  if (!outerDimsPerm.empty()) {
    applyPermutationToVector(result.vectorSizes,
                             invertPermutationVector(outerDimsPerm));
  }
  for (auto [dimPos, tileSize] :
       llvm::zip_equal(op.getInnerDimsPos(), op.getStaticInnerTiles())) {
    result.vectorSizes[dimPos] *= tileSize;
  }

  LLVM_DEBUG({
    LDBG() << "After adjustment with inner tiles and outer_dims_perm:";
    for (auto [idx, val] : llvm::enumerate(result.vectorSizes)) {
      LDBG() << "Dim #" << idx << ": " << val;
    }
  });

  std::optional<SizesAndScalableFlags> maybeInputVectorSizes =
      getVectorInputSizesFromDestTiles(op, result.vectorSizes,
                                       result.vectorScalableFlags);
  if (!maybeInputVectorSizes) {
    return std::nullopt;
  }
  std::tie(result.vectorSizes, result.vectorScalableFlags) =
      maybeInputVectorSizes.value();
  LLVM_DEBUG({
    LDBG() << "After infer read vector sizes from dest shape:";
    for (auto [idx, val] : llvm::enumerate(result.vectorSizes)) {
      LDBG() << "Dim #" << idx << ": " << val;
    }
  });
  result.destShape = result.vectorSizes;

  return result;
}

std::optional<VectorizationTileSizes>
inferSizesFromIR(IREE::Codegen::UKernelGenericOp ukernelOp, OpResult opResult) {
  LDBG() << "Inferring dest sizes for: " << ukernelOp;
  auto resultType = dyn_cast<RankedTensorType>(opResult.getType());
  if (!resultType) {
    LDBG()
        << "failed to infer sizes because result type is not a ranked tensor";
    return std::nullopt;
  }

  VectorizationTileSizes result;
  for (auto [idx, dim] : llvm::enumerate(resultType.getShape())) {
    if (ShapedType::isDynamic(dim)) {
      FailureOr<int64_t> maybeDimBound =
          ValueBoundsConstraintSet::computeConstantBound(
              presburger::BoundType::UB, {opResult, static_cast<unsigned>(idx)},
              /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
      if (failed(maybeDimBound)) {
        LDBG() << "failed to infer bounds for dynamic dim";
        return std::nullopt;
      }
      result.vectorSizes.push_back(maybeDimBound.value());
    } else {
      result.vectorSizes.push_back(dim);
    }
  }
  result.destShape = result.vectorSizes;

  LLVM_DEBUG({
    LDBG() << "Inferred vector sizes:";
    for (auto [idx, val] : llvm::enumerate(result.vectorSizes)) {
      LDBG() << "Dim #" << idx << ": " << val;
    }
  });

  return result;
}

std::optional<VectorizationTileSizes> static inferSizesFromMixedSizes(
    SmallVector<OpFoldResult> shape) {
  VectorizationTileSizes result;
  for (OpFoldResult dim : shape) {
    FailureOr<int64_t> maybeDimBound =
        ValueBoundsConstraintSet::computeConstantBound(
            presburger::BoundType::UB, dim,
            /*stopCondition=*/nullptr, ValueBoundsOptions{/*closedUB=*/true});
    if (failed(maybeDimBound)) {
      LDBG() << "failed to infer bounds for dim #" << dim;
      return std::nullopt;
    }
    LDBG() << "Dim #" << dim << ": " << maybeDimBound.value();
    result.vectorSizes.push_back(maybeDimBound.value());
    result.destShape.push_back(maybeDimBound.value());
  }
  return result;
}

std::optional<VectorizationTileSizes> inferSizesFromIR(Value val) {
  if (!val.getDefiningOp()) {
    return std::nullopt;
  }

  std::optional<VectorizationTileSizes> result;
  LDBG() << "Inferring sizes for: " << val;
  TypeSwitch<Operation *, void>(val.getDefiningOp())
      .Case([&](linalg::LinalgOp op) {
        result = inferSizesFromIR(op, cast<OpResult>(val));
      })
      .Case([&](linalg::PackOp op) { result = inferSizesFromIR(op); })
      .Case([&](scf::ForOp op) {
        result = inferSizesFromIR(op, cast<OpResult>(val));
      })
      .Case<tensor::ExtractSliceOp, tensor::EmptyOp>([&](auto op) {
        // tensor::ExtractSliceOp is not vectorizable, so only `destShape` has
        // the values.
        result = inferSizesFromMixedSizes(op.getMixedSizes());
      })
      .Case([&](IREE::Codegen::UKernelGenericOp op) {
        result = inferSizesFromIR(op, cast<OpResult>(val));
      })
      .Default([&](Operation *) {});

  return result;
}

std::optional<int64_t> getConstantIndex(Value value) {
  if (!isa<IndexType>(value.getType())) {
    return std::nullopt;
  }

  APInt val;
  if (!matchPattern(value, m_ConstantInt(&val))) {
    return std::nullopt;
  }

  return val.getSExtValue();
}

bool alwaysRunsFirstIteration(scf::ForOp op) {
  // Can't perform the analysis if the loops's bounds aren't index-typed.
  if (!op.getInductionVar().getType().isIndex()) {
    return false;
  }
  FailureOr<bool> isLb = ValueBoundsConstraintSet::compare(
      getAsOpFoldResult(op.getLowerBound()), ValueBoundsConstraintSet::LT,
      getAsOpFoldResult(op.getUpperBound()));
  return isLb.value_or(false);
}

bool neverRunsSecondIteration(scf::ForOp op) {
  // Can't perform the analysis if the loops's bounds aren't index-typed.
  if (!op.getInductionVar().getType().isIndex()) {
    return false;
  }
  // If the upper bound (ub) is less than or equal to the loop step, then
  // lower bound  + step must be greater than the upper bound, assuming the
  // lower bound is non-negative.
  FailureOr<bool> isUbUnderStep = ValueBoundsConstraintSet::compare(
      getAsOpFoldResult(op.getUpperBound()), ValueBoundsConstraintSet::LE,
      getAsOpFoldResult(op.getStep()));
  FailureOr<bool> isLbNonNegative = ValueBoundsConstraintSet::compare(
      getAsOpFoldResult(op.getLowerBound()), ValueBoundsConstraintSet::GE,
      getAsIndexOpFoldResult(op.getContext(), 0));
  return isUbUnderStep.value_or(false) && isLbNonNegative.value_or(false);
}

bool hasExternalCapture(linalg::GenericOp genericOp) {
  Block &body = genericOp.getRegion().front();
  for (Operation &op : body.getOperations()) {
    for (Value operand : op.getOperands()) {
      if (auto bArg = dyn_cast<BlockArgument>(operand)) {
        // Check whether the operand lies in the same block.
        if (bArg.getOwner() == &body) {
          continue;
        }
        return true;
      }
      Operation *defOp = operand.getDefiningOp();
      // Scalar constant is allowed.
      if (defOp && defOp->hasTrait<mlir::OpTrait::ConstantLike>()) {
        Type type = operand.getType();
        if (type.isIntOrFloat() || type.isIndex()) {
          continue;
        }
      }
      // If defining op is not inside the block, it’s an external value.
      if (!defOp || defOp->getBlock() != &body) {
        return true;
      }
    }
  }
  return false; // All operands are locally defined or block arguments.
}

//===----------------------------------------------------------------------===//
// Utility functions for copy operations
//===----------------------------------------------------------------------===//

Operation *createLinalgCopyOp(OpBuilder &b, Location loc, Value from, Value to,
                              ArrayRef<NamedAttribute> attributes) {
  auto memrefTypeFrom = dyn_cast<MemRefType>(from.getType());
  auto memrefTypeTo = dyn_cast<MemRefType>(to.getType());
  if (!memrefTypeFrom || !memrefTypeTo ||
      memrefTypeFrom.getRank() != memrefTypeTo.getRank()) {
    mlir::emitError(
        loc, "unable to generate copy op within bufferization from type ")
        << memrefTypeFrom << " to " << memrefTypeTo;
    return nullptr;
  }
  AffineMap id =
      AffineMap::getMultiDimIdentityMap(memrefTypeTo.getRank(), b.getContext());
  SmallVector<utils::IteratorType> iteratorTypes(memrefTypeTo.getRank(),
                                                 utils::IteratorType::parallel);
  return linalg::GenericOp::create(
      b, loc,
      /*inputs=*/from,
      /*outputs=*/to,
      /*indexingMaps=*/llvm::ArrayRef({id, id}),
      /*iteratorTypes=*/iteratorTypes,
      [](OpBuilder &b, Location loc, ValueRange args) {
        linalg::YieldOp::create(b, loc, args.front());
      },
      attributes);
}

SmallVector<OpFoldResult> getCopyTileSizes(OpBuilder &b, memref::CopyOp copy) {
  int64_t rank = copy.getTarget().getType().getRank();
  if (rank == 0) {
    return {};
  }

  SmallVector<OpFoldResult> tileSizes(rank - 1, b.getIndexAttr(1));
  int64_t elementBitWidth =
      cast<MemRefType>(copy.getTarget().getType()).getElementTypeBitWidth();
  tileSizes.push_back(b.getIndexAttr(kPreferredCopyNumBits / elementBitWidth));
  return tileSizes;
}

std::optional<SmallVector<int64_t>> getCopyTileSizes(linalg::CopyOp copyOp) {
  auto type =
      dyn_cast<MemRefType>(copyOp.getDpsInputOperand(0)->get().getType());
  if (!type) {
    return std::nullopt;
  }
  SmallVector<int64_t> bounds = copyOp.getStaticLoopRanges();
  int64_t elementBitWidth = type.getElementTypeBitWidth();
  SmallVector<int64_t> tileSizes(bounds.size(), 1);

  // Distribute the preferred number of elements being copied across multiple
  // dimensions if possible, starting from the innermost dimension.
  int64_t remPreferredCopyNumElementsDiv =
      kPreferredCopyNumBits / elementBitWidth;
  for (auto [i, b] : llvm::enumerate(llvm::reverse(bounds))) {
    size_t index = bounds.size() - i - 1;
    // If the bound is dynamic or larger than what we can distribute, use
    // the remaining preferred elements and stop.
    if (ShapedType::isDynamic(b) || remPreferredCopyNumElementsDiv < b) {
      tileSizes[index] = remPreferredCopyNumElementsDiv;
      break;
    }
    tileSizes[index] = b;
    remPreferredCopyNumElementsDiv /= b;
    if (remPreferredCopyNumElementsDiv == 0) {
      break;
    }
  }
  return tileSizes;
}

//===----------------------------------------------------------------------===//
// Utility functions for accumulating operations
//===----------------------------------------------------------------------===//

// Get the `iree_tensor_ext.dispatch.tensor.load` that this value is
// populated with. This could potentially walk the use-def chain to get the load
// operation, but for now it just returns the load op if that is the defining
// operation for `v`.
template <typename LoadOpTy>
static std::optional<LoadOpTy> getLoadOp(Value v) {
  if (auto loadOp = v.getDefiningOp<LoadOpTy>()) {
    return loadOp;
  }
  return std::nullopt;
}

// Get the `iree_tensor_ext.dispatch.tensor.store` that this value is
// populated writes to. This could potentially walk the use-def chain of DPS
// init operands to get the store operation, but for now it just returns the
// store op if the result has a single use and that use is the store op.
template <typename StoreOpTy>
static std::optional<StoreOpTy> getStoreOp(Value v) {
  if (v.getNumUses() != 1) {
    return std::nullopt;
  }
  if (auto storeOp = dyn_cast<StoreOpTy>(*(v.getUsers().begin()))) {
    return storeOp;
  }
  return std::nullopt;
}

bool isValidInPlaceAccumulatingOp(DestinationStyleOpInterface dpsOp) {
  assert(dpsOp.getNumDpsInits() == 1 &&
         "expected op to have a single outs operand");
  OpOperand *initValue = dpsOp.getDpsInitOperand(0);

  // Case 1. Check for the case when reading/writing from the same buffer
  // through `iree_codegen.load_from_buffer`/`iree_codegen.store_to_buffer`.
  {
    std::optional<IREE::Codegen::LoadFromBufferOp> loadOp =
        getLoadOp<IREE::Codegen::LoadFromBufferOp>(initValue->get());
    std::optional<IREE::Codegen::StoreToBufferOp> storeOp =
        getStoreOp<IREE::Codegen::StoreToBufferOp>(dpsOp->getResult(0));
    if (loadOp && storeOp && loadOp->getBuffer() == storeOp->getBuffer()) {
      return true;
    }
  }

  // Case 2. If the `outs` operand is from a read-write buffer, and the result
  // is writing into the same buffer, do not convert to a non-accumulating gemm.
  // This currently would only work for very simple cases, but could be
  // generalized further.
  {
    std::optional<IREE::TensorExt::DispatchTensorLoadOp> initLoadOp =
        getLoadOp<IREE::TensorExt::DispatchTensorLoadOp>(initValue->get());
    std::optional<IREE::TensorExt::DispatchTensorStoreOp> resultStoreOp =
        getStoreOp<IREE::TensorExt::DispatchTensorStoreOp>(dpsOp->getResult(0));
    if (initLoadOp && resultStoreOp && initLoadOp->getSource() &&
        resultStoreOp->getTarget()) {
      // Check that the source and the result have a read/write tag. If they
      // don't then its really a bug in the way the dispatch is formed, but
      // check here for safety.
      if (initLoadOp->getSourceType().getAccess() ==
          IREE::TensorExt::TensorAccess::ReadWrite) {
        return true;
      }
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Utility functions to collect root ops.
//===----------------------------------------------------------------------===//

SmallVector<Operation *> getTunerRootOps(Operation *scopeOp) {
  SmallVector<Operation *> rootOps;

  scopeOp->walk([&](Operation *op) {
    if (hasRootOpInfo(op)) {
      rootOps.push_back(op);
    }
  });

  return rootOps;
}

std::optional<int64_t> getPackedElementsPerByte(ShapedType type) {
  // A tensor's encoding says whether i1 is packed; other shaped types have
  // none.
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType) {
    tensorType = RankedTensorType::get(type.getShape(), type.getElementType());
  }
  if (!needToPackSubByteElements(tensorType)) {
    return std::nullopt;
  }
  return 8 / type.getElementTypeBitWidth();
}

bool hasByteAlignedSubByteAccesses(
    FunctionOpInterface funcOp, std::optional<SubByteDivisibilityFacts> facts) {
  if (funcOp.isExternal()) {
    return true;
  }
  auto isWholeBytes = [&](OpFoldResult value, int64_t elementsPerByte) {
    if (std::optional<int64_t> constant = getConstantIntValue(value)) {
      return *constant % elementsPerByte == 0;
    }
    return facts &&
           facts->valueDivisor(cast<Value>(value)) % elementsPerByte == 0;
  };
  // The packed type an access reads or writes, and the dynamic dims of the
  // buffer it addresses.
  auto getAccessedType =
      [&](Operation *op,
          Value operand) -> std::optional<std::pair<ShapedType, ValueRange>> {
    if (auto shapedType = dyn_cast<ShapedType>(operand.getType())) {
      return std::make_pair(shapedType, ValueRange());
    }
    if (auto load = dyn_cast<IREE::TensorExt::DispatchTensorLoadOp>(op)) {
      if (operand == load.getSource()) {
        return std::make_pair(
            ShapedType(load.getSourceType().asRankedTensorType()),
            ValueRange(load.getSourceDims()));
      }
    }
    if (auto store = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(op)) {
      if (operand == store.getTarget()) {
        return std::make_pair(
            ShapedType(store.getTargetType().asRankedTensorType()),
            ValueRange(store.getTargetDims()));
      }
    }
    return std::nullopt;
  };
  // Direct memref arguments have no defining result for the walk to inspect.
  // Their rows obey the same byte-alignment contract as produced buffers.
  for (BlockArgument argument : funcOp.getArguments()) {
    auto type = dyn_cast<ShapedType>(argument.getType());
    if (!type || !type.hasRank()) {
      continue;
    }
    std::optional<int64_t> elementsPerByte = getPackedElementsPerByte(type);
    if (!elementsPerByte) {
      continue;
    }
    if (type.getRank() == 0) {
      return false;
    }
    int64_t rowSize = type.getShape().back();
    if (ShapedType::isStatic(rowSize)) {
      if (rowSize % *elementsPerByte != 0) {
        return false;
      }
    } else if (!facts || facts->dimDivisor(argument, type.getRank() - 1) %
                                 *elementsPerByte !=
                             0) {
      return false;
    }
  }
  WalkResult result = funcOp.walk([&](Operation *op) {
    auto access = dyn_cast<OffsetSizeAndStrideOpInterface>(op);
    for (OpResult opResult : op->getResults()) {
      auto shapedType = dyn_cast<ShapedType>(opResult.getType());
      if (!shapedType || !shapedType.hasRank()) {
        continue;
      }
      std::optional<int64_t> elementsPerByte =
          getPackedElementsPerByte(shapedType);
      if (!elementsPerByte) {
        continue;
      }
      if (shapedType.getRank() == 0) {
        return WalkResult::interrupt();
      }
      int64_t rows = shapedType.getShape().back();
      if (ShapedType::isStatic(rows)) {
        if (rows % *elementsPerByte != 0) {
          return WalkResult::interrupt();
        }
        continue;
      }
      // A slice's dynamic row length is its last size, checked below.
      bool isCheckedSlice =
          facts && access && !access.getMixedOffsets().empty();
      if (!isCheckedSlice &&
          !(facts && facts->dimDivisor(opResult, shapedType.getRank() - 1) %
                             *elementsPerByte ==
                         0)) {
        return WalkResult::interrupt();
      }
    }
    if (!access || access.getMixedOffsets().empty()) {
      return WalkResult::advance();
    }
    for (Value operand : op->getOperands()) {
      std::optional<std::pair<ShapedType, ValueRange>> accessed =
          getAccessedType(op, operand);
      if (!accessed || !accessed->first.hasRank()) {
        continue;
      }
      auto [shapedType, dynamicDims] = *accessed;
      std::optional<int64_t> elementsPerByte =
          getPackedElementsPerByte(shapedType);
      if (!elementsPerByte) {
        continue;
      }
      if (!isWholeBytes(access.getMixedOffsets().back(), *elementsPerByte) ||
          !isWholeBytes(access.getMixedSizes().back(), *elementsPerByte) ||
          !isOneInteger(access.getMixedStrides().back())) {
        return WalkResult::interrupt();
      }
      // The rows of the addressed buffer start on bytes only when they are
      // whole bytes long.
      if (!dynamicDims.empty() && shapedType.getRank() > 0 &&
          ShapedType::isDynamic(shapedType.getShape().back()) &&
          !isWholeBytes(dynamicDims.back(), *elementsPerByte)) {
        return WalkResult::interrupt();
      }
      if (shapedType.getRank() > 0 &&
          ShapedType::isStatic(shapedType.getShape().back()) &&
          shapedType.getShape().back() % *elementsPerByte != 0) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

bool hasByteOwnedPackedTiles(ArrayRef<Operation *> computeOps,
                             ArrayRef<unsigned> levels) {
  // Packed results and the innermost loop dimension of each.
  SmallVector<std::tuple<Operation *, int64_t, int64_t>> packedResults;
  for (Operation *op : computeOps) {
    for (OpResult result : op->getResults()) {
      auto shapedType = dyn_cast<ShapedType>(result.getType());
      std::optional<int64_t> elementsPerByte =
          shapedType && shapedType.hasRank()
              ? getPackedElementsPerByte(shapedType)
              : std::nullopt;
      if (!elementsPerByte) {
        continue;
      }
      // A pack's innermost result dimension is a whole inner tile, which no
      // tiling level splits.
      if (auto packOp = dyn_cast<linalg::PackOp>(op)) {
        std::optional<int64_t> innerTile =
            packOp.getStaticInnerTiles().empty()
                ? std::nullopt
                : std::optional<int64_t>(packOp.getStaticInnerTiles().back());
        if (innerTile && ShapedType::isStatic(*innerTile) &&
            *innerTile % *elementsPerByte == 0) {
          continue;
        }
        return false;
      }
      auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
      if (!linalgOp) {
        return false;
      }
      AffineMap map = linalgOp.getIndexingMapMatchingResult(result);
      if (map.getNumResults() == 0) {
        return false;
      }
      auto dimExpr = dyn_cast<AffineDimExpr>(map.getResults().back());
      if (!dimExpr) {
        return false;
      }
      packedResults.emplace_back(op, dimExpr.getPosition(), *elementsPerByte);
    }
  }
  if (packedResults.empty()) {
    return true;
  }
  SmallVector<Operation *> tileableOps = llvm::filter_to_vector(
      computeOps, [](Operation *op) { return isa<TilingInterface>(op); });
  IterationDimTracker dimTracker(tileableOps);
  for (auto [op, loopDim, elementsPerByte] : packedResults) {
    int64_t globalDimIdx = dimTracker.getGlobalDimIdx(op, loopDim);
    for (Operation *configured : tileableOps) {
      auto config = getLoweringConfig(configured);
      if (!config) {
        continue;
      }
      for (unsigned level : levels) {
        if (!config.hasTilingLevel(level)) {
          continue;
        }
        SmallVector<int64_t> sizes =
            config.getStaticTilingLevelSizes(level, configured);
        if (sizes.size() >
            cast<TilingInterface>(configured).getLoopIteratorTypes().size()) {
          return false;
        }
        for (auto [pos, size] : llvm::enumerate(sizes)) {
          if (size > 0 && size % elementsPerByte != 0 &&
              dimTracker.getGlobalDimIdx(configured, pos) == globalDimIdx) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

} // namespace mlir::iree_compiler
