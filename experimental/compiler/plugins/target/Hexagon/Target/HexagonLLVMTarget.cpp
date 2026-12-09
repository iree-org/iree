// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonLLVMTarget.h"

#include "experimental/compiler/plugins/target/Hexagon/CodeGen/TargetConfig.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "mlir/IR/Builders.h"

namespace mlir::iree_compiler::hexagon::target {

using codegen::kMaxStackAllocationSizeAttrName;
using codegen::kNativeVectorSizeAttrName;

static constexpr char kCpuAttrName[] = "cpu";

void HexagonTarget::storeToConfigAttrs(
    mlir::MLIRContext* context,
    llvm::SmallVectorImpl<mlir::NamedAttribute>& config) const {
  mlir::Builder b(context);
  addConfigTargetTriple(context, triple, config);
  config.emplace_back(b.getStringAttr(kCpuAttrName), b.getStringAttr(dsp));
  addConfigCpuFeatures(context, dspFeatures, config);
  addConfigDataLayout(context, dataLayout, config);
  config.emplace_back(b.getStringAttr(kNativeVectorSizeAttrName),
                      b.getI64IntegerAttr(vectorWidthInBytes));
  config.emplace_back(b.getStringAttr(kMaxStackAllocationSizeAttrName),
                      b.getI64IntegerAttr(maxStackAllocSizeInBytes));
}

/// Returns the HVX vector register width selected by the feature string:
/// 128 bytes unless `+hvx-length64b` is requested.
static int64_t getHvxVectorWidthInBytes(llvm::StringRef features) {
  int64_t width = 128;
  llvm::SmallVector<llvm::StringRef> featureList;
  features.split(featureList, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (llvm::StringRef feature : featureList) {
    feature = feature.trim();
    if (feature == "+hvx-length64b")
      width = 64;
    else if (feature == "+hvx-length128b")
      width = 128;
  }
  return width;
}

HexagonTarget createHexagonTarget(const HexagonOptions& options) {
  HexagonTarget target;
  target.triple = "hexagon-unknown-unknown-elf";
  target.dsp = "hexagonv" + options.version;
  target.dspFeatures = options.features;
  target.dataLayout =
      "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:"
      "32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-"
      "v2048:2048:2048";
  target.vectorWidthInBytes = getHvxVectorWidthInBytes(options.features);
  target.maxStackAllocSizeInBytes = 16 * 1024;
  return target;
}

}  // namespace mlir::iree_compiler::hexagon::target
