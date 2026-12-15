// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonTargetBackend.h"

#include <string>

#include "experimental/compiler/plugins/target/Hexagon/CodeGen/IR/HexagonDialect.h"
#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonExecutableSerialization.h"
#include "experimental/compiler/plugins/target/Hexagon/Target/HexagonLLVMTarget.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"

namespace mlir::iree_compiler::hexagon::target {
namespace IREE = mlir::iree_compiler::IREE;
namespace HAL = mlir::iree_compiler::IREE::HAL;

namespace {
struct UnsupportedTranslationPass final
    : PassWrapper<UnsupportedTranslationPass,
                  OperationPass<HAL::ExecutableVariantOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnsupportedTranslationPass)
  void runOnOperation() override {
    getOperation().emitOpError(
        "Hexagon executable lowering is not implemented");
    signalPassFailure();
  }
};

}  // namespace

class HexagonTargetBackend final : public HAL::TargetBackend {
 public:
  explicit HexagonTargetBackend(const HexagonOptions& options)
      : hexagonOptions(options) {}

  std::string getLegacyDefaultDeviceID() const override { return "hexagon"; }

  void getDefaultExecutableTargets(
      mlir::MLIRContext* context, llvm::StringRef deviceID,
      mlir::DictionaryAttr deviceConfigAttr,
      llvm::SmallVectorImpl<HAL::ExecutableTargetAttr>& executableTargetAttrs)
      const override {
    executableTargetAttrs.push_back(getExecutableTarget(context));
  }

  HAL::ExecutableTargetAttr getExecutableTarget(
      mlir::MLIRContext* context) const {
    mlir::Builder builder(context);

    llvm::SmallVector<mlir::NamedAttribute> configItems;
    createHexagonTarget(hexagonOptions)
        .storeToConfigAttrs(context, configItems);

    configItems.emplace_back(builder.getNamedAttr(
        "hexagon.version", builder.getStringAttr(hexagonOptions.version)));

    // The HAL uses the executable format when matching a device to a variant.
    return builder.getAttr<HAL::ExecutableTargetAttr>(
        builder.getStringAttr("hexagon"),
        builder.getStringAttr("embedded-elf-hexagon"),
        builder.getDictionaryAttr(configItems));
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<LLVM::LLVMDialect, IREE::Hexagon::IREEHexagonDialect,
                    mlir::async::AsyncDialect>();
    registerBuiltinDialectTranslation(registry);
    registerLLVMDialectTranslation(registry);
  }

  void buildTranslationPassPipeline(HAL::ExecutableTargetAttr targetAttr,
                                    mlir::OpPassManager& passManager) override {
    passManager.addPass(std::make_unique<UnsupportedTranslationPass>());
  }

  mlir::LogicalResult serializeExecutable(
      const SerializationOptions& options, HAL::ExecutableVariantOp variantOp,
      mlir::OpBuilder& executableBuilder) override {
    return serializeHexagonExecutable(hexagonOptions, options, variantOp,
                                      executableBuilder);
  }

 private:
  const HexagonOptions& hexagonOptions;
};

std::shared_ptr<HAL::TargetBackend> createHexagonTargetBackend(
    const HexagonOptions& options) {
  return std::make_shared<HexagonTargetBackend>(options);
}

}  // namespace mlir::iree_compiler::hexagon::target
