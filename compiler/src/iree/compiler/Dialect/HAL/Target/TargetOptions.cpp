// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/Target/TargetOptions.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"

IREE_DEFINE_COMPILER_OPTION_FLAGS(
    mlir::iree_compiler::IREE::HAL::TargetOptions);

namespace mlir::iree_compiler::IREE::HAL {

void TargetOptions::bindOptions(OptionsBinder &binder) {
  static llvm::cl::OptionCategory halTargetOptionsCategory(
      "IREE HAL executable target options");

  // This function is called as part of registering the pass
  // TranslateAllExecutablesPass. Pass registry is also statically
  // initialized, so targetBackendsFlags needs to be here to be initialized
  // first.
  binder.list<std::string>(
      "iree-hal-target-backends", legacyTargetBackends,
      llvm::cl::desc("Target backends for executable compilation."),
      llvm::cl::ZeroOrMore, llvm::cl::cat(halTargetOptionsCategory));

  binder.list<std::string>("iree-hal-target-device", targetDevices,
                           llvm::cl::desc("Target device specifications."),
                           llvm::cl::ZeroOrMore,
                           llvm::cl::cat(halTargetOptionsCategory));
  binder.opt<std::string>(
      "iree-hal-default-device", defaultDevice,
      llvm::cl::desc("Which device is considered the default when no device "
                     "affinity is specified. Either the device name when names "
                     "are specified or the numeric ordinal of the device."),
      llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<int>(
      "iree-hal-executable-debug-level", debugLevel,
      llvm::cl::desc("Debug level for executable translation (0-3)"),
      llvm::cl::init(2), llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<std::string>(
      "iree-hal-dump-executable-files-to", executableFilesPath,
      llvm::cl::desc(
          "Meta flag for all iree-hal-dump-executable-* options. Path to write "
          "executable files (sources, benchmarks, intermediates, binaries) "
          "to."),
      llvm::cl::callback([&](const std::string &path) {
        if (executableSourcesPath.empty()) {
          executableSourcesPath = path;
        }
        if (executableConfigurationsPath.empty()) {
          executableConfigurationsPath = path;
        }
        if (executableBenchmarksPath.empty()) {
          executableBenchmarksPath = path;
        }
        if (executableIntermediatesPath.empty()) {
          executableIntermediatesPath = path;
        }
        if (executableBinariesPath.empty()) {
          executableBinariesPath = path;
        }
      }),
      llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<std::string>(
      "iree-hal-dump-executable-sources-to", executableSourcesPath,
      llvm::cl::desc("Path to write individual hal.executable input "
                     "source listings into (- for stdout)."),
      llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<std::string>(
      "iree-hal-dump-executable-configurations-to",
      executableConfigurationsPath,
      llvm::cl::desc("Path to write individual hal.executable input source "
                     "listings into, after translation strategy selection and "
                     "before starting translation (- for stdout)."),
      llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<std::string>(
      "iree-hal-dump-executable-benchmarks-to", executableBenchmarksPath,
      llvm::cl::desc("Path to write standalone hal.executable benchmarks into "
                     "(- for stdout)."),
      llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<std::string>("iree-hal-dump-executable-intermediates-to",
                          executableIntermediatesPath,
                          llvm::cl::desc("Path to write translated executable "
                                         "intermediates (.bc, .o, etc) into."),
                          llvm::cl::cat(halTargetOptionsCategory));

  binder.opt<std::string>(
      "iree-hal-dump-executable-binaries-to", executableBinariesPath,
      llvm::cl::desc(
          "Path to write translated and serialized executable binaries into."),
      llvm::cl::cat(halTargetOptionsCategory));
}

StringRef stripTargetDeviceQuotes(StringRef value) {
  value = value.trim();
  StringRef unquoted = value;
  if (unquoted.consume_front("\"") && unquoted.consume_back("\"")) {
    return unquoted.trim();
  }
  return value;
}

StringRef consumeTargetDeviceName(StringRef &value) {
  value = value.trim();
  const size_t splitIdx = value.find('=');
  if (splitIdx == std::string::npos) {
    return "";
  }
  for (size_t i = 0; i < splitIdx; ++i) {
    const char c = value[i];
    if (!llvm::isAlnum(c) && c != '_') {
      return "";
    }
  }
  const StringRef name = value.substr(0, splitIdx);
  value = value.substr(splitIdx + 1).trim();
  return name.trim();
}

std::string getTargetDeviceOrdinalName(int64_t ordinal) {
  return "__device_" + std::to_string(ordinal);
}

LogicalResult
forEachTargetDevice(Operation *op, Attribute targetsAttr,
                    function_ref<LogicalResult(StringAttr, Attribute)> fn) {
  if (auto dictAttr = dyn_cast<DictionaryAttr>(targetsAttr)) {
    for (NamedAttribute entry : dictAttr) {
      if (failed(fn(entry.getName(), entry.getValue()))) {
        return failure();
      }
    }
    return success();
  }
  if (auto arrayAttr = dyn_cast<ArrayAttr>(targetsAttr)) {
    for (auto [i, entry] : llvm::enumerate(arrayAttr)) {
      if (failed(fn(
              StringAttr::get(op->getContext(), getTargetDeviceOrdinalName(i)),
              entry))) {
        return failure();
      }
    }
    return success();
  }
  return op->emitError()
         << "unexpected `hal.device.targets` attribute; must be a dictionary "
            "of named devices or an array of devices to use by ordinal";
}

} // namespace mlir::iree_compiler::IREE::HAL
