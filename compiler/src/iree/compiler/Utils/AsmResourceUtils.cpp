// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Utils/AsmResourceUtils.h"

#include <cctype>
#include <optional>
#include <string>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpImplementation.h"

namespace mlir::iree_compiler {

namespace {

class ResourceTextBuilder : public AsmResourceBuilder {
public:
  using ValueFn = llvm::function_ref<void(llvm::raw_ostream &)>;
  using PrintFn = llvm::function_ref<void(StringRef, ValueFn)>;

  explicit ResourceTextBuilder(PrintFn printFn) : printFn(printFn) {}

  void buildBool(StringRef key, bool data) override {
    printFn(key,
            [&](llvm::raw_ostream &os) { os << (data ? "true" : "false"); });
  }

  void buildString(StringRef key, StringRef data) override {
    printFn(key, [&](llvm::raw_ostream &os) {
      os << "\"";
      llvm::printEscapedString(data, os);
      os << "\"";
    });
  }

  void buildBlob(StringRef key, ArrayRef<char> data,
                 uint32_t dataAlignment) override {
    printFn(key, [&](llvm::raw_ostream &os) {
      llvm::support::ulittle32_t dataAlignmentLE(dataAlignment);
      os << "\"0x"
         << llvm::toHex(StringRef(reinterpret_cast<char *>(&dataAlignmentLE),
                                  sizeof(dataAlignment)))
         << llvm::toHex(StringRef(data.data(), data.size())) << "\"";
    });
  }

private:
  PrintFn printFn;
};

bool isBareResourceKey(StringRef key) {
  if (key.empty() || (!std::isalpha(static_cast<unsigned char>(key.front())) &&
                      key.front() != '_')) {
    return false;
  }
  return llvm::all_of(key.drop_front(), [](unsigned char c) {
    return std::isalnum(c) || c == '_' || c == '$' || c == '.';
  });
}

void printResourceKey(StringRef key, llvm::raw_ostream &os) {
  if (isBareResourceKey(key)) {
    os << key;
    return;
  }
  os << "\"";
  llvm::printEscapedString(key, os);
  os << "\"";
}

} // namespace

void appendReferencedDialectResources(Operation *op, AsmState &state,
                                      llvm::raw_ostream &os) {
  // Operation::print already wrote the file metadata, resources included, when
  // it took the top-level path: a parentless op without local scope, or any op
  // with alwaysUseAliases (--mlir-print-always-use-aliases).
  const OpPrintingFlags &flags = state.getPrinterFlags();
  if (flags.shouldAlwaysUseAliases() ||
      (!op->getBlock() && !flags.shouldUseLocalScope())) {
    return;
  }

  auto &dialectResources = state.getDialectResources();
  if (dialectResources.empty()) {
    return;
  }

  llvm::SmallVector<Dialect *> dialects;
  for (auto &it : dialectResources) {
    if (!it.second.empty()) {
      dialects.push_back(it.first);
    }
  }
  if (dialects.empty()) {
    return;
  }
  llvm::sort(dialects, [](Dialect *lhs, Dialect *rhs) {
    return lhs->getNamespace() < rhs->getNamespace();
  });

  bool hadResource = false;
  bool needDialectComma = false;
  for (Dialect *dialect : dialects) {
    const auto *interface = dyn_cast<OpAsmDialectInterface>(dialect);
    if (!interface) {
      llvm::report_fatal_error(
          "referenced dialect resource has no assembly printer");
    }

    bool hadEntry = false;
    bool needEntryComma = false;
    std::string bodyStorage;
    llvm::raw_string_ostream bodyStream(bodyStorage);
    auto printEntry = [&](StringRef key, ResourceTextBuilder::ValueFn valueFn) {
      std::string resourceString;
      bool useCachedValue = false;
      if (std::optional<uint64_t> characterLimit =
              state.getPrinterFlags().getLargeResourceStringLimit()) {
        if (characterLimit.value() == 0) {
          return;
        }

        llvm::raw_string_ostream resourceStream(resourceString);
        valueFn(resourceStream);
        if (resourceString.size() > characterLimit.value()) {
          return;
        }
        useCachedValue = true;
      }

      if (needEntryComma) {
        bodyStream << "," << "\n";
      }
      bodyStream << "      ";
      printResourceKey(key, bodyStream);
      bodyStream << ": ";
      if (useCachedValue) {
        bodyStream << resourceString;
      } else {
        valueFn(bodyStream);
      }
      hadEntry = true;
      needEntryComma = true;
    };

    ResourceTextBuilder builder(printEntry);
    interface->buildResources(op, dialectResources[dialect], builder);
    if (!hadEntry) {
      continue;
    }

    if (!std::exchange(hadResource, true)) {
      os << "\n{-#\n  dialect_resources: {\n";
    }
    if (needDialectComma) {
      os << "," << "\n";
    }
    os << "    ";
    printResourceKey(dialect->getNamespace(), os);
    os << ": {\n";
    os << bodyStream.str();
    os << "\n    }";
    needDialectComma = true;
  }

  if (hadResource) {
    os << "\n  }\n#-}\n";
  }
}

} // namespace mlir::iree_compiler
