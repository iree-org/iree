// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_TARGETREGISTRY_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_TARGETREGISTRY_H_

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

// Returns the attributes a specialization sees after placement is consumed.
// Does not modify the operation or resolve/validate its placement request.
DictionaryAttr
getCompositeSpecializationAttributes(mlir::stablehlo::CompositeOp op);

// Handlers receive the original operation with all its operands and regions.
// Check applicability before changing IR, including helper symbols and
// attributes. Success must replace the matched operation. Failure must leave
// the IR unchanged for later handlers or decomposition.
//
// Make all IR changes through the supplied rewriter so the rewrite driver and
// provenance listener can observe them.
// Captured handler state must support concurrent calls from pass clones.
class TargetRegistry {
public:
  enum class AliasSupport { None, Buffer, Tensor };

  using CustomCallHandler = std::function<LogicalResult(
      mlir::stablehlo::CustomCallOp, PatternRewriter &)>;
  using CompositeHandler = std::function<LogicalResult(
      mlir::stablehlo::CompositeOp, PatternRewriter &)>;
  using DialectRegistration = std::function<void(DialectRegistry &)>;

  // Duplicate keys fail without replacing the existing handler.
  // Handlers must check and preserve the side effects and asynchronous
  // completion of calls they accept, even when the target name matches.
  // Register calls that use tokens with addSynchronousTokenCustomCall.
  // These calls also require whole-module preflight before rewriting.
  //
  // Alias support is a separate opt-in: it requires preserving storage identity
  // as well as any side effects.
  // Buffer opt-in requires handlers to preserve physical storage identity for
  // aliases between matching memref leaves, normally by returning the aliased
  // operand. Tensor opt-in accepts aliases between equal ranked tensor leaves;
  // copy-on-write preparation may give the target private storage, but the
  // target must preserve the identity and range of that prepared storage.
  // Other handlers decline aliases.
  LogicalResult addCustomCall(StringRef name, CustomCallHandler handler,
                              DialectRegistration registerDialects = {},
                              AliasSupport aliases = AliasSupport::None);
  // Registers an effectful custom call whose handler emits an ordinary
  // synchronous function call. Token-bearing calls may forward direct token
  // slots only within the preflighted closed graph.
  LogicalResult
  addSynchronousTokenCustomCall(StringRef name, CustomCallHandler handler,
                                DialectRegistration registerDialects = {},
                                AliasSupport aliases = AliasSupport::None);
  // Adds a narrowly defined pure tensor alias target implemented by a
  // streamable native import. Tensor tuple leaves are flattened in depth-first
  // order; aliased results are tied to their corresponding input leaves.
  // Private tensor-tuple helper boundaries are normalized before rewrites.
  // Aliased results must retain the input leaf's runtime dimensions.
  // Untied results must have static shapes so their dimensions need no ABI
  // metadata.
  LogicalResult addPureStreamableCustomCall(StringRef name, StringRef callee);
  // Registers a handler for this exact composite name and semantic version.
  // Unregistered versions remain available for decomposition. A custom call's
  // api_version identifies its calling interface; custom-call handlers must
  // check which interfaces they support.
  LogicalResult addComposite(StringRef name, int32_t version,
                             CompositeHandler handler,
                             DialectRegistration registerDialects = {});

  const CustomCallHandler *lookupCustomCall(StringRef name) const;
  const CompositeHandler *lookupComposite(StringRef name,
                                          int32_t version) const;
  ArrayRef<std::string> getPureStreamableCustomCallNames() const {
    return pureStreamableCustomCallNames;
  }
  ArrayRef<std::string> getCustomCallNames() const { return customCallNames; }
  ArrayRef<std::string> getTensorAliasCustomCallNames() const {
    return tensorAliasCustomCallNames;
  }
  ArrayRef<std::string> getBufferAliasCustomCallNames() const {
    return bufferAliasCustomCallNames;
  }
  ArrayRef<std::string> getSynchronousTokenCustomCallNames() const {
    return synchronousTokenCustomCallNames;
  }
  bool isSynchronousTokenCustomCall(StringRef name) const;
  void registerDependentDialects(DialectRegistry &dialects) const;

private:
  template <typename Handler>
  struct Entry {
    Handler handler;
    DialectRegistration registerDialects;
  };
  llvm::StringMap<Entry<CustomCallHandler>> customCalls;
  // Versions of each composite name.
  llvm::StringMap<std::map<int32_t, Entry<CompositeHandler>>> composites;
  std::vector<std::string> pureStreamableCustomCallNames;
  std::vector<std::string> tensorAliasCustomCallNames;
  std::vector<std::string> bufferAliasCustomCallNames;
  std::vector<std::string> customCallNames;
  std::vector<std::string> synchronousTokenCustomCallNames;
};

// Patterns copy the registry, so later registrations do not affect them.
// They leave composites carrying `iree.affinity` unchanged; the module pass
// handles their placement.
//
// If a handler declines a composite, it remains available for later handlers.
// The standard input conversion pipeline decomposes any remaining composites.
// To retain one, the pipeline must exclude it from decomposition and provide a
// downstream consumer.
void populateTargetRewritePatterns(RewritePatternSet &patterns,
                                   const TargetRegistry &registry);
// Copies the registry into the pass, so later registrations do not affect it.
// The pass cannot be parsed directly from text. Use a named pipeline that
// constructs the registry to make it available in a textual pipeline.
std::unique_ptr<Pass> createRewriteRegisteredCustomCallsAndCompositesPass(
    const TargetRegistry &registry);

// Wraps a built-in target's handler so that a call passing a future, or
// carrying result_tilings, declines before the handler runs: no built-in
// target accepts either.
TargetRegistry::CustomCallHandler
withBuiltinCustomCallProfile(StringRef target,
                             TargetRegistry::CustomCallHandler handler);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_TARGETREGISTRY_H_
