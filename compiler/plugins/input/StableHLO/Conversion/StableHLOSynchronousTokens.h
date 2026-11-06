// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOSYNCHRONOUSTOKENS_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOSYNCHRONOUSTOKENS_H_

#include <optional>
#include <string>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

// Returns whether any operation, function signature, or block argument in the
// module contains a StableHLO token type, including nested types.
bool hasStableHLOTokenTypes(ModuleOp module);

// Returns whether an operation's types, attributes, or properties contain a
// StableHLO token type, including nested types.
bool hasStableHLOTokenTypes(Operation *op);

// Validates output alias paths against the registered tensor and buffer
// policies. Both the registry guard and token-graph preflight use this check.
bool hasCompatibleCustomCallAliases(mlir::stablehlo::CustomCallOp op,
                                    bool allowTensorAliases,
                                    bool allowBufferAliases);

// Returns why `op`'s output aliases fall outside the allowed profiles, or
// nullopt when every alias is supported.
std::optional<std::string>
getUnsupportedAliasReason(mlir::stablehlo::CustomCallOp op,
                          bool allowTensorAliases, bool allowBufferAliases);

// Records the original token argument indices of a public defined function as
// a DenseI64ArrayAttr. Input conversion awaits only these arguments on entry.
inline constexpr llvm::StringLiteral kAwaitTokenArgumentsAttr =
    "iree.stablehlo.await_token_arguments";

// Moves the body of each public function with direct token slots that reaches
// a synchronous target into a private function without token slots. The public
// function keeps its signature, awaits its token arguments on entry, and
// returns already-reached tokens, as every synchronous effect has completed.
// In the ABI a token is a !hal.fence, and a null fence counts as reached.
LogicalResult
outlinePublicTokenEntries(ModuleOp module,
                          ArrayRef<std::string> synchronousTargets);

// Returns whether `op` is an infeed, an outfeed, or a host-transfer send or
// recv. These lower to the asynchronous `stablehlo_io` imports.
bool isStableHLOHostStreamingOp(Operation *op);
bool hasStableHLOHostStreamingOps(ModuleOp module);

// Checks the synchronous token closure without mutating IR or invoking
// handlers. Clears both outputs, then selects registered token calls and the
// direct-call closure whose token slots need projection. Token signatures
// require private or nested defined functions with direct call users. Token
// carriers may be tuples; token operations may also occur in supported
// single-block StableHLO if/case/while regions. Token-bearing recursion and
// unsupported metadata fail. |transferFunctions| is the subset of |selected|
// containing host transfers. These functions keep their tokens, and synchronous
// calls wait on consumed transfer tokens. They cannot have token signatures or
// token-bearing direct calls, which would otherwise lose ordering during
// synchronous projection.
LogicalResult preflightSynchronousTokenGraph(
    ModuleOp module, ArrayRef<std::string> registeredTargets,
    ArrayRef<std::string> synchronousTargets,
    ArrayRef<std::string> tensorAliasTargets,
    ArrayRef<std::string> bufferAliasTargets,
    llvm::SmallDenseSet<Operation *> &selected,
    llvm::SmallDenseSet<Operation *> &transferFunctions);

// Marks a token argument of a coarse-fences import that joins, as a fence, the
// wait fence the import is called with.
inline constexpr llvm::StringLiteral kWaitArgumentAttr = "iree.abi.wait";

// Returns whether |callee| is a coarse-fences import.
bool isCoarseFenceImport(Operation *callee);

// Appends a token argument marked kWaitArgumentAttr to the callee of each of
// |waitingCalls|, whose last operand is that token. Other calls to the callee
// pass a reached token.
LogicalResult carrySynchronousCallWaits(ModuleOp module,
                                        ArrayRef<Operation *> waitingCalls);

// Projects token-only function parameters/results and call slots to no values
// in the preflighted synchronous call closure.
LogicalResult normalizeSynchronousTokenFunctions(
    ModuleOp module, const llvm::SmallDenseSet<Operation *> &selected);

// Erases only dead StableHLO token producer operations after all registered
// calls have been rewritten. Fails if any token remains live.
LogicalResult
eraseDeadStableHLOTokenOps(ModuleOp module,
                           const llvm::SmallDenseSet<Operation *> &selected);

} // namespace mlir::iree_compiler::stablehlo

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_STABLEHLOSYNCHRONOUSTOKENS_H_
