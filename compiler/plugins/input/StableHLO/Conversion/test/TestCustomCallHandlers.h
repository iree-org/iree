// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Test-only custom-call handlers shared by TargetPipelineTest and the
// stablehlo_native_alias_test plugin.

#ifndef IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_TEST_TESTCUSTOMCALLHANDLERS_H_
#define IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_TEST_TESTCUSTOMCALLHANDLERS_H_

#include <string>

#include "llvm/ADT/ArrayRef.h"

#include "compiler/plugins/input/StableHLO/Conversion/TargetRegistry.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo::test {

// Lowers `(tensor<i32>) -> ()` or `(tensor<i32>) -> tensor<i32>` to a call of
// `callee`; a nonempty `abiModel` sets `iree.abi.model` on a created import.
TargetRegistry::CustomCallHandler
makeEffectfulScalarHandler(std::string callee, bool returnsValue,
                           StringRef abiModel = {});

// tuple<readonly, tuple<token, payload, tuple<>>> with alias path [1, 1].
struct NestedTokenAlias {
  TupleType packedType;
  TupleType innerType;
  RankedTensorType readonlyType;
  RankedTensorType payloadType;
};

FailureOr<NestedTokenAlias>
matchNestedTokenAlias(mlir::stablehlo::CustomCallOp op,
                      PatternRewriter &rewriter);

// Ensures a matching private coarse-fence import. Each result has one entry in
// tiedOperands: -1 for an untied result or the index of an equal-typed operand.
// Rejects conflicting declarations and invalid ties without changing the IR.
FailureOr<func::FuncOp> ensureCoarseFenceImport(
    mlir::stablehlo::CustomCallOp op, PatternRewriter &rewriter, StringRef name,
    FunctionType type, ArrayRef<int64_t> tiedOperands, bool awaitCompletion);

// Calls coarse-fence `callee` on a tensor<1x4xi32> [1, 1] payload and ties
// its result.
TargetRegistry::CustomCallHandler
makeNestedNativeAliasHandler(std::string callee);

} // namespace mlir::iree_compiler::stablehlo::test

#endif // IREE_COMPILER_PLUGINS_INPUT_STABLEHLO_CONVERSION_TEST_TESTCUSTOMCALLHANDLERS_H_
