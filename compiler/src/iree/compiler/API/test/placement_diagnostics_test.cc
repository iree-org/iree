// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Checks that composite placement diagnostics reach embedding API clients
// without opting into optimization remarks.

#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "iree/compiler/embedding_api.h"

namespace {

using Diagnostics =
    std::vector<std::pair<iree_compiler_diagnostic_severity_t, std::string>>;

// One composite placed on @dsp, which the configuration does not declare.
static std::string makeSource(const char *moduleAttributes) {
  return std::string("module attributes {") + moduleAttributes + R"mlir(} {
  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.composite "test.negate" %arg0 {
      composite_attributes = {iree.affinity = #hal.device.promise<@dsp>},
      decomposition = @negate, version = 1 : i32
    } : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
  func.func private @negate(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.negate %arg0 : tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
})mlir";
}

class PlacementDiagnosticsAPITest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { ireeCompilerGlobalInitialize(); }
  static void TearDownTestSuite() { ireeCompilerGlobalShutdown(); }

  void SetUp() override {
    session = ireeCompilerSessionCreate();
    const char *flags[] = {
        "--iree-input-type=stablehlo",
        "--iree-hal-target-device=cpu=local[0]",
        "--iree-hal-local-target-device-backends=llvm-cpu",
    };
    iree_compiler_error_t *error =
        ireeCompilerSessionSetFlags(session, std::size(flags), flags);
    ASSERT_EQ(error, nullptr) << ireeCompilerErrorGetMessage(error);
  }
  void TearDown() override { ireeCompilerSessionDestroy(session); }

  // Compiles `source` to the input phase, returning whether it succeeded.
  bool compile(const std::string &source) {
    iree_compiler_invocation_t *invocation =
        ireeCompilerInvocationCreate(session);
    ireeCompilerInvocationEnableCallbackDiagnostics(
        invocation, /*flags=*/0,
        [](enum iree_compiler_diagnostic_severity_t severity,
           const char *message, size_t messageSize, void *userData) {
          static_cast<Diagnostics *>(userData)->push_back(
              {severity, std::string(message, messageSize)});
        },
        &diagnostics);
    iree_compiler_source_t *buffer = nullptr;
    iree_compiler_error_t *error = ireeCompilerSourceWrapBuffer(
        session, "placement.mlir", source.c_str(), source.size() + 1,
        /*isNullTerminated=*/true, &buffer);
    EXPECT_EQ(error, nullptr);
    bool succeeded = ireeCompilerInvocationParseSource(invocation, buffer);
    ireeCompilerInvocationSetCompileToPhase(invocation, "input");
    succeeded = succeeded && ireeCompilerInvocationPipeline(
                                 invocation, IREE_COMPILER_PIPELINE_STD);
    ireeCompilerSourceDestroy(buffer);
    ireeCompilerInvocationDestroy(invocation);
    return succeeded;
  }

  std::vector<std::string> of(iree_compiler_diagnostic_severity_t severity) {
    std::vector<std::string> result;
    for (auto &[kind, message] : diagnostics) {
      if (kind == severity) {
        result.push_back(message);
      }
    }
    return result;
  }

  iree_compiler_session_t *session = nullptr;
  Diagnostics diagnostics;
};

TEST_F(PlacementDiagnosticsAPITest, FallbackRemarkReachesTheCallback) {
  ASSERT_TRUE(compile(makeSource("")));
  std::vector<std::string> remarks =
      of(IREE_COMPILER_DIAGNOSTIC_SEVERITY_REMARK);
  ASSERT_EQ(remarks.size(), 1u);
  EXPECT_NE(remarks[0].find("'test.negate' version 1"), std::string::npos);
  EXPECT_NE(remarks[0].find("missing #hal.device.promise<@dsp>"),
            std::string::npos);
  EXPECT_TRUE(of(IREE_COMPILER_DIAGNOSTIC_SEVERITY_ERROR).empty());
}

TEST_F(PlacementDiagnosticsAPITest, StrictErrorReachesTheCallback) {
  EXPECT_FALSE(
      compile(makeSource(R"(iree.stablehlo.placement_policy = "strict")")));
  std::vector<std::string> errors = of(IREE_COMPILER_DIAGNOSTIC_SEVERITY_ERROR);
  ASSERT_FALSE(errors.empty());
  EXPECT_NE(errors[0].find("strict"), std::string::npos);
  EXPECT_TRUE(of(IREE_COMPILER_DIAGNOSTIC_SEVERITY_REMARK).empty());
}

} // namespace
