// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "compiler/plugins/input/StableHLO/Conversion/CompositePlacement.h"

#include <gtest/gtest.h>

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"

namespace mlir::iree_compiler::stablehlo {
namespace {

class CompositePlacementTest : public ::testing::Test {
protected:
  CompositePlacementTest() {
    context.loadDialect<func::FuncDialect, IREE::HAL::HALDialect,
                        IREE::Util::UtilDialect,
                        mlir::stablehlo::StablehloDialect>();
  }

  // Wraps `attributes` as the composite_attributes of one composite and
  // returns the result of reading its placement, with any diagnostic.
  FailureOr<IREE::Stream::AffinityAttr> read(StringRef attributes) {
    std::string source = (R"mlir(
      func.func private @body(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
        return %arg0 : tensor<2x3xf32>
      }
      func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.composite "vendor.block" %arg0 {
          composite_attributes = {)mlir" +
                          attributes + R"mlir(},
          decomposition = @body, version = 1 : i32
        } : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %0 : tensor<2x3xf32>
      }
    )mlir")
                             .str();
    module = parseSourceString<ModuleOp>(source, &context);
    EXPECT_TRUE(module);
    mlir::stablehlo::CompositeOp composite;
    module->walk([&](mlir::stablehlo::CompositeOp op) { composite = op; });
    diagnostic.clear();
    ScopedDiagnosticHandler capture(&context, [&](Diagnostic &d) {
      diagnostic = d.str();
      return success();
    });
    return parseAndVerifyCompositeAffinity(composite);
  }

  IREE::Stream::AffinityAttr affinity(StringRef text) {
    return cast<IREE::Stream::AffinityAttr>(parseAttribute(text, &context));
  }

  // Resolves `affinityText` against the devices `moduleText` declares.
  FailureOr<CompositePlacementResolution> resolve(StringRef moduleText,
                                                  StringRef affinityText) {
    module = parseSourceString<ModuleOp>(moduleText, &context);
    EXPECT_TRUE(module);
    diagnostic.clear();
    ScopedDiagnosticHandler capture(&context, [&](Diagnostic &d) {
      diagnostic = d.str();
      return success();
    });
    SymbolTableCollection symbols;
    return resolveCompositePlacement(*module, affinity(affinityText), symbols);
  }

  // Returns whether `affinityText` resolves to itself, entirely present.
  bool available(StringRef moduleText, StringRef affinityText) {
    FailureOr<CompositePlacementResolution> resolution =
        resolve(moduleText, affinityText);
    return succeeded(resolution) &&
           resolution->affinity == affinity(affinityText) &&
           resolution->missing.empty();
  }

  // Returns whether `affinityText` resolves to no candidate at all.
  bool absent(StringRef moduleText, StringRef affinityText) {
    FailureOr<CompositePlacementResolution> resolution =
        resolve(moduleText, affinityText);
    return succeeded(resolution) && !resolution->affinity &&
           !resolution->missing.empty();
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  std::string diagnostic;
};

constexpr StringLiteral kGlobals = R"mlir(
  util.global private @cpu : !hal.device
  util.global private @npu : !hal.device
)mlir";

TEST_F(CompositePlacementTest, DeviceGlobalsAreAvailable) {
  EXPECT_TRUE(available(kGlobals, "#hal.device.affinity<@npu>"));
  EXPECT_TRUE(available(kGlobals, "#hal.device.promise<@npu>"));
  EXPECT_TRUE(absent(kGlobals, "#hal.device.promise<@dsp>"));
}

TEST_F(CompositePlacementTest, NamedTargetsAreAvailable) {
  StringRef targets = R"mlir(
    module attributes {hal.device.targets = {
        npu = #hal.device.alias<"local"> : !hal.device}} {}
  )mlir";
  EXPECT_TRUE(available(targets, "#hal.device.promise<@npu>"));
  EXPECT_TRUE(absent(targets, "#hal.device.promise<@cpu>"));
}

TEST_F(CompositePlacementTest, OrdinalTargetsAreAvailable) {
  StringRef targets = R"mlir(
    module attributes {hal.device.targets = [
        #hal.device.alias<"local"> : !hal.device,
        #hal.device.alias<"local"> : !hal.device]} {}
  )mlir";
  EXPECT_TRUE(available(targets, "#hal.device.affinity<@__device_1>"));
  EXPECT_TRUE(absent(targets, "#hal.device.affinity<@__device_2>"));
}

TEST_F(CompositePlacementTest, GlobalsAndTargetsBothCount) {
  StringRef mixed = R"mlir(
    module attributes {hal.device.targets = {
        npu = #hal.device.alias<"local"> : !hal.device}} {
      util.global private @cpu : !hal.device
    }
  )mlir";
  EXPECT_TRUE(available(mixed, "#hal.device.optimal<[#hal.device.affinity<"
                               "@cpu>, #hal.device.promise<@npu>]>"));
}

TEST_F(CompositePlacementTest, OptimalRetainsPresentMembers) {
  FailureOr<CompositePlacementResolution> resolution =
      resolve(kGlobals, "#hal.device.optimal<[#hal.device.affinity<@npu, "
                        "[1]>, #hal.device.promise<@dsp>, "
                        "#hal.device.affinity<@cpu>]>");
  ASSERT_TRUE(succeeded(resolution));
  EXPECT_EQ(resolution->affinity,
            affinity("#hal.device.optimal<[#hal.device.affinity<@npu, [1]>, "
                     "#hal.device.affinity<@cpu>]>"));
  ASSERT_EQ(resolution->missing.size(), 1u);
  EXPECT_EQ(resolution->missing.front(), affinity("#hal.device.promise<@dsp>"));
}

TEST_F(CompositePlacementTest, OptimalKeepsASingletonSet) {
  FailureOr<CompositePlacementResolution> resolution =
      resolve(kGlobals, "#hal.device.optimal<[#hal.device.promise<@dsp>, "
                        "#hal.device.affinity<@npu, [0]>]>");
  ASSERT_TRUE(succeeded(resolution));
  EXPECT_EQ(resolution->affinity,
            affinity("#hal.device.optimal<[#hal.device.affinity<@npu, "
                     "[0]>]>"));
}

TEST_F(CompositePlacementTest, OptimalWithNoMemberPresentIsAbsent) {
  FailureOr<CompositePlacementResolution> resolution =
      resolve(kGlobals, "#hal.device.optimal<[#hal.device.promise<@dsp>, "
                        "#hal.device.promise<@gpu>]>");
  ASSERT_TRUE(succeeded(resolution));
  EXPECT_FALSE(resolution->affinity);
  ASSERT_EQ(resolution->missing.size(), 2u);
  EXPECT_EQ(resolution->missing[0], affinity("#hal.device.promise<@dsp>"));
  EXPECT_EQ(resolution->missing[1], affinity("#hal.device.promise<@gpu>"));
}

TEST_F(CompositePlacementTest, OtherMembersDoNotHideAnInvalidOne) {
  std::string withScalar =
      (kGlobals + Twine("util.global private @scalar : i32\n")).str();
  EXPECT_TRUE(failed(resolve(withScalar,
                             "#hal.device.optimal<[#hal.device.promise<@dsp>, "
                             "#hal.device.affinity<@scalar>]>")));
  EXPECT_NE(diagnostic.find("not a !hal.device global"), std::string::npos);
  EXPECT_TRUE(failed(resolve(withScalar,
                             "#hal.device.optimal<[#hal.device.affinity<@npu>, "
                             "#hal.device.affinity<@scalar>]>")));
}

TEST_F(CompositePlacementTest, NoDevicesMeansAbsent) {
  EXPECT_TRUE(absent("module {}", "#hal.device.promise<@npu>"));
}

TEST_F(CompositePlacementTest, DiagnosesNonDeviceSymbols) {
  EXPECT_TRUE(failed(
      resolve("util.global private @npu : i32", "#hal.device.affinity<@npu>")));
  EXPECT_NE(diagnostic.find("not a !hal.device global"), std::string::npos);
}

TEST_F(CompositePlacementTest, DiagnosesMalformedTargets) {
  EXPECT_TRUE(failed(
      resolve("module attributes {hal.device.targets = {npu = 3 : i32}} {}",
              "#hal.device.promise<@npu>")));
  EXPECT_NE(diagnostic.find("invalid device targets"), std::string::npos);
}

TEST_F(CompositePlacementTest, DiagnosesTargetsCollidingWithSymbols) {
  EXPECT_TRUE(failed(resolve(R"mlir(
    module attributes {hal.device.targets = {
        npu = #hal.device.alias<"local"> : !hal.device}} {
      func.func private @npu()
    }
  )mlir",
                             "#hal.device.promise<@npu>")));
  EXPECT_NE(diagnostic.find("collides"), std::string::npos);
}

TEST_F(CompositePlacementTest, AbsentStatesNoPlacement) {
  FailureOr<IREE::Stream::AffinityAttr> affinity = read("other = 1 : i32");
  ASSERT_TRUE(succeeded(affinity));
  EXPECT_FALSE(*affinity);
}

TEST_F(CompositePlacementTest, ReadsTheThreeDeviceAttributes) {
  FailureOr<IREE::Stream::AffinityAttr> affinity =
      read("iree.affinity = #hal.device.affinity<@cpu>");
  ASSERT_TRUE(succeeded(affinity));
  EXPECT_TRUE(isa<IREE::HAL::DeviceAffinityAttr>(*affinity));

  affinity = read("iree.affinity = #hal.device.promise<@npu>");
  ASSERT_TRUE(succeeded(affinity));
  EXPECT_TRUE(isa<IREE::HAL::DevicePromiseAttr>(*affinity));

  affinity = read("iree.affinity = #hal.device.optimal<[#hal.device.affinity<"
                  "@npu>, #hal.device.affinity<@gpu>]>");
  ASSERT_TRUE(succeeded(affinity));
  EXPECT_TRUE(isa<IREE::HAL::DeviceOptimalAttr>(*affinity));
}

TEST_F(CompositePlacementTest, ParsesTheTextOfADeviceAttribute) {
  FailureOr<IREE::Stream::AffinityAttr> affinity =
      read(R"(iree.affinity = "#hal.device.promise<@npu>")");
  ASSERT_TRUE(succeeded(affinity));
  auto promise = dyn_cast<IREE::HAL::DevicePromiseAttr>(*affinity);
  ASSERT_TRUE(promise);
  EXPECT_EQ(promise.getDevice().getValue(), "npu");
}

TEST_F(CompositePlacementTest, DiagnosesOtherValuesByName) {
  EXPECT_TRUE(failed(read("iree.affinity = 3 : i32")));
  EXPECT_NE(diagnostic.find("'iree.affinity'"), std::string::npos);
  EXPECT_NE(diagnostic.find("3 : i32"), std::string::npos);

  EXPECT_TRUE(failed(read(R"(iree.affinity = "npu")")));
  EXPECT_NE(diagnostic.find("'iree.affinity'"), std::string::npos);
  EXPECT_NE(diagnostic.find("\"npu\""), std::string::npos);
}

// A malformed placement string reports the parser's error and the entry,
// both through the handler the caller installed on the shared context.
TEST_F(CompositePlacementTest, MalformedTextKeepsTheParserDiagnostic) {
  module = parseSourceString<ModuleOp>(R"mlir(
    func.func private @body(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
      return %arg0 : tensor<2x3xf32>
    }
    func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
      %0 = stablehlo.composite "vendor.block" %arg0 {
        composite_attributes = {iree.affinity = "#hal.device.promise<"},
        decomposition = @body, version = 1 : i32
      } : (tensor<2x3xf32>) -> tensor<2x3xf32>
      return %0 : tensor<2x3xf32>
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  mlir::stablehlo::CompositeOp composite;
  module->walk([&](mlir::stablehlo::CompositeOp op) { composite = op; });
  std::vector<std::string> diagnostics;
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &d) {
    diagnostics.push_back(d.str());
    return success();
  });
  EXPECT_TRUE(failed(parseAndVerifyCompositeAffinity(composite)));
  ASSERT_EQ(diagnostics.size(), 2u);
  EXPECT_EQ(diagnostics[0].find("'iree.affinity'"), std::string::npos);
  EXPECT_NE(diagnostics[1].find("'iree.affinity'"), std::string::npos);
}

// The policy is read from the module the pass runs on; nested modules may not
// set one, and enclosing modules are not consulted.
TEST_F(CompositePlacementTest, PolicyStaysWithinTheAnchor) {
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      module @inner attributes {iree.stablehlo.placement_policy = "strict"} {}
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  auto inner = module->lookupSymbol<ModuleOp>("inner");
  ASSERT_TRUE(inner);
  ScopedDiagnosticHandler capture(&context, [&](Diagnostic &d) {
    diagnostic = d.str();
    return success();
  });
  FailureOr<PlacementPolicy> innerPolicy = parseAndVerifyPlacementPolicy(inner);
  ASSERT_TRUE(succeeded(innerPolicy));
  EXPECT_EQ(*innerPolicy, PlacementPolicy::Strict);
  diagnostic.clear();
  EXPECT_TRUE(failed(parseAndVerifyPlacementPolicy(*module)));
  EXPECT_NE(diagnostic.find("only accepted on the top-level module"),
            std::string::npos);
}

} // namespace
} // namespace mlir::iree_compiler::stablehlo
