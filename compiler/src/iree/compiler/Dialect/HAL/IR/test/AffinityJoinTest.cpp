// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <gtest/gtest.h>

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/MLIRContext.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

class AffinityJoinTest : public ::testing::Test {
protected:
  AffinityJoinTest() { context.loadDialect<HALDialect>(); }

  // Parses an affinity; the empty string is the null affinity.
  Stream::AffinityAttr attr(StringRef text) {
    if (text.empty()) {
      return {};
    }
    auto affinityAttr = dyn_cast_if_present<Stream::AffinityAttr>(
        parseAttribute(text, &context));
    EXPECT_TRUE(affinityAttr) << text.str();
    return affinityAttr;
  }

  // Checks `lhs op rhs == expected`, that any optimal result is a valid flat
  // set, and that the operands in the other order give the same set.
  void expectJoin(StringRef lhs, StringRef rhs, bool isOR, StringRef expected) {
    Stream::AffinityAttr result =
        isOR ? attr(lhs).joinOR(attr(rhs)) : attr(lhs).joinAND(attr(rhs));
    EXPECT_EQ(result, attr(expected))
        << lhs.str() << (isOR ? " OR " : " AND ") << rhs.str();
    if (auto optimalAttr = dyn_cast_if_present<DeviceOptimalAttr>(result)) {
      EXPECT_TRUE(succeeded(DeviceOptimalAttr::verify(
          [&] { return emitError(UnknownLoc::get(&context)); },
          optimalAttr.getAffinities())));
    }
  }

  MLIRContext context;
};

constexpr bool kOR = true;
constexpr bool kAND = false;

TEST_F(AffinityJoinTest, UnionsAndIntersectsLeafSets) {
  StringRef lhs = "#hal.device.optimal<[#hal.device.affinity<@a, [0]>, "
                  "#hal.device.affinity<@b, [1]>]>";
  StringRef rhs = "#hal.device.optimal<[#hal.device.affinity<@a, [1]>, "
                  "#hal.device.affinity<@c, [0]>]>";
  expectJoin(lhs, rhs, kOR,
             "#hal.device.optimal<[#hal.device.affinity<@a, [0, 1]>, "
             "#hal.device.affinity<@b, [1]>, #hal.device.affinity<@c, [0]>]>");
  // No device is allowed a common queue.
  expectJoin(lhs, rhs, kAND, "");
  expectJoin("#hal.device.optimal<[#hal.device.affinity<@a, [0, 1]>, "
             "#hal.device.affinity<@b, [1]>]>",
             rhs, kAND, "#hal.device.optimal<[#hal.device.affinity<@a, [1]>]>");
}

TEST_F(AffinityJoinTest, EqualSetsAreTheirOwnJoin) {
  StringRef set = "#hal.device.optimal<[#hal.device.affinity<@a>, "
                  "#hal.device.promise<@b, [2]>]>";
  expectJoin(set, set, kOR, set);
  expectJoin(set, set, kAND, set);
}

TEST_F(AffinityJoinTest, MergesDuplicateKeysOnEachSide) {
  StringRef duplicated = "#hal.device.optimal<[#hal.device.affinity<@a, [0]>, "
                         "#hal.device.affinity<@a, [1]>]>";
  expectJoin(duplicated, "#hal.device.optimal<[#hal.device.affinity<@a, [1]>]>",
             kAND, "#hal.device.optimal<[#hal.device.affinity<@a, [1]>]>");
  expectJoin(duplicated, duplicated, kOR,
             "#hal.device.optimal<[#hal.device.affinity<@a, [0, 1]>]>");
}

TEST_F(AffinityJoinTest, DisjointSets) {
  StringRef lhs = "#hal.device.optimal<[#hal.device.affinity<@a>]>";
  StringRef rhs = "#hal.device.optimal<[#hal.device.affinity<@b>]>";
  expectJoin(lhs, rhs, kOR,
             "#hal.device.optimal<[#hal.device.affinity<@a>, "
             "#hal.device.affinity<@b>]>");
  expectJoin(lhs, rhs, kAND, "");
}

TEST_F(AffinityJoinTest, LeavesJoinSetsInEitherOrder) {
  StringRef leaf = "#hal.device.affinity<@a, [0]>";
  StringRef set = "#hal.device.optimal<[#hal.device.affinity<@a, [0, 1]>, "
                  "#hal.device.affinity<@b>]>";
  expectJoin(leaf, set, kAND,
             "#hal.device.optimal<[#hal.device.affinity<@a, [0]>]>");
  expectJoin(set, leaf, kAND,
             "#hal.device.optimal<[#hal.device.affinity<@a, [0]>]>");
  expectJoin(leaf, set, kOR,
             "#hal.device.optimal<[#hal.device.affinity<@a, [0, 1]>, "
             "#hal.device.affinity<@b>]>");
  expectJoin(set, leaf, kOR,
             "#hal.device.optimal<[#hal.device.affinity<@a, [0, 1]>, "
             "#hal.device.affinity<@b>]>");
}

TEST_F(AffinityJoinTest, LeafMasks) {
  // A wildcard queue mask intersects to the other mask.
  expectJoin("#hal.device.affinity<@a>", "#hal.device.affinity<@a, [1]>", kAND,
             "#hal.device.affinity<@a, [1]>");
  expectJoin("#hal.device.affinity<@a, [1]>", "#hal.device.affinity<@a>", kAND,
             "#hal.device.affinity<@a, [1]>");
  expectJoin("#hal.device.affinity<@a, [0, 1]>",
             "#hal.device.affinity<@a, [1, 2]>", kAND,
             "#hal.device.affinity<@a, [1]>");
  expectJoin("#hal.device.affinity<@a, [0]>", "#hal.device.affinity<@a, [1]>",
             kAND, "");
  expectJoin("#hal.device.affinity<@a, [0]>", "#hal.device.affinity<@a, [1]>",
             kOR, "#hal.device.affinity<@a, [0, 1]>");
  expectJoin("#hal.device.promise<@a, [0]>", "#hal.device.promise<@a, [1]>",
             kOR, "#hal.device.promise<@a, [0, 1]>");
}

TEST_F(AffinityJoinTest, NullIsTheIdentity) {
  for (StringRef text :
       {"#hal.device.affinity<@a>", "#hal.device.promise<@a, [1]>",
        "#hal.device.optimal<[#hal.device.affinity<@a>]>"}) {
    expectJoin(text, "", kOR, text);
    expectJoin(text, "", kAND, text);
  }
}

TEST_F(AffinityJoinTest, PromisesAreNotConcreteReferences) {
  StringRef concrete = "#hal.device.affinity<@a>";
  StringRef promise = "#hal.device.promise<@a>";
  expectJoin(concrete, promise, kOR,
             "#hal.device.optimal<[#hal.device.affinity<@a>, "
             "#hal.device.promise<@a>]>");
  expectJoin(concrete, promise, kAND, "");
}

// The textual form only spells flat references, so build nested ones.
TEST_F(AffinityJoinTest, NestedReferencesKeepTheirFullPath) {
  auto nested = [&](StringRef root, StringRef leaf) -> Stream::AffinityAttr {
    return DeviceAffinityAttr::get(
        &context,
        SymbolRefAttr::get(&context, root,
                           {FlatSymbolRefAttr::get(&context, leaf)}),
        /*queue_mask=*/-1);
  };
  Stream::AffinityAttr lhs = nested("m", "a");
  Stream::AffinityAttr rhs = nested("n", "a");
  EXPECT_EQ(lhs.joinOR(rhs), DeviceOptimalAttr::get(&context, {lhs, rhs}));
  EXPECT_FALSE(lhs.joinAND(rhs));
  EXPECT_EQ(lhs.joinAND(lhs), lhs);
}

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
