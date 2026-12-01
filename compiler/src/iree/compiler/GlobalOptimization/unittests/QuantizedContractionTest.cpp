// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/GlobalOptimization/QuantizedContraction.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

namespace mlir::iree_compiler::GlobalOptimization::detail {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

/// Uses of %c for QuantizedContractionTest::parseMatmul that only convert it
/// to i32.
constexpr StringLiteral kConversion = R"mlir(
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          id = "convert", indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t : i32
        } -> tensor<4x4xi32>
        return %i : tensor<4x4xi32>
)mlir";

class QuantizedContractionTest : public ::testing::Test {
protected:
  QuantizedContractionTest() {
    context.loadDialect<IREE::LinalgExt::IREELinalgExtDialect,
                        arith::ArithDialect, func::FuncDialect,
                        linalg::LinalgDialect, tensor::TensorDialect>();
  }

  bool parse(StringRef source) {
    module = parseSourceString<ModuleOp>(source, &context);
    return module && succeeded(verify(*module));
  }

  linalg::GenericOp contraction(StringRef id = "test") {
    linalg::GenericOp result;
    module->walk([&](linalg::GenericOp op) {
      if (auto attr = op->getDiscardableAttrOfType<StringAttr>("id")) {
        if (attr.getValue() == id) {
          result = op;
        }
      }
    });
    EXPECT_TRUE(result) << "Missing contraction: " << id.str();
    return result;
  }

  AffineMap map(unsigned rank, ArrayRef<unsigned> dims) {
    SmallVector<AffineExpr> exprs;
    for (unsigned dim : dims) {
      exprs.push_back(getAffineDimExpr(dim, &context));
    }
    return AffineMap::get(rank, 0, exprs, &context);
  }

  /// Parses @test with the contraction %c = dequantize(A) * dequantize(B) of
  /// A: tensor<4xKxT> and B: tensor<Kx4xT> for the storage type T, with
  /// per-tensor zero points and the given scales, followed by `uses` of %c,
  /// which end the function with a return of `resultTypes`. %v is an extra f32
  /// argument for the uses.
  bool parseMatmul(StringRef lhsScale, StringRef rhsScale, StringRef uses,
                   StringRef resultTypes, int64_t k = 8,
                   StringRef storageType = "i8") {
    return parse(llvm::formatv(R"mlir(
      #identity = affine_map<(d0, d1) -> (d0, d1)>
      #identity1 = affine_map<(d0) -> (d0)>
      #transpose = affine_map<(d0, d1) -> (d1, d0)>
      #scalar = affine_map<(d0, d1) -> ()>
      #lhs = affine_map<(m, n, k) -> (m, k)>
      #rhs = affine_map<(m, n, k) -> (k, n)>
      #out = affine_map<(m, n, k) -> (m, n)>
      func.func @test(%aq: tensor<4x{0}x{5}>, %az: {5},
                      %bq: tensor<{0}x4x{5}>, %bz: {5}, %v: f32) -> ({3}) {{
        %as = arith.constant {1} : f32
        %bs = arith.constant {2} : f32
        %ainit = tensor.empty() : tensor<4x{0}xf32>
        %binit = tensor.empty() : tensor<{0}x4xf32>
        %a = iree_linalg_ext.dequantize_affine
            <indexing_maps = [#identity, #scalar, #scalar, #identity]>
            ins(%aq, %as, %az : tensor<4x{0}x{5}>, f32, {5})
            outs(%ainit : tensor<4x{0}xf32>) -> tensor<4x{0}xf32>
        %b = iree_linalg_ext.dequantize_affine
            <indexing_maps = [#identity, #scalar, #scalar, #identity]>
            ins(%bq, %bs, %bz : tensor<{0}x4x{5}>, f32, {5})
            outs(%binit : tensor<{0}x4xf32>) -> tensor<{0}x4xf32>
        %zero = arith.constant 0.0 : f32
        %cinit = tensor.empty() : tensor<4x4xf32>
        %init = linalg.fill ins(%zero : f32)
            outs(%cinit : tensor<4x4xf32>) -> tensor<4x4xf32>
        %c = linalg.generic {{
          id = "test", indexing_maps = [#lhs, #rhs, #out],
          iterator_types = ["parallel", "parallel", "reduction"]
        } ins(%a, %b : tensor<4x{0}xf32>, tensor<{0}x4xf32>)
            outs(%init : tensor<4x4xf32>) {{
        ^bb0(%l: f32, %r: f32, %acc: f32):
          %p = arith.mulf %l, %r : f32
          %sum = arith.addf %p, %acc : f32
          linalg.yield %sum : f32
        } -> tensor<4x4xf32>
        {4}
      }
    )mlir",
                               k, lhsScale, rhsScale, resultTypes, uses,
                               storageType)
                     .str());
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
};

TEST_F(QuantizedContractionTest, SymmetricMultiDimensionalReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(2, 3));
  EXPECT_THAT(detail->floatingReductionDims, IsEmpty());
  EXPECT_EQ(detail->reductionExtent, 32);
  EXPECT_EQ(detail->lhs.inputMap, map(4, {0, 2, 3}));
  EXPECT_EQ(detail->rhs.inputMap, map(4, {2, 3, 1}));
  EXPECT_EQ(detail->lhs.scaleMap, map(4, {}));
  EXPECT_EQ(detail->outputMap, map(4, {0, 1}));
  EXPECT_FALSE(detail->lhs.zeroPointMap);
  EXPECT_FALSE(detail->rhs.zeroPointMap);
  EXPECT_FALSE(detail->needsLhsSum());
  EXPECT_FALSE(detail->needsRhsSum());
}

TEST_F(QuantizedContractionTest, LhsZeroPointNeedsRhsSum) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %az: i8,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #scalar, #identity]>
          ins(%aq, %as, %az : tensor<2x4x8xi8>, f32, i8)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_EQ(detail->needsLhsSum(), false);
  EXPECT_EQ(detail->needsRhsSum(), true);
  EXPECT_EQ(detail->lhs.zeroPointMap, map(4, {}));
  EXPECT_EQ(detail->rhs.zeroPointMap, AffineMap());
}

TEST_F(QuantizedContractionTest, RhsZeroPointNeedsLhsSum) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %bz: i8,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #scalar, #identity]>
          ins(%bq, %bs, %bz : tensor<4x8x3xi8>, f32, i8)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_EQ(detail->needsLhsSum(), true);
  EXPECT_EQ(detail->needsRhsSum(), false);
  EXPECT_EQ(detail->lhs.zeroPointMap, AffineMap());
  EXPECT_EQ(detail->rhs.zeroPointMap, map(4, {}));
}

TEST_F(QuantizedContractionTest, BothZeroPointsNeedBothSums) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %az: i8,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %bz: i8,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #scalar, #identity]>
          ins(%aq, %as, %az : tensor<2x4x8xi8>, f32, i8)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #scalar, #identity]>
          ins(%bq, %bs, %bz : tensor<4x8x3xi8>, f32, i8)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_EQ(detail->needsLhsSum(), true);
  EXPECT_EQ(detail->needsRhsSum(), true);
  EXPECT_EQ(detail->lhs.zeroPointMap, map(4, {}));
  EXPECT_EQ(detail->rhs.zeroPointMap, map(4, {}));
}

TEST_F(QuantizedContractionTest, LhsScaleRetainsFloatingReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: tensor<4xf32>,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, affine_map<(d0, d1, d2) -> (d1)>, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, tensor<4xf32>)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(3));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
  EXPECT_EQ(detail->reductionExtent, 8);
}

TEST_F(QuantizedContractionTest, RhsScaleRetainsFloatingReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: tensor<4xf32>,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, affine_map<(d0, d1, d2) -> (d0)>, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, tensor<4xf32>)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(3));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
  EXPECT_EQ(detail->reductionExtent, 8);
}

TEST_F(QuantizedContractionTest, LhsZeroPointRetainsFloatingReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %az: tensor<4xi8>,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, affine_map<(d0, d1, d2) -> (d1)>, #identity]>
          ins(%aq, %as, %az : tensor<2x4x8xi8>, f32, tensor<4xi8>)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(3));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
  EXPECT_EQ(detail->reductionExtent, 8);
}

TEST_F(QuantizedContractionTest, RhsZeroPointRetainsFloatingReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %bz: tensor<4xi8>,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, affine_map<(d0, d1, d2) -> (d0)>, #identity]>
          ins(%bq, %bs, %bz : tensor<4x8x3xi8>, f32, tensor<4xi8>)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(3));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
  EXPECT_EQ(detail->reductionExtent, 8);
}

TEST_F(QuantizedContractionTest, RebasesTransposedDequantizationMaps) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<4x2x8xi8>,
        %as: tensor<4xf32>,
        %az: tensor<4x2xi8>,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>]>
          ins(%aq, %as, %az : tensor<4x2x8xi8>, tensor<4xf32>, tensor<4x2xi8>)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_EQ(detail->lhs.inputMap, map(4, {2, 0, 3}));
  EXPECT_EQ(detail->lhs.scaleMap, map(4, {2}));
  EXPECT_EQ(detail->lhs.zeroPointMap, map(4, {2, 0}));
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(3));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
}

TEST_F(QuantizedContractionTest, RequiresAnIntegerReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: tensor<4x8xf32>,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, affine_map<(d0, d1, d2) -> (d1, d2)>, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, tensor<4x8xf32>)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  EXPECT_TRUE(failed(getQuantizedContraction(contraction())));
}

TEST_F(QuantizedContractionTest, RejectsDynamicIntegerReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x?x8xf32>
    !b = tensor<?x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x?x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<?x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x?x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<?x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  EXPECT_TRUE(failed(getQuantizedContraction(contraction())));
}

TEST_F(QuantizedContractionTest, AcceptsDynamicFloatingReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x?x8xf32>
    !b = tensor<?x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x?x8xi8>,
        %as: tensor<?xf32>,
        %ainit: !a,
        %bq: tensor<?x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, affine_map<(d0, d1, d2) -> (d1)>, #identity]>
          ins(%aq, %as : tensor<2x?x8xi8>, tensor<?xf32>)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<?x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_EQ(detail->reductionExtent, 8);
  EXPECT_THAT(detail->integerReductionDims, ElementsAre(3));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
}

TEST_F(QuantizedContractionTest, AcceptsSafeProductOfReductionExtents) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x256x511xf32>
    !b = tensor<256x511x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x256x511xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<256x511x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x256x511xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<256x511x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_EQ(detail->reductionExtent, 130816);
}

TEST_F(QuantizedContractionTest, RejectsUnsafeProductOfReductionExtents) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x256x512xf32>
    !b = tensor<256x512x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x256x512xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<256x512x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x256x512xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<256x512x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  // Both extents are individually safe, but their product exceeds 131071.
  EXPECT_TRUE(failed(getQuantizedContraction(contraction())));
}

TEST_F(QuantizedContractionTest, RejectsProductOfReductionExtentsBeyondI32) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", kConversion, "tensor<4x4xi32>",
                          int64_t{1} << 31));
  // Even with an integer output, reductionExtent must fit in i32; here it is
  // 2^31.
  EXPECT_TRUE(failed(getQuantizedContraction(contraction())));
}

TEST_F(QuantizedContractionTest, IntegerOutputOfConversion) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", kConversion, "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  ASSERT_TRUE(detail->integerOutput);
  EXPECT_THAT(detail->integerOutput->reshapes, IsEmpty());
  EXPECT_EQ(detail->integerOutput->conversion, contraction("convert"));
}

TEST_F(QuantizedContractionTest, IntegerOutputBeyondAnyAccumulatorBound) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", kConversion, "tensor<4x4xi32>",
                          /*k=*/8, /*storageType=*/"i16"));
  // With i16 storage and zero points, one centered product can exceed i32, so
  // no accumulator bound holds.
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_TRUE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForConversionWithTwoResults) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %e = tensor.empty() : tensor<4x4xi32>
        %i:2 = linalg.generic {
          indexing_maps = [#identity, #identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>)
            outs(%e, %e : tensor<4x4xi32>, tensor<4x4xi32>) {
        ^bb0(%in: f32, %out0: i32, %out1: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t, %t : i32, i32
        } -> (tensor<4x4xi32>, tensor<4x4xi32>)
        return %i#0, %i#1 : tensor<4x4xi32>, tensor<4x4xi32>
  )mlir",
                          "tensor<4x4xi32>, tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForConversionToOtherShape) {
  // The conversion's result is dynamic, unlike the integer result.
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %c0 = arith.constant 0 : index
        %n = tensor.dim %aq, %c0 : tensor<4x8xi8>
        %e = tensor.empty(%n) : tensor<?x4xi32>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<?x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t : i32
        } -> tensor<?x4xi32>
        return %i : tensor<?x4xi32>
  )mlir",
                          "tensor<?x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForConversionWithOtherOps) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          %u = arith.addi %t, %out : i32
          linalg.yield %t : i32
        } -> tensor<4x4xi32>
        return %i : tensor<4x4xi32>
  )mlir",
                          "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForConversionNotYielded) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %out : i32
        } -> tensor<4x4xi32>
        return %i : tensor<4x4xi32>
  )mlir",
                          "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputWithNonUnitLhsScale) {
  ASSERT_TRUE(parseMatmul("0.5", "1.0", kConversion, "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputWithNonUnitRhsScale) {
  ASSERT_TRUE(parseMatmul("1.0", "2.0", kConversion, "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputWithFloatingReduction) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<4x2x4xf32>
    !b = tensor<2x4x4xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #block = affine_map<(d0, d1, d2) -> (d0, d1)>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    #identity2 = affine_map<(d0, d1) -> (d0, d1)>
    func.func @test(%aq: tensor<4x2x4xi8>, %az: tensor<4x2xi8>,
                    %bq: tensor<2x4x4xi8>) -> tensor<4x4xi32> {
      %one = arith.constant 1.0 : f32
      %ainit = tensor.empty() : !a
      %binit = tensor.empty() : !b
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #block, #identity]>
          ins(%aq, %one, %az : tensor<4x2x4xi8>, f32, tensor<4x2xi8>)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %one : tensor<2x4x4xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %cinit = tensor.empty() : tensor<4x4xf32>
      %init = linalg.fill ins(%zero : f32)
          outs(%cinit : tensor<4x4xf32>) -> tensor<4x4xf32>
      %c = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : tensor<4x4xf32>) {
      ^bb0(%l: f32, %r: f32, %acc: f32):
        %p = arith.mulf %l, %r : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> tensor<4x4xf32>
      %e = tensor.empty() : tensor<4x4xi32>
      %i = linalg.generic {
        indexing_maps = [#identity2, #identity2],
        iterator_types = ["parallel", "parallel"]
      } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
      ^bb0(%in: f32, %out: i32):
        %t = arith.fptosi %in : f32 to i32
        linalg.yield %t : i32
      } -> tensor<4x4xi32>
      return %i : tensor<4x4xi32>
    }
  )mlir"));
  // The zero point of `a` varies along the block dim g, so g is reduced in the
  // floating-point epilogue.
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_THAT(detail->floatingReductionDims, ElementsAre(2));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForReusedResult) {
  // The conversion is first in the use list, so only a single-use check
  // rejects this.
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %ce = tensor.empty() : tensor<4x4xf32>
        %copy = linalg.copy ins(%c : tensor<4x4xf32>)
            outs(%ce : tensor<4x4xf32>) -> tensor<4x4xf32>
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t : i32
        } -> tensor<4x4xi32>
        return %i, %copy : tensor<4x4xi32>, tensor<4x4xf32>
  )mlir",
                          "tensor<4x4xi32>, tensor<4x4xf32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForResultReusedBesideReshape) {
  // The collapse is first in the use list, so only a single-use check rejects
  // this.
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %ce = tensor.empty() : tensor<4x4xf32>
        %copy = linalg.copy ins(%c : tensor<4x4xf32>)
            outs(%ce : tensor<4x4xf32>) -> tensor<4x4xf32>
        %flat = tensor.collapse_shape %c [[0, 1]]
            : tensor<4x4xf32> into tensor<16xf32>
        %e = tensor.empty() : tensor<16xi32>
        %i = linalg.generic {
          indexing_maps = [#identity1, #identity1],
          iterator_types = ["parallel"]
        } ins(%flat : tensor<16xf32>) outs(%e : tensor<16xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t : i32
        } -> tensor<16xi32>
        return %i, %copy : tensor<16xi32>, tensor<4x4xf32>
  )mlir",
                          "tensor<16xi32>, tensor<4x4xf32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForNarrowConversion) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %e = tensor.empty() : tensor<4x4xi16>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi16>) {
        ^bb0(%in: f32, %out: i16):
          %t = arith.fptosi %in : f32 to i16
          linalg.yield %t : i16
        } -> tensor<4x4xi16>
        return %i : tensor<4x4xi16>
  )mlir",
                          "tensor<4x4xi16>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForTransposedConversion) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          indexing_maps = [#transpose, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t : i32
        } -> tensor<4x4xi32>
        return %i : tensor<4x4xi32>
  )mlir",
                          "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForConversionOfOtherValue) {
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%c : tensor<4x4xf32>) outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %out: i32):
          %t = arith.fptosi %v : f32 to i32
          linalg.yield %t : i32
        } -> tensor<4x4xi32>
        return %i : tensor<4x4xi32>
  )mlir",
                          "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, NoIntegerOutputForConversionOfOtherInput) {
  // The conversion reads the result as its second input but converts the
  // first.
  ASSERT_TRUE(parseMatmul("1.0", "1.0", R"mlir(
        %other = tensor.empty() : tensor<4x4xf32>
        %e = tensor.empty() : tensor<4x4xi32>
        %i = linalg.generic {
          indexing_maps = [#identity, #identity, #identity],
          iterator_types = ["parallel", "parallel"]
        } ins(%other, %c : tensor<4x4xf32>, tensor<4x4xf32>)
            outs(%e : tensor<4x4xi32>) {
        ^bb0(%in: f32, %unused: f32, %out: i32):
          %t = arith.fptosi %in : f32 to i32
          linalg.yield %t : i32
        } -> tensor<4x4xi32>
        return %i : tensor<4x4xi32>
  )mlir",
                          "tensor<4x4xi32>"));
  auto detail = getQuantizedContraction(contraction());
  ASSERT_TRUE(succeeded(detail));
  EXPECT_FALSE(detail->integerOutput);
}

TEST_F(QuantizedContractionTest, AcceptsCommutedMultiplyAndAdd) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %plain = linalg.generic {
        id = "plain", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      %commuted_mul = linalg.generic {
        id = "commuted_mul", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %y, %x : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      %commuted_add = linalg.generic {
        id = "commuted_add", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %acc, %p : f32
        linalg.yield %sum : f32
      } -> !c
      %commuted_both = linalg.generic {
        id = "commuted_both", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %y, %x : f32
        %sum = arith.addf %acc, %p : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  for (StringRef id :
       {"plain", "commuted_mul", "commuted_add", "commuted_both"}) {
    SCOPED_TRACE(id.str());
    EXPECT_TRUE(succeeded(getQuantizedContraction(contraction(id))));
  }
}

TEST_F(QuantizedContractionTest, RejectsBodyThatIgnoresAnInput) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 0.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %x : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  EXPECT_TRUE(failed(getQuantizedContraction(contraction())));
}

TEST_F(QuantizedContractionTest, RejectsNonzeroInit) {
  ASSERT_TRUE(parse(R"mlir(
    !a = tensor<2x4x8xf32>
    !b = tensor<4x8x3xf32>
    !c = tensor<2x3xf32>
    #identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
    #scalar = affine_map<(d0, d1, d2) -> ()>
    #lhs = affine_map<(m, n, g, k) -> (m, g, k)>
    #rhs = affine_map<(m, n, g, k) -> (g, k, n)>
    #out = affine_map<(m, n, g, k) -> (m, n)>
    func.func @test(
        %aq: tensor<2x4x8xi8>,
        %as: f32,
        %ainit: !a,
        %bq: tensor<4x8x3xi8>,
        %bs: f32,
        %binit: !b,
        %cinit: !c) {
      %a = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%aq, %as : tensor<2x4x8xi8>, f32)
          outs(%ainit : !a) -> !a
      %b = iree_linalg_ext.dequantize_affine
          <indexing_maps = [#identity, #scalar, #identity]>
          ins(%bq, %bs : tensor<4x8x3xi8>, f32)
          outs(%binit : !b) -> !b
      %zero = arith.constant 1.0 : f32
      %init = linalg.fill ins(%zero : f32) outs(%cinit : !c) -> !c
      %test = linalg.generic {
        id = "test", indexing_maps = [#lhs, #rhs, #out],
        iterator_types = ["parallel", "parallel", "reduction", "reduction"]
      } ins(%a, %b : !a, !b) outs(%init : !c) {
      ^bb0(%x: f32, %y: f32, %acc: f32):
        %p = arith.mulf %x, %y : f32
        %sum = arith.addf %p, %acc : f32
        linalg.yield %sum : f32
      } -> !c
      return
    }
  )mlir"));
  EXPECT_TRUE(failed(getQuantizedContraction(contraction())));
}

TEST_F(QuantizedContractionTest, ExplicitExtentsCoveredAcrossMaps) {
  EXPECT_EQ(getExplicitExtentDimsMap({map(3, {2, 0}), map(3, {1})}),
            map(3, {}));
}

TEST_F(QuantizedContractionTest, ExplicitExtentsPreserveDomainOrder) {
  EXPECT_EQ(getExplicitExtentDimsMap({map(4, {2}), map(4, {2})}),
            map(4, {0, 1, 3}));
}

TEST_F(QuantizedContractionTest, ExplicitExtentsRequireBareDimensions) {
  AffineExpr d0 = getAffineDimExpr(0, &context);
  AffineExpr d1 = getAffineDimExpr(1, &context);
  AffineMap window = AffineMap::get(2, 0, {2 * d0 + d1}, &context);
  EXPECT_EQ(getExplicitExtentDimsMap({window, map(2, {0})}), map(2, {1}));
  EXPECT_EQ(getExplicitExtentDimsMap({window}), map(2, {0, 1}));
}

TEST_F(QuantizedContractionTest, ExplicitExtentsIgnoreConstants) {
  AffineMap constant =
      AffineMap::get(2, 0, {getAffineConstantExpr(0, &context)}, &context);
  EXPECT_EQ(getExplicitExtentDimsMap({constant, map(2, {})}), map(2, {0, 1}));
  EXPECT_EQ(getExplicitExtentDimsMap({map(0, {})}), map(0, {}));
}

} // namespace
} // namespace mlir::iree_compiler::GlobalOptimization::detail
