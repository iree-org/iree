// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

namespace mlir::iree_compiler::IREE::LinalgExt {
namespace {

using ::testing::ElementsAre;

class LinalgExtOpsTest : public ::testing::Test {
protected:
  LinalgExtOpsTest() {
    registry.insert<IREELinalgExtDialect, arith::ArithDialect,
                    func::FuncDialect, tensor::TensorDialect>();
    tensor::registerValueBoundsOpInterfaceExternalModels(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  MLIRContext *getContext() { return &context; }

private:
  MLIRContext context;
  DialectRegistry registry;
};

static CustomOp findCustomOp(ModuleOp module, StringRef functionName) {
  func::FuncOp function = module.lookupSymbol<func::FuncOp>(functionName);
  if (!function) {
    return {};
  }
  auto customOps = function.getOps<CustomOp>();
  return customOps.empty() ? CustomOp{} : *customOps.begin();
}

TEST_F(LinalgExtOpsTest, GetStaticLoopRanges) {
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(
      R"mlir(
module {
  func.func @symbol_dimensions(
      %input : tensor<4x16xf32>, %output : tensor<4x16xf32>)
      -> tensor<4x16xf32> {
    %0 = iree_linalg_ext.custom_op {
        indexing_maps = [affine_map<(d0)[s0] -> (d0, s0)>,
                         affine_map<(d0)[s0] -> (d0, s0)>],
        iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
        ins(%input : tensor<4x16xf32>)
        outs(%output : tensor<4x16xf32>) {
      ^bb0(%input_slice : tensor<?x?xf32>,
           %output_slice : tensor<?x?xf32>):
        iree_linalg_ext.yield %output_slice : tensor<?x?xf32>
    } -> tensor<4x16xf32>
    return %0 : tensor<4x16xf32>
  }

  func.func @partial_static_loop_ranges(
      %input : tensor<7xf32>, %output : tensor<4xf32>) -> tensor<4xf32> {
    %0 = iree_linalg_ext.custom_op {
        indexing_maps = [affine_map<(d0, d1) -> (d0 + d1)>,
                         affine_map<(d0, d1) -> (d0)>],
        iterator_types = [#iree_linalg_ext.iterator_type<parallel>,
                          #iree_linalg_ext.iterator_type<reduction>]}
        ins(%input : tensor<7xf32>) outs(%output : tensor<4xf32>) {
      ^bb0(%input_slice : tensor<?xf32>, %output_slice : tensor<?xf32>):
        iree_linalg_ext.yield %output_slice : tensor<?xf32>
    } -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  func.func @dynamic_and_static(
      %input : tensor<?xf32>, %output : tensor<4xf32>) -> tensor<4xf32> {
    %0 = iree_linalg_ext.custom_op {
        indexing_maps = [affine_map<(d0) -> (d0)>,
                         affine_map<(d0) -> (d0)>],
        iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
        ins(%input : tensor<?xf32>) outs(%output : tensor<4xf32>) {
      ^bb0(%input_slice : tensor<?xf32>, %output_slice : tensor<?xf32>):
        iree_linalg_ext.yield %output_slice : tensor<?xf32>
    } -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  func.func @conflicting_static(
      %input : tensor<4xf32>, %output : tensor<8xf32>) -> tensor<8xf32> {
    %0 = iree_linalg_ext.custom_op {
        indexing_maps = [affine_map<(d0) -> (d0)>,
                         affine_map<(d0) -> (d0)>],
        iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
        ins(%input : tensor<4xf32>) outs(%output : tensor<8xf32>) {
      ^bb0(%input_slice : tensor<?xf32>, %output_slice : tensor<?xf32>):
        iree_linalg_ext.yield %output_slice : tensor<?xf32>
    } -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }

  func.func @empty_map(%input : tensor<4xf32>,
      %ignored : tensor<5x6xf32>, %output : tensor<4xf32>)
      -> tensor<4xf32> {
    %0 = iree_linalg_ext.custom_op {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<() -> ()>,
                         affine_map<(d0) -> (d0)>],
        iterator_types = [#iree_linalg_ext.iterator_type<parallel>]}
        ins(%input, %ignored : tensor<4xf32>, tensor<5x6xf32>)
        outs(%output : tensor<4xf32>) {
      ^bb0(%input_slice : tensor<?xf32>,
           %ignored_slice : tensor<?x?xf32>,
           %output_slice : tensor<?xf32>):
        iree_linalg_ext.yield %output_slice : tensor<?xf32>
    } -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)mlir",
      getContext());

  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(cast<LinalgExtOp>(
                  findCustomOp(*module, "symbol_dimensions").getOperation())
                  .readsDpsInits());

  EXPECT_THAT(findCustomOp(*module, "symbol_dimensions").getStaticLoopRanges(),
              ElementsAre(4));
  EXPECT_THAT(
      findCustomOp(*module, "partial_static_loop_ranges").getStaticLoopRanges(),
      ElementsAre(4, ShapedType::kDynamic));
  EXPECT_THAT(findCustomOp(*module, "dynamic_and_static").getStaticLoopRanges(),
              ElementsAre(4));
  EXPECT_THAT(findCustomOp(*module, "conflicting_static").getStaticLoopRanges(),
              ElementsAre(ShapedType::kDynamic));
  EXPECT_THAT(findCustomOp(*module, "empty_map").getStaticLoopRanges(),
              ElementsAre(4));
}

TEST_F(LinalgExtOpsTest, CholeskyWholeRecurrence) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @tile(%a: tensor<2x?x?xf32>, %init: tensor<2x?x?xf32>,
                      %unknown_size: index) -> tensor<2x?x?xf32> {
        %result = iree_linalg_ext.cholesky lower(true)
          ins(%a : tensor<2x?x?xf32>) outs(%init : tensor<2x?x?xf32>)
          -> tensor<2x?x?xf32>
        return %result : tensor<2x?x?xf32>
      }
    })mlir",
                                            getContext());
  ASSERT_TRUE(module);
  auto function = module->lookupSymbol<func::FuncOp>("tile");
  auto op = *function.getOps<CholeskyOp>().begin();
  EXPECT_FALSE(cast<LinalgExtOp>(op.getOperation()).readsDpsInits());
  OpBuilder builder(op);
  SmallVector<OpFoldResult> offsets(2, builder.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes{builder.getIndexAttr(1),
                                  function.getArgument(2)};
  int64_t operationCount = function.front().getOperations().size();
  // An independent dynamic size may cover only part of the recurrence. A
  // declined tile must not leave dimension or slice operations behind.
  EXPECT_TRUE(failed(op.getTiledImplementation(builder, offsets, sizes)));
  EXPECT_EQ(function.front().getOperations().size(), operationCount);

  sizes.back() =
      tensor::DimOp::create(builder, op.getLoc(), op.getInput(), 2).getResult();
  auto tile = op.getTiledImplementation(builder, offsets, sizes);
  ASSERT_TRUE(succeeded(tile));
  auto tiledOp = cast<CholeskyOp>(tile->tiledOps.front());
  EXPECT_THAT(cast<RankedTensorType>(tiledOp.getInput().getType()).getShape(),
              ElementsAre(1, ShapedType::kDynamic, ShapedType::kDynamic));
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(LinalgExtOpsTest, TriangularSolveWholeRecurrence) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @left(%a: tensor<2x?x?xf32>, %b: tensor<2x?x3xf32>,
                      %init: tensor<2x?x3xf32>, %unknown_size: index)
          -> tensor<2x?x3xf32> {
        %result = iree_linalg_ext.triangular_solve left_side(true)
          lower(true) unit_diagonal(false) transpose_a(no_transpose)
          ins(%a, %b : tensor<2x?x?xf32>, tensor<2x?x3xf32>)
          outs(%init : tensor<2x?x3xf32>) -> tensor<2x?x3xf32>
        return %result : tensor<2x?x3xf32>
      }
      func.func @right(%a: tensor<2x?x?xf32>, %b: tensor<2x3x?xf32>,
                       %init: tensor<2x3x?xf32>, %unknown_size: index)
          -> tensor<2x3x?xf32> {
        %result = iree_linalg_ext.triangular_solve left_side(false)
          lower(false) unit_diagonal(true) transpose_a(adjoint)
          ins(%a, %b : tensor<2x?x?xf32>, tensor<2x3x?xf32>)
          outs(%init : tensor<2x3x?xf32>) -> tensor<2x3x?xf32>
        return %result : tensor<2x3x?xf32>
      }
    })mlir",
                                            getContext());
  ASSERT_TRUE(module);
  for (StringRef name : {"left", "right"}) {
    auto function = module->lookupSymbol<func::FuncOp>(name);
    auto op = *function.getOps<TriangularSolveOp>().begin();
    EXPECT_FALSE(cast<LinalgExtOp>(op.getOperation()).readsDpsInits());
    OpBuilder builder(op);
    SmallVector<OpFoldResult> offsets(3, builder.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes{builder.getIndexAttr(1),
                                    builder.getIndexAttr(2),
                                    function.getArgument(3)};
    int64_t operationCount = function.front().getOperations().size();
    EXPECT_TRUE(failed(op.getTiledImplementation(builder, offsets, sizes)));
    EXPECT_EQ(function.front().getOperations().size(), operationCount);

    sizes.back() =
        tensor::DimOp::create(builder, op.getLoc(), op.getA(), 2).getResult();
    auto tile = op.getTiledImplementation(builder, offsets, sizes);
    ASSERT_TRUE(succeeded(tile));
    auto tiledOp = cast<TriangularSolveOp>(tile->tiledOps.front());
    auto shape =
        cast<RankedTensorType>(tiledOp.getOutput().getType()).getShape();
    if (op.getLeftSide()) {
      EXPECT_THAT(shape, ElementsAre(1, ShapedType::kDynamic, 2));
    } else {
      EXPECT_THAT(shape, ElementsAre(1, 2, ShapedType::kDynamic));
    }
    EXPECT_EQ(tiledOp.getTransposeA(), op.getTransposeA());
    EXPECT_EQ(tiledOp.getUnitDiagonal(), op.getUnitDiagonal());
    EXPECT_TRUE(succeeded(verify(*module)));
  }
}

} // namespace
} // namespace mlir::iree_compiler::IREE::LinalgExt
