// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/vulkan/barrier_masks.h"

#include "iree/testing/gtest.h"

namespace {

TEST(BarrierMasksTest, TransferCoversComputeBasedTransferBuiltins) {
  // Unaligned fills and updates run as compute shaders.
  VkMemoryBarrier2 barrier = iree_hal_vulkan_memory_barrier_from_hal(
      IREE_HAL_EXECUTION_STAGE_TRANSFER, IREE_HAL_EXECUTION_STAGE_TRANSFER,
      /*has_memory_visibility=*/true);
  const VkPipelineStageFlags2 stages =
      VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  EXPECT_EQ(barrier.srcStageMask & stages, stages);
  EXPECT_EQ(barrier.dstStageMask & stages, stages);
}

TEST(BarrierMasksTest, VisibilityCoversShaderAndTransferAccesses) {
  VkMemoryBarrier2 barrier = iree_hal_vulkan_memory_barrier_from_hal(
      IREE_HAL_EXECUTION_STAGE_TRANSFER | IREE_HAL_EXECUTION_STAGE_DISPATCH,
      IREE_HAL_EXECUTION_STAGE_TRANSFER | IREE_HAL_EXECUTION_STAGE_DISPATCH,
      /*has_memory_visibility=*/true);
  // MEMORY_* access bits include the shader and transfer accesses.
  EXPECT_TRUE(barrier.srcAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT);
  EXPECT_TRUE(barrier.dstAccessMask & VK_ACCESS_2_MEMORY_READ_BIT);
  EXPECT_TRUE(barrier.dstAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT);
}

TEST(BarrierMasksTest, ExecutionOnlyBarrierRequestsNoAccess) {
  VkMemoryBarrier2 barrier = iree_hal_vulkan_memory_barrier_from_hal(
      IREE_HAL_EXECUTION_STAGE_DISPATCH, IREE_HAL_EXECUTION_STAGE_DISPATCH,
      /*has_memory_visibility=*/false);
  EXPECT_EQ(barrier.srcStageMask, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  EXPECT_EQ(barrier.srcAccessMask, 0u);
  EXPECT_EQ(barrier.dstAccessMask, 0u);
}

}  // namespace
