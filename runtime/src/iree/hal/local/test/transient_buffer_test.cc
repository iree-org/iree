// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/transient_buffer.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_device_size_t kAllocationSize = 64;

class TransientBufferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_hal_buffer_params_t params = {};
    params.type =
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
    params.access = IREE_HAL_MEMORY_ACCESS_ALL;
    params.usage =
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING;
    iree_hal_buffer_placement_t placement = {};
    placement.flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_ASYNCHRONOUS;
    IREE_ASSERT_OK(iree_hal_local_transient_buffer_create(
        placement, params, kAllocationSize, kAllocationSize,
        iree_allocator_system(), &buffer_));

    iree_hal_allocator_t* allocator = NULL;
    IREE_ASSERT_OK(
        iree_hal_allocator_create_heap(IREE_SV("heap"), iree_allocator_system(),
                                       iree_allocator_system(), &allocator));
    iree_hal_buffer_t* backing = NULL;
    iree_status_t status = iree_hal_allocator_allocate_buffer(
        allocator, params, kAllocationSize, &backing);
    iree_hal_allocator_release(allocator);
    IREE_ASSERT_OK(status);
    iree_hal_local_transient_buffer_stage_backing(buffer_, backing);
    iree_hal_buffer_release(backing);
    iree_hal_local_transient_buffer_commit(buffer_);
  }

  void TearDown() override { iree_hal_buffer_release(buffer_); }

  iree_status_t MapRange() {
    iree_hal_buffer_mapping_t mapping;
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
        buffer_, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
        /*byte_offset=*/0, kAllocationSize, &mapping));
    return iree_hal_buffer_unmap_range(&mapping);
  }

  iree_hal_buffer_t* buffer_ = NULL;
};

// A queue dealloca is ordered after the work queued before it, so that work
// may still map the buffer when it runs on another queue.
TEST_F(TransientBufferTest, MapsAfterDeallocaIsQueued) {
  ASSERT_TRUE(iree_hal_local_transient_buffer_begin_dealloca(buffer_));
  IREE_EXPECT_OK(MapRange());
}

TEST_F(TransientBufferTest, MapFailsAfterDecommit) {
  ASSERT_TRUE(iree_hal_local_transient_buffer_begin_dealloca(buffer_));
  iree_hal_local_transient_buffer_decommit(buffer_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, MapRange());
}

}  // namespace
