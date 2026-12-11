// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/utils/caching_allocator.h"

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace hal {
namespace {

constexpr iree_device_size_t kAllocationSize = 1024;

class CachingAllocatorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("heap"), iree_allocator_system(), iree_allocator_system(),
        &device_allocator_));
    IREE_ASSERT_OK(iree_hal_caching_allocator_create_unbounded(
        device_allocator_, iree_allocator_system(), &allocator_));
  }

  void TearDown() override {
    iree_hal_allocator_release(allocator_);
    iree_hal_allocator_release(device_allocator_);
  }

  iree_hal_buffer_t* Allocate(iree_hal_memory_access_t access) {
    iree_hal_buffer_params_t params = {0};
    params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
    params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
    params.access = access;
    iree_hal_buffer_t* buffer = NULL;
    IREE_CHECK_OK(iree_hal_allocator_allocate_buffer(allocator_, params,
                                                     kAllocationSize, &buffer));
    return buffer;
  }

  iree_hal_allocator_t* device_allocator_ = NULL;
  iree_hal_allocator_t* allocator_ = NULL;
};

// Sanity check that buffers with identical parameters are reused.
TEST_F(CachingAllocatorTest, ReusesMatchingBuffer) {
  iree_hal_buffer_t* first = Allocate(IREE_HAL_MEMORY_ACCESS_ALL);
  iree_hal_buffer_t* first_ptr = first;
  iree_hal_buffer_release(first);

  iree_hal_buffer_t* second = Allocate(IREE_HAL_MEMORY_ACCESS_ALL);
  EXPECT_EQ(second, first_ptr);
  iree_hal_buffer_release(second);
}

// A buffer with more access than requested can serve the request.
TEST_F(CachingAllocatorTest, ReusesBufferWithBroaderAccess) {
  iree_hal_buffer_t* first = Allocate(IREE_HAL_MEMORY_ACCESS_ALL);
  iree_hal_buffer_t* first_ptr = first;
  iree_hal_buffer_release(first);

  iree_hal_buffer_t* second = Allocate(IREE_HAL_MEMORY_ACCESS_READ);
  EXPECT_EQ(second, first_ptr);
  iree_hal_buffer_release(second);
}

// A cached read-only buffer must not serve a request for write access.
TEST_F(CachingAllocatorTest, DoesNotReuseBufferWithNarrowerAccess) {
  iree_hal_buffer_t* read_only = Allocate(IREE_HAL_MEMORY_ACCESS_READ);
  iree_hal_buffer_release(read_only);

  iree_hal_buffer_t* buffer = Allocate(IREE_HAL_MEMORY_ACCESS_ALL);
  EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_allowed_access(buffer),
                                IREE_HAL_MEMORY_ACCESS_ALL));

  iree_hal_buffer_mapping_t mapping;
  IREE_ASSERT_OK(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
                                           IREE_HAL_MEMORY_ACCESS_WRITE, 0,
                                           IREE_HAL_WHOLE_BUFFER, &mapping));
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  iree_hal_buffer_release(buffer);
}

}  // namespace
}  // namespace hal
}  // namespace iree
