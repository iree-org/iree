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

// The tests use the heap allocator as the device allocator. It has a single
// DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT heap and adds HOST_VISIBLE and
// the mapping and transfer usages to every buffer, so the mismatch tests below
// use type and usage bits that it does not add.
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

  static iree_hal_buffer_params_t DefaultParams() {
    iree_hal_buffer_params_t params = {0};
    params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
    params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
    params.access = IREE_HAL_MEMORY_ACCESS_ALL;
    return params;
  }

  iree_hal_buffer_t* Allocate(const iree_hal_buffer_params_t& params,
                              iree_device_size_t size = kAllocationSize) {
    iree_hal_buffer_t* buffer = NULL;
    IREE_CHECK_OK(
        iree_hal_allocator_allocate_buffer(allocator_, params, size, &buffer));
    return buffer;
  }

  // Allocates a buffer and releases it back into the cache. Returns its
  // address, which stays valid as an identity because the cache keeps the
  // buffer alive.
  const iree_hal_buffer_t* AllocateAndRelease(
      const iree_hal_buffer_params_t& params,
      iree_device_size_t size = kAllocationSize) {
    iree_hal_buffer_t* buffer = Allocate(params, size);
    iree_hal_buffer_release(buffer);
    return buffer;
  }

  iree_hal_allocator_t* device_allocator_ = NULL;
  iree_hal_allocator_t* allocator_ = NULL;
};

//===----------------------------------------------------------------------===//
// Reuse
//===----------------------------------------------------------------------===//

// Sanity check that buffers with identical parameters are reused.
TEST_F(CachingAllocatorTest, ReusesMatchingBuffer) {
  const iree_hal_buffer_t* cached = AllocateAndRelease(DefaultParams());

  iree_hal_buffer_t* buffer = Allocate(DefaultParams());
  EXPECT_EQ(buffer, cached);
  iree_hal_buffer_release(buffer);
}

//===----------------------------------------------------------------------===//
// Memory type
//===----------------------------------------------------------------------===//

// A buffer with more memory type bits than requested can serve the request.
TEST_F(CachingAllocatorTest, ReusesBufferWithBroaderMemoryType) {
  iree_hal_buffer_params_t cached_params = DefaultParams();
  cached_params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  const iree_hal_buffer_t* cached = AllocateAndRelease(cached_params);

  iree_hal_buffer_params_t params = DefaultParams();
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  iree_hal_buffer_t* buffer = Allocate(params);
  EXPECT_EQ(buffer, cached);
  iree_hal_buffer_release(buffer);
}

// A buffer missing a requested memory type bit must not serve the request.
TEST_F(CachingAllocatorTest, DoesNotReuseBufferWithNarrowerMemoryType) {
  iree_hal_buffer_params_t cached_params = DefaultParams();
  cached_params.type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  const iree_hal_buffer_t* cached = AllocateAndRelease(cached_params);

  iree_hal_buffer_params_t params = DefaultParams();
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  iree_hal_buffer_t* buffer = Allocate(params);
  EXPECT_NE(buffer, cached);
  EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_memory_type(buffer),
                                IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL));
  iree_hal_buffer_release(buffer);
}

//===----------------------------------------------------------------------===//
// Usage
//===----------------------------------------------------------------------===//

// A buffer with more usage bits than requested can serve the request.
TEST_F(CachingAllocatorTest, ReusesBufferWithBroaderUsage) {
  iree_hal_buffer_params_t cached_params = DefaultParams();
  cached_params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  const iree_hal_buffer_t* cached = AllocateAndRelease(cached_params);

  iree_hal_buffer_params_t params = DefaultParams();
  params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  iree_hal_buffer_t* buffer = Allocate(params);
  EXPECT_EQ(buffer, cached);
  iree_hal_buffer_release(buffer);
}

// A buffer missing a requested usage bit must not serve the request.
TEST_F(CachingAllocatorTest, DoesNotReuseBufferWithNarrowerUsage) {
  iree_hal_buffer_params_t cached_params = DefaultParams();
  cached_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  const iree_hal_buffer_t* cached = AllocateAndRelease(cached_params);

  iree_hal_buffer_params_t params = DefaultParams();
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  iree_hal_buffer_t* buffer = Allocate(params);
  EXPECT_NE(buffer, cached);
  EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_allowed_usage(buffer),
                                IREE_HAL_BUFFER_USAGE_DEFAULT));
  iree_hal_buffer_release(buffer);
}

//===----------------------------------------------------------------------===//
// Access
//===----------------------------------------------------------------------===//

// A buffer with more access than requested can serve the request.
TEST_F(CachingAllocatorTest, ReusesBufferWithBroaderAccess) {
  iree_hal_buffer_params_t cached_params = DefaultParams();
  cached_params.access = IREE_HAL_MEMORY_ACCESS_ALL;
  const iree_hal_buffer_t* cached = AllocateAndRelease(cached_params);

  iree_hal_buffer_params_t params = DefaultParams();
  params.access = IREE_HAL_MEMORY_ACCESS_READ;
  iree_hal_buffer_t* buffer = Allocate(params);
  EXPECT_EQ(buffer, cached);
  iree_hal_buffer_release(buffer);
}

// A cached read-only buffer must not serve a request for write access.
TEST_F(CachingAllocatorTest, DoesNotReuseBufferWithNarrowerAccess) {
  iree_hal_buffer_params_t cached_params = DefaultParams();
  cached_params.access = IREE_HAL_MEMORY_ACCESS_READ;
  const iree_hal_buffer_t* cached = AllocateAndRelease(cached_params);

  iree_hal_buffer_params_t params = DefaultParams();
  params.access = IREE_HAL_MEMORY_ACCESS_ALL;
  iree_hal_buffer_t* buffer = Allocate(params);
  EXPECT_NE(buffer, cached);
  EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_allowed_access(buffer),
                                IREE_HAL_MEMORY_ACCESS_ALL));

  iree_hal_buffer_mapping_t mapping;
  IREE_ASSERT_OK(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
                                           IREE_HAL_MEMORY_ACCESS_WRITE, 0,
                                           IREE_HAL_WHOLE_BUFFER, &mapping));
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  iree_hal_buffer_release(buffer);
}

//===----------------------------------------------------------------------===//
// Size
//===----------------------------------------------------------------------===//

// Only buffers of exactly the requested size are reused, so a larger cached
// buffer must not serve a smaller request.
TEST_F(CachingAllocatorTest, DoesNotReuseLargerBuffer) {
  const iree_hal_buffer_t* cached =
      AllocateAndRelease(DefaultParams(), 2 * kAllocationSize);

  iree_hal_buffer_t* buffer = Allocate(DefaultParams(), kAllocationSize);
  EXPECT_NE(buffer, cached);
  EXPECT_EQ(iree_hal_buffer_allocation_size(buffer), kAllocationSize);
  iree_hal_buffer_release(buffer);
}

// A smaller cached buffer must not serve a larger request.
TEST_F(CachingAllocatorTest, DoesNotReuseSmallerBuffer) {
  const iree_hal_buffer_t* cached =
      AllocateAndRelease(DefaultParams(), kAllocationSize);

  iree_hal_buffer_t* buffer = Allocate(DefaultParams(), 2 * kAllocationSize);
  EXPECT_NE(buffer, cached);
  EXPECT_EQ(iree_hal_buffer_allocation_size(buffer), 2 * kAllocationSize);
  iree_hal_buffer_release(buffer);
}

}  // namespace
}  // namespace hal
}  // namespace iree
