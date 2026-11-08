// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A buffer from the Vulkan allocator owns the whole reservation behind it, so
// descriptors may extend its last partial word into the allocator's padding.

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/base/threading/numa.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/vulkan/registration/driver_module.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class AllocatorReservationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_status_t status = iree_hal_vulkan_driver_module_register(
        iree_hal_driver_registry_default());
    if (iree_status_is_already_exists(status)) {
      iree_status_free(status);
      status = iree_ok_status();
    }
    IREE_ASSERT_OK(status);
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/NULL,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool_));
    status = iree_hal_driver_registry_try_create(
        iree_hal_driver_registry_default(), IREE_SV("vulkan"),
        iree_allocator_system(), &driver_);
    if (iree_status_is_unavailable(status)) {
      iree_status_free(status);
      GTEST_SKIP() << "Vulkan unavailable on this system";
    }
    IREE_ASSERT_OK(status);
    iree_hal_device_create_params_t params =
        iree_hal_device_create_params_default();
    params.proactor_pool = proactor_pool_;
    IREE_ASSERT_OK(iree_hal_driver_create_default_device(
        driver_, &params, iree_allocator_system(), &device_));
  }

  void TearDown() override {
    iree_hal_device_release(device_);
    iree_hal_driver_release(driver_);
    iree_async_proactor_pool_release(proactor_pool_);
  }

  // Allocates |byte_length| bytes of dispatch storage.
  iree_hal_buffer_t* Allocate(iree_device_size_t byte_length) {
    iree_hal_buffer_params_t params = {0};
    params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
    params.usage =
        IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER;
    iree_hal_buffer_t* buffer = NULL;
    IREE_EXPECT_OK(iree_hal_allocator_allocate_buffer(
        iree_hal_device_allocator(device_), params, byte_length, &buffer));
    return buffer;
  }

  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
};

TEST_F(AllocatorReservationTest, SixByteBufferOwnsItsLastWord) {
  iree_hal_buffer_t* buffer = Allocate(6);
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(iree_hal_buffer_byte_length(buffer), 6u);
  EXPECT_EQ(iree_hal_buffer_allocated_buffer(buffer), buffer);
  EXPECT_GE(iree_hal_buffer_allocation_size(buffer), 8u);
  iree_hal_buffer_release(buffer);
}

TEST_F(AllocatorReservationTest, ThirteenByteBufferOwnsItsLastWord) {
  iree_hal_buffer_t* buffer = Allocate(13);
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(iree_hal_buffer_byte_length(buffer), 13u);
  EXPECT_EQ(iree_hal_buffer_allocated_buffer(buffer), buffer);
  EXPECT_GE(iree_hal_buffer_allocation_size(buffer), 16u);
  iree_hal_buffer_release(buffer);
}

}  // namespace
