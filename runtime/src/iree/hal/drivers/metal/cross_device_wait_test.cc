// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_semaphore.h"
#include "iree/hal/drivers/metal/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::metal {
namespace {

class CrossDeviceWaitTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    iree_hal_metal_device_params_t params;
    iree_hal_metal_device_params_initialize(&params);
    IREE_ASSERT_OK(iree_hal_metal_driver_create(
        IREE_SV("metal"), &params, iree_allocator_system(), &driver_));
    auto create_params = iree_hal_device_create_params_default();
    create_params.proactor_pool = pool_;
    IREE_ASSERT_OK(iree_hal_driver_create_default_device(
        driver_, &create_params, iree_allocator_system(), &device_));
    iree_async_proactor_t* proactor = nullptr;
    IREE_ASSERT_OK(iree_async_proactor_pool_get(pool_, 0, &proactor));
    IREE_ASSERT_OK(iree_hal_sync_semaphore_create(
        proactor, IREE_HAL_QUEUE_AFFINITY_ANY, 1,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, iree_allocator_system(), &wait_));
    IREE_ASSERT_OK(iree_hal_sync_semaphore_create(
        proactor, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, iree_allocator_system(), &signal_));
  }

  void TearDown() override {
    iree_hal_semaphore_release(wait_);
    iree_hal_semaphore_release(signal_);
    iree_hal_semaphore_release(native_wait_);
    iree_hal_device_release(device_);
    iree_hal_driver_release(driver_);
    iree_async_proactor_pool_release(pool_);
  }

  iree_async_proactor_pool_t* pool_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  iree_hal_semaphore_t* wait_ = nullptr;
  iree_hal_semaphore_t* signal_ = nullptr;
  iree_hal_semaphore_t* native_wait_ = nullptr;
};

TEST_F(CrossDeviceWaitTest, HostWaitAndSignal) {
  uint64_t value = 1;
  IREE_ASSERT_OK(iree_hal_device_queue_execute(
      device_, IREE_HAL_QUEUE_AFFINITY_ANY, {1, &wait_, &value},
      {1, &signal_, &value}, nullptr, iree_hal_buffer_binding_table_empty(),
      IREE_HAL_EXECUTE_FLAG_NONE));
  IREE_EXPECT_OK(iree_hal_semaphore_wait(signal_, 1, iree_make_timeout_ms(5000),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
}

TEST_F(CrossDeviceWaitTest, NativeWaitAndHostSignal) {
  IREE_ASSERT_OK(iree_hal_semaphore_create(device_, IREE_HAL_QUEUE_AFFINITY_ANY,
                                           1, IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
                                           &native_wait_));
  uint64_t value = 1;
  IREE_ASSERT_OK(iree_hal_device_queue_execute(
      device_, IREE_HAL_QUEUE_AFFINITY_ANY, {1, &native_wait_, &value},
      {1, &signal_, &value}, nullptr, iree_hal_buffer_binding_table_empty(),
      IREE_HAL_EXECUTE_FLAG_NONE));
  IREE_EXPECT_OK(iree_hal_semaphore_wait(signal_, 1, iree_make_timeout_ms(5000),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
}

TEST_F(CrossDeviceWaitTest, FailedHostWaitFailsSignals) {
  iree_hal_semaphore_fail(
      wait_, iree_make_status(IREE_STATUS_ABORTED, "CPU producer"));
  uint64_t value = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_device_queue_execute(
          device_, IREE_HAL_QUEUE_AFFINITY_ANY, {1, &wait_, &value},
          {1, &signal_, &value}, nullptr, iree_hal_buffer_binding_table_empty(),
          IREE_HAL_EXECUTE_FLAG_NONE));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_semaphore_wait(signal_, 1, iree_make_timeout_ms(5000),
                              IREE_ASYNC_WAIT_FLAG_NONE));
}

}  // namespace
}  // namespace iree::hal::metal
