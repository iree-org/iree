// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A queue on one Vulkan device waits on a semaphore of another. Each device
// has its own default tracker, so their queue axes are numerically identical.

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_device.h"
#include "iree/hal/drivers/vulkan/registration/driver_module.h"
#include "iree/hal/memory/passthrough_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

struct TestDevice {
  iree_async_frontier_tracker_t* tracker = nullptr;
  iree_hal_device_t* device = nullptr;
  iree_hal_device_group_t* group = nullptr;
};

class CrossDeviceWaitTest : public ::testing::Test {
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
    for (TestDevice* test_device : {&producer_, &consumer_}) {
      IREE_ASSERT_OK(CreateDevice(test_device));
    }
  }

  void TearDown() override {
    for (TestDevice* test_device : {&consumer_, &producer_}) {
      iree_hal_device_group_release(test_device->group);
      iree_hal_device_release(test_device->device);
      iree_async_frontier_tracker_release(test_device->tracker);
    }
    iree_hal_driver_release(driver_);
    iree_async_proactor_pool_release(proactor_pool_);
  }

  iree_status_t CreateDevice(TestDevice* out_device) {
    IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_create(
        iree_async_frontier_tracker_options_default(), iree_allocator_system(),
        &out_device->tracker));
    iree_hal_device_create_params_t params =
        iree_hal_device_create_params_default();
    params.proactor_pool = proactor_pool_;
    IREE_RETURN_IF_ERROR(iree_hal_driver_create_default_device(
        driver_, &params, iree_allocator_system(), &out_device->device));
    return iree_hal_device_group_create_from_device(
        out_device->device, out_device->tracker, iree_allocator_system(),
        &out_device->group);
  }

  // Enqueues a barrier on the consumer that waits for the producer's
  // semaphore at 1 and signals the consumer's semaphore at 1.
  void SubmitConsumerBarrier(iree_hal_semaphore_t* producer_semaphore,
                             iree_hal_semaphore_t* consumer_semaphore) {
    uint64_t wait_value = 1;
    uint64_t signal_value = 1;
    iree_hal_semaphore_list_t wait_list = {1, &producer_semaphore, &wait_value};
    iree_hal_semaphore_list_t signal_list = {1, &consumer_semaphore,
                                             &signal_value};
    IREE_ASSERT_OK(iree_hal_device_queue_barrier(
        consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, wait_list, signal_list,
        IREE_HAL_EXECUTE_FLAG_NONE));
  }

  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  TestDevice producer_;
  TestDevice consumer_;
};

TEST_F(CrossDeviceWaitTest, ForeignSemaphoreIsHostCompatibleAndDeviceWaitable) {
  iree_hal_semaphore_t* producer_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      producer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &producer_semaphore));
  EXPECT_EQ(iree_hal_device_query_semaphore_compatibility(consumer_.device,
                                                          producer_semaphore),
            IREE_HAL_SEMAPHORE_COMPATIBILITY_HOST_ONLY |
                IREE_HAL_SEMAPHORE_COMPATIBILITY_DEVICE_WAIT);
  iree_hal_semaphore_release(producer_semaphore);
}

TEST_F(CrossDeviceWaitTest, WaitCompletesAfterProducerSignal) {
  iree_hal_semaphore_t* producer_semaphore = nullptr;
  iree_hal_semaphore_t* consumer_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      producer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &producer_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &consumer_semaphore));

  SubmitConsumerBarrier(producer_semaphore, consumer_semaphore);
  uint64_t value = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(consumer_semaphore, &value));
  EXPECT_EQ(value, 0u);

  IREE_ASSERT_OK(iree_hal_semaphore_signal(producer_semaphore, 1, NULL));
  IREE_EXPECT_OK(iree_hal_semaphore_wait(consumer_semaphore, 1,
                                         iree_make_timeout_ms(5000),
                                         IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(consumer_semaphore);
  iree_hal_semaphore_release(producer_semaphore);
}

TEST_F(CrossDeviceWaitTest, FailedProducerFailsConsumer) {
  iree_hal_semaphore_t* producer_semaphore = nullptr;
  iree_hal_semaphore_t* consumer_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      producer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &producer_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &consumer_semaphore));

  SubmitConsumerBarrier(producer_semaphore, consumer_semaphore);
  iree_hal_semaphore_fail(producer_semaphore,
                          iree_make_status(IREE_STATUS_ABORTED, "producer"));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_semaphore_wait(consumer_semaphore, 1, iree_make_timeout_ms(5000),
                              IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(consumer_semaphore);
  iree_hal_semaphore_release(producer_semaphore);
}

// A local CPU device's semaphore: no Vulkan semaphore at all.
class LocalProducerWaitTest : public CrossDeviceWaitTest {
 protected:
  void SetUp() override {
    CrossDeviceWaitTest::SetUp();
    if (IsSkipped()) return;
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("local"), iree_allocator_system(), iree_allocator_system(),
        &local_allocator_));
    iree_hal_sync_device_params_t params;
    iree_hal_sync_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    IREE_ASSERT_OK(iree_hal_sync_device_create(
        IREE_SV("local-sync"), &params, &create_params, /*loader_count=*/0,
        /*loaders=*/NULL, local_allocator_, iree_allocator_system(),
        &local_device_));
  }

  void TearDown() override {
    iree_hal_device_release(local_device_);
    iree_hal_allocator_release(local_allocator_);
    CrossDeviceWaitTest::TearDown();
  }

  iree_hal_allocator_t* local_allocator_ = nullptr;
  iree_hal_device_t* local_device_ = nullptr;
};

TEST_F(LocalProducerWaitTest, WaitCompletesAfterLocalSignal) {
  iree_hal_semaphore_t* producer_semaphore = nullptr;
  iree_hal_semaphore_t* consumer_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      local_device_, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &producer_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &consumer_semaphore));

  SubmitConsumerBarrier(producer_semaphore, consumer_semaphore);
  uint64_t value = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(consumer_semaphore, &value));
  EXPECT_EQ(value, 0u);

  IREE_ASSERT_OK(iree_hal_semaphore_signal(producer_semaphore, 1, NULL));
  IREE_EXPECT_OK(iree_hal_semaphore_wait(consumer_semaphore, 1,
                                         iree_make_timeout_ms(5000),
                                         IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(consumer_semaphore);
  iree_hal_semaphore_release(producer_semaphore);
}

TEST_F(LocalProducerWaitTest, FailedLocalProducerFailsConsumer) {
  iree_hal_semaphore_t* producer_semaphore = nullptr;
  iree_hal_semaphore_t* consumer_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      local_device_, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &producer_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &consumer_semaphore));

  SubmitConsumerBarrier(producer_semaphore, consumer_semaphore);
  iree_hal_semaphore_fail(producer_semaphore,
                          iree_make_status(IREE_STATUS_ABORTED, "producer"));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_semaphore_wait(consumer_semaphore, 1, iree_make_timeout_ms(5000),
                              IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(consumer_semaphore);
  iree_hal_semaphore_release(producer_semaphore);
}

// An upload whose CPU leg fails: the Vulkan staging copy and the staging
// dealloca fail with it, and releasing the buffers returns every reservation.
TEST_F(LocalProducerWaitTest, StagedTransferFailure) {
  iree_hal_queue_pool_backend_t backend = {0};
  IREE_ASSERT_OK(iree_hal_device_query_queue_pool_backend(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, &backend));
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_passthrough_pool_create(
      iree_hal_passthrough_pool_options_t{}, backend.slab_provider,
      backend.notification, iree_allocator_system(), &pool));

  iree_hal_semaphore_t* alloca_semaphore = nullptr;
  iree_hal_semaphore_t* cpu_leg_semaphore = nullptr;
  iree_hal_semaphore_t* copy_semaphore = nullptr;
  iree_hal_semaphore_t* dealloca_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &alloca_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      local_device_, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &cpu_leg_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &copy_semaphore));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &dealloca_semaphore));

  const iree_device_size_t length = 48;
  iree_hal_buffer_params_t staging_params = {};
  staging_params.type =
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  staging_params.usage =
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING;
  iree_hal_buffer_params_t target_params = {};
  target_params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  target_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;

  uint64_t alloca_values[2] = {1, 2};
  iree_hal_semaphore_list_t no_waits = iree_hal_semaphore_list_empty();
  iree_hal_semaphore_list_t staging_signal = {1, &alloca_semaphore,
                                              &alloca_values[0]};
  iree_hal_semaphore_list_t target_signal = {1, &alloca_semaphore,
                                             &alloca_values[1]};
  iree_hal_buffer_t* staging = nullptr;
  iree_hal_buffer_t* target = nullptr;
  IREE_ASSERT_OK(iree_hal_device_queue_alloca(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, no_waits, staging_signal,
      pool, staging_params, length, IREE_HAL_ALLOCA_FLAG_NONE, &staging));
  IREE_ASSERT_OK(iree_hal_device_queue_alloca(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, staging_signal,
      target_signal, pool, target_params, length, IREE_HAL_ALLOCA_FLAG_NONE,
      &target));

  // The device leg waits for both allocations and for the CPU leg.
  iree_hal_semaphore_t* copy_wait_semaphores[2] = {alloca_semaphore,
                                                   cpu_leg_semaphore};
  uint64_t copy_wait_values[2] = {2, 1};
  iree_hal_semaphore_list_t copy_waits = {2, copy_wait_semaphores,
                                          copy_wait_values};
  uint64_t one = 1;
  iree_hal_semaphore_list_t copy_signal = {1, &copy_semaphore, &one};
  IREE_ASSERT_OK(iree_hal_device_queue_copy(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, copy_waits, copy_signal,
      staging, /*source_offset=*/0, target, /*target_offset=*/0, length,
      IREE_HAL_COPY_FLAG_NONE));
  iree_hal_semaphore_list_t dealloca_signal = {1, &dealloca_semaphore, &one};
  IREE_ASSERT_OK(iree_hal_device_queue_dealloca(
      consumer_.device, IREE_HAL_QUEUE_AFFINITY_ANY, copy_signal,
      dealloca_signal, staging, IREE_HAL_DEALLOCA_FLAG_NONE));

  iree_hal_semaphore_fail(cpu_leg_semaphore,
                          iree_make_status(IREE_STATUS_ABORTED, "cpu leg"));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_semaphore_wait(copy_semaphore, 1, iree_make_timeout_ms(5000),
                              IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_semaphore_wait(dealloca_semaphore, 1, iree_make_timeout_ms(5000),
                              IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_buffer_release(target);
  iree_hal_buffer_release(staging);
  iree_hal_pool_stats_t stats;
  iree_hal_pool_query_stats(pool, &stats);
  EXPECT_EQ(stats.reservation_count, 0u);

  iree_hal_semaphore_release(dealloca_semaphore);
  iree_hal_semaphore_release(copy_semaphore);
  iree_hal_semaphore_release(cpu_leg_semaphore);
  iree_hal_semaphore_release(alloca_semaphore);
  iree_hal_pool_release(pool);
}

}  // namespace
