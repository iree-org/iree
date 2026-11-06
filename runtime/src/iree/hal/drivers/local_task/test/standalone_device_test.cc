// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Queue operations on a local-task device with and without a device group.
// A standalone device has no frontier tracker and must still signal and fail
// its semaphores.

#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_task/task_device.h"
#include "iree/hal/memory/cpu_slab_provider.h"
#include "iree/hal/memory/fixed_block_pool.h"
#include "iree/task/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_duration_t kTimeoutNs = 10ll * 1000 * 1000 * 1000;

iree_status_t SucceedingCall(void* user_data, const uint64_t args[4],
                             iree_hal_host_call_context_t* context) {
  return iree_ok_status();
}

iree_status_t FailingCall(void* user_data, const uint64_t args[4],
                          iree_hal_host_call_context_t* context) {
  return iree_make_status(IREE_STATUS_DATA_LOSS, "injected host call failure");
}

// The parameter selects whether the device joins a group.
class LocalTaskStandaloneTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    iree_task_topology_t topology;
    iree_task_topology_initialize_from_group_count(1, &topology);
    iree_task_executor_options_t options;
    iree_task_executor_options_initialize(&options);
    IREE_ASSERT_OK(iree_task_executor_create(
        options, &topology, iree_allocator_system(), &executor_));
    iree_task_topology_deinitialize(&topology);
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("heap"), iree_allocator_system(), iree_allocator_system(),
        &device_allocator_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool_));
    iree_hal_task_device_params_t params;
    iree_hal_task_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    IREE_ASSERT_OK(iree_hal_task_device_create(
        IREE_SV("local-task"), &params, 1, &executor_, 0, nullptr,
        device_allocator_, &create_params, iree_allocator_system(), &device_));
    if (GetParam()) {
      iree_async_frontier_tracker_t* frontier_tracker = nullptr;
      IREE_ASSERT_OK(iree_async_frontier_tracker_create(
          iree_async_frontier_tracker_options_default(),
          iree_allocator_system(), &frontier_tracker));
      iree_hal_device_group_builder_t builder;
      iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
      iree_async_frontier_tracker_release(frontier_tracker);
      IREE_ASSERT_OK(
          iree_hal_device_group_builder_add_device(&builder, device_));
      IREE_ASSERT_OK(iree_hal_device_group_builder_finalize(
          &builder, iree_allocator_system(), &device_group_));
    }
    IREE_ASSERT_OK(
        iree_hal_semaphore_create(device_, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore_));
  }

  void TearDown() override {
    iree_hal_semaphore_release(semaphore_);
    iree_hal_device_release(device_);
    iree_hal_device_group_release(device_group_);
    iree_async_proactor_pool_release(proactor_pool_);
    iree_hal_allocator_release(device_allocator_);
    iree_task_executor_release(executor_);
  }

  iree_status_t QueueHostCall(iree_hal_host_call_fn_t fn) {
    uint64_t value = 1;
    iree_hal_semaphore_list_t signal_list = {1, &semaphore_, &value};
    const uint64_t args[4] = {0, 0, 0, 0};
    return iree_hal_device_queue_host_call(
        device_, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(),
        signal_list, iree_hal_make_host_call(fn, nullptr), args,
        IREE_HAL_HOST_CALL_FLAG_NONE);
  }

  iree_status_t WaitForSignal() {
    return iree_hal_semaphore_wait(semaphore_, 1,
                                   iree_make_timeout_ns(kTimeoutNs),
                                   IREE_ASYNC_WAIT_FLAG_NONE);
  }

  iree_task_executor_t* executor_ = nullptr;
  iree_hal_allocator_t* device_allocator_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  iree_hal_device_group_t* device_group_ = nullptr;
  iree_hal_semaphore_t* semaphore_ = nullptr;
};

TEST_P(LocalTaskStandaloneTest, HostCallSignals) {
  IREE_ASSERT_OK(QueueHostCall(SucceedingCall));
  IREE_EXPECT_OK(WaitForSignal());
}

TEST_P(LocalTaskStandaloneTest, FailedHostCallFailsSignal) {
  IREE_ASSERT_OK(QueueHostCall(FailingCall));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, WaitForSignal());
}

TEST_P(LocalTaskStandaloneTest, BarrierSignals) {
  uint64_t value = 1;
  iree_hal_semaphore_list_t signal_list = {1, &semaphore_, &value};
  IREE_ASSERT_OK(iree_hal_device_queue_barrier(
      device_, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(),
      signal_list, IREE_HAL_EXECUTE_FLAG_NONE));
  IREE_EXPECT_OK(WaitForSignal());
}

// Freed memory is reused through the default pool without frontier tracking.
TEST_P(LocalTaskStandaloneTest, AllocaReusesFreedMemory) {
  iree_hal_buffer_params_t params = {};
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  for (uint64_t round = 0; round < 2; ++round) {
    uint64_t allocated = 2 * round + 1;
    iree_hal_semaphore_list_t alloca_signal = {1, &semaphore_, &allocated};
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(iree_hal_device_queue_alloca(
        device_, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(),
        alloca_signal, /*pool=*/nullptr, params, /*allocation_size=*/256,
        IREE_HAL_ALLOCA_FLAG_NONE, &buffer));
    uint64_t freed = allocated + 1;
    iree_hal_semaphore_list_t dealloca_wait = {1, &semaphore_, &allocated};
    iree_hal_semaphore_list_t dealloca_signal = {1, &semaphore_, &freed};
    IREE_ASSERT_OK(iree_hal_device_queue_dealloca(
        device_, IREE_HAL_QUEUE_AFFINITY_ANY, dealloca_wait, dealloca_signal,
        buffer, IREE_HAL_DEALLOCA_FLAG_NONE));
    iree_hal_buffer_release(buffer);
    IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore_, freed,
                                           iree_make_timeout_ns(kTimeoutNs),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
  }
}

bool NeverReached(void* user_data, iree_async_axis_t axis, uint64_t epoch) {
  return false;
}

// A block whose death frontier names another queue can only be reused after a
// frontier wait, which a device without a tracker cannot perform.
TEST_P(LocalTaskStandaloneTest, ForeignFrontierWaitNeedsTracker) {
  if (GetParam()) GTEST_SKIP() << "grouped devices can wait on frontiers";
  iree_async_proactor_t* proactor = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_get(proactor_pool_, 0, &proactor));
  iree_hal_slab_provider_t* slab_provider = nullptr;
  IREE_ASSERT_OK(iree_hal_cpu_slab_provider_create(iree_allocator_system(),
                                                   &slab_provider));
  iree_async_notification_t* notification = nullptr;
  IREE_ASSERT_OK(iree_async_notification_create(
      proactor, IREE_ASYNC_NOTIFICATION_FLAG_NONE, &notification));
  // One block, so the block freed with the frontier is the only one.
  iree_hal_fixed_block_pool_options_t options = {};
  options.block_allocator_options.block_size = 256;
  options.block_allocator_options.block_count = 1;
  options.block_allocator_options.frontier_capacity = 2;
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_fixed_block_pool_create(
      options, slab_provider, notification,
      iree_hal_pool_epoch_query_t{NeverReached, nullptr},
      iree_allocator_system(), &pool));

  iree_hal_pool_reservation_t reservation;
  iree_hal_pool_acquire_info_t info;
  iree_hal_pool_acquire_result_t result;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservation(
      pool, 64, 16, /*requester_frontier=*/nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_NONE, &reservation, &info, &result));
  iree_async_single_frontier_t death_frontier;
  iree_async_single_frontier_initialize(
      &death_frontier, iree_async_axis_make_queue(1, 0, 7, 0), /*epoch=*/1);
  iree_hal_pool_release_reservation(
      pool, &reservation,
      iree_async_single_frontier_as_const_frontier(&death_frontier));

  iree_hal_buffer_params_t params = {};
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  uint64_t value = 1;
  iree_hal_semaphore_list_t signal_list = {1, &semaphore_, &value};
  iree_hal_buffer_t* buffer = nullptr;
  iree_status_t status = iree_hal_device_queue_alloca(
      device_, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(),
      signal_list, pool, params, /*allocation_size=*/64,
      IREE_HAL_ALLOCA_FLAG_ALLOW_POOL_WAIT_FRONTIER, &buffer);
  if (iree_status_is_ok(status)) status = WaitForSignal();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, status);
  iree_hal_buffer_release(buffer);

  // The failed request released its reservation: the block is reusable again.
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservation(
      pool, 64, 16, /*requester_frontier=*/nullptr,
      IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER, &reservation, &info,
      &result));
  EXPECT_EQ(result, IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT);
  iree_hal_pool_release_reservation(pool, &reservation, info.wait_frontier);

  iree_hal_pool_release(pool);
  iree_async_notification_release(notification);
  iree_hal_slab_provider_release(slab_provider);
}

INSTANTIATE_TEST_SUITE_P(Grouping, LocalTaskStandaloneTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Grouped" : "Standalone";
                         });

}  // namespace
