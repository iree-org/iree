// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Queue operations on a local-sync device with and without a device group.
// A standalone device has no frontier tracker and must still signal and fail
// its semaphores.

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_device.h"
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
class LocalSyncStandaloneTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("heap"), iree_allocator_system(), iree_allocator_system(),
        &device_allocator_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool_));
    iree_hal_sync_device_params_t params;
    iree_hal_sync_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    IREE_ASSERT_OK(iree_hal_sync_device_create(
        IREE_SV("local-sync"), &params, &create_params, 0, nullptr,
        device_allocator_, iree_allocator_system(), &device_));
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

  iree_hal_allocator_t* device_allocator_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  iree_hal_device_group_t* device_group_ = nullptr;
  iree_hal_semaphore_t* semaphore_ = nullptr;
};

TEST_P(LocalSyncStandaloneTest, HostCallSignals) {
  IREE_ASSERT_OK(QueueHostCall(SucceedingCall));
  IREE_EXPECT_OK(WaitForSignal());
}

TEST_P(LocalSyncStandaloneTest, FailedHostCallFailsSignal) {
  IREE_ASSERT_OK(QueueHostCall(FailingCall));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, WaitForSignal());
}

TEST_P(LocalSyncStandaloneTest, BarrierSignals) {
  uint64_t value = 1;
  iree_hal_semaphore_list_t signal_list = {1, &semaphore_, &value};
  IREE_ASSERT_OK(iree_hal_device_queue_barrier(
      device_, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(),
      signal_list, IREE_HAL_EXECUTE_FLAG_NONE));
  IREE_EXPECT_OK(WaitForSignal());
}

// Queue-ordered allocation and free complete without frontier tracking.
TEST_P(LocalSyncStandaloneTest, AllocaReusesFreedMemory) {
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

INSTANTIATE_TEST_SUITE_P(Grouping, LocalSyncStandaloneTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Grouped" : "Standalone";
                         });

}  // namespace
