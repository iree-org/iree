// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Two local-sync devices of one in-process collective world. local-sync runs
// submissions on the submitting thread, so each rank submits from its own host
// thread and blocks in the collective until its peer arrives.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_device.h"
#include "iree/hal/local/collective_channel.h"
#include "iree/hal/local/collective_world.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_duration_t kTimeoutNs = 10ll * 1000 * 1000 * 1000;

class LocalSyncCollectiveTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("heap"), iree_allocator_system(), iree_allocator_system(),
        &device_allocator_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool_));
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
    iree_hal_sync_device_params_t params;
    iree_hal_sync_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_ASSERT_OK(iree_hal_sync_device_create(
          IREE_SV("local-sync"), &params, &create_params, 0, nullptr,
          device_allocator_, iree_allocator_system(), &devices_[rank]));
    }
    // A device group assigns each queue its frontier axis. One group per rank
    // lets a test destroy one rank's device alone.
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_async_frontier_tracker_t* frontier_tracker = nullptr;
      IREE_ASSERT_OK(iree_async_frontier_tracker_create(
          iree_async_frontier_tracker_options_default(),
          iree_allocator_system(), &frontier_tracker));
      iree_hal_device_group_builder_t builder;
      iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
      iree_async_frontier_tracker_release(frontier_tracker);
      IREE_ASSERT_OK(
          iree_hal_device_group_builder_add_device(&builder, devices_[rank]));
      IREE_ASSERT_OK(iree_hal_device_group_builder_finalize(
          &builder, iree_allocator_system(), &device_groups_[rank]));
    }
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
          world_, rank, 2, iree_allocator_system(), &providers_[rank]));
      iree_hal_device_replace_channel_provider(devices_[rank],
                                               providers_[rank]);
      iree_hal_channel_params_t channel_params = {};
      channel_params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
      channel_params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
      IREE_ASSERT_OK(iree_hal_channel_create(devices_[rank],
                                             IREE_HAL_QUEUE_AFFINITY_ANY,
                                             channel_params, &channels_[rank]));
    }
  }

  void TearDown() override {
    for (iree_hal_buffer_t* buffer : buffers_) iree_hal_buffer_release(buffer);
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_hal_channel_release(channels_[rank]);
      iree_hal_device_release(devices_[rank]);
      iree_hal_device_group_release(device_groups_[rank]);
      iree_hal_channel_provider_release(providers_[rank]);
    }
    iree_hal_local_collective_world_release(world_);
    iree_async_proactor_pool_release(proactor_pool_);
    iree_hal_allocator_release(device_allocator_);
  }

  iree_hal_buffer_t* Buffer(const std::vector<int32_t>& contents) {
    iree_hal_buffer_params_t params = {};
    params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
    params.type =
        IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_VISIBLE;
    iree_hal_buffer_t* buffer = nullptr;
    IREE_CHECK_OK(iree_hal_allocator_allocate_buffer(
        device_allocator_, params, contents.size() * sizeof(int32_t), &buffer));
    IREE_CHECK_OK(iree_hal_buffer_map_write(buffer, 0, contents.data(),
                                            contents.size() * sizeof(int32_t)));
    buffers_.push_back(buffer);
    return buffer;
  }

  std::vector<int32_t> Read(iree_hal_buffer_t* buffer, size_t count) {
    std::vector<int32_t> contents(count);
    IREE_CHECK_OK(iree_hal_buffer_map_read(buffer, 0, contents.data(),
                                           count * sizeof(int32_t)));
    return contents;
  }

  iree_hal_semaphore_t* Semaphore(int32_t rank) {
    iree_hal_semaphore_t* semaphore = nullptr;
    IREE_CHECK_OK(iree_hal_semaphore_create(
        devices_[rank], IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
    return semaphore;
  }

  // Submits |command_buffer| on |rank| signalling |semaphore| to 1. Blocks
  // until the submission has run.
  iree_status_t Submit(int32_t rank, iree_hal_command_buffer_t* command_buffer,
                       iree_hal_semaphore_t* semaphore) {
    uint64_t value = 1;
    iree_hal_semaphore_list_t signal = {1, &semaphore, &value};
    return iree_hal_device_queue_execute(
        devices_[rank], IREE_HAL_QUEUE_AFFINITY_ANY,
        iree_hal_semaphore_list_empty(), signal, command_buffer,
        iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE);
  }

  // Releases |rank|'s device and channel before TearDown.
  void DestroyDevice(int32_t rank) {
    iree_hal_channel_release(channels_[rank]);
    channels_[rank] = nullptr;
    iree_hal_device_release(devices_[rank]);
    devices_[rank] = nullptr;
    iree_hal_device_group_release(device_groups_[rank]);
    device_groups_[rank] = nullptr;
  }

  // Creates a channel for |rank| in the group named |group|.
  iree_hal_channel_t* Channel(int32_t rank, const char* group) {
    iree_hal_channel_params_t params = {};
    params.group = iree_make_cstring_view(group);
    params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
    params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
    iree_hal_channel_t* channel = nullptr;
    IREE_CHECK_OK(iree_hal_channel_create(
        devices_[rank], IREE_HAL_QUEUE_AFFINITY_ANY, params, &channel));
    return channel;
  }

  // Runs |submit| on its own thread. If it has not returned within the
  // timeout, fails the world so the thread returns, and reports false.
  bool RunWithin(std::function<void()> submit) {
    std::atomic<bool> done = false;
    std::thread thread([&] {
      submit();
      done = true;
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::nanoseconds(kTimeoutNs);
    while (!done && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool returned = done;
    if (!returned) {
      iree_hal_local_collective_world_abort(
          world_, iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED, "timeout"));
    }
    thread.join();
    return returned;
  }

  // Records an all-reduce of |count| i32 elements from |send| into |recv| on
  // |channel|, or on |rank|'s default channel.
  iree_hal_command_buffer_t* AllReduce(
      int32_t rank, iree_hal_buffer_t* send, iree_hal_buffer_t* recv,
      size_t count,
      iree_hal_command_buffer_mode_t mode =
          IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      iree_hal_channel_t* channel = nullptr) {
    iree_hal_command_buffer_t* command_buffer = nullptr;
    IREE_CHECK_OK(iree_hal_command_buffer_create(
        devices_[rank], mode, IREE_HAL_COMMAND_CATEGORY_ANY,
        IREE_HAL_QUEUE_AFFINITY_ANY, 0, &command_buffer));
    IREE_CHECK_OK(iree_hal_command_buffer_begin(command_buffer));
    iree_hal_collective_op_t op;
    op.packed = 0;
    op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
    op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
    op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
    IREE_CHECK_OK(iree_hal_command_buffer_collective(
        command_buffer, channel ? channel : channels_[rank], op, 0,
        iree_hal_make_buffer_ref(send, 0, count * sizeof(int32_t)),
        iree_hal_make_buffer_ref(recv, 0, count * sizeof(int32_t)), count));
    IREE_CHECK_OK(iree_hal_command_buffer_end(command_buffer));
    return command_buffer;
  }

  iree_hal_allocator_t* device_allocator_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_local_collective_world_t* world_ = nullptr;
  std::array<iree_hal_device_t*, 2> devices_ = {};
  std::array<iree_hal_device_group_t*, 2> device_groups_ = {};
  std::array<iree_hal_channel_provider_t*, 2> providers_ = {};
  std::array<iree_hal_channel_t*, 2> channels_ = {};
  std::vector<iree_hal_buffer_t*> buffers_;
};

TEST_F(LocalSyncCollectiveTest, TwoThreadAllReduce) {
  iree_hal_buffer_t* send0 = Buffer({1, 2, 3, 4, 5});
  iree_hal_buffer_t* recv0 = Buffer({0, 0, 0, 0, 0});
  iree_hal_buffer_t* send1 = Buffer({10, 20, 30, 40, 50});
  iree_hal_buffer_t* recv1 = Buffer({0, 0, 0, 0, 0});
  std::array<iree_hal_command_buffer_t*, 2> reduces = {
      AllReduce(0, send0, recv0, 5), AllReduce(1, send1, recv1, 5)};
  std::array<iree_hal_semaphore_t*, 2> reduced = {Semaphore(0), Semaphore(1)};

  std::array<iree_status_t, 2> submitted = {iree_ok_status(), iree_ok_status()};
  std::vector<std::thread> threads;
  for (int32_t rank = 0; rank < 2; ++rank) {
    threads.emplace_back([&, rank] {
      submitted[rank] = Submit(rank, reduces[rank], reduced[rank]);
    });
  }
  for (std::thread& thread : threads) thread.join();
  for (int32_t rank = 0; rank < 2; ++rank) {
    IREE_EXPECT_OK(submitted[rank]);
    IREE_EXPECT_OK(iree_hal_semaphore_wait(reduced[rank], 1,
                                           iree_make_timeout_ns(kTimeoutNs),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
  }
  EXPECT_EQ(Read(recv0, 5), std::vector<int32_t>({11, 22, 33, 44, 55}));
  EXPECT_EQ(Read(recv1, 5), std::vector<int32_t>({11, 22, 33, 44, 55}));

  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_hal_semaphore_release(reduced[rank]);
    iree_hal_command_buffer_release(reduces[rank]);
  }
}

// Rank 1 fails while rank 0 blocks in its all-reduce: rank 0's submission
// fails with that status and its thread returns.
TEST_F(LocalSyncCollectiveTest, AbortWaitingPeer) {
  iree_hal_buffer_t* send0 = Buffer({1, 2});
  iree_hal_buffer_t* recv0 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 2);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);

  iree_status_t submitted = iree_ok_status();
  std::thread thread([&] { submitted = Submit(0, reduce0, reduced0); });
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  thread.join();
  iree_status_ignore(submitted);
  iree_status_t status = iree_hal_semaphore_wait(
      reduced0, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_ABORTED);
  iree_status_free(status);
  EXPECT_EQ(Read(recv0, 2), std::vector<int32_t>({0, 0}));

  iree_hal_semaphore_release(reduced0);
  iree_hal_command_buffer_release(reduce0);
}

// Rank 0's submission fails before reaching its all-reduce: rank 1, blocked in
// the round on its own thread, returns and fails with rank 0's status.
TEST_F(LocalSyncCollectiveTest, FailedSubmissionAbortsPeers) {
  iree_hal_buffer_t* send0 = Buffer({1, 2, 3});
  iree_hal_buffer_t* recv0 = Buffer({0, 0, 0});
  iree_hal_buffer_t* send1 = Buffer({10, 20, 30});
  iree_hal_buffer_t* recv1 = Buffer({0, 0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 3);
  iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 3);
  iree_hal_semaphore_t* gate0 = Semaphore(0);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);

  iree_status_t submitted1 = iree_ok_status();
  std::thread thread([&] { submitted1 = Submit(1, reduce1, reduced1); });
  iree_hal_semaphore_fail(gate0,
                          iree_make_status(IREE_STATUS_DATA_LOSS, "rank 0"));
  uint64_t gate_value = 1;
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t wait = {1, &gate0, &gate_value};
  iree_hal_semaphore_list_t signal = {1, &reduced0, &signal_value};
  iree_status_ignore(iree_hal_device_queue_execute(
      devices_[0], IREE_HAL_QUEUE_AFFINITY_ANY, wait, signal, reduce0,
      iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE));
  thread.join();
  iree_status_ignore(submitted1);

  iree_status_t status = iree_hal_semaphore_wait(
      reduced1, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_DATA_LOSS);
  iree_status_free(status);
  EXPECT_EQ(Read(recv1, 3), std::vector<int32_t>({0, 0, 0}));

  iree_hal_semaphore_release(gate0);
  iree_hal_semaphore_release(reduced0);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_command_buffer_release(reduce1);
}

// Rank 0's inline-hinted command buffer is recorded and replayed at
// submission: its first all-reduce, on a group that already failed, fails the
// replay, and that failure fails the group rank 1 waits in for the second.
TEST_F(LocalSyncCollectiveTest, InlineHintFailureCancelsPeers) {
  iree_hal_buffer_t* send0 = Buffer({1, 2, 3});
  iree_hal_buffer_t* recv0 = Buffer({0, 0, 0});
  iree_hal_buffer_t* send1 = Buffer({10, 20, 30});
  iree_hal_buffer_t* recv1 = Buffer({0, 0, 0});
  iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 3);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);
  iree_hal_channel_t* failed = Channel(0, "failed");
  iree_hal_local_collective_channel_abort(
      failed, iree_make_status(IREE_STATUS_ABORTED, "failed group"));

  iree_hal_command_buffer_t* reduce0 = nullptr;
  iree_status_t submitted0 = iree_ok_status();
  ASSERT_TRUE(RunWithin([&] {
    std::thread thread(
        [&] { iree_status_ignore(Submit(1, reduce1, reduced1)); });
    IREE_CHECK_OK(iree_hal_command_buffer_create(
        devices_[0],
        IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
            IREE_HAL_COMMAND_BUFFER_MODE_ALLOW_INLINE_EXECUTION,
        IREE_HAL_COMMAND_CATEGORY_ANY, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        &reduce0));
    IREE_CHECK_OK(iree_hal_command_buffer_begin(reduce0));
    iree_hal_collective_op_t op;
    op.packed = 0;
    op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
    op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
    op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
    for (iree_hal_channel_t* channel : {failed, channels_[0]}) {
      iree_status_ignore(iree_hal_command_buffer_collective(
          reduce0, channel, op, 0,
          iree_hal_make_buffer_ref(send0, 0, 3 * sizeof(int32_t)),
          iree_hal_make_buffer_ref(recv0, 0, 3 * sizeof(int32_t)), 3));
    }
    iree_status_ignore(iree_hal_command_buffer_end(reduce0));
    submitted0 = Submit(0, reduce0, reduced0);
    thread.join();
  }));

  EXPECT_EQ(iree_status_code(submitted0), IREE_STATUS_ABORTED);
  iree_status_free(submitted0);
  iree_status_t status = iree_hal_semaphore_wait(
      reduced1, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_ABORTED);
  iree_status_free(status);
  EXPECT_EQ(Read(recv1, 3), std::vector<int32_t>({0, 0, 0}));

  iree_hal_semaphore_release(reduced0);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_command_buffer_release(reduce1);
  iree_hal_channel_release(failed);
}

// A failed submission does not retire its participant: both ranks form a new
// group and run in it.
TEST_F(LocalSyncCollectiveTest, FreshGroupWorksAfterFailedSubmission) {
  iree_hal_buffer_t* send0 = Buffer({1, 2});
  iree_hal_buffer_t* recv0 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 2);
  iree_hal_semaphore_t* gate0 = Semaphore(0);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_fail(gate0,
                          iree_make_status(IREE_STATUS_DATA_LOSS, "rank 0"));
  uint64_t gate_value = 1;
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t wait = {1, &gate0, &gate_value};
  iree_hal_semaphore_list_t signal = {1, &reduced0, &signal_value};
  iree_status_ignore(iree_hal_device_queue_execute(
      devices_[0], IREE_HAL_QUEUE_AFFINITY_ANY, wait, signal, reduce0,
      iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE));
  iree_hal_semaphore_release(gate0);
  iree_hal_semaphore_release(reduced0);
  iree_hal_command_buffer_release(reduce0);

  std::array<iree_hal_channel_t*, 2> fresh = {Channel(0, "fresh"),
                                              Channel(1, "fresh")};
  std::array<iree_hal_buffer_t*, 2> recv = {Buffer({0, 0}), Buffer({0, 0})};
  std::array<iree_hal_command_buffer_t*, 2> reduce = {
      AllReduce(0, Buffer({1, 2}), recv[0], 2,
                IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, fresh[0]),
      AllReduce(1, Buffer({10, 20}), recv[1], 2,
                IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, fresh[1])};
  std::array<iree_hal_semaphore_t*, 2> reduced = {Semaphore(0), Semaphore(1)};
  std::array<iree_status_t, 2> submitted = {iree_ok_status(), iree_ok_status()};
  ASSERT_TRUE(RunWithin([&] {
    std::thread thread(
        [&] { submitted[1] = Submit(1, reduce[1], reduced[1]); });
    submitted[0] = Submit(0, reduce[0], reduced[0]);
    thread.join();
  }));
  for (int32_t rank = 0; rank < 2; ++rank) {
    IREE_EXPECT_OK(submitted[rank]);
    EXPECT_EQ(Read(recv[rank], 2), std::vector<int32_t>({11, 22}));
    iree_hal_semaphore_release(reduced[rank]);
    iree_hal_command_buffer_release(reduce[rank]);
    iree_hal_channel_release(fresh[rank]);
  }
}

// Destroying rank 0's device retires its participant: rank 1's later
// all-reduce fails instead of waiting for a rank that is gone.
TEST_F(LocalSyncCollectiveTest, DestroyedPeerFailsLaterRounds) {
  iree_hal_buffer_t* send1 = Buffer({1, 2});
  iree_hal_buffer_t* recv1 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 2);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);
  DestroyDevice(0);
  ASSERT_TRUE(
      RunWithin([&] { iree_status_ignore(Submit(1, reduce1, reduced1)); }));
  iree_status_t status = iree_hal_semaphore_wait(
      reduced1, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_CANCELLED);
  iree_status_free(status);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce1);
}

}  // namespace
