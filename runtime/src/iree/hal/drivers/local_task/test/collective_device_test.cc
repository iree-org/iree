// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Two local-task devices of one in-process collective world, sharing an
// executor with ONE worker: a recording that waits on its peer must yield
// that worker to other work instead of holding it.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_task/task_device.h"
#include "iree/hal/local/collective_channel.h"
#include "iree/hal/local/collective_round.h"
#include "iree/hal/local/collective_world.h"
#include "iree/task/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_duration_t kTimeoutNs = 10ll * 1000 * 1000 * 1000;

class LocalTaskCollectiveTest : public ::testing::Test {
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
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
    iree_hal_task_device_params_t params;
    iree_hal_task_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_ASSERT_OK(iree_hal_task_device_create(
          IREE_SV("local-task"), &params, 1, &executor_, 0, nullptr,
          device_allocator_, &create_params, iree_allocator_system(),
          &devices_[rank]));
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
    iree_task_executor_release(executor_);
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

  // Submits |command_buffer| on |rank| signalling |semaphore| to 1.
  void Submit(int32_t rank, iree_hal_command_buffer_t* command_buffer,
              iree_hal_semaphore_t* semaphore) {
    uint64_t value = 1;
    iree_hal_semaphore_list_t signal = {1, &semaphore, &value};
    IREE_ASSERT_OK(iree_hal_device_queue_execute(
        devices_[rank], IREE_HAL_QUEUE_AFFINITY_ANY,
        iree_hal_semaphore_list_empty(), signal, command_buffer,
        iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE));
  }

  // Submits |command_buffer| on |rank| waiting for |semaphore| to reach
  // |value| - 1 and signalling it to |value|.
  void SubmitAfter(int32_t rank, iree_hal_command_buffer_t* command_buffer,
                   iree_hal_semaphore_t* semaphore, uint64_t value) {
    uint64_t wait_value = value - 1;
    iree_hal_semaphore_list_t wait = {1, &semaphore, &wait_value};
    iree_hal_semaphore_list_t signal = {1, &semaphore, &value};
    IREE_ASSERT_OK(iree_hal_device_queue_execute(
        devices_[rank], IREE_HAL_QUEUE_AFFINITY_ANY, wait, signal,
        command_buffer, iree_hal_buffer_binding_table_empty(),
        IREE_HAL_EXECUTE_FLAG_NONE));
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

  iree_hal_semaphore_t* Semaphore(int32_t rank) {
    iree_hal_semaphore_t* semaphore = nullptr;
    IREE_CHECK_OK(iree_hal_semaphore_create(
        devices_[rank], IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
    return semaphore;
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

  // Fails rank 0's all-reduce on the default group before it runs; rank 1,
  // already waiting in the round, fails with rank 0's status.
  void FailRankZeroAllReduce() {
    iree_hal_buffer_t* send0 = Buffer({1, 2, 3});
    iree_hal_buffer_t* recv0 = Buffer({0, 0, 0});
    iree_hal_buffer_t* send1 = Buffer({10, 20, 30});
    iree_hal_buffer_t* recv1 = Buffer({0, 0, 0});
    iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 3);
    iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 3);
    iree_hal_semaphore_t* gate0 = Semaphore(0);
    iree_hal_semaphore_t* reduced0 = Semaphore(0);
    iree_hal_semaphore_t* reduced1 = Semaphore(1);
    Submit(1, reduce1, reduced1);
    uint64_t gate_value = 1;
    uint64_t signal_value = 1;
    iree_hal_semaphore_list_t wait = {1, &gate0, &gate_value};
    iree_hal_semaphore_list_t signal = {1, &reduced0, &signal_value};
    IREE_ASSERT_OK(iree_hal_device_queue_execute(
        devices_[0], IREE_HAL_QUEUE_AFFINITY_ANY, wait, signal, reduce0,
        iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE));
    iree_hal_semaphore_fail(gate0,
                            iree_make_status(IREE_STATUS_DATA_LOSS, "rank 0"));
    iree_status_t status =
        iree_hal_semaphore_wait(reduced1, 1, iree_make_timeout_ns(kTimeoutNs),
                                IREE_ASYNC_WAIT_FLAG_NONE);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_DATA_LOSS);
    iree_status_free(status);
    iree_hal_semaphore_release(gate0);
    iree_hal_semaphore_release(reduced0);
    iree_hal_semaphore_release(reduced1);
    iree_hal_command_buffer_release(reduce0);
    iree_hal_command_buffer_release(reduce1);
  }

  // Runs an all-reduce of {1, 2} and {10, 20} over |channels| and expects both
  // ranks to receive {11, 22}.
  void ExpectAllReduce(const std::array<iree_hal_channel_t*, 2>& channels) {
    std::array<iree_hal_buffer_t*, 2> recv = {};
    std::array<iree_hal_command_buffer_t*, 2> reduce = {};
    std::array<iree_hal_semaphore_t*, 2> reduced = {};
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_hal_buffer_t* send =
          Buffer(rank == 0 ? std::vector<int32_t>({1, 2})
                           : std::vector<int32_t>({10, 20}));
      recv[rank] = Buffer({0, 0});
      reduce[rank] =
          AllReduce(rank, send, recv[rank], 2,
                    IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, channels[rank]);
      reduced[rank] = Semaphore(rank);
      Submit(rank, reduce[rank], reduced[rank]);
    }
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_EXPECT_OK(iree_hal_semaphore_wait(reduced[rank], 1,
                                             iree_make_timeout_ns(kTimeoutNs),
                                             IREE_ASYNC_WAIT_FLAG_NONE));
      EXPECT_EQ(Read(recv[rank], 2), std::vector<int32_t>({11, 22}));
      iree_hal_semaphore_release(reduced[rank]);
      iree_hal_command_buffer_release(reduce[rank]);
    }
  }

  // Records an in-place all-reduce of {1, 2} on each of |channels| in turn,
  // each in its own region and buffer.
  iree_hal_command_buffer_t* AllReduceInTurn(
      int32_t rank, const std::vector<iree_hal_channel_t*>& channels) {
    iree_hal_command_buffer_t* command_buffer = nullptr;
    IREE_CHECK_OK(iree_hal_command_buffer_create(
        devices_[rank], IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_ANY, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        &command_buffer));
    IREE_CHECK_OK(iree_hal_command_buffer_begin(command_buffer));
    iree_hal_collective_op_t op;
    op.packed = 0;
    op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
    op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
    op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
    for (size_t i = 0; i < channels.size(); ++i) {
      if (i > 0) {
        IREE_CHECK_OK(iree_hal_command_buffer_execution_barrier(
            command_buffer, IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
            IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
            IREE_HAL_EXECUTION_BARRIER_FLAG_NONE, 0, nullptr, 0, nullptr));
      }
      iree_hal_buffer_t* buffer = Buffer({1, 2});
      IREE_CHECK_OK(iree_hal_command_buffer_collective(
          command_buffer, channels[i], op, 0,
          iree_hal_make_buffer_ref(buffer, 0, 2 * sizeof(int32_t)),
          iree_hal_make_buffer_ref(buffer, 0, 2 * sizeof(int32_t)), 2));
    }
    IREE_CHECK_OK(iree_hal_command_buffer_end(command_buffer));
    return command_buffer;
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

  iree_task_executor_t* executor_ = nullptr;
  iree_hal_allocator_t* device_allocator_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_local_collective_world_t* world_ = nullptr;
  std::array<iree_hal_device_t*, 2> devices_ = {};
  std::array<iree_hal_device_group_t*, 2> device_groups_ = {};
  std::array<iree_hal_channel_provider_t*, 2> providers_ = {};
  std::array<iree_hal_channel_t*, 2> channels_ = {};
  std::vector<iree_hal_buffer_t*> buffers_;
};

TEST_F(LocalTaskCollectiveTest, SharedWorkerAsyncProgress) {
  iree_hal_buffer_t* send0 = Buffer({1, 2, 3, 4});
  iree_hal_buffer_t* recv0 = Buffer({0, 0, 0, 0});
  iree_hal_buffer_t* send1 = Buffer({10, 20, 30, 40});
  iree_hal_buffer_t* recv1 = Buffer({0, 0, 0, 0});
  iree_hal_buffer_t* filled = Buffer({0, 0, 0, 0, 0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 4);
  iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 4);
  iree_hal_command_buffer_t* fill0 = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      devices_[0], IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      IREE_HAL_COMMAND_CATEGORY_ANY, IREE_HAL_QUEUE_AFFINITY_ANY, 0, &fill0));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(fill0));
  const int32_t pattern = 7;
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer(
      fill0, iree_hal_make_buffer_ref(filled, 0, 6 * sizeof(int32_t)), &pattern,
      sizeof(pattern), IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(fill0));
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_t* fill_done = Semaphore(0);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);

  // Rank 0 starts its all-reduce and then independent work on the same
  // device; with one worker the fill runs only if the waiting recording
  // yields.
  Submit(0, reduce0, reduced0);
  Submit(0, fill0, fill_done);
  IREE_ASSERT_OK(iree_hal_semaphore_wait(fill_done, 1,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(Read(filled, 6), std::vector<int32_t>(6, 7));
  uint64_t value = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(reduced0, &value));
  EXPECT_EQ(value, 0u);

  // Rank 1 arrives; both complete.
  Submit(1, reduce1, reduced1);
  IREE_ASSERT_OK(iree_hal_semaphore_wait(reduced0, 1,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(reduced1, 1,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(Read(recv0, 4), std::vector<int32_t>({11, 22, 33, 44}));
  EXPECT_EQ(Read(recv1, 4), std::vector<int32_t>({11, 22, 33, 44}));

  iree_hal_semaphore_release(reduced0);
  iree_hal_semaphore_release(fill_done);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_command_buffer_release(reduce1);
  iree_hal_command_buffer_release(fill0);
}

// Rank 1 fails before submitting: rank 0's waiting submission fails with the
// recorded status and teardown completes.
TEST_F(LocalTaskCollectiveTest, AbortWaitingPeer) {
  iree_hal_buffer_t* send0 = Buffer({1, 2});
  iree_hal_buffer_t* recv0 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 2);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  Submit(0, reduce0, reduced0);
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  iree_status_t status = iree_hal_semaphore_wait(
      reduced0, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(iree_status_code(status), IREE_STATUS_DEADLINE_EXCEEDED);
  iree_status_free(status);
  EXPECT_EQ(Read(recv0, 2), std::vector<int32_t>({0, 0}));
  iree_hal_semaphore_release(reduced0);
  iree_hal_command_buffer_release(reduce0);
}

// Rank 0's submission fails before reaching its all-reduce: rank 1, already
// waiting in the round, fails with rank 0's status.
TEST_F(LocalTaskCollectiveTest, FailedSubmissionAbortsPeers) {
  iree_hal_buffer_t* send0 = Buffer({1, 2, 3});
  iree_hal_buffer_t* recv0 = Buffer({0, 0, 0});
  iree_hal_buffer_t* send1 = Buffer({10, 20, 30});
  iree_hal_buffer_t* recv1 = Buffer({0, 0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 3);
  iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 3);
  iree_hal_semaphore_t* gate0 = Semaphore(0);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);

  Submit(1, reduce1, reduced1);
  uint64_t gate_value = 1;
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t wait = {1, &gate0, &gate_value};
  iree_hal_semaphore_list_t signal = {1, &reduced0, &signal_value};
  IREE_ASSERT_OK(iree_hal_device_queue_execute(
      devices_[0], IREE_HAL_QUEUE_AFFINITY_ANY, wait, signal, reduce0,
      iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE));
  iree_hal_semaphore_fail(gate0,
                          iree_make_status(IREE_STATUS_DATA_LOSS, "rank 0"));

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

// A failed submission fails only the group it records: a group both ranks
// joined earlier still runs.
TEST_F(LocalTaskCollectiveTest,
       UnrelatedGroupStaysUsableAfterFailedSubmission) {
  std::array<iree_hal_channel_t*, 2> unrelated = {Channel(0, "unrelated"),
                                                  Channel(1, "unrelated")};
  FailRankZeroAllReduce();
  ExpectAllReduce(unrelated);
  for (iree_hal_channel_t* channel : unrelated) {
    iree_hal_channel_release(channel);
  }
}

// A failed submission does not retire its participant: both ranks form a new
// group and run in it.
TEST_F(LocalTaskCollectiveTest, FreshGroupWorksAfterFailedSubmission) {
  FailRankZeroAllReduce();
  std::array<iree_hal_channel_t*, 2> fresh = {Channel(0, "fresh"),
                                              Channel(1, "fresh")};
  ExpectAllReduce(fresh);
  for (iree_hal_channel_t* channel : fresh) {
    iree_hal_channel_release(channel);
  }
}

// Releasing the devices while rank 0 still waits on rank 1 aborts the waiting
// collective, so queue teardown completes instead of hanging or freeing state
// the transport still references.
TEST_F(LocalTaskCollectiveTest, TeardownWithWaitingPeer) {
  iree_hal_buffer_t* send0 = Buffer({1, 2});
  iree_hal_buffer_t* recv0 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce0 = AllReduce(0, send0, recv0, 2);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  Submit(0, reduce0, reduced0);
  iree_hal_semaphore_release(reduced0);
  iree_hal_command_buffer_release(reduce0);
  // TearDown releases the devices.
}

// One reusable command buffer per rank, replayed twice in place: each replay
// posts a fresh round, so the second doubles the first's sums.
TEST_F(LocalTaskCollectiveTest, ReplayRunsTwoRounds) {
  iree_hal_buffer_t* data0 = Buffer({1, 2, 3});
  iree_hal_buffer_t* data1 = Buffer({10, 20, 30});
  iree_hal_command_buffer_t* reduce0 =
      AllReduce(0, data0, data0, 3, IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT);
  iree_hal_command_buffer_t* reduce1 =
      AllReduce(1, data1, data1, 3, IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT);
  iree_hal_semaphore_t* timeline0 = Semaphore(0);
  iree_hal_semaphore_t* timeline1 = Semaphore(1);
  for (uint64_t value = 1; value <= 2; ++value) {
    SubmitAfter(0, reduce0, timeline0, value);
    SubmitAfter(1, reduce1, timeline1, value);
  }
  IREE_ASSERT_OK(iree_hal_semaphore_wait(timeline0, 2,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(timeline1, 2,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(Read(data0, 3), std::vector<int32_t>({22, 44, 66}));
  EXPECT_EQ(Read(data1, 3), std::vector<int32_t>({22, 44, 66}));
  iree_hal_semaphore_release(timeline0);
  iree_hal_semaphore_release(timeline1);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_command_buffer_release(reduce1);
}

// R1 = {C0; barrier; C1} and R2 = {C2} share each rank's channel. The order
// C0, C1, C2 holds only because R2 waits on R1's completion; C0 and C2 carry
// identical metadata, so a mismatched pairing would surface as wrong sums.
TEST_F(LocalTaskCollectiveTest, OrderedRecordingsKeepPairing) {
  struct Rank {
    iree_hal_buffer_t* c0;
    iree_hal_buffer_t* c1;
    iree_hal_buffer_t* c2;
  };
  Rank ranks[2] = {
      {Buffer({1, 2}), Buffer({3, 4, 5}), Buffer({6, 7})},
      {Buffer({10, 20}), Buffer({30, 40, 50}), Buffer({60, 70})},
  };
  iree_hal_command_buffer_t* r1[2] = {};
  iree_hal_command_buffer_t* r2[2] = {};
  for (int32_t rank = 0; rank < 2; ++rank) {
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        devices_[rank], IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_ANY, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        &r1[rank]));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(r1[rank]));
    iree_hal_collective_op_t op;
    op.packed = 0;
    op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
    op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
    op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
    IREE_ASSERT_OK(iree_hal_command_buffer_collective(
        r1[rank], channels_[rank], op, 0,
        iree_hal_make_buffer_ref(ranks[rank].c0, 0, 2 * sizeof(int32_t)),
        iree_hal_make_buffer_ref(ranks[rank].c0, 0, 2 * sizeof(int32_t)), 2));
    IREE_ASSERT_OK(iree_hal_command_buffer_execution_barrier(
        r1[rank], IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
        IREE_HAL_EXECUTION_BARRIER_FLAG_NONE, 0, nullptr, 0, nullptr));
    IREE_ASSERT_OK(iree_hal_command_buffer_collective(
        r1[rank], channels_[rank], op, 0,
        iree_hal_make_buffer_ref(ranks[rank].c1, 0, 3 * sizeof(int32_t)),
        iree_hal_make_buffer_ref(ranks[rank].c1, 0, 3 * sizeof(int32_t)), 3));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(r1[rank]));
    r2[rank] = AllReduce(rank, ranks[rank].c2, ranks[rank].c2, 2);
  }

  // Rank 1 starts only after the gate opens, so rank 0's R1 parks in C0.
  iree_hal_semaphore_t* gate = Semaphore(1);
  iree_hal_semaphore_t* timelines[2] = {Semaphore(0), Semaphore(1)};
  SubmitAfter(0, r1[0], timelines[0], 1);
  SubmitAfter(0, r2[0], timelines[0], 2);
  uint64_t gate_value = 1;
  uint64_t r1_value = 1;
  iree_hal_semaphore_list_t gate_wait = {1, &gate, &gate_value};
  iree_hal_semaphore_list_t r1_signal = {1, &timelines[1], &r1_value};
  IREE_ASSERT_OK(iree_hal_device_queue_execute(
      devices_[1], IREE_HAL_QUEUE_AFFINITY_ANY, gate_wait, r1_signal, r1[1],
      iree_hal_buffer_binding_table_empty(), IREE_HAL_EXECUTE_FLAG_NONE));
  SubmitAfter(1, r2[1], timelines[1], 2);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate, 1, /*frontier=*/nullptr));

  for (iree_hal_semaphore_t* timeline : timelines) {
    IREE_ASSERT_OK(iree_hal_semaphore_wait(timeline, 2,
                                           iree_make_timeout_ns(kTimeoutNs),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
  }
  for (const Rank& rank : ranks) {
    EXPECT_EQ(Read(rank.c0, 2), std::vector<int32_t>({11, 22}));
    EXPECT_EQ(Read(rank.c1, 3), std::vector<int32_t>({33, 44, 55}));
    EXPECT_EQ(Read(rank.c2, 2), std::vector<int32_t>({66, 77}));
  }
  iree_hal_semaphore_release(gate);
  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_hal_semaphore_release(timelines[rank]);
    iree_hal_command_buffer_release(r1[rank]);
    iree_hal_command_buffer_release(r2[rank]);
  }
}

// Destroying rank 0's device aborts its participant: rank 1's later all-reduce
// fails instead of waiting for a rank that is gone.
TEST_F(LocalTaskCollectiveTest, DestroyedPeerFailsLaterRounds) {
  iree_hal_buffer_t* send1 = Buffer({1, 2});
  iree_hal_buffer_t* recv1 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce1 = AllReduce(1, send1, recv1, 2);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);
  DestroyDevice(0);
  Submit(1, reduce1, reduced1);
  iree_status_t status = iree_hal_semaphore_wait(
      reduced1, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_CANCELLED);
  iree_status_free(status);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce1);
}

iree_hal_collective_op_t AllReduceSum() {
  iree_hal_collective_op_t op;
  op.packed = 0;
  op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
  op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
  op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
  return op;
}

void OnReady(void* user_data, iree_status_t status) {
  *static_cast<iree_status_code_t*>(user_data) = iree_status_code(status);
  iree_status_free(status);
}

// Rank 0's submission fails after its all-reduce on group "first" completed:
// that group fails too, while both ranks can still form a fresh group.
TEST_F(LocalTaskCollectiveTest, FailedSubmissionFailsItsCompletedGroup) {
  std::array<iree_hal_channel_t*, 2> first = {Channel(0, "first"),
                                              Channel(1, "first")};
  iree_hal_channel_t* failed = Channel(0, "failed");
  iree_hal_local_collective_channel_abort(
      failed, iree_make_status(IREE_STATUS_ABORTED, "failed group"));
  iree_hal_command_buffer_t* reduce0 = AllReduceInTurn(0, {first[0], failed});
  iree_hal_buffer_t* recv1 = Buffer({0, 0});
  iree_hal_command_buffer_t* reduce1 =
      AllReduce(1, Buffer({10, 20}), recv1, 2,
                IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, first[1]);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);
  Submit(1, reduce1, reduced1);
  Submit(0, reduce0, reduced0);
  IREE_EXPECT_OK(iree_hal_semaphore_wait(reduced1, 1,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(Read(recv1, 2), std::vector<int32_t>({11, 22}));
  iree_status_t status = iree_hal_semaphore_wait(
      reduced0, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_ABORTED);
  iree_status_free(status);

  std::vector<int32_t> send = {1, 2};
  std::vector<int32_t> recv(2, 0);
  iree_status_code_t later = IREE_STATUS_UNKNOWN;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      first[1], AllReduceSum(), 0,
      iree_make_byte_span(send.data(), send.size() * sizeof(int32_t)),
      iree_make_byte_span(recv.data(), recv.size() * sizeof(int32_t)), 2,
      OnReady, &later, &request));
  EXPECT_EQ(later, IREE_STATUS_ABORTED);
  iree_hal_local_collective_request_release(request);

  std::array<iree_hal_channel_t*, 2> fresh = {Channel(0, "fresh"),
                                              Channel(1, "fresh")};
  ExpectAllReduce(fresh);
  for (iree_hal_channel_t* channel : fresh) iree_hal_channel_release(channel);

  iree_hal_semaphore_release(reduced0);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_command_buffer_release(reduce1);
  iree_hal_channel_release(failed);
  for (iree_hal_channel_t* channel : first) iree_hal_channel_release(channel);
}

// Rank 0's failed recording holds a channel of another world after the failing
// region: that group fails, and the other world's participant stays usable.
TEST_F(LocalTaskCollectiveTest, FailedSubmissionFailsForeignChannelGroup) {
  iree_hal_local_collective_world_t* other_world = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_world_create(iree_allocator_system(),
                                                        &other_world));
  std::array<iree_hal_channel_provider_t*, 2> other_providers = {};
  std::array<iree_hal_channel_t*, 2> foreign = {};
  iree_hal_channel_params_t params = {};
  params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
  params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
  for (int32_t rank = 0; rank < 2; ++rank) {
    IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
        other_world, rank, 2, iree_allocator_system(), &other_providers[rank]));
    IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
        other_providers[rank], params, iree_allocator_system(),
        &foreign[rank]));
  }
  iree_hal_channel_t* failed = Channel(0, "failed");
  iree_hal_local_collective_channel_abort(
      failed, iree_make_status(IREE_STATUS_ABORTED, "failed group"));
  iree_hal_command_buffer_t* reduce0 = AllReduceInTurn(0, {failed, foreign[0]});
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  Submit(0, reduce0, reduced0);
  iree_status_t status = iree_hal_semaphore_wait(
      reduced0, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_ABORTED);
  iree_status_free(status);

  std::vector<int32_t> send = {1, 2};
  std::vector<int32_t> recv(2, 0);
  iree_status_code_t peer = IREE_STATUS_UNKNOWN;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      foreign[1], AllReduceSum(), 0,
      iree_make_byte_span(send.data(), send.size() * sizeof(int32_t)),
      iree_make_byte_span(recv.data(), recv.size() * sizeof(int32_t)), 2,
      OnReady, &peer, &request));
  EXPECT_EQ(peer, IREE_STATUS_ABORTED);
  iree_hal_local_collective_request_release(request);

  iree_hal_channel_t* fresh = nullptr;
  params.group = iree_make_cstring_view("fresh");
  IREE_EXPECT_OK(iree_hal_local_collective_channel_create_from_provider(
      other_providers[0], params, iree_allocator_system(), &fresh));
  iree_hal_channel_release(fresh);

  iree_hal_semaphore_release(reduced0);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_channel_release(failed);
  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_hal_channel_release(foreign[rank]);
    iree_hal_channel_provider_release(other_providers[rank]);
  }
  iree_hal_local_collective_world_release(other_world);
}

// Rank 0's recording completes an all-reduce with rank 1, so it is in flight,
// then waits in a group of another world whose peer never arrives. Destroying
// rank 0's device cancels that group, so queue teardown completes; the other
// world's provider stays usable.
TEST_F(LocalTaskCollectiveTest, TeardownCancelsForeignChannelGroup) {
  iree_hal_local_collective_world_t* other_world = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_world_create(iree_allocator_system(),
                                                        &other_world));
  iree_hal_channel_provider_t* other_provider = nullptr;
  IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
      other_world, 0, 2, iree_allocator_system(), &other_provider));
  iree_hal_channel_params_t params = {};
  params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
  params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
  iree_hal_channel_t* foreign = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
      other_provider, params, iree_allocator_system(), &foreign));

  iree_hal_command_buffer_t* reduce0 =
      AllReduceInTurn(0, {channels_[0], foreign});
  iree_hal_command_buffer_t* reduce1 =
      AllReduce(1, Buffer({10, 20}), Buffer({0, 0}), 2);
  iree_hal_semaphore_t* reduced0 = Semaphore(0);
  iree_hal_semaphore_t* reduced1 = Semaphore(1);
  Submit(0, reduce0, reduced0);
  Submit(1, reduce1, reduced1);
  IREE_ASSERT_OK(iree_hal_semaphore_wait(reduced1, 1,
                                         iree_make_timeout_ns(kTimeoutNs),
                                         IREE_ASYNC_WAIT_FLAG_NONE));

  std::atomic<bool> destroyed = false;
  std::thread destroyer([&]() {
    DestroyDevice(0);
    destroyed = true;
  });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::nanoseconds(kTimeoutNs);
  while (!destroyed && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const bool returned = destroyed;
  if (!returned) {
    iree_hal_local_collective_world_abort(
        other_world,
        iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED, "timeout"));
  }
  destroyer.join();
  EXPECT_TRUE(returned) << "device teardown waits on the foreign group";
  iree_status_t status = iree_hal_semaphore_wait(
      reduced0, 1, iree_make_timeout_ns(kTimeoutNs), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_CANCELLED);
  iree_status_free(status);

  iree_hal_semaphore_release(reduced0);
  iree_hal_semaphore_release(reduced1);
  iree_hal_command_buffer_release(reduce0);
  iree_hal_command_buffer_release(reduce1);
  iree_hal_channel_release(foreign);
  iree_hal_channel_t* fresh = nullptr;
  params.group = iree_make_cstring_view("fresh");
  IREE_EXPECT_OK(iree_hal_local_collective_channel_create_from_provider(
      other_provider, params, iree_allocator_system(), &fresh));
  iree_hal_channel_release(fresh);
  iree_hal_channel_provider_release(other_provider);
  iree_hal_local_collective_world_release(other_world);
}

}  // namespace
