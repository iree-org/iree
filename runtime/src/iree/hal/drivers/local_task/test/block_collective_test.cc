// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "iree/base/threading/thread.h"
#include "iree/hal/drivers/local_task/block_builder.h"
#include "iree/hal/drivers/local_task/block_command_ops.h"
#include "iree/hal/drivers/local_task/block_isa.h"
#include "iree/hal/drivers/local_task/block_processor.h"
#include "iree/hal/local/collective_channel.h"
#include "iree/hal/local/local_executable.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

iree_hal_collective_op_t AllReduceSum() {
  iree_hal_collective_op_t op;
  op.packed = 0;
  op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
  op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
  op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
  return op;
}

// Returns an error code.
int KernelFail(
    const iree_hal_executable_environment_v0_t* environment,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const iree_hal_executable_workgroup_state_v0_t* workgroup_state) {
  return -1;
}

void SetDirect(iree_hal_cmd_fixup_t* fixup, void* data,
               iree_device_size_t length) {
  fixup->host_ptr = data;
  fixup->offset = 0;
  fixup->length = length;
  fixup->slot = 0;
  fixup->flags = IREE_HAL_CMD_FIXUP_FLAG_NONE;
}

// One participant: a recording and the context executing it.
struct Rank {
  iree_hal_cmd_block_builder_t builder;
  iree_hal_cmd_block_recording_t recording = {};
  iree_hal_cmd_block_processor_context_t* context = nullptr;
};

class BlockCollectiveTest : public ::testing::Test {
 protected:
  static constexpr iree_host_size_t kBlockSize = 4096;

  void SetUp() override {
    memset(&mock_executable_, 0, sizeof(mock_executable_));
    iree_arena_block_pool_initialize(kBlockSize, iree_allocator_system(),
                                     &block_pool_);
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_hal_channel_params_t params = {};
      params.rank = rank;
      params.count = 2;
      IREE_ASSERT_OK(iree_hal_local_collective_channel_create(
          world_, params, &participants_[rank], iree_allocator_system(),
          &channels_[rank]));
      iree_hal_cmd_block_builder_initialize(&block_pool_,
                                            &ranks_[rank].builder);
      IREE_ASSERT_OK(iree_hal_cmd_block_builder_begin(&ranks_[rank].builder));
    }
  }

  void TearDown() override {
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_hal_cmd_block_processor_context_free(ranks_[rank].context,
                                                iree_allocator_system());
      iree_hal_cmd_block_recording_release(&ranks_[rank].recording);
      iree_hal_cmd_block_builder_deinitialize(&ranks_[rank].builder);
      iree_hal_channel_release(channels_[rank]);
    }
    iree_hal_local_collective_world_release(world_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  void RecordAllReduce(int32_t rank, std::vector<int32_t>& send,
                       std::vector<int32_t>& recv, uint64_t element_count) {
    iree_hal_cmd_fixup_t* fixups = nullptr;
    iree_hal_cmd_build_token_t token;
    IREE_ASSERT_OK(iree_hal_cmd_build_collective(
        &ranks_[rank].builder, channels_[rank], AllReduceSum(), 0,
        element_count, /*has_send=*/true, /*has_recv=*/true, &fixups, &token));
    SetDirect(&fixups[0], send.data(), send.size() * sizeof(int32_t));
    SetDirect(&fixups[1], recv.data(), recv.size() * sizeof(int32_t));
  }

  void RecordFill(int32_t rank, std::vector<uint32_t>& target) {
    iree_hal_cmd_fixup_t* fixups = nullptr;
    iree_hal_cmd_build_token_t token;
    const uint32_t pattern = 0xA5A5A5A5u;
    IREE_ASSERT_OK(iree_hal_cmd_build_fill(
        &ranks_[rank].builder, target.size() * sizeof(uint32_t), &pattern,
        sizeof(pattern), &fixups, &token));
    SetDirect(&fixups[0], target.data(), target.size() * sizeof(uint32_t));
  }

  // Records a one-tile dispatch whose kernel fails.
  void RecordFailingDispatch(int32_t rank) {
    iree_hal_cmd_dispatch_t* dispatch = nullptr;
    iree_hal_cmd_fixup_t* fixups = nullptr;
    IREE_ASSERT_OK(iree_hal_cmd_block_builder_append_cmd(
        &ranks_[rank].builder, IREE_HAL_CMD_DISPATCH, IREE_HAL_CMD_FLAG_NONE,
        iree_host_align(offsetof(iree_hal_cmd_dispatch_t, constants), 8),
        /*fixup_count=*/0, /*binding_count=*/0, /*tile_count=*/1,
        (void**)&dispatch, &fixups));
    dispatch->function = KernelFail;
    dispatch->executable = &mock_executable_;
    dispatch->workgroup_size[0] = 1;
    dispatch->workgroup_size[1] = 1;
    dispatch->workgroup_size[2] = 1;
    dispatch->params.direct.workgroup_count[0] = 1;
    dispatch->params.direct.workgroup_count[1] = 1;
    dispatch->params.direct.workgroup_count[2] = 1;
    dispatch->tile_count = 1;
    dispatch->tiles_per_reservation = 1;
  }

  void Barrier(int32_t rank) {
    IREE_ASSERT_OK(iree_hal_cmd_block_builder_barrier(&ranks_[rank].builder));
  }

  void Finish(int32_t rank, uint32_t worker_count = 2) {
    IREE_ASSERT_OK(iree_hal_cmd_block_builder_end(&ranks_[rank].builder,
                                                  &ranks_[rank].recording));
    IREE_ASSERT_OK(iree_hal_cmd_block_processor_context_allocate(
        &ranks_[rank].recording, /*binding_table=*/NULL,
        /*binding_table_length=*/0, worker_count, iree_allocator_system(),
        &ranks_[rank].context));
  }

  // Drains |rank| once; returns true when its recording completed.
  bool DrainOnce(int32_t rank) {
    iree_hal_cmd_block_processor_drain_result_t result;
    Drain(rank, &result);
    return result.completed;
  }

  void Drain(int32_t rank,
             iree_hal_cmd_block_processor_drain_result_t* out_result) {
    iree_hal_cmd_block_processor_worker_context_t worker_context = {
        /*.worker_index=*/0,
        /*.processor_id=*/0,
        /*.local_memory=*/iree_byte_span_empty(),
    };
    iree_hal_cmd_block_processor_drain(ranks_[rank].context, &worker_context,
                                       &worker_states_[rank], out_result);
  }

  // Runs each rank's drain loop on its own thread until both complete.
  void RunBoth() {
    std::array<std::thread, 2> threads;
    for (int32_t rank = 0; rank < 2; ++rank) {
      threads[rank] = std::thread([this, rank]() {
        while (!DrainOnce(rank)) iree_thread_yield();
      });
    }
    for (auto& thread : threads) thread.join();
  }

  // Runs each rank's drain loop on |thread_count| threads, each a distinct
  // worker of a |thread_count|-worker context, until both complete.
  void RunBothOnWorkers(uint32_t thread_count) {
    std::vector<std::thread> threads;
    std::vector<iree_hal_cmd_block_processor_worker_state_t> states(
        2 * thread_count);
    for (int32_t rank = 0; rank < 2; ++rank) {
      for (uint32_t worker = 0; worker < thread_count; ++worker) {
        threads.emplace_back([this, rank, worker, &states, thread_count]() {
          iree_hal_cmd_block_processor_worker_context_t worker_context = {
              /*.worker_index=*/worker,
              /*.processor_id=*/0,
              /*.local_memory=*/iree_byte_span_empty(),
          };
          iree_hal_cmd_block_processor_drain_result_t result;
          do {
            iree_hal_cmd_block_processor_drain(
                ranks_[rank].context, &worker_context,
                &states[rank * thread_count + worker], &result);
          } while (!result.completed);
        });
      }
    }
    for (auto& thread : threads) thread.join();
  }

  iree_hal_local_executable_t mock_executable_;
  iree_arena_block_pool_t block_pool_;
  iree_hal_local_collective_world_t* world_ = nullptr;
  std::array<int, 2> participants_ = {};
  std::array<iree_hal_channel_t*, 2> channels_ = {};
  std::array<Rank, 2> ranks_;
  std::array<iree_hal_cmd_block_processor_worker_state_t, 2> worker_states_ =
      {};
};

TEST_F(BlockCollectiveTest, TwoRankAllReduce) {
  std::vector<int32_t> send0 = {1, 2, 3, 4};
  std::vector<int32_t> send1 = {10, 20, 30, 40};
  std::vector<int32_t> recv0(4, 0);
  std::vector<int32_t> recv1(4, 0);
  RecordAllReduce(0, send0, recv0, 4);
  RecordAllReduce(1, send1, recv1, 4);
  Finish(0);
  Finish(1);
  RunBoth();
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
  EXPECT_EQ(recv0, std::vector<int32_t>({11, 22, 33, 44}));
  EXPECT_EQ(recv1, recv0);
}

// Rank 0's fill shares a region with its collective: it completes while the
// collective waits for rank 1, and the region ends only after both.
TEST_F(BlockCollectiveTest, IndependentWorkProceedsWhileWaiting) {
  std::vector<int32_t> send0 = {5, 6};
  std::vector<int32_t> send1 = {7, 8};
  std::vector<int32_t> recv0(2, 0);
  std::vector<int32_t> recv1(2, 0);
  std::vector<uint32_t> filled(32, 0);
  RecordAllReduce(0, send0, recv0, 2);
  RecordFill(0, filled);
  RecordAllReduce(1, send1, recv1, 2);
  Finish(0);
  Finish(1);
  for (int i = 0; i < 8; ++i) {
    EXPECT_FALSE(DrainOnce(0));
  }
  EXPECT_EQ(filled, std::vector<uint32_t>(32, 0xA5A5A5A5u));
  EXPECT_EQ(recv0, std::vector<int32_t>(2, 0));
  RunBoth();
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
  EXPECT_EQ(recv0, std::vector<int32_t>({12, 14}));
}

TEST_F(BlockCollectiveTest, MismatchFailsBothRanks) {
  std::vector<int32_t> send0(4, 1);
  std::vector<int32_t> send1(4, 1);
  std::vector<int32_t> recv0(4, 0);
  std::vector<int32_t> recv1(4, 0);
  RecordAllReduce(0, send0, recv0, 4);
  RecordAllReduce(1, send1, recv1, 3);
  Finish(0);
  Finish(1);
  RunBoth();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
}

// With one worker per context, both ranks run on one thread: a drain that only
// waits on its peer yields with external_wait instead of finishing in one call.
TEST_F(BlockCollectiveTest, OneWorkerYieldsToItsPeer) {
  std::vector<int32_t> send0 = {1, 2};
  std::vector<int32_t> send1 = {3, 4};
  std::vector<int32_t> recv0(2, 0);
  std::vector<int32_t> recv1(2, 0);
  RecordAllReduce(0, send0, recv0, 2);
  RecordAllReduce(1, send1, recv1, 2);
  Finish(0, /*worker_count=*/1);
  Finish(1, /*worker_count=*/1);
  iree_hal_cmd_block_processor_drain_result_t result;
  Drain(0, &result);
  EXPECT_FALSE(result.completed);
  Drain(0, &result);
  EXPECT_FALSE(result.completed);
  EXPECT_TRUE(result.external_wait);
  std::array<bool, 2> completed = {false, false};
  for (int i = 0; i < 64 && !(completed[0] && completed[1]); ++i) {
    for (int32_t rank = 0; rank < 2; ++rank) {
      if (!completed[rank]) completed[rank] = DrainOnce(rank);
    }
  }
  ASSERT_TRUE(completed[0] && completed[1]);
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
  EXPECT_EQ(recv0, std::vector<int32_t>({4, 6}));
  EXPECT_EQ(recv1, std::vector<int32_t>({4, 6}));
}

// A command fails while rank 0's collective in the same region waits on rank
// 1: the context stays open until the posted collective retires.
TEST_F(BlockCollectiveTest, ErrorWaitsForPostedCollective) {
  std::vector<int32_t> send0 = {1, 2, 3};
  std::vector<int32_t> send1 = {10, 20, 30};
  std::vector<int32_t> recv0(3, 0);
  std::vector<int32_t> recv1(3, 0);
  RecordAllReduce(0, send0, recv0, 3);
  RecordFailingDispatch(0);
  RecordAllReduce(1, send1, recv1, 3);
  Finish(0);
  Finish(1);
  iree_hal_cmd_block_processor_drain_result_t result;
  for (int i = 0; i < 4; ++i) {
    Drain(0, &result);
    EXPECT_FALSE(result.completed);
  }
  EXPECT_TRUE(result.external_wait);
  RunBoth();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INTERNAL,
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
  EXPECT_EQ(recv1, std::vector<int32_t>({11, 22, 33}));
}

// A failed collective ends the recording: the region after it never runs.
TEST_F(BlockCollectiveTest, FailedCollectiveSkipsLaterRegions) {
  std::vector<int32_t> send0(4, 1);
  std::vector<int32_t> send1(4, 1);
  std::vector<int32_t> recv0(4, 0);
  std::vector<int32_t> recv1(4, 0);
  std::vector<uint32_t> filled(16, 0);
  RecordAllReduce(0, send0, recv0, 4);
  Barrier(0);
  RecordFill(0, filled);
  RecordAllReduce(1, send1, recv1, 3);
  Finish(0);
  Finish(1);
  RunBoth();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
  EXPECT_EQ(filled, std::vector<uint32_t>(16, 0));
}

// Two collectives in one region pair with their peers' in command order, even
// when several workers race to post them.
TEST_F(BlockCollectiveTest, TwoCollectivesInOneRegionKeepOrder) {
  std::vector<int32_t> a0 = {1, 2, 3, 4};
  std::vector<int32_t> b0 = {100, 200, 300, 400};
  std::vector<int32_t> a1 = {5, 6, 7, 8};
  std::vector<int32_t> b1 = {500, 600, 700, 800};
  std::vector<int32_t> ra0(4, 0), rb0(4, 0), ra1(4, 0), rb1(4, 0);
  RecordAllReduce(0, a0, ra0, 4);
  RecordAllReduce(0, b0, rb0, 4);
  RecordAllReduce(1, a1, ra1, 4);
  RecordAllReduce(1, b1, rb1, 4);
  Finish(0, /*worker_count=*/4);
  Finish(1, /*worker_count=*/4);
  RunBothOnWorkers(4);
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[0].context));
  IREE_EXPECT_OK(
      iree_hal_cmd_block_processor_context_consume_result(ranks_[1].context));
  EXPECT_EQ(ra0, std::vector<int32_t>({6, 8, 10, 12}));
  EXPECT_EQ(rb0, std::vector<int32_t>({600, 800, 1000, 1200}));
  EXPECT_EQ(ra1, ra0);
  EXPECT_EQ(rb1, rb0);
}

}  // namespace
