// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "iree/hal/local/collective_channel.h"
#include "iree/hal/local/collective_round.h"
#include "iree/hal/local/collective_world_internal.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

struct Completion {
  bool done = false;
  iree_status_code_t code = IREE_STATUS_UNKNOWN;
};

void OnReady(void* user_data, iree_status_t status) {
  auto* completion = static_cast<Completion*>(user_data);
  completion->done = true;
  completion->code = iree_status_code(status);
  iree_status_free(status);
}

iree_hal_collective_op_t AllReduceSum() {
  iree_hal_collective_op_t op;
  op.packed = 0;
  op.kind = IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE;
  op.reduction = IREE_HAL_COLLECTIVE_REDUCTION_SUM;
  op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
  return op;
}

class CollectiveAbortTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
          world_, rank, 2, iree_allocator_system(), &providers_[rank]));
      iree_hal_channel_params_t params = {};
      params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
      params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
      IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
          providers_[rank], params, iree_allocator_system(), &channels_[rank]));
    }
  }
  void TearDown() override {
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_hal_channel_release(channels_[rank]);
      iree_hal_channel_provider_release(providers_[rank]);
    }
    iree_hal_local_collective_world_release(world_);
  }

  iree_hal_local_collective_world_t* world_ = nullptr;
  std::array<iree_hal_channel_provider_t*, 2> providers_ = {};
  std::array<iree_hal_channel_t*, 2> channels_ = {};
};

// Participant 1 fails before reaching its collective: participant 0's waiting
// request completes with the recorded failure, as does later work.
TEST_F(CollectiveAbortTest, AbortWaitingPeer) {
  std::vector<int32_t> send = {1, 2};
  std::vector<int32_t> recv(2, 0);
  Completion waiting;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], AllReduceSum(), 0,
      iree_make_byte_span(send.data(), send.size() * sizeof(int32_t)),
      iree_make_byte_span(recv.data(), recv.size() * sizeof(int32_t)), 2,
      OnReady, &waiting, &request));
  EXPECT_FALSE(waiting.done);
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  EXPECT_TRUE(waiting.done);
  EXPECT_EQ(waiting.code, IREE_STATUS_ABORTED);
  EXPECT_EQ(recv, std::vector<int32_t>(2, 0));
  iree_hal_local_collective_request_release(request);

  Completion later;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], AllReduceSum(), 0,
      iree_make_byte_span(send.data(), send.size() * sizeof(int32_t)),
      iree_make_byte_span(recv.data(), recv.size() * sizeof(int32_t)), 2,
      OnReady, &later, &request));
  EXPECT_TRUE(later.done);
  EXPECT_EQ(later.code, IREE_STATUS_ABORTED);
  iree_hal_local_collective_request_release(request);
}

// Runs one all-reduce of {1, 2} from each rank of |channels| and returns the
// completion of each rank.
std::array<Completion, 2> RunAllReduce(
    const std::array<iree_hal_channel_t*, 2>& channels,
    std::array<std::vector<int32_t>, 2>& buffers) {
  std::array<Completion, 2> completions;
  std::array<iree_hal_local_collective_request_t*, 2> requests = {};
  for (int32_t rank = 0; rank < 2; ++rank) {
    buffers[rank] = {1, 2};
    IREE_CHECK_OK(iree_hal_local_collective_post(
        channels[rank], AllReduceSum(), 0,
        iree_make_byte_span(buffers[rank].data(), 2 * sizeof(int32_t)),
        iree_make_byte_span(buffers[rank].data(), 2 * sizeof(int32_t)), 2,
        OnReady, &completions[rank], &requests[rank]));
  }
  for (iree_hal_local_collective_request_t* request : requests) {
    if (iree_hal_local_collective_request_is_owner(request)) {
      while (!iree_hal_local_collective_execute(request, 16)) {
      }
    }
    iree_hal_local_collective_request_release(request);
  }
  return completions;
}

// A channel abort fails its own group only and records no participant: an
// unrelated group still runs, and the same key forms a fresh group once every
// handle on the failed one is released.
TEST_F(CollectiveAbortTest, ChannelAbortFailsOnlyItsGroup) {
  std::array<iree_hal_channel_t*, 2> unrelated = {};
  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_hal_channel_params_t params = {};
    params.group = iree_make_cstring_view("unrelated");
    params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
    params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
    IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
        providers_[rank], params, iree_allocator_system(), &unrelated[rank]));
  }

  std::vector<int32_t> send = {1, 2};
  std::vector<int32_t> recv(2, 0);
  Completion waiting;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], AllReduceSum(), 0,
      iree_make_byte_span(send.data(), send.size() * sizeof(int32_t)),
      iree_make_byte_span(recv.data(), recv.size() * sizeof(int32_t)), 2,
      OnReady, &waiting, &request));
  iree_hal_local_collective_channel_abort(
      channels_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  EXPECT_TRUE(waiting.done);
  EXPECT_EQ(waiting.code, IREE_STATUS_ABORTED);
  EXPECT_EQ(recv, std::vector<int32_t>(2, 0));
  iree_hal_local_collective_request_release(request);

  std::array<std::vector<int32_t>, 2> buffers;
  std::array<Completion, 2> completions = RunAllReduce(unrelated, buffers);
  for (int32_t rank = 0; rank < 2; ++rank) {
    EXPECT_EQ(completions[rank].code, IREE_STATUS_OK);
    EXPECT_EQ(buffers[rank], std::vector<int32_t>({2, 4}));
    iree_hal_channel_release(unrelated[rank]);
  }

  const uint64_t failed_group =
      iree_hal_local_collective_channel_group_id(channels_[0]);
  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_hal_channel_release(channels_[rank]);
    channels_[rank] = nullptr;
  }
  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_hal_channel_params_t params = {};
    params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
    params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
    IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
        providers_[rank], params, iree_allocator_system(), &channels_[rank]));
  }
  EXPECT_NE(iree_hal_local_collective_channel_group_id(channels_[0]),
            failed_group);
  completions = RunAllReduce(channels_, buffers);
  for (int32_t rank = 0; rank < 2; ++rank) {
    EXPECT_EQ(completions[rank].code, IREE_STATUS_OK);
    EXPECT_EQ(buffers[rank], std::vector<int32_t>({2, 4}));
  }
}

// A rank blocked in a split wakes with the failure of its absent peer.
TEST_F(CollectiveAbortTest, AbortPendingSplit) {
  iree_status_t split_status = iree_ok_status();
  iree_hal_channel_t* split = nullptr;
  std::thread waiter([&]() {
    split_status =
        iree_hal_channel_split(channels_[0], /*color=*/0,
                               /*key=*/0, IREE_HAL_CHANNEL_FLAG_NONE, &split);
  });
  // The abort is correct whether it lands before or after the waiter arrives.
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  waiter.join();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, split_status);
  EXPECT_EQ(split, nullptr);
}

// Aborting the world fails every group, including one created afterwards.
TEST_F(CollectiveAbortTest, AbortWorld) {
  iree_hal_local_collective_world_abort(
      world_, iree_make_status(IREE_STATUS_CANCELLED, "shutting down"));
  std::vector<int32_t> buffer(2, 0);
  Completion completion;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], AllReduceSum(), 0,
      iree_make_byte_span(buffer.data(), buffer.size() * sizeof(int32_t)),
      iree_make_byte_span(buffer.data(), buffer.size() * sizeof(int32_t)), 2,
      OnReady, &completion, &request));
  EXPECT_TRUE(completion.done);
  EXPECT_EQ(completion.code, IREE_STATUS_CANCELLED);
  iree_hal_local_collective_request_release(request);
  iree_hal_channel_t* channel = nullptr;
  iree_hal_channel_params_t params = {};
  params.group = iree_make_cstring_view("late");
  params.rank = 0;
  params.count = 2;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_CANCELLED,
      iree_hal_local_collective_channel_create(
          world_, params, providers_[0], iree_allocator_system(), &channel));
}

// The split record is freed once its arrived ranks depart, even though the
// aborted rank never arrives.
TEST_F(CollectiveAbortTest, AbortSplitAfterArrival) {
  iree_status_t split_status = iree_ok_status();
  iree_hal_channel_t* split = nullptr;
  std::thread waiter([&]() {
    split_status =
        iree_hal_channel_split(channels_[0], /*color=*/0,
                               /*key=*/0, IREE_HAL_CHANNEL_FLAG_NONE, &split);
  });
  for (bool arrived = false; !arrived;) {
    iree_slim_mutex_lock(&world_->mutex);
    arrived = world_->splits != nullptr;
    iree_slim_mutex_unlock(&world_->mutex);
    if (!arrived) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  waiter.join();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, split_status);
  iree_hal_channel_t* late = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_channel_split(channels_[1], 0, 0, IREE_HAL_CHANNEL_FLAG_NONE,
                             &late));
  iree_slim_mutex_lock(&world_->mutex);
  EXPECT_EQ(world_->splits, nullptr);
  iree_slim_mutex_unlock(&world_->mutex);
}

// After an abort the owner's next execute completes every participant.
TEST_F(CollectiveAbortTest, OwnerCompletesAbortedRound) {
  std::vector<int32_t> buffer0(2, 1);
  std::vector<int32_t> buffer1(2, 1);
  Completion completion0;
  Completion completion1;
  iree_hal_local_collective_request_t* request0 = nullptr;
  iree_hal_local_collective_request_t* request1 = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], AllReduceSum(), 0,
      iree_make_byte_span(buffer0.data(), 2 * sizeof(int32_t)),
      iree_make_byte_span(buffer0.data(), 2 * sizeof(int32_t)), 2, OnReady,
      &completion0, &request0));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], AllReduceSum(), 0,
      iree_make_byte_span(buffer1.data(), 2 * sizeof(int32_t)),
      iree_make_byte_span(buffer1.data(), 2 * sizeof(int32_t)), 2, OnReady,
      &completion1, &request1));
  ASSERT_TRUE(iree_hal_local_collective_request_is_owner(request1));
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  EXPECT_TRUE(iree_hal_local_collective_execute(request1, 16));
  EXPECT_EQ(completion0.code, IREE_STATUS_ABORTED);
  EXPECT_EQ(completion1.code, IREE_STATUS_ABORTED);
  EXPECT_EQ(buffer0, std::vector<int32_t>(2, 1));
  iree_hal_local_collective_request_release(request0);
  iree_hal_local_collective_request_release(request1);
}

// A send drained after an abort reports the abort and publishes nothing.
TEST_F(CollectiveAbortTest, SendAfterAbortFails) {
  std::vector<int32_t> payload(4, 3);
  Completion completion;
  iree_hal_local_collective_request_t* request = nullptr;
  iree_hal_collective_op_t op;
  op.packed = 0;
  op.kind = IREE_HAL_COLLECTIVE_KIND_SEND;
  op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], op, /*target=*/1,
      iree_make_byte_span(payload.data(), 4 * sizeof(int32_t)),
      iree_byte_span_empty(), 4, OnReady, &completion, &request));
  iree_hal_local_collective_world_abort(
      world_, iree_make_status(IREE_STATUS_CANCELLED, "shutting down"));
  while (!iree_hal_local_collective_execute(request, 16)) {
  }
  EXPECT_TRUE(completion.done);
  EXPECT_EQ(completion.code, IREE_STATUS_CANCELLED);
  iree_hal_local_collective_request_release(request);
}

// An unmatched send left at teardown is freed with its group.
TEST_F(CollectiveAbortTest, UnmatchedSendAtTeardown) {
  std::vector<int32_t> payload = {1, 2, 3};
  Completion completion;
  iree_hal_local_collective_request_t* request = nullptr;
  iree_hal_collective_op_t op;
  op.packed = 0;
  op.kind = IREE_HAL_COLLECTIVE_KIND_SEND;
  op.element_type = IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], op, /*target=*/1,
      iree_make_byte_span(payload.data(), 3 * sizeof(int32_t)),
      iree_byte_span_empty(), 3, OnReady, &completion, &request));
  while (!iree_hal_local_collective_execute(request, 16)) {
  }
  EXPECT_EQ(completion.code, IREE_STATUS_OK);
  iree_hal_local_collective_request_release(request);
  // TearDown releases the channels and the world with the message unmatched.
}

class CollectiveParticipantTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
          world_, rank, 2, iree_allocator_system(), &providers_[rank]));
    }
  }
  void TearDown() override {
    for (int32_t rank = 0; rank < 2; ++rank) {
      iree_hal_channel_release(channels_[rank]);
      iree_hal_channel_provider_release(providers_[rank]);
    }
    iree_hal_local_collective_world_release(world_);
  }
  void Join(int32_t rank) {
    iree_hal_channel_params_t params = {};
    params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
    params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
    IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
        providers_[rank], params, iree_allocator_system(), &channels_[rank]));
  }

  iree_hal_local_collective_world_t* world_ = nullptr;
  std::array<iree_hal_channel_provider_t*, 2> providers_ = {};
  std::array<iree_hal_channel_t*, 2> channels_ = {};
};

// Participant 1 fails before creating its channel: participant 0's waiting
// request completes, and participant 1 can no longer join.
TEST_F(CollectiveParticipantTest, AbortBeforeJoin) {
  Join(0);
  std::vector<int32_t> buffer(2, 1);
  Completion completion;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], AllReduceSum(), 0,
      iree_make_byte_span(buffer.data(), 2 * sizeof(int32_t)),
      iree_make_byte_span(buffer.data(), 2 * sizeof(int32_t)), 2, OnReady,
      &completion, &request));
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  EXPECT_TRUE(completion.done);
  EXPECT_EQ(completion.code, IREE_STATUS_ABORTED);
  iree_hal_local_collective_request_release(request);
  iree_hal_channel_params_t params = {};
  params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
  params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_local_collective_channel_create_from_provider(
          providers_[1], params, iree_allocator_system(), &channels_[1]));
}

// Work in flight keeps a participant's rank after its handle is released: no
// other participant takes it, and an abort still finds the group.
TEST_F(CollectiveParticipantTest, InFlightWorkKeepsTheRank) {
  Join(0);
  Join(1);
  std::vector<int32_t> buffer(2, 1);
  Completion completion;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], AllReduceSum(), 0,
      iree_make_byte_span(buffer.data(), 2 * sizeof(int32_t)),
      iree_make_byte_span(buffer.data(), 2 * sizeof(int32_t)), 2, OnReady,
      &completion, &request));
  iree_hal_channel_release(channels_[1]);
  channels_[1] = nullptr;
  int intruder = 0;
  iree_hal_channel_t* stolen = nullptr;
  iree_hal_channel_params_t params = {};
  params.rank = 1;
  params.count = 2;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      iree_hal_local_collective_channel_create(
          world_, params, &intruder, iree_allocator_system(), &stolen));
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  EXPECT_TRUE(completion.done);
  EXPECT_EQ(completion.code, IREE_STATUS_ABORTED);
  iree_hal_local_collective_request_release(request);
}

// Fails host allocations once armed, leaving earlier ones to succeed.
struct ArmableAllocator {
  int remaining = -1;
  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<ArmableAllocator*>(self);
    if ((command == IREE_ALLOCATOR_COMMAND_MALLOC ||
         command == IREE_ALLOCATOR_COMMAND_CALLOC ||
         command == IREE_ALLOCATOR_COMMAND_REALLOC) &&
        allocator->remaining >= 0 && allocator->remaining-- == 0) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "injected");
    }
    return iree_allocator_system().ctl(nullptr, command, params, inout_ptr);
  }
  iree_allocator_t get() { return {this, Control}; }
};

class CollectiveAllocationFailureTest : public CollectiveParticipantTest {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(
        iree_hal_local_collective_world_create(allocator_.get(), &world_));
    for (int32_t rank = 0; rank < 2; ++rank) {
      IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
          world_, rank, 2, iree_allocator_system(), &providers_[rank]));
    }
  }

  ArmableAllocator allocator_;
};

// A post whose round allocation fails leaves the rank's ordinal unchanged, so
// the next collective still pairs with the peer's.
TEST_F(CollectiveAllocationFailureTest, FailedRoundCreationKeepsTheOrdinal) {
  Join(0);
  Join(1);
  std::vector<int32_t> failed_buffer(2, 0);
  Completion failed_completion;
  iree_hal_local_collective_request_t* failed_request = nullptr;
  // The request allocation succeeds and the round allocation fails.
  allocator_.remaining = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_local_collective_post(
          channels_[0], AllReduceSum(), 0,
          iree_make_byte_span(failed_buffer.data(), 2 * sizeof(int32_t)),
          iree_make_byte_span(failed_buffer.data(), 2 * sizeof(int32_t)), 2,
          OnReady, &failed_completion, &failed_request));
  allocator_.remaining = -1;

  std::array<std::vector<int32_t>, 2> buffers = {std::vector<int32_t>{1, 2},
                                                 std::vector<int32_t>{10, 20}};
  std::array<Completion, 2> completions;
  std::array<iree_hal_local_collective_request_t*, 2> requests = {};
  for (int32_t rank = 0; rank < 2; ++rank) {
    iree_byte_span_t span =
        iree_make_byte_span(buffers[rank].data(), 2 * sizeof(int32_t));
    IREE_ASSERT_OK(iree_hal_local_collective_post(
        channels_[rank], AllReduceSum(), 0, span, span, 2, OnReady,
        &completions[rank], &requests[rank]));
  }
  for (iree_hal_local_collective_request_t* request : requests) {
    if (iree_hal_local_collective_request_is_owner(request)) {
      while (!iree_hal_local_collective_execute(request, 16)) {
      }
    }
  }
  for (int32_t rank = 0; rank < 2; ++rank) {
    EXPECT_TRUE(completions[rank].done) << "rank " << rank;
    EXPECT_EQ(completions[rank].code, IREE_STATUS_OK) << "rank " << rank;
    EXPECT_EQ(buffers[rank], (std::vector<int32_t>{11, 22})) << "rank " << rank;
    iree_hal_local_collective_request_release(requests[rank]);
  }
}

// An abort that cannot record its participant fails the whole world, so the
// participant cannot join later.
TEST_F(CollectiveAllocationFailureTest, UnrecordedAbortFailsTheWorld) {
  allocator_.remaining = 0;
  iree_hal_local_collective_participant_abort(
      providers_[1], iree_make_status(IREE_STATUS_ABORTED, "rank 1 failed"));
  allocator_.remaining = -1;
  iree_hal_channel_params_t params = {};
  params.rank = IREE_HAL_CHANNEL_RANK_DEFAULT;
  params.count = IREE_HAL_CHANNEL_COUNT_DEFAULT;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_local_collective_channel_create_from_provider(
          providers_[1], params, iree_allocator_system(), &channels_[1]));
}

}  // namespace
