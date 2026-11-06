// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/collective_channel.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

iree_hal_channel_params_t MakeParams(const char* group, int32_t rank,
                                     int32_t count) {
  iree_hal_channel_params_t params = {};
  params.group = iree_make_cstring_view(group);
  params.rank = rank;
  params.count = count;
  return params;
}

class CollectiveChannelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
  }
  void TearDown() override { iree_hal_local_collective_world_release(world_); }

  iree_status_t Create(iree_hal_local_collective_world_t* world,
                       iree_hal_channel_params_t params,
                       const void* participant,
                       iree_hal_channel_t** out_channel) {
    return iree_hal_local_collective_channel_create(
        world, params, participant, iree_allocator_system(), out_channel);
  }

  iree_hal_local_collective_world_t* world_ = nullptr;
  int participant0_ = 0;
  int participant1_ = 0;
};

// Reuses a released provider's address so endpoint identity cannot accidentally
// depend on malloc returning different addresses.
class ReusingProviderAllocator {
 public:
  ~ReusingProviderAllocator() {
    iree_allocator_free(iree_allocator_system(), block_);
  }
  iree_allocator_t allocator() { return {this, Ctl}; }

 private:
  static iree_status_t Ctl(void* self, iree_allocator_command_t command,
                           const void* params, void** inout_ptr) {
    auto* allocator = static_cast<ReusingProviderAllocator*>(self);
    if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      allocator->live_ = false;
      *inout_ptr = nullptr;
      return iree_ok_status();
    }
    if (command != IREE_ALLOCATOR_COMMAND_MALLOC &&
        command != IREE_ALLOCATOR_COMMAND_CALLOC) {
      return iree_status_from_code(IREE_STATUS_UNIMPLEMENTED);
    }
    if (allocator->live_) {
      return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    auto* allocation =
        static_cast<const iree_allocator_alloc_params_t*>(params);
    if (!allocator->block_) {
      IREE_RETURN_IF_ERROR(iree_allocator_malloc(iree_allocator_system(),
                                                 allocation->byte_length,
                                                 &allocator->block_));
      allocator->capacity_ = allocation->byte_length;
    }
    if (allocation->byte_length > allocator->capacity_) {
      return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    if (command == IREE_ALLOCATOR_COMMAND_CALLOC) {
      std::memset(allocator->block_, 0, allocation->byte_length);
    }
    allocator->live_ = true;
    *inout_ptr = allocator->block_;
    return iree_ok_status();
  }

  void* block_ = nullptr;
  iree_host_size_t capacity_ = 0;
  bool live_ = false;
};

TEST_F(CollectiveChannelTest, ReusedProviderStorageKeepsParticipantsDistinct) {
  ReusingProviderAllocator allocator;
  iree_hal_channel_provider_t* provider = nullptr;
  IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
      world_, 0, 2, allocator.allocator(), &provider));
  auto params = MakeParams("reused-provider", IREE_HAL_CHANNEL_RANK_DEFAULT,
                           IREE_HAL_CHANNEL_COUNT_DEFAULT);
  iree_hal_channel_t* rank0 = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_channel_create_from_provider(
      provider, params, iree_allocator_system(), &rank0));
  const void* original_address = provider;
  iree_hal_channel_provider_release(provider);

  IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
      world_, 1, 2, allocator.allocator(), &provider));
  EXPECT_EQ(provider, original_address);
  iree_hal_channel_t* rank1 = nullptr;
  IREE_EXPECT_OK(iree_hal_local_collective_channel_create_from_provider(
      provider, params, iree_allocator_system(), &rank1));
  if (rank1) {
    EXPECT_EQ(iree_hal_channel_rank(rank1), 1);
    EXPECT_EQ(iree_hal_local_collective_channel_group_id(rank0),
              iree_hal_local_collective_channel_group_id(rank1));
  }
  iree_hal_channel_release(rank0);
  iree_hal_channel_release(rank1);
  iree_hal_channel_provider_release(provider);
}

TEST_F(CollectiveChannelTest, TwoRanksJoinOneGroup) {
  iree_hal_channel_t* rank0 = nullptr;
  iree_hal_channel_t* rank1 = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &rank0));
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 1, 2), &participant1_, &rank1));
  EXPECT_EQ(iree_hal_channel_rank(rank0), 0);
  EXPECT_EQ(iree_hal_channel_rank(rank1), 1);
  EXPECT_EQ(iree_hal_channel_count(rank1), 2);
  EXPECT_EQ(iree_hal_local_collective_channel_group_id(rank0),
            iree_hal_local_collective_channel_group_id(rank1));
  iree_hal_channel_release(rank0);
  iree_hal_channel_release(rank1);
}

TEST_F(CollectiveChannelTest, CountDisagreementFails) {
  iree_hal_channel_t* rank0 = nullptr;
  iree_hal_channel_t* rank1 = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &rank0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Create(world_, MakeParams("g", 1, 3), &participant1_, &rank1));
  EXPECT_EQ(rank1, nullptr);
  iree_hal_channel_release(rank0);
}

TEST_F(CollectiveChannelTest, TwoParticipantsCannotHoldOneRank) {
  iree_hal_channel_t* first = nullptr;
  iree_hal_channel_t* second = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 1, 2), &participant0_, &first));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ALREADY_EXISTS,
      Create(world_, MakeParams("g", 1, 2), &participant1_, &second));
  iree_hal_channel_release(first);
}

TEST_F(CollectiveChannelTest, RankOutsideCountFails) {
  iree_hal_channel_t* channel = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Create(world_, MakeParams("g", 2, 2), &participant0_, &channel));
}

TEST_F(CollectiveChannelTest, RepeatedHandleSharesEndpoint) {
  iree_hal_channel_t* first = nullptr;
  iree_hal_channel_t* second = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &first));
  IREE_ASSERT_OK(
      Create(world_, MakeParams("g", 0, 2), &participant0_, &second));
  EXPECT_EQ(iree_hal_local_collective_channel_group_id(first),
            iree_hal_local_collective_channel_group_id(second));
  iree_hal_channel_release(first);
  iree_hal_channel_release(second);
}

TEST_F(CollectiveChannelTest, GroupsInDifferentWorldsDoNotCollide) {
  iree_hal_local_collective_world_t* other = nullptr;
  IREE_ASSERT_OK(
      iree_hal_local_collective_world_create(iree_allocator_system(), &other));
  iree_hal_channel_t* here = nullptr;
  iree_hal_channel_t* there = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &here));
  // Rank 0 again, but in another world: no conflict with |here|.
  IREE_ASSERT_OK(Create(other, MakeParams("g", 0, 3), &participant1_, &there));
  EXPECT_EQ(iree_hal_channel_count(there), 3);
  iree_hal_channel_release(here);
  iree_hal_channel_release(there);
  iree_hal_local_collective_world_release(other);
}

TEST_F(CollectiveChannelTest, DistinctGroupKeysAreDistinctGroups) {
  iree_hal_channel_t* a = nullptr;
  iree_hal_channel_t* b = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("a", 0, 2), &participant0_, &a));
  IREE_ASSERT_OK(Create(world_, MakeParams("b", 0, 3), &participant0_, &b));
  EXPECT_NE(iree_hal_local_collective_channel_group_id(a),
            iree_hal_local_collective_channel_group_id(b));
  iree_hal_channel_release(a);
  iree_hal_channel_release(b);
}

// Three ranks split concurrently on their own threads, as the compiler's
// replica-group lowering does: rank 1 opts out and ranks 0 and 2 form a group
// ordered by key, so rank 2 (key 1) becomes local rank 0.
TEST_F(CollectiveChannelTest, SplitRankOrder) {
  std::array<int, 3> participants = {};
  std::array<iree_hal_channel_t*, 3> roots = {};
  for (int32_t rank = 0; rank < 3; ++rank) {
    IREE_ASSERT_OK(Create(world_, MakeParams("g", rank, 3), &participants[rank],
                          &roots[rank]));
  }
  const std::array<int32_t, 3> colors = {0, IREE_HAL_CHANNEL_NO_COLOR, 0};
  const std::array<int32_t, 3> keys = {2, 0, 1};
  std::array<iree_hal_channel_t*, 3> splits = {};
  std::array<iree_status_t, 3> statuses = {};
  std::vector<std::thread> threads;
  for (int32_t rank = 0; rank < 3; ++rank) {
    threads.emplace_back([&, rank]() {
      statuses[rank] =
          iree_hal_channel_split(roots[rank], colors[rank], keys[rank],
                                 IREE_HAL_CHANNEL_FLAG_NONE, &splits[rank]);
    });
  }
  for (auto& thread : threads) thread.join();
  for (int32_t rank = 0; rank < 3; ++rank) IREE_ASSERT_OK(statuses[rank]);

  EXPECT_EQ(splits[1], nullptr);
  ASSERT_NE(splits[0], nullptr);
  ASSERT_NE(splits[2], nullptr);
  EXPECT_EQ(iree_hal_channel_rank(splits[2]), 0);
  EXPECT_EQ(iree_hal_channel_rank(splits[0]), 1);
  EXPECT_EQ(iree_hal_channel_count(splits[0]), 2);
  EXPECT_EQ(iree_hal_local_collective_channel_group_id(splits[0]),
            iree_hal_local_collective_channel_group_id(splits[2]));
  EXPECT_NE(iree_hal_local_collective_channel_group_id(splits[0]),
            iree_hal_local_collective_channel_group_id(roots[0]));

  // A second split matches on its own ordinal: colors {5, 5, 7} give two
  // isolated groups.
  const std::array<int32_t, 3> colors2 = {5, 5, 7};
  std::array<iree_hal_channel_t*, 3> splits2 = {};
  threads.clear();
  for (int32_t rank = 0; rank < 3; ++rank) {
    threads.emplace_back([&, rank]() {
      statuses[rank] =
          iree_hal_channel_split(roots[rank], colors2[rank], /*key=*/0,
                                 IREE_HAL_CHANNEL_FLAG_NONE, &splits2[rank]);
    });
  }
  for (auto& thread : threads) thread.join();
  for (int32_t rank = 0; rank < 3; ++rank) IREE_ASSERT_OK(statuses[rank]);
  EXPECT_EQ(iree_hal_channel_count(splits2[0]), 2);
  EXPECT_EQ(iree_hal_channel_rank(splits2[1]), 1);
  EXPECT_EQ(iree_hal_channel_count(splits2[2]), 1);
  EXPECT_NE(iree_hal_local_collective_channel_group_id(splits2[0]),
            iree_hal_local_collective_channel_group_id(splits2[2]));

  for (int32_t rank = 0; rank < 3; ++rank) {
    iree_hal_channel_release(splits[rank]);
    iree_hal_channel_release(splits2[rank]);
    iree_hal_channel_release(roots[rank]);
  }
}

TEST_F(CollectiveChannelTest, OneParticipantCannotHoldTwoRanks) {
  iree_hal_channel_t* first = nullptr;
  iree_hal_channel_t* second = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &first));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Create(world_, MakeParams("g", 1, 2), &participant0_, &second));
  iree_hal_channel_release(first);
}

// Returns the status code of |request| without waiting.
iree_status_code_t QuerySplit(iree_hal_channel_split_request_t* request) {
  iree_status_code_t code = IREE_STATUS_OK;
  IREE_CHECK_OK(iree_wait_source_query(
      iree_hal_channel_split_request_await(request), &code));
  return code;
}

// One thread posts the split of three ranks in turn: no request completes
// until the last rank posts, and then each takes its subgroup.
TEST_F(CollectiveChannelTest, SplitRequestsCompleteOnOneThread) {
  std::array<int, 3> participants = {};
  std::array<iree_hal_channel_t*, 3> roots = {};
  for (int32_t rank = 0; rank < 3; ++rank) {
    IREE_ASSERT_OK(Create(world_, MakeParams("g", rank, 3), &participants[rank],
                          &roots[rank]));
  }
  const std::array<int32_t, 3> colors = {0, IREE_HAL_CHANNEL_NO_COLOR, 0};
  const std::array<int32_t, 3> keys = {2, 0, 1};
  std::array<iree_hal_channel_split_request_t*, 3> requests = {};
  for (int32_t rank = 0; rank < 3; ++rank) {
    IREE_ASSERT_OK(iree_hal_channel_split_begin(
        roots[rank], colors[rank], keys[rank], IREE_HAL_CHANNEL_FLAG_NONE,
        iree_allocator_system(), &requests[rank]));
    for (int32_t posted = 0; posted <= rank; ++posted) {
      EXPECT_EQ(QuerySplit(requests[posted]),
                rank == 2 ? IREE_STATUS_OK : IREE_STATUS_DEFERRED);
    }
  }
  std::array<iree_hal_channel_t*, 3> splits = {};
  for (int32_t rank = 0; rank < 3; ++rank) {
    IREE_ASSERT_OK(
        iree_hal_channel_split_request_end(requests[rank], &splits[rank]));
    iree_hal_channel_split_request_release(requests[rank]);
  }
  EXPECT_EQ(splits[1], nullptr);
  ASSERT_NE(splits[0], nullptr);
  ASSERT_NE(splits[2], nullptr);
  EXPECT_EQ(iree_hal_channel_rank(splits[2]), 0);
  EXPECT_EQ(iree_hal_channel_rank(splits[0]), 1);
  EXPECT_EQ(iree_hal_channel_count(splits[0]), 2);

  // The next split of the same channels pairs on its own ordinal.
  for (int32_t rank = 0; rank < 3; ++rank) {
    IREE_ASSERT_OK(iree_hal_channel_split_begin(
        roots[rank], /*color=*/rank == 2 ? 7 : 5, /*key=*/0,
        IREE_HAL_CHANNEL_FLAG_NONE, iree_allocator_system(), &requests[rank]));
  }
  std::array<iree_hal_channel_t*, 3> splits2 = {};
  for (int32_t rank = 0; rank < 3; ++rank) {
    IREE_ASSERT_OK(iree_wait_source_wait_one(
        iree_hal_channel_split_request_await(requests[rank]),
        iree_make_timeout_ms(5000)));
    IREE_ASSERT_OK(
        iree_hal_channel_split_request_end(requests[rank], &splits2[rank]));
    iree_hal_channel_split_request_release(requests[rank]);
  }
  EXPECT_EQ(iree_hal_channel_count(splits2[0]), 2);
  EXPECT_EQ(iree_hal_channel_rank(splits2[1]), 1);
  EXPECT_EQ(iree_hal_channel_count(splits2[2]), 1);
  for (int32_t rank = 0; rank < 3; ++rank) {
    iree_hal_channel_release(splits[rank]);
    iree_hal_channel_release(splits2[rank]);
    iree_hal_channel_release(roots[rank]);
  }
}

// A pending request holds its parent group open: rank 1 joins rank 0's group
// after rank 0 has dropped its channel handle.
TEST_F(CollectiveChannelTest, PendingSplitRequestKeepsItsParentGroup) {
  iree_hal_channel_t* root0 = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &root0));
  iree_hal_channel_split_request_t* request0 = nullptr;
  IREE_ASSERT_OK(iree_hal_channel_split_begin(
      root0, /*color=*/0, /*key=*/1, IREE_HAL_CHANNEL_FLAG_NONE,
      iree_allocator_system(), &request0));
  iree_hal_channel_release(root0);
  iree_hal_channel_t* root1 = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 1, 2), &participant1_, &root1));
  iree_hal_channel_split_request_t* request1 = nullptr;
  IREE_ASSERT_OK(iree_hal_channel_split_begin(
      root1, /*color=*/0, /*key=*/0, IREE_HAL_CHANNEL_FLAG_NONE,
      iree_allocator_system(), &request1));
  EXPECT_EQ(QuerySplit(request0), IREE_STATUS_OK);
  EXPECT_EQ(QuerySplit(request1), IREE_STATUS_OK);
  iree_hal_channel_t* split0 = nullptr;
  iree_hal_channel_t* split1 = nullptr;
  IREE_ASSERT_OK(iree_hal_channel_split_request_end(request0, &split0));
  IREE_ASSERT_OK(iree_hal_channel_split_request_end(request1, &split1));
  EXPECT_EQ(iree_hal_channel_rank(split0), 1);
  EXPECT_EQ(iree_hal_channel_rank(split1), 0);
  iree_hal_channel_split_request_release(request0);
  iree_hal_channel_split_request_release(request1);
  iree_hal_channel_release(split0);
  iree_hal_channel_release(split1);
  iree_hal_channel_release(root1);
}

// A rank that gives up its pending request still lets its peer complete, and
// its subgroup endpoint is released once the split forms.
TEST_F(CollectiveChannelTest, ReleasedSplitRequestGivesUpItsSubgroup) {
  iree_hal_channel_t* root0 = nullptr;
  iree_hal_channel_t* root1 = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &root0));
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 1, 2), &participant1_, &root1));
  iree_hal_channel_split_request_t* abandoned = nullptr;
  IREE_ASSERT_OK(
      iree_hal_channel_split_begin(root0, 3, 0, IREE_HAL_CHANNEL_FLAG_NONE,
                                   iree_allocator_system(), &abandoned));
  iree_hal_channel_split_request_release(abandoned);
  iree_hal_channel_split_request_t* kept = nullptr;
  IREE_ASSERT_OK(iree_hal_channel_split_begin(
      root1, 3, 0, IREE_HAL_CHANNEL_FLAG_NONE, iree_allocator_system(), &kept));
  EXPECT_EQ(QuerySplit(kept), IREE_STATUS_OK);
  iree_hal_channel_t* split = nullptr;
  IREE_ASSERT_OK(iree_hal_channel_split_request_end(kept, &split));
  iree_hal_channel_split_request_release(kept);
  ASSERT_NE(split, nullptr);
  EXPECT_EQ(iree_hal_channel_rank(split), 1);
  EXPECT_EQ(iree_hal_channel_count(split), 2);
  iree_hal_channel_release(split);
  iree_hal_channel_release(root0);
  iree_hal_channel_release(root1);
}

// An abort completes a pending request with its status.
TEST_F(CollectiveChannelTest, AbortCompletesAPendingSplitRequest) {
  iree_hal_channel_t* root0 = nullptr;
  iree_hal_channel_t* root1 = nullptr;
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 0, 2), &participant0_, &root0));
  IREE_ASSERT_OK(Create(world_, MakeParams("g", 1, 2), &participant1_, &root1));
  iree_hal_channel_split_request_t* request = nullptr;
  IREE_ASSERT_OK(
      iree_hal_channel_split_begin(root0, 0, 0, IREE_HAL_CHANNEL_FLAG_NONE,
                                   iree_allocator_system(), &request));
  EXPECT_EQ(QuerySplit(request), IREE_STATUS_DEFERRED);
  iree_hal_local_collective_world_abort(
      world_, iree_make_status(IREE_STATUS_CANCELLED, "peer lost"));
  EXPECT_EQ(QuerySplit(request), IREE_STATUS_CANCELLED);
  iree_hal_channel_t* split = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        iree_hal_channel_split_request_end(request, &split));
  EXPECT_EQ(split, nullptr);
  iree_hal_channel_split_request_release(request);
  iree_hal_channel_release(root0);
  iree_hal_channel_release(root1);
}

}  // namespace
