// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/collective_world.h"

#include <cstdint>
#include <cstring>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class CollectiveWorldTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
  }
  void TearDown() override { iree_hal_local_collective_world_release(world_); }

  iree_hal_local_collective_world_t* world_ = nullptr;
};

TEST_F(CollectiveWorldTest, ProviderReportsRankAndCount) {
  iree_hal_channel_provider_t* provider = nullptr;
  IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
      world_, /*rank=*/1, /*count=*/3, iree_allocator_system(), &provider));
  int32_t rank = -1;
  int32_t count = -1;
  IREE_EXPECT_OK(iree_hal_channel_provider_query_default_rank_and_count(
      provider, &rank, &count));
  EXPECT_EQ(rank, 1);
  EXPECT_EQ(count, 3);
  EXPECT_TRUE(iree_hal_local_channel_provider_isa(provider));
  EXPECT_EQ(iree_hal_local_channel_provider_world(provider), world_);
  iree_hal_channel_provider_release(provider);
}

TEST_F(CollectiveWorldTest, ProviderRejectsRankOutsideCount) {
  iree_hal_channel_provider_t* provider = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_local_channel_provider_create(
          world_, /*rank=*/3, /*count=*/3, iree_allocator_system(), &provider));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_local_channel_provider_create(
                            world_, /*rank=*/-1, /*count=*/2,
                            iree_allocator_system(), &provider));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_local_channel_provider_create(
          world_, /*rank=*/0, /*count=*/0, iree_allocator_system(), &provider));
  EXPECT_EQ(provider, nullptr);
}

// Every participant of a world already shares its identity, so the default
// id is the same on each rank without a rendezvous.
TEST_F(CollectiveWorldTest, DefaultIdIsSharedWithoutWaiting) {
  iree_hal_channel_provider_t* rank0 = nullptr;
  iree_hal_channel_provider_t* rank1 = nullptr;
  IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
      world_, 0, 2, iree_allocator_system(), &rank0));
  IREE_ASSERT_OK(iree_hal_local_channel_provider_create(
      world_, 1, 2, iree_allocator_system(), &rank1));
  uint8_t id0[16];
  uint8_t id1[16];
  std::memset(id0, 0xAA, sizeof(id0));
  std::memset(id1, 0x55, sizeof(id1));
  IREE_EXPECT_OK(iree_hal_channel_provider_exchange_default_id(
      rank1, iree_make_byte_span(id1, sizeof(id1))));
  IREE_EXPECT_OK(iree_hal_channel_provider_exchange_default_id(
      rank0, iree_make_byte_span(id0, sizeof(id0))));
  EXPECT_EQ(std::memcmp(id0, id1, sizeof(id0)), 0);
  iree_hal_channel_provider_release(rank0);
  iree_hal_channel_provider_release(rank1);
}

typedef struct {
  iree_hal_resource_t resource;
} other_provider_t;

static void other_provider_destroy(iree_hal_channel_provider_t* provider) {}

static const iree_hal_channel_provider_vtable_t other_provider_vtable = {
    /*.destroy=*/other_provider_destroy,
};

TEST_F(CollectiveWorldTest, IsaRejectsOtherProviders) {
  other_provider_t other;
  iree_hal_resource_initialize(&other_provider_vtable, &other.resource);
  auto* provider = (iree_hal_channel_provider_t*)&other;
  EXPECT_FALSE(iree_hal_local_channel_provider_isa(provider));
  EXPECT_EQ(iree_hal_local_channel_provider_world(provider), nullptr);
}

}  // namespace
