// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Steps the compute schedule's transitions on one thread. Each test plays the
// order in which two workers and a collective wake interleave.

#include "iree/hal/drivers/local_task/compute_schedule.h"

#include <cstdlib>
#include <vector>

#include "iree/testing/gtest.h"

namespace {

using Item = iree_hal_task_queue_compute_item_t;

class ComputeScheduleTest : public ::testing::Test {
 protected:
  // Items whose claims an unclaim list dropped, and those that won release.
  struct Unclaimed {
    std::vector<Item*> dropped;
    std::vector<Item*> released;
  };

  void SetUp() override {
    iree_hal_task_compute_schedule_initialize(&needs_drain_, &schedule_);
  }

  void TearDown() override {
    iree_hal_task_compute_schedule_reset(&schedule_);
    iree_hal_task_compute_schedule_deinitialize(&schedule_);
    for (Item* item : items_) free(item);
  }

  Item* NewItem() {
    Item* item = static_cast<Item*>(calloc(1, sizeof(Item)));
    items_.push_back(item);
    return item;
  }

  // Registers a worker on the current item, which must be |expected|.
  int64_t Acquire(Item* expected) {
    Item* item = nullptr;
    int64_t generation = 0;
    EXPECT_EQ(
        iree_hal_task_compute_schedule_acquire(&schedule_, &item, &generation),
        IREE_HAL_TASK_COMPUTE_ACQUIRE_OK);
    EXPECT_EQ(item, expected);
    return generation;
  }

  Unclaimed Unclaim(iree_hal_task_compute_unclaim_list_t* list) {
    Unclaimed result;
    while (Item* item = iree_hal_task_compute_unclaim_list_pop(list)) {
      result.dropped.push_back(item);
      if (iree_hal_task_compute_item_leave(
              item, iree_hal_task_compute_item_generation(item))) {
        result.released.push_back(item);
      }
    }
    return result;
  }

  Item* Current() { return iree_hal_task_compute_schedule_current(&schedule_); }

  Item* PopPending() {
    return iree_hal_task_queue_compute_item_slist_pop(&schedule_.pending);
  }

  iree_atomic_int32_t needs_drain_ = IREE_ATOMIC_VAR_INIT(0);
  iree_hal_task_compute_schedule_t schedule_;
  std::vector<Item*> items_;
};

// Worker A parks X and installs Y; worker B, registered on X before the park,
// then completes X. Closing X must leave Y current.
TEST_F(ComputeScheduleTest, ParkedItemClosedByEarlierDrainerKeepsSuccessor) {
  Item* x = NewItem();
  Item* y = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, y);
  int64_t generation_a = Acquire(x);
  int64_t generation_b = Acquire(x);

  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished = {};
  EXPECT_TRUE(
      iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished));
  EXPECT_EQ(Current(), y);
  EXPECT_TRUE(Unclaim(&unpublished).released.empty());

  iree_hal_task_compute_unclaim_list_t closed = {};
  EXPECT_FALSE(iree_hal_task_compute_schedule_close(&schedule_, x, &closed));
  EXPECT_EQ(Current(), y);
  EXPECT_TRUE(Unclaim(&closed).released.empty());

  EXPECT_FALSE(iree_hal_task_compute_item_leave(x, generation_b));
  EXPECT_TRUE(iree_hal_task_compute_item_leave(x, generation_a));
}

// A wake requeues parked X, then a worker completes X before X is promoted.
// Promotion must skip the closed X.
TEST_F(ComputeScheduleTest, WakeThenCloseSkipsClosedItem) {
  Item* x = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  int64_t generation_a = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished = {};
  EXPECT_FALSE(
      iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished));
  EXPECT_EQ(Current(), nullptr);
  Unclaim(&unpublished);

  iree_hal_task_compute_schedule_wake(&schedule_, x);
  iree_hal_task_compute_unclaim_list_t closed = {};
  EXPECT_FALSE(iree_hal_task_compute_schedule_close(&schedule_, x, &closed));
  EXPECT_TRUE(Unclaim(&closed).released.empty());

  iree_hal_task_compute_unclaim_list_t promoted = {};
  EXPECT_FALSE(iree_hal_task_compute_schedule_promote(&schedule_, &promoted));
  EXPECT_EQ(Current(), nullptr);
  Unclaimed unclaimed = Unclaim(&promoted);
  EXPECT_EQ(unclaimed.dropped, std::vector<Item*>({x}));
  EXPECT_TRUE(unclaimed.released.empty());
  EXPECT_TRUE(iree_hal_task_compute_item_leave(x, generation_a));
}

// Closed X stays linked behind Z after its last worker leaves; release waits
// until a pop unlinks X.
TEST_F(ComputeScheduleTest, PendingClaimDefersRelease) {
  Item* x = NewItem();
  Item* y = NewItem();
  Item* z = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, y);
  int64_t generation_x = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished = {};
  iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished);
  Unclaim(&unpublished);
  ASSERT_EQ(Current(), y);
  iree_hal_task_compute_schedule_wake(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, z);

  iree_hal_task_compute_unclaim_list_t closed_x = {};
  EXPECT_FALSE(iree_hal_task_compute_schedule_close(&schedule_, x, &closed_x));
  Unclaim(&closed_x);
  EXPECT_FALSE(iree_hal_task_compute_item_leave(x, generation_x));

  int64_t generation_y = Acquire(y);
  iree_hal_task_compute_unclaim_list_t closed_y = {};
  EXPECT_TRUE(iree_hal_task_compute_schedule_close(&schedule_, y, &closed_y));
  EXPECT_EQ(Current(), z);
  EXPECT_TRUE(Unclaim(&closed_y).released.empty());
  EXPECT_TRUE(iree_hal_task_compute_item_leave(y, generation_y));

  int64_t generation_z = Acquire(z);
  iree_hal_task_compute_unclaim_list_t closed_z = {};
  EXPECT_FALSE(iree_hal_task_compute_schedule_close(&schedule_, z, &closed_z));
  EXPECT_EQ(Current(), nullptr);
  EXPECT_EQ(Unclaim(&closed_z).released, std::vector<Item*>({x}));
  EXPECT_TRUE(iree_hal_task_compute_item_leave(z, generation_z));
}

// A worker completes parked X; a wake that arrives afterwards must not put X
// back in pending.
TEST_F(ComputeScheduleTest, WakeAfterCloseDoesNotRequeue) {
  Item* x = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  int64_t generation_a = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished = {};
  iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished);
  Unclaim(&unpublished);
  iree_hal_task_compute_unclaim_list_t closed = {};
  iree_hal_task_compute_schedule_close(&schedule_, x, &closed);
  Unclaim(&closed);

  iree_hal_task_compute_schedule_wake(&schedule_, x);
  EXPECT_EQ(PopPending(), nullptr);
  EXPECT_TRUE(iree_hal_task_compute_item_leave(x, generation_a));
}

// Completing the current item publishes the pending successor.
TEST_F(ComputeScheduleTest, CloseReplacesCurrentItem) {
  Item* x = NewItem();
  Item* y = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, y);
  int64_t generation_a = Acquire(x);

  iree_hal_task_compute_unclaim_list_t closed = {};
  EXPECT_TRUE(iree_hal_task_compute_schedule_close(&schedule_, x, &closed));
  EXPECT_EQ(Current(), y);
  EXPECT_TRUE(Unclaim(&closed).released.empty());
  EXPECT_TRUE(iree_hal_task_compute_item_leave(x, generation_a));
}

// A wake requeues X between the park and the unpublish; X becomes current
// again exactly once.
TEST_F(ComputeScheduleTest, WokenBeforeUnpublishBecomesCurrentOnce) {
  Item* x = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  int64_t generation_a = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_schedule_wake(&schedule_, x);

  iree_hal_task_compute_unclaim_list_t unpublished = {};
  EXPECT_TRUE(
      iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished));
  EXPECT_EQ(Current(), x);
  Unclaimed unclaimed = Unclaim(&unpublished);
  EXPECT_EQ(unclaimed.dropped, std::vector<Item*>({x}));
  EXPECT_TRUE(unclaimed.released.empty());
  EXPECT_EQ(PopPending(), nullptr);
  EXPECT_FALSE(iree_hal_task_compute_item_leave(x, generation_a));
}

// X is requeued, a drainer still inside its call parks it again, and a second
// wake arrives. X must stay linked once, ahead of the items behind it.
TEST_F(ComputeScheduleTest, SecondWakeDoesNotRelinkPendingItem) {
  Item* x = NewItem();
  Item* w = NewItem();
  Item* y = NewItem();
  Item* z = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, w);
  iree_hal_task_compute_schedule_submit(&schedule_, y);
  Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished = {};
  iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished);
  EXPECT_EQ(Current(), y);
  Unclaim(&unpublished);
  iree_hal_task_compute_schedule_wake(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, z);

  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_schedule_wake(&schedule_, x);

  std::vector<Item*> popped;
  while (Item* item = PopPending()) {
    popped.push_back(item);
    if (popped.size() > 4) break;
  }
  EXPECT_EQ(popped, std::vector<Item*>({z, x, w}));
}

// A wake links X while X is still current; X then completes. Close must skip
// the closed X in pending and install the next item.
TEST_F(ComputeScheduleTest, CloseSkipsLinkedClosedCurrentItem) {
  Item* x = NewItem();
  Item* y = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, y);
  int64_t generation_a = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_schedule_wake(&schedule_, x);

  iree_hal_task_compute_unclaim_list_t closed = {};
  EXPECT_TRUE(iree_hal_task_compute_schedule_close(&schedule_, x, &closed));
  EXPECT_EQ(Current(), y);
  Unclaimed unclaimed = Unclaim(&closed);
  EXPECT_EQ(unclaimed.dropped.size(), 2u);
  EXPECT_TRUE(unclaimed.released.empty());
  EXPECT_EQ(PopPending(), nullptr);
  EXPECT_TRUE(iree_hal_task_compute_item_leave(x, generation_a));
}

// Worker A closes X, publishing Y, but drops its claims late: meanwhile Y
// parks, wakes and is published again by worker B. A must still drop the
// claims of both X and Y.
TEST_F(ComputeScheduleTest, LateUnclaimSurvivesSuccessorRepublished) {
  Item* x = NewItem();
  Item* y = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  iree_hal_task_compute_schedule_submit(&schedule_, y);
  int64_t generation_x = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_schedule_wake(&schedule_, x);
  iree_hal_task_compute_unclaim_list_t closed = {};
  ASSERT_TRUE(iree_hal_task_compute_schedule_close(&schedule_, x, &closed));
  ASSERT_EQ(Current(), y);

  int64_t generation_y = Acquire(y);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(y),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished = {};
  iree_hal_task_compute_schedule_unpublish(&schedule_, y, &unpublished);
  Unclaim(&unpublished);
  iree_hal_task_compute_schedule_wake(&schedule_, y);
  iree_hal_task_compute_unclaim_list_t promoted = {};
  ASSERT_TRUE(iree_hal_task_compute_schedule_promote(&schedule_, &promoted));
  EXPECT_EQ(Unclaim(&promoted).dropped, std::vector<Item*>{y});

  Unclaimed late = Unclaim(&closed);
  EXPECT_EQ(late.dropped.size(), 2u);
  EXPECT_TRUE(late.released.empty());
  EXPECT_TRUE(iree_hal_task_compute_item_leave(x, generation_x));
  EXPECT_FALSE(iree_hal_task_compute_item_leave(y, generation_y));
}

// Unpublishing the parked current item skips a closed item in pending and
// hands back its claim.
TEST_F(ComputeScheduleTest, UnpublishSkipsClosedItem) {
  Item* w = NewItem();
  Item* x = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, w);
  int64_t generation_w = Acquire(w);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(w),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished_w = {};
  iree_hal_task_compute_schedule_unpublish(&schedule_, w, &unpublished_w);
  Unclaim(&unpublished_w);
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  ASSERT_EQ(Current(), x);
  iree_hal_task_compute_schedule_wake(&schedule_, w);
  iree_hal_task_compute_unclaim_list_t closed = {};
  EXPECT_FALSE(iree_hal_task_compute_schedule_close(&schedule_, w, &closed));
  Unclaim(&closed);
  EXPECT_FALSE(iree_hal_task_compute_item_leave(w, generation_w));

  int64_t generation_x = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_unclaim_list_t unpublished_x = {};
  EXPECT_FALSE(
      iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished_x));
  EXPECT_EQ(Current(), nullptr);
  EXPECT_EQ(Unclaim(&unpublished_x).released, std::vector<Item*>({w}));
  EXPECT_FALSE(iree_hal_task_compute_item_leave(x, generation_x));
}

// The park's recheck finds X no longer waiting, but a wake requeued X first;
// cancel_park fails and unpublish makes X current again.
TEST_F(ComputeScheduleTest, CancelParkFailsAfterWake) {
  Item* x = NewItem();
  iree_hal_task_compute_schedule_submit(&schedule_, x);
  int64_t generation_a = Acquire(x);
  ASSERT_EQ(iree_hal_task_compute_item_begin_park(x),
            IREE_HAL_TASK_COMPUTE_PARK_PARKED);
  iree_hal_task_compute_schedule_wake(&schedule_, x);
  EXPECT_FALSE(iree_hal_task_compute_item_cancel_park(x));

  iree_hal_task_compute_unclaim_list_t unpublished = {};
  EXPECT_TRUE(
      iree_hal_task_compute_schedule_unpublish(&schedule_, x, &unpublished));
  EXPECT_EQ(Current(), x);
  EXPECT_TRUE(Unclaim(&unpublished).released.empty());
  EXPECT_EQ(PopPending(), nullptr);
  EXPECT_FALSE(iree_hal_task_compute_item_leave(x, generation_a));
}

}  // namespace
