// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/local_task/compute_schedule.h"

#include <string.h>

#include "iree/base/threading/processor.h"

// Sentinel value for current when no recording is active (NULL).
#define IREE_HAL_TASK_COMPUTE_CURRENT_NULL ((intptr_t)0)

// Low bit of schedule->revision while a writer is publishing a new
// schedule->current pointer.
#define IREE_HAL_TASK_COMPUTE_REVISION_UPDATING ((int64_t)1)

// Increment applied when one current publication completes.
#define IREE_HAL_TASK_COMPUTE_REVISION_INCREMENT ((int64_t)2)

iree_hal_task_queue_compute_item_t* iree_hal_task_compute_unclaim_list_pop(
    iree_hal_task_compute_unclaim_list_t* list) {
  iree_hal_task_queue_compute_item_t* item = list->successor;
  if (item) {
    list->successor = NULL;
    return item;
  }
  item = list->head;
  if (item) {
    list->head = item->unclaim_next;
    item->unclaim_next = NULL;
  }
  return item;
}

void iree_hal_task_compute_schedule_initialize(
    iree_atomic_int32_t* needs_drain,
    iree_hal_task_compute_schedule_t* out_schedule) {
  memset(out_schedule, 0, sizeof(*out_schedule));
  iree_hal_task_queue_compute_item_slist_initialize(&out_schedule->pending);
  out_schedule->needs_drain = needs_drain;
}

void iree_hal_task_compute_schedule_deinitialize(
    iree_hal_task_compute_schedule_t* schedule) {
  iree_hal_task_queue_compute_item_slist_deinitialize(&schedule->pending);
}

void iree_hal_task_compute_schedule_reset(
    iree_hal_task_compute_schedule_t* schedule) {
  iree_atomic_store(&schedule->current, IREE_HAL_TASK_COMPUTE_CURRENT_NULL,
                    iree_memory_order_relaxed);
  iree_atomic_store(&schedule->revision, 0, iree_memory_order_relaxed);
  iree_hal_task_queue_compute_item_slist_discard(&schedule->pending);
}

iree_hal_task_queue_compute_item_t* iree_hal_task_compute_schedule_current(
    iree_hal_task_compute_schedule_t* schedule) {
  return (iree_hal_task_queue_compute_item_t*)iree_atomic_load(
      &schedule->current, iree_memory_order_acquire);
}

//===----------------------------------------------------------------------===//
// Publication revision
//===----------------------------------------------------------------------===//

// Attempts to begin an exclusive current publication.
//
// Returns true if the publication lock was acquired and stores the previous
// even revision in |out_prior_revision|. The caller must complete publication
// by calling iree_hal_task_compute_schedule_end_update with that value.
//
// Returns false immediately if another writer is already publishing or if this
// worker lost the CAS race. Hot compute drainers use this nonblocking path so a
// delayed publisher does not turn an empty-queue check into full-pool spinning.
static bool iree_hal_task_compute_schedule_try_begin_update(
    iree_hal_task_compute_schedule_t* schedule, int64_t* out_prior_revision) {
  int64_t current_revision =
      iree_atomic_load(&schedule->revision, iree_memory_order_acquire);
  if (IREE_UNLIKELY(current_revision &
                    IREE_HAL_TASK_COMPUTE_REVISION_UPDATING)) {
    return false;
  }

  int64_t expected_revision = current_revision;
  if (!iree_atomic_compare_exchange_strong(
          &schedule->revision, &expected_revision,
          current_revision | IREE_HAL_TASK_COMPUTE_REVISION_UPDATING,
          iree_memory_order_acq_rel, iree_memory_order_acquire)) {
    return false;
  }

  *out_prior_revision = current_revision;
  return true;
}

// Begins an exclusive current publication.
//
// The returned revision is always even. The caller must complete publication
// by calling iree_hal_task_compute_schedule_end_update with this value.
static int64_t iree_hal_task_compute_schedule_begin_update(
    iree_hal_task_compute_schedule_t* schedule) {
  int64_t prior_revision = 0;
  while (!iree_hal_task_compute_schedule_try_begin_update(schedule,
                                                          &prior_revision)) {
    iree_processor_yield();
  }
  return prior_revision;
}

// Finishes a current publication started by
// iree_hal_task_compute_schedule_begin_update.
static void iree_hal_task_compute_schedule_end_update(
    iree_hal_task_compute_schedule_t* schedule, int64_t prior_revision) {
  iree_atomic_store(&schedule->revision,
                    prior_revision + IREE_HAL_TASK_COMPUTE_REVISION_INCREMENT,
                    iree_memory_order_release);
}

// Stores |item| as current, or NULL. The caller holds the revision.
static void iree_hal_task_compute_schedule_store_locked(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item) {
  iree_atomic_store(&schedule->current,
                    item ? (intptr_t)item : IREE_HAL_TASK_COMPUTE_CURRENT_NULL,
                    iree_memory_order_release);
}

// Pops the next pending item to publish, skipping closed ones. Each popped
// item's pending claim joins |unclaim|, for the caller to drop after the
// revision lock. The caller holds the revision.
static iree_hal_task_queue_compute_item_t*
iree_hal_task_compute_schedule_pop_successor_locked(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_compute_unclaim_list_t* unclaim) {
  IREE_ASSERT(!unclaim->successor, "one publication per unclaim list");
  iree_hal_task_queue_compute_item_t* item = NULL;
  while ((item = iree_hal_task_queue_compute_item_slist_pop(
              &schedule->pending)) != NULL) {
    iree_atomic_store(&item->pending_linked, 0, iree_memory_order_release);
    if ((int32_t)iree_atomic_load(&item->drainers, iree_memory_order_acquire) >=
        0) {
      unclaim->successor = item;
      return item;
    }
    item->unclaim_next = unclaim->head;
    unclaim->head = item;
  }
  return NULL;
}

// Links |item| into pending with a drainer claim that the pop drops. The
// caller has set item->pending_linked.
static void iree_hal_task_compute_schedule_push_pending(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item) {
  iree_atomic_fetch_add(&item->drainers, 1, iree_memory_order_acq_rel);
  iree_hal_task_queue_compute_item_slist_push(&schedule->pending, item);
}

//===----------------------------------------------------------------------===//
// Drainer claims
//===----------------------------------------------------------------------===//

int64_t iree_hal_task_compute_item_generation(
    iree_hal_task_queue_compute_item_t* item) {
  return iree_atomic_load(&item->drainers, iree_memory_order_acquire) &
         ~(int64_t)UINT32_MAX;
}

iree_hal_task_compute_acquire_t iree_hal_task_compute_schedule_acquire(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t** out_item, int64_t* out_generation) {
  *out_item = NULL;
  *out_generation = 0;
  int64_t current_revision =
      iree_atomic_load(&schedule->revision, iree_memory_order_acquire);
  if (IREE_UNLIKELY(current_revision &
                    IREE_HAL_TASK_COMPUTE_REVISION_UPDATING)) {
    return IREE_HAL_TASK_COMPUTE_ACQUIRE_UPDATING;
  }

  // Load the current recording item.
  iree_hal_task_queue_compute_item_t* item =
      iree_hal_task_compute_schedule_current(schedule);
  if (!item) return IREE_HAL_TASK_COMPUTE_ACQUIRE_NONE;
  int64_t item_generation = iree_hal_task_compute_item_generation(item);

  // Register as a drainer via fetch_add on the 64-bit drainers field.
  // Items have stable addresses (arena-allocated, never freed during
  // operation), so the pointer is always valid.
  // If the CLOSED flag is set (bit 31 of the low 32 bits), the recording
  // is completing. Bail, but ask the worker to stay active and retry instead
  // of sleeping. The closer, or a park before it, has already installed the
  // next pending recording into current (or null if none). On the next pump
  // iteration the worker will find the new item or properly sleep from the null
  // path.
  int64_t prev_drainers =
      iree_atomic_fetch_add(&item->drainers, 1, iree_memory_order_acq_rel);
  *out_item = item;
  *out_generation = prev_drainers & ~(int64_t)UINT32_MAX;
  if (IREE_UNLIKELY((prev_drainers & ~(int64_t)UINT32_MAX) != item_generation ||
                    (int32_t)prev_drainers < 0)) {
    return IREE_HAL_TASK_COMPUTE_ACQUIRE_STALE;
  }

  // Re-check current and its publication revision for identity safety. If
  // this item was recycled to the same address, current may still compare
  // equal but the revision will have changed.
  if (iree_atomic_load(&schedule->revision, iree_memory_order_acquire) !=
          current_revision ||
      iree_hal_task_compute_schedule_current(schedule) != item) {
    return IREE_HAL_TASK_COMPUTE_ACQUIRE_STALE;
  }
  return IREE_HAL_TASK_COMPUTE_ACQUIRE_OK;
}

bool iree_hal_task_compute_item_leave(iree_hal_task_queue_compute_item_t* item,
                                      int64_t registered_generation) {
  int64_t exit_prev =
      iree_atomic_fetch_sub(&item->drainers, 1, iree_memory_order_acq_rel);
  IREE_ASSERT((exit_prev & ~(int64_t)UINT32_MAX) == registered_generation,
              "item generation changed while a drainer claim was still live");
  if ((int32_t)exit_prev !=
      ((int32_t)IREE_HAL_TASK_QUEUE_ITEM_CLOSED_BIT | 1)) {
    return false;
  }

  // A late CLOSED bailer can observe drainers=CLOSED_BIT between the real last
  // drainer's fetch_sub and its cleanup call. Claiming release via CAS ensures
  // exactly one worker runs final cleanup.
  int64_t generation = exit_prev & ~(int64_t)UINT32_MAX;
  int64_t expected_closed = generation | IREE_HAL_TASK_QUEUE_ITEM_CLOSED_BIT;
  int64_t release_claimed =
      expected_closed | IREE_HAL_TASK_QUEUE_ITEM_RELEASE_CLAIMED_BIT;
  return iree_atomic_compare_exchange_strong(
      &item->drainers, &expected_closed, release_claimed,
      iree_memory_order_acq_rel, iree_memory_order_acquire);
}

void iree_hal_task_compute_item_reset_released(
    iree_hal_task_queue_compute_item_t* item) {
  // Reset drainers: advance the generation and clear the count + all flags.
  //
  // Late CLOSED bailers may still have passed the current quick check
  // before this item was unpublished. They register with fetch_add(1), observe
  // a negative low32 count from CLOSED|RELEASE_CLAIMED, then call
  // iree_hal_task_compute_item_leave() to undo the increment. A plain store
  // here could race with such a fetch_add and lose the bailer's claim, letting
  // the stale worker decrement the next lifecycle's count from zero to -1 (a
  // CLOSED bit spill into the generation bits). Spin on a CAS targeting
  // exactly gen|CLOSED|RELEASE_CLAIMED so we only reset once every outstanding
  // bailer has paired its fetch_add with a fetch_sub.
  //
  // compare_exchange_weak overwrites |expected_release_claimed| with the
  // current value on failure (including on spurious failures), so we
  // unconditionally rebuild it at the top of the loop body instead of
  // reusing whatever a bailer left behind.
  int64_t old_drainers =
      iree_atomic_load(&item->drainers, iree_memory_order_relaxed);
  const int64_t generation_bits = old_drainers & ~(int64_t)UINT32_MAX;
  const int64_t next_gen =
      generation_bits + IREE_HAL_TASK_QUEUE_ITEM_GEN_INCREMENT;
  const int64_t release_claimed_tag =
      generation_bits | IREE_HAL_TASK_QUEUE_ITEM_CLOSED_BIT |
      IREE_HAL_TASK_QUEUE_ITEM_RELEASE_CLAIMED_BIT;
  int64_t expected_release_claimed = release_claimed_tag;
  while (!iree_atomic_compare_exchange_weak(
      &item->drainers, &expected_release_claimed, next_gen,
      iree_memory_order_acq_rel, iree_memory_order_acquire)) {
    iree_processor_yield();
    expected_release_claimed = release_claimed_tag;
  }
}

//===----------------------------------------------------------------------===//
// Transitions
//===----------------------------------------------------------------------===//

void iree_hal_task_compute_schedule_submit(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item) {
  // Install the item directly into current if the slot is empty. This
  // eliminates the pending→current hop that would otherwise cost a full
  // worker pump cycle: workers scanning the compute slot see the item
  // immediately rather than having to pop it from the pending list first.
  bool did_store = false;
  int64_t prior_revision = 0;
  if (iree_hal_task_compute_schedule_current(schedule) == NULL &&
      iree_hal_task_compute_schedule_try_begin_update(schedule,
                                                      &prior_revision)) {
    did_store =
        iree_atomic_load(&schedule->current, iree_memory_order_relaxed) ==
        IREE_HAL_TASK_COMPUTE_CURRENT_NULL;
    if (did_store) {
      iree_hal_task_compute_schedule_store_locked(schedule, item);
      // A stale compute-process drainer can race this direct publication and
      // consume an empty snapshot before schedule_process runs. Leave a wake
      // obligation behind before dropping the publication lock so the process
      // cannot transition to IDLE with current already non-NULL.
      iree_atomic_store(schedule->needs_drain, 1, iree_memory_order_release);
    }
    iree_hal_task_compute_schedule_end_update(schedule, prior_revision);
  }
  if (!did_store) {
    // Slot busy (a recording is still being drained). Buffer in pending —
    // the completer will promote it when the current recording finishes.
    iree_atomic_store(&item->pending_linked, 1, iree_memory_order_relaxed);
    iree_hal_task_compute_schedule_push_pending(schedule, item);
  }
}

// This helper must be used by the compute process's no-current path instead of
// a lock-free "load current, then pop pending" sequence. Otherwise one drainer
// can observe a stale empty snapshot and return did_work=false while another
// thread publishes a new current item under the revision lock, allowing the
// last process drainer to clear needs_drain and put the process to sleep with
// live compute work still published.
bool iree_hal_task_compute_schedule_promote(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_compute_unclaim_list_t* unclaim) {
  int64_t prior_revision = 0;
  if (!iree_hal_task_compute_schedule_try_begin_update(schedule,
                                                       &prior_revision)) {
    return false;
  }

  bool has_current =
      iree_atomic_load(&schedule->current, iree_memory_order_relaxed) !=
      IREE_HAL_TASK_COMPUTE_CURRENT_NULL;
  if (!has_current) {
    iree_hal_task_queue_compute_item_t* next =
        iree_hal_task_compute_schedule_pop_successor_locked(schedule, unclaim);
    if (next) {
      iree_hal_task_compute_schedule_store_locked(schedule, next);
      has_current = true;
    }
  }

  iree_hal_task_compute_schedule_end_update(schedule, prior_revision);
  return has_current;
}

// Publishes the next recording item after this item is closed, if it is still
// current. Only the first worker to set CLOSED in item->drainers publishes.
// This helper intentionally does not touch item->operation or
// item->processor_context: the last drainer owns result consumption, operation
// completion/failure, and teardown.
bool iree_hal_task_compute_schedule_close(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item,
    iree_hal_task_compute_unclaim_list_t* unclaim) {
  int64_t close_prev =
      iree_atomic_fetch_or(&item->drainers, IREE_HAL_TASK_QUEUE_ITEM_CLOSED_BIT,
                           iree_memory_order_acq_rel);
  if ((int32_t)close_prev & (int32_t)IREE_HAL_TASK_QUEUE_ITEM_CLOSED_BIT) {
    return false;
  }

  // From ACTIVE no wake requeues the item. A wake caught mid-requeue finishes
  // first; its pending claim keeps the item alive until a pop skips it. The
  // block processor finishes every wake before the collective can retire, so
  // a completed recording sees no wake in progress; WAKING is a defence.
  int32_t park_state =
      iree_atomic_load(&item->park_state, iree_memory_order_acquire);
  while (park_state == IREE_HAL_TASK_QUEUE_ITEM_WAKING ||
         !iree_atomic_compare_exchange_weak(
             &item->park_state, &park_state, IREE_HAL_TASK_QUEUE_ITEM_ACTIVE,
             iree_memory_order_acq_rel, iree_memory_order_acquire)) {
    if (park_state == IREE_HAL_TASK_QUEUE_ITEM_WAKING) {
      iree_processor_yield();
      park_state =
          iree_atomic_load(&item->park_state, iree_memory_order_acquire);
    }
  }

  // A park may already have replaced |item| as current; keep its successor.
  int64_t prior_revision =
      iree_hal_task_compute_schedule_begin_update(schedule);
  iree_hal_task_queue_compute_item_t* next = NULL;
  if (iree_hal_task_compute_schedule_current(schedule) == item) {
    next =
        iree_hal_task_compute_schedule_pop_successor_locked(schedule, unclaim);
    iree_hal_task_compute_schedule_store_locked(schedule, next);
  }
  iree_hal_task_compute_schedule_end_update(schedule, prior_revision);
  return next != NULL;
}

void iree_hal_task_compute_schedule_wake(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item) {
  // WAKING holds off close until the pending claim is taken; a close that
  // completed first left ACTIVE, which this CAS does not requeue.
  int32_t parked = IREE_HAL_TASK_QUEUE_ITEM_PARKED;
  if (iree_atomic_compare_exchange_strong(
          &item->park_state, &parked, IREE_HAL_TASK_QUEUE_ITEM_WAKING,
          iree_memory_order_acq_rel, iree_memory_order_acquire)) {
    // A drainer can park the item again while it is still linked; linking it
    // twice would cut the list. A pop that has not yet cleared the flag
    // installs the item itself.
    if (iree_atomic_exchange(&item->pending_linked, 1,
                             iree_memory_order_acq_rel) == 0) {
      iree_hal_task_compute_schedule_push_pending(schedule, item);
    }
    iree_atomic_store(&item->park_state, IREE_HAL_TASK_QUEUE_ITEM_ACTIVE,
                      iree_memory_order_release);
  } else {
    int32_t active = IREE_HAL_TASK_QUEUE_ITEM_ACTIVE;
    iree_atomic_compare_exchange_strong(
        &item->park_state, &active, IREE_HAL_TASK_QUEUE_ITEM_WOKEN,
        iree_memory_order_acq_rel, iree_memory_order_relaxed);
  }
}

iree_hal_task_compute_park_t iree_hal_task_compute_item_begin_park(
    iree_hal_task_queue_compute_item_t* item) {
  int32_t woken = IREE_HAL_TASK_QUEUE_ITEM_WOKEN;
  if (iree_atomic_compare_exchange_strong(
          &item->park_state, &woken, IREE_HAL_TASK_QUEUE_ITEM_ACTIVE,
          iree_memory_order_acq_rel, iree_memory_order_acquire)) {
    return IREE_HAL_TASK_COMPUTE_PARK_WOKEN;
  }
  int32_t active = IREE_HAL_TASK_QUEUE_ITEM_ACTIVE;
  if (!iree_atomic_compare_exchange_strong(
          &item->park_state, &active, IREE_HAL_TASK_QUEUE_ITEM_PARKED,
          iree_memory_order_acq_rel, iree_memory_order_acquire)) {
    // Another drainer parked it already.
    return IREE_HAL_TASK_COMPUTE_PARK_ALREADY_PARKED;
  }
  return IREE_HAL_TASK_COMPUTE_PARK_PARKED;
}

bool iree_hal_task_compute_item_cancel_park(
    iree_hal_task_queue_compute_item_t* item) {
  int32_t parked = IREE_HAL_TASK_QUEUE_ITEM_PARKED;
  return iree_atomic_compare_exchange_strong(
      &item->park_state, &parked, IREE_HAL_TASK_QUEUE_ITEM_ACTIVE,
      iree_memory_order_acq_rel, iree_memory_order_acquire);
}

bool iree_hal_task_compute_schedule_unpublish(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item,
    iree_hal_task_compute_unclaim_list_t* unclaim) {
  // A wake may already have requeued the item; it then becomes current again
  // through the pending list.
  int64_t prior_revision =
      iree_hal_task_compute_schedule_begin_update(schedule);
  iree_hal_task_queue_compute_item_t* next = NULL;
  if (iree_hal_task_compute_schedule_current(schedule) == item) {
    next =
        iree_hal_task_compute_schedule_pop_successor_locked(schedule, unclaim);
    iree_hal_task_compute_schedule_store_locked(schedule, next);
  }
  iree_hal_task_compute_schedule_end_update(schedule, prior_revision);
  return next != NULL;
}
