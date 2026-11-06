// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compute schedule: publication and lifetime of the recordings that a queue's
// compute process drains. Owns the pending list, the current recording and its
// publication revision, per-item drainer claims, and the close, park, wake and
// promote transitions. The queue keeps operation execution, executor
// scheduling and final release; schedule calls never release an item.

#ifndef IREE_HAL_DRIVERS_LOCAL_TASK_COMPUTE_SCHEDULE_H_
#define IREE_HAL_DRIVERS_LOCAL_TASK_COMPUTE_SCHEDULE_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/base/internal/atomic_slist.h"
#include "iree/base/internal/atomics.h"
#include "iree/hal/drivers/local_task/block_isa.h"
#include "iree/hal/drivers/local_task/block_processor.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_task_queue_t iree_hal_task_queue_t;
typedef struct iree_hal_task_queue_op_t iree_hal_task_queue_op_t;

//===----------------------------------------------------------------------===//
// Compute recording items
//===----------------------------------------------------------------------===//

typedef struct iree_hal_task_queue_compute_item_t
    iree_hal_task_queue_compute_item_t;

// A single recording being drained by the compute process. Arena-allocated
// with a trailing worker_states[] FAM. Items cycle through:
//   free_pool → (wake_budget == 1 fills) → pending → (compute installs) →
//   current → (completion + release) → free_pool
//
// Each item holds the block processor context and per-worker drain state for
// one command buffer recording. The low-bit drainer count in item->drainers is
// per-recording (separate from the compute slot's per-process active_drainers):
// the compute process occupies one slot persistently, but recordings flow
// through it sequentially.
//
// Two-phase lifecycle per recording:
//   Eager close:       First worker to observe completed=true sets CLOSED and,
//                      if the item is still current, installs the next
//                      pending recording (or NULL) in the schedule's current
//                      so unrelated work can start immediately.
//   Final release:     Last worker to leave after CLOSED is set claims
//                      RELEASE_CLAIMED, consumes the processor result exactly
//                      once, completes/fails the operation, tears down the
//                      processor context and any item-owned recording blocks,
//                      bumps the generation, and returns the item to the free
//                      pool.
struct iree_hal_task_queue_compute_item_t {
  // Intrusive slist node for the pending list and free pool.
  iree_atomic_slist_intrusive_ptr_t slist_next;

  // Linked list of all allocated items (for shutdown cleanup enumeration).
  // Written once at allocation, read only during shutdown.
  iree_hal_task_queue_compute_item_t* next_allocated;

  // Combined generation + drainer count + release/closed flags in one 64-bit
  // atomic. This replaces three separate fields (generation, active_drainers,
  // release_pending) to eliminate the TOCTOU race between checking the
  // drainer count and setting the completion flag.
  //
  //   bits 63-32: generation (monotonic, ABA prevention for recycled items)
  //   bit 31:     CLOSED flag (set when recording completes)
  //   bit 30:     RELEASE_CLAIMED flag (one worker owns final cleanup)
  //   bits 29-0:  drainer claims: one per registered worker, plus one while
  //               the item is linked in pending
  //
  // Protocol (mirrors the compute slot protocol in worker.c):
  //   Entry:  fetch_add(1). If (int32_t)prev < 0 → CLOSED, bail.
  //           Snapshot the item's generation from item->drainers before
  //           registering, then verify fetch_add observed that same
  //           generation. Re-check schedule->revision and
  //           schedule->current after registering to reject recycled
  //           same-address items.
  //   Close:  fetch_or(CLOSED_BIT). The first to set publishes the next item
  //           if this item is still current.
  //   Exit:   fetch_sub(1). If prev == (gen | CLOSED | 1), try to CAS
  //           gen|CLOSED → gen|CLOSED|RELEASE_CLAIMED. The winner performs
  //           final cleanup and operation completion/failure.
  //   Reset:  CAS(gen|CLOSED|RELEASE_CLAIMED → next_gen|0) during final
  //           cleanup, waiting for late CLOSED bailers to drain first.
  iree_atomic_int64_t drainers;
#define IREE_HAL_TASK_QUEUE_ITEM_CLOSED_BIT ((int64_t)(uint32_t)INT32_MIN)
#define IREE_HAL_TASK_QUEUE_ITEM_RELEASE_CLAIMED_BIT \
  ((int64_t)(uint32_t)(1u << 30))
#define IREE_HAL_TASK_QUEUE_ITEM_GEN_INCREMENT ((int64_t)1 << 32)

  // Block processor execution context. Separately allocated with cache-line
  // alignment by context_allocate; freed in the final release path. NULL for
  // no-block recordings, which complete immediately through the null-safe
  // processor drain path.
  iree_hal_cmd_block_processor_context_t* processor_context;

  // Number of workers participating in draining this recording.
  uint32_t worker_count;

  // Back-pointer to the queue operation that submitted this recording.
  // Owned by the item from fill time until the final release worker consumes
  // the processor result and completes/fails the operation. Keeping the
  // operation alive until the last drainer exits preserves its resource_set
  // and scope without a separate ownership handoff.
  iree_hal_task_queue_op_t* operation;

  // Allocator used to free the processor context. Snapshotted at fill time so
  // the final release path doesn't chase through queue pointers that
  // may be destroyed during shutdown.
  iree_allocator_t host_allocator;

  // For queue-built recordings (not from a command buffer): the recording
  // whose blocks must be released in the final release path. For command
  // buffer recordings, first_block is NULL and the command buffer's recording
  // remains live through item->operation->resource_set until final release.
  iree_hal_cmd_block_recording_t recording;

  // Next in-flight item whose recording holds collectives, guarded by the
  // queue's collective mutex.
  iree_hal_task_queue_compute_item_t* collective_next;
  // Set once queue teardown has cancelled the item's channel groups.
  bool collective_cancelled;

  // Queue the item belongs to, for collective wakes from transport threads.
  iree_hal_task_queue_t* queue;

  // Next item in an unclaim list returned by the schedule.
  iree_hal_task_queue_compute_item_t* unclaim_next;

  // 1 while the item is linked in pending, so a wake links it at most once.
  iree_atomic_int32_t pending_linked;

  // IREE_HAL_TASK_QUEUE_ITEM_ACTIVE, _PARKED, _WOKEN or _WAKING. A recording
  // that waits only on collective peers is parked: unpublished from the
  // schedule's current without CLOSED, so another recording can run. The
  // collective's ready callback requeues it, holding WAKING while it does.
  iree_atomic_int32_t park_state;
#define IREE_HAL_TASK_QUEUE_ITEM_ACTIVE 0
#define IREE_HAL_TASK_QUEUE_ITEM_PARKED 1
#define IREE_HAL_TASK_QUEUE_ITEM_WOKEN 2
#define IREE_HAL_TASK_QUEUE_ITEM_WAKING 3

  // Per-worker state for block processor drain calls. Each worker maintains
  // a block_sequence counter to detect block transitions. Zero-initialized
  // when the item is filled. Trailing FAM sized to worker_count at allocation.
  iree_hal_cmd_block_processor_worker_state_t worker_states[];
};

// Typed MPSC slist for the compute pending and free pool lists.
IREE_TYPED_ATOMIC_SLIST_WRAPPER(iree_hal_task_queue_compute_item,
                                iree_hal_task_queue_compute_item_t,
                                offsetof(iree_hal_task_queue_compute_item_t,
                                         slist_next));

//===----------------------------------------------------------------------===//
// iree_hal_task_compute_schedule_t
//===----------------------------------------------------------------------===//

// Items whose claim the caller drops with iree_hal_task_compute_item_leave
// after a schedule call returns, outside the revision lock.
typedef struct iree_hal_task_compute_unclaim_list_t {
  // Closed items, linked by unclaim_next; no wake links a closed item again.
  iree_hal_task_queue_compute_item_t* head;
  // The item a pop published, kept off the chain: it may park, wake and be
  // popped again before this list is drained.
  iree_hal_task_queue_compute_item_t* successor;
} iree_hal_task_compute_unclaim_list_t;

// Pops one item from |list|, or returns NULL when it is empty.
iree_hal_task_queue_compute_item_t* iree_hal_task_compute_unclaim_list_pop(
    iree_hal_task_compute_unclaim_list_t* list);

typedef struct iree_hal_task_compute_schedule_t {
  // MPSC list of filled recording items ready to drain. The wake_budget == 1
  // process pushes items after filling; the compute drain function's
  // completer pops the next item when the current recording finishes.
  iree_hal_task_queue_compute_item_slist_t pending;

  // Current recording being drained by workers. Pointer to the active item,
  // or NULL when no recording is active.
  //
  // revision is a seqlock-style publication sequence for this pointer.
  // Writers transition even->odd before changing current and odd->next-even
  // afterwards. Workers snapshot the revision, load this pointer, register on
  // item->drainers, and re-check both revision and pointer before entering
  // the block processor.
  //
  // The publication revision matters because items are recycled at stable
  // addresses. Pointer identity alone does not distinguish "same item, next
  // lifecycle," and a stale worker must not attach itself to a recycled item
  // whose payload has already been reset.
  iree_atomic_intptr_t current;
  iree_atomic_int64_t revision;

  // Compute process drain obligation, set under the revision lock by a direct
  // publication.
  iree_atomic_int32_t* needs_drain;
} iree_hal_task_compute_schedule_t;

// Outcome of iree_hal_task_compute_schedule_acquire.
typedef enum iree_hal_task_compute_acquire_e {
  // No recording is current.
  IREE_HAL_TASK_COMPUTE_ACQUIRE_NONE = 0,
  // A writer is publishing a new current recording.
  IREE_HAL_TASK_COMPUTE_ACQUIRE_UPDATING = 1,
  // A claim was taken on a closed or replaced item; the caller leaves it.
  IREE_HAL_TASK_COMPUTE_ACQUIRE_STALE = 2,
  // A claim was taken on the current item; the caller drains, then leaves.
  IREE_HAL_TASK_COMPUTE_ACQUIRE_OK = 3,
} iree_hal_task_compute_acquire_t;

// Outcome of iree_hal_task_compute_item_begin_park.
typedef enum iree_hal_task_compute_park_e {
  // A collective wake arrived first; the caller keeps draining.
  IREE_HAL_TASK_COMPUTE_PARK_WOKEN = 0,
  // Another drainer parked the item already, or a wake is requeuing it.
  IREE_HAL_TASK_COMPUTE_PARK_ALREADY_PARKED = 1,
  // This call parked the item; the caller rechecks and unpublishes it.
  IREE_HAL_TASK_COMPUTE_PARK_PARKED = 2,
} iree_hal_task_compute_park_t;

// Initializes an empty schedule. |needs_drain| must outlive it.
void iree_hal_task_compute_schedule_initialize(
    iree_atomic_int32_t* needs_drain,
    iree_hal_task_compute_schedule_t* out_schedule);

// Deinitializes |schedule|; the pending list must be empty or discarded.
void iree_hal_task_compute_schedule_deinitialize(
    iree_hal_task_compute_schedule_t* schedule);

// Clears current, the revision and the pending list at shutdown, when no
// worker can be draining.
void iree_hal_task_compute_schedule_reset(
    iree_hal_task_compute_schedule_t* schedule);

// Returns the current item, or NULL.
iree_hal_task_queue_compute_item_t* iree_hal_task_compute_schedule_current(
    iree_hal_task_compute_schedule_t* schedule);

// Registers the calling worker as a drainer of the current item. On STALE and
// OK, |out_item| and |out_generation| identify the claim to leave.
iree_hal_task_compute_acquire_t iree_hal_task_compute_schedule_acquire(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t** out_item, int64_t* out_generation);

// Returns the lifecycle generation stored in the high 32 bits of
// item->drainers.
int64_t iree_hal_task_compute_item_generation(
    iree_hal_task_queue_compute_item_t* item);

// Releases one drainer claim. Returns true if the caller won final release:
// the item is closed and this was its last claim.
bool iree_hal_task_compute_item_leave(iree_hal_task_queue_compute_item_t* item,
                                      int64_t registered_generation);

// Advances the generation of a released item and clears its claim state.
void iree_hal_task_compute_item_reset_released(
    iree_hal_task_queue_compute_item_t* item);

// Publishes a filled |item|: installs it as current if none is, otherwise
// appends it to the pending list. A pending item holds one drainer claim, so
// it cannot be released while linked.
void iree_hal_task_compute_schedule_submit(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item);

// Promotes one pending item if no item is current. Returns true if current is
// non-NULL after the locked check, and false if current was NULL and pending
// was empty or held only closed items, or if another writer holds the revision
// and will either schedule the compute process with new work or leave it
// empty. Every pending item popped joins |unclaim|; closed items are skipped.
bool iree_hal_task_compute_schedule_promote(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_compute_unclaim_list_t* unclaim);

// Closes |item| after its recording completed. The first close stops later
// wakes from requeuing it and, if |item| is still current, publishes the next
// pending item. Returns true if it published a non-NULL successor.
bool iree_hal_task_compute_schedule_close(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item,
    iree_hal_task_compute_unclaim_list_t* unclaim);

// Handles a collective wake for |item| from any thread: requeues a parked
// item, otherwise records the wake for a drainer about to park. Never drops a
// claim, so it never makes the caller release |item|.
void iree_hal_task_compute_schedule_wake(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item);

// Begins parking |item|, which waits only on collective peers.
iree_hal_task_compute_park_t iree_hal_task_compute_item_begin_park(
    iree_hal_task_queue_compute_item_t* item);

// Undoes a park after the recheck found the item no longer waits. Returns
// false if a wake requeued it meanwhile.
bool iree_hal_task_compute_item_cancel_park(
    iree_hal_task_queue_compute_item_t* item);

// Unpublishes a parked |item| if it is current, installing the next pending
// item. Returns true if a non-NULL successor was published.
bool iree_hal_task_compute_schedule_unpublish(
    iree_hal_task_compute_schedule_t* schedule,
    iree_hal_task_queue_compute_item_t* item,
    iree_hal_task_compute_unclaim_list_t* unclaim);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVERS_LOCAL_TASK_COMPUTE_SCHEDULE_H_
