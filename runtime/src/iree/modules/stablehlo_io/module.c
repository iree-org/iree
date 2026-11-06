// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/modules/stablehlo_io/module.h"

#include "iree/base/internal/atomics.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/memory/fixed_block_allocator.h"
#include "iree/modules/hal/types.h"

#define IREE_STABLEHLO_IO_MODULE_VERSION_0_0 0x00000000u
// Adds the asynchronous exports.
#define IREE_STABLEHLO_IO_MODULE_VERSION_0_1 0x00000001u
// Adds consolidate_async.
#define IREE_STABLEHLO_IO_MODULE_VERSION_0_2 0x00000002u
#define IREE_STABLEHLO_IO_MODULE_VERSION_LATEST \
  IREE_STABLEHLO_IO_MODULE_VERSION_0_2

//===----------------------------------------------------------------------===//
// iree_stablehlo_io_snapshot_pool_t
//===----------------------------------------------------------------------===//

// Preallocated host slots holding snapshots. Every live snapshot buffer
// retains the pool, so the pool outlives its queues while one survives.
typedef struct iree_stablehlo_io_snapshot_pool_t
    iree_stablehlo_io_snapshot_pool_t;

// The release callback data of the buffer occupying one slot.
typedef struct iree_stablehlo_io_snapshot_slot_t {
  iree_stablehlo_io_snapshot_pool_t* pool;
  uint32_t index;
} iree_stablehlo_io_snapshot_slot_t;

struct iree_stablehlo_io_snapshot_pool_t {
  iree_atomic_ref_count_t ref_count;
  iree_allocator_t host_allocator;
  iree_host_size_t slot_count;
  iree_host_size_t slot_size;
  iree_hal_memory_fixed_block_allocator_t* slots;
  uint8_t* storage;
  iree_stablehlo_io_snapshot_slot_t slot_data[];
};

static void iree_stablehlo_io_snapshot_pool_release(
    iree_stablehlo_io_snapshot_pool_t* pool) {
  if (pool && iree_atomic_ref_count_dec(&pool->ref_count) == 1) {
    iree_allocator_free_aligned(pool->host_allocator, pool->storage);
    if (pool->slots) iree_hal_memory_fixed_block_allocator_free(pool->slots);
    iree_allocator_free(pool->host_allocator, pool);
  }
}

static iree_status_t iree_stablehlo_io_snapshot_pool_create(
    iree_host_size_t slot_count, iree_host_size_t slot_size,
    iree_allocator_t host_allocator,
    iree_stablehlo_io_snapshot_pool_t** out_pool) {
  *out_pool = NULL;
  // Each slot starts where a heap buffer may wrap it.
  const iree_host_size_t alignment = IREE_HAL_HEAP_BUFFER_ALIGNMENT;
  iree_host_size_t stride = 0;
  iree_host_size_t storage_size = 0;
  iree_host_size_t pool_size = 0;
  bool valid = slot_size &&
               slot_count <= IREE_HAL_MEMORY_FIXED_BLOCK_ALLOCATOR_MAX_BLOCKS &&
               iree_host_size_checked_add(slot_size, alignment - 1, &stride);
  stride &= ~(alignment - 1);
  if (!valid ||
      !iree_host_size_checked_mul(stride, slot_count, &storage_size) ||
      !iree_host_size_checked_mul_add(
          sizeof(iree_stablehlo_io_snapshot_pool_t), slot_count,
          sizeof(iree_stablehlo_io_snapshot_slot_t), &pool_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "stablehlo_io cannot hold %" PRIhsz
                            " snapshot slots of %" PRIhsz " bytes",
                            slot_count, slot_size);
  }
  iree_stablehlo_io_snapshot_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, pool_size, (void**)&pool));
  memset(pool, 0, pool_size);
  iree_atomic_ref_count_init(&pool->ref_count);
  pool->host_allocator = host_allocator;
  pool->slot_count = slot_count;
  pool->slot_size = slot_size;
  for (iree_host_size_t i = 0; i < slot_count; ++i) {
    pool->slot_data[i].pool = pool;
    pool->slot_data[i].index = (uint32_t)i;
  }
  iree_hal_memory_fixed_block_allocator_options_t options = {
      .block_size = stride,
      .block_count = (uint32_t)slot_count,
  };
  iree_status_t status = iree_hal_memory_fixed_block_allocator_allocate(
      options, host_allocator, &pool->slots);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_aligned(
        host_allocator, storage_size, alignment, 0, (void**)&pool->storage);
  }
  if (!iree_status_is_ok(status)) {
    iree_stablehlo_io_snapshot_pool_release(pool);
    return status;
  }
  *out_pool = pool;
  return iree_ok_status();
}

static void iree_stablehlo_io_snapshot_slot_release(void* user_data,
                                                    iree_hal_buffer_t* buffer) {
  iree_stablehlo_io_snapshot_slot_t* slot =
      (iree_stablehlo_io_snapshot_slot_t*)user_data;
  iree_stablehlo_io_snapshot_pool_t* pool = slot->pool;
  iree_hal_memory_fixed_block_allocator_release(pool->slots, slot->index,
                                                /*death_frontier=*/NULL);
  iree_stablehlo_io_snapshot_pool_release(pool);
}

// Wraps a free slot in a host-local buffer of |length| bytes whose final
// release returns the slot; |out_data| is the slot memory.
static iree_status_t iree_stablehlo_io_snapshot_pool_acquire(
    iree_stablehlo_io_snapshot_pool_t* pool, iree_device_size_t length,
    iree_hal_buffer_t** out_buffer, uint8_t** out_data) {
  *out_buffer = NULL;
  *out_data = NULL;
  if (length > pool->slot_size) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "stablehlo_io snapshot of %" PRIdsz
                            " bytes exceeds the slot size of %" PRIhsz,
                            length, pool->slot_size);
  }
  iree_hal_memory_fixed_block_allocator_allocation_t allocation;
  iree_hal_memory_fixed_block_allocator_acquire_result_t result;
  IREE_RETURN_IF_ERROR(iree_hal_memory_fixed_block_allocator_try_acquire(
      pool->slots, &allocation, &result));
  if (result == IREE_HAL_MEMORY_FIXED_BLOCK_ALLOCATOR_ACQUIRE_EXHAUSTED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "stablehlo_io snapshots hold all %" PRIhsz " slots",
                            pool->slot_count);
  }
  uint8_t* data = pool->storage + allocation.offset;
  iree_hal_buffer_placement_t placement = {
      .device = NULL,
      .queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY,
      .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE,
  };
  iree_hal_buffer_release_callback_t release_callback = {
      .fn = iree_stablehlo_io_snapshot_slot_release,
      .user_data = &pool->slot_data[allocation.block_index],
  };
  iree_atomic_ref_count_inc(&pool->ref_count);
  iree_status_t status = iree_hal_heap_buffer_wrap(
      placement,
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      IREE_HAL_MEMORY_ACCESS_ALL,
      // Local queues copy through a persistent mapping.
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING |
          IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT,
      length, iree_make_byte_span(data, (iree_host_size_t)length),
      release_callback, pool->host_allocator, out_buffer);
  if (!iree_status_is_ok(status)) {
    // A failed wrap never calls its release callback.
    iree_stablehlo_io_snapshot_slot_release(release_callback.user_data, NULL);
    return status;
  }
  *out_data = data;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_stablehlo_io_queues_t
//===----------------------------------------------------------------------===//

typedef enum iree_stablehlo_io_queue_kind_e {
  IREE_STABLEHLO_IO_QUEUE_INFEED = 0,
  IREE_STABLEHLO_IO_QUEUE_OUTFEED,
  IREE_STABLEHLO_IO_QUEUE_RECV,
  IREE_STABLEHLO_IO_QUEUE_SEND,
  // A pending summary of earlier requests; it holds no values and no queue
  // matches it.
  IREE_STABLEHLO_IO_QUEUE_SUMMARY,
} iree_stablehlo_io_queue_kind_t;

typedef enum iree_stablehlo_io_entry_state_e {
  // Queued: a receive may reserve it, or the host may pop it.
  IREE_STABLEHLO_IO_ENTRY_READY = 0,
  // Being admitted by a request; settling leaves it alone.
  IREE_STABLEHLO_IO_ENTRY_ADMITTING,
  // Handed to a receive whose signal fence has not been reached.
  IREE_STABLEHLO_IO_ENTRY_RESERVED,
  // A send, outfeed or summary whose queue operation has not completed.
  IREE_STABLEHLO_IO_ENTRY_PENDING,
} iree_stablehlo_io_entry_state_t;

// One queued list of buffer views. Config-keyed entries store the config
// string inline; channel-keyed entries leave it empty.
typedef struct iree_stablehlo_io_entry_t {
  struct iree_stablehlo_io_entry_t* next;
  iree_stablehlo_io_queue_kind_t kind;
  iree_stablehlo_io_entry_state_t state;
  int64_t channel;
  iree_vm_list_t* values;
  // Reached when the contents of |values| are; NULL when they are already.
  iree_hal_fence_t* ready_fence;
  // The signal fence of the request holding a reserved or pending entry.
  iree_hal_fence_t* request_fence;
  iree_host_size_t config_length;
  char config[];
} iree_stablehlo_io_entry_t;

struct iree_stablehlo_io_queues_t {
  iree_atomic_ref_count_t ref_count;
  iree_allocator_t host_allocator;
  iree_slim_mutex_t mutex;
  // Entries of every queue in arrival order; each queue is the subsequence
  // with its kind and key.
  iree_stablehlo_io_entry_t* head;
  iree_stablehlo_io_entry_t* tail;
  iree_host_size_t entry_count;
  // Bound on |entry_count|; 0 when unbounded.
  iree_host_size_t entry_capacity;
  iree_host_size_t max_config_length;
  // Unused entries of bounded queues, carved from |entry_storage|.
  iree_stablehlo_io_entry_t* free_entries;
  void* entry_storage;
  bool shutdown;
  // Entries in the ADMITTING state; drain waits for them to commit or roll
  // back.
  iree_host_size_t admitting_count;
  // Posted when |admitting_count| reaches zero.
  iree_notification_t admitted;
  // Slots for snapshots; NULL when they come from the device allocator.
  iree_stablehlo_io_snapshot_pool_t* snapshot_pool;
};

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_create_with_options(
    const iree_stablehlo_io_queues_options_t* options,
    iree_allocator_t host_allocator, iree_stablehlo_io_queues_t** out_queues) {
  IREE_ASSERT_ARGUMENT(options);
  IREE_ASSERT_ARGUMENT(out_queues);
  *out_queues = NULL;
  iree_host_size_t stride = 0;
  iree_host_size_t storage_size = 0;
  if (options->entry_capacity) {
    const iree_host_size_t alignment = iree_alignof(iree_stablehlo_io_entry_t);
    bool valid =
        iree_host_size_checked_add(sizeof(iree_stablehlo_io_entry_t),
                                   options->max_config_length, &stride) &&
        iree_host_size_checked_add(stride, alignment - 1, &stride);
    stride &= ~(alignment - 1);
    if (!valid || !iree_host_size_checked_mul(stride, options->entry_capacity,
                                              &storage_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "stablehlo_io storage for %" PRIhsz
                              " entries of %" PRIhsz " config bytes overflows",
                              options->entry_capacity,
                              options->max_config_length);
    }
  }
  iree_stablehlo_io_snapshot_pool_t* snapshot_pool = NULL;
  if (options->snapshot_slot_count) {
    IREE_RETURN_IF_ERROR(iree_stablehlo_io_snapshot_pool_create(
        options->snapshot_slot_count, options->snapshot_slot_size,
        host_allocator, &snapshot_pool));
  }
  iree_stablehlo_io_queues_t* queues = NULL;
  iree_status_t status =
      iree_allocator_malloc(host_allocator, sizeof(*queues), (void**)&queues);
  if (!iree_status_is_ok(status)) {
    iree_stablehlo_io_snapshot_pool_release(snapshot_pool);
    return status;
  }
  memset(queues, 0, sizeof(*queues));
  queues->snapshot_pool = snapshot_pool;
  iree_atomic_ref_count_init(&queues->ref_count);
  queues->host_allocator = host_allocator;
  iree_slim_mutex_initialize(&queues->mutex);
  iree_notification_initialize(&queues->admitted);
  queues->entry_capacity = options->entry_capacity;
  queues->max_config_length = options->max_config_length;
  if (options->entry_capacity) {
    status = iree_allocator_malloc(host_allocator, storage_size,
                                   &queues->entry_storage);
    if (!iree_status_is_ok(status)) {
      iree_stablehlo_io_snapshot_pool_release(snapshot_pool);
      iree_notification_deinitialize(&queues->admitted);
      iree_slim_mutex_deinitialize(&queues->mutex);
      iree_allocator_free(host_allocator, queues);
      return status;
    }
    for (iree_host_size_t i = options->entry_capacity; i > 0; --i) {
      iree_stablehlo_io_entry_t* entry =
          (iree_stablehlo_io_entry_t*)((uint8_t*)queues->entry_storage +
                                       (i - 1) * stride);
      entry->next = queues->free_entries;
      queues->free_entries = entry;
    }
  }
  *out_queues = queues;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_create(
    iree_allocator_t host_allocator, iree_stablehlo_io_queues_t** out_queues) {
  iree_stablehlo_io_queues_options_t options = {0};
  return iree_stablehlo_io_queues_create_with_options(&options, host_allocator,
                                                      out_queues);
}

// Takes an unused entry under the lock, keeping bounded queues within their
// capacity.
static iree_status_t iree_stablehlo_io_entry_acquire(
    iree_stablehlo_io_queues_t* queues, iree_host_size_t config_length,
    iree_stablehlo_io_entry_t** out_entry) {
  *out_entry = NULL;
  if (queues->shutdown) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stablehlo_io queues are shut down");
  }
  iree_stablehlo_io_entry_t* entry = NULL;
  if (queues->entry_capacity) {
    if (config_length > queues->max_config_length) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "stablehlo_io config of %" PRIhsz
                              " bytes exceeds the bound of %" PRIhsz,
                              config_length, queues->max_config_length);
    }
    if (!queues->free_entries) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "stablehlo_io queues hold their capacity of "
                              "%" PRIhsz " entries",
                              queues->entry_capacity);
    }
    entry = queues->free_entries;
    queues->free_entries = entry->next;
  } else {
    iree_host_size_t allocation_size = 0;
    if (!iree_host_size_checked_add(sizeof(*entry), config_length,
                                    &allocation_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "stablehlo_io entry size overflows");
    }
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        queues->host_allocator, allocation_size, (void**)&entry));
  }
  memset(entry, 0, sizeof(*entry));
  ++queues->entry_count;
  *out_entry = entry;
  return iree_ok_status();
}

// Returns |entry| to the unused entries under the lock.
static void iree_stablehlo_io_entry_release(iree_stablehlo_io_queues_t* queues,
                                            iree_stablehlo_io_entry_t* entry) {
  iree_vm_list_release(entry->values);
  iree_hal_fence_release(entry->ready_fence);
  iree_hal_fence_release(entry->request_fence);
  --queues->entry_count;
  if (queues->entry_capacity) {
    entry->next = queues->free_entries;
    queues->free_entries = entry;
  } else {
    iree_allocator_free(queues->host_allocator, entry);
  }
}

static void iree_stablehlo_io_queues_append(iree_stablehlo_io_queues_t* queues,
                                            iree_stablehlo_io_entry_t* entry) {
  entry->next = NULL;
  if (queues->tail) {
    queues->tail->next = entry;
  } else {
    queues->head = entry;
  }
  queues->tail = entry;
}

static void iree_stablehlo_io_queues_unlink(iree_stablehlo_io_queues_t* queues,
                                            iree_stablehlo_io_entry_t* previous,
                                            iree_stablehlo_io_entry_t* entry) {
  if (previous) {
    previous->next = entry->next;
  } else {
    queues->head = entry->next;
  }
  if (queues->tail == entry) queues->tail = previous;
}

static void iree_stablehlo_io_queues_remove(iree_stablehlo_io_queues_t* queues,
                                            iree_stablehlo_io_entry_t* entry) {
  iree_stablehlo_io_entry_t* previous = NULL;
  for (iree_stablehlo_io_entry_t* it = queues->head; it;
       previous = it, it = it->next) {
    if (it == entry) {
      iree_stablehlo_io_queues_unlink(queues, previous, entry);
      return;
    }
  }
}

// Marks |entry| as being admitted, under the lock.
static void iree_stablehlo_io_admission_begin(
    iree_stablehlo_io_queues_t* queues, iree_stablehlo_io_entry_t* entry) {
  entry->state = IREE_STABLEHLO_IO_ENTRY_ADMITTING;
  ++queues->admitting_count;
}

// Ends an admission after its entry committed or rolled back, under the lock.
static void iree_stablehlo_io_admission_end(
    iree_stablehlo_io_queues_t* queues) {
  if (--queues->admitting_count == 0) {
    iree_notification_post(&queues->admitted, IREE_ALL_WAITERS);
  }
}

static void iree_stablehlo_io_queues_destroy(
    iree_stablehlo_io_queues_t* queues) {
  // Queue operations still in flight retain the buffers they access.
  iree_stablehlo_io_entry_t* entry = queues->head;
  while (entry) {
    iree_stablehlo_io_entry_t* next = entry->next;
    iree_stablehlo_io_entry_release(queues, entry);
    entry = next;
  }
  iree_allocator_free(queues->host_allocator, queues->entry_storage);
  iree_stablehlo_io_snapshot_pool_release(queues->snapshot_pool);
  iree_notification_deinitialize(&queues->admitted);
  iree_slim_mutex_deinitialize(&queues->mutex);
  iree_allocator_free(queues->host_allocator, queues);
}

IREE_API_EXPORT void iree_stablehlo_io_queues_retain(
    iree_stablehlo_io_queues_t* queues) {
  if (queues) iree_atomic_ref_count_inc(&queues->ref_count);
}

IREE_API_EXPORT void iree_stablehlo_io_queues_release(
    iree_stablehlo_io_queues_t* queues) {
  if (queues && iree_atomic_ref_count_dec(&queues->ref_count) == 1) {
    iree_stablehlo_io_queues_destroy(queues);
  }
}

// Settles, under the lock, every request whose signal fence was reached or
// failed: a completed receive consumes its entry and a failed one returns it to
// its place; a completed send becomes poppable and a failed one is dropped; a
// summary is dropped either way.
static void iree_stablehlo_io_queues_settle(
    iree_stablehlo_io_queues_t* queues) {
  iree_stablehlo_io_entry_t* previous = NULL;
  iree_stablehlo_io_entry_t* entry = queues->head;
  while (entry) {
    iree_stablehlo_io_entry_t* next = entry->next;
    bool remove = false;
    if (entry->state == IREE_STABLEHLO_IO_ENTRY_RESERVED ||
        entry->state == IREE_STABLEHLO_IO_ENTRY_PENDING) {
      iree_status_t status = iree_hal_fence_query(entry->request_fence);
      iree_status_code_t code = iree_status_code(status);
      iree_status_ignore(status);
      if (code != IREE_STATUS_DEFERRED) {
        bool reached = code == IREE_STATUS_OK;
        iree_hal_fence_release(entry->request_fence);
        entry->request_fence = NULL;
        if (entry->kind == IREE_STABLEHLO_IO_QUEUE_SUMMARY) {
          remove = true;
        } else if (entry->state == IREE_STABLEHLO_IO_ENTRY_RESERVED) {
          remove = reached;
        } else {
          remove = !reached;
        }
        entry->state = IREE_STABLEHLO_IO_ENTRY_READY;
      }
    }
    if (remove) {
      iree_stablehlo_io_queues_unlink(queues, previous, entry);
      iree_stablehlo_io_entry_release(queues, entry);
    } else {
      previous = entry;
    }
    entry = next;
  }
}

static bool iree_stablehlo_io_entry_matches(iree_stablehlo_io_entry_t* entry,
                                            iree_stablehlo_io_queue_kind_t kind,
                                            iree_string_view_t config,
                                            int64_t channel) {
  if (entry->kind != kind) return false;
  bool keyed_by_config = kind == IREE_STABLEHLO_IO_QUEUE_INFEED ||
                         kind == IREE_STABLEHLO_IO_QUEUE_OUTFEED;
  return keyed_by_config
             ? iree_string_view_equal(
                   iree_make_string_view(entry->config, entry->config_length),
                   config)
             : entry->channel == channel;
}

static iree_status_t iree_stablehlo_io_make_empty_status(
    iree_stablehlo_io_queue_kind_t kind, iree_string_view_t config,
    int64_t channel) {
  static const char* kNames[] = {"infeed", "outfeed", "recv", "send"};
  bool keyed_by_config = kind == IREE_STABLEHLO_IO_QUEUE_INFEED ||
                         kind == IREE_STABLEHLO_IO_QUEUE_OUTFEED;
  return keyed_by_config
             ? iree_make_status(IREE_STATUS_UNAVAILABLE,
                                "stablehlo_io %s queue '%.*s' is empty",
                                kNames[kind], (int)config.size, config.data)
             : iree_make_status(IREE_STATUS_UNAVAILABLE,
                                "stablehlo_io %s queue of channel %" PRId64
                                " is empty",
                                kNames[kind], channel);
}

// Returns the oldest entry of the queue, or of its ready entries when
// |ready_only|, under the lock.
static iree_stablehlo_io_entry_t* iree_stablehlo_io_queues_find(
    iree_stablehlo_io_queues_t* queues, iree_stablehlo_io_queue_kind_t kind,
    iree_string_view_t config, int64_t channel, bool ready_only,
    iree_stablehlo_io_entry_t** out_previous) {
  iree_stablehlo_io_entry_t* previous = NULL;
  for (iree_stablehlo_io_entry_t* entry = queues->head; entry;
       previous = entry, entry = entry->next) {
    if (!iree_stablehlo_io_entry_matches(entry, kind, config, channel)) {
      continue;
    }
    if (ready_only && entry->state != IREE_STABLEHLO_IO_ENTRY_READY) continue;
    if (out_previous) *out_previous = previous;
    return entry;
  }
  return NULL;
}

static iree_status_t iree_stablehlo_io_check_buffer_views(
    iree_vm_list_t* values) {
  if (!values) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stablehlo_io values must be a list");
  }
  for (iree_host_size_t i = 0; i < iree_vm_list_size(values); ++i) {
    if (!iree_vm_list_get_buffer_view_assign(values, i)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "stablehlo_io value %" PRIhsz " is not a buffer view", i);
    }
  }
  return iree_ok_status();
}

// Appends a ready entry holding |values| to the queue |kind| keyed by |config|
// or |channel|.
static iree_status_t iree_stablehlo_io_queues_push(
    iree_stablehlo_io_queues_t* queues, iree_stablehlo_io_queue_kind_t kind,
    iree_string_view_t config, int64_t channel, iree_vm_list_t* values,
    iree_hal_fence_t* ready_fence) {
  iree_slim_mutex_lock(&queues->mutex);
  iree_stablehlo_io_queues_settle(queues);
  iree_stablehlo_io_entry_t* entry = NULL;
  iree_status_t status =
      iree_stablehlo_io_entry_acquire(queues, config.size, &entry);
  if (iree_status_is_ok(status)) {
    entry->kind = kind;
    entry->channel = channel;
    entry->values = values;
    iree_vm_list_retain(values);
    entry->ready_fence = ready_fence;
    iree_hal_fence_retain(ready_fence);
    entry->config_length = config.size;
    memcpy(entry->config, config.data, config.size);
    iree_stablehlo_io_queues_append(queues, entry);
  }
  iree_slim_mutex_unlock(&queues->mutex);
  return status;
}

// Removes the oldest entry of queue |kind| keyed by |config| or |channel|. The
// oldest must be ready.
static iree_status_t iree_stablehlo_io_queues_pop(
    iree_stablehlo_io_queues_t* queues, iree_stablehlo_io_queue_kind_t kind,
    iree_string_view_t config, int64_t channel, iree_vm_list_t** out_values) {
  *out_values = NULL;
  iree_slim_mutex_lock(&queues->mutex);
  iree_stablehlo_io_queues_settle(queues);
  iree_stablehlo_io_entry_t* previous = NULL;
  iree_stablehlo_io_entry_t* found = iree_stablehlo_io_queues_find(
      queues, kind, config, channel, /*ready_only=*/false, &previous);
  if (found && found->state != IREE_STABLEHLO_IO_ENTRY_READY) found = NULL;
  if (found) {
    iree_stablehlo_io_queues_unlink(queues, previous, found);
    *out_values = found->values;
    found->values = NULL;
    iree_stablehlo_io_entry_release(queues, found);
  }
  iree_slim_mutex_unlock(&queues->mutex);
  return found ? iree_ok_status()
               : iree_stablehlo_io_make_empty_status(kind, config, channel);
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_push_infeed_ready(
    iree_stablehlo_io_queues_t* queues, iree_string_view_t config,
    iree_vm_list_t* values, iree_hal_fence_t* ready_fence) {
  IREE_ASSERT_ARGUMENT(queues);
  IREE_RETURN_IF_ERROR(iree_stablehlo_io_check_buffer_views(values));
  return iree_stablehlo_io_queues_push(queues, IREE_STABLEHLO_IO_QUEUE_INFEED,
                                       config, 0, values, ready_fence);
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_push_infeed(
    iree_stablehlo_io_queues_t* queues, iree_string_view_t config,
    iree_vm_list_t* values) {
  return iree_stablehlo_io_queues_push_infeed_ready(queues, config, values,
                                                    /*ready_fence=*/NULL);
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_push_recv_ready(
    iree_stablehlo_io_queues_t* queues, int64_t channel, iree_vm_list_t* values,
    iree_hal_fence_t* ready_fence) {
  IREE_ASSERT_ARGUMENT(queues);
  IREE_RETURN_IF_ERROR(iree_stablehlo_io_check_buffer_views(values));
  return iree_stablehlo_io_queues_push(queues, IREE_STABLEHLO_IO_QUEUE_RECV,
                                       iree_string_view_empty(), channel,
                                       values, ready_fence);
}

IREE_API_EXPORT iree_status_t
iree_stablehlo_io_queues_push_recv(iree_stablehlo_io_queues_t* queues,
                                   int64_t channel, iree_vm_list_t* values) {
  return iree_stablehlo_io_queues_push_recv_ready(queues, channel, values,
                                                  /*ready_fence=*/NULL);
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_pop_outfeed(
    iree_stablehlo_io_queues_t* queues, iree_string_view_t config,
    iree_vm_list_t** out_values) {
  IREE_ASSERT_ARGUMENT(queues);
  IREE_ASSERT_ARGUMENT(out_values);
  return iree_stablehlo_io_queues_pop(queues, IREE_STABLEHLO_IO_QUEUE_OUTFEED,
                                      config, 0, out_values);
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_pop_send(
    iree_stablehlo_io_queues_t* queues, int64_t channel,
    iree_vm_list_t** out_values) {
  IREE_ASSERT_ARGUMENT(queues);
  IREE_ASSERT_ARGUMENT(out_values);
  return iree_stablehlo_io_queues_pop(queues, IREE_STABLEHLO_IO_QUEUE_SEND,
                                      iree_string_view_empty(), channel,
                                      out_values);
}

IREE_API_EXPORT void iree_stablehlo_io_queues_shutdown(
    iree_stablehlo_io_queues_t* queues) {
  IREE_ASSERT_ARGUMENT(queues);
  iree_slim_mutex_lock(&queues->mutex);
  queues->shutdown = true;
  iree_slim_mutex_unlock(&queues->mutex);
}

IREE_API_EXPORT iree_host_size_t
iree_stablehlo_io_queues_entry_count(iree_stablehlo_io_queues_t* queues) {
  iree_slim_mutex_lock(&queues->mutex);
  iree_stablehlo_io_queues_settle(queues);
  iree_host_size_t count = queues->entry_count;
  iree_slim_mutex_unlock(&queues->mutex);
  return count;
}

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_wait_idle(
    iree_stablehlo_io_queues_t* queues, iree_timeout_t timeout) {
  IREE_ASSERT_ARGUMENT(queues);
  iree_timeout_t deadline =
      iree_make_deadline(iree_timeout_as_deadline_ns(timeout));
  while (true) {
    // Joins the fences of the requests outstanding now.
    iree_hal_fence_t* pending = NULL;
    iree_slim_mutex_lock(&queues->mutex);
    iree_stablehlo_io_queues_settle(queues);
    if (queues->admitting_count) {
      // Prepared under the lock, so the post of the last admission is seen.
      iree_wait_token_t token =
          iree_notification_prepare_wait(&queues->admitted);
      iree_slim_mutex_unlock(&queues->mutex);
      if (!iree_notification_commit_wait(
              &queues->admitted, token, IREE_DURATION_ZERO,
              iree_timeout_as_deadline_ns(deadline))) {
        return iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED);
      }
      continue;
    }
    // A request fence may hold several timepoints.
    iree_host_size_t count = 0;
    iree_status_t status = iree_ok_status();
    for (iree_stablehlo_io_entry_t* entry = queues->head;
         entry && iree_status_is_ok(status); entry = entry->next) {
      if (entry->request_fence &&
          !iree_host_size_checked_add(
              count, iree_hal_fence_semaphore_list(entry->request_fence).count,
              &count)) {
        status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "stablehlo_io request timepoints overflow");
      }
    }
    if (iree_status_is_ok(status) && count) {
      status = iree_hal_fence_create(count, queues->host_allocator, &pending);
      for (iree_stablehlo_io_entry_t* entry = queues->head;
           entry && iree_status_is_ok(status); entry = entry->next) {
        if (entry->request_fence) {
          status = iree_hal_fence_extend(pending, entry->request_fence);
        }
      }
    }
    iree_slim_mutex_unlock(&queues->mutex);
    if (!iree_status_is_ok(status) || !pending) {
      iree_hal_fence_release(pending);
      return status;
    }
    status = iree_hal_fence_wait(pending, deadline, IREE_ASYNC_WAIT_FLAG_NONE);
    iree_hal_fence_release(pending);
    if (iree_status_is_deadline_exceeded(status)) return status;
    // A failed request settles like a completed one.
    iree_status_ignore(status);
  }
}

//===----------------------------------------------------------------------===//
// Module type definitions
//===----------------------------------------------------------------------===//

typedef struct iree_stablehlo_io_module_t {
  iree_allocator_t host_allocator;
  iree_hal_device_t* device;
  iree_stablehlo_io_queues_t* queues;
} iree_stablehlo_io_module_t;

#define IREE_STABLEHLO_IO_MODULE_CAST(module)        \
  (iree_stablehlo_io_module_t*)((uint8_t*)(module) + \
                                iree_vm_native_module_size())

typedef struct iree_stablehlo_io_module_state_t {
  iree_allocator_t host_allocator;
} iree_stablehlo_io_module_state_t;

static void IREE_API_PTR iree_stablehlo_io_module_destroy(void* base_module) {
  iree_stablehlo_io_module_t* module =
      IREE_STABLEHLO_IO_MODULE_CAST(base_module);
  iree_stablehlo_io_queues_release(module->queues);
  iree_hal_device_release(module->device);
}

static iree_status_t IREE_API_PTR iree_stablehlo_io_module_alloc_state(
    void* self, iree_allocator_t host_allocator,
    iree_vm_module_state_t** out_module_state) {
  iree_stablehlo_io_module_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*state), (void**)&state));
  state->host_allocator = host_allocator;
  *out_module_state = (iree_vm_module_state_t*)state;
  return iree_ok_status();
}

static void IREE_API_PTR iree_stablehlo_io_module_free_state(
    void* self, iree_vm_module_state_t* module_state) {
  iree_stablehlo_io_module_state_t* state =
      (iree_stablehlo_io_module_state_t*)module_state;
  iree_allocator_free(state->host_allocator, state);
}

static iree_status_t IREE_API_PTR iree_stablehlo_io_module_fork_state(
    void* self, iree_vm_module_state_t* parent_state,
    iree_allocator_t host_allocator, iree_vm_module_state_t** out_child_state) {
  // The state holds nothing but its allocator; the queues are module-wide.
  return iree_stablehlo_io_module_alloc_state(self, host_allocator,
                                              out_child_state);
}

static iree_status_t iree_stablehlo_io_check_channel(int64_t type,
                                                     int64_t expected,
                                                     const char* op) {
  if (type != expected) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stablehlo_io %s expects channel type %" PRId64
                            ", got %" PRId64,
                            op, expected, type);
  }
  return iree_ok_status();
}

// Snapshots each buffer view of |values| into a new host-local buffer with
// one transfer submitted after |wait| that signals |signal|.
static iree_status_t iree_stablehlo_io_submit_copies(
    iree_stablehlo_io_module_t* module, iree_vm_list_t* values,
    iree_hal_fence_t* wait, iree_hal_fence_t* signal,
    iree_vm_list_t** out_snapshot) {
  *out_snapshot = NULL;
  iree_host_size_t count = iree_vm_list_size(values);
  iree_hal_semaphore_list_t wait_list = iree_hal_fence_semaphore_list(wait);
  iree_hal_semaphore_list_t signal_list = iree_hal_fence_semaphore_list(signal);
  iree_vm_list_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                           count, module->host_allocator,
                                           &snapshot));
  if (count == 0) {
    iree_status_t status = iree_hal_device_queue_barrier(
        module->device, IREE_HAL_QUEUE_AFFINITY_ANY, wait_list, signal_list,
        IREE_HAL_EXECUTE_FLAG_NONE);
    if (!iree_status_is_ok(status)) {
      iree_vm_list_release(snapshot);
      return status;
    }
    *out_snapshot = snapshot;
    return iree_ok_status();
  }
  iree_hal_command_buffer_t* command_buffer = NULL;
  iree_status_t status = iree_hal_command_buffer_create(
      module->device, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER, IREE_HAL_QUEUE_AFFINITY_ANY,
      /*binding_capacity=*/0, &command_buffer);
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_begin(command_buffer);
  }
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    iree_hal_buffer_view_t* view =
        iree_vm_list_get_buffer_view_assign(values, i);
    iree_device_size_t length = iree_hal_buffer_view_byte_length(view);
    iree_hal_buffer_params_t params = {
        .type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING,
    };
    iree_hal_buffer_t* buffer = NULL;
    if (module->queues->snapshot_pool) {
      uint8_t* slot = NULL;
      status = iree_stablehlo_io_snapshot_pool_acquire(
          module->queues->snapshot_pool, length, &buffer, &slot);
    } else {
      status = iree_hal_allocator_allocate_buffer(
          iree_hal_device_allocator(module->device), params, length, &buffer);
    }
    iree_hal_buffer_view_t* copy = NULL;
    if (iree_status_is_ok(status)) {
      status = iree_hal_buffer_view_create_like(buffer, view,
                                                module->host_allocator, &copy);
    }
    if (iree_status_is_ok(status) && length) {
      status = iree_hal_command_buffer_copy_buffer(
          command_buffer,
          iree_hal_make_buffer_ref(iree_hal_buffer_view_buffer(view), 0,
                                   length),
          iree_hal_make_buffer_ref(buffer, 0, length), IREE_HAL_COPY_FLAG_NONE);
    }
    iree_hal_buffer_release(buffer);
    if (iree_status_is_ok(status)) {
      iree_vm_ref_t ref = iree_hal_buffer_view_move_ref(copy);
      status = iree_vm_list_push_ref_move(snapshot, &ref);
      iree_vm_ref_release(&ref);
    } else {
      iree_hal_buffer_view_release(copy);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_queue_execute(
        module->device, IREE_HAL_QUEUE_AFFINITY_ANY, wait_list, signal_list,
        command_buffer, iree_hal_buffer_binding_table_empty(),
        IREE_HAL_EXECUTE_FLAG_NONE);
  }
  iree_hal_command_buffer_release(command_buffer);
  if (!iree_status_is_ok(status)) {
    iree_vm_list_release(snapshot);
    return status;
  }
  *out_snapshot = snapshot;
  return iree_ok_status();
}

// Fails |signal| with a copy of |status| and returns |status|.
static iree_status_t iree_stablehlo_io_refuse(iree_hal_fence_t* signal,
                                              iree_status_t status) {
  iree_hal_fence_fail(signal, iree_status_clone(status));
  return status;
}

// Reserves the oldest ready entry of a receive queue, returns its buffer views
// at once and signals |signal| when |wait| and the entry's contents are ready.
static iree_status_t iree_stablehlo_io_receive_async(
    iree_stablehlo_io_module_t* self, iree_stablehlo_io_queue_kind_t kind,
    iree_string_view_t config, int64_t channel, iree_hal_fence_t* wait,
    iree_hal_fence_t* signal, iree_vm_ref_t* out_ref) {
  iree_stablehlo_io_queues_t* queues = self->queues;
  iree_slim_mutex_lock(&queues->mutex);
  iree_stablehlo_io_queues_settle(queues);
  iree_status_t status = iree_ok_status();
  iree_stablehlo_io_entry_t* entry = NULL;
  if (queues->shutdown) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "stablehlo_io queues are shut down");
  } else {
    entry = iree_stablehlo_io_queues_find(queues, kind, config, channel,
                                          /*ready_only=*/true, NULL);
    if (entry) {
      iree_stablehlo_io_admission_begin(queues, entry);
    } else {
      status = iree_stablehlo_io_make_empty_status(kind, config, channel);
    }
  }
  iree_slim_mutex_unlock(&queues->mutex);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }

  iree_hal_fence_t* waits[2];
  iree_host_size_t wait_count = 0;
  if (wait) waits[wait_count++] = wait;
  if (entry->ready_fence) waits[wait_count++] = entry->ready_fence;
  iree_hal_fence_t* joined = NULL;
  status =
      iree_hal_fence_join(wait_count, waits, self->host_allocator, &joined);
  iree_vm_list_t* list = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_vm_list_clone(entry->values, self->host_allocator, &list);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_queue_barrier(
        self->device, IREE_HAL_QUEUE_AFFINITY_ANY,
        iree_hal_fence_semaphore_list(joined),
        iree_hal_fence_semaphore_list(signal), IREE_HAL_EXECUTE_FLAG_NONE);
  }
  iree_hal_fence_release(joined);

  iree_slim_mutex_lock(&queues->mutex);
  if (iree_status_is_ok(status)) {
    entry->request_fence = signal;
    iree_hal_fence_retain(signal);
    entry->state = IREE_STABLEHLO_IO_ENTRY_RESERVED;
  } else {
    entry->state = IREE_STABLEHLO_IO_ENTRY_READY;
  }
  iree_stablehlo_io_admission_end(queues);
  iree_slim_mutex_unlock(&queues->mutex);
  if (!iree_status_is_ok(status)) {
    iree_vm_list_release(list);
    return iree_stablehlo_io_refuse(signal, status);
  }
  *out_ref = iree_vm_list_move_ref(list);
  return iree_ok_status();
}

// Admits a send or outfeed of |values|: an entry keeps its place in the queue
// while the copies wait on |wait|, and the host can pop it once |signal| is
// reached.
static iree_status_t iree_stablehlo_io_send_async(
    iree_stablehlo_io_module_t* self, iree_stablehlo_io_queue_kind_t kind,
    iree_string_view_t config, int64_t channel, iree_vm_list_t* values,
    iree_hal_fence_t* wait, iree_hal_fence_t* signal) {
  iree_status_t status = iree_stablehlo_io_check_buffer_views(values);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  iree_stablehlo_io_queues_t* queues = self->queues;
  iree_slim_mutex_lock(&queues->mutex);
  iree_stablehlo_io_queues_settle(queues);
  iree_stablehlo_io_entry_t* entry = NULL;
  status = iree_stablehlo_io_entry_acquire(queues, config.size, &entry);
  if (iree_status_is_ok(status)) {
    entry->kind = kind;
    entry->channel = channel;
    iree_stablehlo_io_admission_begin(queues, entry);
    entry->config_length = config.size;
    memcpy(entry->config, config.data, config.size);
    iree_stablehlo_io_queues_append(queues, entry);
  }
  iree_slim_mutex_unlock(&queues->mutex);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }

  iree_vm_list_t* snapshot = NULL;
  status =
      iree_stablehlo_io_submit_copies(self, values, wait, signal, &snapshot);
  iree_slim_mutex_lock(&queues->mutex);
  if (iree_status_is_ok(status)) {
    entry->values = snapshot;
    entry->request_fence = signal;
    iree_hal_fence_retain(signal);
    entry->state = IREE_STABLEHLO_IO_ENTRY_PENDING;
  } else {
    iree_stablehlo_io_queues_remove(queues, entry);
    iree_stablehlo_io_entry_release(queues, entry);
  }
  iree_stablehlo_io_admission_end(queues);
  iree_slim_mutex_unlock(&queues->mutex);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_ok_status();
}

// Admits a summary that signals |signal| once |wait| is reached, holding an
// entry until then.
static iree_status_t iree_stablehlo_io_consolidate_async(
    iree_stablehlo_io_module_t* self, iree_hal_fence_t* wait,
    iree_hal_fence_t* signal) {
  iree_stablehlo_io_queues_t* queues = self->queues;
  iree_slim_mutex_lock(&queues->mutex);
  iree_stablehlo_io_queues_settle(queues);
  iree_stablehlo_io_entry_t* entry = NULL;
  iree_status_t status = iree_stablehlo_io_entry_acquire(queues, 0, &entry);
  if (iree_status_is_ok(status)) {
    entry->kind = IREE_STABLEHLO_IO_QUEUE_SUMMARY;
    iree_stablehlo_io_admission_begin(queues, entry);
    iree_stablehlo_io_queues_append(queues, entry);
  }
  iree_slim_mutex_unlock(&queues->mutex);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }

  status = iree_hal_device_queue_barrier(
      self->device, IREE_HAL_QUEUE_AFFINITY_ANY,
      iree_hal_fence_semaphore_list(wait),
      iree_hal_fence_semaphore_list(signal), IREE_HAL_EXECUTE_FLAG_NONE);
  iree_slim_mutex_lock(&queues->mutex);
  if (iree_status_is_ok(status)) {
    entry->request_fence = signal;
    iree_hal_fence_retain(signal);
    entry->state = IREE_STABLEHLO_IO_ENTRY_PENDING;
  } else {
    iree_stablehlo_io_queues_remove(queues, entry);
    iree_stablehlo_io_entry_release(queues, entry);
  }
  iree_stablehlo_io_admission_end(queues);
  iree_slim_mutex_unlock(&queues->mutex);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_ok_status();
}

// A pending fence on the module's device that a synchronous export admits its
// request with.
static iree_status_t iree_stablehlo_io_create_signal(
    iree_stablehlo_io_module_t* self, iree_hal_fence_t** out_signal) {
  iree_hal_semaphore_t* semaphore = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_semaphore_create(self->device, IREE_HAL_QUEUE_AFFINITY_ANY, 0ull,
                                IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore));
  iree_status_t status = iree_hal_fence_create_at(
      semaphore, 1ull, self->host_allocator, out_signal);
  iree_hal_semaphore_release(semaphore);
  return status;
}

// Receives for a synchronous call: admits the request as an asynchronous one
// and waits on the calling thread for its contents.
static iree_status_t iree_stablehlo_io_receive(
    iree_stablehlo_io_module_t* self, iree_stablehlo_io_queue_kind_t kind,
    iree_string_view_t config, int64_t channel, iree_vm_ref_t* out_ref) {
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_stablehlo_io_create_signal(self, &signal));
  iree_vm_ref_t list = iree_vm_ref_null();
  iree_status_t status = iree_stablehlo_io_receive_async(
      self, kind, config, channel, /*wait=*/NULL, signal, &list);
  if (iree_status_is_ok(status)) {
    status = iree_hal_fence_wait(signal, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_fence_release(signal);
  if (!iree_status_is_ok(status)) {
    iree_vm_ref_release(&list);
    return status;
  }
  *out_ref = list;
  return iree_ok_status();
}

// Sends for a synchronous call: admits the request as an asynchronous one and
// waits on the calling thread until its snapshot is published.
static iree_status_t iree_stablehlo_io_send(iree_stablehlo_io_module_t* self,
                                            iree_stablehlo_io_queue_kind_t kind,
                                            iree_string_view_t config,
                                            int64_t channel,
                                            iree_vm_list_t* values) {
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_stablehlo_io_create_signal(self, &signal));
  iree_status_t status = iree_stablehlo_io_send_async(
      self, kind, config, channel, values, /*wait=*/NULL, signal);
  if (iree_status_is_ok(status)) {
    status = iree_hal_fence_wait(signal, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_fence_release(signal);
  return status;
}

//===----------------------------------------------------------------------===//
// Exported functions
//===----------------------------------------------------------------------===//

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_infeed,   //
                   iree_stablehlo_io_module_state_t,  //
                   r, r) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_vm_buffer_t* config = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_check_deref(args->r0, &config));
  return iree_stablehlo_io_receive(self, IREE_STABLEHLO_IO_QUEUE_INFEED,
                                   iree_vm_buffer_as_string(config), 0,
                                   &rets->r0);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_infeed_async,  //
                   iree_stablehlo_io_module_state_t,       //
                   rrr, r) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_vm_buffer_t* config = NULL;
  iree_hal_fence_t* wait = NULL;
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_fence_check_deref(args->r2, &signal));
  iree_status_t status = iree_vm_buffer_check_deref(args->r0, &config);
  if (iree_status_is_ok(status)) {
    status = iree_hal_fence_check_deref_or_null(args->r1, &wait);
  }
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_stablehlo_io_receive_async(self, IREE_STABLEHLO_IO_QUEUE_INFEED,
                                         iree_vm_buffer_as_string(config), 0,
                                         wait, signal, &rets->r0);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_outfeed,  //
                   iree_stablehlo_io_module_state_t,  //
                   rr, v) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_vm_buffer_t* config = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_check_deref(args->r0, &config));
  iree_vm_list_t* values = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_check_deref(args->r1, &values));
  return iree_stablehlo_io_send(self, IREE_STABLEHLO_IO_QUEUE_OUTFEED,
                                iree_vm_buffer_as_string(config), 0, values);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_consolidate_async,  //
                   iree_stablehlo_io_module_state_t,            //
                   rr, v) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_hal_fence_t* wait = NULL;
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_fence_check_deref(args->r1, &signal));
  iree_status_t status = iree_hal_fence_check_deref_or_null(args->r0, &wait);
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_stablehlo_io_consolidate_async(self, wait, signal);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_outfeed_async,  //
                   iree_stablehlo_io_module_state_t,        //
                   rrrr, v) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_vm_buffer_t* config = NULL;
  iree_vm_list_t* values = NULL;
  iree_hal_fence_t* wait = NULL;
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_fence_check_deref(args->r3, &signal));
  iree_status_t status = iree_vm_buffer_check_deref(args->r0, &config);
  if (iree_status_is_ok(status)) {
    status = iree_vm_list_check_deref(args->r1, &values);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_fence_check_deref_or_null(args->r2, &wait);
  }
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_stablehlo_io_send_async(self, IREE_STABLEHLO_IO_QUEUE_OUTFEED,
                                      iree_vm_buffer_as_string(config), 0,
                                      values, wait, signal);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_recv,     //
                   iree_stablehlo_io_module_state_t,  //
                   II, r) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  IREE_RETURN_IF_ERROR(iree_stablehlo_io_check_channel(
      args->i1, IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE, "recv"));
  return iree_stablehlo_io_receive(self, IREE_STABLEHLO_IO_QUEUE_RECV,
                                   iree_string_view_empty(), args->i0,
                                   &rets->r0);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_recv_async,  //
                   iree_stablehlo_io_module_state_t,     //
                   IIrr, r) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_hal_fence_t* wait = NULL;
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_fence_check_deref(args->r3, &signal));
  iree_status_t status = iree_hal_fence_check_deref_or_null(args->r2, &wait);
  if (iree_status_is_ok(status)) {
    status = iree_stablehlo_io_check_channel(
        args->i1, IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE, "recv");
  }
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_stablehlo_io_receive_async(self, IREE_STABLEHLO_IO_QUEUE_RECV,
                                         iree_string_view_empty(), args->i0,
                                         wait, signal, &rets->r0);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_send,     //
                   iree_stablehlo_io_module_state_t,  //
                   IIr, v) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  IREE_RETURN_IF_ERROR(iree_stablehlo_io_check_channel(
      args->i1, IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST, "send"));
  iree_vm_list_t* values = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_check_deref(args->r2, &values));
  return iree_stablehlo_io_send(self, IREE_STABLEHLO_IO_QUEUE_SEND,
                                iree_string_view_empty(), args->i0, values);
}

IREE_VM_ABI_EXPORT(iree_stablehlo_io_module_send_async,  //
                   iree_stablehlo_io_module_state_t,     //
                   IIrrr, v) {
  iree_stablehlo_io_module_t* self = IREE_STABLEHLO_IO_MODULE_CAST(module);
  iree_vm_list_t* values = NULL;
  iree_hal_fence_t* wait = NULL;
  iree_hal_fence_t* signal = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_fence_check_deref(args->r4, &signal));
  iree_status_t status = iree_vm_list_check_deref(args->r2, &values);
  if (iree_status_is_ok(status)) {
    status = iree_hal_fence_check_deref_or_null(args->r3, &wait);
  }
  if (iree_status_is_ok(status)) {
    status = iree_stablehlo_io_check_channel(
        args->i1, IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST, "send");
  }
  if (!iree_status_is_ok(status)) {
    return iree_stablehlo_io_refuse(signal, status);
  }
  return iree_stablehlo_io_send_async(self, IREE_STABLEHLO_IO_QUEUE_SEND,
                                      iree_string_view_empty(), args->i0,
                                      values, wait, signal);
}

//===----------------------------------------------------------------------===//
// VM module interface implementation
//===----------------------------------------------------------------------===//

// NOTE: this must match the ordering of the iree_stablehlo_io_module_exports_
// table.
static const iree_vm_native_function_ptr_t iree_stablehlo_io_module_funcs_[] = {
#define EXPORT_FN(name, target_fn, arg_types, ret_types)       \
  {                                                            \
      .shim = (iree_vm_native_function_shim_t)                 \
          iree_vm_shim_##arg_types##_##ret_types,              \
      .target = (iree_vm_native_function_target_t)(target_fn), \
  },
#include "iree/modules/stablehlo_io/exports.inl"  // IWYU pragma: keep
#undef EXPORT_FN
};

// NOTE: 0 length, but can't express that in C.
static const iree_vm_native_import_descriptor_t
    iree_stablehlo_io_module_imports_[1];

static const iree_vm_native_export_descriptor_t
    iree_stablehlo_io_module_exports_[] = {
#define EXPORT_FN(name, target_fn, arg_types, ret_types)           \
  {                                                                \
      .local_name = iree_string_view_literal(name),                \
      .calling_convention =                                        \
          iree_string_view_literal("0" #arg_types "_" #ret_types), \
      .attr_count = 0,                                             \
      .attrs = NULL,                                               \
  },
#include "iree/modules/stablehlo_io/exports.inl"  // IWYU pragma: keep
#undef EXPORT_FN
};
static_assert(IREE_ARRAYSIZE(iree_stablehlo_io_module_funcs_) ==
                  IREE_ARRAYSIZE(iree_stablehlo_io_module_exports_),
              "function pointer table must be 1:1 with exports");

static const iree_vm_native_module_descriptor_t
    iree_stablehlo_io_module_descriptor_ = {
        .name = iree_string_view_literal("stablehlo_io"),
        .version = IREE_STABLEHLO_IO_MODULE_VERSION_LATEST,
        .attr_count = 0,
        .attrs = NULL,
        .dependency_count = 0,
        .dependencies = NULL,
        .import_count = 0,  // workaround for 0-length C struct
        .imports = iree_stablehlo_io_module_imports_,
        .export_count = IREE_ARRAYSIZE(iree_stablehlo_io_module_exports_),
        .exports = iree_stablehlo_io_module_exports_,
        .function_count = IREE_ARRAYSIZE(iree_stablehlo_io_module_funcs_),
        .functions = iree_stablehlo_io_module_funcs_,
};

IREE_API_EXPORT iree_status_t iree_stablehlo_io_module_create(
    iree_vm_instance_t* instance, iree_hal_device_t* device,
    iree_stablehlo_io_queues_t* queues, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  IREE_ASSERT_ARGUMENT(instance);
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(queues);
  IREE_ASSERT_ARGUMENT(out_module);
  *out_module = NULL;

  // Fixed slots are generic heap buffers, not the device's native buffer type.
  // Host-visible memory alone does not make their handles queue-compatible.
  if (queues->snapshot_pool) {
    iree_hal_buffer_params_t params = {
        .type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER |
                 IREE_HAL_BUFFER_USAGE_MAPPING |
                 IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT,
    };
    iree_hal_buffer_compatibility_t compatibility =
        iree_hal_allocator_query_buffer_compatibility(
            iree_hal_device_allocator(device), params,
            queues->snapshot_pool->slot_size, NULL, NULL);
    if (!iree_all_bits_set(
            compatibility,
            IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_TRANSFER |
                IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_HEAP_BUFFER)) {
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "preallocated stablehlo_io snapshot slots require queue-compatible "
          "host heap buffers");
    }
  }

  static const iree_vm_module_t interface = {
      .destroy = iree_stablehlo_io_module_destroy,
      .alloc_state = iree_stablehlo_io_module_alloc_state,
      .free_state = iree_stablehlo_io_module_free_state,
      .fork_state = iree_stablehlo_io_module_fork_state,
  };

  iree_host_size_t total_size =
      iree_vm_native_module_size() + sizeof(iree_stablehlo_io_module_t);
  iree_vm_module_t* base_module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&base_module));
  memset(base_module, 0, total_size);
  iree_status_t status = iree_vm_native_module_initialize(
      &interface, &iree_stablehlo_io_module_descriptor_, instance,
      host_allocator, base_module);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, base_module);
    return status;
  }

  iree_stablehlo_io_module_t* module =
      IREE_STABLEHLO_IO_MODULE_CAST(base_module);
  module->host_allocator = host_allocator;
  module->device = device;
  iree_hal_device_retain(device);
  module->queues = queues;
  iree_stablehlo_io_queues_retain(queues);

  *out_module = base_module;
  return iree_ok_status();
}
