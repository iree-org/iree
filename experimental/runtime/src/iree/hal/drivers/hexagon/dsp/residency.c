// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "residency.h"

#include <assert.h>
#include <stdlib.h>

// Hexagon SDK headers.
#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_mem.h"
#include "qurt.h"

// fd_table value of an fd that is not mapped.
#define HEXAGON_DSP_RESIDENCY_FD_UNMAPPED UINT32_MAX

// A mapped allocation.
typedef struct hexagon_dsp_residency_entry_t {
  int fd;
  uint64_t size;
  uint8_t* vaddr;
  // Number of acquires not released yet.
  uint32_t ref_count;
  // Value of the use counter at the last acquire, for LRU.
  uint64_t last_use;
  // What the data cache may hold of the allocation.
  hexagon_dsp_cache_state_t cache;
} hexagon_dsp_residency_entry_t;

// All fields are guarded by |mutex|.
struct hexagon_dsp_residency_t {
  qurt_mutex_t mutex;
  // Maximum bytes kept mapped, set by the host when it opens a session.
  uint64_t budget;
  // Sum of the sizes of all entries.
  uint64_t mapped_bytes;
  // Sum of the sizes of all entries with ref_count > 0.
  uint64_t in_use_bytes;
  // Incremented on each acquire.
  uint64_t use_counter;
  hexagon_dsp_residency_entry_t* entries;
  uint32_t entry_count;
  uint32_t entry_capacity;
  // Index in |entries| of the mapped allocation of each fd below
  // HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE, HEXAGON_DSP_RESIDENCY_FD_UNMAPPED if
  // not mapped.
  uint32_t fd_table[HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE];
  // An fd did not fit |fd_table|, and that was logged.
  bool fd_overflow_logged;
};

static hexagon_dsp_residency_entry_t* hexagon_dsp_residency_find(
    hexagon_dsp_residency_t* residency, int fd) {
  if (fd < HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE) {
    uint32_t index = residency->fd_table[fd];
    return index != HEXAGON_DSP_RESIDENCY_FD_UNMAPPED
               ? &residency->entries[index]
               : NULL;
  }
  for (uint32_t i = 0; i < residency->entry_count; ++i) {
    if (residency->entries[i].fd == fd) return &residency->entries[i];
  }
  return NULL;
}

// Records that |fd| is mapped at entries[index].
static void hexagon_dsp_residency_index_fd(hexagon_dsp_residency_t* residency,
                                           int fd, uint32_t index) {
  if (fd < HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE) {
    residency->fd_table[fd] = index;
    return;
  }
  if (!residency->fd_overflow_logged) {
    residency->fd_overflow_logged = true;
    FARF(RUNTIME_HIGH,
         "hexagon: fd %d does not fit the residency fd table of %d entries, "
         "such fds are searched linearly",
         fd, HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE);
  }
}

// Flushes (HEXAGON_DSP_CACHE_OP_FLUSH), or flushes and invalidates (any other
// kind), the whole data cache. Invalidating alone would discard dirty lines of
// other allocations. Their cache states are not updated.
static int hexagon_dsp_residency_whole_cache_op(
    hexagon_dsp_cache_op_kind_t kind) {
  int err = qurt_mem_cache_clean(0, 0,
                                 kind == HEXAGON_DSP_CACHE_OP_FLUSH
                                     ? QURT_MEM_CACHE_FLUSH_ALL
                                     : QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL,
                                 QURT_MEM_DCACHE);
  // The only documented error is QURT_EVAL for an invalid cache type.
  return err == QURT_EOK ? AEE_SUCCESS : AEE_EFAILED;
}

// Performs |op| on a range of the mapped allocation |entry|, or on the whole
// data cache if that is cheaper. The caller holds the mutex, so the allocation
// cannot be unmapped meanwhile.
static int hexagon_dsp_residency_cache_op(
    const hexagon_dsp_residency_entry_t* entry, hexagon_dsp_cache_op_t op) {
  if (op.kind == HEXAGON_DSP_CACHE_OP_NONE || op.offset >= entry->size) {
    return AEE_SUCCESS;
  }
  if (op.length > entry->size - op.offset) {
    op.length = entry->size - op.offset;
  }
  if (hexagon_dsp_cache_op_uses_whole_cache(&op)) {
    return hexagon_dsp_residency_whole_cache_op(op.kind);
  }
  qurt_mem_cache_op_t qurt_op = QURT_MEM_CACHE_FLUSH_INVALIDATE;
  switch (op.kind) {
    case HEXAGON_DSP_CACHE_OP_FLUSH:
      qurt_op = QURT_MEM_CACHE_FLUSH;
      break;
    case HEXAGON_DSP_CACHE_OP_INVALIDATE:
      qurt_op = QURT_MEM_CACHE_INVALIDATE;
      break;
    case HEXAGON_DSP_CACHE_OP_FLUSH_INVALIDATE:
    case HEXAGON_DSP_CACHE_OP_NONE:
      break;
  }
  int err =
      qurt_mem_cache_clean((qurt_addr_t)(entry->vaddr + op.offset),
                           (qurt_size_t)op.length, qurt_op, QURT_MEM_DCACHE);
  // The only documented error is QURT_EVAL for an invalid cache type.
  return err == QURT_EOK ? AEE_SUCCESS : AEE_EFAILED;
}

// Unmaps |entry| (ref_count must be 0) and removes it from the cache. The
// caller holds the mutex.
static void hexagon_dsp_residency_unmap_entry(
    hexagon_dsp_residency_t* residency, hexagon_dsp_residency_entry_t* entry) {
  // Publish what was written and leave no cache line at the addresses another
  // allocation may be mapped at next.
  hexagon_dsp_residency_cache_op(
      entry, hexagon_dsp_cache_state_unmap(&entry->cache, entry->size));
  int err = HAP_munmap2(entry->vaddr, entry->size);
  if (err != AEE_SUCCESS) {
    FARF(ERROR, "hexagon: HAP_munmap2 of fd %d failed: 0x%x", entry->fd, err);
  }
  residency->mapped_bytes -= entry->size;
  // Remove the entry by moving the last one into its place.
  if (entry->fd < HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE) {
    residency->fd_table[entry->fd] = HEXAGON_DSP_RESIDENCY_FD_UNMAPPED;
  }
  uint32_t index = (uint32_t)(entry - residency->entries);
  *entry = residency->entries[--residency->entry_count];
  if (index < residency->entry_count) {
    hexagon_dsp_residency_index_fd(residency, entry->fd, index);
  }
}

// Unmaps the entry not in use whose next use is furthest in the future
// (Belady), the least recently used one among equals. Without a |future|, all
// next uses are equal, so it unmaps the least recently used one. Returns false
// if no entry can be unmapped. The caller holds the mutex.
static bool hexagon_dsp_residency_evict_one(
    hexagon_dsp_residency_t* residency,
    const hexagon_dsp_residency_future_t* future) {
  hexagon_dsp_residency_entry_t* victim = NULL;
  uint64_t victim_next_use = 0;
  for (uint32_t i = 0; i < residency->entry_count; ++i) {
    hexagon_dsp_residency_entry_t* entry = &residency->entries[i];
    if (entry->ref_count != 0) continue;
    uint64_t next_use =
        future ? future->next_use(future->user_data, entry->fd) : 0;
    if (!victim || next_use > victim_next_use ||
        (next_use == victim_next_use && entry->last_use < victim->last_use)) {
      victim = entry;
      victim_next_use = next_use;
    }
  }
  if (!victim) return false;
  hexagon_dsp_residency_unmap_entry(residency, victim);
  return true;
}

int hexagon_dsp_residency_create(hexagon_dsp_residency_t** out_residency) {
  hexagon_dsp_residency_t* residency =
      (hexagon_dsp_residency_t*)calloc(1, sizeof(*residency));
  if (!residency) return AEE_ENOMEMORY;
  for (uint32_t fd = 0; fd < HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE; ++fd) {
    residency->fd_table[fd] = HEXAGON_DSP_RESIDENCY_FD_UNMAPPED;
  }
  qurt_mutex_init(&residency->mutex);
  *out_residency = residency;
  return AEE_SUCCESS;
}

void hexagon_dsp_residency_destroy(hexagon_dsp_residency_t* residency) {
  if (!residency) return;
  qurt_mutex_lock(&residency->mutex);
  while (hexagon_dsp_residency_evict_one(residency, NULL)) {
  }
  // Only entries in use are left: an acquire was never released. Leave them
  // mapped, unmapping could crash a command still using them.
  if (residency->in_use_bytes > 0) {
    FARF(ERROR,
         "hexagon: %u buffers (%llu bytes) still in use when destroying the "
         "residency cache",
         (unsigned)residency->entry_count,
         (unsigned long long)residency->in_use_bytes);
  }
  qurt_mutex_unlock(&residency->mutex);
  qurt_mutex_destroy(&residency->mutex);
  free(residency->entries);
  free(residency);
}

int hexagon_dsp_residency_set_budget(hexagon_dsp_residency_t* residency,
                                     uint64_t budget_bytes) {
  if (budget_bytes == 0) return AEE_EBADPARM;
  qurt_mutex_lock(&residency->mutex);
  residency->budget = budget_bytes;
  qurt_mutex_unlock(&residency->mutex);
  return AEE_SUCCESS;
}

// Maps |fd| if not mapped yet and holds it. Returns the entry in |out_entry|.
// The caller holds the mutex.
static int hexagon_dsp_residency_map_locked(
    hexagon_dsp_residency_t* residency, int fd, uint64_t alloc_size,
    const hexagon_dsp_residency_future_t* future,
    hexagon_dsp_residency_entry_t** out_entry) {
  hexagon_dsp_residency_entry_t* entry =
      hexagon_dsp_residency_find(residency, fd);
  if (entry) {
    if (entry->ref_count++ == 0) residency->in_use_bytes += entry->size;
    entry->last_use = ++residency->use_counter;
    *out_entry = entry;
    return AEE_SUCCESS;
  }
  if (alloc_size == 0) return AEE_EBADPARM;

  // Make room within the budget.
  while (residency->mapped_bytes + alloc_size > residency->budget) {
    if (!hexagon_dsp_residency_evict_one(residency, future)) {
      // Everything mapped is in use. Releasing may make room, unless nothing
      // is in use and the allocation exceeds the budget on its own.
      return residency->in_use_bytes > 0 ? AEE_EWOULDBLOCK : AEE_ENOMEMORY;
    }
  }

  // Make room for another entry.
  if (residency->entry_count == residency->entry_capacity) {
    uint32_t capacity =
        residency->entry_capacity ? 2 * residency->entry_capacity : 64;
    hexagon_dsp_residency_entry_t* entries =
        (hexagon_dsp_residency_entry_t*)realloc(residency->entries,
                                                capacity * sizeof(*entries));
    if (!entries) return AEE_ENOMEMORY;
    residency->entries = entries;
    residency->entry_capacity = capacity;
  }

  // The budget is an estimate: the address space may still be exhausted or
  // fragmented, so unmap more and retry.
  void* vaddr = NULL;
  while (true) {
    vaddr =
        HAP_mmap2(NULL, alloc_size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (vaddr != (void*)-1 && vaddr != NULL) break;
    if (!hexagon_dsp_residency_evict_one(residency, future)) {
      FARF(ERROR,
           "hexagon: HAP_mmap2 of fd %d (%llu bytes) failed with %llu bytes "
           "mapped, %llu bytes in use",
           fd, (unsigned long long)alloc_size,
           (unsigned long long)residency->mapped_bytes,
           (unsigned long long)residency->in_use_bytes);
      return residency->in_use_bytes > 0 ? AEE_EWOULDBLOCK : AEE_ENOMEMORY;
    }
  }

  hexagon_dsp_residency_index_fd(residency, fd, residency->entry_count);
  entry = &residency->entries[residency->entry_count++];
  entry->fd = fd;
  entry->size = alloc_size;
  entry->vaddr = (uint8_t*)vaddr;
  entry->ref_count = 1;
  entry->last_use = ++residency->use_counter;
  hexagon_dsp_cache_state_initialize(&entry->cache);
  residency->mapped_bytes += alloc_size;
  residency->in_use_bytes += alloc_size;
  *out_entry = entry;
  return AEE_SUCCESS;
}

int hexagon_dsp_residency_acquire(hexagon_dsp_residency_t* residency, int fd,
                                  uint64_t alloc_size,
                                  const hexagon_dsp_residency_future_t* future,
                                  const hexagon_dsp_residency_access_t* access,
                                  uint8_t** out_vaddr) {
  assert(fd >= 0);
  qurt_mutex_lock(&residency->mutex);
  hexagon_dsp_residency_entry_t* entry = NULL;
  int err = hexagon_dsp_residency_map_locked(residency, fd, alloc_size, future,
                                             &entry);
  if (err == AEE_SUCCESS) {
    // Only fails for an invalid cache type, which this code never passes.
    int cache_err = hexagon_dsp_residency_cache_op(
        entry, hexagon_dsp_cache_state_access(&entry->cache, access->kind,
                                              access->offset, access->length));
    assert(cache_err == AEE_SUCCESS);
    (void)cache_err;
    *out_vaddr = entry->vaddr;
  }
  qurt_mutex_unlock(&residency->mutex);
  return err;
}

void hexagon_dsp_residency_release(hexagon_dsp_residency_t* residency, int fd) {
  assert(fd >= 0);
  qurt_mutex_lock(&residency->mutex);
  hexagon_dsp_residency_entry_t* entry =
      hexagon_dsp_residency_find(residency, fd);
  // Releasing an unknown allocation does nothing. The allocation stays mapped.
  if (entry && entry->ref_count > 0 && --entry->ref_count == 0) {
    residency->in_use_bytes -= entry->size;
  }
  qurt_mutex_unlock(&residency->mutex);
}

int hexagon_dsp_residency_host_sync(hexagon_dsp_residency_t* residency, int fd,
                                    uint64_t offset, uint64_t length) {
  assert(fd >= 0);
  int err = AEE_SUCCESS;
  qurt_mutex_lock(&residency->mutex);
  hexagon_dsp_residency_entry_t* entry =
      hexagon_dsp_residency_find(residency, fd);
  // Allocations that are not mapped have no lines in the cache.
  if (entry) {
    err = hexagon_dsp_residency_cache_op(
        entry,
        hexagon_dsp_cache_state_host_sync(&entry->cache, offset, length));
  }
  qurt_mutex_unlock(&residency->mutex);
  return err;
}

int hexagon_dsp_residency_end_execution(hexagon_dsp_residency_t* residency) {
  int err = AEE_SUCCESS;
  qurt_mutex_lock(&residency->mutex);
  // The host may read anything, and one flush of the whole cache saves
  // tracking which allocations it reads.
  bool any_dirty = false;
  for (uint32_t i = 0; i < residency->entry_count; ++i) {
    any_dirty =
        hexagon_dsp_cache_state_end_execution(&residency->entries[i].cache) ||
        any_dirty;
  }
  if (any_dirty) {
    err = hexagon_dsp_residency_whole_cache_op(HEXAGON_DSP_CACHE_OP_FLUSH);
  }
  qurt_mutex_unlock(&residency->mutex);
  return err;
}

void hexagon_dsp_residency_forget(hexagon_dsp_residency_t* residency, int fd,
                                  bool* out_in_use) {
  assert(fd >= 0);
  *out_in_use = false;
  qurt_mutex_lock(&residency->mutex);
  hexagon_dsp_residency_entry_t* entry =
      hexagon_dsp_residency_find(residency, fd);
  if (entry && entry->ref_count > 0) {
    FARF(ERROR, "hexagon: host frees fd %d while %u commands use it", fd,
         (unsigned)entry->ref_count);
    *out_in_use = true;
  } else if (entry) {
    hexagon_dsp_residency_unmap_entry(residency, entry);
  }
  qurt_mutex_unlock(&residency->mutex);
}
