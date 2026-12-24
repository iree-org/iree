// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Residency cache: maps RPCmem allocations into the DSP address space when
// commands use them and keeps them mapped until the space is needed. See
// MEMORY_MODEL.md.
//
// The host registers every allocation once (FASTRPC_MAP_FD_DELAYED), which
// uses no DSP address space. Only about 3.75 GiB can be mapped at once, and a
// mapping always covers a whole allocation, so the cache maps whole
// allocations (HAP_mmap2) on first use and unmaps unused ones to stay below a
// budget. A caller that knows which allocations it uses next passes a future;
// the cache then unmaps the unused allocation used furthest in the future
// (Belady), the least recently used one among equals. Without a future it
// unmaps the least recently used one. Eviction does not know about
// fragmentation: if mapping fails within the budget it evicts more.
//
// The cache also tracks what the data cache may hold of each mapped allocation
// and does the cache maintenance its accesses need (see cache_state.h). An
// allocation that may have lines in the data cache is flushed and invalidated
// before it is unmapped, so no invalidation is needed when mapping.
//
// Each FastRPC session owns one cache. The address space belongs to the DSP
// process, which all sessions of a host process share, so the budgets of all
// sessions together have to stay below what the DSP can map.

#ifndef IREE_HAL_DRIVERS_HEXAGON_DSP_RESIDENCY_H_
#define IREE_HAL_DRIVERS_HEXAGON_DSP_RESIDENCY_H_

#include <stdbool.h>
#include <stdint.h>

#include "cache_state.h"

// File descriptors below this are looked up in a table indexed by the fd (4
// bytes per entry and cache), larger ones with a linear search over the mapped
// allocations.
#ifndef HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE
#define HEXAGON_DSP_RESIDENCY_FD_TABLE_SIZE 4096
#endif

// A residency cache, see above.
typedef struct hexagon_dsp_residency_t hexagon_dsp_residency_t;

// How a command accesses an allocation it acquires.
typedef struct hexagon_dsp_residency_access_t {
  hexagon_dsp_cache_access_t kind;
  // Range the command accesses, within the allocation.
  uint64_t offset;
  uint64_t length;
} hexagon_dsp_residency_access_t;

// Which allocations the caller uses next, to choose what to unmap.
typedef struct hexagon_dsp_residency_future_t {
  // Returns the distance to the next use of |fd| in the caller's units (e.g.
  // buffer uses), UINT64_MAX if never. Called with the cache's mutex held, on
  // the thread that acquires, and only when an allocation has to be unmapped.
  uint64_t (*next_use)(void* user_data, int fd);
  void* user_data;
} hexagon_dsp_residency_future_t;

// Creates an empty cache in |out_residency|. Its budget is 0 until set.
// Returns AEE_SUCCESS or AEE_ENOMEMORY.
int hexagon_dsp_residency_create(hexagon_dsp_residency_t** out_residency);

// Unmaps all allocations and frees |residency|, e.g. when a FastRPC session
// closes. Allocations still in use stay mapped (and are reported as an error).
void hexagon_dsp_residency_destroy(hexagon_dsp_residency_t* residency);

// Sets the maximum bytes kept mapped. Returns AEE_SUCCESS or AEE_EBADPARM for
// a budget of 0.
int hexagon_dsp_residency_set_budget(hexagon_dsp_residency_t* residency,
                                     uint64_t budget_bytes);

// Maps the registered allocation |fd| of |alloc_size| bytes if not mapped yet
// and holds it mapped until hexagon_dsp_residency_release. Does the cache
// maintenance needed before |access|. |future| tells which allocations are used
// next, to choose which one to unmap if there is no room; NULL unmaps the least
// recently used one. Returns the DSP address of the start of the allocation in
// |out_vaddr|.
//
// Returns AEE_SUCCESS, AEE_EWOULDBLOCK if the allocation does not fit even
// after unmapping all unused allocations (releasing allocations in use may
// make it fit), or AEE_ENOMEMORY if it can never fit.
int hexagon_dsp_residency_acquire(hexagon_dsp_residency_t* residency, int fd,
                                  uint64_t alloc_size,
                                  const hexagon_dsp_residency_future_t* future,
                                  const hexagon_dsp_residency_access_t* access,
                                  uint8_t** out_vaddr);

// Stops holding the allocation |fd| acquired with
// hexagon_dsp_residency_acquire. It stays mapped until its address space is
// needed.
void hexagon_dsp_residency_release(hexagon_dsp_residency_t* residency, int fd);

// Before an execution, invalidates [offset, offset + length) of the allocation
// |fd| that the host may have written since the last one. Nothing to do if it
// is not mapped or has no lines in the data cache.
int hexagon_dsp_residency_host_sync(hexagon_dsp_residency_t* residency, int fd,
                                    uint64_t offset, uint64_t length);

// After an execution, flushes the whole data cache if any allocation may be
// dirty, as the host may read any of them.
int hexagon_dsp_residency_end_execution(hexagon_dsp_residency_t* residency);

// Unmaps the allocation |fd| the host is about to free and deregister. Sets
// |out_in_use| if it is still in use and was not unmapped; the host must not
// deregister it then.
void hexagon_dsp_residency_forget(hexagon_dsp_residency_t* residency, int fd,
                                  bool* out_in_use);

#endif  // IREE_HAL_DRIVERS_HEXAGON_DSP_RESIDENCY_H_
