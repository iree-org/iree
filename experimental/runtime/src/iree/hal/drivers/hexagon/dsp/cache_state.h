// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// What the DSP data cache may hold of one mapped allocation, and which cache
// maintenance an access needs. Only bookkeeping: the caller performs the
// returned operations (see residency.c).
//
// Besides the DSP's loads and stores (through the caches), two agents can
// access DDR directly:
// - the host, between executions, and only allocations it can map;
// - DMA transfers that bypass the cache during a dispatch, which only read
//   constants and need no maintenance.
// Coherent DMA goes through the cache like the cores' loads and stores
// ("cached" accesses).
//
// Rules:
// - A cached read may leave clean lines, a cached write dirty ones.
// - At the end of an execution the whole cache is flushed, as the host may read
//   any allocation. The lines stay in the cache, clean.
// - Before an execution the lines of ranges the host may have written are
//   invalidated.
// - An allocation is flushed and invalidated before it is unmapped, so an
//   allocation that is not mapped has no lines.
// A plain invalidate is only used where no dirty line can be, so dirty bytes of
// a neighbor sharing a cache line at the edge of a range are never discarded.

#ifndef IREE_HAL_DRIVERS_HEXAGON_DSP_CACHE_STATE_H_
#define IREE_HAL_DRIVERS_HEXAGON_DSP_CACHE_STATE_H_

#include <stdbool.h>
#include <stdint.h>

// Flushes of this many bytes or more flush the whole data cache: cleaning a
// range costs about 17 us per MB, the whole cache costs the same for any size.
// Measured on a Snapdragon 8 Elite (SM8750).
#ifndef HEXAGON_DSP_WHOLE_CACHE_BYTES
#define HEXAGON_DSP_WHOLE_CACHE_BYTES (8ull << 20)
#endif

// Invalidates (and flush-invalidates) of this many bytes or more flush and
// invalidate the whole data cache. That also drops the hot lines of every
// other allocation, so the threshold is higher than for flushes.
// TODO(hexagon): measure, e.g. on a paging workload (small residency budget):
// the ranged operation costs about 17 us per MB, dropping the cache costs the
// refills of the commands around it.
#ifndef HEXAGON_DSP_WHOLE_CACHE_INVALIDATE_BYTES
#define HEXAGON_DSP_WHOLE_CACHE_INVALIDATE_BYTES (64ull << 20)
#endif

// How a command accesses a range of an allocation.
typedef enum hexagon_dsp_cache_access_e {
  // Loads (or coherent DMA reads) only.
  HEXAGON_DSP_CACHE_ACCESS_CACHED_READ,
  // Stores (or coherent DMA writes), possibly loads.
  HEXAGON_DSP_CACHE_ACCESS_CACHED_WRITE,
} hexagon_dsp_cache_access_t;

// Kind of a data cache operation.
typedef enum hexagon_dsp_cache_op_kind_e {
  HEXAGON_DSP_CACHE_OP_NONE,
  HEXAGON_DSP_CACHE_OP_FLUSH,
  HEXAGON_DSP_CACHE_OP_INVALIDATE,
  HEXAGON_DSP_CACHE_OP_FLUSH_INVALIDATE,
} hexagon_dsp_cache_op_kind_t;

// A data cache operation on [offset, offset + length) of an allocation.
typedef struct hexagon_dsp_cache_op_t {
  hexagon_dsp_cache_op_kind_t kind;
  uint64_t offset;
  uint64_t length;
} hexagon_dsp_cache_op_t;

// What the data cache may hold of one mapped allocation.
typedef struct hexagon_dsp_cache_state_t {
  // The cache may hold dirty lines of the allocation, i.e. it was written
  // through the cache since the end of the last execution.
  bool dirty;
  // The cache may hold any line of the allocation, clean or dirty. False only
  // if it was never accessed through the cache since it was mapped.
  bool has_lines;
} hexagon_dsp_cache_state_t;

// Initializes |state| for a newly mapped allocation: no lines.
void hexagon_dsp_cache_state_initialize(hexagon_dsp_cache_state_t* state);

// Records an |access| of a command to [offset, offset + length) and returns the
// operation needed before it.
hexagon_dsp_cache_op_t hexagon_dsp_cache_state_access(
    hexagon_dsp_cache_state_t* state, hexagon_dsp_cache_access_t access,
    uint64_t offset, uint64_t length);

// Returns the operation needed before an execution on [offset, offset + length)
// that the host may have written since the last one.
hexagon_dsp_cache_op_t hexagon_dsp_cache_state_host_sync(
    hexagon_dsp_cache_state_t* state, uint64_t offset, uint64_t length);

// Records that the whole cache is flushed after an execution. Returns whether
// the allocation may have been dirty, i.e. whether the flush is needed.
bool hexagon_dsp_cache_state_end_execution(hexagon_dsp_cache_state_t* state);

// Returns the operation needed before unmapping an allocation of |size| bytes.
hexagon_dsp_cache_op_t hexagon_dsp_cache_state_unmap(
    const hexagon_dsp_cache_state_t* state, uint64_t size);

// Returns whether |op| is cheaper on the whole data cache than on its range.
// For an invalidate that means flushing and invalidating the whole cache.
bool hexagon_dsp_cache_op_uses_whole_cache(const hexagon_dsp_cache_op_t* op);

#endif  // IREE_HAL_DRIVERS_HEXAGON_DSP_CACHE_STATE_H_
