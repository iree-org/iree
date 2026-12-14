// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_MEM_ALLOC_H_
#define IREE_HAL_DRIVERS_HEXAGON_MEM_ALLOC_H_

#include <limits.h>

#include "iree/base/api.h"
#include "iree/hal/drivers/hexagon/api.h"
#include "iree/hal/drivers/hexagon/rpc_types.h"

// Alignment in bytes of all allocations. Matches the size of an HVX vector
// register.
#define IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT 128

// Largest size that can be requested from iree_hal_hexagon_mem_alloc_create.
// rpcmem_alloc() takes an int size, and the allocation is padded (see
// mem_alloc.c).
#define IREE_HAL_HEXAGON_MEM_ALLOC_MAX_SIZE \
  ((iree_device_size_t)INT_MAX - 2 * IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT)

// Memory shared between the host and the DSP (RPCmem). See MEMORY_MODEL.md.
//
// The allocation is registered with the DSP without mapping it there. The DSP
// maps it itself when a command uses it.
typedef struct iree_hal_hexagon_mem_alloc_t iree_hal_hexagon_mem_alloc_t;

// Allocates |size| bytes of RPCmem and registers them with the DSP domain
// |domain_id|. |rpc_session_handle| is the session that may map the allocation
// on the DSP; it is asked to unmap it before the allocation is freed.
iree_status_t iree_hal_hexagon_mem_alloc_create(
    iree_hal_hexagon_domain_id_t domain_id,
    rpc_session_handle_t rpc_session_handle, iree_device_size_t size,
    iree_allocator_t host_allocator, iree_hal_hexagon_mem_alloc_t** out_alloc);

// Unmaps |alloc| on the DSP, deregisters and frees it.
void iree_hal_hexagon_mem_alloc_free(iree_hal_hexagon_mem_alloc_t* alloc);

// Returns the host view of the |size| bytes requested.
iree_byte_span_t iree_hal_hexagon_mem_alloc_host_span(
    iree_hal_hexagon_mem_alloc_t* alloc);

// Returns the file descriptor the DSP refers to |alloc| by in |out_fd| and the
// size of the whole allocation including padding in |out_alloc_size|. Marks
// the allocation as used by the DSP, so it is unmapped there before it is
// freed.
void iree_hal_hexagon_mem_alloc_fd_for_dsp(iree_hal_hexagon_mem_alloc_t* alloc,
                                           int* out_fd,
                                           uint64_t* out_alloc_size);

#endif  // IREE_HAL_DRIVERS_HEXAGON_MEM_ALLOC_H_
