// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_BUFFER_H_
#define IREE_HAL_DRIVERS_HEXAGON_BUFFER_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/hexagon/mem_alloc.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_buffer_t
//===----------------------------------------------------------------------===//

// Creates a buffer backed by the RPCmem allocation |alloc| of at least
// |allocation_size| bytes. The buffer takes ownership of |alloc|, also on
// failure. |release_callback| is called when the buffer is destroyed.
iree_status_t iree_hal_hexagon_buffer_create(
    iree_hal_hexagon_mem_alloc_t* alloc, iree_hal_buffer_placement_t placement,
    iree_hal_memory_type_t memory_type, iree_hal_memory_access_t allowed_access,
    iree_hal_buffer_usage_t allowed_usage, iree_device_size_t allocation_size,
    iree_hal_buffer_release_callback_t release_callback,
    iree_allocator_t host_allocator, iree_hal_buffer_t** out_buffer);

// Returns the file descriptor the DSP refers to the allocation of |buffer| by
// in |out_fd|, the size of the whole allocation in |out_alloc_size| and what
// the host may do with it between executions in |out_flags|
// (IREE_HAL_HEXAGON_BUF_FLAG_*). |buffer| may be a subspan: the fd refers to
// the whole allocation, so callers add iree_hal_buffer_byte_offset(buffer).
// Fails for buffers of other HAL drivers.
iree_status_t iree_hal_hexagon_buffer_fd_for_dsp(iree_hal_buffer_t* buffer,
                                                 int* out_fd,
                                                 uint64_t* out_alloc_size,
                                                 uint32_t* out_flags);

#endif  // IREE_HAL_DRIVERS_HEXAGON_BUFFER_H_
