// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/hexagon/mem_alloc.h"

#include <assert.h>
#include <inttypes.h>

#include "iree/hal/drivers/hexagon/utils.h"

// Hexagon SDK headers.
#include "AEEStdErr.h"
#include "remote.h"
#include "rpcmem.h"

// Generated from interface/hexagon_dsp.idl.
#include "hexagon_dsp.h"

// Page size used by rpcmem_alloc(). The SDK has no constant for it.
#define IREE_HAL_HEXAGON_RPCMEM_PAGE_SIZE 4096

static_assert((IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT &
               (IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT - 1)) == 0,
              "the alignment must be a power of two");
static_assert(IREE_HAL_HEXAGON_RPCMEM_PAGE_SIZE %
                      IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT ==
                  0,
              "rpcmem_alloc() returns page aligned memory, so the alignment "
              "must not exceed the page size");

struct iree_hal_hexagon_mem_alloc_t {
  iree_allocator_t host_allocator;
  iree_hal_hexagon_domain_id_t domain_id;
  rpc_session_handle_t rpc_session_handle;
  // Size requested by the user.
  iree_device_size_t size;
  // Size passed to rpcmem_alloc(), including padding.
  iree_device_size_t alloc_size;
  // Host pointer returned by rpcmem_alloc().
  void* host_ptr;
  // File descriptor returned by rpcmem_to_fd(), registered with the DSP.
  int fd;
  // The fd has been handed to the DSP, which may have mapped it.
  bool dsp_used;
};

// Returns the size to allocate for |size| bytes requested.
//
// HVX code may access the end of an allocation with vector loads and stores:
// - An unaligned vector access to the last byte reaches up to
//   IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT - 1 bytes beyond it.
// - The compiler may split unaligned accesses into two aligned (masked) ones.
//   If the end of the allocation is aligned, the second one may lie entirely
//   beyond the end. Masked accesses may still fault on unmapped memory.
// So the allocation is padded to the next multiple of the alignment plus one
// more vector.
static iree_device_size_t iree_hal_hexagon_mem_alloc_padded_size(
    iree_device_size_t size) {
  return iree_device_align(size + IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT,
                           IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT);
}

iree_status_t iree_hal_hexagon_mem_alloc_create(
    iree_hal_hexagon_domain_id_t domain_id,
    rpc_session_handle_t rpc_session_handle, iree_device_size_t size,
    iree_allocator_t host_allocator, iree_hal_hexagon_mem_alloc_t** out_alloc) {
  IREE_ASSERT_ARGUMENT(out_alloc);
  *out_alloc = NULL;
  if (size > IREE_HAL_HEXAGON_MEM_ALLOC_MAX_SIZE) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "RPCmem allocations are limited to %" PRIu64
                            " bytes, requested %" PRIu64,
                            (uint64_t)IREE_HAL_HEXAGON_MEM_ALLOC_MAX_SIZE,
                            (uint64_t)size);
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)size);

  iree_hal_hexagon_mem_alloc_t* alloc = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(host_allocator, sizeof(*alloc), (void**)&alloc));
  alloc->host_allocator = host_allocator;
  alloc->domain_id = domain_id;
  alloc->rpc_session_handle = rpc_session_handle;
  alloc->size = size;
  alloc->alloc_size = iree_hal_hexagon_mem_alloc_padded_size(size);
  alloc->fd = -1;

  // RPCMEM_DEFAULT_FLAGS gives memory that is cached and coherent on the host.
  // The DSP does its own cache maintenance (see MEMORY_MODEL.md).
  alloc->host_ptr = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                 (int)alloc->alloc_size);
  if (!alloc->host_ptr) {
    iree_allocator_free(host_allocator, alloc);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "out of RPCmem allocating %" PRIu64 " bytes",
                            (uint64_t)alloc->alloc_size);
  }
  IREE_ASSERT(
      iree_host_size_has_alignment((iree_host_size_t)(uintptr_t)alloc->host_ptr,
                                   IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT));

  // Register the allocation with the DSP without mapping it, which uses no DSP
  // address space. The DSP maps it when a command uses it.
  int fd = rpcmem_to_fd(alloc->host_ptr);
  int dsp_err =
      fd < 0 ? AEE_EFAILED
             : fastrpc_mmap(domain_id, fd, alloc->host_ptr, 0,
                            (size_t)alloc->alloc_size, FASTRPC_MAP_FD_DELAYED);
  if (dsp_err != AEE_SUCCESS) {
    rpcmem_free(alloc->host_ptr);
    iree_allocator_free(host_allocator, alloc);
    IREE_TRACE_ZONE_END(z0);
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
        dsp_err, "registering RPCmem with the DSP failed");
  }
  alloc->fd = fd;

  *out_alloc = alloc;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_hal_hexagon_mem_alloc_free(iree_hal_hexagon_mem_alloc_t* alloc) {
  if (!alloc) return;
  IREE_TRACE_ZONE_BEGIN(z0);

  // The DSP has to unmap the allocation before the host deregisters it:
  // deregistering removes the mapping even while the DSP uses it, and the next
  // access crashes the DSP process. Allocations never handed to the DSP skip
  // the RPC. If the RPC fails, the session is gone and with it all mappings.
  int in_use = 0;
  if (alloc->dsp_used) {
    hexagon_dsp_buffer_forget(alloc->rpc_session_handle, alloc->fd, &in_use);
  }
  if (in_use) {
    // A command on the DSP still uses the allocation. Leak it rather than
    // crash the DSP process.
    IREE_ASSERT(false, "RPCmem freed while the DSP uses it");
  } else {
    fastrpc_munmap(alloc->domain_id, alloc->fd, NULL,
                   (size_t)alloc->alloc_size);
    rpcmem_free(alloc->host_ptr);
  }
  iree_allocator_free(alloc->host_allocator, alloc);

  IREE_TRACE_ZONE_END(z0);
}

iree_byte_span_t iree_hal_hexagon_mem_alloc_host_span(
    iree_hal_hexagon_mem_alloc_t* alloc) {
  return iree_make_byte_span(alloc->host_ptr, (iree_host_size_t)alloc->size);
}

void iree_hal_hexagon_mem_alloc_fd_for_dsp(iree_hal_hexagon_mem_alloc_t* alloc,
                                           int* out_fd,
                                           uint64_t* out_alloc_size) {
  alloc->dsp_used = true;
  *out_fd = alloc->fd;
  *out_alloc_size = (uint64_t)alloc->alloc_size;
}
