// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/hexagon/buffer.h"

#include <inttypes.h>

#include "iree/hal/drivers/hexagon/buf_flags.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_buffer_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_hexagon_buffer_t {
  iree_hal_buffer_t base;
  iree_allocator_t host_allocator;
  iree_hal_buffer_release_callback_t release_callback;
  // RPCmem backing the buffer, owned.
  iree_hal_hexagon_mem_alloc_t* alloc;
} iree_hal_hexagon_buffer_t;

static const iree_hal_buffer_vtable_t iree_hal_hexagon_buffer_vtable;

static bool iree_hal_hexagon_buffer_isa(iree_hal_buffer_t* base_value) {
  return iree_hal_resource_is(base_value, &iree_hal_hexagon_buffer_vtable);
}

static iree_hal_hexagon_buffer_t* iree_hal_hexagon_buffer_cast(
    iree_hal_buffer_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_hexagon_buffer_vtable);
  return (iree_hal_hexagon_buffer_t*)base_value;
}

iree_status_t iree_hal_hexagon_buffer_create(
    iree_hal_hexagon_mem_alloc_t* alloc, iree_hal_buffer_placement_t placement,
    iree_hal_memory_type_t memory_type, iree_hal_memory_access_t allowed_access,
    iree_hal_buffer_usage_t allowed_usage, iree_device_size_t allocation_size,
    iree_hal_buffer_release_callback_t release_callback,
    iree_allocator_t host_allocator, iree_hal_buffer_t** out_buffer) {
  IREE_ASSERT_ARGUMENT(alloc);
  IREE_ASSERT_ARGUMENT(out_buffer);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_buffer = NULL;

  iree_hal_hexagon_buffer_t* buffer = NULL;
  iree_status_t status =
      iree_allocator_malloc(host_allocator, sizeof(*buffer), (void**)&buffer);
  if (!iree_status_is_ok(status)) {
    iree_hal_hexagon_mem_alloc_free(alloc);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  iree_hal_buffer_initialize(placement, &buffer->base, allocation_size,
                             /*byte_offset=*/0, /*byte_length=*/allocation_size,
                             memory_type, allowed_access, allowed_usage,
                             &iree_hal_hexagon_buffer_vtable, &buffer->base);
  buffer->host_allocator = host_allocator;
  buffer->release_callback = release_callback;
  buffer->alloc = alloc;

  *out_buffer = &buffer->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_hexagon_buffer_destroy(iree_hal_buffer_t* base_buffer) {
  iree_hal_hexagon_buffer_t* buffer = iree_hal_hexagon_buffer_cast(base_buffer);
  iree_allocator_t host_allocator = buffer->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (buffer->release_callback.fn) {
    buffer->release_callback.fn(buffer->release_callback.user_data,
                                base_buffer);
  }
  iree_hal_hexagon_mem_alloc_free(buffer->alloc);
  iree_allocator_free(host_allocator, buffer);

  IREE_TRACE_ZONE_END(z0);
}

// Returns what the host may do with |buffer| between executions, as
// IREE_HAL_HEXAGON_BUF_FLAG_*. The host only accesses buffers it can map (see
// iree_hal_hexagon_buffer_map_range) and never writes immutable contents.
static uint32_t iree_hal_hexagon_buffer_host_flags(iree_hal_buffer_t* buffer) {
  iree_hal_buffer_usage_t usage = iree_hal_buffer_allowed_usage(buffer);
  bool host_maps =
      iree_all_bits_set(iree_hal_buffer_memory_type(buffer),
                        IREE_HAL_MEMORY_TYPE_HOST_VISIBLE) &&
      iree_any_bit_set(usage, IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED |
                                  IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT);
  if (!host_maps) {
    return IREE_HAL_HEXAGON_BUF_FLAG_HOST_NO_READ |
           IREE_HAL_HEXAGON_BUF_FLAG_HOST_NO_WRITE;
  }
  if (iree_all_bits_set(usage, IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE) ||
      !iree_all_bits_set(iree_hal_buffer_allowed_access(buffer),
                         IREE_HAL_MEMORY_ACCESS_WRITE)) {
    return IREE_HAL_HEXAGON_BUF_FLAG_HOST_NO_WRITE;
  }
  return 0;
}

iree_status_t iree_hal_hexagon_buffer_fd_for_dsp(iree_hal_buffer_t* buffer,
                                                 int* out_fd,
                                                 uint64_t* out_alloc_size,
                                                 uint32_t* out_flags) {
  *out_fd = -1;
  *out_alloc_size = 0;
  *out_flags = 0;
  iree_hal_buffer_t* allocated_buffer =
      iree_hal_buffer_allocated_buffer(buffer);
  if (!iree_hal_hexagon_buffer_isa(allocated_buffer)) {
    return iree_make_status(IREE_STATUS_INCOMPATIBLE,
                            "buffer was not allocated by the hexagon driver");
  }
  iree_hal_hexagon_mem_alloc_fd_for_dsp(
      iree_hal_hexagon_buffer_cast(allocated_buffer)->alloc, out_fd,
      out_alloc_size);
  *out_flags = iree_hal_hexagon_buffer_host_flags(allocated_buffer);
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_buffer_map_range(
    iree_hal_buffer_t* base_buffer, iree_hal_mapping_mode_t mapping_mode,
    iree_hal_memory_access_t memory_access,
    iree_device_size_t local_byte_offset, iree_device_size_t local_byte_length,
    iree_hal_buffer_mapping_t* mapping) {
  iree_hal_hexagon_buffer_t* buffer = iree_hal_hexagon_buffer_cast(base_buffer);
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
      iree_hal_buffer_memory_type(base_buffer),
      IREE_HAL_MEMORY_TYPE_HOST_VISIBLE));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_usage(
      iree_hal_buffer_allowed_usage(base_buffer),
      mapping_mode == IREE_HAL_MAPPING_MODE_PERSISTENT
          ? IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT
          : IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED));

  // RPCmem is always mapped on the host, so mapping only returns a pointer.
  iree_byte_span_t host_span =
      iree_hal_hexagon_mem_alloc_host_span(buffer->alloc);
  if (local_byte_offset > host_span.data_length ||
      local_byte_length > host_span.data_length - local_byte_offset) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "mapping range [%" PRIu64 ", +%" PRIu64
                            ") exceeds the buffer size %" PRIhsz,
                            (uint64_t)local_byte_offset,
                            (uint64_t)local_byte_length, host_span.data_length);
  }
  mapping->contents = iree_make_byte_span(host_span.data + local_byte_offset,
                                          local_byte_length);
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_buffer_unmap_range(
    iree_hal_buffer_t* base_buffer, iree_device_size_t local_byte_offset,
    iree_device_size_t local_byte_length, iree_hal_buffer_mapping_t* mapping) {
  // Nothing to do, see iree_hal_hexagon_buffer_map_range.
  return iree_ok_status();
}

// RPCmem is cached and coherent on the host, so the host needs no cache
// maintenance. The DSP does its own (see MEMORY_MODEL.md).
static iree_status_t iree_hal_hexagon_buffer_invalidate_range(
    iree_hal_buffer_t* base_buffer, iree_device_size_t local_byte_offset,
    iree_device_size_t local_byte_length) {
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_buffer_flush_range(
    iree_hal_buffer_t* base_buffer, iree_device_size_t local_byte_offset,
    iree_device_size_t local_byte_length) {
  return iree_ok_status();
}

static const iree_hal_buffer_vtable_t iree_hal_hexagon_buffer_vtable = {
    .recycle = iree_hal_buffer_recycle,
    .destroy = iree_hal_hexagon_buffer_destroy,
    .map_range = iree_hal_hexagon_buffer_map_range,
    .unmap_range = iree_hal_hexagon_buffer_unmap_range,
    .invalidate_range = iree_hal_hexagon_buffer_invalidate_range,
    .flush_range = iree_hal_hexagon_buffer_flush_range,
};
