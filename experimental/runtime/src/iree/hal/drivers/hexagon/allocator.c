// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/hexagon/allocator.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/drivers/hexagon/buffer.h"
#include "iree/hal/drivers/hexagon/mem_alloc.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_allocator_t
//===----------------------------------------------------------------------===//

#if IREE_TRACING_FEATURES & IREE_TRACING_FEATURE_ALLOCATION_TRACKING
static const char* IREE_HAL_HEXAGON_ALLOCATOR_ID = "Hexagon RPCmem";
#endif  // IREE_TRACING_FEATURE_ALLOCATION_TRACKING

typedef struct iree_hal_hexagon_allocator_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;

  // Placement of all buffers, unowned.
  iree_hal_device_t* device;
  // DSP domain the buffers are registered with.
  iree_hal_hexagon_domain_id_t domain_id;
  // DSP session that may map the buffers, owned by the device.
  rpc_session_handle_t rpc_session_handle;

  // Buffers are released on any thread.
  IREE_STATISTICS(iree_slim_mutex_t statistics_mutex;)
  IREE_STATISTICS(iree_hal_allocator_statistics_t statistics;)
} iree_hal_hexagon_allocator_t;

static const iree_hal_allocator_vtable_t iree_hal_hexagon_allocator_vtable;

static iree_hal_hexagon_allocator_t* iree_hal_hexagon_allocator_cast(
    iree_hal_allocator_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_hexagon_allocator_vtable);
  return (iree_hal_hexagon_allocator_t*)base_value;
}

iree_status_t iree_hal_hexagon_allocator_create(
    iree_hal_device_t* device, iree_hal_hexagon_domain_id_t domain_id,
    rpc_session_handle_t rpc_session_handle, iree_allocator_t host_allocator,
    iree_hal_allocator_t** out_allocator) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(out_allocator);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_allocator = NULL;

  iree_hal_hexagon_allocator_t* allocator = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*allocator),
                                (void**)&allocator));
  iree_hal_resource_initialize(&iree_hal_hexagon_allocator_vtable,
                               &allocator->resource);
  allocator->host_allocator = host_allocator;
  allocator->device = device;
  allocator->domain_id = domain_id;
  allocator->rpc_session_handle = rpc_session_handle;
  IREE_STATISTICS(iree_slim_mutex_initialize(&allocator->statistics_mutex));

  *out_allocator = (iree_hal_allocator_t*)allocator;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_hexagon_allocator_destroy(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  iree_hal_hexagon_allocator_t* allocator =
      iree_hal_hexagon_allocator_cast(base_allocator);
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_STATISTICS(iree_slim_mutex_deinitialize(&allocator->statistics_mutex));
  iree_allocator_free(allocator->host_allocator, allocator);

  IREE_TRACE_ZONE_END(z0);
}

static iree_allocator_t iree_hal_hexagon_allocator_host_allocator(
    const iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  iree_hal_hexagon_allocator_t* allocator =
      (iree_hal_hexagon_allocator_t*)base_allocator;
  return allocator->host_allocator;
}

static iree_status_t iree_hal_hexagon_allocator_trim(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  // Nothing is pooled.
  return iree_ok_status();
}

static void iree_hal_hexagon_allocator_query_statistics(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_allocator_statistics_t* IREE_RESTRICT out_statistics) {
  memset(out_statistics, 0, sizeof(*out_statistics));
  IREE_STATISTICS({
    iree_hal_hexagon_allocator_t* allocator =
        iree_hal_hexagon_allocator_cast(base_allocator);
    iree_slim_mutex_lock(&allocator->statistics_mutex);
    memcpy(out_statistics, &allocator->statistics, sizeof(*out_statistics));
    iree_slim_mutex_unlock(&allocator->statistics_mutex);
  });
}

static iree_status_t iree_hal_hexagon_allocator_query_memory_heaps(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_host_size_t capacity,
    iree_hal_allocator_memory_heap_t* IREE_RESTRICT heaps,
    iree_host_size_t* IREE_RESTRICT out_count) {
  // A single heap: RPCmem, mapped on the host and registered with the DSP.
  const iree_host_size_t count = 1;
  if (out_count) *out_count = count;
  if (capacity < count) {
    // NOTE: lightweight as this is hit in normal pre-sizing usage.
    return iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
  }
  heaps[0] = (iree_hal_allocator_memory_heap_t){
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL |
              IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
              IREE_HAL_MEMORY_TYPE_HOST_COHERENT,
      .allowed_usage = IREE_HAL_BUFFER_USAGE_TRANSFER |
                       IREE_HAL_BUFFER_USAGE_DISPATCH |
                       IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE |
                       IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED |
                       IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT |
                       IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL |
                       IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_RANDOM |
                       IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_SEQUENTIAL_WRITE,
      .max_allocation_size = IREE_HAL_HEXAGON_MEM_ALLOC_MAX_SIZE,
      .min_alignment = IREE_HAL_HEXAGON_MEM_ALLOC_ALIGNMENT,
  };
  return iree_ok_status();
}

static iree_hal_buffer_compatibility_t
iree_hal_hexagon_allocator_query_buffer_compatibility(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_params_t* IREE_RESTRICT params,
    iree_device_size_t* IREE_RESTRICT allocation_size) {
  if (*allocation_size > IREE_HAL_HEXAGON_MEM_ALLOC_MAX_SIZE) {
    return IREE_HAL_BUFFER_COMPATIBILITY_NONE;
  }

  // All memory is RPCmem: the DSP can use it and the host can map it.
  // HOST_VISIBLE is not added if not requested: the DSP skips cache maintenance
  // for buffers the host does not map (see iree_hal_hexagon_buffer_fd_for_dsp).
  params->type &= ~IREE_HAL_MEMORY_TYPE_OPTIMAL;
  params->type |= IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  if (iree_all_bits_set(params->type, IREE_HAL_MEMORY_TYPE_HOST_VISIBLE)) {
    params->type |= IREE_HAL_MEMORY_TYPE_HOST_COHERENT;
  }

  return IREE_HAL_BUFFER_COMPATIBILITY_ALLOCATABLE |
         IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_TRANSFER |
         IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_DISPATCH;
}

// Records the release of a buffer allocated by the allocator in |user_data| and
// releases the reference the buffer held to it.
static void iree_hal_hexagon_allocator_buffer_release(
    void* user_data, iree_hal_buffer_t* buffer) {
  iree_hal_hexagon_allocator_t* allocator =
      (iree_hal_hexagon_allocator_t*)user_data;
  IREE_TRACE_FREE_NAMED(IREE_HAL_HEXAGON_ALLOCATOR_ID, buffer);
  IREE_STATISTICS({
    iree_slim_mutex_lock(&allocator->statistics_mutex);
    iree_hal_allocator_statistics_record_free(
        &allocator->statistics, iree_hal_buffer_memory_type(buffer),
        iree_hal_buffer_allocation_size(buffer));
    iree_slim_mutex_unlock(&allocator->statistics_mutex);
  });
  iree_hal_allocator_release((iree_hal_allocator_t*)allocator);
}

static iree_status_t iree_hal_hexagon_allocator_allocate_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    const iree_hal_buffer_params_t* IREE_RESTRICT params,
    iree_device_size_t allocation_size,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  iree_hal_hexagon_allocator_t* allocator =
      iree_hal_hexagon_allocator_cast(base_allocator);
  *out_buffer = NULL;

  // Coerce options into those required by the device.
  iree_hal_buffer_params_t compat_params = *params;
  iree_hal_buffer_compatibility_t compatibility =
      iree_hal_hexagon_allocator_query_buffer_compatibility(
          base_allocator, &compat_params, &allocation_size);
  if (!iree_all_bits_set(compatibility,
                         IREE_HAL_BUFFER_COMPATIBILITY_ALLOCATABLE)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "hexagon buffers are limited to %" PRIu64
                            " bytes, requested %" PRIu64,
                            (uint64_t)IREE_HAL_HEXAGON_MEM_ALLOC_MAX_SIZE,
                            (uint64_t)allocation_size);
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)allocation_size);

  iree_hal_hexagon_mem_alloc_t* alloc = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_hexagon_mem_alloc_create(
              allocator->domain_id, allocator->rpc_session_handle,
              allocation_size, allocator->host_allocator, &alloc));

  iree_hal_buffer_placement_t placement = {
      .device = allocator->device,
      .queue_affinity = compat_params.queue_affinity
                            ? compat_params.queue_affinity
                            : IREE_HAL_QUEUE_AFFINITY_ANY,
      .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE,
  };
  // Buffers may outlive the allocator (e.g. when the device allocator is
  // replaced), so each one keeps it alive for the release accounting.
  iree_hal_buffer_release_callback_t release_callback = {
      .fn = iree_hal_hexagon_allocator_buffer_release,
      .user_data = allocator,
  };
  iree_hal_allocator_retain(base_allocator);
  iree_hal_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_hexagon_buffer_create(
      alloc, placement, compat_params.type, compat_params.access,
      compat_params.usage, allocation_size, release_callback,
      allocator->host_allocator, &buffer);
  if (iree_status_is_ok(status)) {
    IREE_TRACE_ALLOC_NAMED(IREE_HAL_HEXAGON_ALLOCATOR_ID, buffer,
                           allocation_size);
    IREE_STATISTICS({
      iree_slim_mutex_lock(&allocator->statistics_mutex);
      iree_hal_allocator_statistics_record_alloc(
          &allocator->statistics, compat_params.type, allocation_size);
      iree_slim_mutex_unlock(&allocator->statistics_mutex);
    });
    *out_buffer = buffer;
  } else {
    iree_hal_allocator_release(base_allocator);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_hexagon_allocator_deallocate_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT base_buffer) {
  // Accounting is done by iree_hal_hexagon_allocator_buffer_release.
  iree_hal_buffer_destroy(base_buffer);
}

static iree_status_t iree_hal_hexagon_allocator_import_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    const iree_hal_buffer_params_t* IREE_RESTRICT params,
    iree_hal_external_buffer_t* IREE_RESTRICT external_buffer,
    iree_hal_buffer_release_callback_t release_callback,
    iree_hal_buffer_t** IREE_RESTRICT out_buffer) {
  // The DSP can only map RPCmem: host allocations and file-backed memory would
  // have to be copied, which callers can do themselves.
  *out_buffer = NULL;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon buffers cannot be imported");
}

static iree_status_t iree_hal_hexagon_allocator_export_buffer(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT buffer,
    iree_hal_external_buffer_type_t requested_type,
    iree_hal_external_buffer_flags_t requested_flags,
    iree_hal_external_buffer_t* IREE_RESTRICT out_external_buffer) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon buffers cannot be exported");
}

static bool iree_hal_hexagon_allocator_supports_virtual_memory(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator) {
  return false;
}

static iree_status_t
iree_hal_hexagon_allocator_virtual_memory_query_granularity(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_params_t params,
    iree_device_size_t* IREE_RESTRICT out_minimum_page_size,
    iree_device_size_t* IREE_RESTRICT out_recommended_page_size) {
  *out_minimum_page_size = 0;
  *out_recommended_page_size = 0;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_virtual_memory_reserve(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_queue_affinity_t queue_affinity, iree_device_size_t size,
    iree_hal_buffer_t** IREE_RESTRICT out_virtual_buffer) {
  *out_virtual_buffer = NULL;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_virtual_memory_release(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_physical_memory_allocate(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_params_t params, iree_device_size_t size,
    iree_allocator_t host_allocator,
    iree_hal_physical_memory_t** IREE_RESTRICT out_physical_memory) {
  *out_physical_memory = NULL;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_physical_memory_free(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_physical_memory_t* IREE_RESTRICT physical_memory) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_virtual_memory_map(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset,
    iree_hal_physical_memory_t* IREE_RESTRICT physical_memory,
    iree_device_size_t physical_offset, iree_device_size_t size) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_virtual_memory_unmap(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_virtual_memory_protect(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size,
    iree_hal_queue_affinity_t queue_affinity,
    iree_hal_memory_protection_t protection) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static iree_status_t iree_hal_hexagon_allocator_virtual_memory_advise(
    iree_hal_allocator_t* IREE_RESTRICT base_allocator,
    iree_hal_buffer_t* IREE_RESTRICT virtual_buffer,
    iree_device_size_t virtual_offset, iree_device_size_t size,
    iree_hal_queue_affinity_t queue_affinity, iree_hal_memory_advice_t advice) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "hexagon allocator does not support virtual memory");
}

static const iree_hal_allocator_vtable_t iree_hal_hexagon_allocator_vtable = {
    .destroy = iree_hal_hexagon_allocator_destroy,
    .host_allocator = iree_hal_hexagon_allocator_host_allocator,
    .trim = iree_hal_hexagon_allocator_trim,
    .query_statistics = iree_hal_hexagon_allocator_query_statistics,
    .query_memory_heaps = iree_hal_hexagon_allocator_query_memory_heaps,
    .query_buffer_compatibility =
        iree_hal_hexagon_allocator_query_buffer_compatibility,
    .allocate_buffer = iree_hal_hexagon_allocator_allocate_buffer,
    .deallocate_buffer = iree_hal_hexagon_allocator_deallocate_buffer,
    .import_buffer = iree_hal_hexagon_allocator_import_buffer,
    .export_buffer = iree_hal_hexagon_allocator_export_buffer,
    .supports_virtual_memory =
        iree_hal_hexagon_allocator_supports_virtual_memory,
    .virtual_memory_query_granularity =
        iree_hal_hexagon_allocator_virtual_memory_query_granularity,
    .virtual_memory_reserve = iree_hal_hexagon_allocator_virtual_memory_reserve,
    .virtual_memory_release = iree_hal_hexagon_allocator_virtual_memory_release,
    .physical_memory_allocate =
        iree_hal_hexagon_allocator_physical_memory_allocate,
    .physical_memory_free = iree_hal_hexagon_allocator_physical_memory_free,
    .virtual_memory_map = iree_hal_hexagon_allocator_virtual_memory_map,
    .virtual_memory_unmap = iree_hal_hexagon_allocator_virtual_memory_unmap,
    .virtual_memory_protect = iree_hal_hexagon_allocator_virtual_memory_protect,
    .virtual_memory_advise = iree_hal_hexagon_allocator_virtual_memory_advise,
};
