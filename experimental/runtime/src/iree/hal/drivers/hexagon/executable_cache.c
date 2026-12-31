// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/hexagon/executable_cache.h"

#include <string.h>

#include "iree/hal/drivers/hexagon/executable.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_cache_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_hexagon_executable_cache_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  // DSP session executables are loaded in, owned by the device.
  rpc_session_handle_t rpc_session_handle;
  // Keep the shared library files of executables until they are destroyed.
  int keep_executable_files;
} iree_hal_hexagon_executable_cache_t;

static const iree_hal_executable_cache_vtable_t
    iree_hal_hexagon_executable_cache_vtable;

static iree_hal_hexagon_executable_cache_t*
iree_hal_hexagon_executable_cache_cast(
    iree_hal_executable_cache_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_hexagon_executable_cache_vtable);
  return (iree_hal_hexagon_executable_cache_t*)base_value;
}

iree_status_t iree_hal_hexagon_executable_cache_create(
    iree_string_view_t identifier, rpc_session_handle_t rpc_session_handle,
    int keep_executable_files, iree_allocator_t host_allocator,
    iree_hal_executable_cache_t** out_executable_cache) {
  IREE_ASSERT_ARGUMENT(out_executable_cache);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_executable_cache = NULL;

  iree_hal_hexagon_executable_cache_t* executable_cache = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*executable_cache),
                                (void**)&executable_cache));
  iree_hal_resource_initialize(&iree_hal_hexagon_executable_cache_vtable,
                               &executable_cache->resource);
  executable_cache->host_allocator = host_allocator;
  executable_cache->rpc_session_handle = rpc_session_handle;
  executable_cache->keep_executable_files = keep_executable_files;

  *out_executable_cache = (iree_hal_executable_cache_t*)executable_cache;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_hexagon_executable_cache_destroy(
    iree_hal_executable_cache_t* base_executable_cache) {
  iree_hal_hexagon_executable_cache_t* executable_cache =
      iree_hal_hexagon_executable_cache_cast(base_executable_cache);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(executable_cache->host_allocator, executable_cache);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_hal_hexagon_executable_cache_infer_format(
    iree_hal_executable_cache_t* base_executable_cache,
    iree_hal_executable_caching_mode_t caching_mode,
    iree_const_byte_span_t executable_data,
    iree_host_size_t executable_format_capacity, char* executable_format,
    iree_host_size_t* out_inferred_size) {
  // Only data of known size is supported: the size of an ELF file is not
  // stored in a single header field.
  static const uint8_t elf_magic[4] = {0x7F, 'E', 'L', 'F'};
  if (executable_data.data_length < sizeof(elf_magic) ||
      memcmp(executable_data.data, elf_magic, sizeof(elf_magic)) != 0) {
    return iree_make_status(IREE_STATUS_INCOMPATIBLE,
                            "executable data is not a hexagon ELF file");
  }
  iree_string_view_t format =
      iree_make_cstring_view(IREE_HAL_HEXAGON_EXECUTABLE_FORMAT);
  if (executable_format_capacity < format.size + 1) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "executable format buffer too small");
  }
  memcpy(executable_format, format.data, format.size);
  executable_format[format.size] = 0;
  *out_inferred_size = executable_data.data_length;
  return iree_ok_status();
}

static bool iree_hal_hexagon_executable_cache_can_prepare_format(
    iree_hal_executable_cache_t* base_executable_cache,
    iree_hal_executable_caching_mode_t caching_mode,
    iree_string_view_t executable_format) {
  return iree_string_view_equal(
      executable_format,
      iree_make_cstring_view(IREE_HAL_HEXAGON_EXECUTABLE_FORMAT));
}

static iree_status_t iree_hal_hexagon_executable_cache_prepare_executable(
    iree_hal_executable_cache_t* base_executable_cache,
    const iree_hal_executable_params_t* executable_params,
    iree_hal_executable_t** out_executable) {
  iree_hal_hexagon_executable_cache_t* executable_cache =
      iree_hal_hexagon_executable_cache_cast(base_executable_cache);
  return iree_hal_hexagon_executable_create(
      executable_params, executable_cache->rpc_session_handle,
      executable_cache->keep_executable_files, executable_cache->host_allocator,
      out_executable);
}

static const iree_hal_executable_cache_vtable_t
    iree_hal_hexagon_executable_cache_vtable = {
        .destroy = iree_hal_hexagon_executable_cache_destroy,
        .infer_format = iree_hal_hexagon_executable_cache_infer_format,
        .can_prepare_format =
            iree_hal_hexagon_executable_cache_can_prepare_format,
        .prepare_executable =
            iree_hal_hexagon_executable_cache_prepare_executable,
};
