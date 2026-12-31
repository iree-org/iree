// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/hexagon/executable.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "iree/hal/drivers/hexagon/utils.h"

// Hexagon SDK headers.
#include "AEEStdErr.h"

// Generated from interface/hexagon_dsp.idl.
#include "hexagon_dsp.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_hexagon_executable_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  // DSP session the executable is loaded in, owned by the device.
  rpc_session_handle_t rpc_session_handle;
  // Path of the temporary file holding the shared library, NULL if none or
  // already deleted.
  char* so_file_path;
  // Executable loaded on the DSP, 0 if not loaded.
  rpc_executable_handle_t rpc_executable_handle;
} iree_hal_hexagon_executable_t;

static const iree_hal_executable_vtable_t iree_hal_hexagon_executable_vtable;

static iree_hal_hexagon_executable_t* iree_hal_hexagon_executable_cast(
    iree_hal_executable_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_hexagon_executable_vtable);
  return (iree_hal_hexagon_executable_t*)base_value;
}

// Checks that |executable_data| looks like an ELF file. The DSP loader verifies
// the rest.
static iree_status_t iree_hal_hexagon_executable_verify(
    const iree_hal_executable_params_t* executable_params) {
  if (!iree_string_view_equal(
          executable_params->executable_format,
          iree_make_cstring_view(IREE_HAL_HEXAGON_EXECUTABLE_FORMAT))) {
    return iree_make_status(
        IREE_STATUS_INCOMPATIBLE,
        "hexagon executables must have format '%s', got '%.*s'",
        IREE_HAL_HEXAGON_EXECUTABLE_FORMAT,
        (int)executable_params->executable_format.size,
        executable_params->executable_format.data);
  }
  static const uint8_t elf_magic[4] = {0x7F, 'E', 'L', 'F'};
  iree_const_byte_span_t data = executable_params->executable_data;
  if (data.data_length < sizeof(elf_magic) ||
      memcmp(data.data, elf_magic, sizeof(elf_magic)) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "hexagon executable data is not an ELF file");
  }
  // TODO(hexagon): pass executable constants to the DSP.
  if (executable_params->constant_count > 0) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "hexagon executable constants not implemented");
  }
  return iree_ok_status();
}

// Writes |data| to a new temporary file named
// $TMPDIR/iree-hexagon-XXXXXX.so and returns its path in |out_path|, which the
// caller must free with |host_allocator|.
static iree_status_t iree_hal_hexagon_executable_write_so_file(
    iree_const_byte_span_t data, iree_allocator_t host_allocator,
    char** out_path) {
  *out_path = NULL;
  const char* tmpdir = getenv("TMPDIR");
  if (!tmpdir || !tmpdir[0]) tmpdir = "/tmp";
  // mkstemps() replaces the XXXXXX in front of the suffix.
  static const char file_name[] = "/iree-hexagon-XXXXXX.so";
  static const int suffix_length = 3;  // ".so"
  iree_host_size_t path_size = strlen(tmpdir) + sizeof(file_name);
  char* path = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, path_size, (void**)&path));
  snprintf(path, path_size, "%s%s", tmpdir, file_name);

  int fd = mkstemps(path, suffix_length);
  if (fd < 0) {
    iree_status_t status = iree_status_annotate_f(
        IREE_HAL_HEXAGON_MAKE_STATUS_FROM_ERRNO(
            "creating a temporary file for the executable failed"),
        "path '%s'", path);
    iree_allocator_free(host_allocator, path);
    return status;
  }
  iree_status_t status = iree_ok_status();
  const uint8_t* ptr = data.data;
  iree_host_size_t remaining = data.data_length;
  while (remaining > 0) {
    ssize_t written = write(fd, ptr, remaining);
    if (written < 0) {
      status = IREE_HAL_HEXAGON_MAKE_STATUS_FROM_ERRNO(
          "writing the executable to a temporary file failed");
      break;
    }
    ptr += written;
    remaining -= (iree_host_size_t)written;
  }
  if (close(fd) != 0 && iree_status_is_ok(status)) {
    status = IREE_HAL_HEXAGON_MAKE_STATUS_FROM_ERRNO(
        "closing the temporary executable file failed");
  }
  if (!iree_status_is_ok(status)) {
    unlink(path);
    iree_allocator_free(host_allocator, path);
    return status;
  }
  *out_path = path;
  return iree_ok_status();
}

// Loads the executable on the DSP. The DSP loads shared libraries only from
// files, so the library is written to a temporary file first.
static iree_status_t iree_hal_hexagon_executable_load(
    iree_hal_hexagon_executable_t* executable,
    const iree_hal_executable_params_t* executable_params,
    int keep_executable_files) {
  IREE_RETURN_IF_ERROR(iree_hal_hexagon_executable_write_so_file(
      executable_params->executable_data, executable->host_allocator,
      &executable->so_file_path));
  int dsp_err = hexagon_dsp_executable_load(executable->rpc_session_handle,
                                            executable->so_file_path,
                                            &executable->rpc_executable_handle);
  iree_status_t status = iree_ok_status();
  if (dsp_err != AEE_SUCCESS) {
    executable->rpc_executable_handle = 0;
    status = iree_status_annotate_f(
        IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
            dsp_err, "loading the executable on the DSP failed"),
        "file '%s'", executable->so_file_path);
  }

  // The DSP loader has copied the library to DSP memory when the load call
  // returns, so the file is not needed anymore. Delete it right away, so it is
  // not left behind if the process does not exit cleanly, unless it is kept
  // for tools that read symbols from it. Then destroy deletes it.
  if (!keep_executable_files) {
    unlink(executable->so_file_path);
    iree_allocator_free(executable->host_allocator, executable->so_file_path);
    executable->so_file_path = NULL;
  }
  return status;
}

iree_status_t iree_hal_hexagon_executable_create(
    const iree_hal_executable_params_t* executable_params,
    rpc_session_handle_t rpc_session_handle, int keep_executable_files,
    iree_allocator_t host_allocator, iree_hal_executable_t** out_executable) {
  IREE_ASSERT_ARGUMENT(executable_params);
  IREE_ASSERT_ARGUMENT(out_executable);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_executable = NULL;

  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_hexagon_executable_verify(executable_params));

  iree_hal_hexagon_executable_t* executable = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*executable),
                                (void**)&executable));
  iree_hal_resource_initialize(&iree_hal_hexagon_executable_vtable,
                               &executable->resource);
  executable->host_allocator = host_allocator;
  executable->rpc_session_handle = rpc_session_handle;

  iree_status_t status = iree_hal_hexagon_executable_load(
      executable, executable_params, keep_executable_files);

  if (iree_status_is_ok(status)) {
    *out_executable = (iree_hal_executable_t*)executable;
  } else {
    iree_hal_executable_destroy((iree_hal_executable_t*)executable);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_hexagon_executable_destroy(
    iree_hal_executable_t* base_executable) {
  iree_hal_hexagon_executable_t* executable =
      iree_hal_hexagon_executable_cast(base_executable);
  iree_allocator_t host_allocator = executable->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (executable->rpc_executable_handle) {
    hexagon_dsp_executable_close(executable->rpc_session_handle,
                                 executable->rpc_executable_handle);
  }
  if (executable->so_file_path) {
    unlink(executable->so_file_path);
    iree_allocator_free(host_allocator, executable->so_file_path);
  }
  iree_allocator_free(host_allocator, executable);

  IREE_TRACE_ZONE_END(z0);
}

// The names of the functions are only known to the executable library loaded
// on the DSP, so there is no host-side export table and the index-based
// reflection reports no functions.
static iree_host_size_t iree_hal_hexagon_executable_function_count(
    iree_hal_executable_t* base_executable) {
  return 0;
}

static iree_status_t iree_hal_hexagon_executable_function_info(
    iree_hal_executable_t* base_executable,
    iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t* out_info) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "hexagon executable reflection not implemented");
}

static iree_status_t iree_hal_hexagon_executable_function_parameters(
    iree_hal_executable_t* base_executable,
    iree_hal_executable_function_t function, iree_host_size_t capacity,
    iree_hal_executable_function_parameter_t* out_parameters) {
  return iree_make_status(
      IREE_STATUS_UNIMPLEMENTED,
      "hexagon executable parameter reflection not implemented");
}

// Forwards the lookup to the DSP, which returns a function handle. The handle
// is the function value passed back to the DSP in dispatches.
static iree_status_t iree_hal_hexagon_executable_lookup_function_by_name(
    iree_hal_executable_t* base_executable, iree_string_view_t name,
    iree_hal_executable_function_t* out_function) {
  iree_hal_hexagon_executable_t* executable =
      iree_hal_hexagon_executable_cast(base_executable);
  *out_function = iree_hal_executable_function_invalid();

  // The RPC needs a NUL-terminated name.
  char* name_cstr = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      executable->host_allocator, name.size + 1, (void**)&name_cstr));
  memcpy(name_cstr, name.data, name.size);
  name_cstr[name.size] = 0;

  rpc_function_handle_t function_handle = 0;
  int dsp_err = hexagon_dsp_executable_lookup_function(
      executable->rpc_session_handle, executable->rpc_executable_handle,
      name_cstr, &function_handle);
  iree_allocator_free(executable->host_allocator, name_cstr);
  if (dsp_err == AEE_ERESOURCENOTFOUND) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "hexagon executable has no function '%.*s'",
                            (int)name.size, name.data);
  } else if (dsp_err != AEE_SUCCESS) {
    return IREE_HAL_HEXAGON_MAKE_STATUS_FROM_DSP_ERR(
        dsp_err, "looking up the function on the DSP failed");
  }

  *out_function =
      iree_hal_executable_function_from_value((uint64_t)function_handle);
  return iree_ok_status();
}

static iree_status_t iree_hal_hexagon_executable_lookup_global_by_name(
    iree_hal_executable_t* base_executable, iree_string_view_t name,
    iree_hal_queue_affinity_t queue_affinity, iree_hal_buffer_t** out_buffer) {
  *out_buffer = NULL;
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "hexagon executables have no globals");
}

static const iree_hal_executable_vtable_t iree_hal_hexagon_executable_vtable = {
    .destroy = iree_hal_hexagon_executable_destroy,
    .function_count = iree_hal_hexagon_executable_function_count,
    .function_info = iree_hal_hexagon_executable_function_info,
    .function_parameters = iree_hal_hexagon_executable_function_parameters,
    .lookup_function_by_name =
        iree_hal_hexagon_executable_lookup_function_by_name,
    .lookup_global_by_name = iree_hal_hexagon_executable_lookup_global_by_name,
};
