// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Executable RPCs: loads executable libraries (rt/executable_library.h) built
// by the Hexagon compiler target and looks up their functions.

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "hexagon_dsp.h"
#include "rt/executable_library.h"

typedef struct hexagon_dsp_executable_t hexagon_dsp_executable_t;

// A function exported by a loaded executable. Function handles returned to the
// host point to these and stay valid while the executable is loaded.
typedef struct hexagon_dsp_function_t {
  // Executable containing the function.
  const hexagon_dsp_executable_t* executable;
  hexagon_executable_dispatch_fn_t dispatch_fn;
  // Export name, for lookups and diagnostics.
  const char* name;
  // Dispatch attributes, NULL if the executable has no attribute table.
  const hexagon_executable_dispatch_attrs_t* attrs;
} hexagon_dsp_function_t;

// A loaded executable. Executable handles returned to the host point to these.
struct hexagon_dsp_executable_t {
  // Path of the shared library.
  char* path;
  // Handle returned by dlopen.
  void* library_handle;
  // Library information returned by the query function.
  const hexagon_executable_library_t* library;
  // Environment passed to dispatches.
  // TODO(hexagon): populate the executable constants.
  hexagon_executable_environment_t environment;
  // One entry per export.
  hexagon_dsp_function_t* functions;
  uint32_t function_count;
};

static void hexagon_dsp_executable_free(hexagon_dsp_executable_t* executable) {
  if (executable->library_handle) dlclose(executable->library_handle);
  free(executable->functions);
  free(executable->path);
  free(executable);
}

// Fills the function table of |executable| from the library exports.
static int hexagon_dsp_executable_initialize_functions(
    hexagon_dsp_executable_t* executable) {
  const hexagon_executable_export_table_t* exports =
      &executable->library->exports;
  if (exports->count == 0) return AEE_SUCCESS;
  // Functions are looked up by name, so names are required.
  if (!exports->names) {
    FARF(ERROR,
         "hexagon: executable '%s' has no export names, cannot look up "
         "functions",
         executable->path);
    return AEE_EUNSUPPORTED;
  }
  executable->functions = (hexagon_dsp_function_t*)calloc(
      exports->count, sizeof(*executable->functions));
  if (!executable->functions) return AEE_ENOMEMORY;
  executable->function_count = exports->count;
  for (uint32_t i = 0; i < exports->count; ++i) {
    hexagon_dsp_function_t* function = &executable->functions[i];
    function->executable = executable;
    function->dispatch_fn = exports->ptrs[i];
    function->name = exports->names[i];
    function->attrs = exports->attrs ? &exports->attrs[i] : NULL;
  }
  return AEE_SUCCESS;
}

// Opens the shared library of |executable| and queries its library info.
static int hexagon_dsp_executable_initialize(
    hexagon_dsp_executable_t* executable) {
  executable->library_handle = dlopen(executable->path, RTLD_NOW);
  if (!executable->library_handle) {
    const char* error = dlerror();
    FARF(ERROR, "hexagon: dlopen of executable '%s' failed: %s",
         executable->path, error ? error : "unknown error");
    return AEE_EUNABLETOLOAD;
  }

  hexagon_executable_library_query_fn_t query_fn =
      (hexagon_executable_library_query_fn_t)dlsym(
          executable->library_handle, HEXAGON_EXECUTABLE_LIBRARY_EXPORT_NAME);
  if (!query_fn) {
    FARF(ERROR, "hexagon: executable '%s' does not export %s", executable->path,
         HEXAGON_EXECUTABLE_LIBRARY_EXPORT_NAME);
    return AEE_ERESOURCENOTFOUND;
  }

  // The query returns a pointer to the header, which is the first member of the
  // library structure of the returned version.
  const hexagon_executable_library_header_t** header = query_fn(
      HEXAGON_EXECUTABLE_LIBRARY_VERSION_LATEST, &executable->environment);
  if (!header) {
    FARF(ERROR, "hexagon: executable '%s' does not support version 0x%08x",
         executable->path, HEXAGON_EXECUTABLE_LIBRARY_VERSION_LATEST);
    return AEE_EVERSIONNOTSUPPORT;
  }
  if ((*header)->version != HEXAGON_EXECUTABLE_LIBRARY_VERSION_LATEST) {
    FARF(ERROR, "hexagon: executable '%s' has version 0x%08x, expected 0x%08x",
         executable->path, (unsigned)(*header)->version,
         HEXAGON_EXECUTABLE_LIBRARY_VERSION_LATEST);
    return AEE_EVERSIONNOTSUPPORT;
  }
  executable->library = (const hexagon_executable_library_t*)header;

  // Symbols are resolved by the DSP loader, HAL imports are not supported.
  if (executable->library->imports.count != 0) {
    FARF(ERROR,
         "hexagon: executable '%s' has %u imports, which are not "
         "supported",
         executable->path, (unsigned)executable->library->imports.count);
    return AEE_EUNSUPPORTED;
  }

  return hexagon_dsp_executable_initialize_functions(executable);
}

// Loads the executable library at the path |name| (a file on the host, which
// the DSP loader reads). Returns the executable in |executable_handle|.
int hexagon_dsp_executable_load(remote_handle64 handle, const char* name,
                                int64* executable_handle) {
  if (!name || !executable_handle) return AEE_EBADPARM;
  hexagon_dsp_executable_t* executable =
      (hexagon_dsp_executable_t*)calloc(1, sizeof(*executable));
  if (!executable) return AEE_ENOMEMORY;
  executable->path = strdup(name);
  int err = executable->path ? hexagon_dsp_executable_initialize(executable)
                             : AEE_ENOMEMORY;
  if (err != AEE_SUCCESS) {
    hexagon_dsp_executable_free(executable);
    return err;
  }
  *executable_handle = (int64)(intptr_t)executable;
  return AEE_SUCCESS;
}

// Unloads the executable |executable_handle|. Its function handles become
// invalid.
int hexagon_dsp_executable_close(remote_handle64 handle,
                                 int64 executable_handle) {
  if (!executable_handle) return AEE_EBADPARM;
  hexagon_dsp_executable_free(
      (hexagon_dsp_executable_t*)(intptr_t)executable_handle);
  return AEE_SUCCESS;
}

// Looks up the function |name| exported by the executable |executable_handle|
// and returns it in |function_handle|. Returns AEE_ERESOURCENOTFOUND if there
// is no such function.
int hexagon_dsp_executable_lookup_function(remote_handle64 handle,
                                           int64 executable_handle,
                                           const char* name,
                                           int64* function_handle) {
  if (!executable_handle || !name || !function_handle) return AEE_EBADPARM;
  const hexagon_dsp_executable_t* executable =
      (const hexagon_dsp_executable_t*)(intptr_t)executable_handle;
  for (uint32_t i = 0; i < executable->function_count; ++i) {
    const hexagon_dsp_function_t* function = &executable->functions[i];
    if (function->name && strcmp(function->name, name) == 0) {
      *function_handle = (int64)(intptr_t)function;
      return AEE_SUCCESS;
    }
  }
  return AEE_ERESOURCENOTFOUND;
}
