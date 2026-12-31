// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_H_
#define IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/hexagon/rpc_types.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_t
//===----------------------------------------------------------------------===//

// Executable format produced by the Hexagon compiler target: a Hexagon ELF
// shared library implementing dsp/rt/executable_library.h.
#define IREE_HAL_HEXAGON_EXECUTABLE_FORMAT "embedded-elf-hexagon"

// Creates an executable by loading the shared library in |executable_params|
// on the DSP in the session |rpc_session_handle|, which must outlive the
// executable.
//
// The DSP loads shared libraries only from files, so the library is written to
// a temporary file. The file is deleted once the DSP has loaded it, or, if
// |keep_executable_files| is set, when the executable is destroyed.
//
// Functions are looked up by name on the DSP. The function values returned by
// iree_hal_executable_lookup_function_by_name are DSP function handles
// (rpc_function_handle_t).
iree_status_t iree_hal_hexagon_executable_create(
    const iree_hal_executable_params_t* executable_params,
    rpc_session_handle_t rpc_session_handle, int keep_executable_files,
    iree_allocator_t host_allocator, iree_hal_executable_t** out_executable);

#endif  // IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_H_
