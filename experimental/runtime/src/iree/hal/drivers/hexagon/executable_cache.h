// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_CACHE_H_
#define IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_CACHE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/hexagon/rpc_types.h"

//===----------------------------------------------------------------------===//
// iree_hal_hexagon_executable_cache_t
//===----------------------------------------------------------------------===//

// Creates an executable cache that loads executables on the DSP in the session
// |rpc_session_handle| without caching them. The session must outlive the
// cache and all executables created from it. |keep_executable_files| is passed
// on to iree_hal_hexagon_executable_create.
iree_status_t iree_hal_hexagon_executable_cache_create(
    iree_string_view_t identifier, rpc_session_handle_t rpc_session_handle,
    int keep_executable_files, iree_allocator_t host_allocator,
    iree_hal_executable_cache_t** out_executable_cache);

#endif  // IREE_HAL_DRIVERS_HEXAGON_EXECUTABLE_CACHE_H_
