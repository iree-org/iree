// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// DSP side of the FastRPC session opened by the Hexagon HAL device.

#ifndef IREE_HAL_DRIVERS_HEXAGON_DSP_DEVICE_H_
#define IREE_HAL_DRIVERS_HEXAGON_DSP_DEVICE_H_

#include "remote.h"
#include "residency.h"

// Returns the residency cache of the FastRPC session |handle| (as returned by
// hexagon_dsp_open), which maps the buffers commands use into the DSP address
// space.
hexagon_dsp_residency_t* hexagon_dsp_session_residency(remote_handle64 handle);

#endif  // IREE_HAL_DRIVERS_HEXAGON_DSP_DEVICE_H_
