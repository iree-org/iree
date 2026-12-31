// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// DSP side of the FastRPC session opened by the Hexagon HAL device.

#include "device.h"

#include <stdlib.h>

#include "AEEStdErr.h"
#include "hexagon_dsp.h"

// State of a FastRPC session on the DSP.
typedef struct hexagon_dsp_session_t {
  // Buffers mapped into the DSP address space for this session.
  hexagon_dsp_residency_t* residency;
} hexagon_dsp_session_t;

static hexagon_dsp_session_t* hexagon_dsp_session_cast(remote_handle64 handle) {
  return (hexagon_dsp_session_t*)handle;
}

// Opens a FastRPC session. |uri| contains the name of the library and the DSP
// domain. The returned |handle| is passed to all other functions.
int hexagon_dsp_open(const char* uri, remote_handle64* handle) {
  hexagon_dsp_session_t* session =
      (hexagon_dsp_session_t*)calloc(1, sizeof(*session));
  if (!session) return AEE_ENOMEMORY;
  int err = hexagon_dsp_residency_create(&session->residency);
  if (err != AEE_SUCCESS) {
    free(session);
    return err;
  }
  *handle = (remote_handle64)session;
  return AEE_SUCCESS;
}

// Closes the FastRPC session with |handle| as returned by hexagon_dsp_open.
int hexagon_dsp_close(remote_handle64 handle) {
  hexagon_dsp_session_t* session = hexagon_dsp_session_cast(handle);
  // The host frees its buffers once the session is gone, so unmap them now.
  hexagon_dsp_residency_destroy(session->residency);
  free(session);
  return AEE_SUCCESS;
}

// Sets the maximum bytes of buffers the session keeps mapped at once.
int hexagon_dsp_set_residency_budget(remote_handle64 handle,
                                     int64 budget_bytes) {
  if (budget_bytes <= 0) return AEE_EBADPARM;
  return hexagon_dsp_residency_set_budget(
      hexagon_dsp_session_cast(handle)->residency, (uint64_t)budget_bytes);
}

hexagon_dsp_residency_t* hexagon_dsp_session_residency(remote_handle64 handle) {
  return hexagon_dsp_session_cast(handle)->residency;
}
