// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Buffer RPCs. See MEMORY_MODEL.md.

#include <stdbool.h>

#include "AEEStdErr.h"
#include "device.h"
#include "hexagon_dsp.h"
#include "residency.h"

// Unmaps the RPCmem allocation |fd| that the host is about to free, if the
// residency cache has mapped it. Sets |in_use| to 1 if a command still uses
// the allocation; it is not unmapped then and the host must not free it.
int hexagon_dsp_buffer_forget(remote_handle64 handle, int fd, int* in_use) {
  if (fd < 0) return AEE_EBADPARM;
  bool is_in_use = false;
  hexagon_dsp_residency_forget(hexagon_dsp_session_residency(handle), fd,
                               &is_in_use);
  *in_use = is_in_use ? 1 : 0;
  return AEE_SUCCESS;
}
