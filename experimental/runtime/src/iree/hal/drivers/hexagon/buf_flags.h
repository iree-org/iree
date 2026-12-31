// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Buffer flags shared by the host and the DSP. Only uses built-in C types so
// that it can be included on both sides.

#ifndef IREE_HAL_DRIVERS_HEXAGON_BUF_FLAGS_H_
#define IREE_HAL_DRIVERS_HEXAGON_BUF_FLAGS_H_

// Flags telling the DSP what the host may do with an allocation between
// executions, so the DSP can skip cache maintenance the host does not need.
// 0 is always safe.

// The host never writes the allocation: it cannot map it, or the contents are
// immutable. The DSP does not need to invalidate it before an execution.
#define IREE_HAL_HEXAGON_BUF_FLAG_HOST_NO_WRITE (1u << 0)
// The host never reads the allocation: it cannot map it. The DSP does not need
// to flush it after an execution.
#define IREE_HAL_HEXAGON_BUF_FLAG_HOST_NO_READ (1u << 1)

#endif  // IREE_HAL_DRIVERS_HEXAGON_BUF_FLAGS_H_
