// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_LOCAL_COLLECTIVE_ROUND_H_
#define IREE_HAL_LOCAL_COLLECTIVE_ROUND_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Called once per request after its outputs are written, or with the failure
// of its round. Owns |status|. Runs outside all transport locks, possibly
// before iree_hal_local_collective_post returns. It is the only completion
// signal.
typedef void (*iree_hal_local_collective_ready_fn_t)(void* user_data,
                                                     iree_status_t status);

// One participant's part in a collective round of an in-process channel.
typedef struct iree_hal_local_collective_request_t
    iree_hal_local_collective_request_t;

// Posts this endpoint's next collective on |channel| and returns without
// waiting for peers. Rounds pair by the endpoint's collective ordinal. All
// participants must agree on |op|, |param| and |element_count|; otherwise the
// round fails for every participant. |send| and |recv| must stay valid until
// |ready| runs. A request that owns payload work (see
// iree_hal_local_collective_request_is_owner) must drive
// iree_hal_local_collective_execute until it returns true, also after an
// abort: peers of an owned round complete only through it.
iree_status_t iree_hal_local_collective_post(
    iree_hal_channel_t* channel, iree_hal_collective_op_t op, uint32_t param,
    iree_byte_span_t send, iree_byte_span_t recv, uint64_t element_count,
    iree_hal_local_collective_ready_fn_t ready, void* user_data,
    iree_hal_local_collective_request_t** out_request);

// Returns true if |request| owns its round's payload work.
bool iree_hal_local_collective_request_is_owner(
    iree_hal_local_collective_request_t* request);

// Runs up to |budget| bytes of the payload work |request| owns. Returns true
// once it owns no more work; later calls return true at once. For a round
// that is after every participant's |ready| ran; a point-to-point request may
// still wait for its |ready| until a peer's send delivers.
bool iree_hal_local_collective_execute(
    iree_hal_local_collective_request_t* request, iree_host_size_t budget);

void iree_hal_local_collective_request_release(
    iree_hal_local_collective_request_t* request);

// Runs this endpoint's next collective on |channel| on the calling thread and
// returns once its outputs are written or its round failed. Blocks until every
// peer has posted, so peers must post from other threads; never call it from a
// task executor worker.
iree_status_t iree_hal_local_collective_run(
    iree_hal_channel_t* channel, iree_hal_collective_op_t op, uint32_t param,
    iree_byte_span_t send, iree_byte_span_t recv, uint64_t element_count);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_LOCAL_COLLECTIVE_ROUND_H_
