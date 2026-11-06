// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_LOCAL_COLLECTIVE_CHANNEL_H_
#define IREE_HAL_LOCAL_COLLECTIVE_CHANNEL_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/local/collective_world.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Creates a channel on rank |params.rank| of |params.count| in the group of
// |world| identified by |params.id| and |params.group|. |participant|
// identifies the caller: its repeated handles share one endpoint, and no other
// participant may take the same rank while it holds it. The caller keeps this
// identity distinct from every other participant until the world is released.
iree_status_t iree_hal_local_collective_channel_create(
    iree_hal_local_collective_world_t* world, iree_hal_channel_params_t params,
    const void* participant, iree_allocator_t host_allocator,
    iree_hal_channel_t** out_channel);

// Creates a channel for a device whose provider may be a local provider;
// default rank and count come from the provider. Fails with UNIMPLEMENTED for
// any other provider.
iree_status_t iree_hal_local_collective_channel_create_from_provider(
    iree_hal_channel_provider_t* provider, iree_hal_channel_params_t params,
    iree_allocator_t host_allocator, iree_hal_channel_t** out_channel);

// Returns true if |channel| is a local collective channel.
bool iree_hal_local_collective_channel_isa(iree_hal_channel_t* channel);

// Fails the group of |channel| and the work its peers posted, for a submission
// that will not run its collectives on |channel|. Unlike
// iree_hal_local_collective_participant_abort no participant is retired: once
// every handle on the failed group is released, the same key forms a fresh
// group. Ignores a channel that is not local. Takes ownership of |status|.
void iree_hal_local_collective_channel_abort(iree_hal_channel_t* channel,
                                             iree_status_t status);

// Returns the world-unique id of the channel's group.
uint64_t iree_hal_local_collective_channel_group_id(
    iree_hal_channel_t* channel);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_LOCAL_COLLECTIVE_CHANNEL_H_
