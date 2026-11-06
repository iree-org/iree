// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_LOCAL_COLLECTIVE_WORLD_H_
#define IREE_HAL_LOCAL_COLLECTIVE_WORLD_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// An in-process collective world: the participants of local devices in one
// process that exchange collective data through host memory. The application
// creates it and installs one provider per participant on its device.
//
// A rank that calls iree_hal_channel_split or runs inline collectives must be
// driven by its own host thread: both block until every peer of the group
// arrives. Ranks that split with iree_hal_channel_split_begin and queue their
// collectives may share one host loop.
typedef struct iree_hal_local_collective_world_t
    iree_hal_local_collective_world_t;

// Creates an empty world.
iree_status_t iree_hal_local_collective_world_create(
    iree_allocator_t host_allocator,
    iree_hal_local_collective_world_t** out_world);

void iree_hal_local_collective_world_retain(
    iree_hal_local_collective_world_t* world);
void iree_hal_local_collective_world_release(
    iree_hal_local_collective_world_t* world);

// Fails every group of |world|, pending and future, with |status|; groups
// created later fail too. Takes ownership of |status|.
void iree_hal_local_collective_world_abort(
    iree_hal_local_collective_world_t* world, iree_status_t status);

// Fails every group in which the participant of |provider| holds a rank, for
// an application abandoning that participant. Destroying a local device calls
// it too. Retirement is permanent: the participant cannot join this world
// again and root groups formed without its rank fail, so a recreated
// distributed execution uses a new world. Takes ownership of |status|.
void iree_hal_local_collective_participant_abort(
    iree_hal_channel_provider_t* provider, iree_status_t status);

// Creates a channel provider exposing participant |rank| of |count| in
// |world|. Install it with iree_hal_device_replace_channel_provider.
iree_status_t iree_hal_local_channel_provider_create(
    iree_hal_local_collective_world_t* world, int32_t rank, int32_t count,
    iree_allocator_t host_allocator,
    iree_hal_channel_provider_t** out_provider);

// Returns true if |provider| was created by
// iree_hal_local_channel_provider_create.
bool iree_hal_local_channel_provider_isa(iree_hal_channel_provider_t* provider);

// Returns the world of a local provider, or NULL for any other provider.
iree_hal_local_collective_world_t* iree_hal_local_channel_provider_world(
    iree_hal_channel_provider_t* provider);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_LOCAL_COLLECTIVE_WORLD_H_
