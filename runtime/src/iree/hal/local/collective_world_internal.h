// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rendezvous state shared by the world, its channels and its requests. All of
// it is guarded by the world mutex.

#ifndef IREE_HAL_LOCAL_COLLECTIVE_WORLD_INTERNAL_H_
#define IREE_HAL_LOCAL_COLLECTIVE_WORLD_INTERNAL_H_

#include "iree/base/internal/atomics.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/local/collective_world.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_local_collective_group_t
    iree_hal_local_collective_group_t;
typedef struct iree_hal_local_collective_split_t
    iree_hal_local_collective_split_t;
typedef struct iree_hal_local_collective_round_t
    iree_hal_local_collective_round_t;
typedef struct iree_hal_local_collective_message_t
    iree_hal_local_collective_message_t;
typedef struct iree_hal_local_collective_request_t
    iree_hal_local_collective_request_t;

struct iree_hal_local_collective_world_t {
  iree_atomic_ref_count_t ref_count;
  iree_allocator_t host_allocator;
  // Guards all rendezvous state of the world.
  iree_slim_mutex_t mutex;
  // Posted whenever rendezvous state changes; host threads waiting on split
  // metadata recheck their condition.
  iree_notification_t notification;
  // Provider identities remain unique until the world is destroyed, even when
  // a provider's allocator reuses its object storage.
  struct iree_hal_local_collective_participant_identity_t* participants;
  // Live groups, linked through |next|.
  iree_hal_local_collective_group_t* groups;
  uint64_t next_group_id;
  // Split calls still collecting or handing out results.
  iree_hal_local_collective_split_t* splits;
  // Failure of the whole world after iree_hal_local_collective_world_abort.
  iree_status_t abort_status;
  // Participants aborted with iree_hal_local_collective_participant_abort.
  struct iree_hal_local_collective_aborted_t* aborted;
  iree_host_size_t aborted_count;
};

// A participant the application abandoned: it may not join any group, and a
// root group expecting it at |rank| of |count| fails with |status|.
typedef struct iree_hal_local_collective_aborted_t {
  const void* participant;
  int32_t rank;
  int32_t count;
  iree_status_t status;
} iree_hal_local_collective_aborted_t;

// One rank of a group.
typedef struct iree_hal_local_collective_endpoint_t {
  // The participant holding the rank, or NULL while no handle is open.
  const void* participant;
  // Open channel handles of the participant on this rank.
  int32_t handle_count;
  // Requests of the participant still in progress; they keep the rank too.
  int32_t in_flight;
  // Ordinal of the next split call of the endpoint.
  uint64_t next_split_ordinal;
  // Ordinal of the next collective the endpoint posts.
  uint64_t next_collective_ordinal;
} iree_hal_local_collective_endpoint_t;

struct iree_hal_local_collective_group_t {
  iree_hal_local_collective_group_t* next;
  // Unique within the world; never reused.
  uint64_t id;
  // Channel handles plus in-flight requests; the group is freed at zero.
  iree_host_size_t reference_count;
  // Open channel handles over all ranks. Once it drops to zero the group is
  // closed: later joins with the same key create a new group.
  int32_t handle_total;
  bool closed;
  int32_t count;
  // Identity: the serialized root id and group key, or the parent group id,
  // split ordinal and color.
  iree_host_size_t key_length;
  uint8_t* key;
  iree_hal_local_collective_endpoint_t* endpoints;
  // Collective rounds with at least one posted participant.
  iree_hal_local_collective_round_t* rounds;
  // Point-to-point ordinals, indexed by source * count + target.
  uint64_t* send_ordinals;
  uint64_t* recv_ordinals;
  // Published sends no receive has matched yet.
  iree_hal_local_collective_message_t* messages;
  // Posted receives no send has matched yet.
  iree_hal_local_collective_request_t* pending_recvs;
  // First abort of the group; all later work fails with it.
  iree_status_t failure;
};

// One split call of a group: every rank posts a color and key, the last
// arrival forms the subgroups, and each rank takes its result.
struct iree_hal_local_collective_split_t {
  iree_hal_local_collective_split_t* next;
  uint64_t parent_group_id;
  uint64_t ordinal;
  int32_t count;
  int32_t arrived;
  int32_t departed;
  // Ranks that will take their result; an abort lowers it to |arrived|.
  int32_t expected_departures;
  bool complete;
  // Failure of the whole split, owned by the split.
  iree_status_t status;
  // Indexed by parent rank.
  int32_t* colors;
  int32_t* keys;
  const void** participants;
  // Subgroup joined on behalf of each parent rank (NULL for NO_COLOR) and its
  // rank there.
  iree_hal_local_collective_group_t** groups;
  int32_t* ranks;
  // Ranks that posted but will not take their result; the subgroup formed for
  // them is left once the split completes.
  bool* abandoned;
};

// Posts |color| and |key| for |rank| of |group| without waiting and returns
// the split it joined. The last rank to post forms the subgroups and completes
// the split. Requires the world mutex.
iree_status_t iree_hal_local_collective_split_post(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank, int32_t color,
    int32_t key, iree_hal_local_collective_split_t** out_split);

// Returns the subgroup and subgroup rank a complete |split| formed for |rank|,
// or a NULL group for NO_COLOR, and departs |rank| from it. Requires the world
// mutex.
iree_status_t iree_hal_local_collective_split_take(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split, int32_t rank,
    iree_hal_local_collective_group_t** out_group, int32_t* out_rank);

// Departs |rank| from |split| without taking its result; a subgroup formed for
// it is left. Requires the world mutex.
void iree_hal_local_collective_split_abandon(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split, int32_t rank);

// Departs the abandoned ranks of a |split| that has just completed. Requires
// the world mutex.
void iree_hal_local_collective_split_retire_abandoned(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split);

// Posts |color| and |key| for |rank| of |group| and blocks until every rank
// has posted. Returns the subgroup and subgroup rank joined for the caller,
// or a NULL group for NO_COLOR. Requires the world mutex; releases it while
// waiting.
iree_status_t iree_hal_local_collective_split_rendezvous(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank, int32_t color,
    int32_t key, iree_hal_local_collective_group_t** out_group,
    int32_t* out_rank);

// Finds or creates the live group with |key| and takes rank |rank| for
// |participant|. Requires the world mutex.
iree_status_t iree_hal_local_collective_group_join(
    iree_hal_local_collective_world_t* world, iree_const_byte_span_t key,
    int32_t rank, int32_t count, const void* participant,
    iree_hal_local_collective_group_t** out_group);

// Drops one reference that is not a channel handle; frees the group with its
// last reference. Requires the world mutex.
void iree_hal_local_collective_group_release(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group);

// Records a request of |rank| starting or ending; a rank with work in flight
// keeps its participant. Requires the world mutex.
void iree_hal_local_collective_endpoint_begin_work(
    iree_hal_local_collective_group_t* group, int32_t rank);
void iree_hal_local_collective_endpoint_end_work(
    iree_hal_local_collective_group_t* group, int32_t rank);

// Returns true if |group| is a root group: one created from channel params
// rather than by a split.
bool iree_hal_local_collective_group_is_root(
    const iree_hal_local_collective_group_t* group);

// Releases one handle on |rank|; frees the group with its last reference.
// Requires the world mutex.
void iree_hal_local_collective_group_leave(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank);

// Frees the unmatched messages of every group, and with them the groups they
// kept alive. Called when the world is destroyed.
void iree_hal_local_collective_world_drop_messages(
    iree_hal_local_collective_world_t* world);

// Returns the world-owned identity of a local provider. Requires a provider
// created by iree_hal_local_channel_provider_create.
const void* iree_hal_local_channel_provider_participant(
    iree_hal_channel_provider_t* provider);

// Returns the world, group and rank of a local collective channel.
void iree_hal_local_collective_channel_endpoint(
    iree_hal_channel_t* channel, iree_hal_local_collective_world_t** out_world,
    iree_hal_local_collective_group_t** out_group, int32_t* out_rank);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_LOCAL_COLLECTIVE_WORLD_INTERNAL_H_
