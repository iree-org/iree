// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/collective_world.h"

#include <string.h>

#include "iree/hal/local/collective_world_internal.h"

// A stable identity allocated from the world's allocator. Providers keep their
// normal allocator lifetime, while channels and retirement records can retain
// this identity until the world is destroyed.
typedef struct iree_hal_local_collective_participant_identity_t {
  struct iree_hal_local_collective_participant_identity_t* next;
} iree_hal_local_collective_participant_identity_t;

//===----------------------------------------------------------------------===//
// iree_hal_local_collective_world_t
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_local_collective_world_create(
    iree_allocator_t host_allocator,
    iree_hal_local_collective_world_t** out_world) {
  IREE_ASSERT_ARGUMENT(out_world);
  *out_world = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_local_collective_world_t* world = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(host_allocator, sizeof(*world), (void**)&world));
  memset(world, 0, sizeof(*world));
  iree_atomic_ref_count_init(&world->ref_count);
  world->host_allocator = host_allocator;
  iree_slim_mutex_initialize(&world->mutex);
  iree_notification_initialize(&world->notification);
  *out_world = world;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_local_collective_world_destroy(
    iree_hal_local_collective_world_t* world) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t host_allocator = world->host_allocator;
  iree_hal_local_collective_world_drop_messages(world);
  // Splits an abort left without their absent ranks.
  while (world->splits) {
    iree_hal_local_collective_split_t* split = world->splits;
    world->splits = split->next;
    iree_status_free(split->status);
    iree_allocator_free(host_allocator, split);
  }
  for (iree_host_size_t i = 0; i < world->aborted_count; ++i) {
    iree_status_free(world->aborted[i].status);
  }
  iree_allocator_free(host_allocator, world->aborted);
  while (world->participants) {
    iree_hal_local_collective_participant_identity_t* participant =
        world->participants;
    world->participants = participant->next;
    iree_allocator_free(host_allocator, participant);
  }
  iree_status_free(world->abort_status);
  iree_notification_deinitialize(&world->notification);
  iree_slim_mutex_deinitialize(&world->mutex);
  iree_allocator_free(host_allocator, world);
  IREE_TRACE_ZONE_END(z0);
}

void iree_hal_local_collective_world_retain(
    iree_hal_local_collective_world_t* world) {
  if (IREE_LIKELY(world)) {
    iree_atomic_ref_count_inc(&world->ref_count);
  }
}

void iree_hal_local_collective_world_release(
    iree_hal_local_collective_world_t* world) {
  if (IREE_LIKELY(world) && iree_atomic_ref_count_dec(&world->ref_count) == 1) {
    iree_hal_local_collective_world_destroy(world);
  }
}

//===----------------------------------------------------------------------===//
// iree_hal_local_collective_group_t
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_local_collective_group_join(
    iree_hal_local_collective_world_t* world, iree_const_byte_span_t key,
    int32_t rank, int32_t count, const void* participant,
    iree_hal_local_collective_group_t** out_group) {
  *out_group = NULL;
  if (!iree_status_is_ok(world->abort_status)) {
    return iree_status_clone(world->abort_status);
  }
  for (iree_host_size_t i = 0; i < world->aborted_count; ++i) {
    if (world->aborted[i].participant == participant) {
      return iree_status_clone(world->aborted[i].status);
    }
  }
  iree_hal_local_collective_group_t* group = world->groups;
  for (; group; group = group->next) {
    if (!group->closed && group->key_length == key.data_length &&
        memcmp(group->key, key.data, key.data_length) == 0) {
      break;
    }
  }
  if (group && group->count != count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective group has %d participants but rank %d "
                            "joined with a count of %d",
                            group->count, rank, count);
  }
  if (!group) {
    iree_host_size_t total_size = 0;
    iree_host_size_t key_offset = 0;
    iree_host_size_t endpoints_offset = 0;
    iree_host_size_t send_ordinals_offset = 0;
    iree_host_size_t recv_ordinals_offset = 0;
    IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
        iree_sizeof_struct(*group), &total_size,
        IREE_STRUCT_FIELD(count, iree_hal_local_collective_endpoint_t,
                          &endpoints_offset),
        IREE_STRUCT_ARRAY_FIELD(count, count, uint64_t, &send_ordinals_offset),
        IREE_STRUCT_ARRAY_FIELD(count, count, uint64_t, &recv_ordinals_offset),
        IREE_STRUCT_FIELD(key.data_length, uint8_t, &key_offset)));
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(world->host_allocator,
                                               total_size, (void**)&group));
    memset(group, 0, total_size);
    group->id = world->next_group_id++;
    group->count = count;
    group->key_length = key.data_length;
    group->key = (uint8_t*)group + key_offset;
    memcpy(group->key, key.data, key.data_length);
    group->endpoints =
        (iree_hal_local_collective_endpoint_t*)((uint8_t*)group +
                                                endpoints_offset);
    group->send_ordinals = (uint64_t*)((uint8_t*)group + send_ordinals_offset);
    group->recv_ordinals = (uint64_t*)((uint8_t*)group + recv_ordinals_offset);
    group->next = world->groups;
    world->groups = group;
  }
  iree_hal_local_collective_endpoint_t* endpoint = &group->endpoints[rank];
  if (endpoint->participant && endpoint->participant != participant) {
    // A group created above always has a free endpoint.
    return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                            "rank %d of the collective group is held by "
                            "another participant",
                            rank);
  }
  for (int32_t other = 0; other < group->count; ++other) {
    if (other != rank && participant &&
        group->endpoints[other].participant == participant) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "participant holds rank %d of the collective "
                              "group and cannot also take rank %d",
                              other, rank);
    }
  }
  endpoint->participant = participant;
  ++endpoint->handle_count;
  ++group->handle_total;
  ++group->reference_count;
  // A root group expecting an aborted participant cannot complete.
  for (iree_host_size_t i = 0; i < world->aborted_count; ++i) {
    const iree_hal_local_collective_aborted_t* aborted = &world->aborted[i];
    if (iree_status_is_ok(group->failure) &&
        iree_hal_local_collective_group_is_root(group) &&
        group->count == aborted->count &&
        !group->endpoints[aborted->rank].participant) {
      group->failure = iree_status_clone(aborted->status);
    }
  }
  *out_group = group;
  return iree_ok_status();
}

bool iree_hal_local_collective_group_is_root(
    const iree_hal_local_collective_group_t* group) {
  return group->key_length > 0 && group->key[0] == 'R';
}

static void iree_hal_local_collective_endpoint_settle(
    iree_hal_local_collective_endpoint_t* endpoint) {
  if (endpoint->handle_count == 0 && endpoint->in_flight == 0) {
    endpoint->participant = NULL;
  }
}

void iree_hal_local_collective_endpoint_begin_work(
    iree_hal_local_collective_group_t* group, int32_t rank) {
  ++group->endpoints[rank].in_flight;
}

void iree_hal_local_collective_endpoint_end_work(
    iree_hal_local_collective_group_t* group, int32_t rank) {
  --group->endpoints[rank].in_flight;
  iree_hal_local_collective_endpoint_settle(&group->endpoints[rank]);
}

void iree_hal_local_collective_group_leave(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank) {
  iree_hal_local_collective_endpoint_t* endpoint = &group->endpoints[rank];
  --endpoint->handle_count;
  iree_hal_local_collective_endpoint_settle(endpoint);
  if (--group->handle_total == 0) {
    group->closed = true;
  }
  iree_hal_local_collective_group_release(world, group);
}

void iree_hal_local_collective_group_release(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group) {
  if (--group->reference_count > 0) return;
  iree_hal_local_collective_group_t** link = &world->groups;
  while (*link != group) link = &(*link)->next;
  *link = group->next;
  iree_status_free(group->failure);
  iree_allocator_free(world->host_allocator, group);
}

//===----------------------------------------------------------------------===//
// iree_hal_local_collective_split_t
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_local_collective_split_create(
    iree_hal_local_collective_world_t* world, uint64_t parent_group_id,
    uint64_t ordinal, int32_t count,
    iree_hal_local_collective_split_t** out_split) {
  iree_hal_local_collective_split_t* split = NULL;
  iree_host_size_t total_size = 0;
  iree_host_size_t colors_offset = 0;
  iree_host_size_t keys_offset = 0;
  iree_host_size_t participants_offset = 0;
  iree_host_size_t groups_offset = 0;
  iree_host_size_t ranks_offset = 0;
  iree_host_size_t abandoned_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      iree_sizeof_struct(*split), &total_size,
      IREE_STRUCT_FIELD(count, const void*, &participants_offset),
      IREE_STRUCT_FIELD(count, iree_hal_local_collective_group_t*,
                        &groups_offset),
      IREE_STRUCT_FIELD(count, int32_t, &colors_offset),
      IREE_STRUCT_FIELD(count, int32_t, &keys_offset),
      IREE_STRUCT_FIELD(count, int32_t, &ranks_offset),
      IREE_STRUCT_FIELD(count, bool, &abandoned_offset)));
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(world->host_allocator, total_size, (void**)&split));
  memset(split, 0, total_size);
  uint8_t* base = (uint8_t*)split;
  split->parent_group_id = parent_group_id;
  split->ordinal = ordinal;
  split->count = count;
  split->expected_departures = count;
  split->participants = (const void**)(base + participants_offset);
  split->groups = (iree_hal_local_collective_group_t**)(base + groups_offset);
  split->colors = (int32_t*)(base + colors_offset);
  split->keys = (int32_t*)(base + keys_offset);
  split->ranks = (int32_t*)(base + ranks_offset);
  split->abandoned = (bool*)(base + abandoned_offset);
  split->next = world->splits;
  world->splits = split;
  *out_split = split;
  return iree_ok_status();
}

static void iree_hal_local_collective_split_free(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split) {
  iree_hal_local_collective_split_t** link = &world->splits;
  while (*link != split) link = &(*link)->next;
  *link = split->next;
  iree_status_free(split->status);
  iree_allocator_free(world->host_allocator, split);
}

// Serializes a subgroup identity: a tag, the parent group, split ordinal and
// color.
typedef struct {
  uint8_t tag;
  uint8_t reserved[3];
  int32_t color;
  uint64_t parent_group_id;
  uint64_t ordinal;
} iree_hal_local_collective_split_key_t;

// Forms every subgroup of a split whose ranks have all posted. Members order
// by (key, parent rank).
static iree_status_t iree_hal_local_collective_split_form(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split) {
  iree_status_t status = iree_ok_status();
  for (int32_t leader = 0; leader < split->count && iree_status_is_ok(status);
       ++leader) {
    int32_t color = split->colors[leader];
    if (color < 0) continue;
    // Only the first rank of each color forms its subgroup.
    bool seen = false;
    for (int32_t i = 0; i < leader && !seen; ++i) {
      seen = split->colors[i] == color;
    }
    if (seen) continue;
    int32_t member_count = 0;
    for (int32_t i = 0; i < split->count; ++i) {
      if (split->colors[i] == color) ++member_count;
    }
    iree_hal_local_collective_split_key_t key;
    memset(&key, 0, sizeof(key));
    key.tag = 'S';
    key.color = color;
    key.parent_group_id = split->parent_group_id;
    key.ordinal = split->ordinal;
    for (int32_t member = 0; member < split->count; ++member) {
      if (split->colors[member] != color) continue;
      // Rank among the members of this color by (key, parent rank).
      int32_t subgroup_rank = 0;
      for (int32_t other = 0; other < split->count; ++other) {
        if (split->colors[other] != color || other == member) continue;
        if (split->keys[other] < split->keys[member] ||
            (split->keys[other] == split->keys[member] && other < member)) {
          ++subgroup_rank;
        }
      }
      status = iree_hal_local_collective_group_join(
          world, iree_make_const_byte_span(&key, sizeof(key)), subgroup_rank,
          member_count, split->participants[member], &split->groups[member]);
      if (!iree_status_is_ok(status)) break;
      split->ranks[member] = subgroup_rank;
    }
  }
  if (!iree_status_is_ok(status)) {
    for (int32_t i = 0; i < split->count; ++i) {
      if (split->groups[i]) {
        iree_hal_local_collective_group_leave(world, split->groups[i],
                                              split->ranks[i]);
        split->groups[i] = NULL;
      }
    }
  }
  return status;
}

iree_status_t iree_hal_local_collective_split_post(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank, int32_t color,
    int32_t key, iree_hal_local_collective_split_t** out_split) {
  *out_split = NULL;
  if (!iree_status_is_ok(group->failure)) {
    return iree_status_clone(group->failure);
  }
  uint64_t ordinal = group->endpoints[rank].next_split_ordinal;
  iree_hal_local_collective_split_t* split = world->splits;
  while (split &&
         (split->parent_group_id != group->id || split->ordinal != ordinal)) {
    split = split->next;
  }
  if (!split) {
    IREE_RETURN_IF_ERROR(iree_hal_local_collective_split_create(
        world, group->id, ordinal, group->count, &split));
  }
  // Consumed only once the split exists, so a failed split stays paired.
  ++group->endpoints[rank].next_split_ordinal;
  split->colors[rank] = color;
  split->keys[rank] = key;
  split->participants[rank] = group->endpoints[rank].participant;
  *out_split = split;
  if (++split->arrived == split->count) {
    split->status = iree_hal_local_collective_split_form(world, split);
    split->complete = true;
    iree_notification_post(&world->notification, IREE_ALL_WAITERS);
    iree_hal_local_collective_split_retire_abandoned(world, split);
  }
  return iree_ok_status();
}

// Departs one rank; the last departure frees |split|.
static void iree_hal_local_collective_split_depart(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split) {
  if (++split->departed == split->expected_departures) {
    iree_hal_local_collective_split_free(world, split);
  }
}

iree_status_t iree_hal_local_collective_split_take(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split, int32_t rank,
    iree_hal_local_collective_group_t** out_group, int32_t* out_rank) {
  *out_group = NULL;
  *out_rank = -1;
  iree_status_t status = iree_status_clone(split->status);
  if (iree_status_is_ok(status)) {
    *out_group = split->groups[rank];
    *out_rank = split->ranks[rank];
  }
  iree_hal_local_collective_split_depart(world, split);
  return status;
}

void iree_hal_local_collective_split_abandon(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split, int32_t rank) {
  if (!split->complete) {
    split->abandoned[rank] = true;
    return;
  }
  if (split->groups[rank]) {
    iree_hal_local_collective_group_leave(world, split->groups[rank],
                                          split->ranks[rank]);
    split->groups[rank] = NULL;
  }
  iree_hal_local_collective_split_depart(world, split);
}

void iree_hal_local_collective_split_retire_abandoned(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_split_t* split) {
  for (int32_t rank = 0; rank < split->count; ++rank) {
    if (!split->abandoned[rank]) continue;
    split->abandoned[rank] = false;
    if (split->groups[rank]) {
      iree_hal_local_collective_group_leave(world, split->groups[rank],
                                            split->ranks[rank]);
      split->groups[rank] = NULL;
    }
    // An abort freeing splits while it walks them would break the walk; the
    // world frees a split no rank departs from again.
    ++split->departed;
  }
}

iree_status_t iree_hal_local_collective_split_rendezvous(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank, int32_t color,
    int32_t key, iree_hal_local_collective_group_t** out_group,
    int32_t* out_rank) {
  *out_group = NULL;
  *out_rank = -1;
  iree_hal_local_collective_split_t* split = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_local_collective_split_post(
      world, group, rank, color, key, &split));
  while (!split->complete) {
    iree_wait_token_t token =
        iree_notification_prepare_wait(&world->notification);
    iree_slim_mutex_unlock(&world->mutex);
    iree_notification_commit_wait(&world->notification, token,
                                  IREE_DURATION_ZERO,
                                  IREE_TIME_INFINITE_FUTURE);
    iree_slim_mutex_lock(&world->mutex);
  }
  return iree_hal_local_collective_split_take(world, split, rank, out_group,
                                              out_rank);
}

//===----------------------------------------------------------------------===//
// iree_hal_local_channel_provider_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_local_channel_provider_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  iree_hal_local_collective_world_t* world;
  iree_hal_local_collective_participant_identity_t* participant;
  int32_t rank;
  int32_t count;
} iree_hal_local_channel_provider_t;

static const iree_hal_channel_provider_vtable_t
    iree_hal_local_channel_provider_vtable;

static iree_hal_local_channel_provider_t* iree_hal_local_channel_provider_cast(
    iree_hal_channel_provider_t* base_provider) {
  IREE_HAL_ASSERT_TYPE(base_provider, &iree_hal_local_channel_provider_vtable);
  return (iree_hal_local_channel_provider_t*)base_provider;
}

iree_status_t iree_hal_local_channel_provider_create(
    iree_hal_local_collective_world_t* world, int32_t rank, int32_t count,
    iree_allocator_t host_allocator,
    iree_hal_channel_provider_t** out_provider) {
  IREE_ASSERT_ARGUMENT(world);
  IREE_ASSERT_ARGUMENT(out_provider);
  *out_provider = NULL;
  if (count <= 0 || rank < 0 || rank >= count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "participant rank %d is outside a world of %d",
                            rank, count);
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_local_channel_provider_t* provider = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*provider),
                                (void**)&provider));
  iree_hal_local_collective_participant_identity_t* participant = NULL;
  iree_status_t status = iree_allocator_malloc(
      world->host_allocator, sizeof(*participant), (void**)&participant);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, provider);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  iree_slim_mutex_lock(&world->mutex);
  participant->next = world->participants;
  world->participants = participant;
  iree_slim_mutex_unlock(&world->mutex);
  provider->participant = participant;
  iree_hal_resource_initialize(&iree_hal_local_channel_provider_vtable,
                               &provider->resource);
  provider->host_allocator = host_allocator;
  provider->world = world;
  iree_hal_local_collective_world_retain(world);
  provider->rank = rank;
  provider->count = count;
  *out_provider = (iree_hal_channel_provider_t*)provider;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_local_channel_provider_destroy(
    iree_hal_channel_provider_t* base_provider) {
  iree_hal_local_channel_provider_t* provider =
      iree_hal_local_channel_provider_cast(base_provider);
  iree_allocator_t host_allocator = provider->host_allocator;
  iree_hal_local_collective_world_release(provider->world);
  iree_allocator_free(host_allocator, provider);
}

bool iree_hal_local_channel_provider_isa(
    iree_hal_channel_provider_t* provider) {
  return iree_hal_resource_is(provider,
                              &iree_hal_local_channel_provider_vtable);
}

iree_hal_local_collective_world_t* iree_hal_local_channel_provider_world(
    iree_hal_channel_provider_t* provider) {
  if (!iree_hal_local_channel_provider_isa(provider)) return NULL;
  return iree_hal_local_channel_provider_cast(provider)->world;
}

const void* iree_hal_local_channel_provider_participant(
    iree_hal_channel_provider_t* provider) {
  return iree_hal_local_channel_provider_cast(provider)->participant;
}

static iree_status_t
iree_hal_local_channel_provider_query_default_rank_and_count(
    iree_hal_channel_provider_t* base_provider, int32_t* out_rank,
    int32_t* out_count) {
  iree_hal_local_channel_provider_t* provider =
      iree_hal_local_channel_provider_cast(base_provider);
  *out_rank = provider->rank;
  *out_count = provider->count;
  return iree_ok_status();
}

// The world itself identifies the default group, so every rank sees the same
// empty id.
static iree_status_t iree_hal_local_channel_provider_exchange_default_id(
    iree_hal_channel_provider_t* base_provider, iree_byte_span_t id) {
  memset(id.data, 0, id.data_length);
  return iree_ok_status();
}

static const iree_hal_channel_provider_vtable_t
    iree_hal_local_channel_provider_vtable = {
        .destroy = iree_hal_local_channel_provider_destroy,
        .query_default_rank_and_count =
            iree_hal_local_channel_provider_query_default_rank_and_count,
        .exchange_default_id =
            iree_hal_local_channel_provider_exchange_default_id,
};
