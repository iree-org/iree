// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/collective_channel.h"

#include <string.h>

#include "iree/hal/local/collective_world_internal.h"

typedef struct iree_hal_local_collective_channel_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  iree_hal_local_collective_world_t* world;
  iree_hal_local_collective_group_t* group;
  int32_t rank;
} iree_hal_local_collective_channel_t;

static const iree_hal_channel_vtable_t iree_hal_local_collective_channel_vtable;

static iree_hal_local_collective_channel_t*
iree_hal_local_collective_channel_cast(iree_hal_channel_t* base_channel) {
  IREE_HAL_ASSERT_TYPE(base_channel, &iree_hal_local_collective_channel_vtable);
  return (iree_hal_local_collective_channel_t*)base_channel;
}

static const iree_hal_local_collective_channel_t*
iree_hal_local_collective_channel_const_cast(
    const iree_hal_channel_t* base_channel) {
  IREE_HAL_ASSERT_TYPE(base_channel, &iree_hal_local_collective_channel_vtable);
  return (const iree_hal_local_collective_channel_t*)base_channel;
}

// Wraps a joined endpoint of |group| in a channel; on failure leaves the group.
static iree_status_t iree_hal_local_collective_channel_wrap(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, int32_t rank,
    iree_allocator_t host_allocator, iree_hal_channel_t** out_channel) {
  iree_hal_local_collective_channel_t* channel = NULL;
  iree_status_t status =
      iree_allocator_malloc(host_allocator, sizeof(*channel), (void**)&channel);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&world->mutex);
    iree_hal_local_collective_group_leave(world, group, rank);
    iree_slim_mutex_unlock(&world->mutex);
    return status;
  }
  iree_hal_resource_initialize(&iree_hal_local_collective_channel_vtable,
                               &channel->resource);
  channel->host_allocator = host_allocator;
  channel->world = world;
  iree_hal_local_collective_world_retain(world);
  channel->group = group;
  channel->rank = rank;
  *out_channel = (iree_hal_channel_t*)channel;
  return iree_ok_status();
}

// Serializes the root identity: a tag, then the length-prefixed id and group.
static void iree_hal_local_collective_root_key(iree_hal_channel_params_t params,
                                               uint8_t* key) {
  key[0] = 'R';
  uint64_t id_length = params.id.data_length;
  uint64_t group_length = params.group.size;
  uint8_t* cursor = key + 1;
  memcpy(cursor, &id_length, sizeof(id_length));
  cursor += sizeof(id_length);
  if (id_length) memcpy(cursor, params.id.data, id_length);
  cursor += id_length;
  memcpy(cursor, &group_length, sizeof(group_length));
  cursor += sizeof(group_length);
  if (group_length) memcpy(cursor, params.group.data, group_length);
}

iree_status_t iree_hal_local_collective_channel_create(
    iree_hal_local_collective_world_t* world, iree_hal_channel_params_t params,
    const void* participant, iree_allocator_t host_allocator,
    iree_hal_channel_t** out_channel) {
  IREE_ASSERT_ARGUMENT(world);
  IREE_ASSERT_ARGUMENT(out_channel);
  *out_channel = NULL;
  if (params.count <= 0 || params.rank < 0 || params.rank >= params.count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "channel rank %d is outside a group of %d",
                            params.rank, params.count);
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_host_size_t key_length =
      1 + 2 * sizeof(uint64_t) + params.id.data_length + params.group.size;
  uint8_t* key = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, key_length, (void**)&key));
  iree_hal_local_collective_root_key(params, key);
  iree_hal_local_collective_group_t* group = NULL;
  iree_slim_mutex_lock(&world->mutex);
  iree_status_t status = iree_hal_local_collective_group_join(
      world, iree_make_const_byte_span(key, key_length), params.rank,
      params.count, participant, &group);
  iree_slim_mutex_unlock(&world->mutex);
  iree_allocator_free(host_allocator, key);
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_collective_channel_wrap(
        world, group, params.rank, host_allocator, out_channel);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_local_collective_channel_create_from_provider(
    iree_hal_channel_provider_t* provider, iree_hal_channel_params_t params,
    iree_allocator_t host_allocator, iree_hal_channel_t** out_channel) {
  *out_channel = NULL;
  iree_hal_local_collective_world_t* world =
      provider ? iree_hal_local_channel_provider_world(provider) : NULL;
  if (!world) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "collectives not implemented without an "
                            "in-process channel provider");
  }
  if (params.rank == IREE_HAL_CHANNEL_RANK_DEFAULT ||
      params.count == IREE_HAL_CHANNEL_COUNT_DEFAULT) {
    int32_t rank = 0;
    int32_t count = 0;
    IREE_RETURN_IF_ERROR(iree_hal_channel_provider_query_default_rank_and_count(
        provider, &rank, &count));
    if (params.rank == IREE_HAL_CHANNEL_RANK_DEFAULT) params.rank = rank;
    if (params.count == IREE_HAL_CHANNEL_COUNT_DEFAULT) params.count = count;
  }
  return iree_hal_local_collective_channel_create(
      world, params, iree_hal_local_channel_provider_participant(provider),
      host_allocator, out_channel);
}

bool iree_hal_local_collective_channel_isa(iree_hal_channel_t* channel) {
  return iree_hal_resource_is(channel,
                              &iree_hal_local_collective_channel_vtable);
}

void iree_hal_local_collective_channel_endpoint(
    iree_hal_channel_t* base_channel,
    iree_hal_local_collective_world_t** out_world,
    iree_hal_local_collective_group_t** out_group, int32_t* out_rank) {
  iree_hal_local_collective_channel_t* channel =
      iree_hal_local_collective_channel_cast(base_channel);
  *out_world = channel->world;
  *out_group = channel->group;
  *out_rank = channel->rank;
}

uint64_t iree_hal_local_collective_channel_group_id(
    iree_hal_channel_t* base_channel) {
  return iree_hal_local_collective_channel_cast(base_channel)->group->id;
}

static void iree_hal_local_collective_channel_destroy(
    iree_hal_channel_t* base_channel) {
  iree_hal_local_collective_channel_t* channel =
      iree_hal_local_collective_channel_cast(base_channel);
  iree_hal_local_collective_world_t* world = channel->world;
  iree_slim_mutex_lock(&world->mutex);
  iree_hal_local_collective_group_leave(world, channel->group, channel->rank);
  iree_slim_mutex_unlock(&world->mutex);
  iree_allocator_free(channel->host_allocator, channel);
  iree_hal_local_collective_world_release(world);
}

static iree_status_t iree_hal_local_collective_channel_split(
    iree_hal_channel_t* base_channel, int32_t color, int32_t key,
    iree_hal_channel_flags_t flags, iree_hal_channel_t** out_split_channel) {
  iree_hal_local_collective_channel_t* channel =
      iree_hal_local_collective_channel_cast(base_channel);
  *out_split_channel = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_local_collective_world_t* world = channel->world;
  iree_hal_local_collective_group_t* group = NULL;
  int32_t rank = -1;
  iree_slim_mutex_lock(&world->mutex);
  iree_status_t status = iree_hal_local_collective_split_rendezvous(
      world, channel->group, channel->rank, color, key, &group, &rank);
  iree_slim_mutex_unlock(&world->mutex);
  if (iree_status_is_ok(status) && group) {
    status = iree_hal_local_collective_channel_wrap(
        world, group, rank, channel->host_allocator, out_split_channel);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// iree_hal_local_collective_split_request_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_local_collective_split_request_t {
  iree_hal_channel_split_request_t base;
  iree_allocator_t host_allocator;
  iree_hal_local_collective_world_t* world;
  // Keeps the parent group open for ranks that join it after this one yields.
  iree_hal_channel_t* parent;
  // The split the request posted to; NULL once its result is taken.
  iree_hal_local_collective_split_t* split;
  // The rank in the parent group.
  int32_t rank;
} iree_hal_local_collective_split_request_t;

static const iree_hal_channel_split_request_vtable_t
    iree_hal_local_collective_split_request_vtable;

// Returns whether the request's split is complete. Requires the world mutex.
static bool iree_hal_local_collective_split_request_is_complete(
    iree_hal_local_collective_split_request_t* request) {
  return !request->split || request->split->complete;
}

// Waits up to |timeout| for the split, then reports its result to |callback|
// or returns it. Runs |callback| only with a final result.
static iree_status_t iree_hal_local_collective_split_request_resolve(
    iree_wait_source_t wait_source, iree_timeout_t timeout,
    iree_wait_source_resolve_callback_t callback, void* user_data) {
  iree_hal_local_collective_split_request_t* request =
      (iree_hal_local_collective_split_request_t*)wait_source.self;
  iree_hal_local_collective_world_t* world = request->world;
  iree_time_t deadline_ns =
      callback ? IREE_TIME_INFINITE_PAST : iree_timeout_as_deadline_ns(timeout);
  iree_slim_mutex_lock(&world->mutex);
  while (!iree_hal_local_collective_split_request_is_complete(request) &&
         iree_time_now() < deadline_ns) {
    iree_wait_token_t token =
        iree_notification_prepare_wait(&world->notification);
    iree_slim_mutex_unlock(&world->mutex);
    iree_notification_commit_wait(&world->notification, token,
                                  IREE_DURATION_ZERO, deadline_ns);
    iree_slim_mutex_lock(&world->mutex);
  }
  iree_status_t status = iree_ok_status();
  if (!iree_hal_local_collective_split_request_is_complete(request)) {
    status = iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED);
  } else if (request->split) {
    status = iree_status_clone(request->split->status);
  }
  iree_slim_mutex_unlock(&world->mutex);
  if (!callback) return status;
  if (iree_status_is_deadline_exceeded(status)) {
    // The split completes on another rank's call; nothing would run the
    // callback later.
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "split requests resolve synchronously");
  }
  callback(user_data, status);
  return iree_ok_status();
}

static iree_wait_source_t iree_hal_local_collective_split_request_await(
    iree_hal_channel_split_request_t* base_request) {
  iree_wait_source_t wait_source = {
      .self = base_request,
      .data = 0,
      .resolve = iree_hal_local_collective_split_request_resolve,
  };
  return wait_source;
}

static iree_status_t iree_hal_local_collective_split_request_end(
    iree_hal_channel_split_request_t* base_request,
    iree_hal_channel_t** out_split_channel) {
  iree_hal_local_collective_split_request_t* request =
      (iree_hal_local_collective_split_request_t*)base_request;
  iree_hal_local_collective_world_t* world = request->world;
  iree_hal_local_collective_group_t* group = NULL;
  int32_t rank = -1;
  iree_slim_mutex_lock(&world->mutex);
  iree_status_t status = iree_ok_status();
  if (!request->split) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "split request result already taken");
  } else if (!request->split->complete) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "split request has not completed");
  } else {
    status = iree_hal_local_collective_split_take(world, request->split,
                                                  request->rank, &group, &rank);
    request->split = NULL;
  }
  iree_slim_mutex_unlock(&world->mutex);
  if (iree_status_is_ok(status) && group) {
    status = iree_hal_local_collective_channel_wrap(
        world, group, rank, request->host_allocator, out_split_channel);
  }
  return status;
}

static void iree_hal_local_collective_split_request_destroy(
    iree_hal_channel_split_request_t* base_request) {
  iree_hal_local_collective_split_request_t* request =
      (iree_hal_local_collective_split_request_t*)base_request;
  iree_hal_local_collective_world_t* world = request->world;
  if (request->split) {
    iree_slim_mutex_lock(&world->mutex);
    iree_hal_local_collective_split_abandon(world, request->split,
                                            request->rank);
    iree_slim_mutex_unlock(&world->mutex);
  }
  iree_hal_channel_release(request->parent);
  iree_allocator_t host_allocator = request->host_allocator;
  iree_allocator_free(host_allocator, request);
  iree_hal_local_collective_world_release(world);
}

static const iree_hal_channel_split_request_vtable_t
    iree_hal_local_collective_split_request_vtable = {
        .destroy = iree_hal_local_collective_split_request_destroy,
        .await = iree_hal_local_collective_split_request_await,
        .end = iree_hal_local_collective_split_request_end,
};

static iree_status_t iree_hal_local_collective_channel_split_begin(
    iree_hal_channel_t* base_channel, int32_t color, int32_t key,
    iree_hal_channel_flags_t flags, iree_allocator_t host_allocator,
    iree_hal_channel_split_request_t** out_request) {
  iree_hal_local_collective_channel_t* channel =
      iree_hal_local_collective_channel_cast(base_channel);
  *out_request = NULL;
  iree_hal_local_collective_split_request_t* request = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*request),
                                             (void**)&request));
  memset(request, 0, sizeof(*request));
  request->base.vtable = &iree_hal_local_collective_split_request_vtable;
  request->host_allocator = host_allocator;
  request->world = channel->world;
  request->rank = channel->rank;
  iree_hal_local_collective_world_t* world = channel->world;
  iree_slim_mutex_lock(&world->mutex);
  iree_status_t status = iree_hal_local_collective_split_post(
      world, channel->group, channel->rank, color, key, &request->split);
  iree_slim_mutex_unlock(&world->mutex);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, request);
    return status;
  }
  iree_hal_local_collective_world_retain(world);
  request->parent = base_channel;
  iree_hal_channel_retain(base_channel);
  *out_request = &request->base;
  return iree_ok_status();
}

static void iree_hal_local_collective_channel_query_rank_and_count(
    const iree_hal_channel_t* base_channel, int32_t* out_rank,
    int32_t* out_count) {
  const iree_hal_local_collective_channel_t* channel =
      iree_hal_local_collective_channel_const_cast(base_channel);
  *out_rank = channel->rank;
  *out_count = channel->group->count;
}

static const iree_hal_channel_vtable_t
    iree_hal_local_collective_channel_vtable = {
        .destroy = iree_hal_local_collective_channel_destroy,
        .split = iree_hal_local_collective_channel_split,
        .query_rank_and_count =
            iree_hal_local_collective_channel_query_rank_and_count,
        .split_begin = iree_hal_local_collective_channel_split_begin,
};
