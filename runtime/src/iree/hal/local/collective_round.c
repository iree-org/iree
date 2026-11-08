// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/collective_round.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/hal/local/collective_channel.h"
#include "iree/hal/local/collective_world_internal.h"

// Largest span copied or reduced in one step of payload work.
#define IREE_HAL_LOCAL_COLLECTIVE_MAX_CHUNK_SIZE ((iree_host_size_t)64 * 1024)

typedef enum iree_hal_local_collective_stage_e {
  // Copying every participant's send span into the snapshot.
  IREE_HAL_LOCAL_COLLECTIVE_STAGE_SNAPSHOT = 0,
  // Writing receive spans from the snapshot.
  IREE_HAL_LOCAL_COLLECTIVE_STAGE_OUTPUT,
  IREE_HAL_LOCAL_COLLECTIVE_STAGE_DONE,
} iree_hal_local_collective_stage_t;

struct iree_hal_local_collective_round_t {
  iree_hal_local_collective_round_t* next;
  // Retained (as a non-handle reference) until the round retires.
  iree_hal_local_collective_group_t* group;
  int32_t count;
  uint64_t ordinal;
  bool has_metadata;
  iree_hal_collective_op_t op;
  uint32_t param;
  uint64_t element_count;
  int32_t arrived;
  // First failure of the round, owned by the round.
  iree_status_t failure;
  // Indexed by group rank; each holds a reference.
  iree_hal_local_collective_request_t** requests;

  // Payload state, touched only by the owner once every rank arrived.
  iree_hal_local_collective_stage_t stage;
  iree_host_size_t cursor;
  uint8_t* snapshot;
  // Byte offset of each rank's send span in |snapshot|, plus the total.
  iree_host_size_t* snapshot_offsets;
  // Byte offset of each rank's receive span in the output order, plus the
  // total.
  iree_host_size_t* output_offsets;
  const uint8_t** reduce_sources;
};

typedef enum iree_hal_local_collective_work_kind_e {
  // Copies the sender's span into its message, then publishes the message.
  IREE_HAL_LOCAL_COLLECTIVE_WORK_SNAPSHOT = 0,
  // Copies a matched message into the receiver's span.
  IREE_HAL_LOCAL_COLLECTIVE_WORK_DELIVERY,
  // Zero-fills the receiver's span for a SEND_RECV without a source.
  IREE_HAL_LOCAL_COLLECTIVE_WORK_ZERO_FILL,
} iree_hal_local_collective_work_kind_t;

// Point-to-point payload work owned by the request that runs it.
typedef struct iree_hal_local_collective_work_t {
  struct iree_hal_local_collective_work_t* next;
  iree_hal_local_collective_work_kind_t kind;
  iree_hal_local_collective_message_t* message;
  // Request whose receive span the work writes, retained.
  iree_hal_local_collective_request_t* receiver;
  iree_host_size_t cursor;
} iree_hal_local_collective_work_t;

// A send's payload snapshot, matched to a receive by (source, target,
// ordinal).
struct iree_hal_local_collective_message_t {
  iree_hal_local_collective_message_t* next;
  iree_hal_local_collective_group_t* group;
  int32_t source;
  int32_t target;
  uint64_t ordinal;
  iree_hal_collective_element_type_t element_type;
  uint64_t element_count;
  iree_host_size_t length;
  uint8_t* data;
};

struct iree_hal_local_collective_request_t {
  iree_atomic_ref_count_t ref_count;
  iree_hal_local_collective_world_t* world;
  iree_hal_local_collective_round_t* round;
  int32_t rank;
  iree_byte_span_t send;
  iree_byte_span_t recv;
  iree_hal_local_collective_ready_fn_t ready;
  void* user_data;
  bool owner;

  // Point-to-point state; the group is retained until the last part ends.
  iree_hal_local_collective_group_t* group;
  // Parts (send and receive) still outstanding; guarded by the world mutex.
  int32_t parts;
  // First failure of any part; guarded by the world mutex.
  iree_status_t part_status;
  // Receive matching while pending in the group.
  iree_hal_local_collective_request_t* next_pending;
  int32_t recv_source;
  uint64_t recv_ordinal;
  iree_hal_collective_element_type_t element_type;
  uint64_t element_count;
  // Owned payload work, run in order by iree_hal_local_collective_execute.
  iree_hal_local_collective_work_t* work_head;
  iree_hal_local_collective_work_t* work_tail;
};

//===----------------------------------------------------------------------===//
// Operation shapes
//===----------------------------------------------------------------------===//

static bool iree_hal_local_collective_is_reduction(
    iree_hal_collective_kind_t kind) {
  return kind == IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE ||
         kind == IREE_HAL_COLLECTIVE_KIND_REDUCE ||
         kind == IREE_HAL_COLLECTIVE_KIND_REDUCE_SCATTER;
}

// Checks the parts of |op| every participant shares.
static iree_status_t iree_hal_local_collective_validate(
    iree_hal_collective_op_t op, uint32_t param, uint64_t element_count,
    int32_t count) {
  switch (op.kind) {
    case IREE_HAL_COLLECTIVE_KIND_ALL_GATHER:
    case IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE:
    case IREE_HAL_COLLECTIVE_KIND_ALL_TO_ALL:
    case IREE_HAL_COLLECTIVE_KIND_BROADCAST:
    case IREE_HAL_COLLECTIVE_KIND_REDUCE:
    case IREE_HAL_COLLECTIVE_KIND_REDUCE_SCATTER:
      break;
    default:
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "collective kind %u is not a group collective",
                              op.kind);
  }
  if (op.element_type > IREE_HAL_COLLECTIVE_ELEMENT_TYPE_MAX_VALUE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective element type %u is unknown",
                            op.element_type);
  }
  if (iree_hal_local_collective_is_reduction(op.kind) &&
      (op.reduction == IREE_HAL_COLLECTIVE_REDUCTION_NONE ||
       op.reduction > IREE_HAL_COLLECTIVE_REDUCTION_MAX_VALUE)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective reduction %u is unknown", op.reduction);
  }
  if ((op.kind == IREE_HAL_COLLECTIVE_KIND_BROADCAST ||
       op.kind == IREE_HAL_COLLECTIVE_KIND_REDUCE) &&
      param >= (uint32_t)count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective root %u is outside a group of %d",
                            param, count);
  }
  if (op.kind == IREE_HAL_COLLECTIVE_KIND_ALL_TO_ALL &&
      element_count % (uint64_t)count != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "all-to-all of %" PRIu64
                            " elements does not split over %d ranks",
                            element_count, count);
  }
  return iree_ok_status();
}

// Returns the bytes |rank| sends and receives in a validated round.
static iree_status_t iree_hal_local_collective_byte_sizes(
    iree_hal_collective_op_t op, uint32_t param, uint64_t element_count,
    int32_t count, int32_t rank, iree_host_size_t* out_send_size,
    iree_host_size_t* out_recv_size) {
  iree_host_size_t element_size =
      (iree_host_size_t)iree_hal_collective_element_byte_count(op.element_type);
  iree_host_size_t bytes = 0;
  iree_host_size_t group_bytes = 0;
  if (element_count > IREE_HOST_SIZE_MAX ||
      !iree_host_size_checked_mul((iree_host_size_t)element_count, element_size,
                                  &bytes) ||
      !iree_host_size_checked_mul(bytes, (iree_host_size_t)count,
                                  &group_bytes)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "collective of %" PRIu64 " elements overflows",
                            element_count);
  }
  bool is_root = (uint32_t)rank == param;
  switch (op.kind) {
    case IREE_HAL_COLLECTIVE_KIND_ALL_GATHER:
      *out_send_size = bytes;
      *out_recv_size = group_bytes;
      break;
    case IREE_HAL_COLLECTIVE_KIND_BROADCAST:
      *out_send_size = is_root ? bytes : 0;
      *out_recv_size = is_root ? 0 : bytes;
      break;
    case IREE_HAL_COLLECTIVE_KIND_REDUCE:
      *out_send_size = bytes;
      *out_recv_size = is_root ? bytes : 0;
      break;
    case IREE_HAL_COLLECTIVE_KIND_REDUCE_SCATTER:
      *out_send_size = group_bytes;
      *out_recv_size = bytes;
      break;
    default:
      *out_send_size = bytes;
      *out_recv_size = bytes;
      break;
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Reductions
//===----------------------------------------------------------------------===//

// Integer reductions wrap; the average truncates toward zero.
#define IREE_HAL_LOCAL_REDUCE_INT(T, U)                                 \
  for (iree_host_size_t i = 0; i < element_count; ++i) {                \
    T acc;                                                              \
    memcpy(&acc, sources[0] + i * sizeof(T), sizeof(T));                \
    for (int32_t r = 1; r < count; ++r) {                               \
      T value;                                                          \
      memcpy(&value, sources[r] + i * sizeof(T), sizeof(T));            \
      switch (reduction) {                                              \
        case IREE_HAL_COLLECTIVE_REDUCTION_PRODUCT:                     \
          acc = (T)(U)((uint64_t)(U)acc * (uint64_t)(U)value);          \
          break;                                                        \
        case IREE_HAL_COLLECTIVE_REDUCTION_MINIMUM:                     \
          acc = value < acc ? value : acc;                              \
          break;                                                        \
        case IREE_HAL_COLLECTIVE_REDUCTION_MAXIMUM:                     \
          acc = value > acc ? value : acc;                              \
          break;                                                        \
        default:                                                        \
          acc = (T)(U)((uint64_t)(U)acc + (uint64_t)(U)value);          \
          break;                                                        \
      }                                                                 \
    }                                                                   \
    if (reduction == IREE_HAL_COLLECTIVE_REDUCTION_AVERAGE) {           \
      acc = ((T) - 1 < (T)0) ? (T)((int64_t)acc / (int64_t)count)       \
                             : (T)((uint64_t)(U)acc / (uint64_t)count); \
    }                                                                   \
    memcpy(target + i * sizeof(T), &acc, sizeof(T));                    \
  }

// Floats accumulate in group-rank order, narrow floats in f32; a NaN on any
// rank propagates through MINIMUM and MAXIMUM.
#define IREE_HAL_LOCAL_REDUCE_FLOAT(STORAGE, ACC, LOAD, STORE)          \
  for (iree_host_size_t i = 0; i < element_count; ++i) {                \
    STORAGE bits;                                                       \
    memcpy(&bits, sources[0] + i * sizeof(STORAGE), sizeof(STORAGE));   \
    ACC acc = LOAD(bits);                                               \
    for (int32_t r = 1; r < count; ++r) {                               \
      memcpy(&bits, sources[r] + i * sizeof(STORAGE), sizeof(STORAGE)); \
      ACC value = LOAD(bits);                                           \
      switch (reduction) {                                              \
        case IREE_HAL_COLLECTIVE_REDUCTION_PRODUCT:                     \
          acc *= value;                                                 \
          break;                                                        \
        case IREE_HAL_COLLECTIVE_REDUCTION_MINIMUM:                     \
          acc = (value != value || value < acc) ? value : acc;          \
          break;                                                        \
        case IREE_HAL_COLLECTIVE_REDUCTION_MAXIMUM:                     \
          acc = (value != value || value > acc) ? value : acc;          \
          break;                                                        \
        default:                                                        \
          acc += value;                                                 \
          break;                                                        \
      }                                                                 \
    }                                                                   \
    if (reduction == IREE_HAL_COLLECTIVE_REDUCTION_AVERAGE) {           \
      acc /= (ACC)count;                                                \
    }                                                                   \
    bits = STORE(acc);                                                  \
    memcpy(target + i * sizeof(STORAGE), &bits, sizeof(STORAGE));       \
  }

#define IREE_HAL_LOCAL_IDENTITY(x) (x)

static void iree_hal_local_collective_reduce(
    iree_hal_collective_element_type_t element_type,
    iree_hal_collective_reduction_t reduction, int32_t count,
    const uint8_t** sources, iree_host_size_t element_count, uint8_t* target) {
  switch (element_type) {
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_8:
      IREE_HAL_LOCAL_REDUCE_INT(int8_t, uint8_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_UINT_8:
      IREE_HAL_LOCAL_REDUCE_INT(uint8_t, uint8_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_16:
      IREE_HAL_LOCAL_REDUCE_INT(int16_t, uint16_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_UINT_16:
      IREE_HAL_LOCAL_REDUCE_INT(uint16_t, uint16_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32:
      IREE_HAL_LOCAL_REDUCE_INT(int32_t, uint32_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_UINT_32:
      IREE_HAL_LOCAL_REDUCE_INT(uint32_t, uint32_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_64:
      IREE_HAL_LOCAL_REDUCE_INT(int64_t, uint64_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_UINT_64:
      IREE_HAL_LOCAL_REDUCE_INT(uint64_t, uint64_t);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_FLOAT_16:
      IREE_HAL_LOCAL_REDUCE_FLOAT(uint16_t, float, iree_math_f16_to_f32,
                                  iree_math_f32_to_f16);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_BFLOAT_16:
      IREE_HAL_LOCAL_REDUCE_FLOAT(uint16_t, float, iree_math_bf16_to_f32,
                                  iree_math_f32_to_bf16);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_FLOAT_32:
      IREE_HAL_LOCAL_REDUCE_FLOAT(float, float, IREE_HAL_LOCAL_IDENTITY,
                                  IREE_HAL_LOCAL_IDENTITY);
      break;
    case IREE_HAL_COLLECTIVE_ELEMENT_TYPE_FLOAT_64:
      IREE_HAL_LOCAL_REDUCE_FLOAT(double, double, IREE_HAL_LOCAL_IDENTITY,
                                  IREE_HAL_LOCAL_IDENTITY);
      break;
    default:
      break;
  }
}

//===----------------------------------------------------------------------===//
// Requests and rounds
//===----------------------------------------------------------------------===//

static void iree_hal_local_collective_request_free(
    iree_hal_local_collective_request_t* request) {
  iree_hal_local_collective_world_t* world = request->world;
  iree_allocator_free(world->host_allocator, request);
  iree_hal_local_collective_world_release(world);
}

void iree_hal_local_collective_request_release(
    iree_hal_local_collective_request_t* request) {
  if (request && iree_atomic_ref_count_dec(&request->ref_count) == 1) {
    iree_hal_local_collective_request_free(request);
  }
}

bool iree_hal_local_collective_request_is_owner(
    iree_hal_local_collective_request_t* request) {
  return request->owner || request->work_head != NULL;
}

// Records |status| as the round's failure unless one is already recorded.
static void iree_hal_local_collective_round_fail(
    iree_hal_local_collective_round_t* round, iree_status_t status) {
  if (iree_status_is_ok(round->failure)) {
    round->failure = status;
  } else {
    iree_status_free(status);
  }
}

static iree_status_t iree_hal_local_collective_round_create(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, uint64_t ordinal,
    iree_hal_local_collective_round_t** out_round) {
  iree_hal_local_collective_round_t* round = NULL;
  int32_t count = group->count;
  iree_host_size_t total_size = 0;
  iree_host_size_t requests_offset = 0;
  iree_host_size_t sources_offset = 0;
  iree_host_size_t snapshot_offsets_offset = 0;
  iree_host_size_t output_offsets_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      iree_sizeof_struct(*round), &total_size,
      IREE_STRUCT_FIELD(count, iree_hal_local_collective_request_t*,
                        &requests_offset),
      IREE_STRUCT_FIELD(count, const uint8_t*, &sources_offset),
      IREE_STRUCT_FIELD(count + 1, iree_host_size_t, &snapshot_offsets_offset),
      IREE_STRUCT_FIELD(count + 1, iree_host_size_t, &output_offsets_offset)));
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(world->host_allocator, total_size, (void**)&round));
  memset(round, 0, total_size);
  uint8_t* base = (uint8_t*)round;
  round->group = group;
  ++group->reference_count;
  round->count = count;
  round->ordinal = ordinal;
  round->requests =
      (iree_hal_local_collective_request_t**)(base + requests_offset);
  round->reduce_sources = (const uint8_t**)(base + sources_offset);
  round->snapshot_offsets = (iree_host_size_t*)(base + snapshot_offsets_offset);
  round->output_offsets = (iree_host_size_t*)(base + output_offsets_offset);
  round->next = group->rounds;
  group->rounds = round;
  *out_round = round;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Point-to-point
//===----------------------------------------------------------------------===//

static bool iree_hal_local_collective_is_point_to_point(
    iree_hal_collective_kind_t kind) {
  return kind == IREE_HAL_COLLECTIVE_KIND_SEND ||
         kind == IREE_HAL_COLLECTIVE_KIND_RECV ||
         kind == IREE_HAL_COLLECTIVE_KIND_SEND_RECV;
}

static void iree_hal_local_collective_work_push(
    iree_hal_local_collective_request_t* owner,
    iree_hal_local_collective_work_t* work) {
  work->next = NULL;
  if (owner->work_tail) {
    owner->work_tail->next = work;
  } else {
    owner->work_head = work;
  }
  owner->work_tail = work;
}

static iree_hal_local_collective_work_t* iree_hal_local_collective_work_pop(
    iree_hal_local_collective_request_t* owner) {
  iree_hal_local_collective_work_t* work = owner->work_head;
  owner->work_head = work->next;
  if (!owner->work_head) owner->work_tail = NULL;
  return work;
}

// Ends one part of a point-to-point request; the last part releases its group
// and runs its callback.
static void iree_hal_local_collective_complete_part(
    iree_hal_local_collective_request_t* request, iree_status_t status) {
  iree_hal_local_collective_world_t* world = request->world;
  iree_slim_mutex_lock(&world->mutex);
  if (iree_status_is_ok(request->part_status)) {
    request->part_status = status;
  } else {
    iree_status_free(status);
  }
  bool done = --request->parts == 0;
  if (done) {
    iree_hal_local_collective_endpoint_end_work(request->group, request->rank);
    iree_hal_local_collective_group_release(world, request->group);
    request->group = NULL;
  }
  iree_slim_mutex_unlock(&world->mutex);
  if (done) {
    iree_status_t final_status = request->part_status;
    request->part_status = iree_ok_status();
    request->ready(request->user_data, final_status);
    // The reference taken at post for the parts.
    iree_hal_local_collective_request_release(request);
  }
}

// Returns a copy of the failure of |group|, or OK.
static iree_status_t iree_hal_local_collective_group_failure(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group) {
  iree_slim_mutex_lock(&world->mutex);
  iree_status_t status = iree_status_clone(group->failure);
  iree_slim_mutex_unlock(&world->mutex);
  return status;
}

// Frees a message and its group reference.
static void iree_hal_local_collective_message_free(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_message_t* message) {
  iree_slim_mutex_lock(&world->mutex);
  iree_hal_local_collective_group_release(world, message->group);
  iree_slim_mutex_unlock(&world->mutex);
  iree_allocator_free(world->host_allocator, message);
}

static iree_status_t iree_hal_local_collective_work_create(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_work_kind_t kind,
    iree_hal_local_collective_message_t* message,
    iree_hal_local_collective_request_t* receiver,
    iree_hal_local_collective_work_t** out_work) {
  iree_hal_local_collective_work_t* work = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(world->host_allocator,
                                             sizeof(*work), (void**)&work));
  memset(work, 0, sizeof(*work));
  work->kind = kind;
  work->message = message;
  work->receiver = receiver;
  *out_work = work;
  return iree_ok_status();
}

// Decodes the peers of a point-to-point op; -1 means none.
static void iree_hal_local_collective_peers(iree_hal_collective_op_t op,
                                            uint32_t param, int32_t* out_target,
                                            int32_t* out_source) {
  switch (op.kind) {
    case IREE_HAL_COLLECTIVE_KIND_SEND:
      *out_target = (int32_t)param;
      *out_source = -1;
      break;
    case IREE_HAL_COLLECTIVE_KIND_RECV:
      *out_target = -1;
      *out_source = (int32_t)param;
      break;
    default:
      // The low 16 bits hold the target and the high 16 bits the source, both
      // signed.
      *out_target = (int16_t)(param & 0xFFFFu);
      *out_source = (int16_t)(param >> 16);
      break;
  }
}

static iree_status_t iree_hal_local_collective_post_point_to_point(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group,
    iree_hal_local_collective_request_t* request, iree_hal_collective_op_t op,
    uint32_t param, uint64_t element_count) {
  int32_t count = group->count;
  int32_t rank = request->rank;
  int32_t target = -1;
  int32_t source = -1;
  iree_hal_local_collective_peers(op, param, &target, &source);
  bool zero_fill = op.kind == IREE_HAL_COLLECTIVE_KIND_SEND_RECV && source < 0;
  if (op.element_type > IREE_HAL_COLLECTIVE_ELEMENT_TYPE_MAX_VALUE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "collective element type %u is unknown",
                            op.element_type);
  }
  if (target >= count || source >= count ||
      (op.kind != IREE_HAL_COLLECTIVE_KIND_SEND_RECV &&
       (target < -1 || source < -1 || (target < 0 && source < 0)))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "point-to-point peers %d -> %d are outside a group "
                            "of %d",
                            source, target, count);
  }
  iree_host_size_t bytes = 0;
  if (element_count > IREE_HOST_SIZE_MAX ||
      !iree_host_size_checked_mul(
          (iree_host_size_t)element_count,
          (iree_host_size_t)iree_hal_collective_element_byte_count(
              op.element_type),
          &bytes)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "collective of %" PRIu64 " elements overflows",
                            element_count);
  }
  if ((target >= 0 && request->send.data_length < bytes) ||
      ((source >= 0 || zero_fill) && request->recv.data_length < bytes)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "rank %d provided %" PRIhsz " send and %" PRIhsz
                            " receive bytes but the transfer needs %" PRIhsz,
                            rank, request->send.data_length,
                            request->recv.data_length, bytes);
  }
  request->element_type = op.element_type;
  request->element_count = element_count;
  request->send.data_length = target >= 0 ? bytes : 0;
  request->recv.data_length = (source >= 0 || zero_fill) ? bytes : 0;

  // Allocate everything up front so matching under the lock cannot fail.
  iree_hal_local_collective_message_t* message = NULL;
  iree_hal_local_collective_work_t* send_work = NULL;
  iree_hal_local_collective_work_t* recv_work = NULL;
  iree_status_t status = iree_ok_status();
  if (target >= 0) {
    status = iree_allocator_malloc(world->host_allocator,
                                   sizeof(*message) + bytes, (void**)&message);
    if (iree_status_is_ok(status)) {
      memset(message, 0, sizeof(*message));
      message->source = rank;
      message->target = target;
      message->element_type = op.element_type;
      message->element_count = element_count;
      message->length = bytes;
      message->data = (uint8_t*)(message + 1);
      status = iree_hal_local_collective_work_create(
          world, IREE_HAL_LOCAL_COLLECTIVE_WORK_SNAPSHOT, message, NULL,
          &send_work);
    }
  }
  if (iree_status_is_ok(status) && (source >= 0 || zero_fill)) {
    status = iree_hal_local_collective_work_create(
        world,
        zero_fill ? IREE_HAL_LOCAL_COLLECTIVE_WORK_ZERO_FILL
                  : IREE_HAL_LOCAL_COLLECTIVE_WORK_DELIVERY,
        NULL, request, &recv_work);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(world->host_allocator, send_work);
    iree_allocator_free(world->host_allocator, message);
    return status;
  }

  iree_slim_mutex_lock(&world->mutex);
  if (!iree_status_is_ok(group->failure)) {
    iree_status_t failure = iree_status_clone(group->failure);
    iree_slim_mutex_unlock(&world->mutex);
    iree_allocator_free(world->host_allocator, recv_work);
    iree_allocator_free(world->host_allocator, send_work);
    iree_allocator_free(world->host_allocator, message);
    request->ready(request->user_data, failure);
    // The reference taken at post for the parts.
    iree_hal_local_collective_request_release(request);
    return iree_ok_status();
  }
  request->group = group;
  ++group->reference_count;
  iree_hal_local_collective_endpoint_begin_work(group, rank);
  request->parts = (send_work ? 1 : 0) + (recv_work ? 1 : 0);
  if (send_work) {
    message->ordinal = group->send_ordinals[rank * count + target]++;
    iree_hal_local_collective_work_push(request, send_work);
  }
  if (recv_work) {
    // The work holds a reference to its receiver.
    iree_atomic_ref_count_inc(&request->ref_count);
    if (zero_fill) {
      iree_hal_local_collective_work_push(request, recv_work);
    } else {
      request->recv_source = source;
      request->recv_ordinal = group->recv_ordinals[source * count + rank]++;
      iree_hal_local_collective_message_t** link = &group->messages;
      while (*link && !((*link)->source == source && (*link)->target == rank &&
                        (*link)->ordinal == request->recv_ordinal)) {
        link = &(*link)->next;
      }
      if (*link) {
        recv_work->message = *link;
        *link = (*link)->next;
        iree_hal_local_collective_work_push(request, recv_work);
      } else {
        // The matching send delivers; it takes this work when it publishes.
        iree_allocator_free(world->host_allocator, recv_work);
        request->next_pending = group->pending_recvs;
        group->pending_recvs = request;
      }
    }
  }
  iree_slim_mutex_unlock(&world->mutex);
  return iree_ok_status();
}

// Publishes a snapshotted message: hands it to a pending receive as delivery
// work of |owner|, or queues it for a later receive.
static iree_status_t iree_hal_local_collective_publish(
    iree_hal_local_collective_request_t* owner,
    iree_hal_local_collective_message_t* message) {
  iree_hal_local_collective_world_t* world = owner->world;
  iree_hal_local_collective_group_t* group = owner->group;
  iree_hal_local_collective_work_t* work = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_local_collective_work_create(
      world, IREE_HAL_LOCAL_COLLECTIVE_WORK_DELIVERY, message, NULL, &work));
  iree_slim_mutex_lock(&world->mutex);
  if (!iree_status_is_ok(group->failure)) {
    iree_status_t failure = iree_status_clone(group->failure);
    iree_slim_mutex_unlock(&world->mutex);
    iree_allocator_free(world->host_allocator, work);
    return failure;
  }
  message->group = group;
  ++group->reference_count;
  iree_hal_local_collective_request_t** link = &group->pending_recvs;
  while (*link && !((*link)->recv_source == message->source &&
                    (*link)->rank == message->target &&
                    (*link)->recv_ordinal == message->ordinal)) {
    link = &(*link)->next_pending;
  }
  if (*link) {
    // The pending receive's reference moves to the work.
    work->receiver = *link;
    *link = (*link)->next_pending;
    iree_hal_local_collective_work_push(owner, work);
    work = NULL;
  } else {
    message->next = group->messages;
    group->messages = message;
  }
  iree_slim_mutex_unlock(&world->mutex);
  iree_allocator_free(world->host_allocator, work);
  return iree_ok_status();
}

// Runs one chunk of the head work of |owner|; returns the bytes processed.
static iree_host_size_t iree_hal_local_collective_work_step(
    iree_hal_local_collective_request_t* owner) {
  iree_hal_local_collective_world_t* world = owner->world;
  iree_hal_local_collective_work_t* work = owner->work_head;
  switch (work->kind) {
    case IREE_HAL_LOCAL_COLLECTIVE_WORK_SNAPSHOT: {
      iree_hal_local_collective_message_t* message = work->message;
      iree_status_t failure =
          iree_hal_local_collective_group_failure(world, owner->group);
      if (!iree_status_is_ok(failure)) {
        iree_hal_local_collective_work_pop(owner);
        iree_allocator_free(world->host_allocator, work);
        iree_allocator_free(world->host_allocator, message);
        iree_hal_local_collective_complete_part(owner, failure);
        return 1;
      }
      iree_host_size_t length =
          iree_min(IREE_HAL_LOCAL_COLLECTIVE_MAX_CHUNK_SIZE,
                   message->length - work->cursor);
      if (length) {
        memcpy(message->data + work->cursor, owner->send.data + work->cursor,
               length);
      }
      work->cursor += length;
      if (work->cursor == message->length) {
        iree_hal_local_collective_work_pop(owner);
        iree_allocator_free(world->host_allocator, work);
        iree_status_t status =
            iree_hal_local_collective_publish(owner, message);
        if (!iree_status_is_ok(status)) {
          iree_allocator_free(world->host_allocator, message);
        }
        iree_hal_local_collective_complete_part(owner, status);
      }
      return length ? length : 1;
    }
    case IREE_HAL_LOCAL_COLLECTIVE_WORK_DELIVERY: {
      iree_hal_local_collective_message_t* message = work->message;
      iree_hal_local_collective_request_t* receiver = work->receiver;
      iree_status_t status = iree_ok_status();
      iree_host_size_t length = 0;
      status = iree_hal_local_collective_group_failure(world, message->group);
      if (!iree_status_is_ok(status)) {
        work->cursor = message->length;
      } else if (message->element_type != receiver->element_type ||
                 message->element_count != receiver->element_count) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "rank %d sent %" PRIu64
            " elements of type %u but rank %d "
            "receives %" PRIu64 " of type %u",
            message->source, message->element_count, message->element_type,
            receiver->rank, receiver->element_count, receiver->element_type);
        work->cursor = message->length;
      } else {
        length = iree_min(IREE_HAL_LOCAL_COLLECTIVE_MAX_CHUNK_SIZE,
                          message->length - work->cursor);
        if (length) {
          memcpy(receiver->recv.data + work->cursor,
                 message->data + work->cursor, length);
        }
        work->cursor += length;
      }
      if (work->cursor == message->length) {
        iree_hal_local_collective_work_pop(owner);
        iree_allocator_free(world->host_allocator, work);
        iree_hal_local_collective_message_free(world, message);
        iree_hal_local_collective_complete_part(receiver, status);
        iree_hal_local_collective_request_release(receiver);
      }
      return length ? length : 1;
    }
    default: {
      iree_hal_local_collective_request_t* receiver = work->receiver;
      iree_status_t status =
          iree_hal_local_collective_group_failure(world, receiver->group);
      iree_host_size_t length = 0;
      if (iree_status_is_ok(status)) {
        length = iree_min(IREE_HAL_LOCAL_COLLECTIVE_MAX_CHUNK_SIZE,
                          receiver->recv.data_length - work->cursor);
        if (length) {
          memset(receiver->recv.data + work->cursor, 0, length);
        }
        work->cursor += length;
      } else {
        work->cursor = receiver->recv.data_length;
      }
      if (work->cursor == receiver->recv.data_length) {
        iree_hal_local_collective_work_pop(owner);
        iree_allocator_free(world->host_allocator, work);
        iree_hal_local_collective_complete_part(receiver, status);
        iree_hal_local_collective_request_release(receiver);
      }
      return length ? length : 1;
    }
  }
}

//===----------------------------------------------------------------------===//
// Posting
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_local_collective_post(
    iree_hal_channel_t* channel, iree_hal_collective_op_t op, uint32_t param,
    iree_byte_span_t send, iree_byte_span_t recv, uint64_t element_count,
    iree_hal_local_collective_ready_fn_t ready, void* user_data,
    iree_hal_local_collective_request_t** out_request) {
  IREE_ASSERT_ARGUMENT(channel);
  IREE_ASSERT_ARGUMENT(ready);
  IREE_ASSERT_ARGUMENT(out_request);
  *out_request = NULL;
  if (!iree_hal_local_collective_channel_isa(channel)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "channel is not an in-process collective channel");
  }
  iree_hal_local_collective_world_t* world = NULL;
  iree_hal_local_collective_group_t* group = NULL;
  int32_t rank = 0;
  iree_hal_local_collective_channel_endpoint(channel, &world, &group, &rank);

  iree_hal_local_collective_request_t* request = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      world->host_allocator, sizeof(*request), (void**)&request));
  memset(request, 0, sizeof(*request));
  // One reference for the caller and one for the round.
  iree_atomic_ref_count_init_value(&request->ref_count, 2);
  request->world = world;
  iree_hal_local_collective_world_retain(world);
  request->rank = rank;
  request->send = send;
  request->recv = recv;
  request->ready = ready;
  request->user_data = user_data;

  if (iree_hal_local_collective_is_point_to_point(op.kind)) {
    iree_status_t status = iree_hal_local_collective_post_point_to_point(
        world, group, request, op, param, element_count);
    if (!iree_status_is_ok(status)) {
      iree_hal_local_collective_request_free(request);
      return status;
    }
    *out_request = request;
    return iree_ok_status();
  }

  iree_slim_mutex_lock(&world->mutex);
  if (!iree_status_is_ok(group->failure)) {
    iree_status_t failure = iree_status_clone(group->failure);
    iree_slim_mutex_unlock(&world->mutex);
    request->ready(request->user_data, failure);
    // The reference taken at post for the round.
    iree_hal_local_collective_request_release(request);
    *out_request = request;
    return iree_ok_status();
  }
  uint64_t ordinal = group->endpoints[rank].next_collective_ordinal;
  iree_hal_local_collective_round_t* round = group->rounds;
  while (round && round->ordinal != ordinal) round = round->next;
  iree_status_t status = iree_ok_status();
  if (!round) {
    status =
        iree_hal_local_collective_round_create(world, group, ordinal, &round);
  }
  if (iree_status_is_ok(status)) {
    // Consumed only once the round exists, so a failed post stays paired.
    ++group->endpoints[rank].next_collective_ordinal;
    if (!round->has_metadata) {
      round->has_metadata = true;
      round->op = op;
      round->param = param;
      round->element_count = element_count;
      iree_hal_local_collective_round_fail(
          round, iree_hal_local_collective_validate(op, param, element_count,
                                                    round->count));
    } else if (round->op.packed != op.packed || round->param != param ||
               round->element_count != element_count) {
      iree_hal_local_collective_round_fail(
          round, iree_make_status(
                     IREE_STATUS_INVALID_ARGUMENT,
                     "rank %d posted collective %08x param %u of %" PRIu64
                     " elements but the round is %08x param %u of "
                     "%" PRIu64 " elements",
                     rank, op.packed, param, element_count, round->op.packed,
                     round->param, round->element_count));
    }
    if (iree_status_is_ok(round->failure)) {
      iree_host_size_t send_size = 0;
      iree_host_size_t recv_size = 0;
      iree_status_t size_status = iree_hal_local_collective_byte_sizes(
          op, param, element_count, round->count, rank, &send_size, &recv_size);
      if (iree_status_is_ok(size_status) &&
          (send.data_length < send_size || recv.data_length < recv_size)) {
        size_status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "rank %d provided %" PRIhsz " send and %" PRIhsz
            " receive bytes but the collective needs %" PRIhsz " and %" PRIhsz,
            rank, send.data_length, recv.data_length, send_size, recv_size);
      }
      iree_hal_local_collective_round_fail(round, size_status);
    }
    request->round = round;
    round->requests[rank] = request;
    iree_hal_local_collective_endpoint_begin_work(group, rank);
    if (++round->arrived == round->count) {
      request->owner = true;
    }
  }
  iree_slim_mutex_unlock(&world->mutex);

  if (!iree_status_is_ok(status)) {
    iree_hal_local_collective_request_free(request);
    return status;
  }
  *out_request = request;
  return iree_ok_status();
}

// Sizes the snapshot and output order once every rank arrived.
static iree_status_t iree_hal_local_collective_round_prepare(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_round_t* round) {
  iree_host_size_t snapshot_size = 0;
  iree_host_size_t output_size = 0;
  for (int32_t rank = 0; rank < round->count; ++rank) {
    iree_host_size_t send_size = 0;
    iree_host_size_t recv_size = 0;
    IREE_RETURN_IF_ERROR(iree_hal_local_collective_byte_sizes(
        round->op, round->param, round->element_count, round->count, rank,
        &send_size, &recv_size));
    round->snapshot_offsets[rank] = snapshot_size;
    round->output_offsets[rank] = output_size;
    if (!iree_host_size_checked_add(snapshot_size, send_size, &snapshot_size) ||
        !iree_host_size_checked_add(output_size, recv_size, &output_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "collective payload overflows");
    }
  }
  round->snapshot_offsets[round->count] = snapshot_size;
  round->output_offsets[round->count] = output_size;
  if (snapshot_size > 0) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        world->host_allocator, snapshot_size, (void**)&round->snapshot));
  }
  return iree_ok_status();
}

// Returns the rank whose span in |offsets| holds |cursor|.
static int32_t iree_hal_local_collective_find_rank(
    const iree_host_size_t* offsets, int32_t count, iree_host_size_t cursor) {
  int32_t rank = 0;
  while (rank + 1 < count && offsets[rank + 1] <= cursor) ++rank;
  return rank;
}

// Copies the next chunk of send spans into the snapshot; returns its size.
static iree_host_size_t iree_hal_local_collective_snapshot_step(
    iree_hal_local_collective_round_t* round) {
  iree_host_size_t total = round->snapshot_offsets[round->count];
  int32_t rank = iree_hal_local_collective_find_rank(
      round->snapshot_offsets, round->count, round->cursor);
  iree_host_size_t local = round->cursor - round->snapshot_offsets[rank];
  iree_host_size_t length =
      iree_min(IREE_HAL_LOCAL_COLLECTIVE_MAX_CHUNK_SIZE,
               round->snapshot_offsets[rank + 1] - round->cursor);
  if (length) {
    memcpy(round->snapshot + round->cursor,
           round->requests[rank]->send.data + local, length);
  }
  round->cursor += length;
  if (round->cursor == total) {
    round->stage = IREE_HAL_LOCAL_COLLECTIVE_STAGE_OUTPUT;
    round->cursor = 0;
  }
  return length;
}

// Writes the next chunk of receive spans from the snapshot; returns its size.
static iree_host_size_t iree_hal_local_collective_output_step(
    iree_hal_local_collective_round_t* round) {
  iree_host_size_t total = round->output_offsets[round->count];
  int32_t rank = iree_hal_local_collective_find_rank(
      round->output_offsets, round->count, round->cursor);
  iree_host_size_t local = round->cursor - round->output_offsets[rank];
  iree_host_size_t span =
      round->output_offsets[rank + 1] - round->output_offsets[rank];
  uint8_t* target = round->requests[rank]->recv.data + local;
  iree_host_size_t element_size =
      (iree_host_size_t)iree_hal_collective_element_byte_count(
          round->op.element_type);
  iree_host_size_t bytes =
      (iree_host_size_t)round->element_count * element_size;
  iree_host_size_t limit =
      iree_min(IREE_HAL_LOCAL_COLLECTIVE_MAX_CHUNK_SIZE, span - local);
  iree_host_size_t length = 0;
  const uint8_t* snapshot = round->snapshot;
  const iree_host_size_t* sends = round->snapshot_offsets;
  switch (round->op.kind) {
    case IREE_HAL_COLLECTIVE_KIND_ALL_GATHER: {
      // Segment r of every receive span is rank r's send span.
      int32_t source = (int32_t)(local / bytes);
      iree_host_size_t within = local % bytes;
      length = iree_min(limit, bytes - within);
      memcpy(target, snapshot + sends[source] + within, length);
      break;
    }
    case IREE_HAL_COLLECTIVE_KIND_BROADCAST: {
      length = limit;
      memcpy(target, snapshot + sends[round->param] + local, length);
      break;
    }
    case IREE_HAL_COLLECTIVE_KIND_ALL_TO_ALL: {
      // Segment r of rank p's receive span is segment p of rank r's send.
      iree_host_size_t segment = bytes / (iree_host_size_t)round->count;
      int32_t source = (int32_t)(local / segment);
      iree_host_size_t within = local % segment;
      length = iree_min(limit, segment - within);
      memcpy(
          target,
          snapshot + sends[source] + (iree_host_size_t)rank * segment + within,
          length);
      break;
    }
    default: {
      // Reductions: rank p of a reduce-scatter reduces block p.
      iree_host_size_t base =
          round->op.kind == IREE_HAL_COLLECTIVE_KIND_REDUCE_SCATTER
              ? (iree_host_size_t)rank * bytes
              : 0;
      length = limit - limit % element_size;
      for (int32_t source = 0; source < round->count; ++source) {
        round->reduce_sources[source] = snapshot + sends[source] + base + local;
      }
      iree_hal_local_collective_reduce(
          round->op.element_type, round->op.reduction, round->count,
          round->reduce_sources, length / element_size, target);
      break;
    }
  }
  round->cursor += length;
  if (round->cursor == total) {
    round->stage = IREE_HAL_LOCAL_COLLECTIVE_STAGE_DONE;
  }
  return length;
}

// Unlinks the round and completes every request outside the world mutex.
static void iree_hal_local_collective_round_retire(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_round_t* round) {
  iree_slim_mutex_lock(&world->mutex);
  iree_hal_local_collective_round_t** link = &round->group->rounds;
  while (*link != round) link = &(*link)->next;
  *link = round->next;
  for (int32_t rank = 0; rank < round->count; ++rank) {
    iree_hal_local_collective_endpoint_end_work(round->group, rank);
    round->requests[rank]->round = NULL;
    round->requests[rank]->owner = false;
  }
  iree_hal_local_collective_group_release(world, round->group);
  iree_slim_mutex_unlock(&world->mutex);
  for (int32_t rank = 0; rank < round->count; ++rank) {
    iree_hal_local_collective_request_t* request = round->requests[rank];
    request->ready(request->user_data, iree_status_clone(round->failure));
    iree_hal_local_collective_request_release(request);
  }
  iree_status_free(round->failure);
  iree_allocator_free(world->host_allocator, round->snapshot);
  iree_allocator_free(world->host_allocator, round);
}

bool iree_hal_local_collective_execute(
    iree_hal_local_collective_request_t* request, iree_host_size_t budget) {
  if (!request->round) {
    iree_host_size_t processed = 0;
    while (request->work_head) {
      if (processed > 0 && processed >= budget) return false;
      processed += iree_hal_local_collective_work_step(request);
    }
    return true;
  }
  IREE_ASSERT(request->owner, "only the round owner runs payload work");
  iree_hal_local_collective_world_t* world = request->world;
  iree_hal_local_collective_round_t* round = request->round;
  if (iree_status_is_ok(round->failure) &&
      round->stage == IREE_HAL_LOCAL_COLLECTIVE_STAGE_SNAPSHOT &&
      round->cursor == 0 && !round->snapshot) {
    iree_hal_local_collective_round_fail(
        round, iree_hal_local_collective_round_prepare(world, round));
    if (iree_status_is_ok(round->failure) &&
        round->snapshot_offsets[round->count] == 0) {
      round->stage = IREE_HAL_LOCAL_COLLECTIVE_STAGE_OUTPUT;
    }
    if (iree_status_is_ok(round->failure) &&
        round->stage == IREE_HAL_LOCAL_COLLECTIVE_STAGE_OUTPUT &&
        round->output_offsets[round->count] == 0) {
      round->stage = IREE_HAL_LOCAL_COLLECTIVE_STAGE_DONE;
    }
  }
  iree_host_size_t processed = 0;
  while (iree_status_is_ok(round->failure) &&
         round->stage != IREE_HAL_LOCAL_COLLECTIVE_STAGE_DONE) {
    if (processed > 0 && processed >= budget) return false;
    iree_hal_local_collective_round_fail(
        round, iree_hal_local_collective_group_failure(world, round->group));
    if (!iree_status_is_ok(round->failure)) break;
    processed += round->stage == IREE_HAL_LOCAL_COLLECTIVE_STAGE_SNAPSHOT
                     ? iree_hal_local_collective_snapshot_step(round)
                     : iree_hal_local_collective_output_step(round);
  }
  iree_hal_local_collective_round_retire(world, round);
  return true;
}

//===----------------------------------------------------------------------===//
// Blocking host adapter
//===----------------------------------------------------------------------===//

// Completion of one blocking collective. The ready callback may still be
// posting the notification when the waiter returns, so each holds a reference.
typedef struct iree_hal_local_collective_waiter_t {
  iree_atomic_ref_count_t ref_count;
  iree_allocator_t host_allocator;
  iree_atomic_int32_t ready;
  iree_status_t status;
  iree_notification_t notification;
} iree_hal_local_collective_waiter_t;

static void iree_hal_local_collective_waiter_release(
    iree_hal_local_collective_waiter_t* waiter) {
  if (iree_atomic_ref_count_dec(&waiter->ref_count) == 1) {
    iree_notification_deinitialize(&waiter->notification);
    iree_allocator_free(waiter->host_allocator, waiter);
  }
}

static void iree_hal_local_collective_waiter_ready(void* user_data,
                                                   iree_status_t status) {
  iree_hal_local_collective_waiter_t* waiter =
      (iree_hal_local_collective_waiter_t*)user_data;
  waiter->status = status;
  iree_atomic_store(&waiter->ready, 1, iree_memory_order_release);
  iree_notification_post(&waiter->notification, IREE_ALL_WAITERS);
  iree_hal_local_collective_waiter_release(waiter);
}

static bool iree_hal_local_collective_waiter_is_ready(void* arg) {
  iree_hal_local_collective_waiter_t* waiter =
      (iree_hal_local_collective_waiter_t*)arg;
  return iree_atomic_load(&waiter->ready, iree_memory_order_acquire) != 0;
}

iree_status_t iree_hal_local_collective_run(
    iree_hal_channel_t* channel, iree_hal_collective_op_t op, uint32_t param,
    iree_byte_span_t send, iree_byte_span_t recv, uint64_t element_count) {
  IREE_ASSERT_ARGUMENT(channel);
  if (!iree_hal_local_collective_channel_isa(channel)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "channel is not an in-process collective channel");
  }
  iree_hal_local_collective_world_t* world = NULL;
  iree_hal_local_collective_group_t* group = NULL;
  int32_t rank = 0;
  iree_hal_local_collective_channel_endpoint(channel, &world, &group, &rank);

  iree_hal_local_collective_waiter_t* waiter = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(world->host_allocator,
                                             sizeof(*waiter), (void**)&waiter));
  memset(waiter, 0, sizeof(*waiter));
  // One reference for this thread and one for the ready callback.
  iree_atomic_ref_count_init_value(&waiter->ref_count, 2);
  waiter->host_allocator = world->host_allocator;
  iree_notification_initialize(&waiter->notification);

  iree_hal_local_collective_request_t* request = NULL;
  iree_status_t status = iree_hal_local_collective_post(
      channel, op, param, send, recv, element_count,
      iree_hal_local_collective_waiter_ready, waiter, &request);
  if (!iree_status_is_ok(status)) {
    // A failed post never calls ready.
    iree_notification_deinitialize(&waiter->notification);
    iree_allocator_free(waiter->host_allocator, waiter);
    return status;
  }
  if (iree_hal_local_collective_request_is_owner(request)) {
    while (!iree_hal_local_collective_execute(request, IREE_HOST_SIZE_MAX)) {
    }
  }
  iree_notification_await(&waiter->notification,
                          iree_hal_local_collective_waiter_is_ready, waiter,
                          iree_infinite_timeout());
  status = waiter->status;
  iree_hal_local_collective_request_release(request);
  iree_hal_local_collective_waiter_release(waiter);
  return status;
}

//===----------------------------------------------------------------------===//
// Abort and teardown
//===----------------------------------------------------------------------===//

// Requests an abort completes once the world mutex is released.
typedef struct iree_hal_local_collective_abort_list_t {
  // Arrived requests of rounds that can no longer complete.
  iree_hal_local_collective_request_t* round_requests;
  // Receives no send can match any more.
  iree_hal_local_collective_request_t* pending_recvs;
} iree_hal_local_collective_abort_list_t;

// Fails |group| with a copy of |status| and detaches all work that cannot
// complete. Requires the world mutex.
static void iree_hal_local_collective_group_abort(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_group_t* group, iree_status_t status,
    iree_hal_local_collective_abort_list_t* list) {
  if (!iree_status_is_ok(group->failure)) return;
  group->failure = iree_status_clone(status);
  // Held so the group outlives the rounds and messages freed below.
  ++group->reference_count;
  for (iree_hal_local_collective_split_t* split = world->splits; split;
       split = split->next) {
    if (split->parent_group_id == group->id && !split->complete) {
      split->status = iree_status_clone(status);
      split->complete = true;
      split->expected_departures = split->arrived;
      iree_hal_local_collective_split_retire_abandoned(world, split);
    }
  }
  // Rounds still missing a participant; rounds with an owner see the failure
  // between chunks.
  iree_hal_local_collective_round_t** link = &group->rounds;
  while (*link) {
    iree_hal_local_collective_round_t* round = *link;
    if (round->arrived == round->count) {
      link = &round->next;
      continue;
    }
    *link = round->next;
    for (int32_t rank = 0; rank < round->count; ++rank) {
      iree_hal_local_collective_request_t* request = round->requests[rank];
      if (!request) continue;
      iree_hal_local_collective_endpoint_end_work(group, rank);
      request->round = NULL;
      request->next_pending = list->round_requests;
      list->round_requests = request;
    }
    iree_status_free(round->failure);
    iree_allocator_free(world->host_allocator, round);
    iree_hal_local_collective_group_release(world, group);
  }
  while (group->pending_recvs) {
    iree_hal_local_collective_request_t* request = group->pending_recvs;
    group->pending_recvs = request->next_pending;
    request->next_pending = list->pending_recvs;
    list->pending_recvs = request;
  }
  while (group->messages) {
    iree_hal_local_collective_message_t* message = group->messages;
    group->messages = message->next;
    iree_allocator_free(world->host_allocator, message);
    iree_hal_local_collective_group_release(world, group);
  }
  iree_hal_local_collective_group_release(world, group);
}

// Completes the requests an abort detached; runs without the world mutex.
static void iree_hal_local_collective_abort_finish(
    iree_hal_local_collective_world_t* world,
    iree_hal_local_collective_abort_list_t* list, iree_status_t status) {
  iree_notification_post(&world->notification, IREE_ALL_WAITERS);
  while (list->round_requests) {
    iree_hal_local_collective_request_t* request = list->round_requests;
    list->round_requests = request->next_pending;
    request->ready(request->user_data, iree_status_clone(status));
    iree_hal_local_collective_request_release(request);
  }
  while (list->pending_recvs) {
    iree_hal_local_collective_request_t* request = list->pending_recvs;
    list->pending_recvs = request->next_pending;
    iree_hal_local_collective_complete_part(request, iree_status_clone(status));
    // The reference the pending receive held.
    iree_hal_local_collective_request_release(request);
  }
  iree_status_free(status);
}

void iree_hal_local_collective_world_abort(
    iree_hal_local_collective_world_t* world, iree_status_t status) {
  iree_hal_local_collective_abort_list_t list = {0};
  iree_slim_mutex_lock(&world->mutex);
  if (iree_status_is_ok(world->abort_status)) {
    world->abort_status = iree_status_clone(status);
  }
  iree_hal_local_collective_group_t* group = world->groups;
  while (group) {
    iree_hal_local_collective_group_t* next = group->next;
    iree_hal_local_collective_group_abort(world, group, status, &list);
    group = next;
  }
  iree_slim_mutex_unlock(&world->mutex);
  iree_hal_local_collective_abort_finish(world, &list, status);
}

void iree_hal_local_collective_channel_abort(iree_hal_channel_t* channel,
                                             iree_status_t status) {
  if (!iree_hal_local_collective_channel_isa(channel)) {
    iree_status_free(status);
    return;
  }
  iree_hal_local_collective_world_t* world = NULL;
  iree_hal_local_collective_group_t* group = NULL;
  int32_t rank = 0;
  iree_hal_local_collective_channel_endpoint(channel, &world, &group, &rank);
  iree_hal_local_collective_abort_list_t list = {0};
  iree_slim_mutex_lock(&world->mutex);
  iree_hal_local_collective_group_abort(world, group, status, &list);
  iree_slim_mutex_unlock(&world->mutex);
  iree_hal_local_collective_abort_finish(world, &list, status);
}

void iree_hal_local_collective_participant_abort(
    iree_hal_channel_provider_t* provider, iree_status_t status) {
  iree_hal_local_collective_world_t* world =
      iree_hal_local_channel_provider_world(provider);
  if (!world) {
    iree_status_free(status);
    return;
  }
  const void* participant =
      iree_hal_local_channel_provider_participant(provider);
  int32_t default_rank = 0;
  int32_t default_count = 0;
  iree_status_ignore(iree_hal_channel_provider_query_default_rank_and_count(
      provider, &default_rank, &default_count));
  iree_hal_local_collective_abort_list_t list = {0};
  iree_slim_mutex_lock(&world->mutex);
  // Remembered so the participant cannot join later and root groups formed
  // without it fail.
  iree_status_t record_status = iree_allocator_realloc_array(
      world->host_allocator, world->aborted_count + 1, sizeof(*world->aborted),
      (void**)&world->aborted);
  const bool recorded = iree_status_is_ok(record_status);
  iree_status_ignore(record_status);
  if (recorded) {
    iree_hal_local_collective_aborted_t* aborted =
        &world->aborted[world->aborted_count++];
    aborted->participant = participant;
    aborted->rank = default_rank;
    aborted->count = default_count;
    aborted->status = iree_status_clone(status);
  } else if (iree_status_is_ok(world->abort_status)) {
    // Unrecorded, the participant could join again; fail the world instead.
    world->abort_status = iree_status_clone(status);
  }
  iree_hal_local_collective_group_t* group = world->groups;
  while (group) {
    iree_hal_local_collective_group_t* next = group->next;
    bool expects_participant =
        !recorded || (iree_hal_local_collective_group_is_root(group) &&
                      group->count == default_count &&
                      !group->endpoints[default_rank].participant);
    for (int32_t rank = 0; rank < group->count && !expects_participant;
         ++rank) {
      expects_participant = group->endpoints[rank].participant == participant;
    }
    if (expects_participant) {
      iree_hal_local_collective_group_abort(world, group, status, &list);
    }
    group = next;
  }
  iree_slim_mutex_unlock(&world->mutex);
  iree_hal_local_collective_abort_finish(world, &list, status);
}

void iree_hal_local_collective_world_drop_messages(
    iree_hal_local_collective_world_t* world) {
  iree_hal_local_collective_group_t* group = world->groups;
  while (group) {
    iree_hal_local_collective_group_t* next = group->next;
    // Each message holds a group reference; the last release frees the group.
    iree_hal_local_collective_message_t* messages = group->messages;
    group->messages = NULL;
    while (messages) {
      iree_hal_local_collective_message_t* message = messages;
      messages = message->next;
      iree_allocator_free(world->host_allocator, message);
      iree_hal_local_collective_group_release(world, group);
    }
    group = next;
  }
}
