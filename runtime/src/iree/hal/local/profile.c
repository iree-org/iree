// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/profile.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/local/local_executable.h"
#include "iree/hal/utils/profile_event_ring.h"

//===----------------------------------------------------------------------===//
// iree_hal_local_profile_recorder_t
//===----------------------------------------------------------------------===//

// Default number of records retained per enabled event stream between flushes.
#define IREE_HAL_LOCAL_PROFILE_DEFAULT_EVENT_CAPACITY 4096

typedef struct iree_hal_local_profile_id_set_t {
  // Open-addressed nonzero ids whose metadata was emitted.
  uint64_t* ids;

  // Power-of-two slot count in |ids|.
  iree_host_size_t capacity;

  // Number of occupied id slots.
  iree_host_size_t count;
} iree_hal_local_profile_id_set_t;

typedef struct iree_hal_local_profile_dispatch_event_record_t {
  // Queue scope used for chunk metadata when flushing the event.
  iree_hal_local_profile_queue_scope_t scope;

  // Serialized dispatch event record.
  iree_hal_profile_dispatch_event_t event;
} iree_hal_local_profile_dispatch_event_record_t;

struct iree_hal_local_profile_recorder_t {
  // Host allocator used for recorder-owned storage.
  iree_allocator_t host_allocator;

  // Guards event rings while producers append and flush snapshots advance.
  iree_slim_mutex_t mutex;

  // Serializes flush operations while sink callbacks are being invoked.
  iree_slim_mutex_t flush_mutex;

  // Copied human-readable producer name used on emitted chunks.
  iree_string_view_t name;

  // Allocated storage backing |name| when the caller provided one.
  char* name_storage;

  // Owned profiling options for the active session.
  iree_hal_device_profiling_options_t options;

  // Opaque storage backing borrowed pointers in |options|, or NULL.
  iree_hal_device_profiling_options_storage_t* options_storage;

  // Process-local profiling session identifier.
  uint64_t session_id;

  // True while the sink session has begun and has not been ended.
  bool active;

  // Single allocation backing all enabled event rings.
  void* event_storage;

  // Ring of producer-owned dispatch event records.
  iree_hal_profile_event_ring_t dispatch_event_ring;

  // Ring of host queue event records.
  iree_hal_profile_event_ring_t queue_event_ring;

  // Ring of producer-owned queue device event records.
  iree_hal_profile_event_ring_t queue_device_event_ring;

  // Ring of host execution span records.
  iree_hal_profile_event_ring_t host_execution_event_ring;

  // Ring of memory lifecycle event records.
  iree_hal_profile_event_ring_t memory_event_ring;

  // Ring of command-buffer region event records.
  iree_hal_profile_event_ring_t command_region_event_ring;

  // Ring of producer-owned counter sample records. Each slot holds an
  // iree_hal_profile_counter_sample_record_t followed by up to
  // |counters.max_value_count| uint64_t values.
  iree_hal_profile_event_ring_t counter_sample_ring;

  // Producer counter sets declared at session begin.
  struct {
    // Number of counter sets; counter_set_id i + 1 refers to set index i.
    iree_host_size_t set_count;

    // Sample value count of each counter set, indexed by counter_set_id - 1.
    uint32_t* set_value_counts;

    // Largest entry in |set_value_counts|.
    uint32_t max_value_count;
  } counters;

  // Metadata ids already emitted to the session sink.
  struct {
    // Executable ids whose metadata was emitted.
    iree_hal_local_profile_id_set_t executables;

    // Command-buffer ids whose metadata was emitted.
    iree_hal_local_profile_id_set_t command_buffers;
  } emitted;
};

static bool iree_hal_local_profile_recorder_requests_data(
    const iree_hal_local_profile_recorder_t* recorder,
    iree_hal_device_profiling_data_families_t data_families) {
  return iree_hal_device_profiling_options_requests_data(&recorder->options,
                                                         data_families);
}

static iree_hal_device_profiling_data_families_t
iree_hal_local_profile_recorder_lightweight_statistics_data_families(void) {
  return IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
}

static iree_hal_device_profiling_data_families_t
iree_hal_local_profile_recorder_all_data_families(void) {
  return IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES |
         IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA |
         IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_TRACES |
         IREE_HAL_DEVICE_PROFILING_DATA_MEMORY_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_METRICS |
         IREE_HAL_DEVICE_PROFILING_DATA_COMMAND_REGION_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_RANGES;
}

static iree_hal_device_profiling_options_t
iree_hal_local_profile_recorder_resolve_profiling_options(
    const iree_hal_device_profiling_options_t* profiling_options) {
  iree_hal_device_profiling_options_t resolved_options = *profiling_options;
  if (resolved_options.data_families == IREE_HAL_DEVICE_PROFILING_DATA_NONE &&
      iree_hal_device_profiling_options_requests_lightweight_statistics(
          profiling_options)) {
    resolved_options.data_families =
        iree_hal_local_profile_recorder_lightweight_statistics_data_families();
  }
  if (iree_hal_device_profiling_options_requests_data(
          &resolved_options,
          IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS)) {
    resolved_options.data_families |=
        IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  }
  if (iree_hal_device_profiling_options_requests_data(
          &resolved_options,
          IREE_HAL_DEVICE_PROFILING_DATA_COMMAND_REGION_EVENTS)) {
    resolved_options.data_families |=
        IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  }
  if (iree_hal_device_profiling_options_requests_data(
          &resolved_options,
          IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
              IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)) {
    resolved_options.data_families |=
        IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  }
  resolved_options.flags &=
      ~IREE_HAL_DEVICE_PROFILING_FLAG_LIGHTWEIGHT_STATISTICS;
  return resolved_options;
}

static iree_status_t iree_hal_local_profile_recorder_validate_records(
    const iree_hal_local_profile_recorder_options_t* recorder_options) {
  if (recorder_options->device_record_count == 0 ||
      !recorder_options->device_records) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling requires at least one device metadata record");
  }
  if (recorder_options->queue_record_count == 0 ||
      !recorder_options->queue_records) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling requires at least one queue metadata record");
  }
  for (iree_host_size_t i = 0; i < recorder_options->device_record_count; ++i) {
    const iree_hal_profile_device_record_t* record =
        &recorder_options->device_records[i];
    if (record->record_length != sizeof(*record)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "local profiling device metadata record %" PRIhsz
                              " has unsupported length %" PRIu32,
                              i, record->record_length);
    }
    if (record->physical_device_ordinal == UINT32_MAX ||
        record->queue_count == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "local profiling device metadata record %" PRIhsz
                              " has invalid queue identity",
                              i);
    }
  }
  for (iree_host_size_t i = 0; i < recorder_options->queue_record_count; ++i) {
    const iree_hal_profile_queue_record_t* record =
        &recorder_options->queue_records[i];
    if (record->record_length != sizeof(*record)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "local profiling queue metadata record %" PRIhsz
                              " has unsupported length %" PRIu32,
                              i, record->record_length);
    }
    if (record->physical_device_ordinal == UINT32_MAX ||
        record->queue_ordinal == UINT32_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "local profiling queue metadata record %" PRIhsz
                              " has invalid queue identity",
                              i);
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_validate_profiling_options(
    const iree_hal_local_profile_recorder_options_t* recorder_options,
    const iree_hal_device_profiling_options_t* profiling_options) {
  if (profiling_options->flags != IREE_HAL_DEVICE_PROFILING_FLAG_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported local profiling flags 0x%x",
                            profiling_options->flags);
  }
  const iree_hal_device_profiling_data_families_t
      unknown_producer_data_families =
          recorder_options->producer_data_families &
          ~iree_hal_local_profile_recorder_all_data_families();
  if (unknown_producer_data_families != IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "unrecognized local profiling producer data families 0x%" PRIx64,
        unknown_producer_data_families);
  }
  const iree_hal_device_profiling_data_families_t supported_data_families =
      iree_hal_local_profile_recorder_supported_data_families() |
      recorder_options->producer_data_families;
  const iree_hal_device_profiling_data_families_t unsupported_data_families =
      profiling_options->data_families & ~supported_data_families;
  if (unsupported_data_families != IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "unsupported local profiling data families 0x%" PRIx64,
        unsupported_data_families);
  }
  if (profiling_options->data_families != IREE_HAL_DEVICE_PROFILING_DATA_NONE &&
      !profiling_options->sink) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling with requested data families requires a profile sink");
  }
  if (profiling_options->capture_filter.reserved0 != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling capture filter reserved fields must be zero");
  }
  if (!iree_hal_profile_capture_filter_is_default(
          &profiling_options->capture_filter)) {
    const bool dispatch_filter_owned_by_producer =
        iree_hal_device_profiling_options_requests_data(
            profiling_options,
            IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS) &&
        iree_all_bits_set(recorder_options->producer_data_families,
                          IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS);
    // Producer-owned counter samples are attributed to producer-owned
    // dispatches, so the producer applies the same filter to both.
    const iree_hal_device_profiling_data_families_t
        producer_counter_data_families =
            recorder_options->producer_data_families &
            IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
    const iree_hal_device_profiling_data_families_t unfilterable_data_families =
        profiling_options->data_families &
        ~(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
          IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA |
          producer_counter_data_families);
    if (!dispatch_filter_owned_by_producer ||
        unfilterable_data_families != IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
      return iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "local profiling capture filters require producer-owned dispatch "
          "events and no unfilterable local data families");
    }
  }
  // Counter set selections are deferred to the producer.
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_validate_counter_sets(
    const iree_hal_local_profile_recorder_options_t* recorder_options) {
  if (recorder_options->counter_set_count == 0 ||
      !recorder_options->counter_sets) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling counter samples require producer counter sets");
  }
  for (iree_host_size_t i = 0; i < recorder_options->counter_set_count; ++i) {
    const iree_hal_local_profile_counter_set_info_t* counter_set =
        &recorder_options->counter_sets[i];
    if (iree_string_view_is_empty(counter_set->name) ||
        counter_set->counter_count == 0 || !counter_set->counters ||
        counter_set->physical_device_ordinal == UINT32_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "local profiling counter set %" PRIhsz
                              " requires a name, a physical device ordinal "
                              "and at least one counter",
                              i);
    }
    if (IREE_UNLIKELY(counter_set->counter_count > UINT32_MAX)) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "local profiling counter set %" PRIhsz " has too many counters", i);
    }
    for (iree_host_size_t j = 0; j < counter_set->counter_count; ++j) {
      const iree_hal_local_profile_counter_info_t* counter =
          &counter_set->counters[j];
      if (iree_string_view_is_empty(counter->name)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "local profiling counter set %" PRIhsz
                                " counter %" PRIhsz " requires a name",
                                i, j);
      }
    }
  }
  return iree_ok_status();
}

// Captures the value layout of producer counter sets in |recorder|.
// only set_value_counts and max  value counts are needed for later
static iree_status_t iree_hal_local_profile_recorder_initialize_counters(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_recorder_options_t* recorder_options) {
  if (!iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)) {
    return iree_ok_status();
  }
  const iree_host_size_t set_count = recorder_options->counter_set_count;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      recorder->host_allocator, set_count,
      sizeof(*recorder->counters.set_value_counts),
      (void**)&recorder->counters.set_value_counts));
  recorder->counters.set_count = set_count;
  for (iree_host_size_t i = 0; i < set_count; ++i) {
    const uint32_t value_count =
        (uint32_t)recorder_options->counter_sets[i].counter_count;
    recorder->counters.set_value_counts[i] = value_count;
    recorder->counters.max_value_count =
        iree_max(recorder->counters.max_value_count, value_count);
  }
  return iree_ok_status();
}

static iree_host_size_t iree_hal_local_profile_recorder_counter_sample_stride(
    const iree_hal_local_profile_recorder_t* recorder) {
  return sizeof(iree_hal_profile_counter_sample_record_t) +
         (iree_host_size_t)recorder->counters.max_value_count *
             sizeof(uint64_t);
}

static iree_status_t iree_hal_local_profile_recorder_normalize_capacity(
    iree_host_size_t requested_capacity, iree_host_size_t* out_capacity) {
  iree_host_size_t capacity =
      requested_capacity != 0 ? requested_capacity
                              : IREE_HAL_LOCAL_PROFILE_DEFAULT_EVENT_CAPACITY;
  capacity = iree_host_size_next_power_of_two(capacity);
  if (IREE_UNLIKELY(!iree_host_size_is_power_of_two(capacity))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "local profiling event capacity is too large");
  }
  *out_capacity = capacity;
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_allocate_events(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_recorder_options_t* recorder_options) {
  iree_host_size_t dispatch_event_capacity = 0;
  iree_host_size_t queue_event_capacity = 0;
  iree_host_size_t queue_device_event_capacity = 0;
  iree_host_size_t host_execution_event_capacity = 0;
  iree_host_size_t memory_event_capacity = 0;
  iree_host_size_t command_region_event_capacity = 0;
  iree_host_size_t counter_sample_capacity = 0;
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->dispatch_event_capacity, &dispatch_event_capacity));
  }
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->queue_event_capacity, &queue_event_capacity));
  }
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->queue_device_event_capacity,
        &queue_device_event_capacity));
  }
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->host_execution_event_capacity,
        &host_execution_event_capacity));
  }
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_MEMORY_EVENTS)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->memory_event_capacity, &memory_event_capacity));
  }
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_COMMAND_REGION_EVENTS)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->command_region_event_capacity,
        &command_region_event_capacity));
  }
  if (iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_normalize_capacity(
        recorder_options->counter_sample_capacity, &counter_sample_capacity));
  }
  const iree_host_size_t counter_sample_stride =
      iree_hal_local_profile_recorder_counter_sample_stride(recorder);

  iree_host_size_t dispatch_events_offset = 0;
  iree_host_size_t queue_events_offset = 0;
  iree_host_size_t queue_device_events_offset = 0;
  iree_host_size_t host_execution_events_offset = 0;
  iree_host_size_t memory_events_offset = 0;
  iree_host_size_t command_region_events_offset = 0;
  iree_host_size_t counter_samples_offset = 0;
  iree_host_size_t total_size = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &total_size,
      IREE_STRUCT_FIELD_ALIGNED(
          dispatch_event_capacity,
          iree_hal_local_profile_dispatch_event_record_t,
          iree_alignof(iree_hal_local_profile_dispatch_event_record_t),
          &dispatch_events_offset),
      IREE_STRUCT_FIELD_ALIGNED(
          queue_event_capacity, iree_hal_profile_queue_event_t,
          iree_alignof(iree_hal_profile_queue_event_t), &queue_events_offset),
      IREE_STRUCT_FIELD_ALIGNED(
          queue_device_event_capacity, iree_hal_profile_queue_device_event_t,
          iree_alignof(iree_hal_profile_queue_device_event_t),
          &queue_device_events_offset),
      IREE_STRUCT_FIELD_ALIGNED(
          host_execution_event_capacity,
          iree_hal_profile_host_execution_event_t,
          iree_alignof(iree_hal_profile_host_execution_event_t),
          &host_execution_events_offset),
      IREE_STRUCT_FIELD_ALIGNED(
          memory_event_capacity, iree_hal_profile_memory_event_t,
          iree_alignof(iree_hal_profile_memory_event_t), &memory_events_offset),
      IREE_STRUCT_FIELD_ALIGNED(
          command_region_event_capacity,
          iree_hal_profile_command_region_event_t,
          iree_alignof(iree_hal_profile_command_region_event_t),
          &command_region_events_offset),
      IREE_STRUCT_ARRAY_FIELD_ALIGNED(
          counter_sample_capacity, counter_sample_stride, uint8_t,
          iree_alignof(iree_hal_profile_counter_sample_record_t),
          &counter_samples_offset)));
  if (total_size == 0) return iree_ok_status();

  void* event_storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(recorder->host_allocator,
                                             total_size, &event_storage));
  memset(event_storage, 0, total_size);
  recorder->event_storage = event_storage;

  if (dispatch_event_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + dispatch_events_offset,
        sizeof(iree_hal_local_profile_dispatch_event_record_t),
        dispatch_event_capacity, &recorder->dispatch_event_ring);
  }
  if (queue_event_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + queue_events_offset,
        sizeof(iree_hal_profile_queue_event_t), queue_event_capacity,
        &recorder->queue_event_ring);
  }
  if (queue_device_event_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + queue_device_events_offset,
        sizeof(iree_hal_profile_queue_device_event_t),
        queue_device_event_capacity, &recorder->queue_device_event_ring);
  }
  if (host_execution_event_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + host_execution_events_offset,
        sizeof(iree_hal_profile_host_execution_event_t),
        host_execution_event_capacity, &recorder->host_execution_event_ring);
  }
  if (memory_event_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + memory_events_offset,
        sizeof(iree_hal_profile_memory_event_t), memory_event_capacity,
        &recorder->memory_event_ring);
  }
  if (command_region_event_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + command_region_events_offset,
        sizeof(iree_hal_profile_command_region_event_t),
        command_region_event_capacity, &recorder->command_region_event_ring);
  }
  if (counter_sample_capacity != 0) {
    iree_hal_profile_event_ring_initialize(
        (uint8_t*)event_storage + counter_samples_offset, counter_sample_stride,
        counter_sample_capacity, &recorder->counter_sample_ring);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_copy_name(
    iree_hal_local_profile_recorder_t* recorder, iree_string_view_t name) {
  if (iree_string_view_is_empty(name)) {
    recorder->name = IREE_SV("local");
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      recorder->host_allocator, iree_make_const_byte_span(name.data, name.size),
      (void**)&recorder->name_storage));
  recorder->name = iree_make_string_view(recorder->name_storage, name.size);
  return iree_ok_status();
}

static iree_hal_profile_chunk_metadata_t
iree_hal_local_profile_recorder_metadata(
    const iree_hal_local_profile_recorder_t* recorder,
    iree_string_view_t content_type) {
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_profile_chunk_metadata_default();
  metadata.content_type = content_type;
  metadata.name = recorder->name;
  metadata.session_id = recorder->session_id;
  return metadata;
}

// Writes |byte_length| bytes of packed records as one chunk. Writes nothing
// when |byte_length| is zero.
static iree_status_t iree_hal_local_profile_recorder_write_bytes(
    iree_hal_local_profile_recorder_t* recorder,
    iree_string_view_t content_type, const void* data,
    iree_host_size_t byte_length) {
  if (byte_length == 0) return iree_ok_status();
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(recorder, content_type);
  iree_const_byte_span_t iovec = iree_make_const_byte_span(data, byte_length);
  return iree_hal_profile_sink_write(recorder->options.sink, &metadata, 1,
                                     &iovec);
}

static iree_status_t iree_hal_local_profile_recorder_write_records(
    iree_hal_local_profile_recorder_t* recorder,
    iree_string_view_t content_type, const void* records,
    iree_host_size_t record_count, iree_host_size_t record_size) {
  iree_host_size_t byte_length = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(record_count, record_size,
                                                &byte_length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "local profiling chunk size overflow for %" PRIhsz
                            " records",
                            record_count);
  }
  return iree_hal_local_profile_recorder_write_bytes(recorder, content_type,
                                                     records, byte_length);
}

static iree_status_t iree_hal_local_profile_counter_set_record_size(
    const iree_hal_local_profile_counter_set_info_t* counter_set,
    iree_host_size_t* out_record_size) {
  return IREE_STRUCT_LAYOUT(
      0, out_record_size,
      IREE_STRUCT_FIELD(1, iree_hal_profile_counter_set_record_t, NULL),
      IREE_STRUCT_FIELD(counter_set->name.size, char, NULL));
}

static iree_status_t iree_hal_local_profile_counter_record_size(
    const iree_hal_local_profile_counter_info_t* counter,
    iree_host_size_t* out_record_size) {
  return IREE_STRUCT_LAYOUT(
      0, out_record_size,
      IREE_STRUCT_FIELD(1, iree_hal_profile_counter_record_t, NULL),
      IREE_STRUCT_FIELD(counter->block_name.size, char, NULL),
      IREE_STRUCT_FIELD(counter->name.size, char, NULL),
      IREE_STRUCT_FIELD(counter->description.size, char, NULL));
}

// Computes the byte sizes of the packed COUNTER_SETS and COUNTERS chunks.
static iree_status_t iree_hal_local_profile_counter_metadata_size(
    const iree_hal_local_profile_recorder_options_t* recorder_options,
    iree_host_size_t* out_counter_set_size,
    iree_host_size_t* out_counter_size) {
  iree_host_size_t counter_set_size = 0;
  iree_host_size_t counter_size = 0;
  for (iree_host_size_t i = 0; i < recorder_options->counter_set_count; ++i) {
    const iree_hal_local_profile_counter_set_info_t* counter_set =
        &recorder_options->counter_sets[i];
    iree_host_size_t record_size = 0;
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_counter_set_record_size(
        counter_set, &record_size));
    if (IREE_UNLIKELY(record_size > UINT32_MAX ||
                      !iree_host_size_checked_add(counter_set_size, record_size,
                                                  &counter_set_size))) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "local profiling counter set metadata overflow");
    }
    for (iree_host_size_t j = 0; j < counter_set->counter_count; ++j) {
      IREE_RETURN_IF_ERROR(iree_hal_local_profile_counter_record_size(
          &counter_set->counters[j], &record_size));
      if (IREE_UNLIKELY(record_size > UINT32_MAX ||
                        !iree_host_size_checked_add(counter_size, record_size,
                                                    &counter_size))) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "local profiling counter metadata overflow");
      }
    }
  }
  *out_counter_set_size = counter_set_size;
  *out_counter_size = counter_size;
  return iree_ok_status();
}

static uint8_t* iree_hal_local_profile_append_string(uint8_t* target,
                                                     iree_string_view_t value) {
  if (value.size) memcpy(target, value.data, value.size);
  return target + value.size;
}

// Packs the COUNTER_SETS and COUNTER records for |counter_set_index|.
static iree_status_t iree_hal_local_profile_pack_counter_set_metadata(
    const iree_hal_local_profile_counter_set_info_t* counter_set,
    iree_host_size_t counter_set_index, uint8_t** inout_counter_set_ptr,
    uint8_t** inout_counter_ptr) {
  const uint64_t counter_set_id = (uint64_t)counter_set_index + 1;
  const uint32_t counter_count = (uint32_t)counter_set->counter_count;

  iree_host_size_t record_size = 0;
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_counter_set_record_size(
      counter_set, &record_size));
  iree_hal_profile_counter_set_record_t set_record =
      iree_hal_profile_counter_set_record_default();
  set_record.record_length = (uint32_t)record_size;
  set_record.counter_set_id = counter_set_id;
  set_record.physical_device_ordinal = counter_set->physical_device_ordinal;
  set_record.counter_count = counter_count;
  set_record.sample_value_count = counter_count;
  set_record.name_length = (uint32_t)counter_set->name.size;
  uint8_t* counter_set_ptr = *inout_counter_set_ptr;
  memcpy(counter_set_ptr, &set_record, sizeof(set_record));
  iree_hal_local_profile_append_string(counter_set_ptr + sizeof(set_record),
                                       counter_set->name);
  *inout_counter_set_ptr = counter_set_ptr + record_size;

  for (uint32_t i = 0; i < counter_count; ++i) {
    const iree_hal_local_profile_counter_info_t* counter =
        &counter_set->counters[i];
    IREE_RETURN_IF_ERROR(
        iree_hal_local_profile_counter_record_size(counter, &record_size));
    iree_hal_profile_counter_record_t record =
        iree_hal_profile_counter_record_default();
    record.record_length = (uint32_t)record_size;
    record.flags = counter->flags;
    record.unit = counter->unit;
    record.physical_device_ordinal = counter_set->physical_device_ordinal;
    record.counter_set_id = counter_set_id;
    record.counter_ordinal = i;
    record.sample_value_offset = i;
    record.sample_value_count = 1;
    record.block_name_length = (uint32_t)counter->block_name.size;
    record.name_length = (uint32_t)counter->name.size;
    record.description_length = (uint32_t)counter->description.size;
    uint8_t* counter_ptr = *inout_counter_ptr;
    memcpy(counter_ptr, &record, sizeof(record));
    uint8_t* string_ptr = counter_ptr + sizeof(record);
    string_ptr =
        iree_hal_local_profile_append_string(string_ptr, counter->block_name);
    string_ptr =
        iree_hal_local_profile_append_string(string_ptr, counter->name);
    iree_hal_local_profile_append_string(string_ptr, counter->description);
    *inout_counter_ptr = counter_ptr + record_size;
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_write_counter_metadata(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_recorder_options_t* recorder_options) {
  if (!iree_hal_local_profile_recorder_requests_data(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)) {
    return iree_ok_status();
  }
  iree_host_size_t counter_set_size = 0;
  iree_host_size_t counter_size = 0;
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_counter_metadata_size(
      recorder_options, &counter_set_size, &counter_size));
  iree_host_size_t total_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_add(counter_set_size, counter_size,
                                                &total_size))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "local profiling counter metadata overflow");
  }
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(recorder->host_allocator,
                                             total_size, (void**)&storage));
  uint8_t* counter_set_ptr = storage;
  uint8_t* counter_ptr = storage + counter_set_size;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < recorder_options->counter_set_count && iree_status_is_ok(status);
       ++i) {
    status = iree_hal_local_profile_pack_counter_set_metadata(
        &recorder_options->counter_sets[i], i, &counter_set_ptr, &counter_ptr);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_bytes(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SETS, storage,
        counter_set_size);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_bytes(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTERS,
        storage + counter_set_size, counter_size);
  }
  iree_allocator_free(recorder->host_allocator, storage);
  return status;
}

static iree_status_t iree_hal_local_profile_recorder_write_metadata(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_recorder_options_t* recorder_options) {
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES,
      recorder_options->device_records, recorder_options->device_record_count,
      sizeof(*recorder_options->device_records)));
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES,
      recorder_options->queue_records, recorder_options->queue_record_count,
      sizeof(*recorder_options->queue_records)));
  return iree_hal_local_profile_recorder_write_counter_metadata(
      recorder, recorder_options);
}

iree_status_t iree_hal_local_profile_recorder_create(
    const iree_hal_local_profile_recorder_options_t* recorder_options,
    const iree_hal_device_profiling_options_t* profiling_options,
    iree_allocator_t host_allocator,
    iree_hal_local_profile_recorder_t** out_recorder) {
  IREE_ASSERT_ARGUMENT(recorder_options);
  IREE_ASSERT_ARGUMENT(profiling_options);
  IREE_ASSERT_ARGUMENT(out_recorder);
  *out_recorder = NULL;

  const iree_hal_device_profiling_flags_t supported_flags =
      IREE_HAL_DEVICE_PROFILING_FLAG_LIGHTWEIGHT_STATISTICS;
  if (iree_any_bit_set(profiling_options->flags, ~supported_flags)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported local profiling flags 0x%x",
                            profiling_options->flags & ~supported_flags);
  }
  iree_hal_device_profiling_options_t resolved_options =
      iree_hal_local_profile_recorder_resolve_profiling_options(
          profiling_options);
  if (resolved_options.data_families == IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      iree_hal_local_profile_recorder_validate_profiling_options(
          recorder_options, &resolved_options));
  IREE_RETURN_IF_ERROR(
      iree_hal_local_profile_recorder_validate_records(recorder_options));
  if (iree_hal_device_profiling_options_requests_counter_samples(
          &resolved_options)) {
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_validate_counter_sets(
        recorder_options));
  }

  iree_hal_local_profile_recorder_t* recorder = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*recorder),
                                             (void**)&recorder));
  memset(recorder, 0, sizeof(*recorder));
  recorder->host_allocator = host_allocator;
  recorder->session_id = recorder_options->session_id;
  iree_slim_mutex_initialize(&recorder->mutex);
  iree_slim_mutex_initialize(&recorder->flush_mutex);

  bool sink_session_begun = false;
  iree_status_t status = iree_hal_local_profile_recorder_copy_name(
      recorder, recorder_options->name);
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_profiling_options_clone(
        &resolved_options, host_allocator, &recorder->options,
        &recorder->options_storage);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_initialize_counters(
        recorder, recorder_options);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_allocate_events(recorder,
                                                             recorder_options);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_profile_chunk_metadata_t metadata =
        iree_hal_local_profile_recorder_metadata(
            recorder, IREE_HAL_PROFILE_CONTENT_TYPE_SESSION);
    status =
        iree_hal_profile_sink_begin_session(recorder->options.sink, &metadata);
    sink_session_begun = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_metadata(recorder,
                                                            recorder_options);
  }

  if (iree_status_is_ok(status)) {
    recorder->active = true;
    *out_recorder = recorder;
  } else {
    if (sink_session_begun) {
      iree_hal_profile_chunk_metadata_t metadata =
          iree_hal_local_profile_recorder_metadata(
              recorder, IREE_HAL_PROFILE_CONTENT_TYPE_SESSION);
      status = iree_status_join(status, iree_hal_profile_sink_end_session(
                                            recorder->options.sink, &metadata,
                                            iree_status_code(status)));
    }
    iree_hal_local_profile_recorder_destroy(recorder);
  }
  return status;
}

void iree_hal_local_profile_recorder_destroy(
    iree_hal_local_profile_recorder_t* recorder) {
  if (!recorder) return;
  IREE_ASSERT(!recorder->active,
              "active local profile recorders must be ended before destroy");
  iree_allocator_t host_allocator = recorder->host_allocator;
  iree_allocator_free(host_allocator, recorder->event_storage);
  iree_allocator_free(host_allocator, recorder->counters.set_value_counts);
  iree_allocator_free(host_allocator, recorder->emitted.executables.ids);
  iree_allocator_free(host_allocator, recorder->emitted.command_buffers.ids);
  iree_hal_device_profiling_options_storage_free(recorder->options_storage,
                                                 host_allocator);
  iree_allocator_free(host_allocator, recorder->name_storage);
  iree_slim_mutex_deinitialize(&recorder->flush_mutex);
  iree_slim_mutex_deinitialize(&recorder->mutex);
  iree_allocator_free(host_allocator, recorder);
}

bool iree_hal_local_profile_recorder_is_enabled(
    const iree_hal_local_profile_recorder_t* recorder,
    iree_hal_device_profiling_data_families_t data_families) {
  return recorder && recorder->active &&
         iree_hal_device_profiling_options_requests_data(&recorder->options,
                                                         data_families);
}

const iree_hal_device_profiling_options_t*
iree_hal_local_profile_recorder_options(
    const iree_hal_local_profile_recorder_t* recorder) {
  return recorder && recorder->active ? &recorder->options : NULL;
}

static iree_host_size_t iree_hal_local_profile_hash_id(
    uint64_t id, iree_host_size_t capacity) {
  id ^= id >> 33;
  id *= 0xff51afd7ed558ccdull;
  id ^= id >> 33;
  id *= 0xc4ceb9fe1a85ec53ull;
  id ^= id >> 33;
  return (iree_host_size_t)id & (capacity - 1);
}

static bool iree_hal_local_profile_id_set_find_slot(
    const iree_hal_local_profile_id_set_t* set, uint64_t id,
    iree_host_size_t* out_slot) {
  IREE_ASSERT(set->capacity != 0);
  iree_host_size_t slot = iree_hal_local_profile_hash_id(id, set->capacity);
  while (set->ids[slot] != 0) {
    if (set->ids[slot] == id) {
      *out_slot = slot;
      return true;
    }
    slot = (slot + 1) & (set->capacity - 1);
  }
  *out_slot = slot;
  return false;
}

static iree_status_t iree_hal_local_profile_id_set_reserve(
    iree_allocator_t host_allocator, iree_hal_local_profile_id_set_t* set,
    iree_host_size_t minimum_capacity, const char* label) {
  if (IREE_UNLIKELY(minimum_capacity > IREE_HOST_SIZE_MAX / 2)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "local profiling %s metadata set is too large",
                            label);
  }
  const iree_host_size_t required_capacity = minimum_capacity * 2;
  iree_host_size_t capacity = set->capacity;
  if (required_capacity <= capacity) return iree_ok_status();
  capacity = capacity != 0 ? capacity : 16;
  while (required_capacity > capacity) {
    if (IREE_UNLIKELY(capacity > IREE_HOST_SIZE_MAX / 2)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "local profiling %s metadata set is too large",
                              label);
    }
    capacity *= 2;
  }

  iree_host_size_t byte_length = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(capacity, sizeof(*set->ids),
                                                &byte_length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "local profiling %s metadata set size overflow",
                            label);
  }
  uint64_t* ids = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, byte_length, (void**)&ids));
  memset(ids, 0, byte_length);
  iree_hal_local_profile_id_set_t new_set = {
      .ids = ids,
      .capacity = capacity,
  };
  for (iree_host_size_t i = 0; i < set->capacity; ++i) {
    const uint64_t id = set->ids[i];
    if (id == 0) continue;
    iree_host_size_t slot = 0;
    iree_hal_local_profile_id_set_find_slot(&new_set, id, &slot);
    ids[slot] = id;
  }
  new_set.count = set->count;

  iree_allocator_free(host_allocator, set->ids);
  *set = new_set;
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_mark_id_emitted(
    iree_hal_local_profile_recorder_t* recorder,
    iree_hal_local_profile_id_set_t* set, uint64_t id, const char* label,
    bool* out_should_emit) {
  *out_should_emit = false;

  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_local_profile_id_set_reserve(
      recorder->host_allocator, set, set->count + 1, label);
  if (iree_status_is_ok(status)) {
    iree_host_size_t slot = 0;
    const bool already_emitted =
        iree_hal_local_profile_id_set_find_slot(set, id, &slot);
    if (!already_emitted) {
      set->ids[slot] = id;
      ++set->count;
      *out_should_emit = true;
    }
  }
  iree_slim_mutex_unlock(&recorder->mutex);
  return status;
}

static bool iree_hal_local_profile_recorder_has_emitted_id(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_id_set_t* set, uint64_t id) {
  iree_slim_mutex_lock(&recorder->mutex);
  bool has_emitted = false;
  if (set->capacity != 0) {
    iree_host_size_t slot = 0;
    has_emitted = iree_hal_local_profile_id_set_find_slot(set, id, &slot);
  }
  iree_slim_mutex_unlock(&recorder->mutex);
  return has_emitted;
}

static iree_status_t iree_hal_local_profile_executable_function_record_length(
    iree_string_view_t name, iree_host_size_t* out_record_length) {
  *out_record_length = 0;
  if (IREE_UNLIKELY(name.size > UINT32_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "profile executable function name is too long");
  }
  iree_host_size_t record_length = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_profile_executable_function_record_t), &record_length,
      IREE_STRUCT_FIELD(name.size, uint8_t, NULL)));
  if (IREE_UNLIKELY(record_length > UINT32_MAX)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "profile executable function record length exceeds uint32_t");
  }
  *out_record_length = record_length;
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_executable_function_data_length(
    iree_hal_executable_t* executable, iree_host_size_t function_count,
    iree_host_size_t* out_data_length) {
  *out_data_length = 0;
  iree_host_size_t data_length = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < function_count && iree_status_is_ok(status);
       ++i) {
    iree_hal_executable_function_info_t function_info = {0};
    status = iree_hal_executable_function_info(
        executable, iree_hal_executable_function_from_index((uint32_t)i),
        &function_info);
    iree_host_size_t record_length = 0;
    if (iree_status_is_ok(status)) {
      status = iree_hal_local_profile_executable_function_record_length(
          function_info.name, &record_length);
    }
    if (iree_status_is_ok(status) &&
        IREE_UNLIKELY(!iree_host_size_checked_add(data_length, record_length,
                                                  &data_length))) {
      status = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "profile executable function metadata length overflow");
    }
  }
  if (iree_status_is_ok(status)) *out_data_length = data_length;
  return status;
}

static iree_status_t iree_hal_local_profile_append_executable_function_records(
    uint64_t executable_id, iree_hal_executable_t* executable,
    iree_host_size_t function_count, uint8_t* target_data) {
  uint8_t* cursor = target_data;
  for (iree_host_size_t i = 0; i < function_count; ++i) {
    iree_hal_executable_function_info_t function_info = {0};
    IREE_RETURN_IF_ERROR(iree_hal_executable_function_info(
        executable, iree_hal_executable_function_from_index((uint32_t)i),
        &function_info));

    iree_host_size_t record_length = 0;
    IREE_RETURN_IF_ERROR(
        iree_hal_local_profile_executable_function_record_length(
            function_info.name, &record_length));

    iree_hal_profile_executable_function_record_t record =
        iree_hal_profile_executable_function_record_default();
    record.record_length = (uint32_t)record_length;
    record.executable_id = executable_id;
    record.function_ordinal = (uint32_t)i;
    record.constant_count = function_info.constant_count;
    record.binding_count = function_info.binding_count;
    record.parameter_count = function_info.parameter_count;
    memcpy(record.workgroup_size, function_info.workgroup_size,
           sizeof(record.workgroup_size));
    record.name_length = (uint32_t)function_info.name.size;

    memcpy(cursor, &record, sizeof(record));
    if (function_info.name.size > 0) {
      memcpy(cursor + sizeof(record), function_info.name.data,
             function_info.name.size);
    }
    cursor += record_length;
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_recorder_write_span(
    iree_hal_local_profile_recorder_t* recorder,
    iree_string_view_t content_type, iree_const_byte_span_t span) {
  if (span.data_length == 0) return iree_ok_status();
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(recorder, content_type);
  return iree_hal_profile_sink_write(recorder->options.sink, &metadata, 1,
                                     &span);
}

iree_status_t iree_hal_local_profile_recorder_record_executable_with_id(
    iree_hal_local_profile_recorder_t* recorder,
    iree_hal_executable_t* executable, uint64_t executable_id) {
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA)) {
    return iree_ok_status();
  }
  if (IREE_UNLIKELY(executable_id == 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling executable metadata requires a nonzero id");
  }

  if (iree_hal_local_profile_recorder_has_emitted_id(
          recorder, &recorder->emitted.executables, executable_id)) {
    return iree_ok_status();
  }

  const iree_host_size_t function_count =
      iree_hal_executable_function_count(executable);
  if (IREE_UNLIKELY(function_count > UINT32_MAX)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "profile executable function count exceeds uint32_t");
  }

  iree_hal_profile_executable_record_t executable_record =
      iree_hal_profile_executable_record_default();
  executable_record.executable_id = executable_id;
  executable_record.function_count = (uint32_t)function_count;

  iree_host_size_t function_data_length = 0;
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_executable_function_data_length(
      executable, function_count, &function_data_length));
  uint8_t* function_data = NULL;
  iree_status_t status = iree_ok_status();
  if (function_data_length != 0) {
    status = iree_allocator_malloc(
        recorder->host_allocator, function_data_length, (void**)&function_data);
  }
  if (iree_status_is_ok(status) && function_data_length != 0) {
    status = iree_hal_local_profile_append_executable_function_records(
        executable_id, executable, function_count, function_data);
  }

  bool should_emit = false;
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_mark_id_emitted(
        recorder, &recorder->emitted.executables, executable_id, "executable",
        &should_emit);
  }
  if (iree_status_is_ok(status) && should_emit) {
    status = iree_hal_local_profile_recorder_write_records(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES, &executable_record,
        /*record_count=*/1, sizeof(executable_record));
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_span(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS,
        should_emit
            ? iree_make_const_byte_span(function_data, function_data_length)
            : iree_const_byte_span_empty());
  }
  iree_allocator_free(recorder->host_allocator, function_data);
  return status;
}

iree_status_t iree_hal_local_profile_recorder_record_executable(
    iree_hal_local_profile_recorder_t* recorder,
    iree_hal_executable_t* executable) {
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA)) {
    return iree_ok_status();
  }
  iree_hal_local_executable_t* local_executable =
      iree_hal_local_executable_cast(executable);
  return iree_hal_local_profile_recorder_record_executable_with_id(
      recorder, executable,
      iree_hal_local_executable_profile_id(local_executable));
}

iree_status_t iree_hal_local_profile_recorder_record_command_buffer(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_profile_command_buffer_record_t* command_buffer,
    iree_host_size_t operation_count,
    const iree_hal_profile_command_operation_record_t* operations) {
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA)) {
    return iree_ok_status();
  }
  if (IREE_UNLIKELY(!command_buffer ||
                    command_buffer->command_buffer_id == 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling command-buffer metadata requires a nonzero id");
  }
  if (IREE_UNLIKELY(operation_count != 0 && !operations)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling command-buffer operation records are required");
  }

  bool should_emit = false;
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_mark_id_emitted(
      recorder, &recorder->emitted.command_buffers,
      command_buffer->command_buffer_id, "command-buffer", &should_emit));
  if (!should_emit) return iree_ok_status();

  IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_BUFFERS, command_buffer,
      /*record_count=*/1, sizeof(*command_buffer)));
  return iree_hal_local_profile_recorder_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_OPERATIONS, operations,
      operation_count, sizeof(*operations));
}

static bool iree_hal_local_profile_queue_scope_is_valid(
    const iree_hal_local_profile_queue_scope_t* scope) {
  return scope->physical_device_ordinal != UINT32_MAX &&
         scope->queue_ordinal != UINT32_MAX;
}

static iree_hal_profile_queue_event_t* iree_hal_local_profile_queue_event_at(
    const iree_hal_profile_event_ring_t* ring, uint64_t position) {
  return (iree_hal_profile_queue_event_t*)iree_hal_profile_event_ring_record_at(
      ring, position);
}

static iree_hal_local_profile_dispatch_event_record_t*
iree_hal_local_profile_dispatch_event_at(
    const iree_hal_profile_event_ring_t* ring, uint64_t position) {
  return (iree_hal_local_profile_dispatch_event_record_t*)
      iree_hal_profile_event_ring_record_at(ring, position);
}

static iree_hal_profile_queue_device_event_t*
iree_hal_local_profile_queue_device_event_at(
    const iree_hal_profile_event_ring_t* ring, uint64_t position) {
  return (iree_hal_profile_queue_device_event_t*)
      iree_hal_profile_event_ring_record_at(ring, position);
}

static iree_hal_profile_host_execution_event_t*
iree_hal_local_profile_host_execution_event_at(
    const iree_hal_profile_event_ring_t* ring, uint64_t position) {
  return (iree_hal_profile_host_execution_event_t*)
      iree_hal_profile_event_ring_record_at(ring, position);
}

static iree_hal_profile_memory_event_t* iree_hal_local_profile_memory_event_at(
    const iree_hal_profile_event_ring_t* ring, uint64_t position) {
  return (iree_hal_profile_memory_event_t*)
      iree_hal_profile_event_ring_record_at(ring, position);
}

static iree_hal_profile_command_region_event_t*
iree_hal_local_profile_command_region_event_at(
    const iree_hal_profile_event_ring_t* ring, uint64_t position) {
  return (iree_hal_profile_command_region_event_t*)
      iree_hal_profile_event_ring_record_at(ring, position);
}

iree_status_t iree_hal_local_profile_recorder_append_dispatch_event(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_dispatch_event_info_t* event_info,
    uint64_t* out_event_id) {
  IREE_ASSERT_ARGUMENT(event_info);
  if (out_event_id) *out_event_id = 0;
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS)) {
    return iree_ok_status();
  }
  const bool is_valid =
      iree_hal_local_profile_queue_scope_is_valid(&event_info->scope) &&
      event_info->executable_id != 0 &&
      event_info->function_ordinal != UINT32_MAX &&
      event_info->workgroup_size[0] != 0 &&
      event_info->start_tick <= event_info->end_tick;
  IREE_ASSERT(is_valid);
  if (IREE_UNLIKELY(!is_valid)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling dispatch event has invalid identity, workgroup size, "
        "or timestamp range");
  }

  iree_hal_profile_event_ring_t* ring = &recorder->dispatch_event_ring;
  uint64_t event_position = 0;
  uint64_t event_id = 0;
  while (true) {
    iree_slim_mutex_lock(&recorder->mutex);
    const iree_host_size_t available_capacity =
        iree_hal_profile_event_ring_available_capacity(ring);
    if (available_capacity != 0) {
      const bool appended = iree_hal_profile_event_ring_try_append(
          ring, &event_position, &event_id);
      IREE_ASSERT(appended);
      if (IREE_LIKELY(appended)) break;
    }
    const bool ring_is_enabled = ring->records && ring->capacity != 0;
    iree_slim_mutex_unlock(&recorder->mutex);
    if (IREE_UNLIKELY(!ring_is_enabled)) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "local profiling dispatch event ring is unavailable");
    }
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_flush(recorder));
  }

  iree_hal_local_profile_dispatch_event_record_t* record =
      iree_hal_local_profile_dispatch_event_at(ring, event_position);
  record->scope = event_info->scope;
  record->event = iree_hal_profile_dispatch_event_default();
  record->event.flags = event_info->flags;
  record->event.event_id = event_id;
  record->event.submission_id = event_info->submission_id;
  record->event.command_buffer_id = event_info->command_buffer_id;
  record->event.executable_id = event_info->executable_id;
  record->event.command_index = event_info->command_index;
  record->event.function_ordinal = event_info->function_ordinal;
  memcpy(record->event.workgroup_count, event_info->workgroup_count,
         sizeof(record->event.workgroup_count));
  memcpy(record->event.workgroup_size, event_info->workgroup_size,
         sizeof(record->event.workgroup_size));
  record->event.start_tick = event_info->start_tick;
  record->event.end_tick = event_info->end_tick;
  if (out_event_id) *out_event_id = event_id;
  iree_slim_mutex_unlock(&recorder->mutex);
  return iree_ok_status();
}

static iree_status_t iree_hal_local_profile_counter_sample_info_validate(
    const iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_counter_sample_info_t* sample_info) {
  const uint64_t counter_set_id = sample_info->counter_set_id;
  if (IREE_UNLIKELY(counter_set_id == 0 ||
                    counter_set_id > recorder->counters.set_count)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "local profiling counter sample references "
                            "unknown counter set %" PRIu64,
                            counter_set_id);
  }
  const uint32_t expected_value_count =
      recorder->counters.set_value_counts[counter_set_id - 1];
  if (IREE_UNLIKELY(sample_info->value_count != expected_value_count ||
                    !sample_info->values)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "local profiling counter sample for counter set "
                            "%" PRIu64 " requires %" PRIu32
                            " values but has %" PRIhsz,
                            counter_set_id, expected_value_count,
                            sample_info->values ? sample_info->value_count : 0);
  }
  return iree_ok_status();
}

iree_status_t iree_hal_local_profile_recorder_append_counter_sample(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_counter_sample_info_t* sample_info) {
  IREE_ASSERT_ARGUMENT(sample_info);
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_local_profile_counter_sample_info_validate(
      recorder, sample_info));

  iree_hal_profile_event_ring_t* ring = &recorder->counter_sample_ring;
  uint64_t sample_position = 0;
  uint64_t sample_id = 0;
  while (true) {
    iree_slim_mutex_lock(&recorder->mutex);
    const iree_host_size_t available_capacity =
        iree_hal_profile_event_ring_available_capacity(ring);
    if (available_capacity != 0) {
      const bool appended = iree_hal_profile_event_ring_try_append(
          ring, &sample_position, &sample_id);
      IREE_ASSERT(appended);
      if (IREE_LIKELY(appended)) break;
    }
    const bool ring_is_enabled = ring->records && ring->capacity != 0;
    iree_slim_mutex_unlock(&recorder->mutex);
    if (IREE_UNLIKELY(!ring_is_enabled)) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "local profiling counter sample ring is unavailable");
    }
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_flush(recorder));
  }

  const uint32_t value_count = (uint32_t)sample_info->value_count;
  uint8_t* slot =
      (uint8_t*)iree_hal_profile_event_ring_record_at(ring, sample_position);
  iree_hal_profile_counter_sample_record_t record =
      iree_hal_profile_counter_sample_record_default();
  record.record_length =
      (uint32_t)(sizeof(record) +
                 (iree_host_size_t)value_count * sizeof(uint64_t));
  record.flags = sample_info->flags;
  record.scope = sample_info->scope_kind;
  record.sample_id = sample_id;
  record.counter_set_id = sample_info->counter_set_id;
  record.dispatch_event_id = sample_info->dispatch_event_id;
  record.submission_id = sample_info->submission_id;
  record.command_buffer_id = sample_info->command_buffer_id;
  record.executable_id = sample_info->executable_id;
  record.stream_id = sample_info->scope.stream_id;
  record.start_tick = sample_info->start_tick;
  record.end_tick = sample_info->end_tick;
  record.command_index = sample_info->command_index;
  record.function_ordinal = sample_info->function_ordinal;
  record.physical_device_ordinal = sample_info->scope.physical_device_ordinal;
  record.queue_ordinal = sample_info->scope.queue_ordinal;
  record.sample_value_count = value_count;
  memcpy(slot, &record, sizeof(record));
  memcpy(slot + sizeof(record), sample_info->values,
         (iree_host_size_t)value_count * sizeof(uint64_t));
  iree_slim_mutex_unlock(&recorder->mutex);
  return iree_ok_status();
}

void iree_hal_local_profile_recorder_append_queue_event(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_queue_event_info_t* event_info,
    uint64_t* out_event_id) {
  IREE_ASSERT_ARGUMENT(event_info);
  if (out_event_id) *out_event_id = 0;
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS)) {
    return;
  }
  const bool is_valid =
      iree_hal_local_profile_queue_scope_is_valid(&event_info->scope) &&
      event_info->type != IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_NONE;
  IREE_ASSERT(is_valid);
  if (IREE_UNLIKELY(!is_valid)) return;

  iree_hal_profile_event_ring_t* ring = &recorder->queue_event_ring;
  iree_slim_mutex_lock(&recorder->mutex);
  uint64_t event_position = 0;
  uint64_t event_id = 0;
  if (!iree_hal_profile_event_ring_try_append(ring, &event_position,
                                              &event_id)) {
    iree_slim_mutex_unlock(&recorder->mutex);
    return;
  }

  iree_hal_profile_queue_event_t* event =
      iree_hal_local_profile_queue_event_at(ring, event_position);
  *event = iree_hal_profile_queue_event_default();
  event->type = event_info->type;
  event->flags = event_info->flags;
  event->dependency_strategy = event_info->dependency_strategy;
  event->event_id = event_id;
  event->host_time_ns = event_info->host_time_ns != 0 ? event_info->host_time_ns
                                                      : iree_time_now();
  event->ready_host_time_ns = event_info->ready_host_time_ns;
  event->submission_id = event_info->submission_id;
  event->command_buffer_id = event_info->command_buffer_id;
  event->allocation_id = event_info->allocation_id;
  event->stream_id = event_info->scope.stream_id;
  event->physical_device_ordinal = event_info->scope.physical_device_ordinal;
  event->queue_ordinal = event_info->scope.queue_ordinal;
  event->wait_count = event_info->wait_count;
  event->signal_count = event_info->signal_count;
  event->barrier_count = event_info->barrier_count;
  event->operation_count = event_info->operation_count;
  event->payload_length = event_info->payload_length;
  if (out_event_id) *out_event_id = event_id;
  iree_slim_mutex_unlock(&recorder->mutex);
}

iree_status_t iree_hal_local_profile_recorder_append_queue_device_event(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_queue_device_event_info_t* event_info,
    uint64_t* out_event_id) {
  IREE_ASSERT_ARGUMENT(event_info);
  if (out_event_id) *out_event_id = 0;
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS)) {
    return iree_ok_status();
  }
  const bool is_valid =
      iree_hal_local_profile_queue_scope_is_valid(&event_info->scope) &&
      event_info->type != IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_NONE &&
      event_info->start_tick <= event_info->end_tick;
  IREE_ASSERT(is_valid);
  if (IREE_UNLIKELY(!is_valid)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling queue device event has invalid identity or timestamp "
        "range");
  }

  iree_hal_profile_event_ring_t* ring = &recorder->queue_device_event_ring;
  uint64_t event_position = 0;
  uint64_t event_id = 0;
  while (true) {
    iree_slim_mutex_lock(&recorder->mutex);
    const iree_host_size_t available_capacity =
        iree_hal_profile_event_ring_available_capacity(ring);
    if (available_capacity != 0) {
      const bool appended = iree_hal_profile_event_ring_try_append(
          ring, &event_position, &event_id);
      IREE_ASSERT(appended);
      if (IREE_LIKELY(appended)) break;
    }
    const bool ring_is_enabled = ring->records && ring->capacity != 0;
    iree_slim_mutex_unlock(&recorder->mutex);
    if (IREE_UNLIKELY(!ring_is_enabled)) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "local profiling queue device event ring is unavailable");
    }
    IREE_RETURN_IF_ERROR(iree_hal_local_profile_recorder_flush(recorder));
  }

  iree_hal_profile_queue_device_event_t* event =
      iree_hal_local_profile_queue_device_event_at(ring, event_position);
  *event = iree_hal_profile_queue_device_event_default();
  event->type = event_info->type;
  event->flags = event_info->flags;
  event->event_id = event_id;
  event->submission_id = event_info->submission_id;
  event->command_buffer_id = event_info->command_buffer_id;
  event->allocation_id = event_info->allocation_id;
  event->stream_id = event_info->scope.stream_id;
  event->payload_length = event_info->payload_length;
  event->physical_device_ordinal = event_info->scope.physical_device_ordinal;
  event->queue_ordinal = event_info->scope.queue_ordinal;
  event->operation_count = event_info->operation_count;
  event->start_tick = event_info->start_tick;
  event->end_tick = event_info->end_tick;
  if (out_event_id) *out_event_id = event_id;
  iree_slim_mutex_unlock(&recorder->mutex);
  return iree_ok_status();
}

void iree_hal_local_profile_recorder_append_host_execution_event(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_host_execution_event_info_t* event_info,
    uint64_t* out_event_id) {
  IREE_ASSERT_ARGUMENT(event_info);
  if (out_event_id) *out_event_id = 0;
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS)) {
    return;
  }
  const bool is_valid =
      iree_hal_local_profile_queue_scope_is_valid(&event_info->scope) &&
      event_info->type != IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_NONE;
  IREE_ASSERT(is_valid);
  if (IREE_UNLIKELY(!is_valid)) return;

  iree_time_t start_time_ns = event_info->start_host_time_ns;
  iree_time_t end_time_ns = event_info->end_host_time_ns;
  if (start_time_ns == 0) start_time_ns = iree_time_now();
  if (end_time_ns == 0) end_time_ns = iree_time_now();
  const bool has_valid_range = end_time_ns >= start_time_ns;
  IREE_ASSERT(has_valid_range);
  if (IREE_UNLIKELY(!has_valid_range)) end_time_ns = start_time_ns;

  iree_hal_profile_event_ring_t* ring = &recorder->host_execution_event_ring;
  iree_slim_mutex_lock(&recorder->mutex);
  uint64_t event_position = 0;
  uint64_t event_id = 0;
  if (!iree_hal_profile_event_ring_try_append(ring, &event_position,
                                              &event_id)) {
    iree_slim_mutex_unlock(&recorder->mutex);
    return;
  }

  iree_hal_profile_host_execution_event_t* event =
      iree_hal_local_profile_host_execution_event_at(ring, event_position);
  *event = iree_hal_profile_host_execution_event_default();
  event->type = event_info->type;
  event->flags = event_info->flags;
  event->status_code = event_info->status_code;
  event->event_id = event_id;
  event->submission_id = event_info->submission_id;
  event->command_buffer_id = event_info->command_buffer_id;
  event->executable_id = event_info->executable_id;
  event->allocation_id = event_info->allocation_id;
  event->stream_id = event_info->scope.stream_id;
  event->physical_device_ordinal = event_info->scope.physical_device_ordinal;
  event->queue_ordinal = event_info->scope.queue_ordinal;
  event->command_index = event_info->command_index;
  event->function_ordinal = event_info->function_ordinal;
  memcpy(event->workgroup_count, event_info->workgroup_count,
         sizeof(event->workgroup_count));
  memcpy(event->workgroup_size, event_info->workgroup_size,
         sizeof(event->workgroup_size));
  event->start_host_time_ns = start_time_ns;
  event->end_host_time_ns = end_time_ns;
  event->payload_length = event_info->payload_length;
  event->tile_count = event_info->tile_count;
  event->tile_duration_sum_ns = event_info->tile_duration_sum_ns;
  event->operation_count = event_info->operation_count;
  if (out_event_id) *out_event_id = event_id;
  iree_slim_mutex_unlock(&recorder->mutex);
}

void iree_hal_local_profile_recorder_append_command_region_event(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_command_region_event_info_t* event_info,
    uint64_t* out_event_id) {
  IREE_ASSERT_ARGUMENT(event_info);
  if (out_event_id) *out_event_id = 0;
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_COMMAND_REGION_EVENTS)) {
    return;
  }
  const bool is_valid =
      iree_hal_local_profile_queue_scope_is_valid(&event_info->scope) &&
      event_info->command_buffer_id != 0 &&
      event_info->command_region.index >= 0;
  IREE_ASSERT(is_valid);
  if (IREE_UNLIKELY(!is_valid)) return;

  iree_time_t start_time_ns = event_info->command_region.start_host_time_ns;
  iree_time_t end_time_ns = event_info->command_region.end_host_time_ns;
  if (start_time_ns == 0) start_time_ns = iree_time_now();
  if (end_time_ns == 0) end_time_ns = iree_time_now();
  const bool has_valid_range = end_time_ns >= start_time_ns;
  IREE_ASSERT(has_valid_range);
  if (IREE_UNLIKELY(!has_valid_range)) end_time_ns = start_time_ns;

  iree_hal_profile_event_ring_t* ring = &recorder->command_region_event_ring;
  iree_slim_mutex_lock(&recorder->mutex);
  uint64_t event_position = 0;
  uint64_t event_id = 0;
  if (!iree_hal_profile_event_ring_try_append(ring, &event_position,
                                              &event_id)) {
    iree_slim_mutex_unlock(&recorder->mutex);
    return;
  }

  iree_hal_profile_command_region_event_t* event =
      iree_hal_local_profile_command_region_event_at(ring, event_position);
  *event = iree_hal_profile_command_region_event_default();
  event->flags = event_info->flags;
  event->event_id = event_id;
  event->submission_id = event_info->submission_id;
  event->command_buffer_id = event_info->command_buffer_id;
  event->stream_id = event_info->scope.stream_id;
  event->queue.physical_device_ordinal =
      event_info->scope.physical_device_ordinal;
  event->queue.queue_ordinal = event_info->scope.queue_ordinal;
  event->command_region.block_sequence =
      event_info->command_region.block_sequence;
  event->command_region.epoch = event_info->command_region.epoch;
  event->command_region.index = event_info->command_region.index;
  event->command_region.dispatch_count =
      event_info->command_region.dispatch_count;
  event->command_region.tile_count = event_info->command_region.tile_count;
  event->command_region.width_bucket = event_info->command_region.width_bucket;
  event->command_region.lookahead_width_bucket =
      event_info->command_region.lookahead_width_bucket;
  event->command_region.useful_drain_count =
      event_info->command_region.useful_drain_count;
  event->command_region.no_work_drain_count =
      event_info->command_region.no_work_drain_count;
  event->command_region.tail_no_work.count =
      event_info->command_region.tail_no_work.count;
  event->command_region.tail_no_work.remaining_tiles.min =
      event_info->command_region.tail_no_work.remaining_tiles.min;
  event->command_region.tail_no_work.remaining_tiles.max =
      event_info->command_region.tail_no_work.remaining_tiles.max;
  memcpy(
      event->command_region.tail_no_work.remaining_tiles.bucket_counts,
      event_info->command_region.tail_no_work.remaining_tiles.bucket_counts,
      sizeof(event->command_region.tail_no_work.remaining_tiles.bucket_counts));
  event->command_region.first_useful_drain_start_host_time_ns =
      event_info->command_region.first_useful_drain_start_host_time_ns;
  event->command_region.last_useful_drain_end_host_time_ns =
      event_info->command_region.last_useful_drain_end_host_time_ns;
  event->command_region.tail_no_work.first_start_host_time_ns =
      event_info->command_region.tail_no_work.first_start_host_time_ns;
  event->command_region.tail_no_work.last_end_host_time_ns =
      event_info->command_region.tail_no_work.last_end_host_time_ns;
  event->command_region.tail_no_work.time_sums.start_offset_ns =
      event_info->command_region.tail_no_work.time_sums.start_offset_ns;
  event->command_region.tail_no_work.time_sums.drain_duration_ns =
      event_info->command_region.tail_no_work.time_sums.drain_duration_ns;
  event->command_region.start_host_time_ns = start_time_ns;
  event->command_region.end_host_time_ns = end_time_ns;
  event->next_command_region.index = event_info->next_command_region.index;
  event->next_command_region.tile_count =
      event_info->next_command_region.tile_count;
  event->next_command_region.width_bucket =
      event_info->next_command_region.width_bucket;
  event->next_command_region.lookahead_width_bucket =
      event_info->next_command_region.lookahead_width_bucket;
  event->scheduler.worker_count = event_info->scheduler.worker_count;
  event->scheduler.old_wake_budget = event_info->scheduler.old_wake_budget;
  event->scheduler.new_wake_budget = event_info->scheduler.new_wake_budget;
  event->scheduler.wake_delta = event_info->scheduler.wake_delta;
  event->retention.keep_active_count = event_info->retention.keep_active_count;
  event->retention.publish_keep_active_count =
      event_info->retention.publish_keep_active_count;
  event->retention.keep_warm_count = event_info->retention.keep_warm_count;
  if (out_event_id) *out_event_id = event_id;
  iree_slim_mutex_unlock(&recorder->mutex);
}

static bool iree_hal_local_profile_memory_event_is_valid(
    const iree_hal_profile_memory_event_t* event) {
  if (event->type == IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_NONE) return false;
  if (event->physical_device_ordinal == UINT32_MAX) return false;
  if (iree_all_bits_set(event->flags,
                        IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_QUEUE_OPERATION) &&
      event->queue_ordinal == UINT32_MAX) {
    return false;
  }
  return true;
}

void iree_hal_local_profile_recorder_append_memory_event(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_profile_memory_event_t* event, uint64_t* out_event_id) {
  IREE_ASSERT_ARGUMENT(event);
  if (out_event_id) *out_event_id = 0;
  if (!iree_hal_local_profile_recorder_is_enabled(
          recorder, IREE_HAL_DEVICE_PROFILING_DATA_MEMORY_EVENTS)) {
    return;
  }
  const bool is_valid = iree_hal_local_profile_memory_event_is_valid(event);
  IREE_ASSERT(is_valid);
  if (IREE_UNLIKELY(!is_valid)) return;

  iree_hal_profile_event_ring_t* ring = &recorder->memory_event_ring;
  iree_slim_mutex_lock(&recorder->mutex);
  uint64_t event_position = 0;
  uint64_t event_id = 0;
  if (!iree_hal_profile_event_ring_try_append(ring, &event_position,
                                              &event_id)) {
    iree_slim_mutex_unlock(&recorder->mutex);
    return;
  }

  iree_hal_profile_memory_event_t* record =
      iree_hal_local_profile_memory_event_at(ring, event_position);
  *record = *event;
  record->record_length = sizeof(*record);
  record->event_id = event_id;
  if (record->host_time_ns == 0) {
    record->host_time_ns = iree_time_now();
  }
  if (out_event_id) *out_event_id = event_id;
  iree_slim_mutex_unlock(&recorder->mutex);
}

static iree_status_t iree_hal_local_profile_recorder_write_event_ring(
    iree_hal_local_profile_recorder_t* recorder,
    iree_string_view_t content_type, iree_hal_profile_event_ring_t* ring) {
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_profile_event_ring_snapshot(ring, &snapshot);
  iree_slim_mutex_unlock(&recorder->mutex);
  IREE_RETURN_IF_ERROR(status);

  if (snapshot.record_count == 0 && snapshot.dropped_record_count == 0) {
    return iree_ok_status();
  }

  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(recorder, content_type);
  if (snapshot.dropped_record_count != 0) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = snapshot.dropped_record_count;
  }
  IREE_RETURN_IF_ERROR(iree_hal_profile_sink_write(
      recorder->options.sink, &metadata, snapshot.record_span_count,
      snapshot.record_span_count ? snapshot.record_spans : NULL));

  iree_slim_mutex_lock(&recorder->mutex);
  iree_hal_profile_event_ring_commit_snapshot(ring, &snapshot);
  iree_slim_mutex_unlock(&recorder->mutex);
  return iree_ok_status();
}

static bool iree_hal_local_profile_dispatch_events_have_same_scope(
    const iree_hal_local_profile_dispatch_event_record_t* lhs,
    const iree_hal_local_profile_dispatch_event_record_t* rhs) {
  return lhs->scope.stream_id == rhs->scope.stream_id &&
         lhs->scope.physical_device_ordinal ==
             rhs->scope.physical_device_ordinal &&
         lhs->scope.queue_ordinal == rhs->scope.queue_ordinal;
}

static iree_hal_profile_chunk_metadata_t
iree_hal_local_profile_recorder_dispatch_event_metadata(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_dispatch_event_record_t* record,
    uint64_t dropped_record_count) {
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(
          recorder, IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS);
  if (record) {
    metadata.stream_id = record->scope.stream_id;
    metadata.physical_device_ordinal = record->scope.physical_device_ordinal;
    metadata.queue_ordinal = record->scope.queue_ordinal;
  }
  if (dropped_record_count != 0) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = dropped_record_count;
  }
  return metadata;
}

static iree_status_t iree_hal_local_profile_recorder_write_dispatch_event_run(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_local_profile_dispatch_event_record_t* records,
    iree_host_size_t record_count, uint64_t dropped_record_count) {
  if (record_count == 0 && dropped_record_count == 0) return iree_ok_status();
  const iree_hal_local_profile_dispatch_event_record_t* first_record =
      record_count != 0 ? records : NULL;
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_dispatch_event_metadata(
          recorder, first_record, dropped_record_count);
  if (record_count == 0) {
    return iree_hal_profile_sink_write(recorder->options.sink, &metadata,
                                       /*iovec_count=*/0, /*iovecs=*/NULL);
  }

  iree_hal_profile_dispatch_event_t* events = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(recorder->host_allocator, record_count,
                                  sizeof(*events), (void**)&events));
  for (iree_host_size_t i = 0; i < record_count; ++i) {
    events[i] = records[i].event;
  }
  iree_const_byte_span_t iovec =
      iree_make_const_byte_span(events, record_count * sizeof(*events));
  iree_status_t status = iree_hal_profile_sink_write(
      recorder->options.sink, &metadata, /*iovec_count=*/1, &iovec);
  iree_allocator_free(recorder->host_allocator, events);
  return status;
}

static iree_status_t iree_hal_local_profile_recorder_write_dispatch_event_span(
    iree_hal_local_profile_recorder_t* recorder, iree_const_byte_span_t span,
    uint64_t* remaining_dropped_record_count) {
  IREE_ASSERT(span.data_length %
                  sizeof(iree_hal_local_profile_dispatch_event_record_t) ==
              0);
  const iree_hal_local_profile_dispatch_event_record_t* records =
      (const iree_hal_local_profile_dispatch_event_record_t*)span.data;
  const iree_host_size_t record_count =
      span.data_length / sizeof(iree_hal_local_profile_dispatch_event_record_t);
  iree_host_size_t run_start = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && run_start < record_count) {
    iree_host_size_t run_end = run_start + 1;
    while (run_end < record_count &&
           iree_hal_local_profile_dispatch_events_have_same_scope(
               &records[run_start], &records[run_end])) {
      ++run_end;
    }
    const uint64_t run_dropped_record_count = *remaining_dropped_record_count;
    *remaining_dropped_record_count = 0;
    status = iree_hal_local_profile_recorder_write_dispatch_event_run(
        recorder, &records[run_start], run_end - run_start,
        run_dropped_record_count);
    run_start = run_end;
  }
  return status;
}

static iree_status_t iree_hal_local_profile_recorder_write_dispatch_event_ring(
    iree_hal_local_profile_recorder_t* recorder,
    iree_hal_profile_event_ring_t* ring) {
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_profile_event_ring_snapshot(ring, &snapshot);
  iree_slim_mutex_unlock(&recorder->mutex);
  IREE_RETURN_IF_ERROR(status);

  if (snapshot.record_count == 0 && snapshot.dropped_record_count == 0) {
    return iree_ok_status();
  }

  uint64_t remaining_dropped_record_count = snapshot.dropped_record_count;
  for (iree_host_size_t i = 0;
       i < snapshot.record_span_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_local_profile_recorder_write_dispatch_event_span(
        recorder, snapshot.record_spans[i], &remaining_dropped_record_count);
  }
  if (iree_status_is_ok(status) && remaining_dropped_record_count != 0) {
    status = iree_hal_local_profile_recorder_write_dispatch_event_run(
        recorder, /*records=*/NULL, /*record_count=*/0,
        remaining_dropped_record_count);
  }
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&recorder->mutex);
    iree_hal_profile_event_ring_commit_snapshot(ring, &snapshot);
    iree_slim_mutex_unlock(&recorder->mutex);
  }
  return status;
}

static bool iree_hal_local_profile_queue_device_events_have_same_scope(
    const iree_hal_profile_queue_device_event_t* lhs,
    const iree_hal_profile_queue_device_event_t* rhs) {
  return lhs->stream_id == rhs->stream_id &&
         lhs->physical_device_ordinal == rhs->physical_device_ordinal &&
         lhs->queue_ordinal == rhs->queue_ordinal;
}

static iree_hal_profile_chunk_metadata_t
iree_hal_local_profile_recorder_queue_device_event_metadata(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_profile_queue_device_event_t* event,
    uint64_t dropped_record_count) {
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(
          recorder, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_DEVICE_EVENTS);
  if (event) {
    metadata.stream_id = event->stream_id;
    metadata.physical_device_ordinal = event->physical_device_ordinal;
    metadata.queue_ordinal = event->queue_ordinal;
  }
  if (dropped_record_count != 0) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = dropped_record_count;
  }
  return metadata;
}

static iree_status_t
iree_hal_local_profile_recorder_write_queue_device_event_run(
    iree_hal_local_profile_recorder_t* recorder,
    const iree_hal_profile_queue_device_event_t* events,
    iree_host_size_t event_count, uint64_t dropped_record_count) {
  if (event_count == 0 && dropped_record_count == 0) return iree_ok_status();
  const iree_hal_profile_queue_device_event_t* first_event =
      event_count != 0 ? events : NULL;
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_queue_device_event_metadata(
          recorder, first_event, dropped_record_count);
  iree_const_byte_span_t iovec = iree_make_const_byte_span(
      events, event_count * sizeof(iree_hal_profile_queue_device_event_t));
  return iree_hal_profile_sink_write(recorder->options.sink, &metadata,
                                     event_count != 0 ? 1 : 0,
                                     event_count != 0 ? &iovec : NULL);
}

static iree_status_t
iree_hal_local_profile_recorder_write_queue_device_event_span(
    iree_hal_local_profile_recorder_t* recorder, iree_const_byte_span_t span,
    uint64_t* remaining_dropped_record_count) {
  IREE_ASSERT(
      span.data_length % sizeof(iree_hal_profile_queue_device_event_t) == 0);
  const iree_hal_profile_queue_device_event_t* events =
      (const iree_hal_profile_queue_device_event_t*)span.data;
  const iree_host_size_t event_count =
      span.data_length / sizeof(iree_hal_profile_queue_device_event_t);
  iree_host_size_t run_start = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && run_start < event_count) {
    iree_host_size_t run_end = run_start + 1;
    while (run_end < event_count &&
           iree_hal_local_profile_queue_device_events_have_same_scope(
               &events[run_start], &events[run_end])) {
      ++run_end;
    }
    const uint64_t run_dropped_record_count = *remaining_dropped_record_count;
    *remaining_dropped_record_count = 0;
    status = iree_hal_local_profile_recorder_write_queue_device_event_run(
        recorder, &events[run_start], run_end - run_start,
        run_dropped_record_count);
    run_start = run_end;
  }
  return status;
}

static iree_status_t
iree_hal_local_profile_recorder_write_queue_device_event_ring(
    iree_hal_local_profile_recorder_t* recorder,
    iree_hal_profile_event_ring_t* ring) {
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_profile_event_ring_snapshot(ring, &snapshot);
  iree_slim_mutex_unlock(&recorder->mutex);
  IREE_RETURN_IF_ERROR(status);

  if (snapshot.record_count == 0 && snapshot.dropped_record_count == 0) {
    return iree_ok_status();
  }

  uint64_t remaining_dropped_record_count = snapshot.dropped_record_count;
  for (iree_host_size_t i = 0;
       i < snapshot.record_span_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_local_profile_recorder_write_queue_device_event_span(
        recorder, snapshot.record_spans[i], &remaining_dropped_record_count);
  }
  if (iree_status_is_ok(status) && remaining_dropped_record_count != 0) {
    status = iree_hal_local_profile_recorder_write_queue_device_event_run(
        recorder, /*events=*/NULL, /*event_count=*/0,
        remaining_dropped_record_count);
  }
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&recorder->mutex);
    iree_hal_profile_event_ring_commit_snapshot(ring, &snapshot);
    iree_slim_mutex_unlock(&recorder->mutex);
  }
  return status;
}

// Packs the fixed-stride ring slots in |snapshot| into variable-length counter
// sample records and writes them as one chunk.
static iree_status_t iree_hal_local_profile_recorder_write_counter_sample_ring(
    iree_hal_local_profile_recorder_t* recorder,
    iree_hal_profile_event_ring_t* ring) {
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_profile_event_ring_snapshot(ring, &snapshot);
  iree_slim_mutex_unlock(&recorder->mutex);
  IREE_RETURN_IF_ERROR(status);

  if (snapshot.record_count == 0 && snapshot.dropped_record_count == 0) {
    return iree_ok_status();
  }

  // Slots are fixed-stride; packed records are never larger than a slot.
  iree_host_size_t storage_capacity = 0;
  for (iree_host_size_t i = 0; i < snapshot.record_span_count; ++i) {
    storage_capacity += snapshot.record_spans[i].data_length;
  }
  uint8_t* storage = NULL;
  if (storage_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        recorder->host_allocator, storage_capacity, (void**)&storage));
  }
  iree_host_size_t storage_size = 0;
  for (iree_host_size_t i = 0; i < snapshot.record_span_count; ++i) {
    const iree_const_byte_span_t span = snapshot.record_spans[i];
    IREE_ASSERT(span.data_length % ring->record_size == 0);
    for (iree_host_size_t offset = 0; offset < span.data_length;
         offset += ring->record_size) {
      const iree_hal_profile_counter_sample_record_t* record =
          (const iree_hal_profile_counter_sample_record_t*)(span.data + offset);
      memcpy(storage + storage_size, record, record->record_length);
      storage_size += record->record_length;
    }
  }

  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(
          recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES);
  if (snapshot.dropped_record_count != 0) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = snapshot.dropped_record_count;
  }
  iree_const_byte_span_t iovec =
      iree_make_const_byte_span(storage, storage_size);
  status = iree_hal_profile_sink_write(recorder->options.sink, &metadata,
                                       storage_size != 0 ? 1 : 0,
                                       storage_size != 0 ? &iovec : NULL);
  iree_allocator_free(recorder->host_allocator, storage);
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&recorder->mutex);
    iree_hal_profile_event_ring_commit_snapshot(ring, &snapshot);
    iree_slim_mutex_unlock(&recorder->mutex);
  }
  return status;
}

static iree_status_t iree_hal_local_profile_recorder_flush_records(
    iree_hal_local_profile_recorder_t* recorder) {
  iree_slim_mutex_lock(&recorder->flush_mutex);
  iree_status_t status =
      iree_hal_local_profile_recorder_write_dispatch_event_ring(
          recorder, &recorder->dispatch_event_ring);
  if (iree_status_is_ok(status)) {
    // Written after dispatch events so samples follow the events they
    // reference.
    status = iree_hal_local_profile_recorder_write_counter_sample_ring(
        recorder, &recorder->counter_sample_ring);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_event_ring(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS,
        &recorder->queue_event_ring);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_queue_device_event_ring(
        recorder, &recorder->queue_device_event_ring);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_event_ring(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_HOST_EXECUTION_EVENTS,
        &recorder->host_execution_event_ring);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_event_ring(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_REGION_EVENTS,
        &recorder->command_region_event_ring);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_local_profile_recorder_write_event_ring(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_MEMORY_EVENTS,
        &recorder->memory_event_ring);
  }
  iree_slim_mutex_unlock(&recorder->flush_mutex);
  return status;
}

iree_status_t iree_hal_local_profile_recorder_write_clock_correlations(
    iree_hal_local_profile_recorder_t* recorder, iree_host_size_t record_count,
    const iree_hal_profile_clock_correlation_record_t* records) {
  if (!recorder || !recorder->active || record_count == 0) {
    return iree_ok_status();
  }
  if (IREE_UNLIKELY(!records)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "local profiling clock correlation records are required");
  }
  return iree_hal_local_profile_recorder_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_CLOCK_CORRELATIONS, records,
      record_count, sizeof(*records));
}

iree_status_t iree_hal_local_profile_recorder_flush(
    iree_hal_local_profile_recorder_t* recorder) {
  if (!recorder || !recorder->active) return iree_ok_status();
  return iree_hal_local_profile_recorder_flush_records(recorder);
}

iree_status_t iree_hal_local_profile_recorder_end(
    iree_hal_local_profile_recorder_t* recorder) {
  if (!recorder || !recorder->active) return iree_ok_status();

  iree_status_t status =
      iree_hal_local_profile_recorder_flush_records(recorder);
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_local_profile_recorder_metadata(
          recorder, IREE_HAL_PROFILE_CONTENT_TYPE_SESSION);
  status = iree_status_join(
      status, iree_hal_profile_sink_end_session(
                  recorder->options.sink, &metadata, iree_status_code(status)));
  recorder->active = false;
  return status;
}
