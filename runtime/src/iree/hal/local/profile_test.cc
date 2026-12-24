// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/profile.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "iree/hal/api.h"
#include "iree/hal/local/local_executable.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::local {
namespace {

struct RecordingProfileSink {
  // HAL resource header for the sink.
  iree_hal_resource_t resource;

  // Number of begin-session callbacks observed.
  int begin_count = 0;

  // Number of write callbacks observed.
  int write_count = 0;

  // Number of end-session callbacks observed.
  int end_count = 0;

  // Status code returned from begin_session, or OK for success.
  iree_status_code_t fail_begin_session_status_code = IREE_STATUS_OK;

  // Content type whose write callback should fail, or empty when disabled.
  iree_string_view_t fail_write_content_type = iree_string_view_empty();

  // Number of matching write callbacks that should fail.
  int fail_write_remaining = 0;

  // Status code returned from matching write callbacks.
  iree_status_code_t fail_write_status_code = IREE_STATUS_OK;

  // Status code returned from end_session, or OK for success.
  iree_status_code_t fail_end_session_status_code = IREE_STATUS_OK;

  // Session identifier observed at begin.
  uint64_t session_id = 0;

  // Status code observed by the most recent end_session callback.
  iree_status_code_t observed_end_session_status_code = IREE_STATUS_OK;

  // Device records copied from metadata chunks.
  std::vector<iree_hal_profile_device_record_t> device_records;

  // Queue records copied from metadata chunks.
  std::vector<iree_hal_profile_queue_record_t> queue_records;

  // Executable records copied from metadata chunks.
  std::vector<iree_hal_profile_executable_record_t> executable_records;

  // Executable function records copied from metadata chunks.
  std::vector<iree_hal_profile_executable_function_record_t>
      executable_function_records;

  // Executable function names copied from trailing packed record data.
  std::vector<std::string> executable_function_names;

  // Queue event records copied from data chunks.
  std::vector<iree_hal_profile_queue_event_t> queue_events;

  // Dispatch event records copied from data chunks.
  std::vector<iree_hal_profile_dispatch_event_t> dispatch_events;

  // Queue device event records copied from data chunks.
  std::vector<iree_hal_profile_queue_device_event_t> queue_device_events;

  // Clock correlation records copied from data chunks.
  std::vector<iree_hal_profile_clock_correlation_record_t> clock_correlations;

  // Host execution event records copied from data chunks.
  std::vector<iree_hal_profile_host_execution_event_t> host_execution_events;

  // Memory event records copied from data chunks.
  std::vector<iree_hal_profile_memory_event_t> memory_events;

  // Counter set records copied from metadata chunks.
  std::vector<iree_hal_profile_counter_set_record_t> counter_set_records;

  // Counter set names copied from trailing packed record data.
  std::vector<std::string> counter_set_names;

  // Counter records copied from metadata chunks.
  std::vector<iree_hal_profile_counter_record_t> counter_records;

  // Counter "block/name/description" strings from trailing packed data.
  std::vector<std::string> counter_strings;

  // Counter sample records copied from data chunks.
  std::vector<iree_hal_profile_counter_sample_record_t> counter_samples;

  // Counter sample values copied from trailing packed record data.
  std::vector<std::vector<uint64_t>> counter_sample_values;

  // Number of counter sample chunks written.
  int counter_sample_chunk_count = 0;

  // Dropped queue event records reported by truncated chunks.
  uint64_t dropped_queue_event_count = 0;

  // Dropped dispatch event records reported by truncated chunks.
  uint64_t dropped_dispatch_event_count = 0;

  // Dropped queue device event records reported by truncated chunks.
  uint64_t dropped_queue_device_event_count = 0;

  // Dropped host execution event records reported by truncated chunks.
  uint64_t dropped_host_execution_event_count = 0;

  // Dropped memory event records reported by truncated chunks.
  uint64_t dropped_memory_event_count = 0;
};

static RecordingProfileSink* RecordingProfileSinkCast(
    iree_hal_profile_sink_t* sink) {
  return reinterpret_cast<RecordingProfileSink*>(sink);
}

static void RecordingProfileSinkDestroy(iree_hal_profile_sink_t* sink) {
  (void)sink;
}

static iree_status_t RecordingProfileSinkBeginSession(
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata) {
  RecordingProfileSink* test_sink = RecordingProfileSinkCast(sink);
  EXPECT_EQ(0, test_sink->begin_count);
  EXPECT_EQ(0, test_sink->end_count);
  EXPECT_TRUE(iree_string_view_equal(metadata->content_type,
                                     IREE_HAL_PROFILE_CONTENT_TYPE_SESSION));
  ++test_sink->begin_count;
  test_sink->session_id = metadata->session_id;
  if (test_sink->fail_begin_session_status_code != IREE_STATUS_OK) {
    return iree_make_status(test_sink->fail_begin_session_status_code,
                            "injected profile sink begin_session failure");
  }
  return iree_ok_status();
}

template <typename T>
static iree_status_t CopyProfileRecords(iree_const_byte_span_t iovec,
                                        std::vector<T>* out_records) {
  if (iovec.data_length % sizeof(T) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "misaligned profile record chunk");
  }
  const auto* records = reinterpret_cast<const T*>(iovec.data);
  const iree_host_size_t record_count = iovec.data_length / sizeof(T);
  for (iree_host_size_t i = 0; i < record_count; ++i) {
    EXPECT_EQ(sizeof(T), records[i].record_length);
    out_records->push_back(records[i]);
  }
  return iree_ok_status();
}

static iree_status_t CopyExecutableFunctionProfileRecords(
    iree_const_byte_span_t iovec,
    std::vector<iree_hal_profile_executable_function_record_t>* out_records,
    std::vector<std::string>* out_names) {
  iree_host_size_t offset = 0;
  while (offset < iovec.data_length) {
    const iree_host_size_t remaining_length = iovec.data_length - offset;
    if (remaining_length <
        sizeof(iree_hal_profile_executable_function_record_t)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "truncated executable function record");
    }
    const auto* record =
        reinterpret_cast<const iree_hal_profile_executable_function_record_t*>(
            iovec.data + offset);
    if (record->record_length < sizeof(*record) ||
        record->record_length > remaining_length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid executable function record length");
    }
    if (record->name_length > record->record_length - sizeof(*record)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid executable function name length");
    }
    out_records->push_back(*record);
    out_names->emplace_back(
        reinterpret_cast<const char*>(iovec.data + offset + sizeof(*record)),
        record->name_length);
    offset += record->record_length;
  }
  return iree_ok_status();
}

// Iterates variable-length records of type T in |iovec|, calling
// |fn(record, trailing_data, trailing_length)| for each.
template <typename T, typename Fn>
static iree_status_t ForEachPackedProfileRecord(iree_const_byte_span_t iovec,
                                                Fn fn) {
  iree_host_size_t offset = 0;
  while (offset < iovec.data_length) {
    const iree_host_size_t remaining_length = iovec.data_length - offset;
    if (remaining_length < sizeof(T)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "truncated packed profile record");
    }
    T record;
    memcpy(&record, iovec.data + offset, sizeof(record));
    if (record.record_length < sizeof(record) ||
        record.record_length > remaining_length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid packed profile record length");
    }
    IREE_RETURN_IF_ERROR(fn(record, iovec.data + offset + sizeof(record),
                            record.record_length - sizeof(record)));
    offset += record.record_length;
  }
  return iree_ok_status();
}

static iree_status_t RecordingProfileSinkWrite(
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata,
    iree_host_size_t iovec_count, const iree_const_byte_span_t* iovecs) {
  RecordingProfileSink* test_sink = RecordingProfileSinkCast(sink);
  EXPECT_EQ(1, test_sink->begin_count);
  EXPECT_EQ(0, test_sink->end_count);
  EXPECT_EQ(test_sink->session_id, metadata->session_id);
  ++test_sink->write_count;

  if (test_sink->fail_write_remaining != 0 &&
      iree_string_view_equal(metadata->content_type,
                             test_sink->fail_write_content_type)) {
    --test_sink->fail_write_remaining;
    return iree_make_status(test_sink->fail_write_status_code,
                            "injected profile sink write failure");
  }

  if (metadata->dropped_record_count != 0) {
    EXPECT_TRUE(iree_all_bits_set(metadata->flags,
                                  IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED));
  }
  if (iovec_count > 2) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected at most two profile chunk iovecs");
  }

  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->device_records));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->queue_records));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->executable_records));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(
          metadata->content_type,
          IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(CopyExecutableFunctionProfileRecords(
          iovecs[i], &test_sink->executable_function_records,
          &test_sink->executable_function_names));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS)) {
    test_sink->dropped_queue_event_count += metadata->dropped_record_count;
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->queue_events));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS)) {
    test_sink->dropped_dispatch_event_count += metadata->dropped_record_count;
    EXPECT_NE(UINT32_MAX, metadata->physical_device_ordinal);
    EXPECT_NE(UINT32_MAX, metadata->queue_ordinal);
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->dispatch_events));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(
          metadata->content_type,
          IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_DEVICE_EVENTS)) {
    test_sink->dropped_queue_device_event_count +=
        metadata->dropped_record_count;
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->queue_device_events));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(
          metadata->content_type,
          IREE_HAL_PROFILE_CONTENT_TYPE_CLOCK_CORRELATIONS)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->clock_correlations));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(
          metadata->content_type,
          IREE_HAL_PROFILE_CONTENT_TYPE_HOST_EXECUTION_EVENTS)) {
    test_sink->dropped_host_execution_event_count +=
        metadata->dropped_record_count;
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->host_execution_events));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SETS)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          ForEachPackedProfileRecord<iree_hal_profile_counter_set_record_t>(
              iovecs[i],
              [&](const iree_hal_profile_counter_set_record_t& record,
                  const uint8_t* trailing, iree_host_size_t trailing_length) {
                if (record.name_length > trailing_length) {
                  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                          "invalid counter set name length");
                }
                test_sink->counter_set_records.push_back(record);
                test_sink->counter_set_names.emplace_back(
                    reinterpret_cast<const char*>(trailing),
                    record.name_length);
                return iree_ok_status();
              }));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_COUNTERS)) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          ForEachPackedProfileRecord<iree_hal_profile_counter_record_t>(
              iovecs[i],
              [&](const iree_hal_profile_counter_record_t& record,
                  const uint8_t* trailing, iree_host_size_t trailing_length) {
                const iree_host_size_t string_length =
                    (iree_host_size_t)record.block_name_length +
                    record.name_length + record.description_length;
                if (string_length > trailing_length) {
                  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                          "invalid counter string lengths");
                }
                const char* chars = reinterpret_cast<const char*>(trailing);
                std::string block(chars, record.block_name_length);
                std::string name(chars + record.block_name_length,
                                 record.name_length);
                std::string description(
                    chars + record.block_name_length + record.name_length,
                    record.description_length);
                test_sink->counter_records.push_back(record);
                test_sink->counter_strings.push_back(block + "/" + name + "/" +
                                                     description);
                return iree_ok_status();
              }));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES)) {
    ++test_sink->counter_sample_chunk_count;
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          ForEachPackedProfileRecord<iree_hal_profile_counter_sample_record_t>(
              iovecs[i],
              [&](const iree_hal_profile_counter_sample_record_t& record,
                  const uint8_t* trailing, iree_host_size_t trailing_length) {
                if ((iree_host_size_t)record.sample_value_count *
                        sizeof(uint64_t) !=
                    trailing_length) {
                  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                          "invalid counter sample value count");
                }
                std::vector<uint64_t> values(record.sample_value_count);
                if (!values.empty()) {
                  memcpy(values.data(), trailing, trailing_length);
                }
                test_sink->counter_samples.push_back(record);
                test_sink->counter_sample_values.push_back(std::move(values));
                return iree_ok_status();
              }));
    }
    return iree_ok_status();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_MEMORY_EVENTS)) {
    test_sink->dropped_memory_event_count += metadata->dropped_record_count;
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      IREE_RETURN_IF_ERROR(
          CopyProfileRecords(iovecs[i], &test_sink->memory_events));
    }
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unexpected profile chunk content type");
}

static iree_status_t RecordingProfileSinkEndSession(
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata,
    iree_status_code_t session_status_code) {
  RecordingProfileSink* test_sink = RecordingProfileSinkCast(sink);
  EXPECT_EQ(1, test_sink->begin_count);
  EXPECT_TRUE(iree_string_view_equal(metadata->content_type,
                                     IREE_HAL_PROFILE_CONTENT_TYPE_SESSION));
  ++test_sink->end_count;
  test_sink->observed_end_session_status_code = session_status_code;
  if (test_sink->fail_end_session_status_code != IREE_STATUS_OK) {
    return iree_make_status(test_sink->fail_end_session_status_code,
                            "injected profile sink end_session failure");
  }
  return iree_ok_status();
}

static const iree_hal_profile_sink_vtable_t kRecordingProfileSinkVTable = {
    /*.destroy=*/RecordingProfileSinkDestroy,
    /*.begin_session=*/RecordingProfileSinkBeginSession,
    /*.write=*/RecordingProfileSinkWrite,
    /*.end_session=*/RecordingProfileSinkEndSession,
};

static void RecordingProfileSinkInitialize(RecordingProfileSink* sink) {
  iree_hal_resource_initialize(&kRecordingProfileSinkVTable, &sink->resource);
}

static iree_hal_profile_sink_t* RecordingProfileSinkAsBase(
    RecordingProfileSink* sink) {
  return reinterpret_cast<iree_hal_profile_sink_t*>(sink);
}

static iree_hal_profile_device_record_t MakeDeviceRecord(uint32_t queue_count) {
  iree_hal_profile_device_record_t record =
      iree_hal_profile_device_record_default();
  record.physical_device_ordinal = 0;
  record.queue_count = queue_count;
  return record;
}

static iree_hal_profile_queue_record_t MakeQueueRecord(uint32_t queue_ordinal) {
  iree_hal_profile_queue_record_t record =
      iree_hal_profile_queue_record_default();
  record.physical_device_ordinal = 0;
  record.queue_ordinal = queue_ordinal;
  record.stream_id = queue_ordinal + 1;
  return record;
}

typedef struct FakeLocalExecutable {
  iree_hal_local_executable_t base;
} FakeLocalExecutable;

static void FakeLocalExecutableDestroy(iree_hal_executable_t* executable) {
  (void)executable;
}

static iree_host_size_t FakeLocalExecutableFunctionCount(
    iree_hal_executable_t* executable) {
  (void)executable;
  return 2;
}

static iree_status_t FakeLocalExecutableFunctionInfo(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t* out_info) {
  (void)executable;
  memset(out_info, 0, sizeof(*out_info));
  switch (function.value) {
    case 0:
      out_info->name = IREE_SV("dispatch_a");
      out_info->constant_count = 1;
      out_info->binding_count = 2;
      out_info->parameter_count = 3;
      out_info->workgroup_size[0] = 4;
      out_info->workgroup_size[1] = 5;
      out_info->workgroup_size[2] = 6;
      return iree_ok_status();
    case 1:
      out_info->name = IREE_SV("dispatch_b");
      out_info->workgroup_size[0] = 1;
      out_info->workgroup_size[1] = 1;
      out_info->workgroup_size[2] = 1;
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "function ordinal out of range");
  }
}

static iree_status_t FakeLocalExecutableFunctionParameters(
    iree_hal_executable_t* executable,
    iree_hal_executable_function_t function_ordinal, iree_host_size_t capacity,
    iree_hal_executable_function_parameter_t* out_parameters) {
  (void)executable;
  (void)function_ordinal;
  (void)capacity;
  (void)out_parameters;
  return iree_ok_status();
}

static iree_status_t FakeLocalExecutableLookupFunctionByName(
    iree_hal_executable_t* executable, iree_string_view_t name,
    iree_hal_executable_function_t* out_function_ordinal) {
  (void)executable;
  if (iree_string_view_equal(name, IREE_SV("dispatch_a"))) {
    *out_function_ordinal = iree_hal_executable_function_from_index(0);
    return iree_ok_status();
  }
  if (iree_string_view_equal(name, IREE_SV("dispatch_b"))) {
    *out_function_ordinal = iree_hal_executable_function_from_index(1);
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND, "function not found");
}

static iree_status_t FakeLocalExecutableIssueCall(
    iree_hal_local_executable_t* executable, iree_host_size_t ordinal,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const iree_hal_executable_workgroup_state_v0_t* workgroup_state,
    uint32_t worker_id) {
  (void)executable;
  (void)ordinal;
  (void)dispatch_state;
  (void)workgroup_state;
  (void)worker_id;
  return iree_ok_status();
}

static const iree_hal_local_executable_vtable_t kFakeLocalExecutableVTable = {
    {
        FakeLocalExecutableDestroy,
        FakeLocalExecutableFunctionCount,
        FakeLocalExecutableFunctionInfo,
        FakeLocalExecutableFunctionParameters,
        FakeLocalExecutableLookupFunctionByName,
    },
    FakeLocalExecutableIssueCall,
};

class LocalProfileRecorderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    RecordingProfileSinkInitialize(&sink_);
    device_record_ = MakeDeviceRecord(1);
    queue_record_ = MakeQueueRecord(0);
    recorder_options_.name = IREE_SV("local-test");
    recorder_options_.session_id = 42;
    recorder_options_.device_record_count = 1;
    recorder_options_.device_records = &device_record_;
    recorder_options_.queue_record_count = 1;
    recorder_options_.queue_records = &queue_record_;
    recorder_options_.dispatch_event_capacity = 4;
    recorder_options_.queue_event_capacity = 4;
    recorder_options_.queue_device_event_capacity = 4;
    recorder_options_.host_execution_event_capacity = 4;
    recorder_options_.memory_event_capacity = 4;
  }

  void TearDown() override {
    if (recorder_) {
      IREE_EXPECT_OK(iree_hal_local_profile_recorder_end(recorder_));
      iree_hal_local_profile_recorder_destroy(recorder_);
    }
  }

  iree_hal_device_profiling_options_t MakeProfilingOptions(
      iree_hal_device_profiling_data_families_t data_families) {
    iree_hal_device_profiling_options_t options = {0};
    options.data_families = data_families;
    options.sink = RecordingProfileSinkAsBase(&sink_);
    return options;
  }

  iree_status_t Create(
      iree_hal_device_profiling_data_families_t data_families) {
    iree_hal_device_profiling_options_t options =
        MakeProfilingOptions(data_families);
    return iree_hal_local_profile_recorder_create(
        &recorder_options_, &options, iree_allocator_system(), &recorder_);
  }

  iree_hal_local_profile_queue_scope_t QueueScope() {
    iree_hal_local_profile_queue_scope_t scope =
        iree_hal_local_profile_queue_scope_default();
    scope.physical_device_ordinal = queue_record_.physical_device_ordinal;
    scope.queue_ordinal = queue_record_.queue_ordinal;
    scope.stream_id = queue_record_.stream_id;
    return scope;
  }

  RecordingProfileSink sink_;
  iree_hal_profile_device_record_t device_record_;
  iree_hal_profile_queue_record_t queue_record_;
  iree_hal_local_profile_recorder_options_t recorder_options_ = {};
  iree_hal_local_profile_recorder_t* recorder_ = nullptr;
};

TEST_F(LocalProfileRecorderTest, NoneCreatesNoRecorder) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_NONE));
  EXPECT_EQ(nullptr, recorder_);
  EXPECT_EQ(0, sink_.begin_count);
}

TEST_F(LocalProfileRecorderTest, BeginWritesMetadata) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));
  EXPECT_NE(nullptr, recorder_);
  EXPECT_EQ(1, sink_.begin_count);
  EXPECT_EQ(2, sink_.write_count);
  ASSERT_EQ(1u, sink_.device_records.size());
  ASSERT_EQ(1u, sink_.queue_records.size());
  EXPECT_EQ(0u, sink_.device_records[0].physical_device_ordinal);
  EXPECT_EQ(0u, sink_.queue_records[0].queue_ordinal);
}

TEST_F(LocalProfileRecorderTest, RejectsUnsupportedDataFamily) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      Create(IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS));
}

TEST_F(LocalProfileRecorderTest, ProducerFamilyAppendsDispatchEvents) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS));

  iree_hal_local_profile_dispatch_event_info_t event_info =
      iree_hal_local_profile_dispatch_event_info_default();
  event_info.flags = IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_INDIRECT_PARAMETERS;
  event_info.scope = QueueScope();
  event_info.submission_id = 7;
  event_info.command_buffer_id = 8;
  event_info.executable_id = 9;
  event_info.command_index = 10;
  event_info.function_ordinal = 11;
  event_info.workgroup_size[0] = 4;
  event_info.workgroup_size[1] = 5;
  event_info.workgroup_size[2] = 6;
  event_info.start_tick = 1000;
  event_info.end_tick = 1200;
  uint64_t event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_dispatch_event(
      recorder_, &event_info, &event_id));
  EXPECT_NE(0u, event_id);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.dispatch_events.size());
  const iree_hal_profile_dispatch_event_t& recorded_event =
      sink_.dispatch_events[0];
  EXPECT_EQ(event_id, recorded_event.event_id);
  EXPECT_EQ(IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_INDIRECT_PARAMETERS,
            recorded_event.flags);
  EXPECT_EQ(7u, recorded_event.submission_id);
  EXPECT_EQ(8u, recorded_event.command_buffer_id);
  EXPECT_EQ(9u, recorded_event.executable_id);
  EXPECT_EQ(10u, recorded_event.command_index);
  EXPECT_EQ(11u, recorded_event.function_ordinal);
  EXPECT_EQ(4u, recorded_event.workgroup_size[0]);
  EXPECT_EQ(5u, recorded_event.workgroup_size[1]);
  EXPECT_EQ(6u, recorded_event.workgroup_size[2]);
  EXPECT_EQ(1000u, recorded_event.start_tick);
  EXPECT_EQ(1200u, recorded_event.end_tick);
}

TEST_F(LocalProfileRecorderTest, FullDispatchRingAutoFlushes) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  recorder_options_.dispatch_event_capacity = 1;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS));

  iree_hal_local_profile_dispatch_event_info_t event_info =
      iree_hal_local_profile_dispatch_event_info_default();
  event_info.scope = QueueScope();
  event_info.submission_id = 7;
  event_info.command_buffer_id = 8;
  event_info.executable_id = 9;
  event_info.command_index = 10;
  event_info.function_ordinal = 11;
  event_info.workgroup_size[0] = 4;
  event_info.start_tick = 1000;
  event_info.end_tick = 1200;
  uint64_t first_event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_dispatch_event(
      recorder_, &event_info, &first_event_id));
  EXPECT_NE(0u, first_event_id);

  event_info.submission_id = 12;
  event_info.start_tick = 1300;
  event_info.end_tick = 1500;
  uint64_t second_event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_dispatch_event(
      recorder_, &event_info, &second_event_id));
  EXPECT_NE(0u, second_event_id);
  EXPECT_NE(first_event_id, second_event_id);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(2u, sink_.dispatch_events.size());
  EXPECT_EQ(first_event_id, sink_.dispatch_events[0].event_id);
  EXPECT_EQ(7u, sink_.dispatch_events[0].submission_id);
  EXPECT_EQ(second_event_id, sink_.dispatch_events[1].event_id);
  EXPECT_EQ(12u, sink_.dispatch_events[1].submission_id);
  EXPECT_EQ(0u, sink_.dropped_dispatch_event_count);
}

TEST_F(LocalProfileRecorderTest, DispatchAutoFlushFailurePreservesRecords) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  recorder_options_.dispatch_event_capacity = 1;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS));

  iree_hal_local_profile_dispatch_event_info_t event_info =
      iree_hal_local_profile_dispatch_event_info_default();
  event_info.scope = QueueScope();
  event_info.submission_id = 7;
  event_info.command_buffer_id = 8;
  event_info.executable_id = 9;
  event_info.command_index = 10;
  event_info.function_ordinal = 11;
  event_info.workgroup_size[0] = 4;
  event_info.start_tick = 1000;
  event_info.end_tick = 1200;
  uint64_t first_event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_dispatch_event(
      recorder_, &event_info, &first_event_id));

  sink_.fail_write_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS;
  sink_.fail_write_remaining = 1;
  sink_.fail_write_status_code = IREE_STATUS_UNAVAILABLE;
  event_info.submission_id = 12;
  event_info.start_tick = 1300;
  event_info.end_tick = 1500;
  uint64_t second_event_id = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_local_profile_recorder_append_dispatch_event(
                            recorder_, &event_info, &second_event_id));
  EXPECT_EQ(0u, second_event_id);
  EXPECT_TRUE(sink_.dispatch_events.empty());
  EXPECT_EQ(0u, sink_.dropped_dispatch_event_count);

  sink_.fail_write_content_type = iree_string_view_empty();
  sink_.fail_write_remaining = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_dispatch_event(
      recorder_, &event_info, &second_event_id));
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(2u, sink_.dispatch_events.size());
  EXPECT_EQ(first_event_id, sink_.dispatch_events[0].event_id);
  EXPECT_EQ(second_event_id, sink_.dispatch_events[1].event_id);
  EXPECT_EQ(0u, sink_.dropped_dispatch_event_count);
}

TEST_F(LocalProfileRecorderTest, ProducerFamilyAppendsQueueDeviceEvents) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS));

  iree_hal_local_profile_queue_device_event_info_t event_info =
      iree_hal_local_profile_queue_device_event_info_default();
  event_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH;
  event_info.flags = IREE_HAL_PROFILE_QUEUE_EVENT_FLAG_SOFTWARE_DEFERRED;
  event_info.scope = QueueScope();
  event_info.submission_id = 7;
  event_info.command_buffer_id = 8;
  event_info.allocation_id = 9;
  event_info.operation_count = 1;
  event_info.payload_length = 64;
  event_info.start_tick = 1000;
  event_info.end_tick = 1200;
  uint64_t event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_queue_device_event(
      recorder_, &event_info, &event_id));
  EXPECT_NE(0u, event_id);

  iree_hal_profile_clock_correlation_record_t correlation =
      iree_hal_profile_clock_correlation_record_default();
  correlation.flags =
      IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_DEVICE_TICK |
      IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_CPU_TIMESTAMP;
  correlation.physical_device_ordinal = QueueScope().physical_device_ordinal;
  correlation.sample_id = 1;
  correlation.device_tick = 1000;
  correlation.host_cpu_timestamp_ns = 5000;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_write_clock_correlations(
      recorder_, 1, &correlation));

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.queue_device_events.size());
  const iree_hal_profile_queue_device_event_t& recorded_event =
      sink_.queue_device_events[0];
  EXPECT_EQ(event_id, recorded_event.event_id);
  EXPECT_EQ(IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH, recorded_event.type);
  EXPECT_EQ(IREE_HAL_PROFILE_QUEUE_EVENT_FLAG_SOFTWARE_DEFERRED,
            recorded_event.flags);
  EXPECT_EQ(7u, recorded_event.submission_id);
  EXPECT_EQ(8u, recorded_event.command_buffer_id);
  EXPECT_EQ(9u, recorded_event.allocation_id);
  EXPECT_EQ(1u, recorded_event.operation_count);
  EXPECT_EQ(64u, recorded_event.payload_length);
  EXPECT_EQ(1000u, recorded_event.start_tick);
  EXPECT_EQ(1200u, recorded_event.end_tick);
  ASSERT_EQ(1u, sink_.clock_correlations.size());
  EXPECT_EQ(1u, sink_.clock_correlations[0].sample_id);
  EXPECT_EQ(1000u, sink_.clock_correlations[0].device_tick);
}

TEST_F(LocalProfileRecorderTest, FullQueueDeviceRingAutoFlushes) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS;
  recorder_options_.queue_device_event_capacity = 1;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_DEVICE_QUEUE_EVENTS));

  iree_hal_local_profile_queue_device_event_info_t event_info =
      iree_hal_local_profile_queue_device_event_info_default();
  event_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH;
  event_info.scope = QueueScope();
  event_info.submission_id = 7;
  event_info.operation_count = 1;
  event_info.start_tick = 1000;
  event_info.end_tick = 1200;
  uint64_t first_event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_queue_device_event(
      recorder_, &event_info, &first_event_id));
  EXPECT_NE(0u, first_event_id);

  event_info.submission_id = 12;
  event_info.start_tick = 1300;
  event_info.end_tick = 1500;
  uint64_t second_event_id = 0;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_queue_device_event(
      recorder_, &event_info, &second_event_id));
  EXPECT_NE(0u, second_event_id);
  EXPECT_NE(first_event_id, second_event_id);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(2u, sink_.queue_device_events.size());
  EXPECT_EQ(first_event_id, sink_.queue_device_events[0].event_id);
  EXPECT_EQ(7u, sink_.queue_device_events[0].submission_id);
  EXPECT_EQ(second_event_id, sink_.queue_device_events[1].event_id);
  EXPECT_EQ(12u, sink_.queue_device_events[1].submission_id);
  EXPECT_EQ(0u, sink_.dropped_queue_device_event_count);
}

TEST_F(LocalProfileRecorderTest, RejectsCaptureFilter) {
  iree_hal_device_profiling_options_t options =
      MakeProfilingOptions(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS);
  options.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL;
  options.capture_filter.queue_ordinal = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_local_profile_recorder_create(
          &recorder_options_, &options, iree_allocator_system(), &recorder_));
}

TEST_F(LocalProfileRecorderTest,
       AcceptsCaptureFilterForProducerDispatchEvents) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  iree_hal_device_profiling_options_t options =
      MakeProfilingOptions(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS);
  options.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN;
  options.capture_filter.executable_function_pattern = IREE_SV("dispatch_*");
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_create(
      &recorder_options_, &options, iree_allocator_system(), &recorder_));
}

TEST_F(LocalProfileRecorderTest,
       RejectsCaptureFilterWhenLocalQueueEventsAreRequested) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  iree_hal_device_profiling_options_t options =
      MakeProfilingOptions(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS |
                           IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS);
  options.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_QUEUE_ORDINAL;
  options.capture_filter.queue_ordinal = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_local_profile_recorder_create(
          &recorder_options_, &options, iree_allocator_system(), &recorder_));
}

TEST_F(LocalProfileRecorderTest, RecordsExecutableMetadataOnce) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA));

  FakeLocalExecutable executable;
  iree_hal_local_executable_initialize(
      &kFakeLocalExecutableVTable, iree_allocator_system(), &executable.base);
  iree_hal_executable_t* base_executable =
      reinterpret_cast<iree_hal_executable_t*>(&executable.base);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_record_executable(
      recorder_, base_executable));
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_record_executable(
      recorder_, base_executable));

  ASSERT_EQ(1u, sink_.executable_records.size());
  ASSERT_EQ(2u, sink_.executable_function_records.size());
  EXPECT_EQ(2u, sink_.executable_records[0].function_count);
  EXPECT_EQ(sink_.executable_records[0].executable_id,
            sink_.executable_function_records[0].executable_id);
  EXPECT_EQ("dispatch_a", sink_.executable_function_names[0]);
  EXPECT_EQ("dispatch_b", sink_.executable_function_names[1]);

  iree_hal_local_executable_deinitialize(&executable.base);
}

TEST_F(LocalProfileRecorderTest, RecordsExecutableMetadataWithExplicitId) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA));

  FakeLocalExecutable executable;
  iree_hal_local_executable_initialize(
      &kFakeLocalExecutableVTable, iree_allocator_system(), &executable.base);
  iree_hal_executable_t* base_executable =
      reinterpret_cast<iree_hal_executable_t*>(&executable.base);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_record_executable_with_id(
      recorder_, base_executable, 42));
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_record_executable_with_id(
      recorder_, base_executable, 42));

  ASSERT_EQ(1u, sink_.executable_records.size());
  ASSERT_EQ(2u, sink_.executable_function_records.size());
  EXPECT_EQ(42u, sink_.executable_records[0].executable_id);
  EXPECT_EQ(42u, sink_.executable_function_records[0].executable_id);
  EXPECT_EQ("dispatch_a", sink_.executable_function_names[0]);
  EXPECT_EQ("dispatch_b", sink_.executable_function_names[1]);

  iree_hal_local_executable_deinitialize(&executable.base);
}

TEST_F(LocalProfileRecorderTest, HostExecutionEnablesExecutableMetadata) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS));
  EXPECT_TRUE(iree_hal_local_profile_recorder_is_enabled(
      recorder_, IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA));

  FakeLocalExecutable executable;
  iree_hal_local_executable_initialize(
      &kFakeLocalExecutableVTable, iree_allocator_system(), &executable.base);
  iree_hal_executable_t* base_executable =
      reinterpret_cast<iree_hal_executable_t*>(&executable.base);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_record_executable(
      recorder_, base_executable));

  ASSERT_EQ(1u, sink_.executable_records.size());
  ASSERT_EQ(2u, sink_.executable_function_records.size());
  EXPECT_EQ("dispatch_a", sink_.executable_function_names[0]);
  EXPECT_EQ("dispatch_b", sink_.executable_function_names[1]);

  iree_hal_local_executable_deinitialize(&executable.base);
}

TEST_F(LocalProfileRecorderTest, SinkBeginFailurePropagates) {
  sink_.fail_begin_session_status_code = IREE_STATUS_RESOURCE_EXHAUSTED;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));
  EXPECT_EQ(1, sink_.begin_count);
  EXPECT_EQ(0, sink_.end_count);
}

TEST_F(LocalProfileRecorderTest, MetadataWriteFailureEndsSession) {
  sink_.fail_write_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES;
  sink_.fail_write_remaining = 1;
  sink_.fail_write_status_code = IREE_STATUS_UNAVAILABLE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));
  EXPECT_EQ(1, sink_.begin_count);
  EXPECT_EQ(1, sink_.end_count);
  EXPECT_EQ(IREE_STATUS_UNAVAILABLE, sink_.observed_end_session_status_code);
}

TEST_F(LocalProfileRecorderTest, AppendsAndFlushesQueueAndHostEvents) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS |
                        IREE_HAL_DEVICE_PROFILING_DATA_HOST_EXECUTION_EVENTS));

  iree_hal_local_profile_queue_event_info_t queue_info =
      iree_hal_local_profile_queue_event_info_default();
  queue_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH;
  queue_info.dependency_strategy =
      IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_INLINE;
  queue_info.scope = QueueScope();
  queue_info.host_time_ns = 100;
  queue_info.ready_host_time_ns = 105;
  queue_info.submission_id = 7;
  queue_info.wait_count = 1;
  queue_info.signal_count = 1;
  queue_info.operation_count = 1;
  uint64_t queue_event_id = 0;
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     &queue_event_id);
  EXPECT_NE(0u, queue_event_id);

  iree_hal_local_profile_host_execution_event_info_t host_info =
      iree_hal_local_profile_host_execution_event_info_default();
  host_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH;
  host_info.status_code = IREE_STATUS_OK;
  host_info.scope = QueueScope();
  host_info.submission_id = queue_info.submission_id;
  host_info.executable_id = 5;
  host_info.function_ordinal = 3;
  host_info.workgroup_count[0] = 4;
  host_info.workgroup_size[0] = 16;
  host_info.start_host_time_ns = 110;
  host_info.end_host_time_ns = 140;
  host_info.operation_count = 1;
  uint64_t host_event_id = 0;
  iree_hal_local_profile_recorder_append_host_execution_event(
      recorder_, &host_info, &host_event_id);
  EXPECT_NE(0u, host_event_id);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.queue_events.size());
  ASSERT_EQ(1u, sink_.host_execution_events.size());
  EXPECT_EQ(queue_event_id, sink_.queue_events[0].event_id);
  EXPECT_EQ(100, sink_.queue_events[0].host_time_ns);
  EXPECT_EQ(105, sink_.queue_events[0].ready_host_time_ns);
  EXPECT_EQ(host_event_id, sink_.host_execution_events[0].event_id);
}

TEST_F(LocalProfileRecorderTest, AppendsAndFlushesMemoryEvents) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_MEMORY_EVENTS));

  iree_hal_profile_memory_event_t event =
      iree_hal_profile_memory_event_default();
  event.type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_QUEUE_ALLOCA;
  event.flags = IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_QUEUE_OPERATION;
  event.result = IREE_STATUS_OK;
  event.host_time_ns = 100;
  event.allocation_id = 5;
  event.pool_id = 6;
  event.backing_id = 7;
  event.submission_id = 8;
  event.physical_device_ordinal = QueueScope().physical_device_ordinal;
  event.queue_ordinal = QueueScope().queue_ordinal;
  event.memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  event.buffer_usage = IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE;
  event.offset = 64;
  event.length = 256;
  event.alignment = 16;

  uint64_t event_id = 0;
  iree_hal_local_profile_recorder_append_memory_event(recorder_, &event,
                                                      &event_id);
  EXPECT_NE(0u, event_id);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.memory_events.size());
  const iree_hal_profile_memory_event_t& recorded_event =
      sink_.memory_events[0];
  EXPECT_EQ(event_id, recorded_event.event_id);
  EXPECT_EQ(IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_QUEUE_ALLOCA,
            recorded_event.type);
  EXPECT_EQ(100, recorded_event.host_time_ns);
  EXPECT_EQ(5u, recorded_event.allocation_id);
  EXPECT_EQ(8u, recorded_event.submission_id);
  EXPECT_EQ(256u, recorded_event.length);
}

TEST_F(LocalProfileRecorderTest, FullQueueRingReportsTruncatedChunk) {
  recorder_options_.queue_event_capacity = 1;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));

  iree_hal_local_profile_queue_event_info_t queue_info =
      iree_hal_local_profile_queue_event_info_default();
  queue_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_BARRIER;
  queue_info.scope = QueueScope();
  uint64_t captured_event_id = 0;
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     &captured_event_id);
  EXPECT_NE(0u, captured_event_id);

  uint64_t dropped_event_id = 0;
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     &dropped_event_id);
  EXPECT_EQ(0u, dropped_event_id);

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.queue_events.size());
  EXPECT_EQ(captured_event_id, sink_.queue_events[0].event_id);
  EXPECT_EQ(1u, sink_.dropped_queue_event_count);
}

TEST_F(LocalProfileRecorderTest, FlushesWrappedQueueRing) {
  recorder_options_.queue_event_capacity = 2;
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));

  iree_hal_local_profile_queue_event_info_t queue_info =
      iree_hal_local_profile_queue_event_info_default();
  queue_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_BARRIER;
  queue_info.scope = QueueScope();

  uint64_t first_event_id = 0;
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     &first_event_id);
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.queue_events.size());

  uint64_t second_event_id = 0;
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     &second_event_id);
  uint64_t third_event_id = 0;
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     &third_event_id);
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));

  ASSERT_EQ(3u, sink_.queue_events.size());
  EXPECT_EQ(first_event_id, sink_.queue_events[0].event_id);
  EXPECT_EQ(second_event_id, sink_.queue_events[1].event_id);
  EXPECT_EQ(third_event_id, sink_.queue_events[2].event_id);
  EXPECT_EQ(0u, sink_.dropped_queue_event_count);
}

TEST_F(LocalProfileRecorderTest, FlushFailurePreservesPendingRecords) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));
  iree_hal_local_profile_queue_event_info_t queue_info =
      iree_hal_local_profile_queue_event_info_default();
  queue_info.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_BARRIER;
  queue_info.scope = QueueScope();
  iree_hal_local_profile_recorder_append_queue_event(recorder_, &queue_info,
                                                     nullptr);

  sink_.fail_write_content_type = IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS;
  sink_.fail_write_remaining = 1;
  sink_.fail_write_status_code = IREE_STATUS_UNAVAILABLE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_local_profile_recorder_flush(recorder_));

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  EXPECT_EQ(1u, sink_.queue_events.size());
}

TEST_F(LocalProfileRecorderTest, EndFailurePropagates) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS));
  sink_.fail_end_session_status_code = IREE_STATUS_UNAVAILABLE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_local_profile_recorder_end(recorder_));
  EXPECT_EQ(1, sink_.end_count);
}

class LocalProfileRecorderCounterTest : public LocalProfileRecorderTest {
 protected:
  void SetUp() override {
    LocalProfileRecorderTest::SetUp();
    primary_counters_[0] =
        MakeCounter(IREE_HAL_PROFILE_COUNTER_UNIT_CYCLES, IREE_SV("memory"),
                    IREE_SV("stall_cycles"), IREE_SV("Cycles spent stalled"));
    primary_counters_[1] =
        MakeCounter(IREE_HAL_PROFILE_COUNTER_UNIT_CYCLES, IREE_SV("compute"),
                    IREE_SV("busy_cycles"), iree_string_view_empty());
    primary_counters_[2] = MakeCounter(
        IREE_HAL_PROFILE_COUNTER_UNIT_BYTES, iree_string_view_empty(),
        IREE_SV("bytes_moved"), iree_string_view_empty());
    other_counter_ = MakeCounter(IREE_HAL_PROFILE_COUNTER_UNIT_COUNT,
                                 iree_string_view_empty(), IREE_SV("events"),
                                 iree_string_view_empty());
    counter_sets_[0].name = IREE_SV("test.primary");
    counter_sets_[0].physical_device_ordinal = 0;
    counter_sets_[0].counter_count = IREE_ARRAYSIZE(primary_counters_);
    counter_sets_[0].counters = primary_counters_;
    counter_sets_[1].name = IREE_SV("test.other");
    counter_sets_[1].physical_device_ordinal = 0;
    counter_sets_[1].counter_count = 1;
    counter_sets_[1].counters = &other_counter_;
    recorder_options_.producer_data_families =
        IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
        IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES;
    recorder_options_.counter_set_count = IREE_ARRAYSIZE(counter_sets_);
    recorder_options_.counter_sets = counter_sets_;
    recorder_options_.counter_sample_capacity = 4;
  }

  static iree_hal_local_profile_counter_info_t MakeCounter(
      iree_hal_profile_counter_unit_t unit, iree_string_view_t block_name,
      iree_string_view_t name, iree_string_view_t description) {
    iree_hal_local_profile_counter_info_t counter = {};
    counter.flags = IREE_HAL_PROFILE_COUNTER_FLAG_RAW;
    counter.unit = unit;
    counter.block_name = block_name;
    counter.name = name;
    counter.description = description;
    return counter;
  }

  iree_status_t CreateWithCounters() {
    return Create(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                  IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES);
  }

  // Appends a valid dispatch event and returns its event id.
  uint64_t AppendDispatch(uint64_t submission_id) {
    iree_hal_local_profile_dispatch_event_info_t event_info =
        iree_hal_local_profile_dispatch_event_info_default();
    event_info.scope = QueueScope();
    event_info.submission_id = submission_id;
    event_info.executable_id = 9;
    event_info.function_ordinal = 11;
    event_info.workgroup_size[0] = 4;
    event_info.start_tick = 1000;
    event_info.end_tick = 1200;
    uint64_t event_id = 0;
    IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_dispatch_event(
        recorder_, &event_info, &event_id));
    return event_id;
  }

  // Returns an unappended set-1 sample linked to |dispatch_event_id|.
  iree_hal_local_profile_counter_sample_info_t MakeDispatchSample(
      uint64_t dispatch_event_id, const uint64_t* values,
      iree_host_size_t value_count) {
    iree_hal_local_profile_counter_sample_info_t sample_info =
        iree_hal_local_profile_counter_sample_info_default();
    sample_info.flags = IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DISPATCH_EVENT |
                        IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DEVICE_TICK_RANGE;
    sample_info.scope_kind = IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DISPATCH;
    sample_info.scope = QueueScope();
    sample_info.counter_set_id = 1;
    sample_info.dispatch_event_id = dispatch_event_id;
    sample_info.executable_id = 9;
    sample_info.function_ordinal = 11;
    sample_info.start_tick = 1000;
    sample_info.end_tick = 1200;
    sample_info.value_count = value_count;
    sample_info.values = values;
    return sample_info;
  }

  iree_hal_local_profile_counter_info_t primary_counters_[3];
  iree_hal_local_profile_counter_info_t other_counter_;
  iree_hal_local_profile_counter_set_info_t counter_sets_[2] = {};
};

// Session begin writes COUNTER_SETS and COUNTERS records for the declared sets.
TEST_F(LocalProfileRecorderCounterTest, BeginWritesCounterMetadata) {
  IREE_EXPECT_OK(CreateWithCounters());

  ASSERT_EQ(2u, sink_.counter_set_records.size());
  EXPECT_EQ(1u, sink_.counter_set_records[0].counter_set_id);
  EXPECT_EQ(3u, sink_.counter_set_records[0].counter_count);
  EXPECT_EQ(3u, sink_.counter_set_records[0].sample_value_count);
  EXPECT_EQ(0u, sink_.counter_set_records[0].physical_device_ordinal);
  EXPECT_EQ("test.primary", sink_.counter_set_names[0]);
  EXPECT_EQ(2u, sink_.counter_set_records[1].counter_set_id);
  EXPECT_EQ(1u, sink_.counter_set_records[1].counter_count);
  EXPECT_EQ(1u, sink_.counter_set_records[1].sample_value_count);
  EXPECT_EQ("test.other", sink_.counter_set_names[1]);

  ASSERT_EQ(4u, sink_.counter_records.size());
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(1u, sink_.counter_records[i].counter_set_id);
    EXPECT_EQ(i, sink_.counter_records[i].counter_ordinal);
    EXPECT_EQ(i, sink_.counter_records[i].sample_value_offset);
    EXPECT_EQ(1u, sink_.counter_records[i].sample_value_count);
    EXPECT_EQ(IREE_HAL_PROFILE_COUNTER_FLAG_RAW,
              sink_.counter_records[i].flags);
  }
  EXPECT_EQ(IREE_HAL_PROFILE_COUNTER_UNIT_CYCLES,
            sink_.counter_records[0].unit);
  EXPECT_EQ(IREE_HAL_PROFILE_COUNTER_UNIT_BYTES, sink_.counter_records[2].unit);
  EXPECT_EQ("memory/stall_cycles/Cycles spent stalled",
            sink_.counter_strings[0]);
  EXPECT_EQ("compute/busy_cycles/", sink_.counter_strings[1]);
  EXPECT_EQ("/bytes_moved/", sink_.counter_strings[2]);
  EXPECT_EQ(2u, sink_.counter_records[3].counter_set_id);
  EXPECT_EQ(0u, sink_.counter_records[3].counter_ordinal);
  EXPECT_EQ("/events/", sink_.counter_strings[3]);
}

// Samples are flushed as packed records in one chunk, even across queues.
TEST_F(LocalProfileRecorderCounterTest, AppendsDispatchCounterSamples) {
  // Second queue to show samples from different queues share one chunk.
  iree_hal_profile_queue_record_t queue_records[2] = {MakeQueueRecord(0),
                                                      MakeQueueRecord(1)};
  device_record_ = MakeDeviceRecord(2);
  recorder_options_.queue_record_count = 2;
  recorder_options_.queue_records = queue_records;
  IREE_EXPECT_OK(CreateWithCounters());

  const uint64_t event_id = AppendDispatch(7);
  ASSERT_NE(0u, event_id);
  const uint64_t primary_values[3] = {100, 200, 4096};
  iree_hal_local_profile_counter_sample_info_t sample_info = MakeDispatchSample(
      event_id, primary_values, IREE_ARRAYSIZE(primary_values));
  sample_info.submission_id = 7;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_counter_sample(
      recorder_, &sample_info));

  const uint64_t other_value = 5;
  iree_hal_local_profile_counter_sample_info_t other_info =
      iree_hal_local_profile_counter_sample_info_default();
  other_info.flags = IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DEVICE_TICK_RANGE;
  other_info.scope_kind =
      IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DEVICE_TIME_RANGE;
  other_info.scope = QueueScope();
  other_info.scope.queue_ordinal = 1;
  other_info.scope.stream_id = 2;
  other_info.counter_set_id = 2;
  other_info.start_tick = 2000;
  other_info.end_tick = 3000;
  other_info.value_count = 1;
  other_info.values = &other_value;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_counter_sample(
      recorder_, &other_info));

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(1u, sink_.dispatch_events.size());
  EXPECT_EQ(1, sink_.counter_sample_chunk_count);
  ASSERT_EQ(2u, sink_.counter_samples.size());

  const iree_hal_profile_counter_sample_record_t& first =
      sink_.counter_samples[0];
  EXPECT_EQ(sizeof(first) + 3 * sizeof(uint64_t), first.record_length);
  EXPECT_NE(0u, first.sample_id);
  EXPECT_EQ(1u, first.counter_set_id);
  EXPECT_EQ(event_id, first.dispatch_event_id);
  EXPECT_EQ(sink_.dispatch_events[0].event_id, first.dispatch_event_id);
  EXPECT_EQ(IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DISPATCH, first.scope);
  EXPECT_EQ(7u, first.submission_id);
  EXPECT_EQ(9u, first.executable_id);
  EXPECT_EQ(11u, first.function_ordinal);
  EXPECT_EQ(0u, first.queue_ordinal);
  EXPECT_EQ(1u, first.stream_id);
  EXPECT_EQ(1000u, first.start_tick);
  EXPECT_EQ(1200u, first.end_tick);
  EXPECT_EQ(3u, first.sample_value_count);
  EXPECT_EQ((std::vector<uint64_t>{100, 200, 4096}),
            sink_.counter_sample_values[0]);

  const iree_hal_profile_counter_sample_record_t& second =
      sink_.counter_samples[1];
  EXPECT_EQ(sizeof(second) + sizeof(uint64_t), second.record_length);
  EXPECT_NE(0u, second.sample_id);
  EXPECT_NE(first.sample_id, second.sample_id);
  EXPECT_EQ(2u, second.counter_set_id);
  EXPECT_EQ(0u, second.dispatch_event_id);
  EXPECT_EQ(1u, second.queue_ordinal);
  EXPECT_EQ(2u, second.stream_id);
  EXPECT_EQ((std::vector<uint64_t>{5}), sink_.counter_sample_values[1]);
}

// A full sample ring flushes before appending instead of dropping samples.
TEST_F(LocalProfileRecorderCounterTest, FullCounterSampleRingAutoFlushes) {
  recorder_options_.counter_sample_capacity = 1;
  IREE_EXPECT_OK(CreateWithCounters());

  const uint64_t event_id = AppendDispatch(7);
  const uint64_t values[3] = {1, 2, 3};
  iree_hal_local_profile_counter_sample_info_t sample_info =
      MakeDispatchSample(event_id, values, IREE_ARRAYSIZE(values));
  for (int i = 0; i < 3; ++i) {
    IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_counter_sample(
        recorder_, &sample_info));
  }
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  ASSERT_EQ(3u, sink_.counter_samples.size());
  EXPECT_EQ(1u, sink_.counter_samples[0].sample_id);
  EXPECT_EQ(2u, sink_.counter_samples[1].sample_id);
  EXPECT_EQ(3u, sink_.counter_samples[2].sample_id);
  EXPECT_EQ(3, sink_.counter_sample_chunk_count);
}

// Samples with an unknown set id or a wrong value count are rejected.
TEST_F(LocalProfileRecorderCounterTest, RejectsInvalidSamples) {
  IREE_EXPECT_OK(CreateWithCounters());
  const uint64_t event_id = AppendDispatch(7);
  const uint64_t values[3] = {1, 2, 3};

  iree_hal_local_profile_counter_sample_info_t wrong_count =
      MakeDispatchSample(event_id, values, 2);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_local_profile_recorder_append_counter_sample(
                            recorder_, &wrong_count));

  iree_hal_local_profile_counter_sample_info_t unknown_set =
      MakeDispatchSample(event_id, values, 3);
  unknown_set.counter_set_id = 3;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_local_profile_recorder_append_counter_sample(
                            recorder_, &unknown_set));

  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  EXPECT_TRUE(sink_.counter_samples.empty());
}

// Counter samples require the producer to own the COUNTER_SAMPLES family.
TEST_F(LocalProfileRecorderCounterTest, RejectsCountersWithoutProducerFamily) {
  recorder_options_.producer_data_families =
      IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, CreateWithCounters());
}

// Requesting counter samples requires at least one declared counter set.
TEST_F(LocalProfileRecorderCounterTest, RejectsCountersWithoutCounterSets) {
  recorder_options_.counter_set_count = 0;
  recorder_options_.counter_sets = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, CreateWithCounters());
}

// A declared counter set must contain at least one counter.
TEST_F(LocalProfileRecorderCounterTest, RejectsEmptyCounterSet) {
  counter_sets_[1].counter_count = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, CreateWithCounters());
}

// Counter selections in the profiling options are ignored by the recorder.
TEST_F(LocalProfileRecorderCounterTest, LeavesCounterSelectionsToProducer) {
  const iree_string_view_t requested_names[] = {IREE_SV("not_a_counter")};
  iree_hal_profile_counter_set_selection_t selection = {};
  selection.name = IREE_SV("requested");
  selection.counter_name_count = IREE_ARRAYSIZE(requested_names);
  selection.counter_names = requested_names;
  iree_hal_device_profiling_options_t options =
      MakeProfilingOptions(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                           IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES);
  options.counter_set_count = 1;
  options.counter_sets = &selection;
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_create(
      &recorder_options_, &options, iree_allocator_system(), &recorder_));
  // The recorder emits the producer's counter sets, not the selection.
  ASSERT_EQ(2u, sink_.counter_set_records.size());
  EXPECT_EQ("test.primary", sink_.counter_set_names[0]);
}

// Without a counter request no metadata is written and appends are no-ops.
TEST_F(LocalProfileRecorderCounterTest, CounterSetsIgnoredWhenNotRequested) {
  IREE_EXPECT_OK(Create(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS));
  EXPECT_TRUE(sink_.counter_set_records.empty());
  const uint64_t values[3] = {1, 2, 3};
  iree_hal_local_profile_counter_sample_info_t sample_info =
      MakeDispatchSample(AppendDispatch(7), values, 3);
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_append_counter_sample(
      recorder_, &sample_info));
  IREE_EXPECT_OK(iree_hal_local_profile_recorder_flush(recorder_));
  EXPECT_TRUE(sink_.counter_samples.empty());
}

}  // namespace
}  // namespace iree::hal::local
