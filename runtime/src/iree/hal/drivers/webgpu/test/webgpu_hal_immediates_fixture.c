// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Step-driven HAL fixture for dispatch constants on a WebGPU device.
//
// A WASI reactor: JS calls fixture_start(case), then fixture_poll() between
// event-loop turns until it returns nonzero, then fixture_check() and
// fixture_cleanup(). Nothing here blocks, since WebGPU completions only arrive
// while JS runs.

#include <stdio.h>
#include <string.h>

#include "iree/async/platform/js/proactor.h"
#include "iree/async/proactor.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/base/internal/flatcc/building.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/webgpu/registration/driver_module.h"
#include "iree/io/file_handle.h"
#include "iree/schemas/webgpu_executable_def_builder.h"

// One thread per invocation writes scale * 10 + its index.
static const char kWgsl[] =
    "var<immediate> scale: i32;\n"
    "@group(0) @binding(0) var<storage, read_write> out: array<i32>;\n"
    "@compute @workgroup_size(1)\n"
    "fn main(@builtin(global_invocation_id) id: vec3u) {\n"
    "  out[id.x] = scale * 10 + i32(id.x);\n"
    "}\n";

#define FIXTURE_INVOCATIONS 4
#define FIXTURE_BYTES (FIXTURE_INVOCATIONS * sizeof(int32_t))

enum {
  CASE_DIRECT = 0,
  CASE_DELAYED_OWNERSHIP = 1,
  CASE_RECORDED_REPLAY = 2,
  CASE_INVALID_COUNT = 3,
};

typedef struct fixture_readback_t {
  int32_t host[FIXTURE_INVOCATIONS];
  iree_hal_buffer_t* buffer;
  iree_io_file_handle_t* handle;
  iree_hal_file_t* file;
} fixture_readback_t;

static struct {
  int case_id;
  iree_async_proactor_pool_t* proactor_pool;
  iree_hal_driver_t* driver;
  iree_hal_device_t* device;
  iree_hal_executable_cache_t* cache;
  iree_hal_executable_t* executable;
  iree_hal_semaphore_t* wait;
  iree_hal_semaphore_t* timeline;
  uint64_t done_value;
  iree_hal_command_buffer_t* command_buffers[2];
  fixture_readback_t readbacks[2];
  // Constant storage the caller mutates after handing it to the HAL.
  int32_t constants[2];
  iree_status_t dispatch_status;
  char message[256];
} fixture;

static int fixture_fail(iree_status_t status, const char* what) {
  char* text = NULL;
  iree_host_size_t length = 0;
  iree_allocator_t allocator = iree_allocator_system();
  if (iree_status_to_string(status, &allocator, &text, &length)) {
    snprintf(fixture.message, sizeof(fixture.message), "%s: %.*s", what,
             (int)length, text);
    iree_allocator_free(allocator, text);
  } else {
    snprintf(fixture.message, sizeof(fixture.message), "%s", what);
  }
  iree_status_free(status);
  fprintf(stderr, "%s\n", fixture.message);
  return -1;
}

static iree_status_t fixture_build_executable(void) {
  flatcc_builder_t builder;
  if (flatcc_builder_init(&builder) != 0) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "flatcc init");
  }
  // Optional fields are left out: flatcc rejects adding a null reference.
  iree_hal_webgpu_ExecutableDef_start_as_root(&builder);
  iree_hal_webgpu_ShaderModuleDef_start(&builder);
  iree_hal_webgpu_ShaderModuleDef_wgsl_source_add(
      &builder, flatbuffers_string_create(&builder, kWgsl, sizeof(kWgsl) - 1));
  iree_hal_webgpu_ShaderModuleDef_ref_t module =
      iree_hal_webgpu_ShaderModuleDef_end(&builder);
  iree_hal_webgpu_BindingBits_enum_t flags = 0;
  iree_hal_webgpu_WorkgroupSize_t workgroup_size = {1, 1, 1};
  iree_hal_webgpu_ExportDef_start(&builder);
  iree_hal_webgpu_ExportDef_shader_module_ordinal_add(&builder, 0);
  iree_hal_webgpu_ExportDef_entry_point_add(
      &builder, flatbuffers_string_create_str(&builder, "main"));
  iree_hal_webgpu_ExportDef_workgroup_size_add(&builder, &workgroup_size);
  iree_hal_webgpu_ExportDef_constant_count_add(&builder, 1);
  iree_hal_webgpu_ExportDef_binding_flags_add(
      &builder, iree_hal_webgpu_BindingBits_vec_create(&builder, &flags, 1));
  iree_hal_webgpu_ExportDef_ref_t export_def =
      iree_hal_webgpu_ExportDef_end(&builder);
  if (!module || !export_def) {
    flatcc_builder_clear(&builder);
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to build the WebGPU executable tables");
  }
  iree_hal_webgpu_ExecutableDef_exports_add(
      &builder, iree_hal_webgpu_ExportDef_vec_create(&builder, &export_def, 1));
  iree_hal_webgpu_ExecutableDef_shader_modules_add(
      &builder,
      iree_hal_webgpu_ShaderModuleDef_vec_create(&builder, &module, 1));
  if (!iree_hal_webgpu_ExecutableDef_end_as_root(&builder)) {
    flatcc_builder_clear(&builder);
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to build the WebGPU executable");
  }

  size_t flatbuffer_size = 0;
  void* flatbuffer =
      flatcc_builder_finalize_aligned_buffer(&builder, &flatbuffer_size);
  iree_status_t status =
      flatbuffer
          ? iree_ok_status()
          : iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "flatcc finalize");
  uint8_t* data = NULL;
  iree_host_size_t data_size =
      sizeof(iree_flatbuffer_file_header_t) + flatbuffer_size;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(iree_allocator_system(), data_size,
                                   (void**)&data);
  }
  if (iree_status_is_ok(status)) {
    iree_flatbuffer_file_header_t header;
    memset(&header, 0, sizeof(header));
    memcpy(&header.magic, iree_hal_webgpu_ExecutableDef_file_identifier,
           sizeof(header.magic));
    header.content_size = flatbuffer_size;
    memcpy(data, &header, sizeof(header));
    memcpy(data + sizeof(header), flatbuffer, flatbuffer_size);

    iree_hal_executable_params_t params;
    iree_hal_executable_params_initialize(&params);
    params.executable_format = IREE_SV("webgpu-wgsl-fb");
    params.executable_data = iree_make_const_byte_span(data, data_size);
    status = iree_hal_executable_cache_prepare_executable(
        fixture.cache, &params, &fixture.executable);
  }
  iree_allocator_free(iree_allocator_system(), data);
  flatcc_builder_aligned_free(flatbuffer);
  flatcc_builder_clear(&builder);
  return status;
}

static iree_status_t fixture_create_readback(fixture_readback_t* readback) {
  iree_hal_buffer_params_t params = {
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
  };
  IREE_RETURN_IF_ERROR(iree_hal_allocator_allocate_buffer(
      iree_hal_device_allocator(fixture.device), params, FIXTURE_BYTES,
      &readback->buffer));
  memset(readback->host, 0xCD, sizeof(readback->host));
  IREE_RETURN_IF_ERROR(iree_io_file_handle_wrap_host_allocation(
      IREE_IO_FILE_ACCESS_READ | IREE_IO_FILE_ACCESS_WRITE,
      iree_make_byte_span(readback->host, sizeof(readback->host)),
      iree_io_file_handle_release_callback_null(), iree_allocator_system(),
      &readback->handle));
  return iree_hal_file_import(
      fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY, IREE_HAL_MEMORY_ACCESS_ALL,
      readback->handle, IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &readback->file);
}

static iree_hal_semaphore_list_t fixture_list(iree_hal_semaphore_t** semaphore,
                                              uint64_t* value) {
  iree_hal_semaphore_list_t list = {1, semaphore, value};
  return list;
}

// Copies |readback|'s buffer into its host file after |wait_value|, then
// signals |signal_value|.
static iree_status_t fixture_enqueue_readback(fixture_readback_t* readback,
                                              uint64_t wait_value,
                                              uint64_t signal_value) {
  return iree_hal_device_queue_write(
      fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY,
      fixture_list(&fixture.timeline, &wait_value),
      fixture_list(&fixture.timeline, &signal_value), readback->buffer, 0,
      readback->file, 0, FIXTURE_BYTES, IREE_HAL_WRITE_FLAG_NONE);
}

static iree_hal_dispatch_config_t fixture_config(void) {
  iree_hal_dispatch_config_t config;
  memset(&config, 0, sizeof(config));
  config.workgroup_count[0] = FIXTURE_INVOCATIONS;
  config.workgroup_count[1] = 1;
  config.workgroup_count[2] = 1;
  return config;
}

static iree_status_t fixture_record(iree_hal_command_buffer_t** out,
                                    fixture_readback_t* readback,
                                    int32_t* constant) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_create(
      fixture.device, IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, IREE_HAL_QUEUE_AFFINITY_ANY,
      /*binding_capacity=*/0, out));
  iree_hal_buffer_ref_t binding =
      iree_hal_make_buffer_ref(readback->buffer, 0, FIXTURE_BYTES);
  iree_hal_buffer_ref_list_t bindings = {1, &binding};
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_begin(*out));
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_dispatch(
      *out, fixture.executable, iree_hal_executable_function_from_index(0),
      fixture_config(), iree_make_const_byte_span(constant, sizeof(*constant)),
      bindings, IREE_HAL_DISPATCH_FLAG_NONE));
  return iree_hal_command_buffer_end(*out);
}

static iree_status_t fixture_dispatch(fixture_readback_t* readback,
                                      iree_hal_semaphore_list_t waits,
                                      uint64_t signal_value,
                                      iree_host_size_t constant_length) {
  iree_hal_buffer_ref_t binding =
      iree_hal_make_buffer_ref(readback->buffer, 0, FIXTURE_BYTES);
  iree_hal_buffer_ref_list_t bindings = {1, &binding};
  return iree_hal_device_queue_dispatch(
      fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY, waits,
      fixture_list(&fixture.timeline, &signal_value), fixture.executable,
      iree_hal_executable_function_from_index(0), fixture_config(),
      iree_make_const_byte_span(fixture.constants, constant_length), bindings,
      IREE_HAL_DISPATCH_FLAG_NONE);
}

static iree_status_t fixture_start_case(int case_id) {
  IREE_RETURN_IF_ERROR(fixture_create_readback(&fixture.readbacks[0]));
  iree_hal_semaphore_list_t no_waits = iree_hal_semaphore_list_empty();
  switch (case_id) {
    case CASE_DIRECT:
      fixture.constants[0] = 7;
      IREE_RETURN_IF_ERROR(fixture_dispatch(&fixture.readbacks[0], no_waits, 1,
                                            sizeof(int32_t)));
      fixture.done_value = 2;
      return fixture_enqueue_readback(&fixture.readbacks[0], 1, 2);
    case CASE_DELAYED_OWNERSHIP: {
      uint64_t wait_value = 1;
      fixture.constants[0] = 5;
      IREE_RETURN_IF_ERROR(fixture_dispatch(
          &fixture.readbacks[0], fixture_list(&fixture.wait, &wait_value), 1,
          sizeof(int32_t)));
      // The queued dispatch owns a snapshot; this store must not reach it.
      fixture.constants[0] = 9;
      iree_status_t status =
          fixture_enqueue_readback(&fixture.readbacks[0], 1, 2);
      if (!iree_status_is_ok(status)) {
        // Releases the dispatch queued behind |wait|.
        iree_hal_semaphore_fail(fixture.wait, iree_status_clone(status));
        return status;
      }
      fixture.done_value = 2;
      return iree_hal_semaphore_signal(fixture.wait, 1, NULL);
    }
    case CASE_RECORDED_REPLAY: {
      IREE_RETURN_IF_ERROR(fixture_create_readback(&fixture.readbacks[1]));
      fixture.constants[0] = 3;
      fixture.constants[1] = 4;
      IREE_RETURN_IF_ERROR(fixture_record(&fixture.command_buffers[0],
                                          &fixture.readbacks[0],
                                          &fixture.constants[0]));
      IREE_RETURN_IF_ERROR(fixture_record(&fixture.command_buffers[1],
                                          &fixture.readbacks[1],
                                          &fixture.constants[1]));
      // Recordings keep the values they saw.
      fixture.constants[0] = 8;
      fixture.constants[1] = 8;
      uint64_t values[4] = {1, 2, 3, 4};
      IREE_RETURN_IF_ERROR(iree_hal_device_queue_execute(
          fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY,
          iree_hal_semaphore_list_empty(),
          fixture_list(&fixture.timeline, &values[0]),
          fixture.command_buffers[1], iree_hal_buffer_binding_table_empty(),
          IREE_HAL_EXECUTE_FLAG_NONE));
      IREE_RETURN_IF_ERROR(iree_hal_device_queue_execute(
          fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY,
          fixture_list(&fixture.timeline, &values[0]),
          fixture_list(&fixture.timeline, &values[1]),
          fixture.command_buffers[0], iree_hal_buffer_binding_table_empty(),
          IREE_HAL_EXECUTE_FLAG_NONE));
      // A second execution of the cleared output must write it again.
      const int32_t zero = 0;
      IREE_RETURN_IF_ERROR(iree_hal_device_queue_fill(
          fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY,
          fixture_list(&fixture.timeline, &values[1]),
          fixture_list(&fixture.timeline, &values[2]),
          fixture.readbacks[0].buffer, 0, FIXTURE_BYTES, &zero, sizeof(zero),
          IREE_HAL_FILL_FLAG_NONE));
      IREE_RETURN_IF_ERROR(iree_hal_device_queue_execute(
          fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY,
          fixture_list(&fixture.timeline, &values[2]),
          fixture_list(&fixture.timeline, &values[3]),
          fixture.command_buffers[0], iree_hal_buffer_binding_table_empty(),
          IREE_HAL_EXECUTE_FLAG_NONE));
      IREE_RETURN_IF_ERROR(
          fixture_enqueue_readback(&fixture.readbacks[0], 4, 5));
      fixture.done_value = 6;
      return fixture_enqueue_readback(&fixture.readbacks[1], 5, 6);
    }
    case CASE_INVALID_COUNT:
      fixture.constants[0] = 1;
      fixture.constants[1] = 2;
      fixture.dispatch_status = fixture_dispatch(
          &fixture.readbacks[0], no_waits, 1, 2 * sizeof(int32_t));
      fixture.done_value = 1;
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "unknown case %d",
                              case_id);
  }
}

__attribute__((export_name("fixture_start"))) int fixture_start(int case_id) {
  memset(&fixture, 0, sizeof(fixture));
  fixture.case_id = case_id;
  iree_status_t status = iree_hal_webgpu_driver_module_register(
      iree_hal_driver_registry_default());
  if (iree_status_is_already_exists(status)) {
    iree_status_free(status);
    status = iree_ok_status();
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_proactor_pool_create(
        /*node_count=*/1, /*node_ids=*/NULL,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &fixture.proactor_pool);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_registry_try_create(
        iree_hal_driver_registry_default(), IREE_SV("webgpu"),
        iree_allocator_system(), &fixture.driver);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_device_create_params_t params =
        iree_hal_device_create_params_default();
    params.proactor_pool = fixture.proactor_pool;
    status = iree_hal_driver_create_default_device(
        fixture.driver, &params, iree_allocator_system(), &fixture.device);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_executable_cache_create(
        fixture.device, IREE_SV("fixture"), &fixture.cache);
  }
  if (iree_status_is_ok(status)) status = fixture_build_executable();
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_create(
        fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &fixture.wait);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_create(
        fixture.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &fixture.timeline);
  }
  if (iree_status_is_ok(status)) status = fixture_start_case(case_id);
  return iree_status_is_ok(status) ? 0 : fixture_fail(status, "start");
}

// Returns 0 while pending, 1 when the case's last signal or a failure arrived.
__attribute__((export_name("fixture_poll"))) int fixture_poll(void) {
  iree_async_proactor_t* proactor = NULL;
  iree_status_t status =
      iree_async_proactor_pool_get(fixture.proactor_pool, 0, &proactor);
  if (iree_status_is_ok(status)) {
    iree_host_size_t completed = 0;
    status = iree_async_proactor_poll(proactor, iree_immediate_timeout(),
                                      &completed);
    if (iree_status_is_deadline_exceeded(status)) {
      iree_status_free(status);
      status = iree_ok_status();
    }
  }
  if (!iree_status_is_ok(status)) return fixture_fail(status, "poll");
  uint64_t value = 0;
  status = iree_hal_semaphore_query(fixture.timeline, &value);
  if (!iree_status_is_ok(status)) {
    // A failed semaphore is a result for the check, not a fixture error.
    iree_status_free(status);
    return 1;
  }
  return value >= fixture.done_value ? 1 : 0;
}

static int fixture_expect_values(const fixture_readback_t* readback,
                                 int32_t scale) {
  uint64_t value = 0;
  iree_status_t status = iree_hal_semaphore_query(fixture.timeline, &value);
  if (!iree_status_is_ok(status)) return -fixture_fail(status, "timeline");
  for (int i = 0; i < FIXTURE_INVOCATIONS; ++i) {
    if (readback->host[i] != scale * 10 + i) {
      snprintf(fixture.message, sizeof(fixture.message),
               "element %d is %d, expected %d", i, (int)readback->host[i],
               (int)(scale * 10 + i));
      fprintf(stderr, "%s\n", fixture.message);
      return 1;
    }
  }
  return 0;
}

// Polls once and returns 1 when no completion is outstanding; cleanup must
// wait for that.
__attribute__((export_name("fixture_idle"))) int fixture_idle(void) {
  iree_async_proactor_t* proactor = NULL;
  if (!fixture.proactor_pool || !iree_status_is_ok(iree_async_proactor_pool_get(
                                    fixture.proactor_pool, 0, &proactor))) {
    return 1;
  }
  iree_host_size_t completed = 0;
  iree_status_ignore(
      iree_async_proactor_poll(proactor, iree_immediate_timeout(), &completed));
  return iree_async_proactor_js_is_idle(proactor) ? 1 : 0;
}

// Returns 0 when the case's results are exact.
__attribute__((export_name("fixture_check"))) int fixture_check(void) {
  switch (fixture.case_id) {
    case CASE_DIRECT:
      return fixture_expect_values(&fixture.readbacks[0], 7);
    case CASE_DELAYED_OWNERSHIP:
      return fixture_expect_values(&fixture.readbacks[0], 5);
    case CASE_RECORDED_REPLAY:
      return fixture_expect_values(&fixture.readbacks[0], 3) ||
             fixture_expect_values(&fixture.readbacks[1], 4);
    case CASE_INVALID_COUNT: {
      if (!iree_status_is_invalid_argument(fixture.dispatch_status)) {
        fprintf(
            stderr, "dispatch returned %s, expected INVALID_ARGUMENT\n",
            iree_status_code_string(iree_status_code(fixture.dispatch_status)));
        return 1;
      }
      uint64_t value = 0;
      iree_status_t status = iree_hal_semaphore_query(fixture.timeline, &value);
      iree_status_code_t code = iree_status_code(status);
      iree_status_free(status);
      if (code != IREE_STATUS_INVALID_ARGUMENT) {
        fprintf(stderr,
                "signal semaphore reported %s (value %llu), expected "
                "INVALID_ARGUMENT\n",
                iree_status_code_string(code), (unsigned long long)value);
        return 1;
      }
      return 0;
    }
    default:
      return 1;
  }
}

__attribute__((export_name("fixture_cleanup"))) void fixture_cleanup(void) {
  iree_status_free(fixture.dispatch_status);
  for (int i = 0; i < 2; ++i) {
    iree_hal_command_buffer_release(fixture.command_buffers[i]);
    iree_hal_file_release(fixture.readbacks[i].file);
    iree_io_file_handle_release(fixture.readbacks[i].handle);
    iree_hal_buffer_release(fixture.readbacks[i].buffer);
  }
  iree_hal_semaphore_release(fixture.timeline);
  iree_hal_semaphore_release(fixture.wait);
  iree_hal_executable_release(fixture.executable);
  iree_hal_executable_cache_release(fixture.cache);
  iree_hal_device_release(fixture.device);
  iree_hal_driver_release(fixture.driver);
  iree_async_proactor_pool_release(fixture.proactor_pool);
  memset(&fixture, 0, sizeof(fixture));
}

// The WASI link resolves main; a reactor never calls it.
int main(int argc, char** argv) { return 0; }
