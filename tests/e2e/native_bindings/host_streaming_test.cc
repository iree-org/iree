// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/modules/stablehlo_io/module.h"
#include "iree/runtime/api.h"
#include "tests/e2e/native_bindings/host_streaming_module_c.h"

namespace {

bool Check(iree_status_t status, const char* label) {
  if (iree_status_is_ok(status)) return true;
  std::fprintf(stderr, "%s: ", label);
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return false;
}

template <typename T>
iree_status_t MakeView(iree_hal_device_t* device, iree_hal_dim_t rows,
                       iree_hal_dim_t columns,
                       iree_hal_element_type_t element_type,
                       const std::vector<T>& data,
                       iree_hal_buffer_view_t** out_view) {
  const iree_hal_dim_t shape[] = {rows, columns};
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  return iree_hal_buffer_view_allocate_buffer_copy(
      device, iree_hal_device_allocator(device), 2, shape, element_type,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
      iree_make_const_byte_span(data.data(), data.size() * sizeof(T)),
      out_view);
}

// Returns a new list holding |views|, which it takes ownership of.
iree_status_t MakeList(std::vector<iree_hal_buffer_view_t*> views,
                       iree_vm_list_t** out_list) {
  iree_status_t status =
      iree_vm_list_create(iree_vm_make_undefined_type_def(), views.size(),
                          iree_allocator_system(), out_list);
  for (iree_hal_buffer_view_t* view : views) {
    iree_vm_ref_t ref = iree_hal_buffer_view_move_ref(view);
    if (iree_status_is_ok(status)) {
      status = iree_vm_list_push_ref_move(*out_list, &ref);
    }
    iree_vm_ref_release(&ref);
  }
  return status;
}

template <typename T>
bool ExpectView(iree_hal_device_t* device, iree_hal_buffer_view_t* view,
                const std::vector<T>& expected, const char* label) {
  if (!view) {
    std::fprintf(stderr, "%s: not a buffer view\n", label);
    return false;
  }
  std::vector<T> actual(iree_hal_buffer_view_element_count(view));
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "%s: %zu elements, expected %zu\n", label,
                 actual.size(), expected.size());
    return false;
  }
  if (!Check(
          iree_hal_device_transfer_d2h(
              device, iree_hal_buffer_view_buffer(view), 0, actual.data(),
              actual.size() * sizeof(T), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
              iree_infinite_timeout()),
          label)) {
    return false;
  }
  if (actual == expected) return true;
  std::fprintf(stderr, "%s: contents differ\n", label);
  return false;
}

const std::vector<float> kX = {1, 2, 3, 4, 5, 6};
const std::vector<int32_t> kOffsets = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
const std::vector<float> kInfeed = {10, 20, 30, 40, 50, 60};
const std::vector<int32_t> kInfeedOffsets = {100, 100, 100, 100, 200, 200,
                                             200, 200, 300, 300, 300, 300};
const std::vector<float> kSum = {11, 22, 33, 44, 55, 66};
const std::vector<int32_t> kShifted = {100, 101, 102, 103, 204, 205,
                                       206, 207, 308, 309, 310, 311};

struct Harness {
  iree_hal_device_t* device = nullptr;
  iree_runtime_session_t* session = nullptr;
  iree_stablehlo_io_queues_t* queues = nullptr;

  // Queues the `inputs` infeed, the `tick` infeed when |tick|, and a recv of
  // |scale| on channel 8.
  bool Feed(bool tick, const std::vector<float>& scale) {
    iree_hal_buffer_view_t* views[3] = {};
    iree_vm_list_t* inputs = nullptr;
    iree_vm_list_t* tick_values = nullptr;
    iree_vm_list_t* recv = nullptr;
    bool ok =
        Check(MakeView(device, 2, 3, IREE_HAL_ELEMENT_TYPE_FLOAT_32, kInfeed,
                       &views[0]),
              "infeed view") &&
        Check(MakeView(device, 3, 4, IREE_HAL_ELEMENT_TYPE_INT_32,
                       kInfeedOffsets, &views[1]),
              "infeed offsets view") &&
        Check(MakeView(device, 2, 3, IREE_HAL_ELEMENT_TYPE_FLOAT_32, scale,
                       &views[2]),
              "recv view") &&
        Check(MakeList({std::exchange(views[0], nullptr),
                        std::exchange(views[1], nullptr)},
                       &inputs),
              "infeed list") &&
        Check(MakeList({std::exchange(views[2], nullptr)}, &recv),
              "recv list") &&
        Check(iree_stablehlo_io_queues_push_infeed(queues, IREE_SV("inputs"),
                                                   inputs),
              "push inputs") &&
        Check(iree_stablehlo_io_queues_push_recv(queues, 8, recv), "push recv");
    if (ok && tick) {
      ok = Check(MakeList({}, &tick_values), "tick list") &&
           Check(iree_stablehlo_io_queues_push_infeed(queues, IREE_SV("tick"),
                                                      tick_values),
                 "push tick");
    }
    for (iree_hal_buffer_view_t* view : views) {
      iree_hal_buffer_view_release(view);
    }
    iree_vm_list_release(inputs);
    iree_vm_list_release(tick_values);
    iree_vm_list_release(recv);
    return ok;
  }

  // Calls @ordered_tock with |fence| (NULL passes a null fence) and expects the
  // ordered outfeed written and a reached result fence.
  bool OrderedTock(iree_hal_fence_t* fence, const char* label) {
    iree_runtime_call_t call = {};
    bool ok = Check(iree_runtime_call_initialize_by_name(
                        session, IREE_SV("module.ordered_tock"), &call),
                    "initialize ordered_tock");
    if (ok) {
      iree_vm_ref_t fence_ref =
          fence ? iree_hal_fence_retain_ref(fence) : iree_vm_ref_null();
      ok = Check(iree_vm_list_push_ref_move(iree_runtime_call_inputs(&call),
                                            &fence_ref),
                 "push fence");
      iree_vm_ref_release(&fence_ref);
    }
    ok = ok && Check(iree_runtime_call_invoke(&call, 0), label);
    if (ok) {
      auto* done = static_cast<iree_hal_fence_t*>(iree_vm_list_get_ref_deref(
          iree_runtime_call_outputs(&call), 0, iree_hal_fence_type()));
      ok = Check(iree_hal_fence_query(done), "result fence reached");
    }
    iree_runtime_call_deinitialize(&call);
    iree_vm_list_t* ordered = nullptr;
    ok = ok && Check(iree_stablehlo_io_queues_pop_outfeed(
                         queues, IREE_SV("ordered"), &ordered),
                     "pop ordered");
    iree_vm_list_release(ordered);
    return ok;
  }

  // Calls @ordered_tock with a failed |fence| and expects the call or its
  // result fence to fail, with nothing written to the ordered outfeed.
  bool OrderedTockAfterFailure(iree_hal_fence_t* fence) {
    iree_runtime_call_t call = {};
    bool ok = Check(iree_runtime_call_initialize_by_name(
                        session, IREE_SV("module.ordered_tock"), &call),
                    "initialize ordered_tock");
    if (ok) {
      iree_vm_ref_t fence_ref = iree_hal_fence_retain_ref(fence);
      ok = Check(iree_vm_list_push_ref_move(iree_runtime_call_inputs(&call),
                                            &fence_ref),
                 "push fence");
      iree_vm_ref_release(&fence_ref);
    }
    if (ok) {
      iree_status_t status = iree_runtime_call_invoke(&call, 0);
      bool failed = !iree_status_is_ok(status);
      iree_status_ignore(status);
      if (!failed) {
        auto* done = static_cast<iree_hal_fence_t*>(iree_vm_list_get_ref_deref(
            iree_runtime_call_outputs(&call), 0, iree_hal_fence_type()));
        status = iree_hal_fence_wait(done, iree_infinite_timeout(),
                                     IREE_ASYNC_WAIT_FLAG_NONE);
        failed = !iree_status_is_ok(status);
        iree_status_ignore(status);
      }
      if (!failed) {
        std::fprintf(stderr, "ordered_tock ran past a failed fence\n");
        ok = false;
      }
    }
    iree_runtime_call_deinitialize(&call);
    iree_vm_list_t* ordered = nullptr;
    iree_status_t popped = iree_stablehlo_io_queues_pop_outfeed(
        queues, IREE_SV("ordered"), &ordered);
    if (iree_status_is_ok(popped) && ordered) {
      std::fprintf(stderr, "ordered outfeed written past a failed fence\n");
      ok = false;
    }
    iree_status_ignore(popped);
    iree_vm_list_release(ordered);
    return ok;
  }

  // Runs `step` and checks its status, and its results against |scaled| when
  // it succeeds.
  bool Step(iree_status_code_t expected_code,
            const std::vector<float>& scaled) {
    iree_runtime_call_t call = {};
    iree_hal_buffer_view_t* x_view = nullptr;
    iree_hal_buffer_view_t* offsets_view = nullptr;
    bool ok =
        Check(iree_runtime_call_initialize_by_name(
                  session, IREE_SV("module.step"), &call),
              "initialize call") &&
        Check(
            MakeView(device, 2, 3, IREE_HAL_ELEMENT_TYPE_FLOAT_32, kX, &x_view),
            "x view") &&
        Check(iree_runtime_call_inputs_push_back_buffer_view(&call, x_view),
              "push x") &&
        Check(MakeView(device, 3, 4, IREE_HAL_ELEMENT_TYPE_INT_32, kOffsets,
                       &offsets_view),
              "offsets view") &&
        Check(
            iree_runtime_call_inputs_push_back_buffer_view(&call, offsets_view),
            "push offsets");
    iree_hal_buffer_view_release(x_view);
    iree_hal_buffer_view_release(offsets_view);
    if (ok) {
      iree_status_t status = iree_runtime_call_invoke(&call, 0);
      if (iree_status_code(status) != expected_code) {
        std::fprintf(stderr, "step: expected status %d, got ",
                     static_cast<int>(expected_code));
        iree_status_fprint(stderr, status);
        ok = false;
      }
      iree_status_free(status);
    }
    if (ok && expected_code == IREE_STATUS_OK) {
      iree_vm_list_t* outputs = iree_runtime_call_outputs(&call);
      ok = ExpectView(device, iree_vm_list_get_buffer_view_assign(outputs, 0),
                      scaled, "scaled result") &&
           ExpectView(device, iree_vm_list_get_buffer_view_assign(outputs, 1),
                      kShifted, "shifted result");
    }
    iree_runtime_call_deinitialize(&call);
    return ok;
  }

  // Pops the outfeeds and the send of one step and checks their payloads.
  bool ExpectWritten() {
    iree_vm_list_t* sums = nullptr;
    iree_vm_list_t* tock = nullptr;
    iree_vm_list_t* sent = nullptr;
    bool ok =
        Check(iree_stablehlo_io_queues_pop_outfeed(queues, IREE_SV("sums"),
                                                   &sums),
              "pop sums") &&
        Check(iree_stablehlo_io_queues_pop_outfeed(queues, IREE_SV("tock"),
                                                   &tock),
              "pop tock") &&
        Check(iree_stablehlo_io_queues_pop_send(queues, 7, &sent), "pop send");
    if (ok && (iree_vm_list_size(sums) != 2 || iree_vm_list_size(tock) != 0 ||
               iree_vm_list_size(sent) != 1)) {
      std::fprintf(stderr, "outfeed and send list sizes differ\n");
      ok = false;
    }
    ok = ok &&
         ExpectView(device, iree_vm_list_get_buffer_view_assign(sums, 0), kSum,
                    "outfeed sum") &&
         ExpectView(device, iree_vm_list_get_buffer_view_assign(sums, 1),
                    kShifted, "outfeed shifted") &&
         ExpectView(device, iree_vm_list_get_buffer_view_assign(sent, 0), kSum,
                    "sent sum");
    iree_vm_list_release(sums);
    iree_vm_list_release(tock);
    iree_vm_list_release(sent);
    return ok;
  }

  // Pops the `sums` and `tock` outfeeds and the channel 7 send, releasing each
  // result once, and returns how many results or pop errors it found.
  int CountWritten() {
    iree_vm_list_t* values[3] = {};
    const iree_status_t statuses[3] = {
        iree_stablehlo_io_queues_pop_outfeed(queues, IREE_SV("sums"),
                                             &values[0]),
        iree_stablehlo_io_queues_pop_outfeed(queues, IREE_SV("tock"),
                                             &values[1]),
        iree_stablehlo_io_queues_pop_send(queues, 7, &values[2]),
    };
    int written = 0;
    for (int i = 0; i < 3; ++i) {
      if (iree_status_is_ok(statuses[i])) {
        written += values[i] != nullptr;
      } else if (!iree_status_is_unavailable(statuses[i])) {
        iree_status_fprint(stderr, statuses[i]);
        ++written;
      }
      iree_status_free(statuses[i]);
      iree_vm_list_release(values[i]);
    }
    return written;
  }

  // Checks that no outfeed or send was written.
  bool ExpectNothingWritten() {
    const int written = CountWritten();
    if (written != 0) {
      std::fprintf(stderr, "%d outfeeds or sends ran after the failure\n",
                   written);
    }
    return written == 0;
  }
};

bool RunLoopBounds(iree_runtime_instance_t* instance,
                   iree_const_byte_span_t module_data);

bool Run(const iree_const_byte_span_t module_data) {
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);
  iree_runtime_instance_t* instance = nullptr;
  if (!Check(iree_runtime_instance_create(&instance_options,
                                          iree_allocator_system(), &instance),
             "create instance")) {
    return false;
  }
  Harness harness;
  bool ok = Check(iree_runtime_instance_try_create_default_device(
                      instance, IREE_SV("local-task"), &harness.device),
                  "create local-task device");
  if (ok) {
    iree_runtime_session_options_t session_options;
    iree_runtime_session_options_initialize(&session_options);
    ok = Check(
        iree_runtime_session_create_with_device(
            instance, &session_options, harness.device,
            iree_runtime_instance_host_allocator(instance), &harness.session),
        "create session");
  }
  if (ok) {
    ok = Check(iree_stablehlo_io_queues_create(iree_allocator_system(),
                                               &harness.queues),
               "create queues");
  }
  if (ok) {
    iree_vm_module_t* io_module = nullptr;
    ok = Check(iree_stablehlo_io_module_create(
                   iree_runtime_instance_vm_instance(instance), harness.device,
                   harness.queues, iree_allocator_system(), &io_module),
               "create stablehlo_io module");
    if (ok) {
      ok = Check(iree_runtime_session_append_module(harness.session, io_module),
                 "append stablehlo_io module");
      iree_vm_module_release(io_module);
    }
  }
  if (ok) {
    ok = Check(iree_runtime_session_append_bytecode_module_from_memory(
                   harness.session, module_data, iree_allocator_null()),
               "append bytecode module");
  }

  const std::vector<float> first_scale = {2, 2, 2, 0.5f, 0.5f, 0.5f};
  const std::vector<float> second_scale = {-1, 0, 1, 2, 3, 4};
  ok = ok && harness.Feed(/*tick=*/true, first_scale) &&
       harness.Step(IREE_STATUS_OK, {22, 44, 66, 22, 27.5f, 33}) &&
       harness.ExpectWritten();

  // A missing `tick` fails the step after the `inputs` infeed, before any
  // outfeed, send or recv.
  ok = ok && harness.Feed(/*tick=*/false, second_scale) &&
       harness.Step(IREE_STATUS_UNAVAILABLE, {}) &&
       harness.ExpectNothingWritten();

  // The failed step left its recv queued, so the next step receives it.
  ok = ok && harness.Feed(/*tick=*/true, first_scale) &&
       harness.Step(IREE_STATUS_OK, {-11, 0, 33, 88, 165, 264}) &&
       harness.ExpectWritten();

  // Writes left unconsumed are each found and released once.
  const std::vector<float> first_scaled = {22, 44, 66, 22, 27.5f, 33};
  ok = ok && harness.Feed(/*tick=*/true, first_scale) &&
       harness.Step(IREE_STATUS_OK, first_scaled) &&
       harness.CountWritten() == 3;
  if (ok) {
    iree_vm_list_t* sums = nullptr;
    iree_vm_list_t* tock = nullptr;
    ok = harness.Feed(/*tick=*/true, first_scale) &&
         harness.Step(IREE_STATUS_OK, first_scaled) &&
         Check(iree_stablehlo_io_queues_pop_outfeed(harness.queues,
                                                    IREE_SV("sums"), &sums),
               "pop sums") &&
         Check(iree_stablehlo_io_queues_pop_outfeed(harness.queues,
                                                    IREE_SV("tock"), &tock),
               "pop tock") &&
         harness.CountWritten() == 1 && harness.CountWritten() == 0;
    iree_vm_list_release(sums);
    iree_vm_list_release(tock);
  }

  // A null token fence is already reached; a signalled fence lets the entry
  // pass its wait.
  ok = ok && harness.OrderedTock(nullptr, "ordered_tock with a null fence");
  if (ok) {
    iree_hal_semaphore_t* semaphore = nullptr;
    iree_hal_fence_t* fence = nullptr;
    ok = Check(iree_hal_semaphore_create(
                   harness.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                   IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore),
               "create semaphore") &&
         Check(iree_hal_fence_create_at(semaphore, 1, iree_allocator_system(),
                                        &fence),
               "create fence") &&
         Check(iree_hal_semaphore_signal(semaphore, 1, /*frontier=*/NULL),
               "signal semaphore") &&
         harness.OrderedTock(fence, "ordered_tock with a signalled fence");
    iree_hal_fence_release(fence);
    iree_hal_semaphore_release(semaphore);
  }
  // A failed token fence stops the entry before its ordered write.
  if (ok) {
    iree_hal_semaphore_t* semaphore = nullptr;
    iree_hal_fence_t* fence = nullptr;
    ok = Check(iree_hal_semaphore_create(
                   harness.device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                   IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore),
               "create semaphore") &&
         Check(iree_hal_fence_create_at(semaphore, 1, iree_allocator_system(),
                                        &fence),
               "create fence");
    if (ok) {
      iree_hal_semaphore_fail(
          semaphore, iree_make_status(IREE_STATUS_DATA_LOSS, "producer"));
      ok = harness.OrderedTockAfterFailure(fence);
    }
    iree_hal_fence_release(fence);
    iree_hal_semaphore_release(semaphore);
  }

  iree_stablehlo_io_queues_release(harness.queues);
  iree_runtime_session_release(harness.session);
  iree_hal_device_release(harness.device);
  ok = ok && RunLoopBounds(instance, module_data);
  iree_runtime_instance_release(instance);
  return ok;
}

// One session over bounded queues, for the loop cases.
struct BoundedLoop {
  iree_hal_device_t* device = nullptr;
  iree_runtime_session_t* session = nullptr;
  iree_stablehlo_io_queues_t* queues = nullptr;

  bool Create(iree_runtime_instance_t* instance,
              iree_const_byte_span_t module_data,
              iree_host_size_t entry_capacity,
              iree_string_view_t driver = IREE_SV("local-task")) {
    iree_stablehlo_io_queues_options_t options = {};
    options.entry_capacity = entry_capacity;
    options.max_config_length = 16;
    iree_runtime_session_options_t session_options;
    iree_runtime_session_options_initialize(&session_options);
    bool ok =
        Check(iree_runtime_instance_try_create_default_device(instance, driver,
                                                              &device),
              "create device") &&
        Check(iree_runtime_session_create_with_device(
                  instance, &session_options, device,
                  iree_runtime_instance_host_allocator(instance), &session),
              "create session") &&
        Check(iree_stablehlo_io_queues_create_with_options(
                  &options, iree_allocator_system(), &queues),
              "create bounded queues");
    iree_vm_module_t* io_module = nullptr;
    ok = ok &&
         Check(iree_stablehlo_io_module_create(
                   iree_runtime_instance_vm_instance(instance), device, queues,
                   iree_allocator_system(), &io_module),
               "create stablehlo_io module") &&
         Check(iree_runtime_session_append_module(session, io_module),
               "append stablehlo_io module") &&
         Check(iree_runtime_session_append_bytecode_module_from_memory(
                   session, module_data, iree_allocator_null()),
               "append bytecode module");
    iree_vm_module_release(io_module);
    return ok;
  }

  ~BoundedLoop() {
    iree_stablehlo_io_queues_release(queues);
    iree_runtime_session_release(session);
    iree_hal_device_release(device);
  }

  // A fence at 1 on a new semaphore at 0.
  bool PendingFence(iree_hal_semaphore_t** out_semaphore,
                    iree_hal_fence_t** out_fence) {
    return Check(iree_hal_semaphore_create(device, IREE_HAL_QUEUE_AFFINITY_ANY,
                                           0, IREE_HAL_SEMAPHORE_FLAG_NONE,
                                           out_semaphore),
                 "create semaphore") &&
           Check(iree_hal_fence_create_at(*out_semaphore, 1,
                                          iree_allocator_system(), out_fence),
                 "create fence");
  }

  // Calls |name| with coarse fences: |n| as a scalar when nonnegative, |wait|
  // (NULL is reached) and |signal|.
  iree_status_t Invoke(const char* name, int32_t n, iree_hal_fence_t* wait,
                       iree_hal_fence_t* signal) {
    iree_runtime_call_t call = {};
    IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
        session, iree_make_cstring_view(name), &call));
    iree_status_t status = iree_ok_status();
    if (n >= 0) {
      iree_hal_buffer_view_t* view = nullptr;
      iree_hal_buffer_params_t params = {};
      params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
      params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
      status = iree_hal_buffer_view_allocate_buffer_copy(
          device, iree_hal_device_allocator(device), 0, nullptr,
          IREE_HAL_ELEMENT_TYPE_INT_32, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
          params, iree_make_const_byte_span(&n, sizeof(n)), &view);
      if (iree_status_is_ok(status)) {
        status = iree_runtime_call_inputs_push_back_buffer_view(&call, view);
      }
      iree_hal_buffer_view_release(view);
    }
    iree_vm_ref_t wait_ref =
        wait ? iree_hal_fence_retain_ref(wait) : iree_vm_ref_null();
    iree_vm_ref_t signal_ref = iree_hal_fence_retain_ref(signal);
    iree_vm_list_t* inputs = iree_runtime_call_inputs(&call);
    if (iree_status_is_ok(status)) {
      status = iree_vm_list_push_ref_move(inputs, &wait_ref);
    }
    if (iree_status_is_ok(status)) {
      status = iree_vm_list_push_ref_move(inputs, &signal_ref);
    }
    iree_vm_ref_release(&wait_ref);
    iree_vm_ref_release(&signal_ref);
    if (iree_status_is_ok(status)) {
      status = iree_runtime_call_invoke(&call, 0);
    }
    iree_runtime_call_deinitialize(&call);
    return status;
  }

  // Pops the `loop` outfeeds and returns how many there were.
  int CountWritten() {
    int written = 0;
    for (;;) {
      iree_vm_list_t* values = nullptr;
      iree_status_t status = iree_stablehlo_io_queues_pop_outfeed(
          queues, IREE_SV("loop"), &values);
      iree_vm_list_release(values);
      if (!iree_status_is_ok(status)) {
        iree_status_ignore(status);
        return written;
      }
      ++written;
    }
  }
};

bool ExpectCode(iree_status_t status, iree_status_code_t expected,
                const char* label) {
  const iree_status_code_t code = iree_status_code(status);
  if (code != expected) {
    std::fprintf(stderr, "%s: expected %s, got ", label,
                 iree_status_code_string(expected));
    iree_status_fprint(stderr, status);
  }
  iree_status_free(status);
  return code == expected;
}

// Guards against a hang; a pass settles in milliseconds.
constexpr iree_duration_t kDeadlineMs = 10000;

// A fence at 1 on a semaphore at 0 that the case signals or fails. Whatever
// the case leaves pending is failed when it ends, so device work waiting on it
// settles before the device is released.
struct Gate {
  iree_hal_semaphore_t* semaphore = nullptr;
  iree_hal_fence_t* fence = nullptr;
  bool settled = false;

  bool Create(BoundedLoop& loop) {
    return loop.PendingFence(&semaphore, &fence);
  }
  bool Signal() {
    settled = Check(iree_hal_semaphore_signal(semaphore, 1, /*frontier=*/NULL),
                    "signal gate");
    return settled;
  }
  void Fail() {
    settled = true;
    iree_hal_semaphore_fail(semaphore,
                            iree_make_status(IREE_STATUS_DATA_LOSS, "gate"));
  }
  ~Gate() {
    if (semaphore && !settled) Fail();
    iree_hal_fence_release(fence);
    iree_hal_semaphore_release(semaphore);
  }
};

bool Report(const char* name, bool passed) {
  std::printf("%s %s\n", name, passed ? "PASS" : "FAIL");
  std::fflush(stdout);
  return passed;
}

// Pushes |count| token-only `rx` infeeds; the first is ready when |first_ready|
// is reached.
bool PushReceives(BoundedLoop& loop, int count, iree_hal_fence_t* first_ready) {
  for (int i = 0; i < count; ++i) {
    iree_vm_list_t* values = nullptr;
    bool ok = Check(MakeList({}, &values), "rx list") &&
              Check(iree_stablehlo_io_queues_push_infeed_ready(
                        loop.queues, IREE_SV("rx"), values,
                        i == 0 ? first_ready : nullptr),
                    "push rx");
    iree_vm_list_release(values);
    if (!ok) return false;
  }
  return true;
}

// Loops of host transfers against bounded queues. Every loop summary that
// may still be pending is admitted as an entry, so the capacity bounds the
// outfeeds and summaries a loop leaves behind a pending predecessor.
bool RunLoopBounds(iree_runtime_instance_t* instance,
                   iree_const_byte_span_t module_data) {
  bool ok = true;
  // @loop_four behind a pending predecessor: the first iteration's summary is
  // reached (none carried), the second admits one, and the third outfeed
  // finds the 3 entries taken. A failed predecessor fails all of them.
  {
    BoundedLoop loop;
    Gate predecessor, done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/3) &&
        predecessor.Create(loop) && done.Create(loop) &&
        ExpectCode(
            loop.Invoke("module.loop_four", -1, predecessor.fence, done.fence),
            IREE_STATUS_RESOURCE_EXHAUSTED, "admission past capacity") &&
        iree_stablehlo_io_queues_entry_count(loop.queues) == 3;
    predecessor.Fail();
    passed = passed &&
             Check(iree_stablehlo_io_queues_wait_idle(
                       loop.queues, iree_make_timeout_ms(kDeadlineMs)),
                   "settle after failure") &&
             loop.CountWritten() == 0 &&
             iree_stablehlo_io_queues_entry_count(loop.queues) == 0;
    ok = Report("PendingPredecessorBoundsAdmissions", passed) && ok;
  }
  // The two outfeeds admitted before the refusal complete once the
  // predecessor is reached, and the summary between them settles.
  {
    BoundedLoop loop;
    Gate predecessor, done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/3) &&
        predecessor.Create(loop) && done.Create(loop) &&
        ExpectCode(
            loop.Invoke("module.loop_four", -1, predecessor.fence, done.fence),
            IREE_STATUS_RESOURCE_EXHAUSTED, "admission past capacity") &&
        predecessor.Signal() &&
        Check(iree_stablehlo_io_queues_wait_idle(
                  loop.queues, iree_make_timeout_ms(kDeadlineMs)),
              "settle after signal");
    const int written = passed ? loop.CountWritten() : -1;
    passed = passed && written == 2 &&
             iree_stablehlo_io_queues_entry_count(loop.queues) == 0;
    if (!passed) std::fprintf(stderr, "  written: %d\n", written);
    ok = Report("RefusedLoopWritesAdmitted", passed) && ok;
  }
  // Room for 4 outfeeds and 3 summaries: the call returns before the
  // predecessor is reached and completes after it.
  {
    BoundedLoop loop;
    Gate predecessor, done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/7) &&
        predecessor.Create(loop) && done.Create(loop) &&
        Check(
            loop.Invoke("module.loop_four", -1, predecessor.fence, done.fence),
            "loop_four") &&
        ExpectCode(iree_hal_fence_query(done.fence), IREE_STATUS_DEFERRED,
                   "completion pending") &&
        predecessor.Signal() &&
        Check(iree_hal_fence_wait(done.fence, iree_make_timeout_ms(kDeadlineMs),
                                  IREE_ASYNC_WAIT_FLAG_NONE),
              "completion");
    const int written = passed ? loop.CountWritten() : -1;
    passed = passed && written == 4;
    if (!passed) std::fprintf(stderr, "  written: %d\n", written);
    ok = Report("SignalledPredecessorDrains", passed) && ok;
  }
  // A failed predecessor fails the completion; it never reads as reached.
  {
    BoundedLoop loop;
    Gate predecessor, done;
    bool passed = loop.Create(instance, module_data, /*entry_capacity=*/7) &&
                  predecessor.Create(loop) && done.Create(loop) &&
                  Check(loop.Invoke("module.loop_four", -1, predecessor.fence,
                                    done.fence),
                        "loop_four");
    predecessor.Fail();
    if (passed) {
      iree_status_t status =
          iree_hal_fence_wait(done.fence, iree_make_timeout_ms(kDeadlineMs),
                              IREE_ASYNC_WAIT_FLAG_NONE);
      const iree_status_code_t code = iree_status_code(status);
      iree_status_free(status);
      passed = code != IREE_STATUS_OK &&
               code != IREE_STATUS_DEADLINE_EXCEEDED &&
               Check(iree_stablehlo_io_queues_wait_idle(
                         loop.queues, iree_make_timeout_ms(kDeadlineMs)),
                     "settle") &&
               loop.CountWritten() == 0;
    }
    ok = Report("FailedPredecessorFailsCompletion", passed) && ok;
  }
  // The oldest receive stays pending while later ones are ready. Each later
  // iteration admits two summaries holding it, and the call is refused once
  // they fill the capacity. Unbounded, they grow with the trip count.
  {
    BoundedLoop loop;
    Gate ready, done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/8) &&
        ready.Create(loop) && done.Create(loop) &&
        PushReceives(loop, 6, ready.fence) &&
        ExpectCode(loop.Invoke("module.receive_loop", -1, nullptr, done.fence),
                   IREE_STATUS_RESOURCE_EXHAUSTED, "summary past capacity");
    const iree_host_size_t held =
        passed ? iree_stablehlo_io_queues_entry_count(loop.queues) : 0;
    passed = passed && held <= 8;
    if (passed) {
      ready.Signal();
      passed = Check(iree_stablehlo_io_queues_wait_idle(
                         loop.queues, iree_make_timeout_ms(kDeadlineMs)),
                     "settle after signal");
    }
    // Only unconsumed receives remain: at least the first two were consumed.
    const iree_host_size_t left =
        passed ? iree_stablehlo_io_queues_entry_count(loop.queues) : 0;
    passed = passed && left <= 4;
    if (!passed) {
      std::fprintf(stderr, "  held %zu, left %zu\n", (size_t)held,
                   (size_t)left);
    }
    ok = Report("PendingReceiveBoundsSummaries", passed) && ok;
  }
  {
    BoundedLoop loop;
    Gate ready, done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/0) &&
        ready.Create(loop) && done.Create(loop) &&
        PushReceives(loop, 6, ready.fence) &&
        Check(loop.Invoke("module.receive_loop", -1, nullptr, done.fence),
              "receive_loop");
    // The first receive and 2 summaries for each of the 5 later iterations.
    const iree_host_size_t held =
        passed ? iree_stablehlo_io_queues_entry_count(loop.queues) : 0;
    passed = passed && held >= 11;
    ready.Fail();
    passed =
        passed && Check(iree_stablehlo_io_queues_wait_idle(
                            loop.queues, iree_make_timeout_ms(kDeadlineMs)),
                        "settle after failure");
    // The failed receive returns to its queue; the summaries are gone.
    const iree_host_size_t left =
        passed ? iree_stablehlo_io_queues_entry_count(loop.queues) : 0;
    passed = passed && left == 1;
    if (!passed) {
      std::fprintf(stderr, "  held %zu, left %zu\n", (size_t)held,
                   (size_t)left);
    }
    ok = Report("UnboundedSummariesGrowAndSettle", passed) && ok;
  }
  // Shutdown refuses new calls; the summaries already admitted still drain.
  {
    BoundedLoop loop;
    Gate ready, done, again;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/0) &&
        ready.Create(loop) && done.Create(loop) && again.Create(loop) &&
        PushReceives(loop, 6, ready.fence) &&
        Check(loop.Invoke("module.receive_loop", -1, nullptr, done.fence),
              "receive_loop");
    iree_stablehlo_io_queues_shutdown(loop.queues);
    passed =
        passed &&
        ExpectCode(iree_stablehlo_io_queues_wait_idle(loop.queues,
                                                      iree_immediate_timeout()),
                   IREE_STATUS_DEADLINE_EXCEEDED, "summaries pending") &&
        ExpectCode(loop.Invoke("module.loop_four", -1, nullptr, again.fence),
                   IREE_STATUS_FAILED_PRECONDITION, "refused after shutdown") &&
        ready.Signal() &&
        Check(iree_stablehlo_io_queues_wait_idle(
                  loop.queues, iree_make_timeout_ms(kDeadlineMs)),
              "drain") &&
        Check(iree_hal_fence_wait(done.fence, iree_make_timeout_ms(kDeadlineMs),
                                  IREE_ASYNC_WAIT_FLAG_NONE),
              "completion") &&
        iree_stablehlo_io_queues_entry_count(loop.queues) == 0;
    ok = Report("ShutdownDrainsSummaries", passed) && ok;
  }
  // On local-sync each queue operation completes as it is submitted, so
  // every carried summary is reached: room for the 4 outfeeds alone suffices.
  {
    BoundedLoop loop;
    Gate done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/4,
                    IREE_SV("local-sync")) &&
        done.Create(loop) &&
        Check(loop.Invoke("module.loop_four", -1, nullptr, done.fence),
              "loop_four") &&
        Check(iree_hal_fence_wait(done.fence, iree_make_timeout_ms(kDeadlineMs),
                                  IREE_ASYNC_WAIT_FLAG_NONE),
              "completion") &&
        loop.CountWritten() == 4;
    ok = Report("ReachedSummariesTakeTheFastPath", passed) && ok;
  }
  // Zero iterations admit nothing and complete.
  {
    BoundedLoop loop;
    Gate done;
    bool passed =
        loop.Create(instance, module_data, /*entry_capacity=*/2) &&
        done.Create(loop) &&
        Check(loop.Invoke("module.loop_outfeeds", 0, /*wait=*/nullptr,
                          done.fence),
              "loop_outfeeds") &&
        Check(iree_hal_fence_wait(done.fence, iree_make_timeout_ms(kDeadlineMs),
                                  IREE_ASYNC_WAIT_FLAG_NONE),
              "completion") &&
        loop.CountWritten() == 0;
    ok = Report("ZeroIterationsComplete", passed) && ok;
  }
  return ok;
}

}  // namespace

int main() {
  const auto* module_toc =
      iree_tests_e2e_native_bindings_host_streaming_create();
  return Run(iree_make_const_byte_span(module_toc->data, module_toc->size)) ? 0
                                                                            : 1;
}
