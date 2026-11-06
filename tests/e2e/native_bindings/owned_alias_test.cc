// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0

#include <iree/base/status_cc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/base/allocator.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/runtime/api.h"
#include "iree/vm/native_module_cc.h"
#include "tests/e2e/native_bindings/owned_alias_module_c.h"
#if defined(IREE_TESTS_NATIVE_ALIAS_NESTED)
#include "tests/e2e/native_bindings/native_alias_nested_module_c.h"
#endif

namespace {
struct Shared {
  std::mutex mutex;
  std::mutex threads_mutex;
  std::vector<std::thread> threads;
  std::vector<int32_t> events;
  std::chrono::steady_clock::time_point producer_started;
  std::chrono::steady_clock::time_point producer_completed;
  std::chrono::steady_clock::time_point mutate_entered;
  int repeat_count = 0;
  // Makes the delayed producer fail instead of writing.
  bool fail_producer = false;
  int multi_count = 0;
  iree::vm::ref<iree_hal_buffer_t> repeat_buffer;
  iree_device_size_t repeat_offset = 0;
  iree_device_size_t repeat_length = 0;
  iree::vm::ref<iree_hal_buffer_t> multi_buffer;
  iree_device_size_t multi_offset = 0;
  iree_device_size_t multi_length = 0;
  int dynamic_count = 0;
  iree::vm::ref<iree_hal_buffer_t> dynamic_buffer;
  iree_device_size_t dynamic_offset = 0;
  iree_device_size_t dynamic_length = 0;
  void Append(int32_t event) {
    std::lock_guard<std::mutex> lock(mutex);
    events.push_back(event);
  }
  void Spawn(std::thread thread) {
    std::lock_guard<std::mutex> lock(threads_mutex);
    threads.push_back(std::move(thread));
  }
  void JoinThreads() {
    std::vector<std::thread> pending;
    {
      std::lock_guard<std::mutex> lock(threads_mutex);
      pending.swap(threads);
    }
    for (auto& thread : pending)
      if (thread.joinable()) thread.join();
  }
  void Reset() {
    JoinThreads();
    std::lock_guard<std::mutex> lock(mutex);
    events.clear();
    producer_started = {};
    producer_completed = {};
    mutate_entered = {};
  }
};

struct State {
  std::shared_ptr<Shared> shared;
  iree::Status Wait(iree_hal_fence_t* wait, iree_hal_fence_t* signal) {
    if (!wait || !signal)
      return iree::Status(iree::StatusCode::kFailedPrecondition,
                          "missing fence");
    return iree_hal_fence_wait(wait, iree_infinite_timeout(),
                               IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree::Status Write(iree_hal_buffer_view_t* view, const int32_t* values,
                     size_t count) {
    auto* buffer = iree_hal_buffer_view_buffer(view);
    iree_hal_buffer_mapping_t mapping = {};
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
        /*byte_offset=*/0, count * sizeof(int32_t), &mapping));
    std::memcpy(mapping.contents.data, values, count * sizeof(int32_t));
    return iree_hal_buffer_unmap_range(&mapping);
  }
  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> Produce(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(Wait(wait.get(), signal.get()));
    shared->Append(10);
    {
      std::lock_guard<std::mutex> lock(shared->mutex);
      shared->producer_started = std::chrono::steady_clock::now();
    }
    auto retained = input;
    auto retained_signal = signal;
    auto state = shared;
    shared->Spawn(std::thread([state, input = std::move(retained),
                               signal = std::move(retained_signal)]() mutable {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      auto* buffer = iree_hal_buffer_view_buffer(input.get());
      iree_hal_buffer_mapping_t mapping = {};
      iree_status_t status =
          state->fail_producer
              ? iree_make_status(IREE_STATUS_DATA_LOSS,
                                 "injected producer failure")
              : iree_hal_buffer_map_range(
                    buffer, IREE_HAL_MAPPING_MODE_SCOPED,
                    IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
                    /*byte_offset=*/0, 16, &mapping);
      if (iree_status_is_ok(status)) {
        const int32_t first = 17;
        std::memcpy(mapping.contents.data, &first, sizeof(first));
        status = iree_hal_buffer_unmap_range(&mapping);
      }
      if (iree_status_is_ok(status)) {
        {
          std::lock_guard<std::mutex> lock(state->mutex);
          state->producer_completed = std::chrono::steady_clock::now();
        }
        state->Append(11);
        status = iree_hal_fence_signal(signal.get());
      }
      // The caller waits on |signal|, so every failure has to reach it.
      if (!iree_status_is_ok(status)) iree_hal_fence_fail(signal.get(), status);
    }));
    return input;
  }
  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> MutateImpl(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal, bool fail) {
    IREE_RETURN_IF_ERROR(Wait(wait.get(), signal.get()));
    auto* buffer = iree_hal_buffer_view_buffer(input.get());
    iree_hal_buffer_mapping_t read = {};
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
        /*byte_offset=*/0, 4, &read));
    int32_t first = 0;
    std::memcpy(&first, read.contents.data, sizeof(first));
    IREE_RETURN_IF_ERROR(iree_hal_buffer_unmap_range(&read));
    if (first != 17)
      return iree::Status(iree::StatusCode::kFailedPrecondition,
                          "producer value missing");
    {
      std::lock_guard<std::mutex> lock(shared->mutex);
      shared->mutate_entered = std::chrono::steady_clock::now();
    }
    shared->Append(fail ? 30 : 20);
    const int32_t values[] = {42, 42, 42, 42};
    IREE_RETURN_IF_ERROR(Write(input.get(), values, 4));
    shared->multi_buffer =
        iree::vm::retain_ref(iree_hal_buffer_allocated_buffer(buffer));
    shared->multi_offset = iree_hal_buffer_byte_offset(buffer);
    shared->multi_length = iree_hal_buffer_byte_length(buffer);
    if (fail) {
      iree_hal_fence_fail(signal.get(),
                          iree_make_status(IREE_STATUS_FAILED_PRECONDITION));
    } else {
      IREE_RETURN_IF_ERROR(iree_hal_fence_signal(signal.get()));
    }
    return input;
  }
  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> Mutate(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal) {
    return MutateImpl(std::move(input), std::move(wait), std::move(signal),
                      false);
  }
  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> MutateFail(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal) {
    return MutateImpl(std::move(input), std::move(wait), std::move(signal),
                      true);
  }
  iree::Status Mark(int32_t tag, iree::vm::ref<iree_hal_fence_t>,
                    iree::vm::ref<iree_hal_fence_t> signal) {
    shared->Append(tag);
    return iree::Status(iree_hal_fence_signal(signal.get()));
  }
  iree::StatusOr<std::tuple<iree::vm::ref<iree_hal_buffer_view_t>,
                            iree::vm::ref<iree_hal_buffer_view_t>>>
  Repeat(iree::vm::ref<iree_hal_buffer_view_t> input,
         iree::vm::ref<iree_hal_fence_t> wait,
         iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(Wait(wait.get(), signal.get()));
    const int32_t values[4] = {42, 42, 42, 42};
    IREE_RETURN_IF_ERROR(Write(input.get(), values, 4));
    ++shared->repeat_count;
    auto* buffer = iree_hal_buffer_view_buffer(input.get());
    shared->repeat_buffer =
        iree::vm::retain_ref(iree_hal_buffer_allocated_buffer(buffer));
    shared->repeat_offset = iree_hal_buffer_byte_offset(buffer);
    shared->repeat_length = iree_hal_buffer_byte_length(buffer);
    IREE_RETURN_IF_ERROR(iree_hal_fence_signal(signal.get()));
    return std::make_tuple(input, input);
  }
  iree::StatusOr<std::tuple<iree::vm::ref<iree_hal_buffer_view_t>,
                            iree::vm::ref<iree_hal_buffer_view_t>, int32_t>>
  Multi(int32_t prefix, iree::vm::ref<iree_hal_buffer_view_t> input,
        iree::vm::ref<iree_hal_buffer_view_t> sibling,
        iree::vm::ref<iree_hal_fence_t> wait,
        iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(Wait(wait.get(), signal.get()));
    const int32_t values[4] = {41, 41, 41, 41};
    IREE_RETURN_IF_ERROR(Write(input.get(), values, 4));
    ++shared->multi_count;
    auto* buffer = iree_hal_buffer_view_buffer(input.get());
    shared->multi_buffer =
        iree::vm::retain_ref(iree_hal_buffer_allocated_buffer(buffer));
    shared->multi_offset = iree_hal_buffer_byte_offset(buffer);
    shared->multi_length = iree_hal_buffer_byte_length(buffer);
    IREE_RETURN_IF_ERROR(iree_hal_fence_signal(signal.get()));
    return std::make_tuple(input, sibling, prefix + 100);
  }
  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> ReshapeMutate(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(iree_hal_fence_wait(
        wait.get(), iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    iree_hal_dim_t input_shape[2] = {};
    IREE_RETURN_IF_ERROR(
        iree_hal_buffer_view_shape(input.get(), 2, input_shape, nullptr));
    if (input_shape[0] != 2 || input_shape[1] != 3)
      return iree::Status(iree::StatusCode::kFailedPrecondition,
                          "unexpected dynamic input shape");
    auto* buffer = iree_hal_buffer_view_buffer(input.get());
    iree_hal_buffer_mapping_t mapping = {};
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
        /*byte_offset=*/0, 6 * sizeof(int32_t), &mapping));
    const int32_t values[6] = {42, 43, 44, 45, 46, 47};
    std::memcpy(mapping.contents.data, values, sizeof(values));
    IREE_RETURN_IF_ERROR(iree_hal_buffer_unmap_range(&mapping));
    const iree_hal_dim_t output_shape[2] = {3, 2};
    iree_hal_buffer_view_t* output = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_buffer_view_create(
        buffer, 2, output_shape, iree_hal_buffer_view_element_type(input.get()),
        iree_hal_buffer_view_encoding_type(input.get()),
        iree_allocator_system(), &output));
    shared->dynamic_buffer =
        iree::vm::retain_ref(iree_hal_buffer_allocated_buffer(buffer));
    shared->dynamic_offset = iree_hal_buffer_byte_offset(buffer);
    shared->dynamic_length = iree_hal_buffer_view_byte_length(output);
    ++shared->dynamic_count;
    IREE_RETURN_IF_ERROR(iree_hal_fence_signal(signal.get()));
    return output;
  }
  iree::StatusOr<std::tuple<iree::vm::ref<iree_hal_buffer_view_t>,
                            iree::vm::ref<iree_hal_buffer_view_t>>>
  ReshapeRepeat(iree::vm::ref<iree_hal_buffer_view_t> input,
                iree::vm::ref<iree_hal_fence_t> wait,
                iree::vm::ref<iree_hal_fence_t> signal) {
    auto reshaped = ReshapeMutate(input, std::move(wait), std::move(signal));
    if (!reshaped.ok()) return std::move(reshaped).status();
    return std::make_tuple(std::move(input), std::move(reshaped).value());
  }
};

const iree::vm::NativeFunction<State> kFunctions[] = {
    iree::vm::MakeNativeFunction("produce", &State::Produce),
    iree::vm::MakeNativeFunction("mutate", &State::Mutate),
    iree::vm::MakeNativeFunction("mutate_fail", &State::MutateFail),
    iree::vm::MakeNativeFunction("mark", &State::Mark),
    iree::vm::MakeNativeFunction("repeat", &State::Repeat),
    iree::vm::MakeNativeFunction("multi", &State::Multi),
    iree::vm::MakeNativeFunction("reshape_mutate", &State::ReshapeMutate),
    iree::vm::MakeNativeFunction("reshape_repeat", &State::ReshapeRepeat),
};

class NativeModule final : public iree::vm::NativeModule<State> {
 public:
  NativeModule(iree_hal_device_t*, iree_vm_instance_t* instance,
               iree_allocator_t allocator)
      : iree::vm::NativeModule<State>(
            "native_alias", 0, instance, allocator,
            iree::span<const iree::vm::NativeFunction<State>>(kFunctions)),
        shared(std::make_shared<Shared>()) {}
  std::shared_ptr<Shared> shared;

 protected:
  iree::StatusOr<std::unique_ptr<State>> CreateState(
      iree_allocator_t) override {
    auto state = std::make_unique<State>();
    state->shared = shared;
    return state;
  }
  iree::StatusOr<std::unique_ptr<State>> ForkState(
      State*, iree_allocator_t allocator) override {
    return CreateState(allocator);
  }
};

bool Check(iree_status_t status, const char* what) {
  if (iree_status_is_ok(status)) return true;
  std::fprintf(stderr, "%s: ", what);
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return false;
}
iree_hal_buffer_view_t* Allocate(iree_hal_device_t* device,
                                 const int32_t* values, size_t count) {
  const iree_hal_dim_t dims[1] = {static_cast<iree_hal_dim_t>(count)};
  iree_hal_buffer_view_t* view = nullptr;
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (!Check(iree_hal_buffer_view_allocate_buffer_copy(
                 device, iree_hal_device_allocator(device), 1, dims,
                 IREE_HAL_ELEMENT_TYPE_SINT_32,
                 IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
                 iree_make_const_byte_span(values, count * sizeof(int32_t)),
                 &view),
             "allocate"))
    return nullptr;
  return view;
}
iree_hal_buffer_view_t* Allocate2D(iree_hal_device_t* device,
                                   const int32_t* values, iree_hal_dim_t rows,
                                   iree_hal_dim_t columns) {
  const iree_hal_dim_t dims[2] = {rows, columns};
  iree_hal_buffer_view_t* view = nullptr;
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (!Check(iree_hal_buffer_view_allocate_buffer_copy(
                 device, iree_hal_device_allocator(device), 2, dims,
                 IREE_HAL_ELEMENT_TYPE_SINT_32,
                 IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
                 iree_make_const_byte_span(values,
                                           rows * columns * sizeof(int32_t)),
                 &view),
             "allocate 2d"))
    return nullptr;
  return view;
}
bool Read(iree_hal_device_t* device, iree_hal_buffer_view_t* view,
          int32_t* values, size_t count) {
  return Check(
      iree_hal_device_transfer_d2h(
          device, iree_hal_buffer_view_buffer(view), /*source_offset=*/0,
          values, count * sizeof(int32_t),
          IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()),
      "read");
}

iree_hal_buffer_view_t* CreateInput(iree_hal_device_t* device) {
  const int32_t values[] = {5, 23, 29, 31};
  return Allocate(device, values, 4);
}
bool ReadFour(iree_hal_device_t* device, iree_hal_buffer_view_t* view,
              std::array<int32_t, 4>* values) {
  return Read(device, view, values->data(), values->size());
}
bool RunDelayed(iree_runtime_session_t* session, iree_hal_device_t* device,
                const std::shared_ptr<Shared>& shared, bool fail) {
  shared->Reset();
  auto* input = CreateInput(device);
  iree_runtime_call_t call = {};
  const char* name = fail ? "module.run_fail" : "module.run_delayed";
  bool ok = input && Check(iree_runtime_call_initialize_by_name(
                               session, iree_make_cstring_view(name), &call),
                           "init delayed");
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               "push delayed input");
  iree_status_t status =
      ok ? iree_runtime_call_invoke(&call, 0) : iree_ok_status();
  const iree_status_code_t expected =
      fail ? IREE_STATUS_FAILED_PRECONDITION : IREE_STATUS_OK;
  if (iree_status_code(status) != expected) {
    std::fprintf(stderr, "delayed status mismatch\n");
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    ok = false;
  } else if (!iree_status_is_ok(status))
    iree_status_free(status);
  shared->JoinThreads();
  bool passed = false;
  if (ok && !fail) {
    std::array<iree_hal_buffer_view_t*, 3> out{};
    for (auto& view : out)
      if (ok)
        ok =
            Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &view),
                  "pop delayed output");
    std::array<int32_t, 4> caller{}, original{}, snapshot{}, result{};
    if (ok)
      ok = ReadFour(device, input, &caller) &&
           ReadFour(device, out[0], &original) &&
           ReadFour(device, out[1], &snapshot) &&
           ReadFour(device, out[2], &result);
    const std::array<int32_t, 4> expected_original = {5, 23, 29, 31},
                                 expected_snapshot = {17, 23, 29, 31},
                                 expected_result = {42, 42, 42, 42};
    const auto delay = shared->producer_completed - shared->producer_started;
    const bool ordered = shared->producer_started.time_since_epoch().count() &&
                         shared->mutate_entered >= shared->producer_completed &&
                         delay >= std::chrono::milliseconds(40);
    auto* result_buffer =
        out[2] ? iree_hal_buffer_view_buffer(out[2]) : nullptr;
    const bool same_storage =
        result_buffer &&
        shared->multi_buffer.get() ==
            iree_hal_buffer_allocated_buffer(result_buffer) &&
        shared->multi_offset == iree_hal_buffer_byte_offset(result_buffer) &&
        shared->multi_length == iree_hal_buffer_byte_length(result_buffer);
    passed =
        ok && caller == expected_original && original == expected_original &&
        snapshot == expected_snapshot && result == expected_result && ordered &&
        shared->events == std::vector<int32_t>{10, 11, 20, 9} && same_storage;
    std::printf(
        "delayed: caller=%d snapshot=%d result=%d ordered=%d storage=%d "
        "events=%zu %s\n",
        caller[0], snapshot[0], result[0], ordered, same_storage,
        shared->events.size(), passed ? "PASS" : "FAIL");
    for (auto* view : out)
      if (view) iree_hal_buffer_view_release(view);
  } else if (ok) {
    std::array<int32_t, 4> caller{};
    ok = ReadFour(device, input, &caller);
    passed = ok && caller == std::array<int32_t, 4>{5, 23, 29, 31} &&
             shared->events == std::vector<int32_t>{10, 11, 30};
    std::printf("failure: caller=%d events=%zu mark_skipped=%d %s\n", caller[0],
                shared->events.size(),
                shared->events == std::vector<int32_t>{10, 11, 30},
                passed ? "PASS" : "FAIL");
  }
  iree_runtime_call_deinitialize(&call);
  if (input) iree_hal_buffer_view_release(input);
  return passed;
}

bool RunRepeat(iree_runtime_session_t* session, iree_hal_device_t* device,
               const std::shared_ptr<Shared>& shared, bool update = false) {
  shared->repeat_count = 0;
  const int32_t initial[] = {1, 2, 3, 4};
  auto* input = Allocate(device, initial, 4);
  iree_runtime_call_t call = {};
  bool ok = input &&
            Check(iree_runtime_call_initialize_by_name(
                      session,
                      iree_make_cstring_view(update ? "module.run_repeat_update"
                                                    : "module.run_repeat"),
                      &call),
                  "init repeat");
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               "push repeat input");
  if (ok) ok = Check(iree_runtime_call_invoke(&call, 0), "invoke repeat");
  std::array<iree_hal_buffer_view_t*, 3> outputs = {};
  for (auto& output : outputs)
    if (ok)
      ok =
          Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
                "pop repeat output");
  std::array<std::array<int32_t, 4>, 3> values = {};
  for (int i = 0; i < 3 && ok; ++i)
    ok = Read(device, outputs[i], values[i].data(), 4);
  std::array<int32_t, 4> caller_input = {};
  if (ok) ok = Read(device, input, caller_input.data(), caller_input.size());
  auto* first_buffer =
      outputs[1] ? iree_hal_buffer_view_buffer(outputs[1]) : nullptr;
  auto* second_buffer =
      outputs[2] ? iree_hal_buffer_view_buffer(outputs[2]) : nullptr;
  const bool one_group =
      first_buffer && second_buffer &&
      (update || shared->repeat_buffer.get() ==
                     iree_hal_buffer_allocated_buffer(first_buffer)) &&
      shared->repeat_buffer.get() ==
          iree_hal_buffer_allocated_buffer(second_buffer) &&
      (update ||
       shared->repeat_offset == iree_hal_buffer_byte_offset(first_buffer)) &&
      shared->repeat_offset == iree_hal_buffer_byte_offset(second_buffer) &&
      (update ||
       shared->repeat_length == iree_hal_buffer_byte_length(first_buffer)) &&
      shared->repeat_length == iree_hal_buffer_byte_length(second_buffer);
  bool passed =
      ok && caller_input == std::array<int32_t, 4>{1, 2, 3, 4} &&
      values[0] == caller_input &&
      values[1] == std::array<int32_t, 4>{update ? 99 : 42, 42, 42, 42} &&
      values[2] == std::array<int32_t, 4>{42, 42, 42, 42} &&
      shared->repeat_count == 1 && one_group;
  std::printf(
      "repeat: caller_input=%d original=%d outputs=%d/%d one_group=%d "
      "callbacks=%d %s\n",
      caller_input[0], values[0][0], values[1][0], values[2][0], one_group,
      shared->repeat_count, passed ? "PASS" : "FAIL");
  for (auto* output : outputs)
    if (output) iree_hal_buffer_view_release(output);
  iree_runtime_call_deinitialize(&call);
  if (input) iree_hal_buffer_view_release(input);
  return passed;
}

bool RunMulti(iree_runtime_session_t* session, iree_hal_device_t* device,
              const std::shared_ptr<Shared>& shared) {
  const int32_t a[] = {1, 2, 3, 4};
  const int32_t b[] = {5, 6};
  auto* input = Allocate(device, a, 4);
  auto* sibling = Allocate(device, b, 2);
  iree_runtime_call_t call = {};
  bool ok =
      input && sibling &&
      Check(iree_runtime_call_initialize_by_name(
                session, iree_make_cstring_view("module.run_multi"), &call),
            "init multi");
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               "push multi input");
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, sibling),
               "push multi sibling");
  if (ok) ok = Check(iree_runtime_call_invoke(&call, 0), "invoke multi");
  iree_hal_buffer_view_t *original = nullptr, *updated = nullptr,
                         *out_sibling = nullptr;
  if (ok)
    ok =
        Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &original),
              "pop original") &&
        Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &updated),
              "pop tied") &&
        Check(iree_runtime_call_outputs_pop_front_buffer_view(&call,
                                                              &out_sibling),
              "pop sibling");
  iree_vm_value_t scalar_value = iree_vm_value_make_none();
  if (ok)
    ok = Check(iree_vm_list_get_value_as(iree_runtime_call_outputs(&call), 0,
                                         IREE_VM_VALUE_TYPE_I32, &scalar_value),
               "read scalar");
  std::array<int32_t, 4> original_values = {}, updated_values = {},
                         source_values = {};
  std::array<int32_t, 2> sibling_values = {}, retained_sibling_values = {};
  if (ok)
    ok = Read(device, original, original_values.data(), 4) &&
         Read(device, updated, updated_values.data(), 4) &&
         Read(device, out_sibling, sibling_values.data(), 2) &&
         Read(device, input, source_values.data(), 4) &&
         Read(device, sibling, retained_sibling_values.data(), 2);
  auto* updated_buffer =
      updated ? iree_hal_buffer_view_buffer(updated) : nullptr;
  const bool nonzero_tie =
      updated_buffer &&
      shared->multi_buffer.get() ==
          iree_hal_buffer_allocated_buffer(updated_buffer) &&
      shared->multi_offset == iree_hal_buffer_byte_offset(updated_buffer) &&
      shared->multi_length == iree_hal_buffer_byte_length(updated_buffer);
  bool passed = ok && original_values == std::array<int32_t, 4>{1, 2, 3, 4} &&
                source_values == original_values &&
                updated_values == std::array<int32_t, 4>{41, 41, 41, 41} &&
                sibling_values == std::array<int32_t, 2>{5, 6} &&
                scalar_value.i32 == 107 &&
                retained_sibling_values == std::array<int32_t, 2>{5, 6} &&
                shared->multi_count == 1 && nonzero_tie;
  std::printf(
      "multi: original=%d result=%d sibling=%d/%d scalar=%d nonzero_tie=%d "
      "callbacks=%d %s\n",
      original_values[0], updated_values[0], sibling_values[0],
      sibling_values[1], scalar_value.i32, nonzero_tie, shared->multi_count,
      passed ? "PASS" : "FAIL");
  if (original) iree_hal_buffer_view_release(original);
  if (updated) iree_hal_buffer_view_release(updated);
  if (out_sibling) iree_hal_buffer_view_release(out_sibling);
  iree_runtime_call_deinitialize(&call);
  if (input) iree_hal_buffer_view_release(input);
  if (sibling) iree_hal_buffer_view_release(sibling);
  return passed;
}

bool RunDynamic(iree_runtime_session_t* session, iree_hal_device_t* device,
                const std::shared_ptr<Shared>& shared) {
  const int32_t input_values[6] = {1, 2, 3, 4, 5, 6};
  const int32_t output_values[6] = {42, 43, 44, 45, 46, 47};
  auto* input = Allocate2D(device, input_values, 2, 3);
  shared->dynamic_count = 0;
  iree_runtime_call_t call = {};
  bool ok =
      input &&
      Check(iree_runtime_call_initialize_by_name(
                session, iree_make_cstring_view("module.run_dynamic"), &call),
            "init dynamic");
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               "push dynamic input");
  if (ok) ok = Check(iree_runtime_call_invoke(&call, 0), "invoke dynamic");
  iree_hal_buffer_view_t *original = nullptr, *output = nullptr;
  if (ok)
    ok =
        Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &original),
              "pop dynamic original") &&
        Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
              "pop dynamic output");
  int32_t caller_values[6] = {}, original_values[6] = {}, result_values[6] = {};
  if (ok)
    ok = Read(device, input, caller_values, 6) &&
         Read(device, original, original_values, 6) &&
         Read(device, output, result_values, 6);
  iree_hal_dim_t caller_shape[2] = {}, original_shape[2] = {},
                 output_shape[2] = {};
  if (ok)
    ok = Check(iree_hal_buffer_view_shape(input, 2, caller_shape, nullptr),
               "read dynamic caller shape") &&
         Check(iree_hal_buffer_view_shape(original, 2, original_shape, nullptr),
               "read dynamic original shape") &&
         Check(iree_hal_buffer_view_shape(output, 2, output_shape, nullptr),
               "read dynamic output shape");
  auto* output_buffer = output ? iree_hal_buffer_view_buffer(output) : nullptr;
  const bool same_storage =
      output_buffer &&
      shared->dynamic_buffer.get() ==
          iree_hal_buffer_allocated_buffer(output_buffer) &&
      shared->dynamic_offset == iree_hal_buffer_byte_offset(output_buffer) &&
      shared->dynamic_length == iree_hal_buffer_view_byte_length(output);
  const bool passed =
      ok && shared->dynamic_count == 1 && same_storage &&
      std::memcmp(caller_values, input_values, sizeof(input_values)) == 0 &&
      std::memcmp(original_values, input_values, sizeof(input_values)) == 0 &&
      std::memcmp(result_values, output_values, sizeof(output_values)) == 0 &&
      caller_shape[0] == 2 && caller_shape[1] == 3 && original_shape[0] == 2 &&
      original_shape[1] == 3 && output_shape[0] == 3 && output_shape[1] == 2 &&
      shared->dynamic_length == sizeof(output_values);
  std::printf(
      "dynamic: caller=%d original=%d output=%d shape=%lldx%lld "
      "same_storage=%d bytes=%lld calls=%d %s\n",
      caller_values[0], original_values[0], result_values[0],
      static_cast<long long>(output_shape[0]),
      static_cast<long long>(output_shape[1]), same_storage,
      static_cast<long long>(shared->dynamic_length), shared->dynamic_count,
      passed ? "PASS" : "FAIL");
  if (original) iree_hal_buffer_view_release(original);
  if (output) iree_hal_buffer_view_release(output);
  iree_runtime_call_deinitialize(&call);
  if (input) iree_hal_buffer_view_release(input);
  return passed;
}
// A failing delayed producer fails the call; its worker is joined.
bool RunProducerFailure(iree_runtime_session_t* session,
                        iree_hal_device_t* device,
                        const std::shared_ptr<Shared>& shared) {
  shared->Reset();
  shared->fail_producer = true;
  auto* input = CreateInput(device);
  iree_runtime_call_t call = {};
  bool ok =
      input &&
      Check(iree_runtime_call_initialize_by_name(
                session, iree_make_cstring_view("module.run_delayed"), &call),
            "init producer failure");
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               "push producer failure input");
  iree_status_t status =
      ok ? iree_runtime_call_invoke(&call, 0) : iree_ok_status();
  const iree_status_code_t code = iree_status_code(status);
  iree_status_free(status);
  shared->JoinThreads();
  shared->fail_producer = false;
  bool joined = false;
  {
    std::lock_guard<std::mutex> lock(shared->threads_mutex);
    joined = shared->threads.empty();
  }
  const bool passed = ok && code == IREE_STATUS_DATA_LOSS && joined &&
                      shared->events == std::vector<int32_t>{10};
  std::printf("producer failure: status=%s events=%zu joined=%d %s\n",
              iree_status_code_string(code), shared->events.size(), joined,
              passed ? "PASS" : "FAIL");
  iree_runtime_call_deinitialize(&call);
  if (input) iree_hal_buffer_view_release(input);
  return passed;
}

// Calls `name` on `input` and pops `count` buffer view results into `outputs`.
bool Invoke(iree_runtime_session_t* session, const char* name,
            iree_hal_buffer_view_t* input,
            std::vector<iree_hal_buffer_view_t*>* outputs, size_t count) {
  iree_runtime_call_t call = {};
  bool ok = Check(iree_runtime_call_initialize_by_name(
                      session, iree_make_cstring_view(name), &call),
                  name);
  if (ok)
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               name);
  if (ok) ok = Check(iree_runtime_call_invoke(&call, 0), name);
  outputs->assign(count, nullptr);
  for (auto& output : *outputs)
    if (ok)
      ok =
          Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &output),
                name);
  iree_runtime_call_deinitialize(&call);
  return ok;
}

// Dynamic views preserve their individual shapes and tensor value semantics.
bool RunDynamicRepeat(iree_runtime_session_t* session,
                      iree_hal_device_t* device,
                      const std::shared_ptr<Shared>& shared) {
  const std::array<int32_t, 6> initial = {1, 2, 3, 4, 5, 6};
  auto* input = Allocate2D(device, initial.data(), 2, 3);
  shared->dynamic_count = 0;
  std::vector<iree_hal_buffer_view_t*> outputs;
  bool ok =
      input && Invoke(session, "module.run_dynamic_repeat", input, &outputs, 3);
  std::array<std::array<int32_t, 6>, 3> values = {};
  std::array<iree_hal_dim_t, 2> shapes[3] = {};
  for (int i = 0; i < 3 && ok; ++i) {
    ok = Read(device, outputs[i], values[i].data(), 6) &&
         Check(iree_hal_buffer_view_shape(outputs[i], 2, shapes[i].data(),
                                          nullptr),
               "dynamic repeat shape");
  }
  std::array<int32_t, 6> caller = {};
  if (ok) ok = Read(device, input, caller.data(), 6);
  auto* sibling = ok ? iree_hal_buffer_view_buffer(outputs[2]) : nullptr;
  bool same_storage =
      sibling &&
      shared->dynamic_buffer.get() ==
          iree_hal_buffer_allocated_buffer(sibling) &&
      shared->dynamic_offset == iree_hal_buffer_byte_offset(sibling) &&
      shared->dynamic_length == iree_hal_buffer_view_byte_length(outputs[2]);
  bool passed = ok && shared->dynamic_count == 1 && same_storage &&
                caller == initial && values[0] == initial &&
                values[1] == std::array<int32_t, 6>{99, 43, 44, 45, 46, 47} &&
                values[2] == std::array<int32_t, 6>{42, 43, 44, 45, 46, 47} &&
                shapes[0] == std::array<iree_hal_dim_t, 2>{2, 3} &&
                shapes[1] == std::array<iree_hal_dim_t, 2>{2, 3} &&
                shapes[2] == std::array<iree_hal_dim_t, 2>{3, 2};
  std::printf("dynamic repeat: outputs=%d/%d same_storage=%d calls=%d %s\n",
              values[1][0], values[2][0], same_storage, shared->dynamic_count,
              passed ? "PASS" : "FAIL");
  for (auto* output : outputs)
    if (output) iree_hal_buffer_view_release(output);
  if (input) iree_hal_buffer_view_release(input);
  return passed;
}

// A caller view at byte offset 16 of its allocation, between sentinels.
bool RunSubspan(iree_runtime_session_t* session, iree_hal_device_t* device) {
  const std::array<int32_t, 12> initial = {-1, -2, -3, -4, 1,  2,
                                           3,  4,  -5, -6, -7, -8};
  auto* parent_view = Allocate(device, initial.data(), initial.size());
  auto* parent =
      parent_view ? iree_hal_buffer_view_buffer(parent_view) : nullptr;
  iree_hal_buffer_t* span = nullptr;
  iree_hal_buffer_view_t* view = nullptr;
  const iree_hal_dim_t dims[1] = {4};
  bool ok =
      parent && Check(iree_hal_buffer_subspan(parent, 4 * sizeof(int32_t),
                                              4 * sizeof(int32_t),
                                              iree_allocator_system(), &span),
                      "subspan");
  if (ok)
    ok = Check(iree_hal_buffer_view_create(
                   span, 1, dims, IREE_HAL_ELEMENT_TYPE_SINT_32,
                   IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                   iree_allocator_system(), &view),
               "subspan view");

  // The callee mutates a copy; the caller's view and its neighbours keep their
  // values.
  std::vector<iree_hal_buffer_view_t*> repeat;
  std::array<int32_t, 4> original{}, first{}, second{}, caller{};
  std::array<int32_t, 12> after_repeat{};
  if (ok) ok = Invoke(session, "module.run_repeat", view, &repeat, 3);
  if (ok)
    ok = ReadFour(device, repeat[0], &original) &&
         ReadFour(device, repeat[1], &first) &&
         ReadFour(device, repeat[2], &second) &&
         ReadFour(device, view, &caller) &&
         Read(device, parent_view, after_repeat.data(), after_repeat.size());
  const std::array<int32_t, 4> source = {1, 2, 3, 4},
                               mutated = {42, 42, 42, 42};
  const bool passed = ok && original == source && first == mutated &&
                      second == mutated && caller == source &&
                      after_repeat == initial;
  std::printf("subspan: caller=%d copy=%d prefix=%d suffix=%d %s\n", caller[0],
              first[0], after_repeat[3], after_repeat[8],
              passed ? "PASS" : "FAIL");
  for (auto* output : repeat)
    if (output) iree_hal_buffer_view_release(output);
  if (view) iree_hal_buffer_view_release(view);
  if (span) iree_hal_buffer_release(span);
  if (parent_view) iree_hal_buffer_view_release(parent_view);
  return passed;
}

// Creates a session holding a fresh native_alias module and `module_data`.
iree_runtime_session_t* CreateSession(iree_runtime_instance_t* instance,
                                      iree_hal_device_group_t* device_group,
                                      iree_const_byte_span_t module_data,
                                      std::shared_ptr<Shared>* shared) {
  iree_runtime_session_options_t session_options;
  iree_runtime_session_options_initialize(&session_options);
  iree_runtime_session_t* session = nullptr;
  bool ok = Check(iree_runtime_session_create_with_device_group(
                      instance, &session_options, device_group,
                      iree_runtime_instance_host_allocator(instance), &session),
                  "session");
  iree_hal_device_t* device =
      ok ? iree_hal_device_group_device_at(device_group, 0) : nullptr;
  if (ok) {
    auto native = std::make_unique<NativeModule>(
        device, iree_runtime_instance_vm_instance(instance),
        iree_runtime_session_host_allocator(session));
    *shared = native->shared;
    auto* module = native.get();
    ok = Check(iree_runtime_session_append_module(session, module->interface()),
               "append native");
    if (ok) {
      native.release();
      iree_vm_module_release(module->interface());
    }
  }
  if (ok)
    ok = Check(iree_runtime_session_append_bytecode_module_from_memory(
                   session, module_data, iree_allocator_null()),
               "load bytecode");
  if (!ok && session) {
    iree_runtime_session_release(session);
    session = nullptr;
  }
  return session;
}

#if defined(IREE_TESTS_NATIVE_ALIAS_NESTED)
iree_hal_buffer_view_t* AllocateScalar(iree_hal_device_t* device,
                                       int32_t value) {
  iree_hal_buffer_view_t* view = nullptr;
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (!Check(iree_hal_buffer_view_allocate_buffer_copy(
                 device, iree_hal_device_allocator(device), 0, nullptr,
                 IREE_HAL_ELEMENT_TYPE_SINT_32,
                 IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
                 iree_make_const_byte_span(&value, sizeof(value)), &view),
             "allocate scalar"))
    return nullptr;
  return view;
}

struct NestedCase {
  const char* label;
  const char* function;
  int32_t selector;
  bool fail_producer;
  std::vector<int32_t> events;
};

// Runs one nested-alias entry point and checks its native witnesses.
bool RunNested(iree_runtime_session_t* session, iree_hal_device_t* device,
               const std::shared_ptr<Shared>& shared, const NestedCase& c) {
  shared->Reset();
  shared->fail_producer = c.fail_producer;
  shared->multi_buffer.reset();
  const int32_t input_values[] = {5, 23, 29, 31};
  const int32_t readonly_values[] = {1, 2, 3, 4, 5, 6};
  auto* input = Allocate2D(device, input_values, 1, 4);
  auto* readonly = Allocate2D(device, readonly_values, 2, 3);
  auto* selector = AllocateScalar(device, c.selector);
  iree_runtime_call_t call = {};
  bool ok = input && readonly && selector &&
            Check(iree_runtime_call_initialize_by_name(
                      session, iree_make_cstring_view(c.function), &call),
                  "init nested");
  for (auto* view : {input, readonly, selector})
    if (ok)
      ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, view),
                 "push nested input");
  iree_status_t status =
      ok ? iree_runtime_call_invoke(&call, 0) : iree_ok_status();
  const iree_status_code_t expected =
      c.fail_producer ? IREE_STATUS_DATA_LOSS : IREE_STATUS_OK;
  if (iree_status_code(status) != expected) {
    std::fprintf(stderr, "%s: status mismatch\n", c.label);
    iree_status_fprint(stderr, status);
    ok = false;
  }
  iree_status_free(status);
  shared->JoinThreads();
  shared->fail_producer = false;

  std::array<int32_t, 4> caller{};
  if (ok) ok = ReadFour(device, input, &caller);
  const std::array<int32_t, 4> original = {5, 23, 29, 31};
  bool passed = ok && caller == original && shared->events == c.events;
  if (ok && !c.fail_producer) {
    std::array<iree_hal_buffer_view_t*, 3> out{};
    for (auto& view : out)
      if (ok)
        ok =
            Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, &view),
                  "pop nested output");
    std::array<int32_t, 4> returned{}, result{};
    std::array<int32_t, 6> passthrough{};
    if (ok)
      ok = ReadFour(device, out[0], &returned) &&
           Read(device, out[1], passthrough.data(), passthrough.size()) &&
           ReadFour(device, out[2], &result);
    const bool mutated = std::count(c.events.begin(), c.events.end(), 20) > 0;
    const std::array<int32_t, 4> expected_result =
        mutated ? std::array<int32_t, 4>{42, 42, 42, 42} : original;
    auto* result_buffer =
        out[2] ? iree_hal_buffer_view_buffer(out[2]) : nullptr;
    const bool same_storage =
        !mutated ||
        (result_buffer &&
         shared->multi_buffer.get() ==
             iree_hal_buffer_allocated_buffer(result_buffer) &&
         shared->multi_offset == iree_hal_buffer_byte_offset(result_buffer) &&
         shared->multi_length == iree_hal_buffer_byte_length(result_buffer));
    const bool ordered =
        !mutated || (shared->mutate_entered >= shared->producer_completed &&
                     shared->producer_completed - shared->producer_started >=
                         std::chrono::milliseconds(40));
    passed = passed && ok && returned == original &&
             passthrough == std::array<int32_t, 6>{1, 2, 3, 4, 5, 6} &&
             result == expected_result && same_storage && ordered;
    for (auto* view : out)
      if (view) iree_hal_buffer_view_release(view);
  }
  std::printf("nested %s: events=%zu %s\n", c.label, shared->events.size(),
              passed ? "PASS" : "FAIL");
  iree_runtime_call_deinitialize(&call);
  for (auto* view : {input, readonly, selector})
    if (view) iree_hal_buffer_view_release(view);
  return passed;
}

bool RunNestedCases(iree_runtime_session_t* session, iree_hal_device_t* device,
                    const std::shared_ptr<Shared>& shared) {
  const std::vector<int32_t> step1 = {10, 11, 20, 1}, step2 = {10, 11, 20, 2},
                             step3 = {10, 11, 20, 3}, loop = {10, 11, 20, 4};
  std::vector<int32_t> loop3;
  for (int i = 0; i < 3; ++i)
    loop3.insert(loop3.end(), loop.begin(), loop.end());
  const NestedCase cases[] = {
      {"if/true", "module.run_if", 1, false, step1},
      {"if/false", "module.run_if", 0, false, step2},
      {"case/0", "module.run_case", 0, false, step1},
      {"case/1", "module.run_case", 1, false, step2},
      {"case/2", "module.run_case", 2, false, step3},
      {"case/7", "module.run_case", 7, false, step3},
      {"while/0", "module.run_while", 0, false, {}},
      {"while/1", "module.run_while", 1, false, loop},
      {"while/3", "module.run_while", 3, false, loop3},
      {"if/fail", "module.run_if", 1, true, {10}},
      {"case/fail", "module.run_case", 1, true, {10}},
      {"while/fail", "module.run_while", 3, true, {10}},
  };
  bool ok = true;
  for (const auto& c : cases) ok = RunNested(session, device, shared, c) && ok;
  return ok;
}
#endif  // IREE_TESTS_NATIVE_ALIAS_NESTED
}  // namespace

int main() {
  const auto* module_toc = iree_tests_e2e_native_bindings_owned_alias_create();
  const iree_const_byte_span_t module_data =
      iree_make_const_byte_span(module_toc->data, module_toc->size);
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);
  iree_runtime_instance_t* instance = nullptr;
  if (!Check(iree_runtime_instance_create(&instance_options,
                                          iree_allocator_system(), &instance),
             "instance"))
    return 3;
  iree_hal_device_t* device = nullptr;
  bool ok = Check(iree_runtime_instance_try_create_default_device(
                      instance, iree_make_cstring_view("local-task"), &device),
                  "device");
  // One group serves every session: a device joins at most one group.
  iree_hal_device_group_t* device_group = nullptr;
  if (ok) {
    iree_async_frontier_tracker_t* frontier_tracker = nullptr;
    ok = Check(iree_async_frontier_tracker_create(
                   iree_async_frontier_tracker_options_default(),
                   iree_allocator_system(), &frontier_tracker),
               "tracker") &&
         Check(iree_hal_device_group_create_from_device(
                   device, frontier_tracker, iree_allocator_system(),
                   &device_group),
               "group");
    iree_async_frontier_tracker_release(frontier_tracker);
  }
  std::shared_ptr<Shared> shared;
  iree_runtime_session_t* session =
      ok ? CreateSession(instance, device_group, module_data, &shared)
         : nullptr;
  ok = session != nullptr;
  if (ok)
    ok = RunDelayed(session, device, shared, false) &&
         RunDelayed(session, device, shared, true) &&
         RunRepeat(session, device, shared) &&
         RunRepeat(session, device, shared, /*update=*/true) &&
         RunMulti(session, device, shared) &&
         RunDynamic(session, device, shared) &&
         RunDynamicRepeat(session, device, shared) &&
         RunSubspan(session, device) &&
         RunProducerFailure(session, device, shared);
#if defined(IREE_TESTS_NATIVE_ALIAS_NESTED)
  std::shared_ptr<Shared> nested_shared;
  iree_runtime_session_t* nested_session = nullptr;
  if (ok) {
    const auto* nested_toc =
        iree_tests_e2e_native_bindings_native_alias_nested_create();
    nested_session = CreateSession(
        instance, device_group,
        iree_make_const_byte_span(nested_toc->data, nested_toc->size),
        &nested_shared);
    ok =
        nested_session && RunNestedCases(nested_session, device, nested_shared);
  }
  if (nested_shared) nested_shared->JoinThreads();
  if (nested_session) iree_runtime_session_release(nested_session);
#endif  // IREE_TESTS_NATIVE_ALIAS_NESTED
  // Workers hold the session's buffers and fences; finish them first.
  if (shared) shared->JoinThreads();
  iree_runtime_session_release(session);
  shared.reset();
#if defined(IREE_TESTS_NATIVE_ALIAS_NESTED)
  nested_shared.reset();
#endif
  iree_hal_device_group_release(device_group);
  iree_hal_device_release(device);
  iree_runtime_instance_release(instance);
  return ok ? 0 : 1;
}
