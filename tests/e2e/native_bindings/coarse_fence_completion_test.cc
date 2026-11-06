// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/runtime/api.h"
#include "iree/vm/native_module_cc.h"
#include "tests/e2e/native_bindings/coarse_fence_completion_module_c.h"

namespace {

struct SharedState {
  explicit SharedState(iree_hal_device_t* device) : device(device) {
    iree_hal_device_retain(device);
  }

  ~SharedState() {
    JoinThreads();
    iree_hal_device_release(device);
  }

  void Append(int32_t value) {
    std::lock_guard<std::mutex> lock(mutex);
    events.push_back(value);
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mutex);
    events.clear();
  }

  std::vector<int32_t> Snapshot() {
    std::lock_guard<std::mutex> lock(mutex);
    return events;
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
    for (auto& thread : pending) {
      if (thread.joinable()) thread.join();
    }
  }

  iree_hal_device_t* device;
  std::mutex mutex;
  std::vector<int32_t> events;
  std::mutex threads_mutex;
  std::vector<std::thread> threads;
};

iree::Status RequirePending(iree_hal_fence_t* fence);

struct State {
  explicit State(std::shared_ptr<SharedState> shared)
      : shared(std::move(shared)) {}

  std::shared_ptr<SharedState> shared;

  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> Complete(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(RequirePending(signal.get()));
    if (wait) {
      IREE_RETURN_IF_ERROR(iree_hal_fence_wait(
          wait.get(), iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    }

    iree_hal_buffer_mapping_t mapping = {};
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
        iree_hal_buffer_view_buffer(input.get()), IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_READ, 0, 16, &mapping));
    int32_t first_value = 0;
    std::memcpy(&first_value, mapping.contents.data, sizeof(first_value));
    IREE_RETURN_IF_ERROR(iree_hal_buffer_unmap_range(&mapping));
    if (first_value != 17) {
      return iree::Status(iree::StatusCode::kFailedPrecondition,
                          "unexpected input contents");
    }

    shared->Append(200);
    shared->Append(201);
    auto retained_signal = signal;
    auto shared_state = shared;
    shared->Spawn(std::thread(
        [shared_state, signal = std::move(retained_signal)]() mutable {
          std::this_thread::sleep_for(std::chrono::milliseconds(30));
          shared_state->Append(202);
          iree_status_ignore(iree_hal_fence_signal(signal.get()));
        }));
    return input;
  }

  iree::StatusOr<iree::vm::ref<iree_hal_buffer_view_t>> CompleteFail(
      iree::vm::ref<iree_hal_buffer_view_t> input,
      iree::vm::ref<iree_hal_fence_t> wait,
      iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(RequirePending(signal.get()));
    if (wait) {
      IREE_RETURN_IF_ERROR(iree_hal_fence_wait(
          wait.get(), iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    }
    shared->Append(300);
    iree_hal_fence_fail(signal.get(),
                        iree_make_status(IREE_STATUS_FAILED_PRECONDITION));
    return input;
  }

  iree::Status Mark(int32_t tag, iree::vm::ref<iree_hal_fence_t>,
                    iree::vm::ref<iree_hal_fence_t> signal) {
    IREE_RETURN_IF_ERROR(RequirePending(signal.get()));
    shared->Append(tag);
    if (tag == -2) {
      iree_hal_fence_fail(signal.get(),
                          iree_make_status(IREE_STATUS_FAILED_PRECONDITION));
      return iree::OkStatus();
    }
    return iree::Status(iree_hal_fence_signal(signal.get()));
  }
};

const iree::vm::NativeFunction<State> kFunctions[] = {
    iree::vm::MakeNativeFunction("complete", &State::Complete),
    iree::vm::MakeNativeFunction("complete_fail", &State::CompleteFail),
    iree::vm::MakeNativeFunction("mark", &State::Mark),
};

class Module final : public iree::vm::NativeModule<State> {
 public:
  Module(iree_hal_device_t* device, iree_vm_instance_t* instance,
         iree_allocator_t allocator)
      : NativeModule(
            "effects", 0, instance, allocator,
            iree::span<const iree::vm::NativeFunction<State>>(kFunctions)),
        shared(std::make_shared<SharedState>(device)) {}

  std::shared_ptr<SharedState> shared;

 protected:
  iree::StatusOr<std::unique_ptr<State>> CreateState(
      iree_allocator_t) override {
    return std::make_unique<State>(shared);
  }

  iree::StatusOr<std::unique_ptr<State>> ForkState(State* parent,
                                                   iree_allocator_t) override {
    return std::make_unique<State>(parent->shared);
  }
};

bool Check(iree_status_t status, const char* label) {
  if (iree_status_is_ok(status)) return true;
  std::fprintf(stderr, "%s: ", label);
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return false;
}

iree::Status RequirePending(iree_hal_fence_t* fence) {
  iree_status_t status = iree_hal_fence_query(fence);
  const iree_status_code_t code = iree_status_code(status);
  iree_status_free(status);
  if (code != IREE_STATUS_DEFERRED) {
    return iree::Status(iree::StatusCode::kFailedPrecondition,
                        "expected a pending completion fence");
  }
  return iree::OkStatus();
}

bool ExpectEvents(const std::shared_ptr<SharedState>& shared,
                  std::initializer_list<int32_t> expected) {
  shared->JoinThreads();
  const auto actual = shared->Snapshot();
  if (actual == std::vector<int32_t>(expected)) return true;
  std::fprintf(stderr,
               "event sequence mismatch (got %zu events, expected %zu):",
               actual.size(), expected.size());
  for (int32_t event : actual) std::fprintf(stderr, " %d", event);
  std::fputc('\n', stderr);
  return false;
}

bool Invoke(iree_runtime_session_t* session, const char* function_name,
            iree_hal_buffer_view_t* input, iree_status_code_t expected_status,
            iree_hal_buffer_view_t** output) {
  iree_runtime_call_t call;
  std::memset(&call, 0, sizeof(call));
  bool ok = Check(iree_runtime_call_initialize_by_name(
                      session, iree_make_cstring_view(function_name), &call),
                  "initialize call");
  if (ok) {
    ok = Check(iree_runtime_call_inputs_push_back_buffer_view(&call, input),
               "push input");
  }

  iree_status_t invoke_status =
      ok ? iree_runtime_call_invoke(&call, 0) : iree_ok_status();
  const iree_status_code_t actual_status = iree_status_code(invoke_status);
  if (actual_status != expected_status) {
    std::fprintf(stderr, "%s returned status %d, expected %d\n", function_name,
                 static_cast<int>(actual_status),
                 static_cast<int>(expected_status));
    if (!iree_status_is_ok(invoke_status)) {
      iree_status_fprint(stderr, invoke_status);
      iree_status_free(invoke_status);
    }
    ok = false;
  } else if (!iree_status_is_ok(invoke_status)) {
    iree_status_free(invoke_status);
  }

  if (ok && expected_status == IREE_STATUS_OK) {
    if (output) {
      ok = Check(iree_runtime_call_outputs_pop_front_buffer_view(&call, output),
                 "pop output");
    }
  }
  iree_runtime_call_deinitialize(&call);
  return ok;
}

iree_hal_buffer_view_t* CreateInput(iree_hal_device_t* device) {
  const int32_t values[] = {17, 23, 29, 31};
  const iree_hal_dim_t shape[] = {4};
  iree_hal_buffer_view_t* view = nullptr;
  iree_hal_buffer_params_t params = {};
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT | IREE_HAL_BUFFER_USAGE_MAPPING;
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  if (!Check(iree_hal_buffer_view_allocate_buffer_copy(
                 device, iree_hal_device_allocator(device), 1, shape,
                 IREE_HAL_ELEMENT_TYPE_SINT_32,
                 IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
                 iree_make_const_byte_span(values, sizeof(values)), &view),
             "create input")) {
    return nullptr;
  }
  return view;
}

bool InputUnchanged(iree_hal_device_t* device, iree_hal_buffer_view_t* view) {
  const int32_t expected[] = {17, 23, 29, 31};
  int32_t actual[4] = {};
  if (!Check(iree_hal_device_transfer_d2h(
                 device, iree_hal_buffer_view_buffer(view), 0, actual,
                 sizeof(actual), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
                 iree_infinite_timeout()),
             "read input")) {
    return false;
  }
  return std::memcmp(actual, expected, sizeof(expected)) == 0;
}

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

  iree_hal_device_t* device = nullptr;
  bool ok = Check(iree_runtime_instance_try_create_default_device(
                      instance, iree_make_cstring_view("local-task"), &device),
                  "create local-task device");
  iree_runtime_session_options_t session_options;
  iree_runtime_session_options_initialize(&session_options);
  iree_runtime_session_t* session = nullptr;
  if (ok) {
    ok = Check(iree_runtime_session_create_with_device(
                   instance, &session_options, device,
                   iree_runtime_instance_host_allocator(instance), &session),
               "create session");
  }

  std::shared_ptr<SharedState> shared;
  if (ok) {
    auto module = std::make_unique<Module>(
        device, iree_runtime_instance_vm_instance(instance),
        iree_runtime_session_host_allocator(session));
    auto* module_ptr = module.get();
    shared = module_ptr->shared;
    ok = Check(
        iree_runtime_session_append_module(session, module_ptr->interface()),
        "append native module");
    if (ok) {
      module.release();
      iree_vm_module_release(module_ptr->interface());
    }
  }
  if (ok) {
    ok = Check(iree_runtime_session_append_bytecode_module_from_memory(
                   session, module_data, iree_allocator_null()),
               "append bytecode module");
  }

  auto* input = ok ? CreateInput(device) : nullptr;
  ok = ok && input;

  iree_hal_buffer_view_t* output = nullptr;
  if (ok) {
    shared->Clear();
    ok = Invoke(session, "module.dead_result_then_effect", input,
                IREE_STATUS_OK, &output) &&
         InputUnchanged(device, input) && InputUnchanged(device, output) &&
         ExpectEvents(shared, {200, 201, 202, 9});
    std::puts(ok ? "dead result waits before later effect PASS"
                 : "dead result waits before later effect FAIL");
  }
  if (output) iree_hal_buffer_view_release(output);
  output = nullptr;

  if (ok) {
    shared->Clear();
    ok = Invoke(session, "module.fail_then_effect", input,
                IREE_STATUS_FAILED_PRECONDITION, nullptr) &&
         ExpectEvents(shared, {300});
    std::puts(ok ? "failed tensor completion skips later effect PASS"
                 : "failed tensor completion skips later effect FAIL");
  }

  if (ok) {
    shared->Clear();
    ok = Invoke(session, "module.void_fail_then_effect", input,
                IREE_STATUS_FAILED_PRECONDITION, nullptr) &&
         ExpectEvents(shared, {-2});
    std::puts(ok ? "failed void completion skips later effect PASS"
                 : "failed void completion skips later effect FAIL");
  }

  if (output) iree_hal_buffer_view_release(output);
  if (input) iree_hal_buffer_view_release(input);
  if (session) iree_runtime_session_release(session);
  if (shared) shared->JoinThreads();
  if (device) iree_hal_device_release(device);
  iree_runtime_instance_release(instance);
  return ok;
}

}  // namespace

int main() {
  const auto* module_toc =
      iree_tests_e2e_native_bindings_coarse_fence_completion_create();
  const iree_const_byte_span_t module_data =
      iree_make_const_byte_span(module_toc->data, module_toc->size);
  return Run(module_data) ? 0 : 1;
}
