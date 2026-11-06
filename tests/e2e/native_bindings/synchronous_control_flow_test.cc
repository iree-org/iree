// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/runtime/api.h"
#include "iree/vm/native_module_cc.h"
#include "tests/e2e/native_bindings/synchronous_control_flow_module_c.h"

namespace {

struct SharedState {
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

  std::mutex mutex;
  std::vector<int32_t> events;
};

struct State {
  explicit State(std::shared_ptr<SharedState> shared)
      : shared(std::move(shared)) {}

  std::shared_ptr<SharedState> shared;

  iree::Status First() {
    shared->Append(1);
    return iree::OkStatus();
  }

  iree::Status Second() {
    shared->Append(2);
    return iree::OkStatus();
  }

  iree::Status Third() {
    shared->Append(3);
    return iree::OkStatus();
  }

  iree::Status Delayed() {
    shared->Append(4);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    shared->Append(5);
    return iree::OkStatus();
  }

  iree::Status Fail() {
    shared->Append(9);
    return iree::Status(iree::StatusCode::kFailedPrecondition,
                        "synchronous effect failed");
  }
};

const iree::vm::NativeFunction<State> kFunctions[] = {
    iree::vm::MakeNativeFunction("first", &State::First),
    iree::vm::MakeNativeFunction("second", &State::Second),
    iree::vm::MakeNativeFunction("third", &State::Third),
    iree::vm::MakeNativeFunction("delayed", &State::Delayed),
    iree::vm::MakeNativeFunction("fail", &State::Fail),
};

class Module final : public iree::vm::NativeModule<State> {
 public:
  Module(iree_vm_instance_t* instance, iree_allocator_t allocator)
      : NativeModule(
            "effects", 0, instance, allocator,
            iree::span<const iree::vm::NativeFunction<State>>(kFunctions)),
        shared(std::make_shared<SharedState>()) {}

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

bool ExpectEvents(const std::shared_ptr<SharedState>& shared,
                  std::initializer_list<int32_t> expected) {
  const auto actual = shared->Snapshot();
  if (actual == std::vector<int32_t>(expected)) return true;
  std::fprintf(stderr, "event sequence mismatch (got %zu, expected %zu):",
               actual.size(), expected.size());
  for (int32_t event : actual) std::fprintf(stderr, " %d", event);
  std::fputc('\n', stderr);
  return false;
}

bool Invoke(iree_runtime_session_t* session, const char* functionName,
            int32_t input, iree_status_code_t expectedStatus,
            int32_t expectedOutput, std::shared_ptr<SharedState> shared,
            std::initializer_list<int32_t> expectedEvents) {
  shared->Clear();
  iree_runtime_call_t call = {};
  bool ok = Check(iree_runtime_call_initialize_by_name(
                      session, iree_make_cstring_view(functionName), &call),
                  "initialize call");
  if (ok) {
    const auto value = iree_vm_value_make_i32(input);
    ok = Check(iree_vm_list_push_value(iree_runtime_call_inputs(&call), &value),
               "push input");
  }
  iree_status_t status =
      ok ? iree_runtime_call_invoke(&call, 0) : iree_ok_status();
  const iree_status_code_t actualStatus = iree_status_code(status);
  if (actualStatus != expectedStatus) {
    std::fprintf(stderr, "%s returned status %d, expected %d\n", functionName,
                 static_cast<int>(actualStatus),
                 static_cast<int>(expectedStatus));
    if (!iree_status_is_ok(status)) iree_status_fprint(stderr, status);
    ok = false;
  }
  if (!iree_status_is_ok(status)) iree_status_free(status);

  if (ok && expectedStatus == IREE_STATUS_OK) {
    iree_vm_value_t output = {};
    ok = Check(iree_vm_list_get_value_as(iree_runtime_call_outputs(&call), 0,
                                         IREE_VM_VALUE_TYPE_I32, &output),
               "read output");
    if (ok && output.i32 != expectedOutput) {
      std::fprintf(stderr, "%s returned %d, expected %d\n", functionName,
                   output.i32, expectedOutput);
      ok = false;
    }
  }
  if (ok) ok = ExpectEvents(shared, expectedEvents);
  iree_runtime_call_deinitialize(&call);
  return ok;
}

bool Run(const iree_const_byte_span_t moduleData) {
  iree_runtime_instance_options_t instanceOptions;
  iree_runtime_instance_options_initialize(&instanceOptions);
  iree_runtime_instance_options_use_all_available_drivers(&instanceOptions);
  iree_runtime_instance_t* instance = nullptr;
  if (!Check(iree_runtime_instance_create(&instanceOptions,
                                          iree_allocator_system(), &instance),
             "create instance")) {
    return false;
  }

  iree_hal_device_t* device = nullptr;
  bool ok = Check(iree_runtime_instance_try_create_default_device(
                      instance, iree_make_cstring_view("local-task"), &device),
                  "create local-task device");
  iree_runtime_session_options_t sessionOptions;
  iree_runtime_session_options_initialize(&sessionOptions);
  iree_runtime_session_t* session = nullptr;
  if (ok) {
    ok = Check(iree_runtime_session_create_with_device(
                   instance, &sessionOptions, device,
                   iree_runtime_instance_host_allocator(instance), &session),
               "create session");
  }

  std::shared_ptr<SharedState> shared;
  if (ok) {
    auto native =
        std::make_unique<Module>(iree_runtime_instance_vm_instance(instance),
                                 iree_runtime_session_host_allocator(session));
    auto* nativePtr = native.get();
    shared = nativePtr->shared;
    ok = Check(
        iree_runtime_session_append_module(session, nativePtr->interface()),
        "append native module");
    if (ok) {
      native.release();
      iree_vm_module_release(nativePtr->interface());
    }
  }
  if (ok) {
    ok = Check(iree_runtime_session_append_bytecode_module_from_memory(
                   session, moduleData, iree_allocator_null()),
               "append bytecode module");
  }

  if (ok)
    ok = Invoke(session, "module.choose_if", 1, IREE_STATUS_OK, 101, shared,
                {1, 1});
  if (ok)
    ok = Invoke(session, "module.choose_if", 0, IREE_STATUS_OK, 202, shared,
                {2, 1});
  if (ok)
    ok = Invoke(session, "module.choose_if_fail", 1,
                IREE_STATUS_FAILED_PRECONDITION, 0, shared, {9});
  if (ok)
    ok = Invoke(session, "module.choose_case", 0, IREE_STATUS_OK, 10, shared,
                {1, 1});
  if (ok)
    ok = Invoke(session, "module.choose_case", 1, IREE_STATUS_OK, 20, shared,
                {2, 1});
  for (int32_t index : {2, -1, 7}) {
    if (ok)
      ok = Invoke(session, "module.choose_case", index, IREE_STATUS_OK, 30,
                  shared, {3, 1});
  }
  if (ok)
    ok = Invoke(session, "module.run_while", 0, IREE_STATUS_OK, 0, shared,
                {1, 4, 5, 3});
  if (ok)
    ok = Invoke(session, "module.run_while", 1, IREE_STATUS_OK, 10, shared,
                {1, 4, 5, 2, 1, 4, 5, 3});
  if (ok)
    ok = Invoke(session, "module.run_while", 3, IREE_STATUS_OK, 30, shared,
                {1, 4, 5, 2, 1, 4, 5, 2, 1, 4, 5, 2, 1, 4, 5, 3});
  if (ok)
    ok = Invoke(session, "module.run_while_condition_fail", 3,
                IREE_STATUS_FAILED_PRECONDITION, 0, shared, {1, 4, 5, 2, 9});
  if (ok)
    ok = Invoke(session, "module.run_while_body_fail", 3,
                IREE_STATUS_FAILED_PRECONDITION, 0, shared,
                {1, 4, 5, 2, 1, 4, 5, 9});

  if (session) iree_runtime_session_release(session);
  if (device) iree_hal_device_release(device);
  iree_runtime_instance_release(instance);
  return ok;
}

}  // namespace

int main() {
  const auto* moduleToc =
      iree_tests_e2e_native_bindings_synchronous_control_flow_create();
  return Run(iree_make_const_byte_span(moduleToc->data, moduleToc->size)) ? 0
                                                                          : 1;
}
