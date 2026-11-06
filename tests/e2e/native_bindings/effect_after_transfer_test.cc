// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/modules/stablehlo_io/module.h"
#include "iree/runtime/api.h"
#include "iree/vm/native_module_cc.h"
#include "tests/e2e/native_bindings/effect_after_transfer_module_c.h"

namespace {

constexpr uint32_t kMarked = 0x2A2A2A2Au;

// Guards against a hang; a pass settles in milliseconds.
constexpr std::chrono::milliseconds kDeadline(10000);

bool Check(iree_status_t status, const char* label) {
  if (iree_status_is_ok(status)) return true;
  std::fprintf(stderr, "%s: ", label);
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return false;
}

// The marker buffer and what `mark_after` saw when it was entered.
struct Marker {
  explicit Marker(iree_hal_device_t* device) : device(device) {
    iree_hal_device_retain(device);
  }
  ~Marker() {
    iree_hal_buffer_release(buffer);
    iree_hal_device_release(device);
  }

  iree_status_t Allocate() {
    iree_hal_buffer_params_t params = {};
    params.usage =
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING;
    params.type =
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
    IREE_RETURN_IF_ERROR(iree_hal_allocator_allocate_buffer(
        iree_hal_device_allocator(device), params, sizeof(uint32_t), &buffer));
    return iree_hal_buffer_map_zero(buffer, 0, sizeof(uint32_t));
  }

  bool CheckValue(uint32_t expected) {
    uint32_t value = 0;
    return Check(iree_hal_buffer_map_read(buffer, 0, &value, sizeof(value)),
                 "read marker") &&
           value == expected;
  }

  void Enter(iree_hal_fence_t* wait) {
    iree_status_t status = iree_hal_fence_query(wait);
    std::lock_guard<std::mutex> lock(mutex);
    wait_at_entry = iree_status_code(status);
    iree_status_free(status);
    ++entries;
    entered.notify_all();
  }

  bool AwaitEntry() {
    std::unique_lock<std::mutex> lock(mutex);
    return entered.wait_for(lock, kDeadline, [&] { return entries > 0; });
  }

  iree_hal_device_t* device;
  iree_hal_buffer_t* buffer = nullptr;
  std::mutex mutex;
  std::condition_variable entered;
  int entries = 0;
  iree_status_code_t wait_at_entry = IREE_STATUS_OK;
};

struct State {
  std::shared_ptr<Marker> marker;

  // Submits the mark behind |wait| and returns without blocking.
  iree::Status MarkAfter(iree::vm::ref<iree_hal_fence_t> wait,
                         iree::vm::ref<iree_hal_fence_t> signal) {
    marker->Enter(wait.get());
    return iree::Status(iree_hal_device_queue_fill(
        marker->device, IREE_HAL_QUEUE_AFFINITY_ANY,
        iree_hal_fence_semaphore_list(wait.get()),
        iree_hal_fence_semaphore_list(signal.get()), marker->buffer, 0,
        sizeof(kMarked), &kMarked, sizeof(kMarked), IREE_HAL_FILL_FLAG_NONE));
  }
};

const iree::vm::NativeFunction<State> kFunctions[] = {
    iree::vm::MakeNativeFunction("mark_after", &State::MarkAfter),
};

class EffectsModule final : public iree::vm::NativeModule<State> {
 public:
  EffectsModule(std::shared_ptr<Marker> marker, iree_vm_instance_t* instance)
      : NativeModule(
            "effects", 0, instance, iree_allocator_system(),
            iree::span<const iree::vm::NativeFunction<State>>(kFunctions)),
        marker(std::move(marker)) {}

 protected:
  iree::StatusOr<std::unique_ptr<State>> CreateState(
      iree_allocator_t) override {
    auto state = std::make_unique<State>();
    state->marker = marker;
    return state;
  }

  iree::StatusOr<std::unique_ptr<State>> ForkState(State* parent,
                                                   iree_allocator_t) override {
    auto state = std::make_unique<State>();
    state->marker = parent->marker;
    return state;
  }

 private:
  std::shared_ptr<Marker> marker;
};

// A fence at 1 on a semaphore at 0 that the case signals or fails. A gate left
// pending is failed when the case ends, so work behind it settles.
struct Gate {
  iree_hal_semaphore_t* semaphore = nullptr;
  iree_hal_fence_t* fence = nullptr;
  bool settled = false;

  bool Create(iree_hal_device_t* device) {
    return Check(iree_hal_semaphore_create(device, IREE_HAL_QUEUE_AFFINITY_ANY,
                                           0, IREE_HAL_SEMAPHORE_FLAG_NONE,
                                           &semaphore),
                 "create semaphore") &&
           Check(iree_hal_fence_create_at(semaphore, 1, iree_allocator_system(),
                                          &fence),
                 "create fence");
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

// One session with the `stablehlo_io` and `effects` modules.
struct Session {
  iree_hal_device_t* device = nullptr;
  iree_runtime_session_t* session = nullptr;
  iree_stablehlo_io_queues_t* queues = nullptr;
  std::shared_ptr<Marker> marker;

  bool Create(iree_runtime_instance_t* instance,
              iree_const_byte_span_t module_data) {
    iree_runtime_session_options_t session_options;
    iree_runtime_session_options_initialize(&session_options);
    bool ok =
        Check(iree_runtime_instance_try_create_default_device(
                  instance, IREE_SV("local-task"), &device),
              "create device") &&
        Check(iree_runtime_session_create_with_device(
                  instance, &session_options, device,
                  iree_runtime_instance_host_allocator(instance), &session),
              "create session") &&
        Check(iree_stablehlo_io_queues_create(iree_allocator_system(), &queues),
              "create queues");
    if (!ok) return false;
    marker = std::make_shared<Marker>(device);
    ok = Check(marker->Allocate(), "allocate marker");
    iree_vm_module_t* io_module = nullptr;
    ok = ok &&
         Check(iree_stablehlo_io_module_create(
                   iree_runtime_instance_vm_instance(instance), device, queues,
                   iree_allocator_system(), &io_module),
               "create stablehlo_io module") &&
         Check(iree_runtime_session_append_module(session, io_module),
               "append stablehlo_io module");
    iree_vm_module_release(io_module);
    if (!ok) return false;
    auto* effects =
        new EffectsModule(marker, iree_runtime_instance_vm_instance(instance));
    ok =
        Check(iree_runtime_session_append_module(session, effects->interface()),
              "append effects module");
    iree_vm_module_release(effects->interface());
    return ok && Check(iree_runtime_session_append_bytecode_module_from_memory(
                           session, module_data, iree_allocator_null()),
                       "append bytecode module");
  }

  ~Session() {
    iree_stablehlo_io_queues_release(queues);
    iree_runtime_session_release(session);
    iree_hal_device_release(device);
  }

  // Calls @outfeed_then_mark with |wait| and |signal|.
  iree_status_t Invoke(iree_hal_fence_t* wait, iree_hal_fence_t* signal) {
    iree_runtime_call_t call = {};
    IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
        session, IREE_SV("module.outfeed_then_mark"), &call));
    iree_vm_ref_t wait_ref = iree_hal_fence_retain_ref(wait);
    iree_vm_ref_t signal_ref = iree_hal_fence_retain_ref(signal);
    iree_vm_list_t* inputs = iree_runtime_call_inputs(&call);
    iree_status_t status = iree_vm_list_push_ref_move(inputs, &wait_ref);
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

  // Pops the `before` outfeeds and returns how many there were.
  int CountWritten() {
    int written = 0;
    for (;;) {
      iree_vm_list_t* values = nullptr;
      iree_status_t status = iree_stablehlo_io_queues_pop_outfeed(
          queues, IREE_SV("before"), &values);
      iree_vm_list_release(values);
      if (!iree_status_is_ok(status)) {
        iree_status_ignore(status);
        return written;
      }
      ++written;
    }
  }
};

// Runs the call on its own thread: the effect's completion is awaited inside
// the call, after its pending wait.
struct Invocation {
  std::thread thread;
  std::mutex mutex;
  std::condition_variable returned;
  bool done = false;
  iree_status_t status = iree_ok_status();

  void Start(Session& session, iree_hal_fence_t* wait,
             iree_hal_fence_t* signal) {
    thread = std::thread([this, &session, wait, signal] {
      iree_status_t result = session.Invoke(wait, signal);
      std::lock_guard<std::mutex> lock(mutex);
      status = result;
      done = true;
      returned.notify_all();
    });
  }

  // Returns the call's status, or DEADLINE_EXCEEDED when it has not returned.
  iree_status_t Join() {
    {
      std::unique_lock<std::mutex> lock(mutex);
      if (!returned.wait_for(lock, kDeadline, [&] { return done; })) {
        return iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED, "call hung");
      }
    }
    thread.join();
    return status;
  }

  ~Invocation() {
    if (thread.joinable()) thread.join();
  }
};

bool Report(const char* name, bool passed) {
  std::printf("%s %s\n", name, passed ? "PASS" : "FAIL");
  std::fflush(stdout);
  return passed;
}

bool Run(iree_const_byte_span_t module_data) {
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);
  iree_runtime_instance_t* instance = nullptr;
  if (!Check(iree_runtime_instance_create(&instance_options,
                                          iree_allocator_system(), &instance),
             "create instance")) {
    return false;
  }
  bool ok = true;
  // The effect is submitted behind the outfeed while the invocation's wait is
  // pending, and is applied only once that wait is signalled.
  {
    Session session;
    Invocation invocation;
    Gate predecessor, done;
    bool passed = session.Create(instance, module_data) &&
                  predecessor.Create(session.device) &&
                  done.Create(session.device);
    if (passed) {
      invocation.Start(session, predecessor.fence, done.fence);
      passed = session.marker->AwaitEntry() &&
               session.marker->wait_at_entry == IREE_STATUS_DEFERRED &&
               session.marker->CheckValue(0);
      passed = predecessor.Signal() && passed;
      passed =
          Check(invocation.Join(), "outfeed_then_mark") && passed &&
          Check(iree_hal_fence_wait(done.fence,
                                    iree_make_timeout_ms(kDeadline.count()),
                                    IREE_ASYNC_WAIT_FLAG_NONE),
                "completion") &&
          session.marker->CheckValue(kMarked) && session.CountWritten() == 1;
    }
    ok = Report("PendingWaitSubmitsWithoutBlocking", passed) && ok;
  }
  // A predecessor already signalled lets the call apply the effect and return.
  {
    Session session;
    Gate predecessor, done;
    bool passed =
        session.Create(instance, module_data) &&
        predecessor.Create(session.device) && done.Create(session.device) &&
        predecessor.Signal() &&
        Check(session.Invoke(predecessor.fence, done.fence),
              "outfeed_then_mark") &&
        Check(iree_hal_fence_wait(done.fence,
                                  iree_make_timeout_ms(kDeadline.count()),
                                  IREE_ASYNC_WAIT_FLAG_NONE),
              "completion") &&
        session.marker->CheckValue(kMarked) && session.CountWritten() == 1;
    ok = Report("SignalledWaitAppliesEffect", passed) && ok;
  }
  // A failed predecessor fails the outfeed, the effect behind it and the call.
  {
    Session session;
    Invocation invocation;
    Gate predecessor, done;
    bool passed = session.Create(instance, module_data) &&
                  predecessor.Create(session.device) &&
                  done.Create(session.device);
    if (passed) {
      invocation.Start(session, predecessor.fence, done.fence);
      passed = session.marker->AwaitEntry();
      predecessor.Fail();
      iree_status_t status = invocation.Join();
      const iree_status_code_t code = iree_status_code(status);
      if (iree_status_is_ok(status) || code == IREE_STATUS_DEADLINE_EXCEEDED) {
        std::fprintf(stderr, "expected the call to fail, got ");
        iree_status_fprint(stderr, status);
        passed = false;
      }
      iree_status_free(status);
      passed = passed && session.marker->CheckValue(0) &&
               session.CountWritten() == 0;
    }
    ok = Report("FailedWaitSuppressesEffect", passed) && ok;
  }
  iree_runtime_instance_release(instance);
  return ok;
}

}  // namespace

int main() {
  const auto* module_toc =
      iree_tests_e2e_native_bindings_effect_after_transfer_create();
  return Run(iree_make_const_byte_span(module_toc->data, module_toc->size)) ? 0
                                                                            : 1;
}
