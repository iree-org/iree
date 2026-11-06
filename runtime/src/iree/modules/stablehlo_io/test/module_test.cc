// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/modules/stablehlo_io/module.h"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/numa.h"
#include "iree/modules/hal/types.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tooling/device_util.h"
#include "iree/vm/api.h"

namespace {

using iree::testing::status::StatusIs;

// A host allocator whose first allocation after Arm() waits for Release(),
// then fails when armed to.
class PausingAllocator {
 public:
  iree_allocator_t allocator() { return {this, Ctl}; }

  void Arm(bool fail) {
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = true;
    fail_ = fail;
  }
  void WaitPaused() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return paused_; });
  }
  void Release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    condition_.notify_all();
  }

 private:
  static iree_status_t Ctl(void* self, iree_allocator_command_t command,
                           const void* params, void** inout_ptr) {
    PausingAllocator* pausing = static_cast<PausingAllocator*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE) {
      std::unique_lock<std::mutex> lock(pausing->mutex_);
      if (pausing->armed_) {
        pausing->armed_ = false;
        pausing->paused_ = true;
        pausing->condition_.notify_all();
        pausing->condition_.wait(lock, [&] { return pausing->released_; });
        if (pausing->fail_) {
          return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "paused allocation fails");
        }
      }
    }
    iree_allocator_t system = iree_allocator_system();
    return system.ctl(system.self, command, params, inout_ptr);
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  bool armed_ = false;
  bool fail_ = false;
  bool paused_ = false;
  bool released_ = false;
};

// A host allocator counting its live allocations.
class CountingAllocator {
 public:
  iree_allocator_t allocator() { return {this, Ctl}; }
  int live() const { return live_.load(); }

 private:
  static iree_status_t Ctl(void* self, iree_allocator_command_t command,
                           const void* params, void** inout_ptr) {
    CountingAllocator* counting = static_cast<CountingAllocator*>(self);
    bool fresh = (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                  command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                  (command == IREE_ALLOCATOR_COMMAND_REALLOC && !*inout_ptr));
    if (command == IREE_ALLOCATOR_COMMAND_FREE && *inout_ptr) {
      --counting->live_;
    }
    iree_allocator_t system = iree_allocator_system();
    iree_status_t status = system.ctl(system.self, command, params, inout_ptr);
    if (fresh && iree_status_is_ok(status)) ++counting->live_;
    return status;
  }

  std::atomic<int> live_{0};
};

class StableHLOIOTest : public ::testing::Test {
 protected:
  // The asynchronous tests need a device whose queue work waits on fences
  // without blocking the submitting thread.
  virtual const char* driver() const { return "local-sync"; }

  void SetUp() override {
    iree_async_proactor_pool_t* proactor_pool = nullptr;
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool));
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool;
    const char* device_uri = std::getenv("IREE_STABLEHLO_IO_TEST_DEVICE");
    if (!device_uri) device_uri = driver();
    iree_status_t status = iree_hal_create_device(
        iree_hal_available_driver_registry(),
        iree_make_cstring_view(device_uri), &create_params,
        iree_allocator_system(), &device_);
    iree_async_proactor_pool_release(proactor_pool);
    IREE_ASSERT_OK(status);
    IREE_ASSERT_OK(iree_vm_instance_create(
        IREE_VM_TYPE_CAPACITY_DEFAULT, iree_allocator_system(), &instance_));
    IREE_ASSERT_OK(iree_hal_module_register_all_types(instance_));
    IREE_ASSERT_OK(
        iree_stablehlo_io_queues_create(iree_allocator_system(), &queues_));
    IREE_ASSERT_OK(CreateModule());
  }

  iree_status_t CreateModule(
      iree_allocator_t host_allocator = iree_allocator_system()) {
    IREE_RETURN_IF_ERROR(iree_stablehlo_io_module_create(
        instance_, device_, queues_, host_allocator, &module_));
    return iree_vm_context_create_with_modules(
        instance_, IREE_VM_CONTEXT_FLAG_NONE, 1, &module_,
        iree_allocator_system(), &context_);
  }

  // Replaces the queues and module with ones created from |options|.
  void RecreateQueues(
      const iree_stablehlo_io_queues_options_t& options,
      iree_allocator_t host_allocator = iree_allocator_system()) {
    iree_vm_context_release(context_);
    iree_vm_module_release(module_);
    iree_stablehlo_io_queues_release(queues_);
    IREE_ASSERT_OK(iree_stablehlo_io_queues_create_with_options(
        &options, host_allocator, &queues_));
    IREE_ASSERT_OK(CreateModule());
  }

  // Replaces the module with one allocating its host memory from |pausing_|.
  void RecreateModuleWithPausingAllocator() {
    iree_vm_context_release(context_);
    iree_vm_module_release(module_);
    IREE_ASSERT_OK(CreateModule(pausing_.allocator()));
  }

  void TearDown() override {
    for (iree_hal_fence_t* fence : fences_) iree_hal_fence_release(fence);
    for (iree_hal_semaphore_t* semaphore : semaphores_) {
      iree_hal_semaphore_release(semaphore);
    }
    iree_vm_context_release(context_);
    iree_vm_module_release(module_);
    iree_stablehlo_io_queues_release(queues_);
    iree_vm_instance_release(instance_);
    iree_hal_device_release(device_);
  }

  // Returns a list holding one 2x3 f32 buffer view per entry of |values|.
  iree::vm::ref<iree_vm_list_t> MakeValues(
      std::vector<std::vector<float>> values) {
    iree::vm::ref<iree_vm_list_t> list;
    IREE_CHECK_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                      values.size(), iree_allocator_system(),
                                      &list));
    const iree_hal_dim_t shape[] = {2, 3};
    for (const std::vector<float>& data : values) {
      iree_hal_buffer_params_t params = {
          .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
          .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      };
      iree_hal_buffer_view_t* view = nullptr;
      IREE_CHECK_OK(iree_hal_buffer_view_allocate_buffer_copy(
          device_, iree_hal_device_allocator(device_), 2, shape,
          IREE_HAL_ELEMENT_TYPE_FLOAT_32,
          IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
          iree_make_const_byte_span(data.data(), data.size() * sizeof(float)),
          &view));
      iree_vm_ref_t ref = iree_hal_buffer_view_move_ref(view);
      IREE_CHECK_OK(iree_vm_list_push_ref_move(list.get(), &ref));
    }
    return list;
  }

  // Reads every buffer view of |list| back to host floats.
  std::vector<std::vector<float>> ReadValues(iree_vm_list_t* list) {
    std::vector<std::vector<float>> result;
    for (iree_host_size_t i = 0; i < iree_vm_list_size(list); ++i) {
      iree_vm_ref_t ref = iree_vm_ref_null();
      IREE_CHECK_OK(iree_vm_list_get_ref_assign(list, i, &ref));
      iree_hal_buffer_view_t* view = iree_hal_buffer_view_deref(ref);
      std::vector<float> data(iree_hal_buffer_view_element_count(view));
      IREE_CHECK_OK(iree_hal_device_transfer_d2h(
          device_, iree_hal_buffer_view_buffer(view), 0, data.data(),
          data.size() * sizeof(float), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
          iree_infinite_timeout()));
      result.push_back(std::move(data));
    }
    return result;
  }

  iree::vm::ref<iree_vm_buffer_t> MakeConfig(const char* config) {
    iree::vm::ref<iree_vm_buffer_t> buffer;
    IREE_CHECK_OK(iree_vm_buffer_create(
        IREE_VM_BUFFER_ACCESS_ORIGIN_HOST | IREE_VM_BUFFER_ACCESS_MUTABLE,
        strlen(config), 1, iree_allocator_system(), &buffer));
    IREE_CHECK_OK(iree_vm_buffer_write_elements(config, buffer.get(), 0,
                                                strlen(config), 1));
    return buffer;
  }

  // Invokes stablehlo_io.|name| with |inputs| and returns its results.
  iree_status_t Invoke(const char* name, iree_vm_list_t* inputs,
                       iree::vm::ref<iree_vm_list_t>& out_results) {
    iree_vm_function_t function;
    IREE_RETURN_IF_ERROR(iree_vm_context_resolve_function(
        context_, iree_make_cstring_view(name), &function));
    out_results.reset();
    IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                             1, iree_allocator_system(),
                                             &out_results));
    return iree_vm_invoke(context_, function, IREE_VM_INVOCATION_FLAG_NONE,
                          /*policy=*/nullptr, inputs, out_results.get(),
                          iree_allocator_system());
  }

  iree::vm::ref<iree_vm_list_t> Inputs() {
    iree::vm::ref<iree_vm_list_t> list;
    IREE_CHECK_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 3,
                                      iree_allocator_system(), &list));
    return list;
  }

  // A fence at value 1 of a new semaphore, owned by the fixture.
  iree_hal_fence_t* PendingFence(iree_hal_semaphore_t** out_semaphore) {
    iree_hal_semaphore_t* semaphore = nullptr;
    IREE_CHECK_OK(
        iree_hal_semaphore_create(device_, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore));
    semaphores_.push_back(semaphore);
    iree_hal_fence_t* fence = nullptr;
    IREE_CHECK_OK(iree_hal_fence_create_at(semaphore, 1,
                                           iree_allocator_system(), &fence));
    fences_.push_back(fence);
    if (out_semaphore) *out_semaphore = semaphore;
    return fence;
  }

  void PushRef(iree_vm_list_t* list, iree_vm_ref_t ref) {
    IREE_CHECK_OK(iree_vm_list_push_ref_move(list, &ref));
  }
  void PushFence(iree_vm_list_t* list, iree_hal_fence_t* fence) {
    PushRef(list,
            fence ? iree_hal_fence_retain_ref(fence) : iree_vm_ref_null());
  }
  void PushI64(iree_vm_list_t* list, int64_t value) {
    iree_vm_value_t v = iree_vm_value_make_i64(value);
    IREE_CHECK_OK(iree_vm_list_push_value(list, &v));
  }

  // Calls infeed_async; on success returns the received list in |out_values|.
  iree_status_t InfeedAsync(const char* config, iree_hal_fence_t* wait,
                            iree_hal_fence_t* signal,
                            iree_vm_list_t** out_values = nullptr) {
    auto inputs = Inputs();
    PushRef(inputs.get(),
            iree_vm_buffer_move_ref(MakeConfig(config).release()));
    PushFence(inputs.get(), wait);
    PushFence(inputs.get(), signal);
    iree::vm::ref<iree_vm_list_t> results;
    IREE_RETURN_IF_ERROR(
        Invoke("stablehlo_io.infeed_async", inputs.get(), results));
    if (out_values) {
      iree_vm_ref_t ref = iree_vm_ref_null();
      IREE_RETURN_IF_ERROR(iree_vm_list_get_ref_retain(results.get(), 0, &ref));
      *out_values = iree_vm_list_deref(ref);
    }
    return iree_ok_status();
  }

  iree_status_t OutfeedAsync(const char* config, iree_vm_list_t* values,
                             iree_hal_fence_t* wait, iree_hal_fence_t* signal) {
    auto inputs = Inputs();
    PushRef(inputs.get(),
            iree_vm_buffer_move_ref(MakeConfig(config).release()));
    PushRef(inputs.get(), iree_vm_list_retain_ref(values));
    PushFence(inputs.get(), wait);
    PushFence(inputs.get(), signal);
    iree::vm::ref<iree_vm_list_t> results;
    return Invoke("stablehlo_io.outfeed_async", inputs.get(), results);
  }

  iree_status_t ConsolidateAsync(iree_hal_fence_t* wait,
                                 iree_hal_fence_t* signal) {
    auto inputs = Inputs();
    PushFence(inputs.get(), wait);
    PushFence(inputs.get(), signal);
    iree::vm::ref<iree_vm_list_t> results;
    return Invoke("stablehlo_io.consolidate_async", inputs.get(), results);
  }

  // True when |fence| failed; a pending fence is not failed.
  bool FenceFailed(iree_hal_fence_t* fence) {
    iree_status_t status = iree_hal_fence_query(fence);
    iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    return code != IREE_STATUS_OK && code != IREE_STATUS_DEFERRED;
  }

  iree_status_t WaitFence(iree_hal_fence_t* fence) {
    return iree_hal_fence_wait(fence, iree_make_timeout_ms(5000),
                               IREE_ASYNC_WAIT_FLAG_NONE);
  }

  // Declared first so they outlive the objects allocating from them.
  PausingAllocator pausing_;
  CountingAllocator counting_;
  std::vector<iree_hal_semaphore_t*> semaphores_;
  std::vector<iree_hal_fence_t*> fences_;
  iree_hal_device_t* device_ = nullptr;
  iree_vm_instance_t* instance_ = nullptr;
  iree_stablehlo_io_queues_t* queues_ = nullptr;
  iree_vm_module_t* module_ = nullptr;
  iree_vm_context_t* context_ = nullptr;
};

TEST_F(StableHLOIOTest, QueuesAreFifoPerKey) {
  auto first = MakeValues({{1, 2, 3, 4, 5, 6}});
  auto second = MakeValues({{7, 8, 9, 10, 11, 12}});
  auto other = MakeValues({{0, 0, 0, 0, 0, 1}});
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("a"), first.get()));
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("b"), other.get()));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("a"),
                                                      second.get()));

  for (const auto& [config, expected] :
       std::vector<std::pair<const char*, std::vector<float>>>{
           {"a", {1, 2, 3, 4, 5, 6}},
           {"a", {7, 8, 9, 10, 11, 12}},
           {"b", {0, 0, 0, 0, 0, 1}}}) {
    auto inputs = Inputs();
    iree_vm_ref_t config_ref =
        iree_vm_buffer_move_ref(MakeConfig(config).release());
    IREE_ASSERT_OK(iree_vm_list_push_ref_move(inputs.get(), &config_ref));
    iree::vm::ref<iree_vm_list_t> results;
    IREE_ASSERT_OK(Invoke("stablehlo_io.infeed", inputs.get(), results));
    iree_vm_ref_t list_ref = iree_vm_ref_null();
    IREE_ASSERT_OK(iree_vm_list_get_ref_assign(results.get(), 0, &list_ref));
    auto values = ReadValues(iree_vm_list_deref(list_ref));
    ASSERT_EQ(values.size(), 1);
    EXPECT_EQ(values[0], expected);
  }
}

TEST_F(StableHLOIOTest, EmptyInfeedFailsTheCall) {
  auto inputs = Inputs();
  iree_vm_ref_t config_ref =
      iree_vm_buffer_move_ref(MakeConfig("missing").release());
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(inputs.get(), &config_ref));
  iree::vm::ref<iree_vm_list_t> results;
  EXPECT_THAT(
      iree::Status(Invoke("stablehlo_io.infeed", inputs.get(), results)),
      StatusIs(iree::StatusCode::kUnavailable));
}

TEST_F(StableHLOIOTest, OutfeedCopiesPayloads) {
  auto values = MakeValues({{1, 2, 3, 4, 5, 6}, {6, 5, 4, 3, 2, 1}});
  auto inputs = Inputs();
  iree_vm_ref_t config_ref =
      iree_vm_buffer_move_ref(MakeConfig("out").release());
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(inputs.get(), &config_ref));
  iree_vm_ref_t values_ref = iree_vm_list_retain_ref(values.get());
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(inputs.get(), &values_ref));
  iree::vm::ref<iree_vm_list_t> results;
  IREE_ASSERT_OK(Invoke("stablehlo_io.outfeed", inputs.get(), results));

  iree_vm_list_t* popped = nullptr;
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  auto contents = ReadValues(popped);
  EXPECT_EQ(contents, (std::vector<std::vector<float>>{{1, 2, 3, 4, 5, 6},
                                                       {6, 5, 4, 3, 2, 1}}));
  iree_vm_ref_t original = iree_vm_ref_null();
  iree_vm_ref_t copy = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(values.get(), 0, &original));
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(popped, 0, &copy));
  EXPECT_NE(iree_hal_buffer_view_buffer(iree_hal_buffer_view_deref(original)),
            iree_hal_buffer_view_buffer(iree_hal_buffer_view_deref(copy)));
  iree_vm_list_release(popped);

  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_pop_outfeed(
                  queues_, IREE_SV("out"), &popped)),
              StatusIs(iree::StatusCode::kUnavailable));
}

TEST_F(StableHLOIOTest, ChannelsAreIsolatedAndTyped) {
  auto seven = MakeValues({{7, 7, 7, 7, 7, 7}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_recv(queues_, 7, seven.get()));

  auto recv_inputs = [&](int64_t channel, int64_t type) {
    auto inputs = Inputs();
    iree_vm_value_t channel_value = iree_vm_value_make_i64(channel);
    iree_vm_value_t type_value = iree_vm_value_make_i64(type);
    IREE_CHECK_OK(iree_vm_list_push_value(inputs.get(), &channel_value));
    IREE_CHECK_OK(iree_vm_list_push_value(inputs.get(), &type_value));
    return inputs;
  };
  iree::vm::ref<iree_vm_list_t> results;
  EXPECT_THAT(
      iree::Status(
          Invoke("stablehlo_io.recv",
                 recv_inputs(8, IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE).get(),
                 results)),
      StatusIs(iree::StatusCode::kUnavailable));
  EXPECT_THAT(
      iree::Status(
          Invoke("stablehlo_io.recv",
                 recv_inputs(7, IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST).get(),
                 results)),
      StatusIs(iree::StatusCode::kInvalidArgument));
  IREE_ASSERT_OK(Invoke(
      "stablehlo_io.recv",
      recv_inputs(7, IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE).get(), results));
  iree_vm_ref_t list_ref = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(results.get(), 0, &list_ref));
  EXPECT_EQ(ReadValues(iree_vm_list_deref(list_ref)),
            (std::vector<std::vector<float>>{{7, 7, 7, 7, 7, 7}}));

  auto payload = MakeValues({{3, 1, 4, 1, 5, 9}});
  auto send_inputs = recv_inputs(5, IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST);
  iree_vm_ref_t payload_ref = iree_vm_list_retain_ref(payload.get());
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(send_inputs.get(), &payload_ref));
  IREE_ASSERT_OK(Invoke("stablehlo_io.send", send_inputs.get(), results));
  iree_vm_list_t* sent = nullptr;
  EXPECT_THAT(
      iree::Status(iree_stablehlo_io_queues_pop_send(queues_, 6, &sent)),
      StatusIs(iree::StatusCode::kUnavailable));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_pop_send(queues_, 5, &sent));
  EXPECT_EQ(ReadValues(sent),
            (std::vector<std::vector<float>>{{3, 1, 4, 1, 5, 9}}));
  iree_vm_list_release(sent);
}

TEST_F(StableHLOIOTest, PushRejectsNonBufferViews) {
  iree::vm::ref<iree_vm_list_t> list;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                     iree_allocator_system(), &list));
  iree_vm_value_t value = iree_vm_value_make_i32(3);
  IREE_ASSERT_OK(iree_vm_list_push_value(list.get(), &value));
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_push_infeed(
                  queues_, IREE_SV("a"), list.get())),
              StatusIs(iree::StatusCode::kInvalidArgument));
}

TEST_F(StableHLOIOTest, OversizedEntryStorageFailsCreation) {
  iree_stablehlo_io_queues_options_t options = {};
  options.entry_capacity = 2;
  options.max_config_length = IREE_HOST_SIZE_MAX;
  iree_stablehlo_io_queues_t* queues = nullptr;
  iree_status_t status = iree_stablehlo_io_queues_create_with_options(
      &options, iree_allocator_system(), &queues);
  iree_stablehlo_io_queues_release(queues);
  EXPECT_THAT(iree::Status(std::move(status)),
              StatusIs(iree::StatusCode::kOutOfRange));
  EXPECT_EQ(queues, nullptr);
}

TEST_F(StableHLOIOTest, OversizedConfigFailsWithoutAdmission) {
  auto values = MakeValues({});
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_push_infeed(
                  queues_, iree_make_string_view("", IREE_HOST_SIZE_MAX),
                  values.get())),
              StatusIs(iree::StatusCode::kOutOfRange));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 0u);
}

class StableHLOIOAsyncTest : public StableHLOIOTest {
 protected:
  const char* driver() const override { return "local-task"; }
};

TEST_F(StableHLOIOAsyncTest, InfeedReturnsDescriptorsBeforeTheyAreReady) {
  iree_hal_semaphore_t* ready_semaphore = nullptr;
  iree_hal_fence_t* ready = PendingFence(&ready_semaphore);
  auto values = MakeValues({{1, 2, 3, 4, 5, 6}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed_ready(
      queues_, IREE_SV("in"), values.get(), ready));

  iree_hal_fence_t* signal = PendingFence(nullptr);
  iree_vm_list_t* received = nullptr;
  IREE_ASSERT_OK(InfeedAsync("in", /*wait=*/nullptr, signal, &received));
  ASSERT_EQ(iree_vm_list_size(received), 1);
  EXPECT_THAT(iree::Status(iree_hal_fence_query(signal)),
              StatusIs(iree::StatusCode::kDeferred));

  IREE_ASSERT_OK(iree_hal_semaphore_signal(ready_semaphore, 1, nullptr));
  IREE_ASSERT_OK(WaitFence(signal));
  EXPECT_EQ(ReadValues(received),
            (std::vector<std::vector<float>>{{1, 2, 3, 4, 5, 6}}));
  iree_vm_list_release(received);
}

TEST_F(StableHLOIOAsyncTest, TwoPendingTransfersCompleteTogether) {
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  auto in_values = MakeValues({{1, 1, 1, 1, 1, 1}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      in_values.get()));
  auto out_values = MakeValues({{2, 2, 2, 2, 2, 2}});

  iree_hal_fence_t* infeed_signal = PendingFence(nullptr);
  iree_hal_fence_t* outfeed_signal = PendingFence(nullptr);
  iree_vm_list_t* received = nullptr;
  IREE_ASSERT_OK(InfeedAsync("in", wait, infeed_signal, &received));
  IREE_ASSERT_OK(OutfeedAsync("out", out_values.get(), wait, outfeed_signal));
  EXPECT_THAT(iree::Status(iree_hal_fence_query(infeed_signal)),
              StatusIs(iree::StatusCode::kDeferred));
  EXPECT_THAT(iree::Status(iree_hal_fence_query(outfeed_signal)),
              StatusIs(iree::StatusCode::kDeferred));
  iree_vm_list_t* popped = nullptr;
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_pop_outfeed(
                  queues_, IREE_SV("out"), &popped)),
              StatusIs(iree::StatusCode::kUnavailable));

  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(WaitFence(infeed_signal));
  IREE_ASSERT_OK(WaitFence(outfeed_signal));
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  EXPECT_EQ(ReadValues(popped),
            (std::vector<std::vector<float>>{{2, 2, 2, 2, 2, 2}}));
  iree_vm_list_release(popped);
  iree_vm_list_release(received);
}

TEST_F(StableHLOIOAsyncTest, FailedPredecessorReturnsTheReservation) {
  auto first = MakeValues({{1, 0, 0, 0, 0, 0}});
  auto second = MakeValues({{2, 0, 0, 0, 0, 0}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      first.get()));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      second.get()));
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* failed_signal = PendingFence(nullptr);
  iree_vm_list_t* reserved = nullptr;
  IREE_ASSERT_OK(InfeedAsync("in", wait, failed_signal, &reserved));
  iree_hal_fence_t* signal = PendingFence(nullptr);
  iree_vm_list_t* next = nullptr;
  IREE_ASSERT_OK(InfeedAsync("in", nullptr, signal, &next));
  IREE_ASSERT_OK(WaitFence(signal));
  EXPECT_EQ(ReadValues(next)[0][0], 2);

  iree_hal_semaphore_fail(wait_semaphore,
                          iree_make_status(IREE_STATUS_CANCELLED, "upstream"));
  EXPECT_THAT(iree::Status(WaitFence(failed_signal)),
              testing::Not(iree::testing::status::IsOk()));
  // The failed request's descriptor is offered again from its position.
  iree_hal_fence_t* retry_signal = PendingFence(nullptr);
  iree_vm_list_t* retry = nullptr;
  IREE_ASSERT_OK(InfeedAsync("in", nullptr, retry_signal, &retry));
  IREE_ASSERT_OK(WaitFence(retry_signal));
  EXPECT_EQ(ReadValues(retry)[0][0], 1);
  iree_vm_list_release(reserved);
  iree_vm_list_release(next);
  iree_vm_list_release(retry);
}

TEST_F(StableHLOIOAsyncTest, FailedPredecessorSuppressesTheOutfeed) {
  auto values = MakeValues({{4, 4, 4, 4, 4, 4}});
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(OutfeedAsync("out", values.get(), wait, signal));
  iree_hal_semaphore_fail(wait_semaphore,
                          iree_make_status(IREE_STATUS_CANCELLED, "upstream"));
  EXPECT_THAT(iree::Status(WaitFence(signal)),
              testing::Not(iree::testing::status::IsOk()));
  iree_vm_list_t* popped = nullptr;
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_pop_outfeed(
                  queues_, IREE_SV("out"), &popped)),
              StatusIs(iree::StatusCode::kUnavailable));
}

TEST_F(StableHLOIOAsyncTest, EmptyAndFullQueuesFailAdmission) {
  iree_hal_fence_t* signal = PendingFence(nullptr);
  EXPECT_THAT(iree::Status(InfeedAsync("missing", nullptr, signal)),
              StatusIs(iree::StatusCode::kUnavailable));
  EXPECT_THAT(iree::Status(iree_hal_fence_query(signal)),
              testing::Not(iree::testing::status::IsOk()));

  iree_stablehlo_io_queues_options_t options = {};
  options.entry_capacity = 1;
  options.max_config_length = 8;
  RecreateQueues(options);
  auto values = MakeValues({{5, 5, 5, 5, 5, 5}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      values.get()));
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_push_infeed(
                  queues_, IREE_SV("in"), values.get())),
              StatusIs(iree::StatusCode::kResourceExhausted));
  iree_hal_fence_t* full_signal = PendingFence(nullptr);
  EXPECT_THAT(
      iree::Status(OutfeedAsync("out", values.get(), nullptr, full_signal)),
      StatusIs(iree::StatusCode::kResourceExhausted));
  EXPECT_THAT(iree::Status(iree_hal_fence_query(full_signal)),
              testing::Not(iree::testing::status::IsOk()));
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_push_infeed(
                  queues_, IREE_SV("longer than eight"), values.get())),
              StatusIs(iree::StatusCode::kResourceExhausted));
}

TEST_F(StableHLOIOAsyncTest, OutfeedSnapshotSurvivesLaterWrites) {
  auto values = MakeValues({{1, 2, 3, 4, 5, 6}});
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(OutfeedAsync("out", values.get(), nullptr, signal));
  IREE_ASSERT_OK(WaitFence(signal));
  iree_vm_ref_t ref = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(values.get(), 0, &ref));
  const float overwrite[6] = {9, 9, 9, 9, 9, 9};
  IREE_ASSERT_OK(iree_hal_device_transfer_h2d(
      device_, overwrite,
      iree_hal_buffer_view_buffer(iree_hal_buffer_view_deref(ref)), 0,
      sizeof(overwrite), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
      iree_infinite_timeout()));
  values.reset();
  iree_vm_list_t* popped = nullptr;
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  EXPECT_EQ(ReadValues(popped),
            (std::vector<std::vector<float>>{{1, 2, 3, 4, 5, 6}}));
  iree_vm_list_release(popped);
}

TEST_F(StableHLOIOAsyncTest, ReceiveCarriesTheDescriptorShape) {
  iree::vm::ref<iree_vm_list_t> list;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                     iree_allocator_system(), &list));
  const iree_hal_dim_t shape[] = {3, 5};
  std::vector<float> data(15, 2.0f);
  iree_hal_buffer_params_t params = {
      .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
  };
  iree_hal_buffer_view_t* view = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_view_allocate_buffer_copy(
      device_, iree_hal_device_allocator(device_), 2, shape,
      IREE_HAL_ELEMENT_TYPE_FLOAT_32, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
      params,
      iree_make_const_byte_span(data.data(), data.size() * sizeof(float)),
      &view));
  PushRef(list.get(), iree_hal_buffer_view_move_ref(view));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_recv(queues_, 4, list.get()));

  auto inputs = Inputs();
  PushI64(inputs.get(), 4);
  PushI64(inputs.get(), IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE);
  PushFence(inputs.get(), nullptr);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  PushFence(inputs.get(), signal);
  iree::vm::ref<iree_vm_list_t> results;
  IREE_ASSERT_OK(Invoke("stablehlo_io.recv_async", inputs.get(), results));
  IREE_ASSERT_OK(WaitFence(signal));
  iree_vm_ref_t list_ref = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(results.get(), 0, &list_ref));
  iree_vm_ref_t view_ref = iree_vm_ref_null();
  IREE_ASSERT_OK(
      iree_vm_list_get_ref_assign(iree_vm_list_deref(list_ref), 0, &view_ref));
  iree_hal_buffer_view_t* received = iree_hal_buffer_view_deref(view_ref);
  ASSERT_EQ(iree_hal_buffer_view_shape_rank(received), 2);
  EXPECT_EQ(iree_hal_buffer_view_shape_dim(received, 0), 3);
  EXPECT_EQ(iree_hal_buffer_view_shape_dim(received, 1), 5);
}

TEST_F(StableHLOIOAsyncTest, SendPublishesAfterItsWait) {
  auto values = MakeValues({{3, 1, 4, 1, 5, 9}});
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  auto inputs = Inputs();
  PushI64(inputs.get(), 5);
  PushI64(inputs.get(), IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST);
  PushRef(inputs.get(), iree_vm_list_retain_ref(values.get()));
  PushFence(inputs.get(), wait);
  PushFence(inputs.get(), signal);
  iree::vm::ref<iree_vm_list_t> results;
  IREE_ASSERT_OK(Invoke("stablehlo_io.send_async", inputs.get(), results));
  iree_vm_list_t* sent = nullptr;
  EXPECT_THAT(
      iree::Status(iree_stablehlo_io_queues_pop_send(queues_, 5, &sent)),
      StatusIs(iree::StatusCode::kUnavailable));
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(WaitFence(signal));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_pop_send(queues_, 5, &sent));
  EXPECT_EQ(ReadValues(sent),
            (std::vector<std::vector<float>>{{3, 1, 4, 1, 5, 9}}));
  iree_vm_list_release(sent);
}

TEST_F(StableHLOIOAsyncTest, ShutdownRefusesNewRequestsAndDrains) {
  auto values = MakeValues({{7, 7, 7, 7, 7, 7}});
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* pending = PendingFence(nullptr);
  IREE_ASSERT_OK(OutfeedAsync("out", values.get(), wait, pending));
  iree_stablehlo_io_queues_shutdown(queues_);
  iree_hal_fence_t* refused = PendingFence(nullptr);
  EXPECT_THAT(iree::Status(OutfeedAsync("out", values.get(), nullptr, refused)),
              StatusIs(iree::StatusCode::kFailedPrecondition));
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_wait_idle(
                  queues_, iree_make_timeout_ms(0))),
              StatusIs(iree::StatusCode::kDeadlineExceeded));
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_wait_idle(queues_, iree_make_timeout_ms(5000)));
  IREE_ASSERT_OK(iree_hal_fence_query(pending));
}

TEST_F(StableHLOIOAsyncTest, AsyncExportsFailTheSignalOnInvalidArguments) {
  auto values = MakeValues({{6, 6, 6, 6, 6, 6}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      values.get()));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_recv(queues_, 4, values.get()));
  iree::vm::ref<iree_vm_list_t> results;

  // A list where the config buffer belongs.
  iree_hal_fence_t* infeed_signal = PendingFence(nullptr);
  auto infeed = Inputs();
  PushRef(infeed.get(), iree_vm_list_retain_ref(values.get()));
  PushFence(infeed.get(), nullptr);
  PushFence(infeed.get(), infeed_signal);
  EXPECT_THAT(
      iree::Status(Invoke("stablehlo_io.infeed_async", infeed.get(), results)),
      StatusIs(iree::StatusCode::kInvalidArgument));
  EXPECT_TRUE(FenceFailed(infeed_signal));

  // A config buffer where the values list belongs.
  iree_hal_fence_t* outfeed_signal = PendingFence(nullptr);
  auto outfeed = Inputs();
  PushRef(outfeed.get(), iree_vm_buffer_move_ref(MakeConfig("out").release()));
  PushRef(outfeed.get(), iree_vm_buffer_move_ref(MakeConfig("out").release()));
  PushFence(outfeed.get(), nullptr);
  PushFence(outfeed.get(), outfeed_signal);
  EXPECT_THAT(iree::Status(
                  Invoke("stablehlo_io.outfeed_async", outfeed.get(), results)),
              StatusIs(iree::StatusCode::kInvalidArgument));
  EXPECT_TRUE(FenceFailed(outfeed_signal));

  // A config buffer where the wait fence belongs.
  iree_hal_fence_t* recv_signal = PendingFence(nullptr);
  auto recv = Inputs();
  PushI64(recv.get(), 4);
  PushI64(recv.get(), IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE);
  PushRef(recv.get(), iree_vm_buffer_move_ref(MakeConfig("wait").release()));
  PushFence(recv.get(), recv_signal);
  EXPECT_THAT(
      iree::Status(Invoke("stablehlo_io.recv_async", recv.get(), results)),
      StatusIs(iree::StatusCode::kInvalidArgument));
  EXPECT_TRUE(FenceFailed(recv_signal));

  // A config buffer where the values list belongs.
  iree_hal_fence_t* send_signal = PendingFence(nullptr);
  auto send = Inputs();
  PushI64(send.get(), 5);
  PushI64(send.get(), IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST);
  PushRef(send.get(), iree_vm_buffer_move_ref(MakeConfig("send").release()));
  PushFence(send.get(), nullptr);
  PushFence(send.get(), send_signal);
  EXPECT_THAT(
      iree::Status(Invoke("stablehlo_io.send_async", send.get(), results)),
      StatusIs(iree::StatusCode::kInvalidArgument));
  EXPECT_TRUE(FenceFailed(send_signal));

  // No request reserved or published anything.
  iree_vm_list_t* popped = nullptr;
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_pop_outfeed(
                  queues_, IREE_SV("out"), &popped)),
              StatusIs(iree::StatusCode::kUnavailable));
  EXPECT_THAT(
      iree::Status(iree_stablehlo_io_queues_pop_send(queues_, 5, &popped)),
      StatusIs(iree::StatusCode::kUnavailable));
  iree_hal_fence_t* infeed_after = PendingFence(nullptr);
  IREE_ASSERT_OK(InfeedAsync("in", nullptr, infeed_after));
  IREE_ASSERT_OK(WaitFence(infeed_after));
  auto recv_after = Inputs();
  PushI64(recv_after.get(), 4);
  PushI64(recv_after.get(), IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE);
  IREE_ASSERT_OK(Invoke("stablehlo_io.recv", recv_after.get(), results));
}

TEST_F(StableHLOIOAsyncTest, DrainWaitsForAPausedSendAdmission) {
  RecreateModuleWithPausingAllocator();
  auto values = MakeValues({{8, 6, 4, 2, 0, 1}});
  iree_hal_fence_t* signal = PendingFence(nullptr);
  pausing_.Arm(/*fail=*/false);
  iree_status_t admission = iree_ok_status();
  std::thread sender(
      [&] { admission = OutfeedAsync("out", values.get(), nullptr, signal); });
  pausing_.WaitPaused();
  iree_stablehlo_io_queues_shutdown(queues_);
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_wait_idle(
                  queues_, iree_make_timeout_ms(0))),
              StatusIs(iree::StatusCode::kDeadlineExceeded));
  pausing_.Release();
  IREE_EXPECT_OK(
      iree_stablehlo_io_queues_wait_idle(queues_, iree_make_timeout_ms(5000)));
  sender.join();
  IREE_ASSERT_OK(admission);
  IREE_EXPECT_OK(iree_hal_fence_query(signal));
  iree_vm_list_t* popped = nullptr;
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  EXPECT_EQ(ReadValues(popped),
            (std::vector<std::vector<float>>{{8, 6, 4, 2, 0, 1}}));
  iree_vm_list_release(popped);
}

TEST_F(StableHLOIOAsyncTest, DrainWaitsForAPausedReceiveRollback) {
  auto values = MakeValues({{1, 3, 5, 7, 9, 2}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      values.get()));
  RecreateModuleWithPausingAllocator();
  iree_hal_fence_t* signal = PendingFence(nullptr);
  pausing_.Arm(/*fail=*/true);
  iree_status_t admission = iree_ok_status();
  std::thread receiver([&] { admission = InfeedAsync("in", nullptr, signal); });
  pausing_.WaitPaused();
  iree_stablehlo_io_queues_shutdown(queues_);
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_wait_idle(
                  queues_, iree_make_timeout_ms(0))),
              StatusIs(iree::StatusCode::kDeadlineExceeded));
  pausing_.Release();
  IREE_EXPECT_OK(
      iree_stablehlo_io_queues_wait_idle(queues_, iree_make_timeout_ms(5000)));
  receiver.join();
  EXPECT_EQ(iree_status_consume_code(admission),
            IREE_STATUS_RESOURCE_EXHAUSTED);
  EXPECT_TRUE(FenceFailed(signal));
}

TEST_F(StableHLOIOAsyncTest, DrainJoinsEveryTimepointOfASignal) {
  auto values = MakeValues({{2, 7, 1, 8, 2, 8}});
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_semaphore_t* first = nullptr;
  iree_hal_semaphore_t* second = nullptr;
  PendingFence(&first);
  PendingFence(&second);
  iree_hal_fence_t* signal = nullptr;
  IREE_ASSERT_OK(iree_hal_fence_create(2, iree_allocator_system(), &signal));
  fences_.push_back(signal);
  IREE_ASSERT_OK(iree_hal_fence_insert(signal, first, 1));
  IREE_ASSERT_OK(iree_hal_fence_insert(signal, second, 1));
  IREE_ASSERT_OK(OutfeedAsync("out", values.get(), wait, signal));
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_wait_idle(
                  queues_, iree_make_timeout_ms(0))),
              StatusIs(iree::StatusCode::kDeadlineExceeded));
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_wait_idle(queues_, iree_make_timeout_ms(5000)));
  IREE_EXPECT_OK(iree_hal_fence_query(signal));
}

// One preallocated 64-byte snapshot slot on the outfeed path.
static iree_stablehlo_io_queues_options_t OneSnapshotSlot(
    iree_device_size_t slot_size) {
  iree_stablehlo_io_queues_options_t options = {};
  options.entry_capacity = 4;
  options.max_config_length = 8;
  options.snapshot_slot_count = 1;
  options.snapshot_slot_size = slot_size;
  return options;
}

// Run with IREE_STABLEHLO_IO_TEST_DEVICE to exercise an accelerator's actual
// capability rejection as well as the heap allocator's supported path.
TEST_F(StableHLOIOTest, ModuleCreationChecksSnapshotBufferCompatibility) {
  auto options = OneSnapshotSlot(64);
  iree_stablehlo_io_queues_t* queues = nullptr;
  IREE_ASSERT_OK(iree_stablehlo_io_queues_create_with_options(
      &options, iree_allocator_system(), &queues));
  iree_hal_buffer_params_t params = {};
  params.type =
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER |
                 IREE_HAL_BUFFER_USAGE_MAPPING |
                 IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT;
  auto compatibility = iree_hal_allocator_query_buffer_compatibility(
      iree_hal_device_allocator(device_), params, 64, nullptr, nullptr);
  iree_vm_module_t* module = nullptr;
  iree_status_t status = iree_stablehlo_io_module_create(
      instance_, device_, queues, iree_allocator_system(), &module);
  if (iree_all_bits_set(compatibility,
                        IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_HEAP_BUFFER |
                            IREE_HAL_BUFFER_COMPATIBILITY_QUEUE_TRANSFER)) {
    IREE_EXPECT_OK(status);
    EXPECT_NE(module, nullptr);
  } else {
    EXPECT_THAT(iree::Status(std::move(status)),
                StatusIs(iree::StatusCode::kUnavailable));
    EXPECT_EQ(module, nullptr);
  }
  iree_vm_module_release(module);
  iree_stablehlo_io_queues_release(queues);
}

TEST_F(StableHLOIOAsyncTest, SnapshotSlotRecyclesAfterTheLastAlias) {
  RecreateQueues(OneSnapshotSlot(64));
  auto first = MakeValues({{1, 2, 3, 4, 5, 6}});
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(OutfeedAsync("out", first.get(), nullptr, signal));
  IREE_ASSERT_OK(WaitFence(signal));
  iree_vm_list_t* popped = nullptr;
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  iree_hal_buffer_t* alias = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(
      iree_hal_buffer_view_buffer(
          iree_vm_list_get_buffer_view_assign(popped, 0)),
      sizeof(float), 2 * sizeof(float), iree_allocator_system(), &alias));
  iree_vm_list_release(popped);

  // The subspan still holds the only slot.
  auto second = MakeValues({{9, 8, 7, 6, 5, 4}});
  iree_hal_fence_t* exhausted = PendingFence(nullptr);
  EXPECT_THAT(
      iree::Status(OutfeedAsync("out", second.get(), nullptr, exhausted)),
      StatusIs(iree::StatusCode::kResourceExhausted));
  EXPECT_TRUE(FenceFailed(exhausted));
  float kept[2] = {0, 0};
  IREE_ASSERT_OK(iree_hal_device_transfer_d2h(
      device_, alias, 0, kept, sizeof(kept),
      IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()));
  EXPECT_EQ(kept[0], 2);
  EXPECT_EQ(kept[1], 3);
  iree_hal_buffer_release(alias);

  iree_hal_fence_t* reused = PendingFence(nullptr);
  IREE_ASSERT_OK(OutfeedAsync("out", second.get(), nullptr, reused));
  IREE_ASSERT_OK(WaitFence(reused));
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  EXPECT_EQ(ReadValues(popped),
            (std::vector<std::vector<float>>{{9, 8, 7, 6, 5, 4}}));
  iree_vm_list_release(popped);
}

TEST_F(StableHLOIOAsyncTest, SnapshotSlotRefusesOversizedValues) {
  // A 2x3 f32 value is 24 bytes.
  RecreateQueues(OneSnapshotSlot(16));
  auto values = MakeValues({{1, 1, 2, 3, 5, 8}});
  iree_hal_fence_t* signal = PendingFence(nullptr);
  EXPECT_THAT(iree::Status(OutfeedAsync("out", values.get(), nullptr, signal)),
              StatusIs(iree::StatusCode::kResourceExhausted));
  EXPECT_TRUE(FenceFailed(signal));
  auto inputs = Inputs();
  PushRef(inputs.get(), iree_vm_buffer_move_ref(MakeConfig("out").release()));
  PushRef(inputs.get(), iree_vm_list_retain_ref(values.get()));
  iree::vm::ref<iree_vm_list_t> results;
  EXPECT_THAT(
      iree::Status(Invoke("stablehlo_io.outfeed", inputs.get(), results)),
      StatusIs(iree::StatusCode::kResourceExhausted));
  iree_vm_list_t* popped = nullptr;
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_pop_outfeed(
                  queues_, IREE_SV("out"), &popped)),
              StatusIs(iree::StatusCode::kUnavailable));
}

TEST_F(StableHLOIOAsyncTest, PendingSnapshotOutlivesItsQueues) {
  RecreateQueues(OneSnapshotSlot(64), counting_.allocator());
  auto values = MakeValues({{3, 3, 3, 4, 4, 4}});
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(OutfeedAsync("out", values.get(), wait, signal));
  iree_stablehlo_io_queues_shutdown(queues_);
  iree_vm_context_release(context_);
  context_ = nullptr;
  iree_vm_module_release(module_);
  module_ = nullptr;
  iree_stablehlo_io_queues_release(queues_);
  queues_ = nullptr;
  // The pending copy keeps the slot memory allocated.
  EXPECT_GT(counting_.live(), 0);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(WaitFence(signal));
}

TEST_F(StableHLOIOAsyncTest, LegacyInfeedWaitsForPendingReadiness) {
  iree_hal_semaphore_t* ready_semaphore = nullptr;
  iree_hal_fence_t* ready = PendingFence(&ready_semaphore);
  auto values = MakeValues({{2, 4, 6, 8, 10, 12}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed_ready(
      queues_, IREE_SV("in"), values.get(), ready));
  // The application signals readiness while the legacy call waits.
  std::thread producer([&] {
    IREE_CHECK_OK(iree_hal_semaphore_signal(ready_semaphore, 1, nullptr));
  });
  auto inputs = Inputs();
  PushRef(inputs.get(), iree_vm_buffer_move_ref(MakeConfig("in").release()));
  iree::vm::ref<iree_vm_list_t> results;
  iree_status_t status = Invoke("stablehlo_io.infeed", inputs.get(), results);
  producer.join();
  IREE_ASSERT_OK(status);
  iree_vm_ref_t list_ref = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(results.get(), 0, &list_ref));
  EXPECT_EQ(ReadValues(iree_vm_list_deref(list_ref)),
            (std::vector<std::vector<float>>{{2, 4, 6, 8, 10, 12}}));
}

TEST_F(StableHLOIOAsyncTest, LegacyInfeedReturnsAFailedReadiness) {
  iree_hal_semaphore_t* ready_semaphore = nullptr;
  iree_hal_fence_t* ready = PendingFence(&ready_semaphore);
  auto values = MakeValues({{1, 1, 1, 1, 1, 1}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed_ready(
      queues_, IREE_SV("in"), values.get(), ready));
  std::thread producer([&] {
    iree_hal_semaphore_fail(ready_semaphore,
                            iree_make_status(IREE_STATUS_DATA_LOSS, "input"));
  });
  auto inputs = Inputs();
  PushRef(inputs.get(), iree_vm_buffer_move_ref(MakeConfig("in").release()));
  iree::vm::ref<iree_vm_list_t> results;
  iree_status_t status = Invoke("stablehlo_io.infeed", inputs.get(), results);
  producer.join();
  EXPECT_THAT(iree::Status(std::move(status)),
              testing::Not(iree::testing::status::IsOk()));
}

TEST_F(StableHLOIOAsyncTest, LegacyReceivesAreRefusedAfterShutdown) {
  auto values = MakeValues({{3, 3, 3, 3, 3, 3}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      values.get()));
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_recv(queues_, 4, values.get()));
  iree_stablehlo_io_queues_shutdown(queues_);
  auto infeed = Inputs();
  PushRef(infeed.get(), iree_vm_buffer_move_ref(MakeConfig("in").release()));
  iree::vm::ref<iree_vm_list_t> results;
  EXPECT_THAT(
      iree::Status(Invoke("stablehlo_io.infeed", infeed.get(), results)),
      StatusIs(iree::StatusCode::kFailedPrecondition));
  auto recv = Inputs();
  PushI64(recv.get(), 4);
  PushI64(recv.get(), IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE);
  EXPECT_THAT(iree::Status(Invoke("stablehlo_io.recv", recv.get(), results)),
              StatusIs(iree::StatusCode::kFailedPrecondition));
}

}  // namespace

TEST_F(StableHLOIOAsyncTest, ConsolidateAsyncSignalsAfterWait) {
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(ConsolidateAsync(wait, signal));
  EXPECT_THAT(iree::Status(iree_hal_fence_query(signal)),
              StatusIs(iree::StatusCode::kDeferred));
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(WaitFence(signal));
}

TEST_F(StableHLOIOAsyncTest, ConsolidateAsyncHoldsAnEntryUntilReached) {
  iree_stablehlo_io_queues_options_t options = {};
  options.entry_capacity = 1;
  options.max_config_length = 8;
  RecreateQueues(options);
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* first = PendingFence(nullptr);
  IREE_ASSERT_OK(ConsolidateAsync(wait, first));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 1);
  iree_hal_fence_t* refused = PendingFence(nullptr);
  EXPECT_THAT(iree::Status(ConsolidateAsync(wait, refused)),
              StatusIs(iree::StatusCode::kResourceExhausted));
  EXPECT_TRUE(FenceFailed(refused));
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(WaitFence(first));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 0);
  iree_hal_fence_t* second = PendingFence(nullptr);
  IREE_ASSERT_OK(ConsolidateAsync(nullptr, second));
  IREE_ASSERT_OK(WaitFence(second));
}

TEST_F(StableHLOIOAsyncTest, ConsolidateAsyncPropagatesFailure) {
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(ConsolidateAsync(wait, signal));
  iree_hal_semaphore_fail(wait_semaphore,
                          iree_make_status(IREE_STATUS_DATA_LOSS, "wait"));
  EXPECT_THAT(iree::Status(WaitFence(signal)),
              testing::Not(iree::testing::status::IsOk()));
  EXPECT_TRUE(FenceFailed(signal));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 0);
}

TEST_F(StableHLOIOAsyncTest, ConsolidateAsyncRefusedAfterShutdown) {
  iree_stablehlo_io_queues_shutdown(queues_);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  EXPECT_THAT(iree::Status(ConsolidateAsync(nullptr, signal)),
              StatusIs(iree::StatusCode::kFailedPrecondition));
  EXPECT_TRUE(FenceFailed(signal));
}

TEST_F(StableHLOIOAsyncTest, WaitIdleDrainsSummaries) {
  iree_hal_semaphore_t* wait_semaphore = nullptr;
  iree_hal_fence_t* wait = PendingFence(&wait_semaphore);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  IREE_ASSERT_OK(ConsolidateAsync(wait, signal));
  iree_stablehlo_io_queues_shutdown(queues_);
  EXPECT_THAT(iree::Status(iree_stablehlo_io_queues_wait_idle(
                  queues_, iree_make_timeout_ms(0))),
              StatusIs(iree::StatusCode::kDeadlineExceeded));
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait_semaphore, 1, nullptr));
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_wait_idle(queues_, iree_make_timeout_ms(5000)));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 0);
}

TEST_F(StableHLOIOAsyncTest, EntryCountSettles) {
  auto values = MakeValues({{4, 4, 4, 4, 4, 4}});
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_infeed(queues_, IREE_SV("in"),
                                                      values.get()));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 1);
  iree_hal_fence_t* signal = PendingFence(nullptr);
  iree_vm_list_t* received = nullptr;
  IREE_ASSERT_OK(InfeedAsync("in", nullptr, signal, &received));
  iree_vm_list_release(received);
  IREE_ASSERT_OK(WaitFence(signal));
  EXPECT_EQ(iree_stablehlo_io_queues_entry_count(queues_), 0);
}
