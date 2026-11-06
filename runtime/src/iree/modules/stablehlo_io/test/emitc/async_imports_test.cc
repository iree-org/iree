// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Generated C marshals the asynchronous stablehlo_io imports.

#include "iree/modules/stablehlo_io/test/emitc/async_imports.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/numa.h"
#include "iree/modules/hal/types.h"
#include "iree/modules/stablehlo_io/module.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tooling/device_util.h"
#include "iree/vm/api.h"

namespace {

class StableHLOIOEmitCTest : public ::testing::Test {
 protected:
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
    if (!device_uri) device_uri = "local-task";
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
    iree_vm_module_t* modules[2] = {nullptr, nullptr};
    IREE_ASSERT_OK(iree_stablehlo_io_module_create(
        instance_, device_, queues_, iree_allocator_system(), &modules[0]));
    IREE_ASSERT_OK(
        async_imports_create(instance_, iree_allocator_system(), &modules[1]));
    IREE_ASSERT_OK(iree_vm_context_create_with_modules(
        instance_, IREE_VM_CONTEXT_FLAG_NONE, 2, modules,
        iree_allocator_system(), &context_));
    iree_vm_module_release(modules[0]);
    iree_vm_module_release(modules[1]);
  }

  void TearDown() override {
    for (iree_hal_fence_t* fence : fences_) iree_hal_fence_release(fence);
    iree_vm_context_release(context_);
    iree_stablehlo_io_queues_release(queues_);
    iree_vm_instance_release(instance_);
    iree_hal_device_release(device_);
  }

  // A list holding one 3x5 f32 buffer view of |value|.
  iree::vm::ref<iree_vm_list_t> MakeValues(float value) {
    iree::vm::ref<iree_vm_list_t> list;
    IREE_CHECK_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                      iree_allocator_system(), &list));
    const iree_hal_dim_t shape[] = {3, 5};
    std::vector<float> data(15, value);
    iree_hal_buffer_params_t params = {
        .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
    };
    iree_hal_buffer_view_t* view = nullptr;
    IREE_CHECK_OK(iree_hal_buffer_view_allocate_buffer_copy(
        device_, iree_hal_device_allocator(device_), 2, shape,
        IREE_HAL_ELEMENT_TYPE_FLOAT_32, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
        params,
        iree_make_const_byte_span(data.data(), data.size() * sizeof(float)),
        &view));
    iree_vm_ref_t ref = iree_hal_buffer_view_move_ref(view);
    IREE_CHECK_OK(iree_vm_list_push_ref_move(list.get(), &ref));
    return list;
  }

  // The first element of the only buffer view of |list|.
  float FirstElement(iree_vm_list_t* list) {
    EXPECT_EQ(iree_vm_list_size(list), 1);
    iree_hal_buffer_view_t* view = iree_vm_list_get_buffer_view_assign(list, 0);
    float value = 0;
    IREE_CHECK_OK(iree_hal_device_transfer_d2h(
        device_, iree_hal_buffer_view_buffer(view), 0, &value, sizeof(value),
        IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()));
    return value;
  }

  // A fence at value 1 of a new semaphore, owned by the fixture.
  iree_hal_fence_t* PendingFence() {
    iree_hal_semaphore_t* semaphore = nullptr;
    IREE_CHECK_OK(
        iree_hal_semaphore_create(device_, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore));
    iree_hal_fence_t* fence = nullptr;
    IREE_CHECK_OK(iree_hal_fence_create_at(semaphore, 1,
                                           iree_allocator_system(), &fence));
    iree_hal_semaphore_release(semaphore);
    fences_.push_back(fence);
    return fence;
  }

  iree::vm::ref<iree_vm_list_t> Inputs() {
    iree::vm::ref<iree_vm_list_t> list;
    IREE_CHECK_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 5,
                                      iree_allocator_system(), &list));
    return list;
  }
  void PushRef(iree_vm_list_t* list, iree_vm_ref_t ref) {
    IREE_CHECK_OK(iree_vm_list_push_ref_move(list, &ref));
  }
  void PushI64(iree_vm_list_t* list, int64_t value) {
    iree_vm_value_t v = iree_vm_value_make_i64(value);
    IREE_CHECK_OK(iree_vm_list_push_value(list, &v));
  }

  // Invokes async_imports.|name| with |inputs| and returns its results.
  iree_status_t Invoke(const char* name, iree_vm_list_t* inputs,
                       iree::vm::ref<iree_vm_list_t>& out_results) {
    iree_vm_function_t function;
    IREE_RETURN_IF_ERROR(iree_vm_context_resolve_function(
        context_, iree_make_cstring_view(name), &function));
    IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                             1, iree_allocator_system(),
                                             &out_results));
    return iree_vm_invoke(context_, function, IREE_VM_INVOCATION_FLAG_NONE,
                          /*policy=*/nullptr, inputs, out_results.get(),
                          iree_allocator_system());
  }

  iree_status_t WaitFence(iree_hal_fence_t* fence) {
    return iree_hal_fence_wait(fence, iree_make_timeout_ms(5000),
                               IREE_ASYNC_WAIT_FLAG_NONE);
  }

  std::vector<iree_hal_fence_t*> fences_;
  iree_hal_device_t* device_ = nullptr;
  iree_vm_instance_t* instance_ = nullptr;
  iree_stablehlo_io_queues_t* queues_ = nullptr;
  iree_vm_context_t* context_ = nullptr;
};

TEST_F(StableHLOIOEmitCTest, OutfeedAsyncMarshalsRrrrV) {
  auto values = MakeValues(2.5f);
  iree::vm::ref<iree_vm_buffer_t> config;
  IREE_ASSERT_OK(iree_vm_buffer_create(
      IREE_VM_BUFFER_ACCESS_ORIGIN_HOST | IREE_VM_BUFFER_ACCESS_MUTABLE, 3, 1,
      iree_allocator_system(), &config));
  IREE_ASSERT_OK(iree_vm_buffer_write_elements("out", config.get(), 0, 3, 1));
  iree_hal_fence_t* signal = PendingFence();
  auto inputs = Inputs();
  PushRef(inputs.get(), iree_vm_buffer_retain_ref(config.get()));
  PushRef(inputs.get(), iree_vm_list_retain_ref(values.get()));
  PushRef(inputs.get(), iree_vm_ref_null());
  PushRef(inputs.get(), iree_hal_fence_retain_ref(signal));
  iree::vm::ref<iree_vm_list_t> results;
  IREE_ASSERT_OK(Invoke("async_imports.outfeed", inputs.get(), results));
  IREE_ASSERT_OK(WaitFence(signal));
  iree_vm_list_t* popped = nullptr;
  IREE_ASSERT_OK(
      iree_stablehlo_io_queues_pop_outfeed(queues_, IREE_SV("out"), &popped));
  EXPECT_EQ(FirstElement(popped), 2.5f);
  iree_vm_list_release(popped);
}

TEST_F(StableHLOIOEmitCTest, RecvAsyncMarshalsIIrrR) {
  auto values = MakeValues(4.25f);
  IREE_ASSERT_OK(iree_stablehlo_io_queues_push_recv(queues_, 4, values.get()));
  iree_hal_fence_t* signal = PendingFence();
  auto inputs = Inputs();
  PushI64(inputs.get(), 4);
  PushI64(inputs.get(), IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE);
  PushRef(inputs.get(), iree_vm_ref_null());
  PushRef(inputs.get(), iree_hal_fence_retain_ref(signal));
  iree::vm::ref<iree_vm_list_t> results;
  IREE_ASSERT_OK(Invoke("async_imports.recv", inputs.get(), results));
  IREE_ASSERT_OK(WaitFence(signal));
  iree_vm_ref_t list_ref = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_get_ref_assign(results.get(), 0, &list_ref));
  EXPECT_EQ(FirstElement(iree_vm_list_deref(list_ref)), 4.25f);
}

TEST_F(StableHLOIOEmitCTest, SendAsyncMarshalsIIrrrV) {
  auto values = MakeValues(7.75f);
  iree_hal_fence_t* signal = PendingFence();
  auto inputs = Inputs();
  PushI64(inputs.get(), 5);
  PushI64(inputs.get(), IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST);
  PushRef(inputs.get(), iree_vm_list_retain_ref(values.get()));
  PushRef(inputs.get(), iree_vm_ref_null());
  PushRef(inputs.get(), iree_hal_fence_retain_ref(signal));
  iree::vm::ref<iree_vm_list_t> results;
  IREE_ASSERT_OK(Invoke("async_imports.send", inputs.get(), results));
  IREE_ASSERT_OK(WaitFence(signal));
  iree_vm_list_t* sent = nullptr;
  IREE_ASSERT_OK(iree_stablehlo_io_queues_pop_send(queues_, 5, &sent));
  EXPECT_EQ(FirstElement(sent), 7.75f);
  iree_vm_list_release(sent);
}

}  // namespace
