// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Contexts over a caller-owned device group, and the convenience constructor's
// refusal to regroup a device.

#include <memory>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_device.h"
#include "iree/hal/testing/mock_device.h"
#include "iree/hal/testing/poisoning_allocator.h"
#include "iree/modules/hal/module.h"
#include "iree/runtime/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using ::iree::testing::status::StatusIs;

struct ContextDeleter {
  void operator()(iree_vm_context_t* context) const {
    iree_vm_context_release(context);
  }
};
using ContextPtr = std::unique_ptr<iree_vm_context_t, ContextDeleter>;

class SessionDeviceGroupTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_runtime_instance_options_t instance_options;
    iree_runtime_instance_options_initialize(&instance_options);
    IREE_ASSERT_OK(iree_runtime_instance_create(
        &instance_options, iree_allocator_system(), &instance_));
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("heap"), iree_allocator_system(), iree_allocator_system(),
        &device_allocator_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool_));
    iree_hal_sync_device_params_t params;
    iree_hal_sync_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    IREE_ASSERT_OK(iree_hal_sync_device_create(
        IREE_SV("local-sync"), &params, &create_params, 0, nullptr,
        device_allocator_, iree_allocator_system(), &device_));
    iree_runtime_session_options_initialize(&session_options_);
  }

  void TearDown() override {
    iree_hal_device_group_release(device_group_);
    iree_hal_device_release(device_);
    iree_async_proactor_pool_release(proactor_pool_);
    iree_hal_allocator_release(device_allocator_);
    iree_runtime_instance_release(instance_);
  }

  iree_hal_device_t* CreateSyncDevice() {
    iree_hal_sync_device_params_t params;
    iree_hal_sync_device_params_initialize(&params);
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool_;
    iree_hal_device_t* device = nullptr;
    IREE_CHECK_OK(iree_hal_sync_device_create(
        IREE_SV("local-sync"), &params, &create_params, 0, nullptr,
        device_allocator_, iree_allocator_system(), &device));
    return device;
  }

  void CreateGroup() {
    iree_async_frontier_tracker_t* frontier_tracker = nullptr;
    IREE_ASSERT_OK(iree_async_frontier_tracker_create(
        iree_async_frontier_tracker_options_default(), iree_allocator_system(),
        &frontier_tracker));
    IREE_ASSERT_OK(iree_hal_device_group_create_from_device(
        device_, frontier_tracker, iree_allocator_system(), &device_group_));
    iree_async_frontier_tracker_release(frontier_tracker);
  }

  // Creates a context holding a HAL module over |device_group_|, with the
  // flags, debug sink and allocator a session uses.
  iree_status_t CreateGroupContext(ContextPtr* out_context) {
    iree_vm_instance_t* vm_instance =
        iree_runtime_instance_vm_instance(instance_);
    iree_vm_module_t* module = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_module_create(
        vm_instance, iree_hal_module_device_policy_default(), device_group_,
        IREE_HAL_MODULE_FLAG_NONE, iree_hal_module_debug_sink_stdio(stderr),
        iree_allocator_system(), &module));
    iree_vm_context_t* context = nullptr;
    iree_status_t status = iree_vm_context_create_with_modules(
        vm_instance, session_options_.context_flags, /*module_count=*/1,
        &module, iree_allocator_system(), &context);
    iree_vm_module_release(module);
    out_context->reset(context);
    return status;
  }

  // Calls hal.devices.count through |session|'s HAL module.
  static iree_status_t CountDevices(iree_runtime_session_t* session,
                                    int32_t* out_count) {
    iree_vm_list_t* outputs = nullptr;
    IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                             1, iree_allocator_system(),
                                             &outputs));
    iree_status_t status = iree_runtime_session_call_by_name(
        session, IREE_SV("hal.devices.count"), /*input_list=*/nullptr, outputs);
    iree_vm_value_t value;
    if (iree_status_is_ok(status)) {
      status = iree_vm_list_get_value(outputs, 0, &value);
    }
    if (iree_status_is_ok(status)) *out_count = value.i32;
    iree_vm_list_release(outputs);
    return status;
  }

  iree_runtime_instance_t* instance_ = nullptr;
  iree_hal_allocator_t* device_allocator_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  iree_hal_device_group_t* device_group_ = nullptr;
  iree_runtime_session_options_t session_options_;
};

TEST_F(SessionDeviceGroupTest, TwoContextsShareOneGroup) {
  CreateGroup();
  for (bool release_first_context_first : {true, false}) {
    ContextPtr contexts[2];
    for (ContextPtr& context : contexts) {
      IREE_ASSERT_OK(CreateGroupContext(&context));
    }
    int released = release_first_context_first ? 0 : 1;
    contexts[released].reset();
    iree_vm_context_t* context = contexts[1 - released].get();
    iree_vm_module_state_t* state = nullptr;
    IREE_ASSERT_OK(iree_vm_context_resolve_module_state(
        context, iree_vm_context_module_at(context, 0), &state));
    ASSERT_EQ(iree_hal_module_state_device_count(state), 1u);
    EXPECT_EQ(iree_hal_module_state_device_get(state, 0), device_);
  }
}

// A device that already belongs to a group keeps that assignment.
TEST_F(SessionDeviceGroupTest, CreateWithGroupedDeviceReusesItsAssignment) {
  CreateGroup();
  const iree_hal_device_topology_info_t* info =
      iree_hal_device_topology_info(device_);
  const iree_hal_topology_t* topology = info->topology;
  iree_runtime_session_t* session = nullptr;
  IREE_ASSERT_OK(iree_runtime_session_create_with_device(
      instance_, &session_options_, device_, iree_allocator_system(),
      &session));
  EXPECT_EQ(iree_hal_device_topology_info(device_)->topology, topology);
  EXPECT_EQ(iree_hal_device_topology_info(device_)->topology_index, 0u);
  int32_t count = 0;
  IREE_ASSERT_OK(CountDevices(session, &count));
  EXPECT_EQ(count, 1);
  iree_runtime_session_release(session);
}

// Two convenience sessions share one device; either may outlive the other.
TEST_F(SessionDeviceGroupTest, TwoSessionsOnOneDevice) {
  iree_runtime_session_t* sessions[2] = {nullptr, nullptr};
  for (iree_runtime_session_t*& session : sessions) {
    IREE_ASSERT_OK(iree_runtime_session_create_with_device(
        instance_, &session_options_, device_, iree_allocator_system(),
        &session));
  }
  iree_runtime_session_release(sessions[0]);
  int32_t count = 0;
  IREE_ASSERT_OK(CountDevices(sessions[1], &count));
  EXPECT_EQ(count, 1);
  EXPECT_EQ(iree_runtime_session_device(sessions[1]), device_);
  iree_runtime_session_release(sessions[1]);
}

TEST_F(SessionDeviceGroupTest, CreateWithUngroupedDeviceSucceeds) {
  iree_runtime_session_t* session = nullptr;
  IREE_ASSERT_OK(iree_runtime_session_create_with_device(
      instance_, &session_options_, device_, iree_allocator_system(),
      &session));
  int32_t count = 0;
  IREE_ASSERT_OK(CountDevices(session, &count));
  EXPECT_EQ(count, 1);
  iree_runtime_session_release(session);
}

// A module lists its devices in selection order, repeats included, and leaves
// every device's topology index alone.
TEST_F(SessionDeviceGroupTest, ModuleKeepsSelectionOrderAndRepeats) {
  iree_hal_device_t* device_b = CreateSyncDevice();
  iree_hal_device_t* device_c = CreateSyncDevice();
  iree_async_frontier_tracker_t* frontier_tracker = nullptr;
  IREE_ASSERT_OK(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), iree_allocator_system(),
      &frontier_tracker));
  iree_hal_device_group_builder_t builder;
  iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
  IREE_ASSERT_OK(iree_hal_device_group_builder_add_device(&builder, device_));
  IREE_ASSERT_OK(iree_hal_device_group_builder_add_device(&builder, device_b));
  IREE_ASSERT_OK(iree_hal_device_group_builder_finalize(
      &builder, iree_allocator_system(), &device_group_));
  iree_async_frontier_tracker_release(frontier_tracker);
  // Each group registers its axes with its own tracker.
  IREE_ASSERT_OK(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), iree_allocator_system(),
      &frontier_tracker));
  iree_hal_device_group_t* group_c = nullptr;
  IREE_ASSERT_OK(iree_hal_device_group_create_from_device(
      device_c, frontier_tracker, iree_allocator_system(), &group_c));
  iree_async_frontier_tracker_release(frontier_tracker);

  iree_vm_instance_t* vm_instance =
      iree_runtime_instance_vm_instance(instance_);
  auto expect_devices = [&](std::vector<iree_hal_device_t*> devices) {
    iree_vm_module_t* module = nullptr;
    IREE_ASSERT_OK(iree_hal_module_create_with_devices(
        vm_instance, iree_hal_module_device_policy_default(), devices.size(),
        devices.data(), IREE_HAL_MODULE_FLAG_NONE,
        iree_hal_module_debug_sink_null(), iree_allocator_system(), &module));
    iree_vm_context_t* context = nullptr;
    IREE_ASSERT_OK(iree_vm_context_create_with_modules(
        vm_instance, IREE_VM_CONTEXT_FLAG_NONE, 1, &module,
        iree_allocator_system(), &context));
    iree_vm_module_state_t* state = nullptr;
    IREE_ASSERT_OK(
        iree_vm_context_resolve_module_state(context, module, &state));
    ASSERT_EQ(iree_hal_module_state_device_count(state), devices.size());
    for (size_t i = 0; i < devices.size(); ++i) {
      EXPECT_EQ(iree_hal_module_state_device_get(state, i), devices[i]);
    }
    iree_vm_context_release(context);
    iree_vm_module_release(module);
  };
  expect_devices({device_c, device_, device_c, device_b});
  expect_devices({device_b});

  EXPECT_EQ(iree_hal_device_topology_info(device_)->topology_index, 0u);
  EXPECT_EQ(iree_hal_device_topology_info(device_b)->topology_index, 1u);
  EXPECT_EQ(iree_hal_device_topology_info(device_c)->topology_index, 0u);
  iree_hal_device_group_release(group_c);
  iree_hal_device_release(device_c);
  iree_hal_device_release(device_b);
}

// A module keeps the topology of a driver that does not retain its domain.
TEST_F(SessionDeviceGroupTest, ModuleKeepsTopologyOfDriversWithoutOwnership) {
  iree_hal_mock_device_options_t options;
  iree_hal_mock_device_options_initialize(&options);
  options.identifier = IREE_SV("mock");
  options.skip_topology_domain_ownership = true;
  iree_hal_device_t* device = nullptr;
  IREE_ASSERT_OK(
      iree_hal_mock_device_create(&options, iree_allocator_system(), &device));
  iree_async_frontier_tracker_t* frontier_tracker = nullptr;
  IREE_ASSERT_OK(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), iree_allocator_system(),
      &frontier_tracker));
  iree_hal_device_group_builder_t builder;
  iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
  iree_async_frontier_tracker_release(frontier_tracker);
  IREE_ASSERT_OK(iree_hal_device_group_builder_add_device(&builder, device));
  iree_hal_device_group_t* group = nullptr;
  IREE_ASSERT_OK(iree_hal_device_group_builder_finalize(
      &builder, iree_hal_testing_poisoning_allocator(), &group));

  iree_vm_module_t* module = nullptr;
  IREE_ASSERT_OK(iree_hal_module_create_with_devices(
      iree_runtime_instance_vm_instance(instance_),
      iree_hal_module_device_policy_default(), 1, &device,
      IREE_HAL_MODULE_FLAG_NONE, iree_hal_module_debug_sink_null(),
      iree_allocator_system(), &module));
  iree_hal_device_group_release(group);
  EXPECT_EQ(iree_hal_device_topology_info(device)->topology->device_count, 1u);

  iree_vm_module_release(module);
  IREE_ASSERT_OK(iree_hal_device_assign_topology_info(device, NULL));
  iree_hal_device_release(device);
}

// A device outside any group may report no topology info at all.
TEST_F(SessionDeviceGroupTest, ModuleAcceptsDeviceWithoutTopologyInfo) {
  iree_hal_mock_device_options_t options;
  iree_hal_mock_device_options_initialize(&options);
  options.identifier = IREE_SV("mock");
  options.null_topology_info = true;
  iree_hal_device_t* device = nullptr;
  IREE_ASSERT_OK(
      iree_hal_mock_device_create(&options, iree_allocator_system(), &device));
  iree_vm_module_t* module = nullptr;
  IREE_ASSERT_OK(iree_hal_module_create_with_devices(
      iree_runtime_instance_vm_instance(instance_),
      iree_hal_module_device_policy_default(), 1, &device,
      IREE_HAL_MODULE_FLAG_NONE, iree_hal_module_debug_sink_null(),
      iree_allocator_system(), &module));
  iree_vm_module_release(module);
  iree_hal_device_release(device);
}

// Fails the Nth allocation and every later one.
struct FailingAllocator {
  int remaining = 0;
  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<FailingAllocator*>(self);
    if ((command == IREE_ALLOCATOR_COMMAND_MALLOC ||
         command == IREE_ALLOCATOR_COMMAND_CALLOC ||
         command == IREE_ALLOCATOR_COMMAND_REALLOC) &&
        allocator->remaining-- <= 0) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "injected");
    }
    return iree_allocator_system().ctl(nullptr, command, params, inout_ptr);
  }
  iree_allocator_t get() { return {this, Control}; }
};

// A failed convenience creation leaves the device ungrouped, so a retry can
// group it again.
TEST_F(SessionDeviceGroupTest, FailedCreateLeavesDeviceUngrouped) {
  for (int succeed_after = 0;; ++succeed_after) {
    ASSERT_LT(succeed_after, 1000) << "session creation never succeeded";
    FailingAllocator failing;
    failing.remaining = succeed_after;
    iree_runtime_session_t* session = nullptr;
    iree_status_t status = iree_runtime_session_create_with_device(
        instance_, &session_options_, device_, failing.get(), &session);
    if (iree_status_is_ok(status)) {
      iree_runtime_session_release(session);
      break;
    }
    iree_status_ignore(status);
    ASSERT_FALSE(iree_hal_device_has_topology_assignment(device_))
        << "after failing allocation " << succeed_after;
  }
}

}  // namespace
