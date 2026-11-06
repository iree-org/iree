// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DEVICE_GROUP_H_
#define IREE_HAL_DEVICE_GROUP_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/device.h"
#include "iree/hal/topology.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_device_group_t
//===----------------------------------------------------------------------===//

// A group of HAL devices with an immutable topology matrix describing their
// relationships.
//
// The device group is the runtime representation of a set of devices
// cooperating on a workload. It owns (retains) all devices added to it and
// builds an immutable topology matrix during creation that encodes directional
// device relationships: synchronization modes, buffer sharing capabilities,
// and relative costs.
//
// The topology is computed once during group creation from device capabilities
// and optional driver-specific refinement. After creation both the device set
// and topology are immutable. Devices cache a pointer to the topology for
// lock-free concurrent edge queries.
//
// Lifetime: the topology and frontier tracker live in a topology domain that
// the group and each of its devices retain, so a device keeps its topology
// after the group is released. The group retains all its devices.
//
// Thread safety: the group is immutable after creation and can be queried
// concurrently from any thread without synchronization.
typedef struct iree_hal_device_group_t iree_hal_device_group_t;

// Callback function used to produce a replacement for one device in a source
// group.
//
// |source_device| is borrowed from |source_group| at |device_index|. On success
// |out_replacement_device| must contain a device retained for the caller.
// create_with_replacements consumes that reference whether group creation later
// succeeds or fails.
typedef iree_status_t(IREE_API_PTR* iree_hal_device_group_replacement_fn_t)(
    iree_hal_device_group_t* source_group, iree_host_size_t device_index,
    iree_hal_device_t* source_device, void* user_data,
    iree_hal_device_t** out_replacement_device);

// Callback used to replace devices while preserving a source group topology.
typedef struct iree_hal_device_group_replacement_callback_t {
  // Function called once for each source-group device in topology order.
  iree_hal_device_group_replacement_fn_t fn;
  // Opaque caller-owned value passed to |fn|.
  void* user_data;
} iree_hal_device_group_replacement_callback_t;

// Creates a single-device group.
// Equivalent to initializing a builder, adding the device, and finalizing.
IREE_API_EXPORT iree_status_t iree_hal_device_group_create_from_device(
    iree_hal_device_t* device, iree_async_frontier_tracker_t* frontier_tracker,
    iree_allocator_t host_allocator, iree_hal_device_group_t** out_group);

// Creates a device group by replacing the devices in |source_group| while
// preserving the source topology and frontier tracker.
//
// |replacement_callback| is invoked once for each source device in topology
// order. The new group retains all replacement devices and assigns topology
// information that shares the source topology domain. A replacement that is
// the source device at the same index keeps its assignment. Other replacements
// must be distinct and not already in a group, else FAILED_PRECONDITION.
//
// This is intended for instrumentation and policy wrappers that must preserve a
// precomputed topology while changing the device objects exposed to consumers.
IREE_API_EXPORT iree_status_t iree_hal_device_group_create_with_replacements(
    iree_hal_device_group_t* source_group,
    iree_hal_device_group_replacement_callback_t replacement_callback,
    iree_allocator_t host_allocator, iree_hal_device_group_t** out_group);

// Retains the given |group| for the caller.
IREE_API_EXPORT void iree_hal_device_group_retain(
    iree_hal_device_group_t* group);

// Releases the given |group| from the caller.
IREE_API_EXPORT void iree_hal_device_group_release(
    iree_hal_device_group_t* group);

// Returns the number of devices in the group.
IREE_API_EXPORT iree_host_size_t
iree_hal_device_group_device_count(const iree_hal_device_group_t* group);

// Returns the device at |index| in the group.
// The returned pointer is valid for the lifetime of the group. Callers must
// retain the device if they need it to outlive the group.
IREE_API_EXPORT iree_hal_device_t* iree_hal_device_group_device_at(
    const iree_hal_device_group_t* group, iree_host_size_t index);

// Returns a pointer to the immutable topology matrix.
// Valid for the lifetime of the group.
IREE_API_EXPORT const iree_hal_topology_t* iree_hal_device_group_topology(
    const iree_hal_device_group_t* group);

//===----------------------------------------------------------------------===//
// iree_hal_device_group_builder_t
//===----------------------------------------------------------------------===//

// Builder for constructing device groups.
//
// The builder collects devices and is consumed by finalize, which builds the
// topology matrix and creates the group. The builder is stack-allocated and
// does not retain devices (it is ephemeral). After finalize the builder is
// invalidated (zeroed) and must not be reused.
//
// Usage:
//   iree_hal_device_group_builder_t builder;
//   iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
//   iree_hal_device_group_builder_add_device(&builder, device_a);
//   iree_hal_device_group_builder_add_device(&builder, device_b);
//   iree_hal_device_group_t* group = NULL;
//   iree_hal_device_group_builder_finalize(&builder, allocator, &group);
//   // builder is now zeroed — use group.
typedef struct iree_hal_device_group_builder_t {
  // Frontier tracker retained for the builder lifetime and transferred to the
  // finalized group's topology domain.
  iree_async_frontier_tracker_t* frontier_tracker;

  // Number of devices currently added to the builder.
  iree_host_size_t count;

  // Borrowed devices to retain when the device group is finalized.
  iree_hal_device_t* devices[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
} iree_hal_device_group_builder_t;

// Initializes a device group builder. The builder should be stack-allocated.
// |frontier_tracker| is retained until builder deinitialization or transferred
// to the finalized device group.
IREE_API_EXPORT void iree_hal_device_group_builder_initialize(
    iree_hal_device_group_builder_t* builder,
    iree_async_frontier_tracker_t* frontier_tracker);

// Deinitializes a device group builder. Safe to call on an already-finalized
// (zeroed) builder.
IREE_API_EXPORT void iree_hal_device_group_builder_deinitialize(
    iree_hal_device_group_builder_t* builder);

// Adds a |device| to the builder. Does NOT retain the device (the builder
// is ephemeral). Insertion order determines topology index: the first device
// added is index 0.
// Returns IREE_STATUS_RESOURCE_EXHAUSTED if the builder is at max capacity.
IREE_API_EXPORT iree_status_t iree_hal_device_group_builder_add_device(
    iree_hal_device_group_builder_t* builder, iree_hal_device_t* device);

// Builds the topology, creates the device group, and invalidates the builder.
//
// This queries capabilities from all devices, computes base edges via
// iree_hal_topology_edge_from_capabilities(), calls
// iree_hal_device_refine_topology_edge() for same-driver pairs, finalizes
// the topology, and pushes topology info into each device via
// iree_hal_device_assign_topology_info().
//
// The group retains all devices. The builder is zeroed after this call
// (whether it succeeds or fails) and must not be reused.
IREE_API_EXPORT iree_status_t iree_hal_device_group_builder_finalize(
    iree_hal_device_group_builder_t* builder, iree_allocator_t host_allocator,
    iree_hal_device_group_t** out_group);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DEVICE_GROUP_H_
