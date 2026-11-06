// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Topology domain management, private to the HAL implementation. Backends hold
// a domain only through iree_hal_device_topology_info_retain/release.

#ifndef IREE_HAL_TOPOLOGY_DOMAIN_INTERNAL_H_
#define IREE_HAL_TOPOLOGY_DOMAIN_INTERNAL_H_

#include "iree/base/api.h"
#include "iree/hal/topology.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_async_frontier_tracker_t iree_async_frontier_tracker_t;

// The immutable topology of a set of devices and the frontier tracker their
// queues publish to.
//
// A device group retains its domain, and so does every device assigned to it,
// until the device is torn down. Devices therefore keep their topology valid
// after the group that built it is released. The domain references no device.
//
// Thread safety: immutable after creation; may be queried from any thread.
typedef struct iree_hal_topology_domain_t iree_hal_topology_domain_t;

// Creates a domain holding a copy of |topology| and a reference to
// |frontier_tracker|.
iree_status_t iree_hal_topology_domain_create(
    const iree_hal_topology_t* topology,
    iree_async_frontier_tracker_t* frontier_tracker,
    iree_allocator_t host_allocator, iree_hal_topology_domain_t** out_domain);

// Retains the given |domain| for the caller. NULL is a no-op.
void iree_hal_topology_domain_retain(iree_hal_topology_domain_t* domain);

// Releases the given |domain| from the caller. NULL is a no-op.
void iree_hal_topology_domain_release(iree_hal_topology_domain_t* domain);

// Returns the topology matrix, valid for the lifetime of |domain|.
const iree_hal_topology_t* iree_hal_topology_domain_topology(
    const iree_hal_topology_domain_t* domain);

// Returns the frontier tracker, valid for the lifetime of |domain|.
iree_async_frontier_tracker_t* iree_hal_topology_domain_frontier_tracker(
    const iree_hal_topology_domain_t* domain);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_TOPOLOGY_DOMAIN_INTERNAL_H_
