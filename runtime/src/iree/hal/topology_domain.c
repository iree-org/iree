// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/async/frontier_tracker.h"
#include "iree/base/internal/atomics.h"
#include "iree/hal/topology_domain_internal.h"

struct iree_hal_topology_domain_t {
  iree_atomic_ref_count_t ref_count;
  iree_allocator_t host_allocator;
  iree_async_frontier_tracker_t* frontier_tracker;
  iree_hal_topology_t topology;
};

IREE_API_EXPORT iree_status_t iree_hal_topology_domain_create(
    const iree_hal_topology_t* topology,
    iree_async_frontier_tracker_t* frontier_tracker,
    iree_allocator_t host_allocator, iree_hal_topology_domain_t** out_domain) {
  IREE_ASSERT_ARGUMENT(topology);
  IREE_ASSERT_ARGUMENT(frontier_tracker);
  IREE_ASSERT_ARGUMENT(out_domain);
  *out_domain = NULL;
  iree_hal_topology_domain_t* domain = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*domain), (void**)&domain));
  iree_atomic_ref_count_init(&domain->ref_count);
  domain->host_allocator = host_allocator;
  domain->frontier_tracker = frontier_tracker;
  iree_async_frontier_tracker_retain(frontier_tracker);
  domain->topology = *topology;
  *out_domain = domain;
  return iree_ok_status();
}

IREE_API_EXPORT void iree_hal_topology_domain_retain(
    iree_hal_topology_domain_t* domain) {
  if (domain) {
    iree_atomic_ref_count_inc(&domain->ref_count);
  }
}

IREE_API_EXPORT void iree_hal_topology_domain_release(
    iree_hal_topology_domain_t* domain) {
  if (domain && iree_atomic_ref_count_dec(&domain->ref_count) == 1) {
    iree_async_frontier_tracker_release(domain->frontier_tracker);
    iree_allocator_free(domain->host_allocator, domain);
  }
}

IREE_API_EXPORT const iree_hal_topology_t* iree_hal_topology_domain_topology(
    const iree_hal_topology_domain_t* domain) {
  IREE_ASSERT_ARGUMENT(domain);
  return &domain->topology;
}

IREE_API_EXPORT iree_async_frontier_tracker_t*
iree_hal_topology_domain_frontier_tracker(
    const iree_hal_topology_domain_t* domain) {
  IREE_ASSERT_ARGUMENT(domain);
  return domain->frontier_tracker;
}
