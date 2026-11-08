// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_VULKAN_BARRIER_MASKS_H_
#define IREE_HAL_DRIVERS_VULKAN_BARRIER_MASKS_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/vulkan/util/libvulkan.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Returns the memory barrier for a HAL execution barrier from
// |source_stage_mask| to |target_stage_mask|. HAL transfers include IREE's
// compute-based fill and update builtins, so a transfer stage covers compute
// shaders too. |has_memory_visibility| requests availability and visibility of
// all memory accesses; without it the barrier orders execution only.
VkMemoryBarrier2 iree_hal_vulkan_memory_barrier_from_hal(
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask, bool has_memory_visibility);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVERS_VULKAN_BARRIER_MASKS_H_
