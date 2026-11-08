// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_WEBGPU_WEBGPU_EXECUTABLE_H_
#define IREE_HAL_DRIVERS_WEBGPU_WEBGPU_EXECUTABLE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/webgpu/handle_table.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_webgpu_executable_t
//===----------------------------------------------------------------------===//

// Creates a WebGPU executable from a compiled binary blob.
//
// The executable binary contains WGSL shader sources and metadata for each
// entry point. At creation time, compute pipelines are created for each export
// via the bridge layer. The executable retains the pipeline handles and
// releases them on destruction.
//
// |device_handle| is the bridge handle for the GPUDevice used to create compute
// pipelines and their associated layouts.
// |max_immediate_size| is the device's granted limit in bytes, or 0 when
// immediates are unavailable.
iree_status_t iree_hal_webgpu_executable_create(
    iree_hal_webgpu_handle_t device_handle, uint32_t max_immediate_size,
    const iree_hal_executable_params_t* executable_params,
    iree_allocator_t host_allocator, iree_hal_executable_t** out_executable);

// Returns the bridge handle for the compute pipeline for |function|.
// The caller does not take ownership — the pipeline handle remains valid for
// the lifetime of the executable.
iree_hal_webgpu_handle_t iree_hal_webgpu_executable_pipeline_handle(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function);

// Returns the bridge handle for the bind group layout for |function|.
// Used by the command buffer to create bind groups for dispatch.
iree_hal_webgpu_handle_t iree_hal_webgpu_executable_bind_group_layout_handle(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function);

// Returns UNAVAILABLE when |constant_count| is nonzero and the device has no
// immediates, and OUT_OF_RANGE when the constants exceed
// |max_immediate_size| bytes.
iree_status_t iree_hal_webgpu_executable_check_immediate_size(
    iree_string_view_t function_name, uint32_t constant_count,
    uint32_t max_immediate_size);

// Returns INVALID_ARGUMENT unless |constants| holds exactly the constants
// |function| declares.
iree_status_t iree_hal_webgpu_executable_validate_constants(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_const_byte_span_t constants);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVERS_WEBGPU_WEBGPU_EXECUTABLE_H_
