# Copyright 2023 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

iree_add_all_subdirs()

iree_cc_library(
  NAME
    metal
  HDRS
    "api.h"
  SRCS
    "api.h"
    "builtin_executables.h"
    "builtin_executables.m"
    "direct_allocator.h"
    "direct_allocator.m"
    "direct_command_buffer.h"
    "direct_command_buffer.m"
    "executable.h"
    "executable.m"
    "metal_buffer.h"
    "metal_buffer.m"
    "metal_device.m"
    "metal_driver.m"
    "nop_executable_cache.h"
    "nop_executable_cache.m"
    "shared_event.h"
    "shared_event.m"
    "staging_buffer.h"
    "staging_buffer.m"
  DEPS
    iree::base
    iree::base::core_headers
    iree::base::internal
    iree::base::internal::arena
    iree::base::internal::flatcc::parsing
    iree::hal
    iree::hal::drivers::metal::builtin
    iree::hal::utils::deferred_command_buffer
    iree::hal::utils::executable_debug_info
    iree::hal::utils::executable_header
    iree::hal::utils::file_transfer
    iree::hal::utils::files
    iree::hal::utils::queue_emulation
    iree::hal::utils::queue_host_call_emulation
    iree::hal::utils::resource_set
    iree::schemas::executable_debug_info_c_fbs
    iree::schemas::metal_executable_def_c_fbs
    "-framework CoreGraphics"
    "-framework Foundation"
    "-framework Metal"
  PUBLIC
)

iree_cc_test(
  NAME
    metal_device_test
  SRCS
    "metal_device_test.cc"
  DEPS
    ::metal
    iree::async::util::proactor_pool
    iree::base
    iree::base::threading
    iree::hal
    iree::testing::gtest
    iree::testing::gtest_main
  LABELS
    "driver=metal"
)

if(IREE_HAL_DRIVER_LOCAL_SYNC)
  iree_cc_test(
    NAME
      cross_device_wait_test
    SRCS
      "cross_device_wait_test.cc"
    DEPS
      ::metal
      iree::async::util::proactor_pool
      iree::base
      iree::hal
      iree::hal::drivers::local_sync::sync_driver
      iree::testing::gtest
      iree::testing::gtest_main
    LABELS
      "driver=metal"
      "driver=local-sync"
  )
endif()
