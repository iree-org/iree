// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/webgpu/webgpu_executable.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

std::string StatusMessage(iree_status_t status) {
  char* buffer = nullptr;
  iree_host_size_t length = 0;
  std::string message;
  iree_allocator_t allocator = iree_allocator_system();
  if (iree_status_to_string(status, &allocator, &buffer, &length)) {
    message.assign(buffer, length);
    iree_allocator_free(allocator, buffer);
  }
  iree_status_free(status);
  return message;
}

TEST(WebGPUExecutableImmediatesTest, ConstantsWithoutImmediatesAreUnavailable) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_webgpu_executable_check_immediate_size(
                            IREE_SV("scale"), /*constant_count=*/3,
                            /*max_immediate_size=*/0));
}

TEST(WebGPUExecutableImmediatesTest, ConstantsOverLimitNameBothSizes) {
  iree_status_t status = iree_hal_webgpu_executable_check_immediate_size(
      IREE_SV("scale"), /*constant_count=*/17, /*max_immediate_size=*/64);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_OUT_OF_RANGE);
  std::string message = StatusMessage(status);
  EXPECT_NE(message.find("68"), std::string::npos) << message;
  EXPECT_NE(message.find("64"), std::string::npos) << message;
  EXPECT_NE(message.find("scale"), std::string::npos) << message;
}

TEST(WebGPUExecutableImmediatesTest, ConstantsAtLimitFit) {
  IREE_EXPECT_OK(iree_hal_webgpu_executable_check_immediate_size(
      IREE_SV("scale"), /*constant_count=*/16, /*max_immediate_size=*/64));
}

TEST(WebGPUExecutableImmediatesTest, NoConstantsNeedNoImmediates) {
  IREE_EXPECT_OK(iree_hal_webgpu_executable_check_immediate_size(
      IREE_SV("copy"), /*constant_count=*/0, /*max_immediate_size=*/0));
}

}  // namespace
