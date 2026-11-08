// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests buffer ring validation and how registration failures are reported.
// The binary links with --wrap=syscall so the kernel's answer to
// IORING_REGISTER_PBUF_RING can be chosen per test.

#include "iree/async/platform/io_uring/buffer_ring.h"

#include <errno.h>

#include <cstdint>
#include <vector>

#include "iree/async/platform/io_uring/defs.h"
#include "iree/base/internal/memory.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Errno the shim returns for IORING_REGISTER_PBUF_RING; 0 passes the call on.
int g_pbuf_ring_errno = 0;
int g_pbuf_ring_calls = 0;
iree_io_uring_buf_reg_t g_pbuf_ring_reg = {};

}  // namespace

// --wrap=syscall rewrites only references resolved in a static link, and the
// fixed-arity wrapper matches the x86-64 and AArch64 Linux calling conventions.
extern "C" long __real_syscall(long number, long a1, long a2, long a3, long a4,
                               long a5, long a6);

extern "C" long __wrap_syscall(long number, long a1, long a2, long a3, long a4,
                               long a5, long a6) {
  if (number == IREE_IO_URING_SYSCALL_REGISTER &&
      a2 == IREE_IORING_REGISTER_PBUF_RING && g_pbuf_ring_errno != 0) {
    ++g_pbuf_ring_calls;
    g_pbuf_ring_reg = *reinterpret_cast<const iree_io_uring_buf_reg_t*>(a3);
    errno = g_pbuf_ring_errno;
    return -1;
  }
  return __real_syscall(number, a1, a2, a3, a4, a5, a6);
}

namespace {

class BufferRingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_pbuf_ring_errno = 0;
    g_pbuf_ring_calls = 0;
    g_pbuf_ring_reg = {};
    slab_.resize(1024 * 16);
  }
  void TearDown() override { g_pbuf_ring_errno = 0; }

  iree_io_uring_buffer_ring_options_t Options(iree_host_size_t count) {
    iree_io_uring_buffer_ring_options_t options =
        iree_io_uring_buffer_ring_options_default();
    options.buffer_base = slab_.data();
    options.buffer_size = 1024;
    options.buffer_count = count;
    options.group_id = 3;
    options.hint_transparent_huge_pages = false;
    return options;
  }

  std::vector<uint8_t> slab_;
};

TEST_F(BufferRingTest, RejectsNonPowerOfTwoCount) {
  g_pbuf_ring_errno = EINVAL;
  iree_io_uring_buffer_ring_t* ring = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_io_uring_buffer_ring_allocate(
          /*ring_fd=*/-1, Options(12), iree_allocator_system(), &ring));
  EXPECT_EQ(ring, nullptr);
  EXPECT_EQ(g_pbuf_ring_calls, 0);
}

TEST_F(BufferRingTest, RejectsSubpageAlignment) {
  g_pbuf_ring_errno = EINVAL;
  iree_io_uring_buffer_ring_options_t options = Options(16);
  options.page_alignment = 64;
  iree_io_uring_buffer_ring_t* ring = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_io_uring_buffer_ring_allocate(
          /*ring_fd=*/-1, options, iree_allocator_system(), &ring));
  EXPECT_EQ(ring, nullptr);
  EXPECT_EQ(g_pbuf_ring_calls, 0);
}

TEST_F(BufferRingTest, RegistrationRejectedIsUnavailable) {
  g_pbuf_ring_errno = EINVAL;
  iree_io_uring_buffer_ring_t* ring = nullptr;
  iree_status_t status = iree_io_uring_buffer_ring_allocate(
      /*ring_fd=*/-1, Options(16), iree_allocator_system(), &ring);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_UNAVAILABLE);
  iree::Status owned(std::move(status));
  EXPECT_NE(owned.ToString().find("IORING_REGISTER_PBUF_RING"),
            std::string::npos);
  EXPECT_EQ(ring, nullptr);
  ASSERT_EQ(g_pbuf_ring_calls, 1);
  const iree_host_size_t page_size = iree_memory_query_info().normal_page_size;
  EXPECT_EQ(g_pbuf_ring_reg.ring_addr % page_size, 0u);
  EXPECT_EQ(g_pbuf_ring_reg.ring_entries, 16u);
  EXPECT_EQ(g_pbuf_ring_reg.bgid, 3u);
  EXPECT_EQ(g_pbuf_ring_reg.pad, 0u);
  EXPECT_EQ(g_pbuf_ring_reg.resv[0] | g_pbuf_ring_reg.resv[1] |
                g_pbuf_ring_reg.resv[2],
            0u);
}

TEST_F(BufferRingTest, OtherRegistrationErrorsKeepTheirErrno) {
  g_pbuf_ring_errno = EFAULT;
  iree_io_uring_buffer_ring_t* ring = nullptr;
  iree_status_t status = iree_io_uring_buffer_ring_allocate(
      /*ring_fd=*/-1, Options(16), iree_allocator_system(), &ring);
  EXPECT_EQ(iree_status_code(status), iree_status_code_from_errno(EFAULT));
  EXPECT_NE(iree_status_code(status), IREE_STATUS_UNAVAILABLE);
  iree_status_free(status);
  EXPECT_EQ(ring, nullptr);
  EXPECT_EQ(g_pbuf_ring_calls, 1);
}

}  // namespace
