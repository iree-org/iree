// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/vm/buffer.h"

#include <cstddef>
#include <cstring>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/instance.h"
#include "iree/vm/module.h"

namespace {

static iree_vm_instance_t* instance = NULL;
struct VMBufferTest : public ::testing::Test {
  static void SetUpTestSuite() {
    IREE_CHECK_OK(iree_vm_instance_create(IREE_VM_TYPE_CAPACITY_DEFAULT,
                                          iree_allocator_system(), &instance));
  }
  static void TearDownTestSuite() { iree_vm_instance_release(instance); }
};

// Tests that the data allocator is correctly called when using stack
// initialization of a buffer.
TEST_F(VMBufferTest, Initialize) {
  bool did_free = false;
  iree_allocator_t test_allocator = {
      /*.self=*/&did_free,
      /*.ctl=*/
      +[](void* self, iree_allocator_command_t command, const void* params,
          void** inout_ptr) {
        if (command == IREE_ALLOCATOR_COMMAND_FREE) {
          *(bool*)self = true;
        }
        return iree_ok_status();
      },
  };

  uint32_t data[] = {0, 1, 2, 3};
  iree_vm_buffer_t buffer;
  iree_vm_buffer_initialize(
      IREE_VM_BUFFER_ACCESS_MUTABLE | IREE_VM_BUFFER_ACCESS_ORIGIN_HOST,
      iree_make_byte_span(data, sizeof(data)), test_allocator, &buffer);

  ASSERT_FALSE(did_free);
  iree_vm_buffer_deinitialize(&buffer);
  ASSERT_TRUE(did_free);
}

// Buffers initialized in-place may use their allocator as a destruction
// callback for wrapping storage and must not take the aligned free path.
TEST_F(VMBufferTest, InitializedBufferDestroyNotifiesAllocator) {
  void* freed_ptr = nullptr;
  iree_allocator_t test_allocator = {
      /*.self=*/&freed_ptr,
      /*.ctl=*/
      +[](void* self, iree_allocator_command_t command, const void* params,
          void** inout_ptr) {
        if (command == IREE_ALLOCATOR_COMMAND_FREE) {
          *(void**)self = *inout_ptr;
        }
        return iree_ok_status();
      },
  };

  uint32_t data[] = {0, 1, 2, 3};
  // Mimic the inline HAL wrapper. The zeroed prefix makes an incorrect
  // iree_allocator_free_aligned call read a null base pointer and skip the
  // free.
  struct {
    void* prefix[2];
    iree_vm_buffer_t buffer;
  } storage;
  memset(&storage, 0, sizeof(storage));
  iree_vm_buffer_initialize(
      IREE_VM_BUFFER_ACCESS_MUTABLE | IREE_VM_BUFFER_ACCESS_ORIGIN_HOST,
      iree_make_byte_span(data, sizeof(data)), test_allocator, &storage.buffer);

  ASSERT_EQ(freed_ptr, nullptr);
  iree_vm_buffer_release(&storage.buffer);
  // The destroy path passes the non-NULL buffer handle so wrapper allocators
  // are notified even when the buffer data is empty.
  ASSERT_EQ(freed_ptr, &storage.buffer);
}

// Wraps |data| in a mutable host buffer.
template <size_t N>
static iree_vm_buffer_t WrapData(uint32_t (&data)[N]) {
  iree_vm_buffer_t buffer;
  iree_vm_buffer_initialize(
      IREE_VM_BUFFER_ACCESS_MUTABLE | IREE_VM_BUFFER_ACCESS_ORIGIN_HOST,
      iree_make_byte_span(data, sizeof(data)), iree_allocator_null(), &buffer);
  return buffer;
}

static iree_status_t CheckRO(const iree_vm_buffer_t* buffer,
                             iree_host_size_t element_offset,
                             iree_host_size_t element_length) {
  const uint32_t* ptr = NULL;
  iree_vm_buffer_check_ro(buffer, element_offset, element_length, uint32_t,
                          ptr);
  EXPECT_EQ(ptr, (const uint32_t*)buffer->data.data + element_offset);
  return iree_ok_status();
}

static iree_status_t CheckRW(const iree_vm_buffer_t* buffer,
                             iree_host_size_t element_offset,
                             iree_host_size_t element_length) {
  uint32_t* ptr = NULL;
  iree_vm_buffer_check_rw(buffer, element_offset, element_length, uint32_t,
                          ptr);
  EXPECT_EQ(ptr, (uint32_t*)buffer->data.data + element_offset);
  return iree_ok_status();
}

TEST_F(VMBufferTest, CreateLengthWrapsAround) {
  iree_vm_buffer_t* buffer = NULL;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_vm_buffer_create(IREE_VM_BUFFER_ACCESS_MUTABLE, IREE_HOST_SIZE_MAX,
                            /*alignment=*/1, iree_allocator_system(), &buffer));
}

TEST_F(VMBufferTest, MapBounds) {
  uint32_t data[] = {0, 1, 2, 3};
  iree_vm_buffer_t buffer = WrapData(data);
  iree_const_byte_span_t span = iree_const_byte_span_empty();

  IREE_EXPECT_OK(iree_vm_buffer_map_ro(&buffer, 0, 16, 1, &span));
  IREE_EXPECT_OK(iree_vm_buffer_map_ro(&buffer, 15, 1, 1, &span));
  EXPECT_EQ(span.data, buffer.data.data + 15);
  EXPECT_EQ(span.data_length, 1);
  IREE_EXPECT_OK(iree_vm_buffer_map_ro(&buffer, 16, 0, 1, &span));
  EXPECT_EQ(span.data_length, 0);
  // Unaligned ranges are rounded toward zero before the check.
  IREE_EXPECT_OK(iree_vm_buffer_map_ro(&buffer, 9, 11, 8, &span));
  EXPECT_EQ(span.data, buffer.data.data + 8);
  EXPECT_EQ(span.data_length, 8);

  const struct {
    iree_host_size_t offset;
    iree_host_size_t length;
    iree_host_size_t alignment;
  } out_of_range[] = {
      {17, 0, 1},
      {16, 1, 1},
      {0, 17, 1},
      {1, IREE_HOST_SIZE_MAX, 1},
      {IREE_HOST_SIZE_MAX, 1, 1},
      {IREE_HOST_SIZE_MAX, IREE_HOST_SIZE_MAX, 1},
      {8, IREE_HOST_SIZE_MAX, 8},
  };
  for (const auto& range : out_of_range) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        iree_vm_buffer_map_ro(&buffer, range.offset, range.length,
                              range.alignment, &span));
  }
}

TEST_F(VMBufferTest, ByteRangeWrapsAround) {
  uint32_t data[] = {0, 1, 2, 3};
  iree_vm_buffer_t buffer = WrapData(data);
  const iree_host_size_t offset = IREE_HOST_SIZE_MAX;

  iree_vm_buffer_t* clone = NULL;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_MUTABLE, &buffer, offset, 1,
                           /*alignment=*/1, iree_allocator_system(), &clone));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_vm_buffer_copy_bytes(&buffer, offset, &buffer, 0, 1));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_vm_buffer_copy_bytes(&buffer, 0, &buffer, offset, 1));
  bool is_equal = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_vm_buffer_compare_bytes(&buffer, 0, &buffer, offset, 1, &is_equal));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_vm_buffer_fill_bytes(&buffer, offset, 1, 0xFF));
  int64_t hash = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_vm_buffer_hash(&buffer, offset, 1, &hash));
}

TEST_F(VMBufferTest, ElementRangeBounds) {
  uint32_t data[] = {0, 1, 2, 3};
  iree_vm_buffer_t buffer = WrapData(data);
  uint32_t value = 0;

  IREE_EXPECT_OK(CheckRO(&buffer, 3, 1));
  IREE_EXPECT_OK(CheckRW(&buffer, 3, 1));
  IREE_EXPECT_OK(CheckRO(&buffer, 4, 0));
  IREE_EXPECT_OK(CheckRW(&buffer, 4, 0));
  IREE_EXPECT_OK(iree_vm_buffer_read_elements(&buffer, 3, &value, 1, 4));
  EXPECT_EQ(value, 3);
  IREE_EXPECT_OK(iree_vm_buffer_write_elements(&value, &buffer, 2, 1, 4));
  EXPECT_EQ(data[2], 3);
  IREE_EXPECT_OK(iree_vm_buffer_fill_elements(&buffer, 4, 0, 4, &value));

  // The smallest element count whose size in bytes wraps around to zero.
  const iree_host_size_t wrap_count = IREE_HOST_SIZE_MAX / 4 + 1;
  const struct {
    iree_host_size_t offset;
    iree_host_size_t length;
  } out_of_range[] = {
      {4, 1},
      {5, 0},
      {wrap_count, 1},
      {0, wrap_count},
      {wrap_count - 1, 1},
      {IREE_HOST_SIZE_MAX, 1},
      {1, IREE_HOST_SIZE_MAX},
  };
  for (const auto& range : out_of_range) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          CheckRO(&buffer, range.offset, range.length));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          CheckRW(&buffer, range.offset, range.length));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          iree_vm_buffer_fill_elements(
                              &buffer, range.offset, range.length, 4, &value));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          iree_vm_buffer_read_elements(
                              &buffer, range.offset, &value, range.length, 4));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          iree_vm_buffer_write_elements(
                              &value, &buffer, range.offset, range.length, 4));
  }
}

typedef struct test_module_t {
  // VM module interface used for retain/release testing.
  iree_vm_module_t interface;
  // Number of times the module destroy callback ran.
  int destroy_count;
} test_module_t;

static void test_module_destroy(void* self) {
  test_module_t* module = (test_module_t*)self;
  ++module->destroy_count;
}

static void test_module_initialize(test_module_t* out_module) {
  memset(out_module, 0, sizeof(*out_module));
  IREE_CHECK_OK(iree_vm_module_initialize(&out_module->interface, out_module));
  out_module->interface.destroy = test_module_destroy;
}

TEST_F(VMBufferTest, ModuleStorageBufferRetainsStorageModule) {
  test_module_t module;
  test_module_initialize(&module);

  uint8_t data[] = {0, 1, 2, 3};
  iree_vm_buffer_t buffer;
  iree_vm_buffer_initialize_module_storage(
      iree_make_byte_span(data, sizeof(data)), &module.interface, &buffer);

  iree_vm_ref_t ref0 = iree_vm_buffer_retain_ref(&buffer);
  iree_vm_ref_t ref1 = iree_vm_buffer_retain_ref(&buffer);

  iree_vm_module_release(&module.interface);
  EXPECT_EQ(0, module.destroy_count);

  iree_vm_ref_release(&ref0);
  EXPECT_EQ(0, module.destroy_count);

  iree_vm_ref_release(&ref1);
  EXPECT_EQ(1, module.destroy_count);

  iree_vm_buffer_deinitialize(&buffer);
}

}  // namespace
