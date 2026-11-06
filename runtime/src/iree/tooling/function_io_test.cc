// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/function_io.h"

#include <fstream>
#include <map>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_device.h"
#include "iree/io/vec_stream.h"
#include "iree/modules/hal/module.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "iree/tooling/testdata/npy/npy_files.h"
#include "iree/vm/api.h"

namespace iree {
namespace {

struct FunctionIOTest : public ::testing::Test {
  virtual void SetUp() {
    host_allocator = iree_allocator_system();
    IREE_ASSERT_OK(iree_vm_instance_create(IREE_VM_TYPE_CAPACITY_DEFAULT,
                                           host_allocator, &instance));
    IREE_ASSERT_OK(iree_hal_module_register_all_types(instance));
    IREE_ASSERT_OK(iree_hal_allocator_create_heap(
        IREE_SV("test"), host_allocator, host_allocator, &device_allocator));
  }

  virtual void TearDown() {
    iree_hal_allocator_release(device_allocator);
    iree_vm_instance_release(instance);
  }

  Status ParseToVariantList(iree_string_view_t cconv,
                            std::vector<std::string> input_strings,
                            iree_vm_list_t** out_list) {
    std::vector<iree_string_view_t> input_string_views(input_strings.size());
    for (size_t i = 0; i < input_strings.size(); ++i) {
      input_string_views[i].data = input_strings[i].data();
      input_string_views[i].size = input_strings[i].size();
    }
    return iree_tooling_parse_variants(
        cconv,
        iree_string_view_list_t{input_string_views.size(),
                                input_string_views.data()},
        /*device=*/NULL, device_allocator, host_allocator, out_list);
  }

  Status PrintVariantList(iree_vm_list_t* variant_list,
                          std::string* out_string) {
    iree_io_stream_t* stream = NULL;
    IREE_RETURN_IF_ERROR(iree_io_vec_stream_create(
        IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
            IREE_IO_STREAM_MODE_SEEKABLE,
        /*block_size=*/32 * 1024, host_allocator, &stream));
    iree_status_t status = iree_tooling_print_variants(
        IREE_SV("result"), variant_list, /*max_element_count=*/1024, stream,
        host_allocator);
    if (iree_status_is_ok(status)) {
      status = iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, 0);
    }
    if (iree_status_is_ok(status)) {
      out_string->resize(iree_io_stream_length(stream));
      status = iree_io_stream_read(stream, out_string->size(),
                                   out_string->data(), NULL);
    }
    iree_io_stream_release(stream);
    return status;
  }

  iree_allocator_t host_allocator;
  iree_vm_instance_t* instance = nullptr;
  iree_hal_allocator_t* device_allocator = nullptr;
};

// Track actual payload allocations, independent of optional HAL statistics.
// Two CPU devices may access each other's memory; contents alone cannot prove
// that each parsed argument was allocated on its reflected device.
struct PayloadAllocator {
  std::map<uintptr_t, iree_host_size_t> allocations;

  iree_allocator_t allocator() { return {this, Control}; }
  bool Owns(const void* pointer) const {
    uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    auto allocation = allocations.upper_bound(address);
    if (allocation == allocations.begin()) return false;
    --allocation;
    return address - allocation->first < allocation->second;
  }

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* tracker = static_cast<PayloadAllocator*>(self);
    void* previous = command == IREE_ALLOCATOR_COMMAND_FREE ||
                             command == IREE_ALLOCATOR_COMMAND_REALLOC
                         ? *inout_ptr
                         : nullptr;
    auto system = iree_allocator_system();
    IREE_RETURN_IF_ERROR(system.ctl(system.self, command, params, inout_ptr));
    if (previous) {
      tracker->allocations.erase(reinterpret_cast<uintptr_t>(previous));
    }
    if (command != IREE_ALLOCATOR_COMMAND_FREE) {
      tracker->allocations[reinterpret_cast<uintptr_t>(*inout_ptr)] =
          static_cast<const iree_allocator_alloc_params_t*>(params)
              ->byte_length;
    }
    return iree_ok_status();
  }
};

struct PlacedFunctionIOTest : FunctionIOTest {
  void SetUp() override {
    FunctionIOTest::SetUp();
    iree_async_proactor_pool_t* pool = nullptr;
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(), host_allocator,
        &pool));
    for (int i = 0; i < 2; ++i) {
      iree_hal_allocator_t* allocator = nullptr;
      IREE_CHECK_OK(iree_hal_allocator_create_heap(
          IREE_SV("placed"), payloads[i].allocator(), payloads[i].allocator(),
          &allocator));
      iree_hal_sync_device_params_t params;
      iree_hal_sync_device_params_initialize(&params);
      auto create_params = iree_hal_device_create_params_default();
      create_params.proactor_pool = pool;
      iree_status_t status = iree_hal_sync_device_create(
          IREE_SV("local-sync"), &params, &create_params, 0, nullptr, allocator,
          host_allocator, &devices[i]);
      iree_hal_allocator_release(allocator);
      IREE_CHECK_OK(status);
    }
    iree_async_proactor_pool_release(pool);
  }

  void TearDown() override {
    for (auto* device : devices) iree_hal_device_release(device);
    FunctionIOTest::TearDown();
    for (auto& payload : payloads) EXPECT_TRUE(payload.allocations.empty());
  }

  void WriteNpy(const char* name, const testing::TempFilePath& path) {
    const auto* files = iree_numpy_npy_files_create();
    for (size_t i = 0; i < iree_numpy_npy_files_size(); ++i) {
      if (name != std::string(files[i].name)) continue;
      std::ofstream stream(path.path(), std::ios::binary);
      stream.write(reinterpret_cast<const char*>(files[i].data), files[i].size);
      ASSERT_TRUE(stream);
      return;
    }
    FAIL() << "missing NPY fixture " << name;
  }

  Status ParsePlaced(iree_string_view_t cconv,
                     std::vector<std::string> specifications,
                     iree_vm_list_t* mapping, iree_vm_list_t** out_list) {
    std::vector<iree_string_view_t> views;
    for (const auto& spec : specifications) {
      views.push_back(iree_make_string_view(spec.data(), spec.size()));
    }
    return iree_tooling_parse_variants_on_devices(
        cconv, {views.size(), views.data()}, mapping, nullptr, device_allocator,
        host_allocator, out_list);
  }

  void ExpectPayloadOwner(iree_vm_list_t* list, iree_host_size_t ordinal,
                          int owner) {
    iree_hal_buffer_view_t* view =
        iree_vm_list_get_buffer_view_assign(list, ordinal);
    ASSERT_NE(view, nullptr);
    iree_hal_buffer_t* buffer = iree_hal_buffer_view_buffer(view);
    iree_hal_buffer_mapping_t mapping = {};
    IREE_ASSERT_OK(iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ, 0,
        iree_hal_buffer_byte_length(buffer), &mapping));
    for (int i = 0; i < 2; ++i) {
      EXPECT_EQ(payloads[i].Owns(mapping.contents.data), i == owner);
    }
    IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  }

  PayloadAllocator payloads[2];
  iree_hal_device_t* devices[2] = {};
};

TEST_F(PlacedFunctionIOTest, SplatResolvesEveryArgumentAfterScalar) {
  testing::TempFilePath path("function_io_placed_splat", ".npy");
  WriteNpy("multiple.npy", path);
  vm::ref<iree_vm_list_t> mapping;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 3,
                                     host_allocator, &mapping));
  auto null = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_push_ref_retain(mapping.get(), &null));
  for (auto* device : devices) {
    auto ref = iree_hal_device_retain_ref(device);
    IREE_ASSERT_OK(iree_vm_list_push_ref_move(mapping.get(), &ref));
  }
  vm::ref<iree_vm_list_t> values;
  IREE_ASSERT_OK(ParsePlaced(IREE_SV("irrr"), {"7", "*" + path.path()},
                             mapping.get(), &values));
  ASSERT_EQ(iree_vm_list_size(values.get()), 4u);
  ExpectPayloadOwner(values.get(), 1, 0);
  ExpectPayloadOwner(values.get(), 2, 1);
  // A short mapping falls back to the explicitly supplied default allocator.
  ExpectPayloadOwner(values.get(), 3, -1);
}

TEST_F(PlacedFunctionIOTest, EmptySplatAndOrdinaryFilesKeepOrdinals) {
  testing::TempFilePath empty("function_io_empty_splat", ".npy");
  testing::TempFilePath multiple("function_io_ordinary_placed", ".npy");
  WriteNpy("empty.npy", empty);
  WriteNpy("multiple.npy", multiple);
  vm::ref<iree_vm_list_t> mapping;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 2,
                                     host_allocator, &mapping));
  for (auto* device : devices) {
    auto ref = iree_hal_device_retain_ref(device);
    IREE_ASSERT_OK(iree_vm_list_push_ref_move(mapping.get(), &ref));
  }
  vm::ref<iree_vm_list_t> values;
  IREE_ASSERT_OK(ParsePlaced(
      IREE_SV("rr"),
      {"*" + empty.path(), "@" + multiple.path(), "+" + multiple.path()},
      mapping.get(), &values));
  ASSERT_EQ(iree_vm_list_size(values.get()), 2u);
  ExpectPayloadOwner(values.get(), 0, 0);
  ExpectPayloadOwner(values.get(), 1, 1);
}

TEST_F(PlacedFunctionIOTest, SingleDeviceSplatAndInlineTensor) {
  testing::TempFilePath multiple("function_io_single_device", ".npy");
  WriteNpy("multiple.npy", multiple);
  vm::ref<iree_vm_list_t> mapping;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 4,
                                     host_allocator, &mapping));
  for (int i = 0; i < 4; ++i) {
    auto ref = iree_hal_device_retain_ref(devices[0]);
    IREE_ASSERT_OK(iree_vm_list_push_ref_move(mapping.get(), &ref));
  }
  vm::ref<iree_vm_list_t> values;
  IREE_ASSERT_OK(ParsePlaced(IREE_SV("rrrr"),
                             {"*" + multiple.path(), "2xi32=9"}, mapping.get(),
                             &values));
  ASSERT_EQ(iree_vm_list_size(values.get()), 4u);
  for (int i = 0; i < 4; ++i) ExpectPayloadOwner(values.get(), i, 0);
}

TEST_F(PlacedFunctionIOTest, NullAndNonDeviceMappingUseDefaultAllocator) {
  testing::TempFilePath multiple("function_io_mapping_fallback", ".npy");
  WriteNpy("multiple.npy", multiple);
  vm::ref<iree_vm_list_t> mapping, other;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 3,
                                     host_allocator, &mapping));
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 0,
                                     host_allocator, &other));
  auto null = iree_vm_ref_null();
  IREE_ASSERT_OK(iree_vm_list_push_ref_retain(mapping.get(), &null));
  auto non_device = iree_vm_list_retain_ref(other.get());
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(mapping.get(), &non_device));
  auto device = iree_hal_device_retain_ref(devices[0]);
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(mapping.get(), &device));
  vm::ref<iree_vm_list_t> values;
  IREE_ASSERT_OK(ParsePlaced(IREE_SV("rrr"), {"*" + multiple.path()},
                             mapping.get(), &values));
  ASSERT_EQ(iree_vm_list_size(values.get()), 3u);
  ExpectPayloadOwner(values.get(), 0, -1);
  ExpectPayloadOwner(values.get(), 1, -1);
  ExpectPayloadOwner(values.get(), 2, 0);
}

TEST_F(PlacedFunctionIOTest, SplatFailureReleasesEarlierAllocations) {
  testing::TempFilePath multiple("function_io_failing_splat", ".npy");
  WriteNpy("multiple.npy", multiple);
  vm::ref<iree_vm_list_t> mapping;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 2,
                                     host_allocator, &mapping));
  auto device = iree_hal_device_retain_ref(devices[0]);
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(mapping.get(), &device));
  auto invalid_mapping = iree_vm_value_make_i32(0);
  IREE_ASSERT_OK(iree_vm_list_push_value(mapping.get(), &invalid_mapping));
  size_t original_allocations = payloads[0].allocations.size();
  vm::ref<iree_vm_list_t> values;
  // Resolving a scalar mapping as a reference fails on the second ndarray.
  // The first array's payload must be released with the partially parsed list.
  EXPECT_FALSE(ParsePlaced(IREE_SV("rrr"), {"*" + multiple.path()},
                           mapping.get(), &values)
                   .ok());
  EXPECT_FALSE(values);
  EXPECT_EQ(payloads[0].allocations.size(), original_allocations);
}

TEST_F(FunctionIOTest, ParsePrintBuffer) {
  std::string buf_string = "&2x2xi32=[42 43][44 45]";
  vm::ref<iree_vm_list_t> variant_list;
  IREE_ASSERT_OK(ParseToVariantList(
      IREE_SV("r"), std::vector<std::string>{buf_string}, &variant_list));
  std::string result;
  IREE_ASSERT_OK(PrintVariantList(variant_list.get(), &result));
  EXPECT_EQ(result,
            std::string("result[0]: hal.buffer\n") + "(no printer)" + "\n");
}

TEST_F(FunctionIOTest, ParsePrintBufferView) {
  std::string buf_string = "2x2xi32=[42 43][44 45]";
  vm::ref<iree_vm_list_t> variant_list;
  IREE_ASSERT_OK(ParseToVariantList(
      IREE_SV("r"), std::vector<std::string>{buf_string}, &variant_list));
  std::string result;
  IREE_ASSERT_OK(PrintVariantList(variant_list.get(), &result));
  EXPECT_EQ(result,
            std::string("result[0]: hal.buffer_view\n") + buf_string + "\n");
}

TEST_F(FunctionIOTest, ParsePrintScalar) {
  std::string input_string = "42";
  vm::ref<iree_vm_list_t> variant_list;
  IREE_ASSERT_OK(ParseToVariantList(
      IREE_SV("i"), std::vector<std::string>{input_string}, &variant_list));
  std::string result;
  IREE_ASSERT_OK(PrintVariantList(variant_list.get(), &result));
  EXPECT_EQ(result, std::string("result[0]: i32=") + input_string + "\n");
}

TEST_F(FunctionIOTest, ParsePrintRank0BufferView) {
  std::string buf_string = "i32=42";
  vm::ref<iree_vm_list_t> variant_list;
  IREE_ASSERT_OK(ParseToVariantList(
      IREE_SV("r"), std::vector<std::string>{buf_string}, &variant_list));
  std::string result;
  IREE_ASSERT_OK(PrintVariantList(variant_list.get(), &result));
  EXPECT_EQ(result,
            std::string("result[0]: hal.buffer_view\n") + buf_string + "\n");
}

TEST_F(FunctionIOTest, ParsePrintMultipleBufferViews) {
  std::string buf_string1 = "2x2xi32=[42 43][44 45]";
  std::string buf_string2 = "2x3xf64=[1 2 3][4 5 6]";
  vm::ref<iree_vm_list_t> variant_list;
  IREE_ASSERT_OK(ParseToVariantList(
      IREE_SV("rr"), std::vector<std::string>{buf_string1, buf_string2},
      &variant_list));
  std::string result;
  IREE_ASSERT_OK(PrintVariantList(variant_list.get(), &result));
  EXPECT_EQ(result, std::string("result[0]: hal.buffer_view\n") + buf_string1 +
                        "\nresult[1]: hal.buffer_view\n" + buf_string2 + "\n");
}

TEST_F(FunctionIOTest, WriteOpaqueBufferViewUsesBackingBufferLength) {
  iree_hal_buffer_params_t buffer_params = {
      /*.usage=*/IREE_HAL_BUFFER_USAGE_DEFAULT,
      /*.access=*/IREE_HAL_MEMORY_ACCESS_ALL,
      /*.type=*/IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      /*.queue_affinity=*/0,
  };
  iree_hal_buffer_t* buffer = NULL;
  IREE_ASSERT_OK(iree_hal_allocator_allocate_buffer(
      device_allocator, buffer_params, /*allocation_size=*/1, &buffer));
  const uint8_t contents = 0x5A;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(buffer, 0, &contents, 1));

  const iree_hal_dim_t shape[] = {2};
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_ASSERT_OK(iree_hal_buffer_view_create(
      buffer, IREE_ARRAYSIZE(shape), shape, IREE_HAL_ELEMENT_TYPE_INT_8,
      IREE_HAL_ENCODING_TYPE_OPAQUE, host_allocator, &buffer_view));
  iree_hal_buffer_release(buffer);

  vm::ref<iree_vm_list_t> outputs;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                     host_allocator, &outputs));
  iree_vm_ref_t buffer_view_ref = iree_hal_buffer_view_move_ref(buffer_view);
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(outputs.get(), &buffer_view_ref));

  testing::TempFilePath path("function_io_short_opaque_buffer", ".bin");
  ASSERT_TRUE(path);
  std::string output_spec = "@" + path.path();
  iree_string_view_t spec =
      iree_make_string_view(output_spec.data(), output_spec.size());
  iree_string_view_list_t specs = {1, &spec};
  IREE_ASSERT_OK(iree_tooling_write_variants(
      outputs.get(), specs, /*max_element_count=*/1024,
      /*default_stream=*/NULL, host_allocator));
  std::ifstream output(path.path(), std::ios::binary);
  ASSERT_TRUE(output);
  EXPECT_EQ(contents, output.get());
  EXPECT_EQ(std::char_traits<char>::eof(), output.get());
}

TEST_F(FunctionIOTest, WriteDenseBufferViewUsesLogicalByteLength) {
  iree_hal_buffer_params_t buffer_params = {
      /*.usage=*/IREE_HAL_BUFFER_USAGE_DEFAULT,
      /*.access=*/IREE_HAL_MEMORY_ACCESS_ALL,
      /*.type=*/IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      /*.queue_affinity=*/0,
  };
  iree_hal_buffer_t* buffer = NULL;
  IREE_ASSERT_OK(iree_hal_allocator_allocate_buffer(
      device_allocator, buffer_params, /*allocation_size=*/8, &buffer));
  const uint8_t contents[] = {1, 2, 3, 4, 5, 6, 7, 8};
  IREE_ASSERT_OK(
      iree_hal_buffer_map_write(buffer, 0, contents, IREE_ARRAYSIZE(contents)));

  const iree_hal_dim_t shape[] = {3};
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_ASSERT_OK(iree_hal_buffer_view_create(
      buffer, IREE_ARRAYSIZE(shape), shape, IREE_HAL_ELEMENT_TYPE_INT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, host_allocator, &buffer_view));
  iree_hal_buffer_release(buffer);

  vm::ref<iree_vm_list_t> outputs;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                     host_allocator, &outputs));
  iree_vm_ref_t buffer_view_ref = iree_hal_buffer_view_move_ref(buffer_view);
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(outputs.get(), &buffer_view_ref));

  testing::TempFilePath path("function_io_padded_dense_buffer", ".bin");
  ASSERT_TRUE(path);
  std::string output_spec = "@" + path.path();
  iree_string_view_t spec =
      iree_make_string_view(output_spec.data(), output_spec.size());
  iree_string_view_list_t specs = {1, &spec};
  IREE_ASSERT_OK(iree_tooling_write_variants(
      outputs.get(), specs, /*max_element_count=*/1024,
      /*default_stream=*/NULL, host_allocator));
  std::ifstream output(path.path(), std::ios::binary);
  ASSERT_TRUE(output);
  for (iree_host_size_t i = 0; i < shape[0]; ++i) {
    EXPECT_EQ(contents[i], output.get());
  }
  EXPECT_EQ(std::char_traits<char>::eof(), output.get());
}

TEST_F(FunctionIOTest, WriteEmptyDenseBufferView) {
  iree_hal_buffer_params_t buffer_params = {
      /*.usage=*/IREE_HAL_BUFFER_USAGE_DEFAULT,
      /*.access=*/IREE_HAL_MEMORY_ACCESS_ALL,
      /*.type=*/IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      /*.queue_affinity=*/0,
  };
  iree_hal_buffer_t* buffer = NULL;
  IREE_ASSERT_OK(iree_hal_allocator_allocate_buffer(
      device_allocator, buffer_params, /*allocation_size=*/1, &buffer));

  const iree_hal_dim_t shape[] = {0};
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_ASSERT_OK(iree_hal_buffer_view_create(
      buffer, IREE_ARRAYSIZE(shape), shape, IREE_HAL_ELEMENT_TYPE_INT_8,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, host_allocator, &buffer_view));
  iree_hal_buffer_release(buffer);

  vm::ref<iree_vm_list_t> outputs;
  IREE_ASSERT_OK(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                     host_allocator, &outputs));
  iree_vm_ref_t buffer_view_ref = iree_hal_buffer_view_move_ref(buffer_view);
  IREE_ASSERT_OK(iree_vm_list_push_ref_move(outputs.get(), &buffer_view_ref));

  testing::TempFilePath path("function_io_empty_dense_buffer", ".bin");
  ASSERT_TRUE(path);
  std::string output_spec = "@" + path.path();
  iree_string_view_t spec =
      iree_make_string_view(output_spec.data(), output_spec.size());
  iree_string_view_list_t specs = {1, &spec};
  IREE_ASSERT_OK(iree_tooling_write_variants(
      outputs.get(), specs, /*max_element_count=*/1024,
      /*default_stream=*/NULL, host_allocator));
  std::ifstream output(path.path(), std::ios::binary);
  ASSERT_TRUE(output);
  EXPECT_EQ(std::char_traits<char>::eof(), output.get());
}

}  // namespace
}  // namespace iree
