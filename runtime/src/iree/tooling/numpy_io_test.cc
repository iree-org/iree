// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/numpy_io.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/numa.h"
#include "iree/io/memory_stream.h"
#include "iree/io/vec_stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tooling/device_util.h"
#include "iree/tooling/testdata/npy/npy_files.h"

namespace iree {
namespace {

using iree::testing::status::IsOk;
using iree::testing::status::StatusIs;
using ::testing::ElementsAreArray;

using StreamPtr =
    std::unique_ptr<iree_io_stream_t, void (*)(iree_io_stream_t*)>;

class NumpyIOTest : public ::testing::Test {
 protected:
  virtual void SetUp() {
    iree_async_proactor_pool_t* proactor_pool = nullptr;
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), iree_allocator_system(),
        &proactor_pool));
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool;
    iree_status_t status = iree_hal_create_device(
        iree_hal_available_driver_registry(), IREE_SV("local-sync"),
        &create_params, iree_allocator_system(), &device_);
    iree_async_proactor_pool_release(proactor_pool);
    if (iree_status_is_not_found(status)) {
      fprintf(stderr, "Skipping test as 'local-sync' driver was not found:\n");
      iree_status_fprint(stderr, status);
      iree_status_free(status);
      GTEST_SKIP();
    }
    device_allocator_ = iree_hal_device_allocator(device_);
  }

  virtual void TearDown() { iree_hal_device_release(device_); }

  StreamPtr OpenInputFile(const char* name) {
    const struct iree_file_toc_t* file_toc = iree_numpy_npy_files_create();
    for (size_t i = 0; i < iree_numpy_npy_files_size(); ++i) {
      if (strcmp(file_toc[i].name, name) != 0) continue;
      iree_io_stream_t* stream = NULL;
      IREE_CHECK_OK(iree_io_memory_stream_wrap(
          IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_SEEKABLE,
          iree_make_byte_span((void*)file_toc[i].data, file_toc[i].size),
          iree_io_stream_release_callback_null(), iree_allocator_system(),
          &stream));
      return StreamPtr(stream, iree_io_stream_release);
    }
    return StreamPtr{nullptr, iree_io_stream_release};
  }

  StreamPtr OpenOutputFile(const char* name) {
    iree_io_stream_t* stream = NULL;
    IREE_CHECK_OK(iree_io_vec_stream_create(
        IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
            IREE_IO_STREAM_MODE_SEEKABLE,
        // /*block_size=*/32 * 1024,
        /*block_size=*/64, iree_allocator_system(), &stream));
    return StreamPtr(stream, iree_io_stream_release);
  }

  iree_hal_device_t* device_ = nullptr;
  iree_hal_allocator_t* device_allocator_ = nullptr;
};

template <typename T>
static void AssertBufferViewContents(iree_hal_buffer_view_t* buffer_view,
                                     std::vector<iree_hal_dim_t> shape,
                                     iree_hal_element_type_t element_type,
                                     iree_hal_encoding_type_t encoding_type,
                                     std::vector<T> expected_contents) {
  ASSERT_EQ(iree_hal_buffer_view_shape_rank(buffer_view), shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    ASSERT_EQ(iree_hal_buffer_view_shape_dim(buffer_view, i), shape[i]);
  }
  ASSERT_EQ(iree_hal_buffer_view_element_type(buffer_view), element_type);
  ASSERT_EQ(iree_hal_buffer_view_encoding_type(buffer_view), encoding_type);

  iree_hal_buffer_t* buffer = iree_hal_buffer_view_buffer(buffer_view);
  ASSERT_EQ(iree_hal_buffer_byte_length(buffer),
            expected_contents.size() * sizeof(T));

  std::vector<T> actual_contents;
  actual_contents.resize(expected_contents.size());
  IREE_ASSERT_OK(iree_hal_buffer_map_read(buffer, 0, actual_contents.data(),
                                          actual_contents.size() * sizeof(T)));

  ASSERT_THAT(actual_contents, ElementsAreArray(expected_contents));
}

template <typename T>
static void LoadArrayAndAssertContents(iree_io_stream_t* stream,
                                       iree_hal_device_t* device,
                                       iree_hal_allocator_t* device_allocator,
                                       std::vector<iree_hal_dim_t> shape,
                                       iree_hal_element_type_t element_type,
                                       iree_hal_encoding_type_t encoding_type,
                                       std::vector<T> contents) {
  iree_hal_buffer_params_t buffer_params = {};
  buffer_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  buffer_params.access = IREE_HAL_MEMORY_ACCESS_READ;
  buffer_params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_ASSERT_OK(iree_numpy_npy_load_ndarray(
      stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, buffer_params, device,
      device_allocator, &buffer_view));
  AssertBufferViewContents<T>(buffer_view, shape, element_type, encoding_type,
                              contents);
  iree_hal_buffer_view_release(buffer_view);
}

// Tests that an empty file returns EOF.
TEST_F(NumpyIOTest, LoadEmptyFile) {
  auto stream = OpenInputFile("empty.npy");

  // Should start at EOF - the file is empty.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));

  // Try (and fail) to parse something from the empty file.
  iree_hal_buffer_params_t buffer_params = {};
  buffer_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  buffer_params.access = IREE_HAL_MEMORY_ACCESS_READ;
  buffer_params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
  iree_hal_buffer_view_t* buffer_view = NULL;
  EXPECT_THAT(Status(iree_numpy_npy_load_ndarray(
                  stream.get(), IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT,
                  buffer_params, device_, device_allocator_, &buffer_view)),
              StatusIs(StatusCode::kOutOfRange));

  // Should still be at EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading a single array from a file.
TEST_F(NumpyIOTest, LoadSingleArray) {
  auto stream = OpenInputFile("single.npy");

  // np.array([1.1, 2.2, 3.3], dtype=np.float32)
  LoadArrayAndAssertContents<float>(stream.get(), device_, device_allocator_,
                                    {3}, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                                    IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                    {1.1f, 2.2f, 3.3f});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading multiple arrays from a concatenated file.
TEST_F(NumpyIOTest, LoadMultipleArrays) {
  auto stream = OpenInputFile("multiple.npy");

  // np.array([1.1, 2.2, 3.3], dtype=np.float32)
  LoadArrayAndAssertContents<float>(stream.get(), device_, device_allocator_,
                                    {3}, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                                    IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                    {1.1f, 2.2f, 3.3f});

  // np.array([[0, 1], [2, 3]], dtype=np.int32)
  LoadArrayAndAssertContents<int32_t>(stream.get(), device_, device_allocator_,
                                      {2, 2}, IREE_HAL_ELEMENT_TYPE_SINT_32,
                                      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                      {0, 1, 2, 3});

  // np.array(42, dtype=np.int32)
  LoadArrayAndAssertContents<int32_t>(stream.get(), device_, device_allocator_,
                                      {}, IREE_HAL_ELEMENT_TYPE_SINT_32,
                                      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                      {42});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading arrays with various shapes.
TEST_F(NumpyIOTest, ArrayShapes) {
  auto stream = OpenInputFile("array_shapes.npy");

  // np.array(1, dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {1});

  // np.array([], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(
      stream.get(), device_, device_allocator_, {0},
      IREE_HAL_ELEMENT_TYPE_SINT_8, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {});

  // np.array([1], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {1});

  // np.array([[1], [2]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {2, 1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {1, 2});

  // np.array([[0], [1], [2], [3], [4], [5], [6], [7]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {8, 1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {0, 1, 2, 3, 4, 5, 6, 7});

  // np.array([[1, 2], [3, 4]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {2, 2}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {1, 2, 3, 4});

  // np.array([[[1], [2]], [[3], [4]]], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {2, 2, 1}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {1, 2, 3, 4});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

// Tests loading arrays with various element types.
TEST_F(NumpyIOTest, ArrayTypes) {
  auto stream = OpenInputFile("array_types.npy");

  // np.array([True, False], dtype=np.bool_)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {2}, IREE_HAL_ELEMENT_TYPE_BOOL_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {1, 0});

  // np.array([-1, 1], dtype=np.int8)
  LoadArrayAndAssertContents<int8_t>(stream.get(), device_, device_allocator_,
                                     {2}, IREE_HAL_ELEMENT_TYPE_SINT_8,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {-1, 1});

  // np.array([-20000, 20000], dtype=np.int16)
  LoadArrayAndAssertContents<int16_t>(stream.get(), device_, device_allocator_,
                                      {2}, IREE_HAL_ELEMENT_TYPE_SINT_16,
                                      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                      {-20000, 20000});

  // np.array([-2000000, 2000000], dtype=np.int32)
  LoadArrayAndAssertContents<int32_t>(stream.get(), device_, device_allocator_,
                                      {2}, IREE_HAL_ELEMENT_TYPE_SINT_32,
                                      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                      {-2000000, 2000000});

  // np.array([-20000000000, 20000000000], dtype=np.int64)
  LoadArrayAndAssertContents<int64_t>(stream.get(), device_, device_allocator_,
                                      {2}, IREE_HAL_ELEMENT_TYPE_SINT_64,
                                      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                      {-20000000000, 20000000000});

  // np.array([1, 255], dtype=np.uint8)
  LoadArrayAndAssertContents<uint8_t>(stream.get(), device_, device_allocator_,
                                      {2}, IREE_HAL_ELEMENT_TYPE_UINT_8,
                                      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                      {1, 255});

  // np.array([1, 65535], dtype=np.uint16)
  LoadArrayAndAssertContents<uint16_t>(stream.get(), device_, device_allocator_,
                                       {2}, IREE_HAL_ELEMENT_TYPE_UINT_16,
                                       IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                       {1, 65535});

  // np.array([1, 4294967295], dtype=np.uint32)
  LoadArrayAndAssertContents<uint32_t>(stream.get(), device_, device_allocator_,
                                       {2}, IREE_HAL_ELEMENT_TYPE_UINT_32,
                                       IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                       {1, 4294967295u});

  // np.array([1, 18446744073709551615], dtype=np.uint64)
  LoadArrayAndAssertContents<uint64_t>(stream.get(), device_, device_allocator_,
                                       {2}, IREE_HAL_ELEMENT_TYPE_UINT_64,
                                       IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                       {1, 18446744073709551615ull});

  // np.array([-1.1, 1.1], dtype=np.float16)
  LoadArrayAndAssertContents<uint16_t>(stream.get(), device_, device_allocator_,
                                       {2}, IREE_HAL_ELEMENT_TYPE_FLOAT_16,
                                       IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                       {0xBC66, 0x3C66});

  // np.array([-1.1, 1.1], dtype=np.float32)
  LoadArrayAndAssertContents<float>(stream.get(), device_, device_allocator_,
                                    {2}, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                                    IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                    {-1.1f, 1.1f});

  // np.array([-1.1, 1.1], dtype=np.float64)
  LoadArrayAndAssertContents<double>(stream.get(), device_, device_allocator_,
                                     {2}, IREE_HAL_ELEMENT_TYPE_FLOAT_64,
                                     IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                     {-1.1, 1.1});

  // np.array([1 + 5j, 2 + 6j], dtype=np.complex64)
  LoadArrayAndAssertContents<float>(stream.get(), device_, device_allocator_,
                                    {2}, IREE_HAL_ELEMENT_TYPE_COMPLEX_FLOAT_64,
                                    IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
                                    {1.0f, 5.0f, 2.0f, 6.0f});

  // np.array([-1.1, 1.1], dtype=np.float64)
  LoadArrayAndAssertContents<double>(
      stream.get(), device_, device_allocator_, {2},
      IREE_HAL_ELEMENT_TYPE_COMPLEX_FLOAT_128,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, {1.0, 5.0, 2.0, 6.0});

  // Should have hit EOF.
  ASSERT_TRUE(iree_io_stream_is_eos(stream.get()));
}

static void RoundTripArrays(iree_io_stream_t* source_stream,
                            iree_io_stream_t* target_stream,
                            iree_hal_device_t* device,
                            iree_hal_allocator_t* device_allocator) {
  while (!iree_io_stream_is_eos(source_stream)) {
    iree_hal_buffer_params_t buffer_params = {};
    buffer_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
    buffer_params.access = IREE_HAL_MEMORY_ACCESS_READ;
    buffer_params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
    iree_hal_buffer_view_t* buffer_view = NULL;
    IREE_ASSERT_OK(iree_numpy_npy_load_ndarray(
        source_stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, buffer_params,
        device, device_allocator, &buffer_view));
    IREE_ASSERT_OK(iree_numpy_npy_save_ndarray(
        target_stream, IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT, buffer_view,
        iree_hal_allocator_host_allocator(device_allocator)));
    iree_hal_buffer_view_release(buffer_view);
  }
}

static void CompareStreams(iree_io_stream_t* source_stream,
                           iree_io_stream_t* target_stream) {
  iree_io_stream_pos_t source_size = iree_io_stream_length(source_stream);
  iree_io_stream_pos_t target_size = iree_io_stream_length(target_stream);
  ASSERT_EQ(source_size, target_size) << "streams should have the same length";

  IREE_ASSERT_OK(
      iree_io_stream_seek(source_stream, IREE_IO_STREAM_SEEK_SET, 0));
  IREE_ASSERT_OK(
      iree_io_stream_seek(target_stream, IREE_IO_STREAM_SEEK_SET, 0));

  std::vector<uint8_t> source_data;
  source_data.resize(source_size);
  std::vector<uint8_t> target_data;
  target_data.resize(target_size);
  IREE_ASSERT_OK(iree_io_stream_read(source_stream, source_data.size(),
                                     source_data.data(), NULL));
  IREE_ASSERT_OK(iree_io_stream_read(target_stream, target_data.size(),
                                     target_data.data(), NULL));
  ASSERT_THAT(target_data, ElementsAreArray(source_data));

  ASSERT_EQ(iree_io_stream_is_eos(source_stream),
            iree_io_stream_is_eos(target_stream))
      << "streams should have the same length";
}

// Tests round-tripping a single array.
TEST_F(NumpyIOTest, RoundTripSingleArray) {
  auto source_stream = OpenInputFile("single.npy");
  auto target_stream = OpenOutputFile("single_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), device_,
                  device_allocator_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Tests round-tripping multiple array.
TEST_F(NumpyIOTest, RoundTripMultipleArrays) {
  auto source_stream = OpenInputFile("multiple.npy");
  auto target_stream = OpenOutputFile("multiple_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), device_,
                  device_allocator_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Tests round-tripping arrays with various shapes.
TEST_F(NumpyIOTest, RoundTripArrayShapes) {
  auto source_stream = OpenInputFile("array_shapes.npy");
  auto target_stream = OpenOutputFile("array_shapes_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), device_,
                  device_allocator_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Tests round-tripping arrays with various types.
TEST_F(NumpyIOTest, RoundTripArrayTypes) {
  auto source_stream = OpenInputFile("array_types.npy");
  auto target_stream = OpenOutputFile("array_types_out.npy");
  RoundTripArrays(source_stream.get(), target_stream.get(), device_,
                  device_allocator_);
  CompareStreams(source_stream.get(), target_stream.get());
}

// Saves a rank-1 array of |element_type| holding |source_bytes| and returns
// the bytes of the resulting .npy file.
static std::vector<uint8_t> SaveRank1Array(
    iree_hal_device_t* device, iree_hal_allocator_t* device_allocator,
    iree_hal_element_type_t element_type,
    const std::vector<uint8_t>& source_bytes,
    iree_numpy_npy_save_options_t options =
        IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT) {
  const iree_hal_dim_t shape[1] = {
      (iree_hal_dim_t)(source_bytes.size() /
                       iree_hal_element_dense_byte_count(element_type))};
  iree_hal_buffer_params_t buffer_params = {};
  buffer_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  buffer_params.access = IREE_HAL_MEMORY_ACCESS_ALL;
  buffer_params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_CHECK_OK(iree_hal_buffer_view_allocate_buffer_copy(
      device, device_allocator, IREE_ARRAYSIZE(shape), shape, element_type,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, buffer_params,
      iree_make_const_byte_span(source_bytes.data(), source_bytes.size()),
      &buffer_view));
  iree_io_stream_t* stream = NULL;
  IREE_CHECK_OK(iree_io_vec_stream_create(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
          IREE_IO_STREAM_MODE_SEEKABLE,
      /*block_size=*/64, iree_allocator_system(), &stream));
  IREE_CHECK_OK(iree_numpy_npy_save_ndarray(
      stream, options, buffer_view,
      iree_hal_allocator_host_allocator(device_allocator)));
  iree_hal_buffer_view_release(buffer_view);
  // Read back the whole file.
  std::vector<uint8_t> file_bytes(iree_io_stream_length(stream));
  IREE_CHECK_OK(iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, 0));
  IREE_CHECK_OK(
      iree_io_stream_read(stream, file_bytes.size(), file_bytes.data(), NULL));
  iree_io_stream_release(stream);
  return file_bytes;
}

// Loads the .npy |file_bytes| and returns its contents as float32 bit
// patterns after checking that it is a rank-1 float32 array.
static std::vector<uint32_t> LoadRank1Float32Bits(
    const std::vector<uint8_t>& file_bytes, iree_hal_device_t* device,
    iree_hal_allocator_t* device_allocator) {
  iree_io_stream_t* stream = NULL;
  IREE_CHECK_OK(iree_io_memory_stream_wrap(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_SEEKABLE,
      iree_make_byte_span((void*)file_bytes.data(), file_bytes.size()),
      iree_io_stream_release_callback_null(), iree_allocator_system(),
      &stream));
  iree_hal_buffer_params_t buffer_params = {};
  buffer_params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  buffer_params.access = IREE_HAL_MEMORY_ACCESS_READ;
  buffer_params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_CHECK_OK(iree_numpy_npy_load_ndarray(
      stream, IREE_NUMPY_NPY_LOAD_OPTION_DEFAULT, buffer_params, device,
      device_allocator, &buffer_view));
  iree_io_stream_release(stream);
  EXPECT_EQ(iree_hal_buffer_view_element_type(buffer_view),
            IREE_HAL_ELEMENT_TYPE_FLOAT_32);
  EXPECT_EQ(iree_hal_buffer_view_shape_rank(buffer_view), 1);
  std::vector<uint32_t> bits(iree_hal_buffer_view_element_count(buffer_view));
  IREE_CHECK_OK(
      iree_hal_buffer_map_read(iree_hal_buffer_view_buffer(buffer_view), 0,
                               bits.data(), bits.size() * sizeof(uint32_t)));
  iree_hal_buffer_view_release(buffer_view);
  return bits;
}

struct UpcastCase {
  const char* name;
  iree_hal_element_type_t element_type;
  // Little-endian source element bytes.
  std::vector<uint8_t> source_bytes;
  std::vector<uint32_t> expected_f32_bits;
};

class NumpyIOUpcastTest : public NumpyIOTest,
                          public ::testing::WithParamInterface<UpcastCase> {};

// Tests that types without a numpy dtype are saved as exact float32 values.
TEST_P(NumpyIOUpcastTest, SavesExactFloat32Values) {
  const UpcastCase& test_case = GetParam();
  std::vector<uint8_t> file_bytes =
      SaveRank1Array(device_, device_allocator_, test_case.element_type,
                     test_case.source_bytes);
  EXPECT_THAT(LoadRank1Float32Bits(file_bytes, device_, device_allocator_),
              ElementsAreArray(test_case.expected_f32_bits));
}

INSTANTIATE_TEST_SUITE_P(
    UpcastTypes, NumpyIOUpcastTest,
    ::testing::Values(
        // 1.0, -2.0, +inf, -0.0, smallest subnormal (2^-133).
        UpcastCase{
            "bf16",
            IREE_HAL_ELEMENT_TYPE_BFLOAT_16,
            {0x80, 0x3F, 0x00, 0xC0, 0x80, 0x7F, 0x00, 0x80, 0x01, 0x00},
            {0x3F800000, 0xC0000000, 0x7F800000, 0x80000000, 0x00010000}},
        // 1.0, -2.0, +inf, smallest subnormal (2^-16).
        UpcastCase{"f8e5m2",
                   IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2,
                   {0x3C, 0xC0, 0x7C, 0x01},
                   {0x3F800000, 0xC0000000, 0x7F800000, 0x37800000}},
        // 1.0, -2.0, max finite (448.0), smallest subnormal (2^-9).
        UpcastCase{"f8e4m3fn",
                   IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FN,
                   {0x38, 0xC0, 0x7E, 0x01},
                   {0x3F800000, 0xC0000000, 0x43E00000, 0x3B000000}},
        // 1.0, +0.0 (bias 16).
        UpcastCase{"f8e5m2fnuz",
                   IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2_FNUZ,
                   {0x40, 0x00},
                   {0x3F800000, 0x00000000}},
        // 1.0, +0.0 (bias 8).
        UpcastCase{"f8e4m3fnuz",
                   IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FNUZ,
                   {0x40, 0x00},
                   {0x3F800000, 0x00000000}},
        // 1.0, 2.0, 2^-127.
        UpcastCase{"f8e8m0fnu",
                   IREE_HAL_ELEMENT_TYPE_FLOAT_8_E8M0_FNU,
                   {0x7F, 0x80, 0x00},
                   {0x3F800000, 0x40000000, 0x00400000}}),
    [](const ::testing::TestParamInfo<UpcastCase>& info) {
      return std::string(info.param.name);
    });

struct UpcastNanCase {
  const char* name;
  iree_hal_element_type_t element_type;
  // Little-endian bytes of a single NaN source element.
  std::vector<uint8_t> source_bytes;
};

class NumpyIOUpcastNanTest
    : public NumpyIOTest,
      public ::testing::WithParamInterface<UpcastNanCase> {};

// Tests that NaN is preserved when upcasting. Payload bits are unspecified.
TEST_P(NumpyIOUpcastNanTest, SavesNanAsFloat32Nan) {
  const UpcastNanCase& test_case = GetParam();
  std::vector<uint8_t> file_bytes =
      SaveRank1Array(device_, device_allocator_, test_case.element_type,
                     test_case.source_bytes);
  std::vector<uint32_t> bits =
      LoadRank1Float32Bits(file_bytes, device_, device_allocator_);
  ASSERT_EQ(bits.size(), 1);
  float value = 0.0f;
  memcpy(&value, bits.data(), sizeof(value));
  EXPECT_TRUE(std::isnan(value)) << "bits: 0x" << std::hex << bits[0];
}

INSTANTIATE_TEST_SUITE_P(
    UpcastTypes, NumpyIOUpcastNanTest,
    ::testing::Values(
        UpcastNanCase{"bf16", IREE_HAL_ELEMENT_TYPE_BFLOAT_16, {0xC0, 0x7F}},
        UpcastNanCase{"f8e5m2", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2, {0x7E}},
        UpcastNanCase{
            "f8e4m3fn", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FN, {0x7F}},
        UpcastNanCase{
            "f8e5m2fnuz", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2_FNUZ, {0x80}},
        UpcastNanCase{
            "f8e4m3fnuz", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FNUZ, {0x80}},
        UpcastNanCase{
            "f8e8m0fnu", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E8M0_FNU, {0xFF}}),
    [](const ::testing::TestParamInfo<UpcastNanCase>& info) {
      return std::string(info.param.name);
    });

// Tests that an upcast array is declared as little-endian float32 in the
// header so numpy reads it without extra dtype libraries.
TEST_F(NumpyIOTest, UpcastHeaderDeclaresFloat32) {
  std::vector<uint8_t> file_bytes =
      SaveRank1Array(device_, device_allocator_,
                     IREE_HAL_ELEMENT_TYPE_BFLOAT_16, {0x80, 0x3F});
  std::string contents(file_bytes.begin(), file_bytes.end());
  EXPECT_THAT(contents, ::testing::HasSubstr("'descr': '<f4'"));
  EXPECT_THAT(contents, ::testing::HasSubstr("'shape': (1,)"));
}

// Tests upcasting an array larger than one conversion chunk (1024 elements),
// with distinct values at the chunk boundary and at the end.
TEST_F(NumpyIOTest, UpcastSpansMultipleChunks) {
  // bf16 1.0 everywhere except 2.0 at [1023], 3.0 at [1024], -2.0 at [2499].
  std::vector<uint8_t> source_bytes;
  for (int i = 0; i < 2500; ++i) {
    source_bytes.push_back(0x80);
    source_bytes.push_back(0x3F);
  }
  source_bytes[1023 * 2 + 1] = 0x40;
  source_bytes[1023 * 2 + 0] = 0x00;
  source_bytes[1024 * 2 + 1] = 0x40;
  source_bytes[1024 * 2 + 0] = 0x40;
  source_bytes[2499 * 2 + 1] = 0xC0;
  source_bytes[2499 * 2 + 0] = 0x00;

  std::vector<uint32_t> expected_f32_bits(2500, 0x3F800000);
  expected_f32_bits[1023] = 0x40000000;
  expected_f32_bits[1024] = 0x40400000;
  expected_f32_bits[2499] = 0xC0000000;

  std::vector<uint8_t> file_bytes =
      SaveRank1Array(device_, device_allocator_,
                     IREE_HAL_ELEMENT_TYPE_BFLOAT_16, source_bytes);
  EXPECT_THAT(LoadRank1Float32Bits(file_bytes, device_, device_allocator_),
              ElementsAreArray(expected_f32_bits));
}

struct MlDtypeCase {
  const char* name;
  iree_hal_element_type_t element_type;
};

class NumpyIOMlDtypesTest : public NumpyIOTest,
                            public ::testing::WithParamInterface<MlDtypeCase> {
};

TEST_P(NumpyIOMlDtypesTest, PreservesAllBitPatterns) {
  const MlDtypeCase& test_case = GetParam();
  const size_t byte_width =
      iree_hal_element_dense_byte_count(test_case.element_type);
  const size_t element_count = byte_width == 2 ? 65536 : 256;
  std::vector<uint8_t> source_bytes;
  for (size_t i = 0; i < element_count; ++i) {
    source_bytes.push_back(i & 0xFF);
    if (byte_width == 2) source_bytes.push_back(i >> 8);
  }

  std::vector<uint8_t> file_bytes =
      SaveRank1Array(device_, device_allocator_, test_case.element_type,
                     source_bytes, IREE_NUMPY_NPY_SAVE_OPTION_USE_ML_DTYPES);
  std::string contents(file_bytes.begin(), file_bytes.end());
  ASSERT_NE(contents.find(std::string("'descr': '") + test_case.name + "'"),
            std::string::npos);
  ASSERT_GE(file_bytes.size(), source_bytes.size());
  EXPECT_THAT(std::vector<uint8_t>(file_bytes.end() - source_bytes.size(),
                                   file_bytes.end()),
              ElementsAreArray(source_bytes));

  iree_io_stream_t* stream = nullptr;
  IREE_ASSERT_OK(iree_io_memory_stream_wrap(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_SEEKABLE,
      iree_make_byte_span(file_bytes.data(), file_bytes.size()),
      iree_io_stream_release_callback_null(), iree_allocator_system(),
      &stream));
  StreamPtr stream_ptr(stream, iree_io_stream_release);
  LoadArrayAndAssertContents<uint8_t>(
      stream, device_, device_allocator_, {(iree_hal_dim_t)element_count},
      test_case.element_type, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
      source_bytes);
  EXPECT_TRUE(iree_io_stream_is_eos(stream));
}

INSTANTIATE_TEST_SUITE_P(
    MlDtypes, NumpyIOMlDtypesTest,
    ::testing::Values(
        MlDtypeCase{"bfloat16", IREE_HAL_ELEMENT_TYPE_BFLOAT_16},
        MlDtypeCase{"float8_e5m2", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2},
        MlDtypeCase{"float8_e4m3fn", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FN},
        MlDtypeCase{"float8_e5m2fnuz", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E5M2_FNUZ},
        MlDtypeCase{"float8_e4m3fnuz", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E4M3_FNUZ},
        MlDtypeCase{"float8_e8m0fnu", IREE_HAL_ELEMENT_TYPE_FLOAT_8_E8M0_FNU}),
    [](const ::testing::TestParamInfo<MlDtypeCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(NumpyIOTest, MlDtypesOptionPreservesBuiltinEncoding) {
  const std::vector<uint8_t> source_bytes = {0x00, 0x00, 0x80, 0x3F};
  EXPECT_EQ(
      SaveRank1Array(device_, device_allocator_, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                     source_bytes, IREE_NUMPY_NPY_SAVE_OPTION_USE_ML_DTYPES),
      SaveRank1Array(device_, device_allocator_, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
                     source_bytes));
}

TEST_F(NumpyIOTest, MlDtypesOptionDoesNotInferVoidType) {
  const std::vector<uint8_t> source_bytes = {0x80, 0x3F};
  const auto opaque_type = IREE_HAL_ELEMENT_TYPE_OPAQUE_16;
  std::vector<uint8_t> file_bytes =
      SaveRank1Array(device_, device_allocator_, opaque_type, source_bytes,
                     IREE_NUMPY_NPY_SAVE_OPTION_USE_ML_DTYPES);
  EXPECT_EQ(file_bytes, SaveRank1Array(device_, device_allocator_, opaque_type,
                                       source_bytes));
  iree_io_stream_t* stream = nullptr;
  IREE_ASSERT_OK(iree_io_memory_stream_wrap(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_SEEKABLE,
      iree_make_byte_span(file_bytes.data(), file_bytes.size()),
      iree_io_stream_release_callback_null(), iree_allocator_system(),
      &stream));
  StreamPtr stream_ptr(stream, iree_io_stream_release);
  LoadArrayAndAssertContents<uint8_t>(
      stream, device_, device_allocator_, {1}, opaque_type,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, source_bytes);
}

}  // namespace
}  // namespace iree
