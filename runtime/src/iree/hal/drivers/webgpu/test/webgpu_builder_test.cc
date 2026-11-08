// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/webgpu/webgpu_builder.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

constexpr iree_hal_webgpu_handle_t kPipeline = 7;
constexpr iree_hal_webgpu_handle_t kLayout = 9;
constexpr uint32_t kWorkgroupCount[3] = {3, 5, 11};

class WebGPUBuilderTest : public ::testing::Test {
 protected:
  void Initialize(iree_host_size_t block_size) {
    iree_arena_block_pool_initialize(block_size, iree_allocator_system(),
                                     &block_pool_);
    IREE_ASSERT_OK(iree_hal_webgpu_builder_initialize(
        &block_pool_, /*dynamic_count=*/4, iree_allocator_system(), &builder_));
    initialized_ = true;
  }

  void SetUp() override { Initialize(/*block_size=*/4096); }

  void TearDown() override {
    if (!initialized_) return;
    iree_hal_webgpu_builder_deinitialize(&builder_);
    iree_arena_block_pool_deinitialize(&block_pool_);
    initialized_ = false;
  }

  iree_status_t Dispatch(const std::vector<uint32_t>& constant_words,
                         iree_host_size_t constant_length) {
    iree_hal_buffer_ref_t bindings[2] = {
        iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/1, /*offset=*/16,
                                          /*length=*/64),
        iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/3, /*offset=*/32,
                                          /*length=*/128),
    };
    iree_hal_buffer_ref_list_t binding_list = {IREE_ARRAYSIZE(bindings),
                                               bindings};
    return iree_hal_webgpu_builder_dispatch(
        &builder_, kPipeline, kLayout, kWorkgroupCount,
        iree_make_const_byte_span(constant_words.data(), constant_length),
        binding_list);
  }

  // Returns the words of the last block, which holds the whole stream here.
  std::vector<uint32_t> LastBlockWords() const {
    const uint32_t* block = iree_hal_webgpu_builder_block_table(
        &builder_)[iree_hal_webgpu_builder_block_count(&builder_) - 1];
    return std::vector<uint32_t>(
        block,
        block + iree_hal_webgpu_builder_last_block_word_count(&builder_));
  }

  iree_arena_block_pool_t block_pool_;
  iree_hal_webgpu_builder_t builder_;
  bool initialized_ = false;
};

// Words [1, ...) of the DISPATCH that follows the ENCODER_BEGIN at word 0.
std::vector<uint32_t> ExpectedDispatch(
    const std::vector<uint32_t>& constant_words) {
  std::vector<uint32_t> words = {
      iree_hal_webgpu_isa_header_encode(
          IREE_HAL_WEBGPU_ISA_OP_DISPATCH, /*flags=*/0,
          /*size_words=*/8 + 2 * 3 + (uint32_t)constant_words.size()),
      kPipeline,
      kLayout,
      kWorkgroupCount[0],
      kWorkgroupCount[1],
      kWorkgroupCount[2],
      /*binding_count=*/2,
      (uint32_t)constant_words.size(),
      1,
      16,
      64,
      3,
      32,
      128,
  };
  words.insert(words.end(), constant_words.begin(), constant_words.end());
  return words;
}

TEST_F(WebGPUBuilderTest, DispatchCarriesConstantsAfterBindings) {
  std::vector<uint32_t> constants = {0x11223344u, 0x55667788u, 0x9u};
  IREE_ASSERT_OK(Dispatch(constants, constants.size() * sizeof(uint32_t)));
  std::vector<uint32_t> words = LastBlockWords();
  ASSERT_EQ(words.size(), 1 + 8 + 6 + 3);
  EXPECT_EQ(iree_hal_webgpu_isa_header_opcode(words[0]),
            IREE_HAL_WEBGPU_ISA_OP_ENCODER_BEGIN);
  EXPECT_EQ(std::vector<uint32_t>(words.begin() + 1, words.end()),
            ExpectedDispatch(constants));
}

TEST_F(WebGPUBuilderTest, DispatchWithoutConstantsHasZeroCount) {
  IREE_ASSERT_OK(Dispatch({}, 0));
  std::vector<uint32_t> words = LastBlockWords();
  EXPECT_EQ(std::vector<uint32_t>(words.begin() + 1, words.end()),
            ExpectedDispatch({}));
}

TEST_F(WebGPUBuilderTest, DispatchRejectsPartialConstantWord) {
  std::vector<uint32_t> constants = {1u, 2u};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Dispatch(constants, 6));
}

TEST_F(WebGPUBuilderTest, DispatchRejectsInstructionLargerThanBlock) {
  TearDown();
  Initialize(/*block_size=*/256);
  // 8 header words + 6 binding words + 51 constants = 65 > 64 block words.
  std::vector<uint32_t> constants(51, 0u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      Dispatch(constants, constants.size() * sizeof(uint32_t)));
}

TEST_F(WebGPUBuilderTest, DispatchStartsNewBlockWhole) {
  TearDown();
  Initialize(/*block_size=*/256);
  // ENCODER_BEGIN + a 17-word dispatch, three times, leaves 64 - 52 = 12
  // words: too few for the fourth dispatch.
  std::vector<uint32_t> constants = {0xA1u, 0xB2u, 0xC3u};
  for (int i = 0; i < 4; ++i) {
    IREE_ASSERT_OK(Dispatch(constants, constants.size() * sizeof(uint32_t)));
  }
  ASSERT_EQ(iree_hal_webgpu_builder_block_count(&builder_), 2u);
  EXPECT_EQ(LastBlockWords(), ExpectedDispatch(constants));
}

// Concatenates the blocks as the JS processor does (every block but the last
// at full capacity) and returns the opcode of each instruction in turn.
std::vector<uint32_t> DecodeOpcodes(const iree_hal_webgpu_builder_t* builder) {
  std::vector<uint32_t> text;
  const uint32_t block_count = iree_hal_webgpu_builder_block_count(builder);
  for (uint32_t i = 0; i < block_count; ++i) {
    const uint32_t* block = iree_hal_webgpu_builder_block_table(builder)[i];
    const uint32_t word_count =
        i + 1 < block_count
            ? iree_hal_webgpu_builder_block_word_capacity(builder)
            : iree_hal_webgpu_builder_last_block_word_count(builder);
    text.insert(text.end(), block, block + word_count);
  }
  std::vector<uint32_t> opcodes;
  for (size_t cursor = 0; cursor < text.size();) {
    const uint32_t size_words =
        iree_hal_webgpu_isa_header_size_words(text[cursor]);
    opcodes.push_back(iree_hal_webgpu_isa_header_opcode(text[cursor]));
    if (size_words == 0) break;
    cursor += size_words;
  }
  return opcodes;
}

TEST_F(WebGPUBuilderTest, BlockTailDecodesAsPadding) {
  TearDown();
  Initialize(/*block_size=*/256);
  // Poison the pool's blocks so an unwritten tail cannot decode as padding.
  uint32_t* first_block = iree_hal_webgpu_builder_block_table(&builder_)[0];
  std::fill(
      first_block,
      first_block + iree_hal_webgpu_builder_block_word_capacity(&builder_),
      0xFFFFFFFFu);
  std::vector<uint32_t> constants = {0xA1u, 0xB2u, 0xC3u};
  for (int i = 0; i < 4; ++i) {
    IREE_ASSERT_OK(Dispatch(constants, constants.size() * sizeof(uint32_t)));
  }
  ASSERT_EQ(iree_hal_webgpu_builder_block_count(&builder_), 2u);
  EXPECT_EQ(DecodeOpcodes(&builder_), (std::vector<uint32_t>{
                                          IREE_HAL_WEBGPU_ISA_OP_ENCODER_BEGIN,
                                          IREE_HAL_WEBGPU_ISA_OP_DISPATCH,
                                          IREE_HAL_WEBGPU_ISA_OP_DISPATCH,
                                          IREE_HAL_WEBGPU_ISA_OP_DISPATCH,
                                          IREE_HAL_WEBGPU_ISA_OP_PAD,
                                          IREE_HAL_WEBGPU_ISA_OP_DISPATCH,
                                      }));
}

TEST_F(WebGPUBuilderTest, DispatchCopiesConstants) {
  std::vector<uint32_t> constants = {0xCAFEu, 0xF00Du};
  IREE_ASSERT_OK(Dispatch(constants, constants.size() * sizeof(uint32_t)));
  std::vector<uint32_t> recorded = constants;
  constants[0] = 0xDEADu;
  constants[1] = 0xBEEFu;
  std::vector<uint32_t> words = LastBlockWords();
  EXPECT_EQ(std::vector<uint32_t>(words.end() - 2, words.end()), recorded);
}

}  // namespace
