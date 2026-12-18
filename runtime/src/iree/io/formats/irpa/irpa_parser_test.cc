// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/io/formats/irpa/irpa_parser.h"

#include <utility>
#include <vector>

#include "iree/io/formats/irpa/testdata/irpa_files.h"
#include "iree/schemas/parameter_archive.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace {

static iree_io_file_handle_t* OpenTestFile(const char* name) {
  const struct iree_file_toc_t* file_toc = iree_io_irpa_files_create();
  for (size_t i = 0; i < iree_io_irpa_files_size(); ++i) {
    if (strcmp(file_toc[i].name, name) == 0) {
      iree_io_file_handle_t* file_handle = NULL;
      IREE_CHECK_OK(iree_io_file_handle_wrap_host_allocation(
          IREE_IO_FILE_ACCESS_READ,
          iree_make_byte_span((void*)file_toc[i].data, file_toc[i].size),
          iree_io_file_handle_release_callback_null(), iree_allocator_system(),
          &file_handle));
      return file_handle;
    }
  }
  IREE_CHECK_OK(iree_make_status(
      IREE_STATUS_NOT_FOUND,
      "test file `%s` not found embedded into test binary", name));
  return NULL;
}

static iree_host_size_t ArchiveHeaderStride() {
  return iree_host_align(sizeof(iree_io_parameter_archive_header_v0_t),
                         IREE_IO_PARAMETER_ARCHIVE_HEADER_ALIGNMENT);
}

static const char kEntryName[] = "key1";
static const char kEntryMetadata[] = "meta";
static const uint8_t kEntryData[16] = {1, 2,  3,  4,  5,  6,  7,  8,
                                       9, 10, 11, 12, 13, 14, 15, 16};

// A v0 archive with one data entry.
struct DataEntryArchive {
  iree_io_parameter_archive_header_v0_t header;
  iree_io_parameter_archive_data_entry_t entry;
};

// Returns an archive laid out as header, metadata, storage and entry segment.
// Like the archive builder it does not pad the last entry, so the entry segment
// ends the file.
static DataEntryArchive MakeDataEntryArchive() {
  const iree_host_size_t name_length = sizeof(kEntryName) - 1;
  const iree_host_size_t metadata_length = sizeof(kEntryMetadata) - 1;
  DataEntryArchive archive;
  memset(&archive, 0, sizeof(archive));

  iree_io_parameter_archive_header_v0_t& header = archive.header;
  header.prefix.magic = IREE_IO_PARAMETER_ARCHIVE_MAGIC;
  header.prefix.header_size = sizeof(header);
  header.entry_count = 1;
  header.metadata_segment = {ArchiveHeaderStride(),
                             name_length + metadata_length};
  header.storage_segment = {
      iree_align_uint64(
          header.metadata_segment.offset + header.metadata_segment.length,
          IREE_IO_PARAMETER_ARCHIVE_DEFAULT_DATA_ALIGNMENT),
      sizeof(kEntryData)};
  header.entry_segment = {
      iree_align_uint64(
          header.storage_segment.offset + header.storage_segment.length,
          IREE_IO_PARAMETER_ARCHIVE_ENTRY_ALIGNMENT),
      sizeof(archive.entry)};

  iree_io_parameter_archive_data_entry_t& entry = archive.entry;
  entry.header.entry_size = sizeof(entry);
  entry.header.type = IREE_IO_PARAMETER_ARCHIVE_ENTRY_TYPE_DATA;
  entry.header.name = {0, name_length};
  entry.header.metadata = {name_length, metadata_length};
  entry.storage = {0, sizeof(kEntryData)};
  return archive;
}

// Returns the file contents of |archive| with the segment contents placed where
// MakeDataEntryArchive puts them, whatever ranges |archive| declares.
static std::vector<uint8_t> SerializeArchive(const DataEntryArchive& archive) {
  const iree_io_parameter_archive_header_v0_t layout =
      MakeDataEntryArchive().header;
  std::vector<uint8_t> file_contents(
      (iree_host_size_t)(layout.entry_segment.offset +
                         layout.entry_segment.length));
  memcpy(file_contents.data(), &archive.header, sizeof(archive.header));
  uint8_t* metadata = file_contents.data() + layout.metadata_segment.offset;
  memcpy(metadata, kEntryName, sizeof(kEntryName) - 1);
  memcpy(metadata + sizeof(kEntryName) - 1, kEntryMetadata,
         sizeof(kEntryMetadata) - 1);
  memcpy(file_contents.data() + layout.storage_segment.offset, kEntryData,
         sizeof(kEntryData));
  memcpy(file_contents.data() + layout.entry_segment.offset, &archive.entry,
         sizeof(archive.entry));
  return file_contents;
}

// Returns |range| moved to start 64 bytes before the file contents and to end
// at the same file offset as before, where |range| is relative to file offset
// |range_base|. The unchecked sum of its offset and length wraps around to the
// sum of the original range.
static iree_io_parameter_archive_range_t WrapAroundFileStart(
    iree_io_parameter_archive_range_t range, uint64_t range_base) {
  const uint64_t underrun = 64;
  const uint64_t end = range_base + range.offset + range.length;
  range.offset = 0 - range_base - underrun;
  range.length = underrun + end;
  return range;
}

// Returns a file with two v0 archives where the first is empty and links to the
// second, which is the archive of MakeDataEntryArchive.
static std::vector<uint8_t> MakeLinkedArchives(
    iree_io_physical_offset_t second_next_header_offset) {
  iree_io_parameter_archive_header_v0_t header;
  memset(&header, 0, sizeof(header));
  header.prefix.magic = IREE_IO_PARAMETER_ARCHIVE_MAGIC;
  header.prefix.header_size = sizeof(header);
  header.prefix.next_header_offset = ArchiveHeaderStride();
  DataEntryArchive second_archive = MakeDataEntryArchive();
  second_archive.header.prefix.next_header_offset = second_next_header_offset;
  std::vector<uint8_t> second_contents = SerializeArchive(second_archive);

  std::vector<uint8_t> file_contents(ArchiveHeaderStride() +
                                     second_contents.size());
  memcpy(file_contents.data(), &header, sizeof(header));
  memcpy(file_contents.data() + ArchiveHeaderStride(), second_contents.data(),
         second_contents.size());
  return file_contents;
}

static iree_io_file_handle_t* WrapFileContents(
    std::vector<uint8_t>& file_contents) {
  iree_io_file_handle_t* file_handle = NULL;
  IREE_CHECK_OK(iree_io_file_handle_wrap_host_allocation(
      IREE_IO_FILE_ACCESS_READ,
      iree_make_byte_span(file_contents.data(), file_contents.size()),
      iree_io_file_handle_release_callback_null(), iree_allocator_system(),
      &file_handle));
  return file_handle;
}

// Parses |file_contents| into a new index and returns the result.
static iree_status_t ParseFileContents(std::vector<uint8_t> file_contents) {
  iree_io_parameter_index_t* index = NULL;
  IREE_CHECK_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));
  iree_io_file_handle_t* file_handle = WrapFileContents(file_contents);
  iree_status_t status =
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system());
  iree_io_file_handle_release(file_handle);
  iree_io_parameter_index_release(index);
  return status;
}

TEST(IrpaFormatTest, Empty) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("empty.irpa");
  IREE_ASSERT_OK(
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system()));
  EXPECT_EQ(0, iree_io_parameter_index_count(index));
  iree_io_file_handle_release(file_handle);

  iree_io_parameter_index_release(index);
}

TEST(IrpaFormatTest, SingleParameters) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("single.irpa");
  IREE_ASSERT_OK(
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system()));
  EXPECT_EQ(1, iree_io_parameter_index_count(index));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key0"), &entry0));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key0"), entry0->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry0->metadata));
  EXPECT_EQ(entry0->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  EXPECT_EQ(entry0->storage.file.offset, 192);
  EXPECT_EQ(entry0->length, 16);

  iree_io_parameter_index_release(index);
}

TEST(IrpaFormatTest, MultipleParameters) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("multiple.irpa");
  IREE_ASSERT_OK(
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system()));
  EXPECT_EQ(2, iree_io_parameter_index_count(index));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key0"), &entry0));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key0"), entry0->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry0->metadata));
  EXPECT_EQ(entry0->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  EXPECT_EQ(entry0->storage.file.offset, 320);
  EXPECT_EQ(entry0->length, 16);

  const iree_io_parameter_index_entry_t* entry1 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key1"), &entry1));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key1"), entry1->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry1->metadata));
  EXPECT_EQ(entry1->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  EXPECT_EQ(entry1->storage.file.offset, 384);
  EXPECT_EQ(entry1->length, 5);

  iree_io_parameter_index_release(index);
}

TEST(IrpaFormatTest, MixedDataAndSplats) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  iree_io_file_handle_t* file_handle = OpenTestFile("mixed.irpa");
  IREE_ASSERT_OK(
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system()));
  EXPECT_EQ(4, iree_io_parameter_index_count(index));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry0 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key0"), &entry0));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key0"), entry0->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry0->metadata));
  EXPECT_EQ(entry0->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  EXPECT_EQ(entry0->storage.file.offset, 512);
  EXPECT_EQ(entry0->length, 16);

  const iree_io_parameter_index_entry_t* entry1 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key1"), &entry1));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key1"), entry1->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry1->metadata));
  EXPECT_EQ(entry1->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  EXPECT_EQ(entry1->storage.file.offset, 576);
  EXPECT_EQ(entry1->length, 5);

  const iree_io_parameter_index_entry_t* entry2 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key2"), &entry2));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key2"), entry2->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry2->metadata));
  EXPECT_EQ(entry2->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_SPLAT);
  EXPECT_EQ(entry2->storage.splat.pattern_length, 1);
  const int8_t entry2_pattern = 102;
  EXPECT_EQ(0, memcmp(&entry2_pattern, entry2->storage.splat.pattern,
                      sizeof(entry2_pattern)));
  EXPECT_EQ(entry2->length, 1);

  const iree_io_parameter_index_entry_t* entry3 = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_lookup(index, IREE_SV("key3"), &entry3));
  EXPECT_TRUE(iree_string_view_equal(IREE_SV("key3"), entry3->key));
  EXPECT_TRUE(iree_const_byte_span_is_empty(entry3->metadata));
  EXPECT_EQ(entry3->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_SPLAT);
  EXPECT_EQ(entry3->storage.splat.pattern_length, 8);
  const int64_t entry3_pattern = 9223372036854775807ll;
  EXPECT_EQ(0, memcmp(&entry3_pattern, entry3->storage.splat.pattern,
                      sizeof(entry3_pattern)));
  EXPECT_EQ(entry3->length, 33554432);

  iree_io_parameter_index_release(index);
}

TEST(IrpaFormatTest, LinkedHeaders) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  std::vector<uint8_t> file_contents =
      MakeLinkedArchives(/*second_next_header_offset=*/0);
  iree_io_file_handle_t* file_handle = WrapFileContents(file_contents);
  IREE_ASSERT_OK(
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system()));
  EXPECT_EQ(1, iree_io_parameter_index_count(index));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry = NULL;
  IREE_ASSERT_OK(iree_io_parameter_index_lookup(
      index, iree_make_cstring_view(kEntryName), &entry));
  EXPECT_EQ(entry->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  ASSERT_EQ(entry->length, sizeof(kEntryData));
  ASSERT_LE(entry->storage.file.offset + entry->length, file_contents.size());
  EXPECT_EQ(0, memcmp(file_contents.data() + entry->storage.file.offset,
                      kEntryData, sizeof(kEntryData)));

  iree_io_parameter_index_release(index);
}

TEST(IrpaFormatTest, LinkedHeaderTruncated) {
  // Only the prefix of the linked header fits in the file.
  std::vector<uint8_t> file_contents =
      MakeLinkedArchives(/*second_next_header_offset=*/0);
  file_contents.resize(ArchiveHeaderStride() +
                       sizeof(iree_io_parameter_archive_header_prefix_t));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(file_contents));
}

TEST(IrpaFormatTest, LinkedHeaderOffsetWrapsAround) {
  // Links the second header back to file offset 8, inside the first header,
  // through unsigned wraparound.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(MakeLinkedArchives(
                            /*second_next_header_offset=*/UINT64_MAX -
                            ArchiveHeaderStride() + 9)));
}

TEST(IrpaFormatTest, LongLinkedHeaderChain) {
  // 128Ki headers need more than 8 MiB of stack at more than 64 bytes per
  // header. Each header links to the next and the last one past the file end.
  const iree_host_size_t header_count = 128 * 1024;
  iree_io_parameter_archive_header_v0_t header;
  memset(&header, 0, sizeof(header));
  header.prefix.magic = IREE_IO_PARAMETER_ARCHIVE_MAGIC;
  header.prefix.header_size = sizeof(header);
  header.prefix.next_header_offset = ArchiveHeaderStride();
  std::vector<uint8_t> file_contents(header_count * ArchiveHeaderStride());
  for (iree_host_size_t i = 0; i < header_count; ++i) {
    memcpy(file_contents.data() + i * ArchiveHeaderStride(), &header,
           sizeof(header));
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(std::move(file_contents)));
}

TEST(IrpaFormatTest, DataEntryWithMetadata) {
  iree_io_parameter_index_t* index = NULL;
  IREE_ASSERT_OK(
      iree_io_parameter_index_create(iree_allocator_system(), &index));

  std::vector<uint8_t> file_contents = SerializeArchive(MakeDataEntryArchive());
  iree_io_file_handle_t* file_handle = WrapFileContents(file_contents);
  IREE_ASSERT_OK(
      iree_io_parse_irpa_index(file_handle, index, iree_allocator_system()));
  EXPECT_EQ(1, iree_io_parameter_index_count(index));
  iree_io_file_handle_release(file_handle);

  const iree_io_parameter_index_entry_t* entry = NULL;
  IREE_ASSERT_OK(iree_io_parameter_index_lookup(
      index, iree_make_cstring_view(kEntryName), &entry));
  ASSERT_EQ(entry->metadata.data_length, sizeof(kEntryMetadata) - 1);
  EXPECT_EQ(0, memcmp(entry->metadata.data, kEntryMetadata,
                      sizeof(kEntryMetadata) - 1));
  EXPECT_EQ(entry->type, IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE);
  ASSERT_EQ(entry->length, sizeof(kEntryData));
  ASSERT_LE(entry->storage.file.offset + entry->length, file_contents.size());
  EXPECT_EQ(0, memcmp(file_contents.data() + entry->storage.file.offset,
                      kEntryData, sizeof(kEntryData)));

  iree_io_parameter_index_release(index);
}

TEST(IrpaFormatTest, EntryStoragePastSegmentEnd) {
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.entry.storage.offset = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, EntrySegmentLengthWrapsAround) {
  // The entry segment starts in the file and its end wraps around to offset 0.
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.header.entry_segment.length = 0 - archive.header.entry_segment.offset;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, MetadataSegmentWrapsAround) {
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.header.metadata_segment =
      WrapAroundFileStart(archive.header.metadata_segment, /*range_base=*/0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, StorageSegmentWrapsAround) {
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.header.storage_segment =
      WrapAroundFileStart(archive.header.storage_segment, /*range_base=*/0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, EntryNameWrapsAround) {
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.entry.header.name = WrapAroundFileStart(
      archive.entry.header.name, archive.header.metadata_segment.offset);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, EntryMetadataWrapsAround) {
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.entry.header.metadata = WrapAroundFileStart(
      archive.entry.header.metadata, archive.header.metadata_segment.offset);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, EntryStorageWrapsAround) {
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.entry.storage = WrapAroundFileStart(
      archive.entry.storage, archive.header.storage_segment.offset);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(SerializeArchive(archive)));
}

TEST(IrpaFormatTest, EntryCountExceedsEntrySegment) {
  // The entry segment holds one unpadded entry but the header declares two.
  // A valid entry follows the segment where the second entry would start.
  DataEntryArchive archive = MakeDataEntryArchive();
  archive.header.entry_count = 2;
  std::vector<uint8_t> file_contents = SerializeArchive(archive);
  iree_io_parameter_archive_entry_header_t skip_entry;
  memset(&skip_entry, 0, sizeof(skip_entry));
  skip_entry.entry_size = sizeof(skip_entry);
  skip_entry.type = IREE_IO_PARAMETER_ARCHIVE_ENTRY_TYPE_SKIP;
  const iree_host_size_t skip_entry_offset = iree_host_align(
      file_contents.size(), IREE_IO_PARAMETER_ARCHIVE_ENTRY_ALIGNMENT);
  file_contents.resize(skip_entry_offset + sizeof(skip_entry));
  memcpy(file_contents.data() + skip_entry_offset, &skip_entry,
         sizeof(skip_entry));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        ParseFileContents(file_contents));
}

}  // namespace
}  // namespace iree
