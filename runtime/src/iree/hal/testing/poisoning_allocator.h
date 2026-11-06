// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_TESTING_POISONING_ALLOCATOR_H_
#define IREE_HAL_TESTING_POISONING_ALLOCATOR_H_

#include <string.h>

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Bytes before each block holding its size; keeps the block 16-byte aligned.
#define IREE_HAL_TESTING_POISONING_HEADER_SIZE 16

// Fills each freed block with 0xCD so a read through a dangling pointer shows.
// Supports malloc, calloc and free.
static inline iree_status_t iree_hal_testing_poisoning_allocator_ctl(
    void* self, iree_allocator_command_t command, const void* params,
    void** inout_ptr) {
  const iree_host_size_t header = IREE_HAL_TESTING_POISONING_HEADER_SIZE;
  switch (command) {
    case IREE_ALLOCATOR_COMMAND_MALLOC:
    case IREE_ALLOCATOR_COMMAND_CALLOC: {
      iree_host_size_t length =
          ((const iree_allocator_alloc_params_t*)params)->byte_length;
      uint8_t* base = NULL;
      IREE_RETURN_IF_ERROR(iree_allocator_malloc(
          iree_allocator_system(), header + length, (void**)&base));
      memcpy(base, &length, sizeof(length));
      *inout_ptr = base + header;
      return iree_ok_status();
    }
    case IREE_ALLOCATOR_COMMAND_FREE: {
      if (*inout_ptr) {
        uint8_t* base = (uint8_t*)*inout_ptr - header;
        iree_host_size_t length = 0;
        memcpy(&length, base, sizeof(length));
        memset(*inout_ptr, 0xCD, length);
        iree_allocator_free(iree_allocator_system(), base);
        *inout_ptr = NULL;
      }
      return iree_ok_status();
    }
    default:
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "poisoning allocator supports malloc and free");
  }
}

static inline iree_allocator_t iree_hal_testing_poisoning_allocator(void) {
  iree_allocator_t allocator = {NULL, iree_hal_testing_poisoning_allocator_ctl};
  return allocator;
}

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_TESTING_POISONING_ALLOCATOR_H_
