// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/vm/buffer.h"

#include <stddef.h>
#include <string.h>

#include "iree/vm/instance.h"
#include "iree/vm/module.h"

iree_vm_ref_type_t iree_vm_buffer_registration = 0;

static iree_status_t iree_vm_buffer_map(const iree_vm_buffer_t* buffer,
                                        iree_host_size_t offset,
                                        iree_host_size_t length,
                                        iree_host_size_t alignment,
                                        uint8_t** out_data,
                                        iree_host_size_t* out_data_length) {
  // Force alignment.
  offset &= ~(alignment - 1);
  length &= ~(alignment - 1);
  if (IREE_UNLIKELY(!iree_vm_buffer_range_in_bounds(
          offset, length, buffer->data.data_length))) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "out-of-bounds access detected (offset=%" PRIhsz
        ", "
        "length=%" PRIhsz ", alignment=%" PRIhsz ", buffer length=%" PRIhsz ")",
        offset, length, alignment, buffer->data.data_length);
  }
  *out_data = buffer->data.data + offset;
  *out_data_length = length;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t
iree_vm_buffer_map_ro(const iree_vm_buffer_t* buffer, iree_host_size_t offset,
                      iree_host_size_t length, iree_host_size_t alignment,
                      iree_const_byte_span_t* out_span) {
  // Always allowed regardless of access.
  return iree_vm_buffer_map(buffer, offset, length, alignment,
                            (uint8_t**)&out_span->data, &out_span->data_length);
}

// Maps a subrange to a span of bytes within the |buffer| for read/write access.
// |offset| and |length| must match the provided |alignment| (1, 2, 4, 8) and
// will be rounded toward zero if they do not.
IREE_API_EXPORT iree_status_t
iree_vm_buffer_map_rw(const iree_vm_buffer_t* buffer, iree_host_size_t offset,
                      iree_host_size_t length, iree_host_size_t alignment,
                      iree_byte_span_t* out_span) {
  // Buffer requires mutable access.
  if (IREE_UNLIKELY(
          !iree_all_bits_set(buffer->access, IREE_VM_BUFFER_ACCESS_MUTABLE))) {
    return iree_make_status(
        IREE_STATUS_PERMISSION_DENIED,
        "buffer is read-only and cannot be mapped for mutation");
  }
  return iree_vm_buffer_map(buffer, offset, length, alignment, &out_span->data,
                            &out_span->data_length);
}

IREE_API_EXPORT void iree_vm_buffer_initialize(iree_vm_buffer_access_t access,
                                               iree_byte_span_t data,
                                               iree_allocator_t allocator,
                                               iree_vm_buffer_t* out_buffer) {
  IREE_ASSERT_ARGUMENT(out_buffer);
  iree_atomic_ref_count_init(&out_buffer->ref_object.counter);
  out_buffer->access = access;
  out_buffer->data = data;
  out_buffer->allocator = allocator;
  out_buffer->storage_module = NULL;
}

IREE_API_EXPORT void iree_vm_buffer_initialize_module_storage(
    iree_byte_span_t data, iree_vm_module_t* storage_module,
    iree_vm_buffer_t* out_buffer) {
  IREE_ASSERT_ARGUMENT(storage_module);
  IREE_ASSERT_ARGUMENT(out_buffer);
  iree_atomic_ref_count_init_value(&out_buffer->ref_object.counter, 0);
  out_buffer->access = IREE_VM_BUFFER_ACCESS_ORIGIN_MODULE;
  out_buffer->data = data;
  out_buffer->allocator = iree_allocator_null();
  out_buffer->storage_module = storage_module;
}

IREE_API_EXPORT void iree_vm_buffer_deinitialize(iree_vm_buffer_t* buffer) {
  IREE_ASSERT_ARGUMENT(buffer);
  if (buffer->storage_module) {
    if (IREE_UNLIKELY(iree_atomic_ref_count_load(&buffer->ref_object.counter) !=
                      0)) {
      iree_abort();
    }
  } else {
    iree_atomic_ref_count_abort_if_uses(&buffer->ref_object.counter);
    iree_allocator_free(buffer->allocator, buffer->data.data);
  }
}

IREE_API_EXPORT iree_status_t
iree_vm_buffer_create(iree_vm_buffer_access_t access, iree_host_size_t length,
                      iree_host_size_t alignment, iree_allocator_t allocator,
                      iree_vm_buffer_t** out_buffer) {
  IREE_ASSERT_ARGUMENT(out_buffer);
  *out_buffer = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  // The actual buffer payload is prefixed with the buffer type so we need only
  // a single allocation.
  iree_host_size_t prefix_size = iree_sizeof_struct(**out_buffer);
  iree_host_size_t total_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(prefix_size, &total_size,
                             IREE_STRUCT_FIELD(length, uint8_t, NULL)));

  // Allocate combined [prefix | buffer] memory.
  uint8_t* data_ptr = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_aligned(allocator, total_size, alignment,
                                        prefix_size, (void**)&data_ptr));

  // Initialize the prefix buffer handle.
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)data_ptr;
  memset(data_ptr, 0, prefix_size - sizeof(*buffer));  // padding
  iree_byte_span_t target_span =
      iree_make_byte_span(data_ptr + prefix_size, length);
  iree_vm_buffer_initialize(access | IREE_VM_BUFFER_ACCESS_COALLOCATED,
                            target_span, allocator, buffer);

  *out_buffer = buffer;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_vm_buffer_destroy(void* ptr) {
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)ptr;
  if (buffer->storage_module) {
    // Module-owned buffers are embedded in the bytecode module. Reaching zero
    // external references releases the owner retain taken by the first retain.
    iree_vm_module_release(buffer->storage_module);
  } else if (iree_all_bits_set(buffer->access,
                               IREE_VM_BUFFER_ACCESS_COALLOCATED)) {
    // Buffers are stored as [prefix | data]; freeing the prefix is all we need
    // to do to free it all.
    iree_allocator_free_aligned(buffer->allocator, buffer);
  } else {
    // Buffer handle was initialized in-place over storage owned elsewhere;
    // notify the allocator so any wrapping storage can be released. Note that
    // it must not be treated as an aligned allocation.
    iree_allocator_free(buffer->allocator, buffer);
  }

  IREE_TRACE_ZONE_END(z0);
}

IREE_API_EXPORT void iree_vm_buffer_retain(iree_vm_buffer_t* buffer) {
  if (!buffer) return;
  if (!buffer->storage_module) {
    iree_vm_ref_object_retain(buffer, iree_vm_buffer_type());
    return;
  }
  const int32_t old_count = iree_atomic_fetch_add(&buffer->ref_object.counter,
                                                  1, iree_memory_order_relaxed);
  if (old_count == 0) {
    iree_vm_module_retain(buffer->storage_module);
  }
}

IREE_API_EXPORT void iree_vm_buffer_release(iree_vm_buffer_t* buffer) {
  iree_vm_ref_object_release(buffer, iree_vm_buffer_type());
}

IREE_API_EXPORT iree_status_t
iree_vm_buffer_wrap_retain(iree_vm_buffer_t* buffer, iree_vm_ref_t* out_ref) {
  IREE_VM_REF_ASSERT(iree_vm_buffer_registration);
  IREE_VM_REF_ASSERT(buffer);
  IREE_VM_REF_ASSERT(out_ref);
  if (out_ref->ptr == buffer) return iree_ok_status();

  iree_vm_ref_t old_ref = *out_ref;
  iree_vm_buffer_retain(buffer);
  out_ref->ptr = buffer;
  out_ref->type = iree_vm_buffer_type();
  if (old_ref.ptr) {
    iree_vm_ref_release(&old_ref);
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_vm_ref_t
iree_vm_buffer_retain_ref(iree_vm_buffer_t* value) {
  IREE_VM_REF_ASSERT(iree_vm_buffer_registration);
  iree_vm_ref_t ref = {0};
  if (value) {
    iree_vm_buffer_retain(value);
    ref.ptr = value;
    ref.type = iree_vm_buffer_type();
  }
  return ref;
}

IREE_API_EXPORT iree_vm_ref_t iree_vm_buffer_move_ref(iree_vm_buffer_t* value) {
  IREE_VM_REF_ASSERT(iree_vm_buffer_registration);
  iree_vm_ref_t ref = {0};
  if (value) {
    if (value->storage_module) {
      iree_vm_buffer_retain(value);
    }
    ref.ptr = value;
    ref.type = iree_vm_buffer_type();
  }
  return ref;
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_check_deref(
    const iree_vm_ref_t ref, iree_vm_buffer_t** out_ptr) {
  IREE_VM_REF_ASSERT(iree_vm_buffer_registration);
  IREE_RETURN_IF_ERROR(iree_vm_ref_check(ref, iree_vm_buffer_type()));
  *out_ptr = (iree_vm_buffer_t*)ref.ptr;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_check_deref_or_null(
    const iree_vm_ref_t ref, iree_vm_buffer_t** out_ptr) {
  IREE_VM_REF_ASSERT(iree_vm_buffer_registration);
  if (ref.type != IREE_VM_REF_TYPE_NULL) {
    IREE_RETURN_IF_ERROR(iree_vm_ref_check(ref, iree_vm_buffer_type()));
    *out_ptr = (iree_vm_buffer_t*)ref.ptr;
  } else {
    *out_ptr = NULL;
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_clone(
    iree_vm_buffer_access_t access, const iree_vm_buffer_t* source_buffer,
    iree_host_size_t source_offset, iree_host_size_t length,
    iree_host_size_t alignment, iree_allocator_t allocator,
    iree_vm_buffer_t** out_buffer) {
  IREE_ASSERT_ARGUMENT(source_buffer);
  IREE_ASSERT_ARGUMENT(out_buffer);
  *out_buffer = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  // Try to map the source buffer first; no use continuing if we can't read the
  // data to clone.
  iree_const_byte_span_t source_span = iree_const_byte_span_empty();
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_vm_buffer_map_ro(source_buffer, source_offset, length, 1,
                                &source_span));

  // The actual buffer payload is prefixed with the buffer type so we need only
  // a single allocation.
  iree_host_size_t prefix_size =
      iree_host_align(sizeof(iree_vm_buffer_t), iree_max_align_t);
  iree_host_size_t total_size = prefix_size + source_span.data_length;

  // Allocate combined [prefix | buffer] memory.
  // TODO(benvanik): uninitialized allocation here to avoid the memset(0).
  uint8_t* data_ptr = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_aligned(allocator, total_size, alignment,
                                        prefix_size, (void**)&data_ptr));

  // Initialize the prefix buffer handle.
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)data_ptr;
  memset(data_ptr, 0, prefix_size - sizeof(*buffer));  // padding
  iree_byte_span_t target_span =
      iree_make_byte_span(data_ptr + prefix_size, length);
  iree_vm_buffer_initialize(access | IREE_VM_BUFFER_ACCESS_COALLOCATED,
                            target_span, allocator, buffer);

  // Copy the data from the source buffer.
  memcpy(target_span.data, source_span.data, target_span.data_length);

  *out_buffer = buffer;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

IREE_API_EXPORT iree_host_size_t
iree_vm_buffer_length(const iree_vm_buffer_t* buffer) {
  IREE_ASSERT_ARGUMENT(buffer);
  return buffer->data.data_length;
}

IREE_API_EXPORT uint8_t* iree_vm_buffer_data(const iree_vm_buffer_t* buffer) {
  IREE_ASSERT_ARGUMENT(buffer);
  return buffer->data.data;
}

IREE_API_EXPORT iree_byte_span_t
iree_vm_buffer_contents(const iree_vm_buffer_t* buffer) {
  // Buffer requires mutable access.
  if (!buffer ||
      !iree_all_bits_set(buffer->access, IREE_VM_BUFFER_ACCESS_MUTABLE)) {
    return iree_byte_span_empty();
  }
  return iree_make_byte_span(iree_vm_buffer_data(buffer),
                             iree_vm_buffer_length(buffer));
}

IREE_API_EXPORT iree_const_byte_span_t
iree_vm_buffer_const_contents(const iree_vm_buffer_t* buffer) {
  return buffer ? iree_make_const_byte_span(iree_vm_buffer_data(buffer),
                                            iree_vm_buffer_length(buffer))
                : iree_const_byte_span_empty();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_copy_bytes(
    const iree_vm_buffer_t* source_buffer, iree_host_size_t source_offset,
    const iree_vm_buffer_t* target_buffer, iree_host_size_t target_offset,
    iree_host_size_t length) {
  IREE_ASSERT_ARGUMENT(source_buffer);
  IREE_ASSERT_ARGUMENT(target_buffer);
  iree_const_byte_span_t source_span = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_ro(source_buffer, source_offset,
                                             length, 1, &source_span));
  iree_byte_span_t target_span = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_rw(target_buffer, target_offset,
                                             length, 1, &target_span));
  memcpy(target_span.data, source_span.data, length);
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_compare_bytes(
    const iree_vm_buffer_t* lhs_buffer, iree_host_size_t lhs_offset,
    const iree_vm_buffer_t* rhs_buffer, iree_host_size_t rhs_offset,
    iree_host_size_t length, bool* out_result) {
  IREE_ASSERT_ARGUMENT(lhs_buffer);
  IREE_ASSERT_ARGUMENT(rhs_buffer);
  iree_const_byte_span_t lhs_span = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_map_ro(lhs_buffer, lhs_offset, length, 1, &lhs_span));
  iree_const_byte_span_t rhs_span = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_map_ro(rhs_buffer, rhs_offset, length, 1, &rhs_span));
  *out_result = memcmp(lhs_span.data, rhs_span.data, length) == 0;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_fill_bytes(
    const iree_vm_buffer_t* target_buffer, iree_host_size_t target_offset,
    iree_host_size_t length, uint8_t value) {
  return iree_vm_buffer_fill_elements(target_buffer, target_offset, length, 1,
                                      &value);
}

// Converts a range of elements of |element_length| bytes to a range of bytes.
static iree_status_t iree_vm_buffer_calculate_byte_range(
    iree_host_size_t element_offset, iree_host_size_t element_count,
    iree_host_size_t element_length, iree_host_size_t* out_offset,
    iree_host_size_t* out_length) {
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(element_offset, element_length,
                                                out_offset) ||
                    !iree_host_size_checked_mul(element_count, element_length,
                                                out_length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "element range overflow (offset=%" PRIhsz
                            ", count=%" PRIhsz ", element length=%" PRIhsz ")",
                            element_offset, element_count, element_length);
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_fill_elements(
    const iree_vm_buffer_t* target_buffer, iree_host_size_t target_offset,
    iree_host_size_t element_count, iree_host_size_t element_length,
    const void* value) {
  IREE_ASSERT_ARGUMENT(target_buffer);
  iree_host_size_t byte_offset = 0;
  iree_host_size_t byte_length = 0;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_calculate_byte_range(
      target_offset, element_count, element_length, &byte_offset,
      &byte_length));
  iree_byte_span_t span = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_rw(
      target_buffer, byte_offset, byte_length, element_length, &span));
  switch (element_length) {
    case 1: {
      const uint8_t pattern_value = *(const uint8_t*)value;
      memset(span.data, pattern_value, span.data_length);
    } break;
    case 2: {
      const uint16_t pattern_value = *(const uint16_t*)value;
      uint16_t* target_ptr = (uint16_t*)span.data;
      for (iree_host_size_t i = 0; i < element_count; ++i) {
        target_ptr[i] = pattern_value;
      }
    } break;
    case 4: {
      const uint32_t pattern_value = *(const uint32_t*)value;
      uint32_t* target_ptr = (uint32_t*)span.data;
      for (iree_host_size_t i = 0; i < element_count; ++i) {
        target_ptr[i] = pattern_value;
      }
    } break;
    case 8: {
      const uint64_t pattern_value = *(const uint64_t*)value;
      uint64_t* target_ptr = (uint64_t*)span.data;
      for (iree_host_size_t i = 0; i < element_count; ++i) {
        target_ptr[i] = pattern_value;
      }
    } break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid element length %" PRIhsz
                              "; expected one of [1, 2, 4, 8]",
                              element_length);
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_read_elements(
    const iree_vm_buffer_t* source_buffer, iree_host_size_t source_offset,
    void* target_ptr, iree_host_size_t element_count,
    iree_host_size_t element_length) {
  IREE_ASSERT_ARGUMENT(source_buffer);
  iree_host_size_t byte_offset = 0;
  iree_host_size_t byte_length = 0;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_calculate_byte_range(
      source_offset, element_count, element_length, &byte_offset,
      &byte_length));
  iree_const_byte_span_t source_span = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_ro(
      source_buffer, byte_offset, byte_length, element_length, &source_span));
  memcpy(target_ptr, source_span.data, source_span.data_length);
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_vm_buffer_write_elements(
    const void* source_ptr, const iree_vm_buffer_t* target_buffer,
    iree_host_size_t target_offset, iree_host_size_t element_count,
    iree_host_size_t element_length) {
  IREE_ASSERT_ARGUMENT(source_ptr);
  IREE_ASSERT_ARGUMENT(target_buffer);
  iree_host_size_t byte_offset = 0;
  iree_host_size_t byte_length = 0;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_calculate_byte_range(
      target_offset, element_count, element_length, &byte_offset,
      &byte_length));
  iree_byte_span_t target_span = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_rw(
      target_buffer, byte_offset, byte_length, element_length, &target_span));
  memcpy(target_span.data, source_ptr, target_span.data_length);
  return iree_ok_status();
}

// Based on reference implementation from https://github.com/veorq/SipHash
// By Jean-Philippe Aumasson and Daniel J. Bernstein. (CC0 Licensed)
#define ROTL(x, b) (uint64_t)(((x) << (b)) | ((x) >> (64 - (b))))
#define SIPROUND(v0, v1, v2, v3) \
  v0 += v1;                      \
  v1 = ROTL(v1, 13);             \
  v1 ^= v0;                      \
  v0 = ROTL(v0, 32);             \
  v2 += v3;                      \
  v3 = ROTL(v3, 16);             \
  v3 ^= v2;                      \
  v0 += v3;                      \
  v3 = ROTL(v3, 21);             \
  v3 ^= v0;                      \
  v2 += v1;                      \
  v1 = ROTL(v1, 17);             \
  v1 ^= v2;                      \
  v2 = ROTL(v2, 32)

// Using SipHash-2-4.
#ifndef cROUNDS
#define cROUNDS 2
#endif
#ifndef dROUNDS
#define dROUNDS 4
#endif

IREE_API_EXPORT iree_status_t iree_vm_buffer_hash(
    const iree_vm_buffer_t* source_buffer, iree_host_size_t source_offset,
    iree_host_size_t length, int64_t* out_result) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(source_buffer);

  // Get the byte span for the source data.
  iree_const_byte_span_t source_span = iree_const_byte_span_empty();
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_vm_buffer_map_ro(source_buffer, source_offset, length, 1,
                                &source_span));
  const uint8_t* source = source_span.data;
  const uint8_t* end = source + source_span.data_length -
                       (source_span.data_length % sizeof(uint64_t));
  const int left = source_span.data_length & 7;
  uint64_t hash = ((uint64_t)source_span.data_length) << 56;

  // Using key = 0x000102030405060708090a0b0c0d0e0f
  uint64_t v0 = UINT64_C(0x736f6d6570736575 ^ 0x0706050403020100);
  uint64_t v1 = UINT64_C(0x646f72616e646f6d ^ 0x0f0e0d0c0b0a0908);
  uint64_t v2 = UINT64_C(0x6c7967656e657261 ^ 0x0706050403020100);
  uint64_t v3 = UINT64_C(0x7465646279746573 ^ 0x0f0e0d0c0b0a0908);
  uint64_t m;

  for (; source != end; source += 8) {
    m = iree_unaligned_load_le_u64((const uint64_t*)source);
    v3 ^= m;
    for (int i = 0; i < cROUNDS; ++i) {
      SIPROUND(v0, v1, v2, v3);
    }
    v0 ^= m;
  }

  uint64_t tmp = 0;
  for (int l = left; l > 0; --l) {
    tmp = tmp << 8;
    tmp |= (uint64_t)source[l - 1];
  }
  hash |= tmp;
  v3 ^= hash;

  for (int i = 0; i < cROUNDS; ++i) {
    SIPROUND(v0, v1, v2, v3);
  }

  v0 ^= hash;
  v2 ^= 0xff;

  for (int i = 0; i < dROUNDS; ++i) {
    SIPROUND(v0, v1, v2, v3);
  }

  hash = v0 ^ v1 ^ v2 ^ v3;
  *out_result = hash;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_vm_buffer_register_types(iree_vm_instance_t* instance) {
  static const iree_vm_ref_type_descriptor_t descriptor = {
      .destroy = iree_vm_buffer_destroy,
      .type_name = IREE_SVL("vm.buffer"),
      .offsetof_counter = offsetof(iree_vm_buffer_t, ref_object.counter) /
                          IREE_VM_REF_COUNTER_ALIGNMENT,
  };
  return iree_vm_instance_register_type(instance, &descriptor,
                                        &iree_vm_buffer_registration);
}

iree_status_t iree_vm_buffer_resolve_types(iree_vm_instance_t* instance) {
  iree_vm_buffer_registration =
      iree_vm_instance_lookup_type(instance, IREE_SV("vm.buffer"));
  return iree_vm_buffer_registration
             ? iree_ok_status()
             : iree_make_status(
                   IREE_STATUS_INTERNAL,
                   "VM type `vm.buffer` not registered with the instance");
}
