// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/base/internal/math.h"
#include "iree/vm/api.h"
#include "iree/vm/bytecode/disassembler.h"
#include "iree/vm/bytecode/dispatch_util.h"
#include "iree/vm/bytecode/module_impl.h"
#include "iree/vm/ops.h"
#include "iree/vm/stack_internal.h"

//===----------------------------------------------------------------------===//
// Ref register debug checking
//===----------------------------------------------------------------------===//

#if defined(IREE_VM_REF_DEBUG_MOVE)
#define IREE_VM_ISA_DISPATCH_REF_DEBUG_CHECK(ptr)        \
  IREE_ASSERT_NE((ptr)->type, IREE_VM_REF_TYPE_POISONED, \
                 "use-after-move: ref register accessed after move")
#else
#define IREE_VM_ISA_DISPATCH_REF_DEBUG_CHECK(ptr) ((void)0)
#endif  // IREE_VM_REF_DEBUG_MOVE

//===----------------------------------------------------------------------===//
// Register remapping/branch utilities
//===----------------------------------------------------------------------===//

// Remaps registers from a source set to a destination set within the same stack
// frame. This is a way to perform a conditional multi-mov sequence instead of
// requiring the additional bytecode representation of the conditional movs.
//
// This assumes that the remapping list is properly ordered such that there are
// no swapping hazards (such as 0->1,1->0). The register allocator in the
// compiler should ensure this is the case when it can occur.
static void iree_vm_bytecode_dispatch_remap_branch_registers(
    int32_t* IREE_RESTRICT regs_i32, iree_vm_ref_t* IREE_RESTRICT regs_ref,
    const iree_vm_register_remap_list_t* IREE_RESTRICT remap_list) {
  for (int i = 0; i < remap_list->size; ++i) {
    // TODO(benvanik): change encoding to avoid this branching.
    // Could write two arrays: one for prims and one for refs.
    uint16_t src_reg = remap_list->pairs[i].src_reg;
    uint16_t dst_reg = remap_list->pairs[i].dst_reg;
    if (src_reg & IREE_VM_ISA_REF_REGISTER_TYPE_BIT) {
      iree_vm_ref_retain_or_move(
          src_reg & IREE_VM_ISA_REF_REGISTER_MOVE_BIT,
          &regs_ref[src_reg & IREE_VM_ISA_REF_REGISTER_MASK],
          &regs_ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
    } else {
      regs_i32[dst_reg] = regs_i32[src_reg];
    }
  }
}

static inline iree_vm_source_offset_t iree_vm_bytecode_dispatch_branch_to(
    int32_t* IREE_RESTRICT regs_i32, iree_vm_ref_t* IREE_RESTRICT regs_ref,
    iree_vm_source_offset_t target_pc,
    const iree_vm_register_remap_list_t* IREE_RESTRICT remap_list,
    iree_vm_source_offset_t pc_delta) {
  if (IREE_UNLIKELY(remap_list->size > 0)) {
    iree_vm_bytecode_dispatch_remap_branch_registers(regs_i32, regs_ref,
                                                     remap_list);
  }
  return target_pc + pc_delta;
}

static inline iree_vm_source_offset_t iree_vm_bytecode_dispatch_branch_to_block(
    int32_t* IREE_RESTRICT regs_i32, iree_vm_ref_t* IREE_RESTRICT regs_ref,
    iree_vm_source_offset_t block_pc,
    const iree_vm_register_remap_list_t* IREE_RESTRICT remap_list) {
  return iree_vm_bytecode_dispatch_branch_to(
      regs_i32, regs_ref, block_pc, remap_list, IREE_VM_BLOCK_MARKER_SIZE);
}

// Discards ref registers in the list if they are marked move.
// This can be used to eagerly release resources we don't need and reduces
// memory consumption if used effectively prior to yields/waits.
static void iree_vm_bytecode_dispatch_discard_registers(
    iree_vm_ref_t* IREE_RESTRICT regs_ref,
    const iree_vm_register_list_t* IREE_RESTRICT reg_list) {
  for (int i = 0; i < reg_list->size; ++i) {
    // TODO(benvanik): change encoding to avoid this branching.
    uint16_t reg = reg_list->registers[i];
    if ((reg & (IREE_VM_ISA_REF_REGISTER_TYPE_BIT |
                IREE_VM_ISA_REF_REGISTER_MOVE_BIT)) ==
        (IREE_VM_ISA_REF_REGISTER_TYPE_BIT |
         IREE_VM_ISA_REF_REGISTER_MOVE_BIT)) {
      iree_vm_ref_release(&regs_ref[reg & IREE_VM_ISA_REF_REGISTER_MASK]);
    }
  }
}

//===----------------------------------------------------------------------===//
// Stack management
//===----------------------------------------------------------------------===//

static inline iree_vm_registers_t iree_vm_bytecode_get_register_storage(
    iree_vm_stack_frame_t* frame) {
  const iree_vm_bytecode_frame_storage_t* stack_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(frame);
  return (iree_vm_registers_t){
      .i32 = (int32_t*)((uintptr_t)stack_storage +
                        stack_storage->i32_register_offset),
      .ref = (iree_vm_ref_t*)((uintptr_t)stack_storage +
                              stack_storage->ref_register_offset),
  };
}

// Releases any remaining refs held in the frame storage.
// On success paths (result_code == OK), the compiler guarantees all refs are
// explicitly released via MOVE bits and vm.discard.refs, so we can skip this.
// On error/unwind paths (result_code != OK), we need to release remaining refs.
// The result_code is initialized to UNKNOWN and only set to OK on successful
// return - frames that error or get unwound retain the non-OK value.
static void iree_vm_bytecode_stack_frame_cleanup(iree_vm_stack_frame_t* frame) {
  const iree_vm_bytecode_frame_storage_t* stack_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(frame);

  // On success paths (result_code == OK), the compiler guarantees all refs
  // are explicitly released. Skip the cleanup loop.
  if (IREE_LIKELY(stack_storage->result_code == IREE_STATUS_OK)) {
#if defined(IREE_VM_REF_DEBUG_CLEAN)
    // Verify compiler guarantee: all refs should be NULL on success path.
    iree_vm_ref_t* refs = (iree_vm_ref_t*)((uintptr_t)stack_storage +
                                           stack_storage->ref_register_offset);
    for (uint16_t i = 0; i < stack_storage->ref_register_count; ++i) {
#if defined(IREE_VM_REF_DEBUG_MOVE)
      if (refs[i].type == IREE_VM_REF_TYPE_POISONED) {
        // Ignore debug sentinels.
        continue;
      }
#endif  // IREE_VM_REF_DEBUG_MOVE
      if (refs[i].ptr) {
        iree_string_view_t func_name = iree_vm_function_name(&frame->function);
        fprintf(stderr, "DEBUG: ref r%d not zeroed in %.*s (ptr=%p, type=%d)\n",
                i, (int)func_name.size, func_name.data, refs[i].ptr,
                (int)refs[i].type);
        fflush(stderr);
      }
      IREE_ASSERT(!refs[i].ptr,
                  "ref register %d not zeroed on success path - "
                  "compiler bug in ref lifetime management",
                  i);
    }
#endif  // IREE_VM_REF_DEBUG_CLEAN
    return;
  }

  // Error/unwind path: release all remaining refs. This handles:
  // - Frames that explicitly errored (vm.fail, import failures)
  // - Frames that were unwound due to callee errors (result_code == UNKNOWN)
  iree_vm_ref_t* refs = (iree_vm_ref_t*)((uintptr_t)stack_storage +
                                         stack_storage->ref_register_offset);
  for (uint16_t i = 0; i < stack_storage->ref_register_count; ++i) {
    iree_vm_ref_t* ref = &refs[i];
    if (ref->ptr) {
      iree_vm_ref_release(ref);
    }
  }
}

static iree_status_t iree_vm_bytecode_function_enter(
    iree_vm_stack_t* stack, const iree_vm_function_t function,
    iree_string_view_t cconv_results,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_callee_frame,
    iree_vm_registers_t* out_callee_registers) {
  iree_vm_bytecode_module_t* module =
      (iree_vm_bytecode_module_t*)function.module->self;
  if (IREE_UNLIKELY(function.ordinal >= module->function_descriptor_count)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "import ordinal out of range");
  }
  const iree_vm_FunctionDescriptor_t* target_descriptor =
      &module->function_descriptor_table[function.ordinal];

  // We first compute the frame size of the callee and the masks we'll use to
  // bounds check register access. This lets us allocate the entire frame
  // (header, frame, and register storage) as a single pointer bump below.

  // We've verified all register storage prior to execution.
  uint32_t i32_register_count = target_descriptor->i32_register_count;
  uint32_t ref_register_count = target_descriptor->ref_register_count;
  IREE_ASSERT_LE(i32_register_count, IREE_VM_ISA_I32_REGISTER_MASK);
  IREE_ASSERT_LE(ref_register_count, IREE_VM_ISA_REF_REGISTER_MASK);

  // We need to align the ref register start to the natural machine
  // alignment in case the compiler is expecting that (it makes it easier to
  // debug too).
  iree_host_size_t header_size =
      iree_host_align(sizeof(iree_vm_bytecode_frame_storage_t), 16);
  iree_host_size_t i32_register_size =
      iree_host_align(i32_register_count * sizeof(int32_t), 16);
  iree_host_size_t ref_register_size =
      iree_host_align(ref_register_count * sizeof(iree_vm_ref_t), 16);
  iree_host_size_t frame_size =
      header_size + i32_register_size + ref_register_size;
  IREE_ASSERT_ALIGNED(frame_size, sizeof(iree_max_align_t));

  // Enter function and allocate stack frame storage.
  IREE_RETURN_IF_ERROR(iree_vm_stack_function_enter(
      stack, &function, IREE_VM_STACK_FRAME_BYTECODE, frame_size,
      iree_vm_bytecode_stack_frame_cleanup, out_callee_frame));

  // Stash metadata and compute register pointers.
  iree_vm_bytecode_frame_storage_t* stack_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          *out_callee_frame);
  stack_storage->cconv_results = cconv_results;
  stack_storage->i32_register_count = i32_register_count;
  stack_storage->i32_register_offset = header_size;
  stack_storage->ref_register_count = ref_register_count;
  stack_storage->ref_register_offset = header_size + i32_register_size;

  // Initialize result_code to UNKNOWN - indicating the frame hasn't completed.
  // On successful return, this gets set to OK. On error or unwind, it stays
  // non-OK, causing cleanup to release any remaining refs.
  stack_storage->result_code = IREE_STATUS_UNKNOWN;

  *out_callee_registers =
      iree_vm_bytecode_get_register_storage(*out_callee_frame);

  return iree_ok_status();
}

// Aligns a pointer up to the given alignment.
static inline uint8_t* iree_vm_bytecode_align_ptr(uint8_t* p,
                                                  iree_host_size_t alignment) {
  return (uint8_t*)iree_host_align((uintptr_t)p, alignment);
}

// Enters an internal bytecode stack frame from an external caller.
// A new |out_callee_frame| will be pushed to the stack with storage space for
// the registers used by the function and |arguments| will be marshaled into the
// ABI-defined registers.
//
// Note that callers are expected to have matched our expectations for
// |arguments| and we don't validate that here.
static iree_status_t iree_vm_bytecode_external_enter(
    iree_vm_stack_t* stack, const iree_vm_function_t function,
    iree_string_view_t cconv_arguments, iree_byte_span_t arguments,
    iree_string_view_t cconv_results,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_callee_frame,
    iree_vm_registers_t* out_callee_registers) {
  // Enter the bytecode function and allocate registers.
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_function_enter(
      stack, function, cconv_results, out_callee_frame, out_callee_registers));

  // Marshal arguments from the ABI format to the VM registers.
  iree_vm_registers_t callee_registers = *out_callee_registers;
  uint16_t i32_reg = 0;
  uint16_t ref_reg = 0;
  const uint8_t* p = arguments.data;
  for (iree_host_size_t i = 0; i < cconv_arguments.size; ++i) {
    switch (cconv_arguments.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32: {
        uint16_t dst_reg = i32_reg++;
        memcpy(&callee_registers.i32[dst_reg], p, sizeof(int32_t));
        p += sizeof(int32_t);
      } break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64: {
        p = iree_vm_bytecode_align_ptr((uint8_t*)p, sizeof(int64_t));
        i32_reg = iree_host_align(i32_reg, 2);  // ensure aligned
        uint16_t dst_reg = i32_reg;
        i32_reg += 2;
        memcpy(&callee_registers.i32[dst_reg], p, sizeof(int64_t));
        p += sizeof(int64_t);
      } break;
      case IREE_VM_CCONV_TYPE_REF: {
        p = iree_vm_bytecode_align_ptr((uint8_t*)p,
                                       iree_alignof(iree_vm_ref_t));
        uint16_t dst_reg = ref_reg++;
        iree_vm_ref_retain(
            (iree_vm_ref_t*)p,
            &callee_registers.ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
        p += sizeof(iree_vm_ref_t);
      } break;
    }
  }

  return iree_ok_status();
}

// Leaves an internal bytecode stack frame and returns to an external caller.
// Registers will be marshaled from the |src_reg_list| to the |results| buffer.
//
// Note that callers are expected to have matched our expectations for
// |results| and we don't validate that here.
static iree_status_t iree_vm_bytecode_external_leave(
    iree_vm_stack_t* stack, iree_vm_stack_frame_t* callee_frame,
    const iree_vm_registers_t* IREE_RESTRICT callee_registers,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    iree_byte_span_t results) {
  iree_vm_bytecode_frame_storage_t* stack_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          callee_frame);

  // Marshal results from registers to the ABI results buffer.
  iree_string_view_t cconv_results = stack_storage->cconv_results;
  uint8_t* p = results.data;
  for (iree_host_size_t i = 0; i < cconv_results.size; ++i) {
    uint16_t src_reg = src_reg_list->registers[i];
    switch (cconv_results.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32: {
        memcpy(p, &callee_registers->i32[src_reg], sizeof(int32_t));
        p += sizeof(int32_t);
      } break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64: {
        p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
        memcpy(p, &callee_registers->i32[src_reg], sizeof(int64_t));
        p += sizeof(int64_t);
      } break;
      case IREE_VM_CCONV_TYPE_REF: {
        p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
        iree_vm_ref_retain_or_move(
            src_reg & IREE_VM_ISA_REF_REGISTER_MOVE_BIT,
            &callee_registers->ref[src_reg & IREE_VM_ISA_REF_REGISTER_MASK],
            (iree_vm_ref_t*)p);  // safe unaligned
        p += sizeof(iree_vm_ref_t);
      } break;
    }
  }

  // Mark successful completion - compiler guarantees all refs are released.
  stack_storage->result_code = IREE_STATUS_OK;

  // Leave and deallocate bytecode stack frame.
  return iree_vm_stack_function_leave(stack);
}

// Enters an internal bytecode stack frame from a parent bytecode frame.
// Registers in |src_reg_list| will be marshaled into the callee frame and the
// |dst_reg_list| will be stashed for use when leaving the frame.
static iree_status_t iree_vm_bytecode_internal_enter(
    iree_vm_stack_t* stack, iree_vm_module_t* module, int32_t function_ordinal,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    const iree_vm_register_list_t* IREE_RESTRICT dst_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_callee_frame,
    iree_vm_registers_t* out_callee_registers) {
  // Stash the destination register list for result values on the caller.
  iree_vm_bytecode_frame_storage_t* caller_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          iree_vm_stack_current_frame(stack));
  caller_storage->return_registers = dst_reg_list;

  // NOTE: after this call the caller registers may be invalid and need to be
  // required.
  iree_vm_function_t function;
  function.module = module;
  function.linkage = IREE_VM_FUNCTION_LINKAGE_INTERNAL;
  function.ordinal = function_ordinal;
  // Call register lists contain one entry per value, including 64-bit values.
  // Use the callee signature to determine each value's width and ABI alignment.
  iree_vm_function_signature_t signature =
      iree_vm_function_signature(&function);
  iree_string_view_t cconv_arguments;
  iree_string_view_t cconv_results;
  IREE_RETURN_IF_ERROR(iree_vm_function_call_get_cconv_fragments(
      &signature, &cconv_arguments, &cconv_results));
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_function_enter(
      stack, function, cconv_results, out_callee_frame, out_callee_registers));

  // Remaps argument/result registers from a source list in the caller/callee
  // frame to the 0-N ABI registers in the callee/caller frame.
  // This assumes that the destination stack frame registers are unused and ok
  // to overwrite directly. Each bank begins left-aligned at 0 and increments
  // per arg of its type.
  iree_vm_stack_frame_t* caller_frame = iree_vm_stack_parent_frame(stack);
  IREE_ASSERT(caller_frame);
  iree_vm_registers_t src_regs =
      iree_vm_bytecode_get_register_storage(caller_frame);
  iree_vm_registers_t* dst_regs = out_callee_registers;
  int i32_reg_offset = 0;
  int ref_reg_offset = 0;
  for (int i = 0; i < src_reg_list->size; ++i) {
    // TODO(benvanik): change encoding to avoid this branching.
    // Could write two arrays: one for prims and one for refs.
    uint16_t src_reg = src_reg_list->registers[i];
    switch (cconv_arguments.data[i]) {
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32:
        dst_regs->i32[i32_reg_offset++] = src_regs.i32[src_reg];
        break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64:
        i32_reg_offset = iree_host_align(i32_reg_offset, 2);
        memcpy(&dst_regs->i32[i32_reg_offset], &src_regs.i32[src_reg],
               sizeof(int64_t));
        i32_reg_offset += 2;
        break;
      case IREE_VM_CCONV_TYPE_REF: {
        uint16_t dst_reg = ref_reg_offset++;
        memset(&dst_regs->ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK], 0,
               sizeof(iree_vm_ref_t));
        iree_vm_ref_retain_or_move(
            src_reg & IREE_VM_ISA_REF_REGISTER_MOVE_BIT,
            &src_regs.ref[src_reg & IREE_VM_ISA_REF_REGISTER_MASK],
            &dst_regs->ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
      } break;
    }
  }

  return iree_ok_status();
}

// Leaves an internal bytecode stack frame and returns to the parent bytecode
// frame. |src_reg_list| registers will be marshaled into the dst_reg_list
// provided by the caller frame when entering.
static iree_status_t iree_vm_bytecode_internal_leave(
    iree_vm_stack_t* stack, iree_vm_stack_frame_t* callee_frame,
    const iree_vm_registers_t callee_registers,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_caller_frame,
    iree_vm_registers_t* out_caller_registers) {
  // Remaps registers from source to destination across frames.
  // Registers from the |src_regs| will be copied/moved to |dst_regs| with the
  // mappings provided by |src_reg_list| and |dst_reg_list|. It's assumed that
  // the mappings are matching by type and - in the case that they aren't -
  // things will get weird (but not crash).
  iree_vm_stack_frame_t* caller_frame = iree_vm_stack_parent_frame(stack);
  if (IREE_UNLIKELY(!caller_frame)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "unbalanced internal leave stack; stack root cannot not be internal");
  }
  iree_vm_bytecode_frame_storage_t* caller_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          caller_frame);
  const iree_vm_register_list_t* dst_reg_list =
      caller_storage->return_registers;
  IREE_ASSERT_LE(src_reg_list->size, dst_reg_list->size);
  if (IREE_UNLIKELY(src_reg_list->size > dst_reg_list->size)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "src/dst reg count mismatch on internal return");
  }
  iree_vm_registers_t caller_registers =
      iree_vm_bytecode_get_register_storage(caller_frame);
  iree_vm_bytecode_frame_storage_t* callee_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          callee_frame);
  iree_string_view_t cconv_results = callee_storage->cconv_results;
  for (int i = 0; i < src_reg_list->size; ++i) {
    // TODO(benvanik): change encoding to avoid this branching.
    // Could write two arrays: one for prims and one for refs.
    uint16_t src_reg = src_reg_list->registers[i];
    uint16_t dst_reg = dst_reg_list->registers[i];
    switch (cconv_results.data[i]) {
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32:
        caller_registers.i32[dst_reg] = callee_registers.i32[src_reg];
        break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64:
        memcpy(&caller_registers.i32[dst_reg], &callee_registers.i32[src_reg],
               sizeof(int64_t));
        break;
      case IREE_VM_CCONV_TYPE_REF:
        iree_vm_ref_retain_or_move(
            src_reg & IREE_VM_ISA_REF_REGISTER_MOVE_BIT,
            &callee_registers.ref[src_reg & IREE_VM_ISA_REF_REGISTER_MASK],
            &caller_registers.ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
        break;
    }
  }
  // Clear return_registers so it's not misinterpreted as resume state by
  // subsequent yieldable import calls in the caller frame.
  caller_storage->return_registers = NULL;

  // Mark successful completion - compiler guarantees all refs are released.
  callee_storage->result_code = IREE_STATUS_OK;

  // Leave and deallocate bytecode stack frame.
  *out_caller_frame = caller_frame;
  *out_caller_registers = caller_registers;
  return iree_vm_stack_function_leave(stack);
}

// Populates an import call arguments ABI storage struct by sourcing registers
// from the |caller_registers| register file based on the |cconv_arguments| and
// the specified |src_reg_list|. If the call is variadic the provided
// |segment_size_list| is used to iterate over the available registers.
// |storage| must be allocated to at least the size as calculated by
// iree_vm_function_call_compute_cconv_fragment_size.
static void iree_vm_bytecode_populate_import_cconv_arguments(
    iree_string_view_t cconv_arguments,
    const iree_vm_registers_t caller_registers,
    const iree_vm_register_list_t* IREE_RESTRICT segment_size_list,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    iree_byte_span_t storage) {
  uint8_t* IREE_RESTRICT p = storage.data;
  for (iree_host_size_t i = 0, seg_i = 0, reg_i = 0; i < cconv_arguments.size;
       ++i, ++seg_i) {
    switch (cconv_arguments.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32: {
        memcpy(p, &caller_registers.i32[src_reg_list->registers[reg_i++]],
               sizeof(int32_t));
        p += sizeof(int32_t);
      } break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64: {
        p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
        memcpy(p, &caller_registers.i32[src_reg_list->registers[reg_i++]],
               sizeof(int64_t));
        p += sizeof(int64_t);
      } break;
      case IREE_VM_CCONV_TYPE_REF: {
        p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
        uint16_t src_reg = src_reg_list->registers[reg_i++];
        iree_vm_ref_retain_or_move(
            src_reg & IREE_VM_ISA_REF_REGISTER_MOVE_BIT,
            &caller_registers.ref[src_reg & IREE_VM_ISA_REF_REGISTER_MASK],
            (iree_vm_ref_t*)p);  // safe unaligned
        p += sizeof(iree_vm_ref_t);
      } break;
      case IREE_VM_CCONV_TYPE_SPAN_START: {
        IREE_ASSERT(segment_size_list);
        int32_t span_count = segment_size_list->registers[seg_i];
        memcpy(p, &span_count, sizeof(int32_t));
        p += sizeof(int32_t);
        if (!span_count) {
          // No items; skip the span.
          do {
            ++i;
          } while (i < cconv_arguments.size &&
                   cconv_arguments.data[i] != IREE_VM_CCONV_TYPE_SPAN_END);
          continue;
        }
        // Compute span element alignment by scanning the element types.
        iree_host_size_t span_max_alignment = sizeof(int32_t);
        for (iree_host_size_t scan_i = i + 1;
             scan_i < cconv_arguments.size &&
             cconv_arguments.data[scan_i] != IREE_VM_CCONV_TYPE_SPAN_END;
             ++scan_i) {
          switch (cconv_arguments.data[scan_i]) {
            case IREE_VM_CCONV_TYPE_I64:
            case IREE_VM_CCONV_TYPE_F64:
              if (sizeof(int64_t) > span_max_alignment) {
                span_max_alignment = sizeof(int64_t);
              }
              break;
            case IREE_VM_CCONV_TYPE_REF:
              if (iree_alignof(iree_vm_ref_t) > span_max_alignment) {
                span_max_alignment = iree_alignof(iree_vm_ref_t);
              }
              break;
          }
        }
        // Align to span element alignment before writing span elements.
        p = iree_vm_bytecode_align_ptr(p, span_max_alignment);
        iree_host_size_t span_start_i = i + 1;
        for (int32_t j = 0; j < span_count; ++j) {
          for (i = span_start_i;
               i < cconv_arguments.size &&
               cconv_arguments.data[i] != IREE_VM_CCONV_TYPE_SPAN_END;
               ++i) {
            // TODO(benvanik): share with switch above.
            switch (cconv_arguments.data[i]) {
              case IREE_VM_CCONV_TYPE_VOID:
                break;
              case IREE_VM_CCONV_TYPE_I32:
              case IREE_VM_CCONV_TYPE_F32: {
                memcpy(p,
                       &caller_registers.i32[src_reg_list->registers[reg_i++]],
                       sizeof(int32_t));
                p += sizeof(int32_t);
              } break;
              case IREE_VM_CCONV_TYPE_I64:
              case IREE_VM_CCONV_TYPE_F64: {
                p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
                memcpy(p,
                       &caller_registers.i32[src_reg_list->registers[reg_i++]],
                       sizeof(int64_t));
                p += sizeof(int64_t);
              } break;
              case IREE_VM_CCONV_TYPE_REF: {
                p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
                uint16_t src_reg = src_reg_list->registers[reg_i++];
                iree_vm_ref_retain_or_move(
                    src_reg & IREE_VM_ISA_REF_REGISTER_MOVE_BIT,
                    &caller_registers
                         .ref[src_reg & IREE_VM_ISA_REF_REGISTER_MASK],
                    (iree_vm_ref_t*)p);  // safe unaligned
                p += sizeof(iree_vm_ref_t);
              } break;
            }
          }
        }
      } break;
    }
  }
}

// Releases all refs in an import call argument buffer.
// This must be called after the import returns to clean up retained refs.
static void iree_vm_bytecode_release_import_cconv_arguments(
    iree_string_view_t cconv_arguments,
    const iree_vm_register_list_t* IREE_RESTRICT segment_size_list,
    iree_byte_span_t storage) {
  uint8_t* IREE_RESTRICT p = storage.data;
  for (iree_host_size_t i = 0, seg_i = 0; i < cconv_arguments.size;
       ++i, ++seg_i) {
    switch (cconv_arguments.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32:
        p += sizeof(int32_t);
        break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64:
        p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
        p += sizeof(int64_t);
        break;
      case IREE_VM_CCONV_TYPE_REF:
        p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
        iree_vm_ref_release((iree_vm_ref_t*)p);
        p += sizeof(iree_vm_ref_t);
        break;
      case IREE_VM_CCONV_TYPE_SPAN_START: {
        IREE_ASSERT(segment_size_list);
        int32_t span_count = segment_size_list->registers[seg_i];
        p += sizeof(int32_t);
        if (!span_count) {
          do {
            ++i;
          } while (i < cconv_arguments.size &&
                   cconv_arguments.data[i] != IREE_VM_CCONV_TYPE_SPAN_END);
          continue;
        }
        // Compute span element alignment by scanning the element types.
        iree_host_size_t span_max_alignment = sizeof(int32_t);
        for (iree_host_size_t scan_i = i + 1;
             scan_i < cconv_arguments.size &&
             cconv_arguments.data[scan_i] != IREE_VM_CCONV_TYPE_SPAN_END;
             ++scan_i) {
          switch (cconv_arguments.data[scan_i]) {
            case IREE_VM_CCONV_TYPE_I64:
            case IREE_VM_CCONV_TYPE_F64:
              if (sizeof(int64_t) > span_max_alignment) {
                span_max_alignment = sizeof(int64_t);
              }
              break;
            case IREE_VM_CCONV_TYPE_REF:
              if (iree_alignof(iree_vm_ref_t) > span_max_alignment) {
                span_max_alignment = iree_alignof(iree_vm_ref_t);
              }
              break;
          }
        }
        // Align to span element alignment before reading span elements.
        p = iree_vm_bytecode_align_ptr(p, span_max_alignment);
        iree_host_size_t span_start_i = i + 1;
        for (int32_t j = 0; j < span_count; ++j) {
          for (i = span_start_i;
               i < cconv_arguments.size &&
               cconv_arguments.data[i] != IREE_VM_CCONV_TYPE_SPAN_END;
               ++i) {
            switch (cconv_arguments.data[i]) {
              case IREE_VM_CCONV_TYPE_VOID:
                break;
              case IREE_VM_CCONV_TYPE_I32:
              case IREE_VM_CCONV_TYPE_F32:
                p += sizeof(int32_t);
                break;
              case IREE_VM_CCONV_TYPE_I64:
              case IREE_VM_CCONV_TYPE_F64:
                p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
                p += sizeof(int64_t);
                break;
              case IREE_VM_CCONV_TYPE_REF:
                p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
                iree_vm_ref_release((iree_vm_ref_t*)p);
                p += sizeof(iree_vm_ref_t);
                break;
            }
          }
        }
      } break;
    }
  }
}

// Issues a populated import call and marshals the results into |dst_reg_list|.
// After the call completes, releases any refs in the argument buffer.
static iree_status_t iree_vm_bytecode_issue_import_call(
    iree_vm_stack_t* stack, const iree_vm_function_call_t call,
    iree_string_view_t cconv_arguments,
    const iree_vm_register_list_t* IREE_RESTRICT segment_size_list,
    iree_string_view_t cconv_results,
    const iree_vm_register_list_t* IREE_RESTRICT dst_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_caller_frame,
    iree_vm_registers_t* out_caller_registers) {
  // Call external function.
  iree_status_t call_status =
      call.function.module->begin_call(call.function.module->self, stack, call);

  // Release refs in argument buffer regardless of call status.
  // The import borrows these refs during execution but we own them.
  iree_vm_bytecode_release_import_cconv_arguments(
      cconv_arguments, segment_size_list, call.arguments);

  if (iree_status_is_deferred(call_status)) {
    if (!iree_byte_span_is_empty(call.results)) {
      iree_status_ignore(call_status);
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "yield in imports with results not supported");
    }
    return call_status;  // deferred for future resume
  } else if (IREE_UNLIKELY(!iree_status_is_ok(call_status))) {
    // TODO(benvanik): set execution result to failure/capture stack.
    return iree_status_annotate(call_status,
                                iree_make_cstring_view("while calling import"));
  }

  // NOTE: this synchronous call path requires the import to complete without
  // yielding. Functions that may yield must use vm.call.yieldable, which has
  // its own path that handles DEFERRED status and frame pointer revalidation.
  *out_caller_frame = iree_vm_stack_current_frame(stack);
  *out_caller_registers =
      iree_vm_bytecode_get_register_storage(*out_caller_frame);

  // Marshal outputs from the ABI results buffer to registers.
  iree_vm_registers_t caller_registers = *out_caller_registers;
  uint8_t* IREE_RESTRICT p = call.results.data;
  for (iree_host_size_t i = 0; i < cconv_results.size && i < dst_reg_list->size;
       ++i) {
    uint16_t dst_reg = dst_reg_list->registers[i];
    switch (cconv_results.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32:
        memcpy(&caller_registers.i32[dst_reg], p, sizeof(int32_t));
        p += sizeof(int32_t);
        break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64:
        p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
        memcpy(&caller_registers.i32[dst_reg], p, sizeof(int64_t));
        p += sizeof(int64_t);
        break;
      case IREE_VM_CCONV_TYPE_REF:
        p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
        iree_vm_ref_move(
            (iree_vm_ref_t*)p,  // safe unaligned
            &caller_registers.ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
        p += sizeof(iree_vm_ref_t);
        break;
    }
  }

  return iree_ok_status();
}

// Verifies that the requested import is valid and returns its table entry.
static iree_status_t iree_vm_bytecode_verify_import(
    iree_vm_stack_t* stack, const iree_vm_bytecode_module_state_t* module_state,
    uint32_t import_ordinal, const iree_vm_bytecode_import_t** out_import) {
  *out_import = NULL;

  // Ordinal has been checked as in-bounds during verification.
  import_ordinal = iree_vm_isa_function_ordinal_as_import(import_ordinal);
  IREE_ASSERT(import_ordinal < module_state->import_count);

  const iree_vm_bytecode_import_t* import =
      &module_state->import_table[import_ordinal];
  if (!import->function.module) {
#if IREE_STATUS_MODE
    iree_vm_function_t decl_function;
    IREE_RETURN_IF_ERROR(iree_vm_module_lookup_function_by_ordinal(
        iree_vm_stack_current_frame(stack)->function.module,
        IREE_VM_FUNCTION_LINKAGE_IMPORT_OPTIONAL, import_ordinal,
        &decl_function));
    iree_string_view_t import_name = iree_vm_function_name(&decl_function);
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "optional import `%.*s` (ordinal %u) not resolved",
                            (int)import_name.size, import_name.data,
                            import_ordinal);
#else
    return iree_make_status(IREE_STATUS_NOT_FOUND);
#endif  // IREE_STATUS_MODE
  }

  *out_import = import;
  return iree_ok_status();
}

// Calls an imported function from another module.
// Marshals the |src_reg_list| registers into ABI storage and results into
// |dst_reg_list|.
static iree_status_t iree_vm_bytecode_call_import(
    iree_vm_stack_t* stack, const iree_vm_bytecode_module_state_t* module_state,
    uint32_t import_ordinal, const iree_vm_registers_t caller_registers,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    const iree_vm_register_list_t* IREE_RESTRICT dst_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_caller_frame,
    iree_vm_registers_t* out_caller_registers) {
  // Prepare |call| by looking up the import information.
  const iree_vm_bytecode_import_t* import = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_verify_import(stack, module_state,
                                                      import_ordinal, &import));

  iree_vm_function_call_t call;
  memset(&call, 0, sizeof(call));
  call.function = import->function;

  // Marshal inputs from registers to the ABI arguments buffer.
  call.arguments.data_length = import->argument_buffer_size;
  call.arguments.data = iree_alloca(call.arguments.data_length);
  memset(call.arguments.data, 0, call.arguments.data_length);
  iree_vm_bytecode_populate_import_cconv_arguments(
      import->arguments, caller_registers,
      /*segment_size_list=*/NULL, src_reg_list, call.arguments);

  // Issue the call and handle results.
  call.results.data_length = import->result_buffer_size;
  call.results.data = iree_alloca(call.results.data_length);
  memset(call.results.data, 0, call.results.data_length);
  return iree_vm_bytecode_issue_import_call(
      stack, call, import->arguments, /*segment_size_list=*/NULL,
      import->results, dst_reg_list, out_caller_frame, out_caller_registers);
}

// Calls a variadic imported function from another module.
// Marshals the |src_reg_list| registers into ABI storage and results into
// |dst_reg_list|. |segment_size_list| contains the counts within each segment.
static iree_status_t iree_vm_bytecode_call_import_variadic(
    iree_vm_stack_t* stack, const iree_vm_bytecode_module_state_t* module_state,
    uint32_t import_ordinal, const iree_vm_registers_t caller_registers,
    const iree_vm_register_list_t* IREE_RESTRICT segment_size_list,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    const iree_vm_register_list_t* IREE_RESTRICT dst_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_caller_frame,
    iree_vm_registers_t* out_caller_registers) {
  // Prepare |call| by looking up the import information.
  const iree_vm_bytecode_import_t* import = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_verify_import(stack, module_state,
                                                      import_ordinal, &import));

  iree_vm_function_call_t call;
  memset(&call, 0, sizeof(call));
  call.function = import->function;

  // Allocate ABI argument/result storage taking into account the variadic
  // segments.
  IREE_RETURN_IF_ERROR(iree_vm_function_call_compute_cconv_fragment_size(
      import->arguments, segment_size_list, &call.arguments.data_length));
  call.arguments.data = iree_alloca(call.arguments.data_length);
  memset(call.arguments.data, 0, call.arguments.data_length);

  // Marshal inputs from registers to the ABI arguments buffer.
  iree_vm_bytecode_populate_import_cconv_arguments(
      import->arguments, caller_registers, segment_size_list, src_reg_list,
      call.arguments);

  // Issue the call and handle results.
  call.results.data_length = import->result_buffer_size;
  call.results.data = iree_alloca(call.results.data_length);
  memset(call.results.data, 0, call.results.data_length);
  return iree_vm_bytecode_issue_import_call(
      stack, call, import->arguments, segment_size_list, import->results,
      dst_reg_list, out_caller_frame, out_caller_registers);
}

// Finds a caller again after an import may have relocated the stack. Its depth
// remains stable while native and wait frames are pushed or popped above it.
static iree_vm_stack_frame_t* iree_vm_bytecode_find_frame_at_depth(
    iree_vm_stack_t* stack, uint32_t depth) {
  iree_vm_stack_frame_t* frame = iree_vm_stack_top(stack);
  while (frame && frame->depth > depth) {
    frame = iree_vm_stack_frame_parent(frame);
  }
  return frame && frame->depth == depth ? frame : NULL;
}

// Issues a yieldable import call that supports deferral with results.
// Uses frame->return_registers to track begin vs resume state:
//   - NULL: Fresh call, will call begin_call and set return_registers
//   - Non-NULL: Resume, will call resume_call
// On DEFERRED: returns DEFERRED (PC should be set to re-execute instruction).
// On OK: copies results to dst_reg_list, clears return_registers, returns OK.
static iree_status_t iree_vm_bytecode_call_import_yieldable(
    iree_vm_stack_t* stack, iree_vm_stack_frame_t* caller_frame,
    const iree_vm_bytecode_module_state_t* module_state,
    uint32_t import_ordinal, const iree_vm_registers_t caller_registers,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    const iree_vm_register_list_t* IREE_RESTRICT dst_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_caller_frame,
    iree_vm_registers_t* out_caller_registers) {
  // Get frame storage to check/set return_registers for begin/resume tracking.
  // NOTE: We must use the passed-in caller_frame, not
  // iree_vm_stack_current_frame, because on resume the native import's frame is
  // still on top of the stack.
  iree_vm_bytecode_frame_storage_t* frame_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          caller_frame);
  uint32_t caller_depth = caller_frame->depth;

  // Prepare |call| by looking up the import information.
  const iree_vm_bytecode_import_t* import = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_verify_import(stack, module_state,
                                                      import_ordinal, &import));

  iree_vm_function_call_t call;
  memset(&call, 0, sizeof(call));
  call.function = import->function;

  // Allocate result buffer (fresh each call via alloca).
  call.results.data_length = import->result_buffer_size;
  call.results.data = iree_alloca(call.results.data_length);
  memset(call.results.data, 0, call.results.data_length);

  iree_status_t call_status = iree_ok_status();
  if (frame_storage->return_registers == NULL) {
    // Fresh call: marshal arguments and call begin_call.
    frame_storage->return_registers = dst_reg_list;

    call.arguments.data_length = import->argument_buffer_size;
    call.arguments.data = iree_alloca(call.arguments.data_length);
    memset(call.arguments.data, 0, call.arguments.data_length);
    iree_vm_bytecode_populate_import_cconv_arguments(
        import->arguments, caller_registers,
        /*segment_size_list=*/NULL, src_reg_list, call.arguments);

    call_status = call.function.module->begin_call(call.function.module->self,
                                                   stack, call);

    // Release refs in argument buffer regardless of call status.
    iree_vm_bytecode_release_import_cconv_arguments(
        import->arguments, /*segment_size_list=*/NULL, call.arguments);
  } else {
    // Resume: import already has arguments, just need results buffer.
    call_status = call.function.module->resume_call(call.function.module->self,
                                                    stack, call.results);
  }

  caller_frame = iree_vm_bytecode_find_frame_at_depth(stack, caller_depth);
  if (IREE_UNLIKELY(!caller_frame)) {
    iree_status_ignore(call_status);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "yieldable import removed its caller frame");
  }
  *out_caller_frame = caller_frame;
  frame_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          caller_frame);
  if (iree_status_is_deferred(call_status)) {
    // Still waiting - return_registers stays set for next resume.
    return call_status;
  } else if (IREE_UNLIKELY(!iree_status_is_ok(call_status))) {
    frame_storage->return_registers = NULL;  // Clear on error.
    return iree_status_annotate(call_status,
                                iree_make_cstring_view("while calling import"));
  }

  // Call completed. Update registers from the possibly relocated caller.
  *out_caller_registers = iree_vm_bytecode_get_register_storage(caller_frame);

  // Get dst_reg_list from return_registers.
  dst_reg_list = frame_storage->return_registers;
  frame_storage->return_registers = NULL;  // Clear for next call.

  // Marshal outputs from the ABI results buffer to registers.
  iree_vm_registers_t regs = *out_caller_registers;
  uint8_t* IREE_RESTRICT p = call.results.data;
  iree_string_view_t cconv_results = import->results;
  for (iree_host_size_t i = 0; i < cconv_results.size && i < dst_reg_list->size;
       ++i) {
    uint16_t dst_reg = dst_reg_list->registers[i];
    switch (cconv_results.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32:
        memcpy(&regs.i32[dst_reg], p, sizeof(int32_t));
        p += sizeof(int32_t);
        break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64:
        p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
        memcpy(&regs.i32[dst_reg], p, sizeof(int64_t));
        p += sizeof(int64_t);
        break;
      case IREE_VM_CCONV_TYPE_REF:
        p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
        iree_vm_ref_move((iree_vm_ref_t*)p,
                         &regs.ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
        p += sizeof(iree_vm_ref_t);
        break;
    }
  }

  return iree_ok_status();
}

// Issues a variadic yieldable import call that supports deferral with results.
// Combines variadic argument handling with yieldable begin/resume semantics.
// Uses frame->return_registers to track begin vs resume state:
//   - NULL: Fresh call, will call begin_call and set return_registers
//   - Non-NULL: Resume, will call resume_call
// On DEFERRED: returns DEFERRED (PC should be set to re-execute instruction).
// On OK: copies results to dst_reg_list, clears return_registers, returns OK.
static iree_status_t iree_vm_bytecode_call_import_variadic_yieldable(
    iree_vm_stack_t* stack, iree_vm_stack_frame_t* caller_frame,
    const iree_vm_bytecode_module_state_t* module_state,
    uint32_t import_ordinal, const iree_vm_registers_t caller_registers,
    const iree_vm_register_list_t* IREE_RESTRICT segment_size_list,
    const iree_vm_register_list_t* IREE_RESTRICT src_reg_list,
    const iree_vm_register_list_t* IREE_RESTRICT dst_reg_list,
    iree_vm_stack_frame_t * IREE_RESTRICT * out_caller_frame,
    iree_vm_registers_t* out_caller_registers) {
  // Get frame storage to check/set return_registers for begin/resume tracking.
  // NOTE: We must use the passed-in caller_frame, not
  // iree_vm_stack_current_frame, because on resume the native import's frame is
  // still on top of the stack.
  iree_vm_bytecode_frame_storage_t* frame_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          caller_frame);
  uint32_t caller_depth = caller_frame->depth;

  // Prepare |call| by looking up the import information.
  const iree_vm_bytecode_import_t* import = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_verify_import(stack, module_state,
                                                      import_ordinal, &import));

  iree_vm_function_call_t call;
  memset(&call, 0, sizeof(call));
  call.function = import->function;

  // Allocate result buffer (fresh each call via alloca).
  call.results.data_length = import->result_buffer_size;
  call.results.data = iree_alloca(call.results.data_length);
  memset(call.results.data, 0, call.results.data_length);

  iree_status_t call_status = iree_ok_status();
  if (frame_storage->return_registers == NULL) {
    // Fresh call: compute variadic argument size and marshal, then begin_call.
    frame_storage->return_registers = dst_reg_list;

    IREE_RETURN_IF_ERROR(iree_vm_function_call_compute_cconv_fragment_size(
        import->arguments, segment_size_list, &call.arguments.data_length));
    call.arguments.data = iree_alloca(call.arguments.data_length);
    memset(call.arguments.data, 0, call.arguments.data_length);
    iree_vm_bytecode_populate_import_cconv_arguments(
        import->arguments, caller_registers, segment_size_list, src_reg_list,
        call.arguments);

    call_status = call.function.module->begin_call(call.function.module->self,
                                                   stack, call);

    // Release refs in argument buffer regardless of call status.
    iree_vm_bytecode_release_import_cconv_arguments(
        import->arguments, segment_size_list, call.arguments);
  } else {
    // Resume: import already has arguments, just need results buffer.
    call_status = call.function.module->resume_call(call.function.module->self,
                                                    stack, call.results);
  }

  caller_frame = iree_vm_bytecode_find_frame_at_depth(stack, caller_depth);
  if (IREE_UNLIKELY(!caller_frame)) {
    iree_status_ignore(call_status);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "yieldable import removed its caller frame");
  }
  *out_caller_frame = caller_frame;
  frame_storage =
      (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
          caller_frame);
  if (iree_status_is_deferred(call_status)) {
    // Still waiting - return_registers stays set for next resume.
    return call_status;
  } else if (IREE_UNLIKELY(!iree_status_is_ok(call_status))) {
    frame_storage->return_registers = NULL;  // Clear on error.
    return iree_status_annotate(
        call_status, iree_make_cstring_view("while calling variadic import"));
  }

  // Call completed. Update registers from the possibly relocated caller.
  *out_caller_registers = iree_vm_bytecode_get_register_storage(caller_frame);

  // Get dst_reg_list from return_registers.
  dst_reg_list = frame_storage->return_registers;
  frame_storage->return_registers = NULL;  // Clear for next call.

  // Marshal outputs from the ABI results buffer to registers.
  iree_vm_registers_t regs = *out_caller_registers;
  uint8_t* IREE_RESTRICT p = call.results.data;
  iree_string_view_t cconv_results = import->results;
  for (iree_host_size_t i = 0; i < cconv_results.size && i < dst_reg_list->size;
       ++i) {
    uint16_t dst_reg = dst_reg_list->registers[i];
    switch (cconv_results.data[i]) {
      case IREE_VM_CCONV_TYPE_VOID:
        break;
      case IREE_VM_CCONV_TYPE_I32:
      case IREE_VM_CCONV_TYPE_F32:
        memcpy(&regs.i32[dst_reg], p, sizeof(int32_t));
        p += sizeof(int32_t);
        break;
      case IREE_VM_CCONV_TYPE_I64:
      case IREE_VM_CCONV_TYPE_F64:
        p = iree_vm_bytecode_align_ptr(p, sizeof(int64_t));
        memcpy(&regs.i32[dst_reg], p, sizeof(int64_t));
        p += sizeof(int64_t);
        break;
      case IREE_VM_CCONV_TYPE_REF:
        p = iree_vm_bytecode_align_ptr(p, iree_alignof(iree_vm_ref_t));
        iree_vm_ref_move((iree_vm_ref_t*)p,
                         &regs.ref[dst_reg & IREE_VM_ISA_REF_REGISTER_MASK]);
        p += sizeof(iree_vm_ref_t);
        break;
    }
  }

  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Main interpreter dispatch routine
//===----------------------------------------------------------------------===//

// ISA decoding policy for dispatch.
// NOTE: dispatch assumes verified bytecode.
#define IREE_VM_ISA_BYTECODE_DATA bytecode_data
#define IREE_VM_ISA_PC pc
#define IREE_VM_ISA_REQUIRE(bytes) ((void)0)
#define IREE_VM_ISA_LOOKUP_TYPE(type_id, out_type)             \
  do {                                                         \
    (out_type) = iree_vm_map_type(module, (int32_t)(type_id)); \
  } while (0)
#include "iree/vm/bytecode/utils/isa_decoder.inl"

static iree_status_t iree_vm_bytecode_dispatch(
    iree_vm_stack_t* stack, iree_vm_bytecode_module_t* module,
    iree_vm_stack_frame_t* current_frame, iree_vm_registers_t regs,
    iree_byte_span_t call_results);

iree_status_t iree_vm_bytecode_dispatch_begin(
    iree_vm_stack_t* stack, iree_vm_bytecode_module_t* module,
    const iree_vm_function_call_t call, iree_string_view_t cconv_arguments,
    iree_string_view_t cconv_results) {
  // Enter function (as this is the initial call).
  // The callee's return will take care of storing the output registers when it
  // actually does return, either immediately or in the future via a resume.
  iree_vm_stack_frame_t* current_frame = NULL;
  iree_vm_registers_t regs;
  IREE_RETURN_IF_ERROR(iree_vm_bytecode_external_enter(
      stack, call.function, cconv_arguments, call.arguments, cconv_results,
      &current_frame, &regs));

  iree_status_t status = iree_vm_bytecode_dispatch(stack, module, current_frame,
                                                   regs, call.results);
  if (!iree_status_is_ok(status) && !iree_status_is_deferred(status)) {
    // Mark as error path so frame cleanup releases refs.
    iree_vm_bytecode_frame_storage_t* stack_storage =
        (iree_vm_bytecode_frame_storage_t*)iree_vm_stack_frame_storage(
            current_frame);
    stack_storage->result_code = iree_status_code(status);
    // Balance the external_enter on failure.
    IREE_IGNORE_ERROR(iree_vm_stack_function_leave(stack));
  }
  return status;
}

iree_status_t iree_vm_bytecode_dispatch_resume(
    iree_vm_stack_t* stack, iree_vm_bytecode_module_t* module,
    iree_byte_span_t call_results) {
  // Find the bytecode frame belonging to this module.
  // When a yieldable import yields, the native import's frame remains on top
  // of the bytecode frame. We need to find our bytecode frame to get the
  // register storage and resume dispatch. The native frame(s) will be resumed
  // by the CallYieldable handler when it re-executes.
  iree_vm_stack_frame_t* current_frame = iree_vm_stack_top(stack);
  if (IREE_UNLIKELY(!current_frame)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "no frame at top of stack to resume");
  }

  // Walk up the stack to find our bytecode frame.
  while (current_frame && current_frame->function.module->self != module) {
    current_frame = iree_vm_stack_frame_parent(current_frame);
  }
  if (IREE_UNLIKELY(!current_frame)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "no frame belonging to this module on stack");
  }

  iree_vm_registers_t regs =
      iree_vm_bytecode_get_register_storage(current_frame);
  return iree_vm_bytecode_dispatch(stack, module, current_frame, regs,
                                   call_results);
}

static iree_status_t iree_vm_bytecode_dispatch(
    iree_vm_stack_t* IREE_RESTRICT stack,
    iree_vm_bytecode_module_t* IREE_RESTRICT module,
    iree_vm_stack_frame_t* IREE_RESTRICT current_frame,
    iree_vm_registers_t regs, iree_byte_span_t call_results) {
  // When required emit the dispatch tables here referencing the labels we are
  // defining below.
  IREE_VM_ISA_DISPATCH_DEFINE_TABLES();

  // Primary dispatch state. This is our 'native stack frame' and really
  // just enough to make dereferencing common addresses (like the current
  // offset) faster. You can think of this like CPU state (like PC).
  //
  // The hope is that the compiler decides to keep these in registers (as
  // they are touched for every instruction executed). The frame will change
  // as we call into different functions.
  const iree_vm_bytecode_module_state_t* IREE_RESTRICT module_state =
      (iree_vm_bytecode_module_state_t*)current_frame->module_state;
  const uint8_t* IREE_RESTRICT bytecode_data =
      module->bytecode_data.data +
      module->function_descriptor_table[current_frame->function.ordinal]
          .bytecode_offset;

  int32_t* IREE_RESTRICT regs_i32 = regs.i32;
  IREE_BUILTIN_ASSUME_ALIGNED(regs_i32, sizeof(iree_max_align_t));
  iree_vm_ref_t* IREE_RESTRICT regs_ref = regs.ref;
  IREE_BUILTIN_ASSUME_ALIGNED(regs_ref, sizeof(iree_max_align_t));

  iree_vm_source_offset_t pc = current_frame->pc;
  IREE_VM_ISA_DISPATCH_BEGIN_CORE() {
    //===------------------------------------------------------------------===//
    // Globals
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalLoadI32, {
      IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(value);
      IREE_ASSERT(byte_offset + 4 <= module_state->rwdata_storage.data_length);
      const int32_t global_value =
          vm_global_load_i32(module_state->rwdata_storage.data, byte_offset);
      *value = global_value;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalStoreI32, {
      IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value);
      IREE_ASSERT(byte_offset + 4 <= module_state->rwdata_storage.data_length);
      vm_global_store_i32(module_state->rwdata_storage.data, byte_offset,
                          value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalLoadIndirectI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(value);
      const uint32_t byte_offset = (uint32_t)byte_offset_i32;
      if (IREE_UNLIKELY(byte_offset + 4 >
                        module_state->rwdata_storage.data_length)) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
            byte_offset, module_state->rwdata_storage.data_length);
      }
      const int32_t global_value =
          vm_global_load_i32(module_state->rwdata_storage.data, byte_offset);
      *value = global_value;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalStoreIndirectI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value);
      const uint32_t byte_offset = (uint32_t)byte_offset_i32;
      if (IREE_UNLIKELY(byte_offset + 4 >
                        module_state->rwdata_storage.data_length)) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
            byte_offset, module_state->rwdata_storage.data_length);
      }
      vm_global_store_i32(module_state->rwdata_storage.data, byte_offset,
                          value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalLoadI64, {
      IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(value);
      IREE_ASSERT(byte_offset + 8 <= module_state->rwdata_storage.data_length);
      const int64_t global_value =
          vm_global_load_i64(module_state->rwdata_storage.data, byte_offset);
      *value = global_value;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalStoreI64, {
      IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(value);
      IREE_ASSERT(byte_offset + 8 <= module_state->rwdata_storage.data_length);
      vm_global_store_i64(module_state->rwdata_storage.data, byte_offset,
                          value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalLoadIndirectI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(value);
      const uint32_t byte_offset = (uint32_t)byte_offset_i32;
      if (IREE_UNLIKELY(byte_offset + 8 >
                        module_state->rwdata_storage.data_length)) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
            byte_offset, module_state->rwdata_storage.data_length);
      }
      const int64_t global_value =
          vm_global_load_i64(module_state->rwdata_storage.data, byte_offset);
      *value = global_value;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalStoreIndirectI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(value);
      const uint32_t byte_offset = (uint32_t)byte_offset_i32;
      if (IREE_UNLIKELY(byte_offset + 8 >
                        module_state->rwdata_storage.data_length)) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
            byte_offset, module_state->rwdata_storage.data_length);
      }
      vm_global_store_i64(module_state->rwdata_storage.data, byte_offset,
                          value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalLoadRef, {
      IREE_VM_ISA_DECODE_GLOBAL_ATTR(global);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      IREE_ASSERT(global < module_state->global_ref_count);
      iree_vm_ref_t* global_ref = &module_state->global_ref_table[global];
      IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
          result_is_move, global_ref, iree_vm_type_def_as_ref(type_def),
          result));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalStoreRef, {
      IREE_VM_ISA_DECODE_GLOBAL_ATTR(global);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(value);
      IREE_ASSERT(global < module_state->global_ref_count);
      iree_vm_ref_t* global_ref = &module_state->global_ref_table[global];
      IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
          value_is_move, value, iree_vm_type_def_as_ref(type_def), global_ref));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalLoadIndirectRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(global_i32);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      const uint32_t global = (uint32_t)global_i32;
      if (IREE_UNLIKELY(global >= module_state->global_ref_count)) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "global ref ordinal out of range: %d (table=%" PRIhsz ")", global,
            module_state->global_ref_count);
      }
      iree_vm_ref_t* global_ref = &module_state->global_ref_table[global];
      IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
          result_is_move, global_ref, iree_vm_type_def_as_ref(type_def),
          result));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, GlobalStoreIndirectRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(global_i32);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(value);
      const uint32_t global = (uint32_t)global_i32;
      if (IREE_UNLIKELY(global >= module_state->global_ref_count)) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "global ref ordinal out of range: %d (table=%" PRIhsz ")", global,
            module_state->global_ref_count);
      }
      iree_vm_ref_t* global_ref = &module_state->global_ref_table[global];
      IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
          value_is_move, value, iree_vm_type_def_as_ref(type_def), global_ref));
    });

    //===------------------------------------------------------------------===//
    // Constants
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, ConstI32, {
      IREE_VM_ISA_DECODE_ATTR_I32(value);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = value;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ConstI32Zero, {
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = 0;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ConstI64, {
      IREE_VM_ISA_DECODE_ATTR_I64(value);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      *result = value;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ConstI64Zero, {
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      *result = 0;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ConstRefZero, {
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      iree_vm_ref_release(result);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, DiscardRefs, {
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(reg_list);
      for (int i = 0; i < reg_list->size; ++i) {
        uint16_t reg = reg_list->registers[i];
        // All registers in this list are refs; unconditionally release.
        iree_vm_ref_release(&regs_ref[reg & IREE_VM_ISA_REF_REGISTER_MASK]);
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, AssignRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(source);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      iree_vm_ref_retain_or_move(source_is_move, source, result);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ConstRefRodata, {
      IREE_VM_ISA_DECODE_RODATA_ATTR(rodata_ordinal);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      IREE_ASSERT(rodata_ordinal < module->rodata_ref_count);
      IREE_RETURN_IF_ERROR(iree_vm_buffer_wrap_retain(
          &module->rodata_ref_table[rodata_ordinal], result));
    });

    //===------------------------------------------------------------------===//
    // Buffers
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, BufferAlloc, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(alignment_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result_ref);
      const iree_host_size_t alignment = (iree_host_size_t)alignment_i32;
      iree_vm_buffer_t* buffer = NULL;
      IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
          IREE_VM_BUFFER_ACCESS_MUTABLE | IREE_VM_BUFFER_ACCESS_ORIGIN_GUEST,
          length, alignment, module_state->allocator, &buffer));
      IREE_RETURN_IF_ERROR(
          iree_vm_ref_wrap_assign(buffer, iree_vm_buffer_type(), result_ref));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, BufferClone, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(source_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(alignment_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result_ref);
      iree_vm_buffer_t* source = iree_vm_buffer_deref(*source_ref);
      if (IREE_UNLIKELY(!source)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "source is null");
      }
      const iree_host_size_t alignment = (iree_host_size_t)alignment_i32;
      iree_vm_buffer_t* result = NULL;
      IREE_RETURN_IF_ERROR(iree_vm_buffer_clone(
          IREE_VM_BUFFER_ACCESS_MUTABLE | IREE_VM_BUFFER_ACCESS_ORIGIN_GUEST,
          source, offset, length, alignment, module_state->allocator, &result));
      IREE_RETURN_IF_ERROR(
          iree_vm_ref_wrap_assign(result, iree_vm_buffer_type(), result_ref));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLength, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result_i64);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "buffer is null");
      }
      uint64_t* result = (uint64_t*)result_i64;
      *result = (uint64_t)iree_vm_buffer_length(buffer);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, BufferCopy, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(source_buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(source_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(target_buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(target_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      iree_vm_buffer_t* source_buffer =
          iree_vm_buffer_deref(*source_buffer_ref);
      if (IREE_UNLIKELY(!source_buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      iree_vm_buffer_t* target_buffer =
          iree_vm_buffer_deref(*target_buffer_ref);
      if (IREE_UNLIKELY(!target_buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "target_buffer is null");
      }
      IREE_RETURN_IF_ERROR(iree_vm_buffer_copy_bytes(
          source_buffer, source_offset, target_buffer, target_offset, length));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, BufferCompare, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(lhs_buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(lhs_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(rhs_buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(rhs_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_buffer_t* lhs_buffer = iree_vm_buffer_deref(*lhs_buffer_ref);
      if (IREE_UNLIKELY(!lhs_buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "lhs_buffer is null");
      }
      iree_vm_buffer_t* rhs_buffer = iree_vm_buffer_deref(*rhs_buffer_ref);
      if (IREE_UNLIKELY(!rhs_buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "rhs_buffer is null");
      }
      IREE_RETURN_IF_ERROR(vm_buffer_compare(lhs_buffer, lhs_offset, rhs_buffer,
                                             rhs_offset, length, result));
    });

    // TODO(benvanik): rework dispatch so that the FillI* ops can share the same
    // body - they all only vary by the length passed to fill_elements. The
    // gotcha is that on big-endian machines we'd have to flip around the bytes.
    // See VMOpcodesCore.td for more information on the encoding.
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferFillI8, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value_i32);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "buffer is null");
      }
      const uint8_t value = (uint8_t)value_i32;
      vm_buffer_fill_i8_inline(buffer, offset, length, value);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferFillI16, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value_i32);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "buffer is null");
      }
      const uint16_t value = (uint16_t)value_i32;
      vm_buffer_fill_i16_inline(buffer, offset, length, value);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferFillI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value_i32);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "buffer is null");
      }
      const uint32_t value = (uint32_t)value_i32;
      vm_buffer_fill_i32_inline(buffer, offset, length, value);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferFillI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(value_i64);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "buffer is null");
      }
      const uint64_t value = (uint64_t)value_i64;
      vm_buffer_fill_i64_inline(buffer, offset, length, value);
    });

    // TODO(benvanik): rework dispatch so that the LoadI* ops can share the same
    // body - they only vary on the length and sign/zero extension mode but
    // can be packed into a single handler to reduce code-size.
    // See VMOpcodesCore.td for more information on the encoding.
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLoadI8U, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      vm_buffer_load_i8u_inline(buffer, offset, result);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLoadI8S, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      vm_buffer_load_i8s_inline(buffer, offset, result);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLoadI16U, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      vm_buffer_load_i16u_inline(buffer, offset, result);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLoadI16S, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      vm_buffer_load_i16s_inline(buffer, offset, result);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLoadI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      vm_buffer_load_i32_inline(buffer, offset, result);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferLoadI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      vm_buffer_load_i64_inline(buffer, offset, result);
    });

    // TODO(benvanik): rework dispatch so that the StoreI* ops can share the
    // same body - they only vary on the length.
    // See VMOpcodesCore.td for more information on the encoding.
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferStoreI8, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value_i32);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "target_buffer is null");
      }
      const uint8_t value = (uint8_t)value_i32;
      vm_buffer_store_i8_inline(buffer, offset, value);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferStoreI16, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value_i32);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "target_buffer is null");
      }
      const uint16_t value = (uint16_t)value_i32;
      vm_buffer_store_i16_inline(buffer, offset, value);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferStoreI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(value_i32);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "target_buffer is null");
      }
      const uint32_t value = (uint32_t)value_i32;
      vm_buffer_store_i32_inline(buffer, offset, value);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, BufferStoreI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(value_i64);
      iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
      if (IREE_UNLIKELY(!buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "target_buffer is null");
      }
      const uint64_t value = (uint64_t)value_i64;
      vm_buffer_store_i64_inline(buffer, offset, value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, BufferHash, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(source_buffer_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(source_offset);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      iree_vm_buffer_t* source_buffer =
          iree_vm_buffer_deref(*source_buffer_ref);
      if (IREE_UNLIKELY(!source_buffer)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source_buffer is null");
      }
      IREE_RETURN_IF_ERROR(
          iree_vm_buffer_hash(source_buffer, source_offset, length, result));
    });

    //===------------------------------------------------------------------===//
    // Lists
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, ListAlloc, {
      IREE_VM_ISA_DECODE_TYPE_OF(element_type_def);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(initial_capacity_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      const uint32_t initial_capacity = (uint32_t)initial_capacity_i32;
      iree_vm_list_t* list = NULL;
      IREE_RETURN_IF_ERROR(iree_vm_list_create(
          element_type_def, initial_capacity, module_state->allocator, &list));
      IREE_RETURN_IF_ERROR(
          iree_vm_ref_wrap_assign(list, iree_vm_list_type(), result));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListReserve, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(minimum_capacity_i32);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t minimum_capacity = (uint32_t)minimum_capacity_i32;
      IREE_RETURN_IF_ERROR(iree_vm_list_reserve(list, minimum_capacity));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListSize, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      *result = (int32_t)iree_vm_list_size(list);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListResize, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(new_size_i32);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t new_size = (uint32_t)new_size_i32;
      IREE_RETURN_IF_ERROR(iree_vm_list_resize(list, new_size));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListGetI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t index = (uint32_t)index_i32;
      iree_vm_value_t value;
      IREE_RETURN_IF_ERROR(iree_vm_list_get_value_as(
          list, index, IREE_VM_VALUE_TYPE_I32, &value));
      *result = value.i32;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListSetI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(raw_value);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t index = (uint32_t)index_i32;
      iree_vm_value_t value = iree_vm_value_make_i32(raw_value);
      IREE_RETURN_IF_ERROR(iree_vm_list_set_value(list, index, &value));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListGetI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t index = (uint32_t)index_i32;
      iree_vm_value_t value;
      IREE_RETURN_IF_ERROR(iree_vm_list_get_value_as(
          list, index, IREE_VM_VALUE_TYPE_I64, &value));
      *result = value.i64;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListSetI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(raw_value);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t index = (uint32_t)index_i32;
      iree_vm_value_t value = iree_vm_value_make_i64(raw_value);
      IREE_RETURN_IF_ERROR(iree_vm_list_set_value(list, index, &value));
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListGetRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t index = (uint32_t)index_i32;
      IREE_RETURN_IF_ERROR(iree_vm_list_get_ref_retain_or_move(
          list, index, result_is_move, result));
      if (result->type != IREE_VM_REF_TYPE_NULL &&
          (iree_vm_type_def_is_value(type_def) ||
           result->type != iree_vm_type_def_as_ref(type_def))) {
        // Type mismatch; put null in the register instead.
        // TODO(benvanik): return an error here and make a query type method?
        iree_vm_ref_release(result);
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ListSetRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(operand);
      iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
      if (IREE_UNLIKELY(!list)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
      }
      const uint32_t index = (uint32_t)index_i32;
      if (operand_is_move) {
        IREE_RETURN_IF_ERROR(iree_vm_list_set_ref_move(list, index, operand));
      } else {
        IREE_RETURN_IF_ERROR(iree_vm_list_set_ref_retain(list, index, operand));
      }
    });

    //===------------------------------------------------------------------===//
    // Conditional assignment
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, SelectI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(true_value);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(false_value);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = vm_select_i32(condition, true_value, false_value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, SelectI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(true_value);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(false_value);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      *result = vm_select_i64(condition, true_value, false_value);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, SelectRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
      // TODO(benvanik): remove the type_id and use either LHS/RHS (if both are
      // null then output is always null so no need to know the type).
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(true_value);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(false_value);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      if (condition) {
        // Select LHS.
        IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
            true_value_is_move, true_value, iree_vm_type_def_as_ref(type_def),
            result));
        if (false_value_is_move && false_value != result) {
          iree_vm_ref_release(false_value);
        }
      } else {
        // Select RHS.
        IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
            false_value_is_move, false_value, iree_vm_type_def_as_ref(type_def),
            result));
        if (true_value_is_move && true_value != result) {
          iree_vm_ref_release(true_value);
        }
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, SwitchI32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(default_value);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(value_reg_list);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      if (index >= 0 && index < value_reg_list->size) {
        *result = regs_i32[value_reg_list->registers[index]];
      } else {
        *result = default_value;
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, SwitchI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(default_value);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(value_reg_list);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      if (index >= 0 && index < value_reg_list->size) {
        *result = regs_i32[value_reg_list->registers[index]];
      } else {
        *result = default_value;
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, SwitchRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(default_value);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(value_reg_list);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      if (index >= 0 && index < value_reg_list->size) {
        bool is_move = value_reg_list->registers[index] &
                       IREE_VM_ISA_REF_REGISTER_MOVE_BIT;
        iree_vm_ref_t* new_value = &regs_ref[value_reg_list->registers[index] &
                                             IREE_VM_ISA_REF_REGISTER_MASK];
        IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
            is_move, new_value, iree_vm_type_def_as_ref(type_def), result));
      } else {
        IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
            default_value_is_move, default_value,
            iree_vm_type_def_as_ref(type_def), result));
      }
    });

    //===------------------------------------------------------------------===//
    // Native integer arithmetic
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(AddI32, vm_add_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(SubI32, vm_sub_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(MulI32, vm_mul_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(DivI32S, vm_div_i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(DivI32U, vm_div_i32u);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(RemI32S, vm_rem_i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(RemI32U, vm_rem_i32u);
    IREE_VM_ISA_DISPATCH_OP_CORE_TERNARY_I32(FMAI32, vm_fma_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(AbsI32, vm_abs_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(MinI32S, vm_min_i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(MinI32U, vm_min_i32u);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(MaxI32S, vm_max_i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(MaxI32U, vm_max_i32u);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(NotI32, vm_not_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(AndI32, vm_and_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(OrI32, vm_or_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(XorI32, vm_xor_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(CtlzI32, vm_ctlz_i32);

    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(AddI64, vm_add_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(SubI64, vm_sub_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(MulI64, vm_mul_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(DivI64S, vm_div_i64s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(DivI64U, vm_div_i64u);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(RemI64S, vm_rem_i64s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(RemI64U, vm_rem_i64u);
    IREE_VM_ISA_DISPATCH_OP_CORE_TERNARY_I64(FMAI64, vm_fma_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I64(AbsI64, vm_abs_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(MinI64S, vm_min_i64s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(MinI64U, vm_min_i64u);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(MaxI64S, vm_max_i64s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(MaxI64U, vm_max_i64u);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I64(NotI64, vm_not_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(AndI64, vm_and_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(OrI64, vm_or_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I64(XorI64, vm_xor_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I64(CtlzI64, vm_ctlz_i64);

    //===------------------------------------------------------------------===//
    // Casting and type conversion/emulation
    //===------------------------------------------------------------------===//

    // NOTE: these all operate on 32-bit registers.
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(TruncI32I8, vm_trunc_i32i8);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(TruncI32I16, vm_trunc_i32i16);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(ExtI8I32S, vm_ext_i8i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(ExtI8I32U, vm_ext_i8i32u);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(ExtI16I32S, vm_ext_i16i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(ExtI16I32U, vm_ext_i16i32u);

    // NOTE: 64-bit ones are actually changing register widths.
    IREE_VM_ISA_DISPATCH_OP(CORE, TruncI64I32, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = vm_trunc_i64i32(operand);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, ExtI32I64S, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      *result = vm_ext_i32i64s(operand);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, ExtI32I64U, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
      *result = vm_ext_i32i64u(operand);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CastAnyRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF_MOVE(operand);
      IREE_VM_ISA_DECODE_TYPE_OF(type_def);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_REF_MOVE(result);
      IREE_RETURN_IF_ERROR(iree_vm_ref_retain_or_move_checked(
          operand_is_move, operand, iree_vm_type_def_as_ref(type_def), result));
    });

    //===------------------------------------------------------------------===//
    // Native bitwise shifts and rotates
    //===------------------------------------------------------------------===//

#define IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I32(op_name, op_func) \
  IREE_VM_ISA_DISPATCH_OP(CORE, op_name, {                       \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);            \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(amount);             \
    IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);              \
    *result = op_func(operand, amount);                          \
  });

    IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I32(ShlI32, vm_shl_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I32(ShrI32S, vm_shr_i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I32(ShrI32U, vm_shr_i32u);

#define IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I64(op_name, op_func) \
  IREE_VM_ISA_DISPATCH_OP(CORE, op_name, {                       \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);            \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(amount);             \
    IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);              \
    *result = op_func(operand, amount);                          \
  });

    IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I64(ShlI64, vm_shl_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I64(ShrI64S, vm_shr_i64s);
    IREE_VM_ISA_DISPATCH_OP_CORE_SHIFT_I64(ShrI64U, vm_shr_i64u);

    //===------------------------------------------------------------------===//
    // Comparison ops
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(CmpEQI32, vm_cmp_eq_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(CmpNEI32, vm_cmp_ne_i32);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(CmpLTI32S, vm_cmp_lt_i32s);
    IREE_VM_ISA_DISPATCH_OP_CORE_BINARY_I32(CmpLTI32U, vm_cmp_lt_i32u);
    IREE_VM_ISA_DISPATCH_OP_CORE_UNARY_I32(CmpNZI32, vm_cmp_nz_i32);

#define IREE_VM_ISA_DISPATCH_OP_CORE_CMP_I64(op_name, op_func) \
  IREE_VM_ISA_DISPATCH_OP(CORE, op_name, {                     \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(lhs);              \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(rhs);              \
    IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);            \
    *result = op_func(lhs, rhs);                               \
  });

    IREE_VM_ISA_DISPATCH_OP_CORE_CMP_I64(CmpEQI64, vm_cmp_eq_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_CMP_I64(CmpNEI64, vm_cmp_ne_i64);
    IREE_VM_ISA_DISPATCH_OP_CORE_CMP_I64(CmpLTI64S, vm_cmp_lt_i64s);
    IREE_VM_ISA_DISPATCH_OP_CORE_CMP_I64(CmpLTI64U, vm_cmp_lt_i64u);
    IREE_VM_ISA_DISPATCH_OP(CORE, CmpNZI64, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = vm_cmp_nz_i64(operand);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CmpEQRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(lhs);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(rhs);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = vm_cmp_eq_ref(lhs, rhs);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, CmpNERef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(lhs);
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(rhs);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = vm_cmp_ne_ref(lhs, rhs);
    });
    IREE_VM_ISA_DISPATCH_OP(CORE, CmpNZRef, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(operand);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      *result = vm_cmp_nz_ref(operand);
    });

    //===------------------------------------------------------------------===//
    // Control flow
    //===------------------------------------------------------------------===//

    // No-op in the interpreter.
    IREE_VM_ISA_DISPATCH_OP(CORE, Block, {});

    IREE_VM_ISA_DISPATCH_OP(CORE, Branch, {
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(remap_list);
      pc = iree_vm_bytecode_dispatch_branch_to_block(regs_i32, regs_ref,
                                                     block_pc, remap_list);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CondBranch, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(true_block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(true_remap_list);
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(false_block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(false_remap_list);
      if (condition) {
        pc = iree_vm_bytecode_dispatch_branch_to_block(
            regs_i32, regs_ref, true_block_pc, true_remap_list);
      } else {
        pc = iree_vm_bytecode_dispatch_branch_to_block(
            regs_i32, regs_ref, false_block_pc, false_remap_list);
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, BranchTable, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index);
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(default_block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(default_remap_list);
      IREE_VM_ISA_DECODE_CONST_I16(table_size);
      if (index < 0 || index >= table_size) {
        // Out-of-bounds index; jump to default block.
        pc = iree_vm_bytecode_dispatch_branch_to_block(
            regs_i32, regs_ref, default_block_pc, default_remap_list);
      } else {
        // In-bounds index; decode until we hit the case and branch as the
        // cases are all variable length and we can't directly index.
        for (uint16_t i = 0; i < index; ++i) {
          IREE_VM_ISA_DECODE_BRANCH_TARGET_PC(skip_case_pc_u32);
          IREE_VM_ISA_DECODE_BRANCH_OPERANDS(skip_case_operands);
          (void)skip_case_pc_u32;
          (void)skip_case_operands;
        }
        IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(case_block_pc);
        IREE_VM_ISA_DECODE_BRANCH_OPERANDS(case_remap_list);
        pc = iree_vm_bytecode_dispatch_branch_to_block(
            regs_i32, regs_ref, case_block_pc, case_remap_list);
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, Call, {
      IREE_VM_ISA_DECODE_FUNC_ATTR(function_ordinal);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      IREE_VM_ISA_DECODE_VARIADIC_RESULTS(dst_reg_list);
      current_frame->pc = pc;

      // NOTE: we assume validation has ensured these functions exist.
      // TODO(benvanik): something more clever than just a high bit?
      int is_import = iree_vm_isa_function_ordinal_is_import(function_ordinal);
      if (is_import) {
        // Call import.
        iree_status_t call_status = iree_vm_bytecode_call_import(
            stack, module_state, function_ordinal, regs, src_reg_list,
            dst_reg_list, &current_frame, &regs);
        if (IREE_UNLIKELY(iree_status_is_deferred(call_status))) {
          iree_status_ignore(call_status);
          return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "deferred calls must use vm.call.yieldable");
        }
        IREE_RETURN_IF_ERROR(call_status);
      } else {
        // Switch execution to the target function and continue running in the
        // bytecode dispatcher.
        IREE_RETURN_IF_ERROR(iree_vm_bytecode_internal_enter(
            stack, current_frame->function.module, function_ordinal,
            src_reg_list, dst_reg_list, &current_frame, &regs));
        bytecode_data =
            module->bytecode_data.data +
            module->function_descriptor_table[function_ordinal].bytecode_offset;
      }

      // Restore the local dispatch variables that may have changed during the
      // function call due to stack growth.
      regs_i32 = regs.i32;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_i32, sizeof(iree_max_align_t));
      regs_ref = regs.ref;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_ref, sizeof(iree_max_align_t));
      pc = current_frame->pc;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CallVariadic, {
      // TODO(benvanik): dedupe with above or merge and always have the seg size
      // list be present (but empty) for non-variadic calls.
      IREE_VM_ISA_DECODE_FUNC_ATTR(function_ordinal);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(segment_size_list);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      IREE_VM_ISA_DECODE_VARIADIC_RESULTS(dst_reg_list);
      current_frame->pc = pc;

      // NOTE: we assume validation has ensured these functions exist.
      // TODO(benvanik): something more clever than just a high bit?
      int is_import = iree_vm_isa_function_ordinal_is_import(function_ordinal);
      if (IREE_UNLIKELY(!is_import)) {
        // Variadic calls are currently only supported for import functions.
        return iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "variadic calls only supported for internal callees");
      }

      // Call import.
      iree_status_t call_status = iree_vm_bytecode_call_import_variadic(
          stack, module_state, function_ordinal, regs, segment_size_list,
          src_reg_list, dst_reg_list, &current_frame, &regs);
      if (IREE_UNLIKELY(iree_status_is_deferred(call_status))) {
        iree_status_ignore(call_status);
        return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "deferred calls must use vm.call.yieldable");
      }
      IREE_RETURN_IF_ERROR(call_status);

      // Restore the local dispatch variables that may have changed during the
      // function call due to stack growth.
      regs_i32 = regs.i32;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_i32, sizeof(iree_max_align_t));
      regs_ref = regs.ref;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_ref, sizeof(iree_max_align_t));
      pc = current_frame->pc;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CallYieldable, {
      // Yieldable call that may return DEFERRED.
      // Supports both imports (via begin/resume) and internal functions
      // (via vm.yield in the callee).
      // Save instruction start for DEFERRED resume (pc already advanced past
      // opcode by dispatch macro).
      iree_vm_source_offset_t instruction_pc = pc - 1;
      IREE_VM_ISA_DECODE_FUNC_ATTR(function_ordinal);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(resume_pc);
      IREE_VM_ISA_DECODE_VARIADIC_RESULTS(dst_reg_list);

      int is_import = iree_vm_isa_function_ordinal_is_import(function_ordinal);
      if (is_import) {
        // Call import (handles begin/resume via return_registers).
        iree_status_t call_status = iree_vm_bytecode_call_import_yieldable(
            stack, current_frame, module_state, function_ordinal, regs,
            src_reg_list, dst_reg_list, &current_frame, &regs);
        if (iree_status_is_deferred(call_status)) {
          // Import yielded - set PC to re-execute this instruction on resume.
          current_frame->pc = instruction_pc;
          return call_status;
        }
        IREE_RETURN_IF_ERROR(call_status);
        // Call completed - results already in dst_reg_list.
        // Update frame PC to resume block (will be read by common code below).
        current_frame->pc = resume_pc + IREE_VM_BLOCK_MARKER_SIZE;
      } else {
        // Internal function call - callee may yield via vm.yield.
        // Set return PC to resume block (not instruction after call).
        // When callee returns, internal_leave copies results to dst_reg_list
        // and Return handler will continue at current_frame->pc (resume block).
        current_frame->pc = resume_pc + IREE_VM_BLOCK_MARKER_SIZE;
        IREE_RETURN_IF_ERROR(iree_vm_bytecode_internal_enter(
            stack, current_frame->function.module, function_ordinal,
            src_reg_list, dst_reg_list, &current_frame, &regs));
        bytecode_data =
            module->bytecode_data.data +
            module->function_descriptor_table[function_ordinal].bytecode_offset;
      }

      // Restore dispatch state (may have changed during call/enter).
      regs_i32 = regs.i32;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_i32, sizeof(iree_max_align_t));
      regs_ref = regs.ref;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_ref, sizeof(iree_max_align_t));
      pc = current_frame->pc;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CallVariadicYieldable, {
      // Variadic yieldable call that may return DEFERRED.
      // Only supports imports (variadic calls to internal functions not
      // supported).
      // Save instruction start for DEFERRED resume (pc already advanced past
      // opcode by dispatch macro).
      iree_vm_source_offset_t instruction_pc = pc - 1;
      IREE_VM_ISA_DECODE_FUNC_ATTR(function_ordinal);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(segment_size_list);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(resume_pc);
      IREE_VM_ISA_DECODE_VARIADIC_RESULTS(dst_reg_list);

      int is_import = iree_vm_isa_function_ordinal_is_import(function_ordinal);
      if (IREE_UNLIKELY(!is_import)) {
        return iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "variadic yieldable calls only supported for imports");
      }

      // Call variadic import (handles begin/resume via return_registers).
      iree_status_t call_status =
          iree_vm_bytecode_call_import_variadic_yieldable(
              stack, current_frame, module_state, function_ordinal, regs,
              segment_size_list, src_reg_list, dst_reg_list, &current_frame,
              &regs);
      if (iree_status_is_deferred(call_status)) {
        // Import yielded - set PC to re-execute this instruction on resume.
        current_frame->pc = instruction_pc;
        return call_status;
      }
      IREE_RETURN_IF_ERROR(call_status);
      // Call completed - results already in dst_reg_list.
      // Update frame PC to resume block.
      current_frame->pc = resume_pc + IREE_VM_BLOCK_MARKER_SIZE;

      // Restore dispatch state (may have changed during call).
      regs_i32 = regs.i32;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_i32, sizeof(iree_max_align_t));
      regs_ref = regs.ref;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_ref, sizeof(iree_max_align_t));
      pc = current_frame->pc;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, Return, {
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      current_frame->pc = pc;

      // TODO(benvanik): faster check for escaping; this is slow (cache misses).
      iree_vm_stack_frame_t* parent_frame = iree_vm_stack_parent_frame(stack);
      if (!parent_frame ||
          parent_frame->module_state != current_frame->module_state) {
        // Return from the top-level entry frame - return back to call().
        return iree_vm_bytecode_external_leave(stack, current_frame, &regs,
                                               src_reg_list, call_results);
      }

      // Store results into the caller frame and pop back to the parent.
      IREE_RETURN_IF_ERROR(iree_vm_bytecode_internal_leave(
          stack, current_frame, regs, src_reg_list, &current_frame, &regs));

      // Reset dispatch state so we can continue executing in the caller.
      bytecode_data =
          module->bytecode_data.data +
          module->function_descriptor_table[current_frame->function.ordinal]
              .bytecode_offset;
      regs_i32 = regs.i32;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_i32, sizeof(iree_max_align_t));
      regs_ref = regs.ref;
      IREE_BUILTIN_ASSUME_ALIGNED(regs_ref, sizeof(iree_max_align_t));
      pc = current_frame->pc;
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, Fail, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(status_code_i32);
      IREE_VM_ISA_DECODE_STRING_ATTR(message);
      const uint32_t status_code = (uint32_t)status_code_i32;
      if (status_code != 0) {
        // TODO(benvanik): capture source information.
        return iree_status_allocate_f(status_code, "<vm>", 0, "%.*s",
                                      (int)message.size, message.data);
      }
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, ImportResolved, {
      IREE_VM_ISA_DECODE_FUNC_ATTR(function_ordinal);
      IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
      uint32_t import_ordinal =
          iree_vm_isa_function_ordinal_as_import(function_ordinal);
      IREE_ASSERT(import_ordinal < module_state->import_count);
      const iree_vm_bytecode_import_t* import =
          &module_state->import_table[import_ordinal];
      *result = import->function.module != NULL ? 1 : 0;
    });

    //===------------------------------------------------------------------===//
    // Async/fiber ops
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, Yield, {
      // Perform branch before yielding; in this way we will resume at the
      // target without needing to retain any information about the yield.
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(remap_list);
      current_frame->pc = iree_vm_bytecode_dispatch_branch_to_block(
          regs_i32, regs_ref, block_pc, remap_list);
      // Return magic status code indicating a yield.
      // This isn't an error, though callers not supporting coroutines will
      // treat it as one and propagate it up.
      return iree_status_from_code(IREE_STATUS_DEFERRED);
    });

    //===------------------------------------------------------------------===//
    // Debugging
    //===------------------------------------------------------------------===//

    IREE_VM_ISA_DISPATCH_OP(CORE, Trace, {
      IREE_VM_ISA_DECODE_STRING_ATTR(event_name);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      // TODO(benvanik): trace (if enabled).
      iree_vm_bytecode_dispatch_discard_registers(regs_ref, src_reg_list);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, Print, {
      IREE_VM_ISA_DECODE_STRING_ATTR(event_name);
      IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(src_reg_list);
      // TODO(benvanik): print.
      iree_vm_bytecode_dispatch_discard_registers(regs_ref, src_reg_list);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, Break, {
      // TODO(benvanik): break unconditionally.
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(remap_list);
      pc = iree_vm_bytecode_dispatch_branch_to(regs_i32, regs_ref, block_pc,
                                               remap_list, /*pc_delta=*/0);
    });

    IREE_VM_ISA_DISPATCH_OP(CORE, CondBreak, {
      IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
      if (condition) {
        // TODO(benvanik): cond break.
      }
      IREE_VM_ISA_DISPATCH_DECODE_BRANCH_TARGET(block_pc);
      IREE_VM_ISA_DECODE_BRANCH_OPERANDS(remap_list);
      pc = iree_vm_bytecode_dispatch_branch_to_block(regs_i32, regs_ref,
                                                     block_pc, remap_list);
    });

    //===------------------------------------------------------------------===//
    // Extension trampolines
    //===------------------------------------------------------------------===//

#if IREE_VM_EXT_F32_ENABLE
    IREE_VM_ISA_DISPATCH_BEGIN_PREFIX(PrefixExtF32, EXT_F32) {
      //===----------------------------------------------------------------===//
      // ExtF32: Globals
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, GlobalLoadF32, {
        IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(value);
        IREE_ASSERT(byte_offset + 4 <=
                    module_state->rwdata_storage.data_length);
        const float global_value =
            vm_global_load_f32(module_state->rwdata_storage.data, byte_offset);
        *value = global_value;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, GlobalStoreF32, {
        IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(value);
        IREE_ASSERT(byte_offset + 4 <=
                    module_state->rwdata_storage.data_length);
        vm_global_store_f32(module_state->rwdata_storage.data, byte_offset,
                            value);
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, GlobalLoadIndirectF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(value);
        const uint32_t byte_offset = (uint32_t)byte_offset_i32;
        if (IREE_UNLIKELY(byte_offset + 4 >
                          module_state->rwdata_storage.data_length)) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
              byte_offset, module_state->rwdata_storage.data_length);
        }
        const float global_value =
            vm_global_load_f32(module_state->rwdata_storage.data, byte_offset);
        *value = global_value;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, GlobalStoreIndirectF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(value);
        const uint32_t byte_offset = (uint32_t)byte_offset_i32;
        if (IREE_UNLIKELY(byte_offset + 4 >
                          module_state->rwdata_storage.data_length)) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
              byte_offset, module_state->rwdata_storage.data_length);
        }
        vm_global_store_f32(module_state->rwdata_storage.data, byte_offset,
                            value);
      });

      //===----------------------------------------------------------------===//
      // ExtF32: Constants
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, ConstF32, {
        IREE_VM_ISA_DECODE_ATTR_F32(value);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = value;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, ConstF32Zero, {
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = 0;
      });

      //===----------------------------------------------------------------===//
      // ExtF32: Lists
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, ListGetF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
        if (IREE_UNLIKELY(!list)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
        }
        const uint32_t index = (uint32_t)index_i32;
        iree_vm_value_t value;
        IREE_RETURN_IF_ERROR(iree_vm_list_get_value_as(
            list, index, IREE_VM_VALUE_TYPE_F32, &value));
        *result = value.f32;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, ListSetF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(raw_value);
        iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
        if (IREE_UNLIKELY(!list)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
        }
        const uint32_t index = (uint32_t)index_i32;
        iree_vm_value_t value = iree_vm_value_make_f32(raw_value);
        IREE_RETURN_IF_ERROR(iree_vm_list_set_value(list, index, &value));
      });

      //===----------------------------------------------------------------===//
      // ExtF32: Conditional assignment
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, SelectF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(true_value);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(false_value);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_select_f32(condition, true_value, false_value);
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, SwitchF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(default_value);
        IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(value_reg_list);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        if (index >= 0 && index < value_reg_list->size) {
          *result = *((float*)&regs_i32[value_reg_list->registers[index]]);
        } else {
          *result = default_value;
        }
      });

      //===----------------------------------------------------------------===//
      // ExtF32: Native floating-point arithmetic
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(AddF32, vm_add_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(SubF32, vm_sub_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(MulF32, vm_mul_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(DivF32, vm_div_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(RemF32, vm_rem_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_TERNARY_F32(FMAF32, vm_fma_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(AbsF32, vm_abs_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(NegF32, vm_neg_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(CeilF32, vm_ceil_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(FloorF32, vm_floor_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(RoundF32, vm_round_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(RoundF32Even,
                                                vm_round_f32_even);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(MinF32, vm_min_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(MaxF32, vm_max_f32);

      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(AtanF32, vm_atan_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(Atan2F32, vm_atan2_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(CosF32, vm_cos_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(SinF32, vm_sin_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(ExpF32, vm_exp_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(Exp2F32, vm_exp2_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(ExpM1F32, vm_expm1_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(LogF32, vm_log_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(Log10F32, vm_log10_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(Log1pF32, vm_log1p_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(Log2F32, vm_log2_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_BINARY_F32(PowF32, vm_pow_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_MIXED_BINARY_F32(FPowI32, vm_fpowi_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(RsqrtF32, vm_rsqrt_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(SqrtF32, vm_sqrt_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(TanhF32, vm_tanh_f32);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_UNARY_F32(ErfF32, vm_erf_f32);

      //===----------------------------------------------------------------===//
      // ExtF32: Casting and type conversion/emulation
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastSI32F32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_cast_si32f32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastSI64F32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_cast_si64f32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastUI32F32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_cast_ui32f32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastUI64F32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_cast_ui64f32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastF32SI32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_cast_f32si32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastF32SI64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
        *result = vm_cast_f32si64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastF32UI32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_cast_f32ui32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CastF32UI64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
        *result = vm_cast_f32ui64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, BitcastI32F32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_bitcast_i32f32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, BitcastF32I32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_bitcast_f32i32(operand);
      });

      //===----------------------------------------------------------------===//
      // ExtF32: Comparison ops
      //===----------------------------------------------------------------===//

#define IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(op_name, op_func) \
  IREE_VM_ISA_DISPATCH_OP(EXT_F32, op_name, {                     \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(lhs);                 \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(rhs);                 \
    IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);               \
    *result = op_func(lhs, rhs);                                  \
  });

      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpEQF32O, vm_cmp_eq_f32o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpEQF32U, vm_cmp_eq_f32u);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpNEF32O, vm_cmp_ne_f32o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpNEF32U, vm_cmp_ne_f32u);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpLTF32O, vm_cmp_lt_f32o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpLTF32U, vm_cmp_lt_f32u);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpLTEF32O, vm_cmp_lte_f32o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F32_CMP_F32(CmpLTEF32U, vm_cmp_lte_f32u);
      IREE_VM_ISA_DISPATCH_OP(EXT_F32, CmpNaNF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_cmp_nan_f32(operand);
      });

      //===----------------------------------------------------------------===//
      // ExtF32: Buffers
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, BufferFillF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(value);
        iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
        if (IREE_UNLIKELY(!buffer)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "buffer is null");
        }
        IREE_RETURN_IF_ERROR(vm_buffer_fill_f32(buffer, offset, length, value));
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, BufferLoadF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
        if (IREE_UNLIKELY(!buffer)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "source_buffer is null");
        }
        vm_buffer_load_f32_inline(buffer, offset, result);
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F32, BufferStoreF32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(value);
        iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
        if (IREE_UNLIKELY(!buffer)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "target_buffer is null");
        }
        vm_buffer_store_f32_inline(buffer, offset, value);
      });
    }
    IREE_VM_ISA_DISPATCH_END_PREFIX();
#else
    IREE_VM_ISA_DISPATCH_UNHANDLED_PREFIX(PrefixExtF32, EXT_F32);
#endif  // IREE_VM_EXT_F32_ENABLE

#if IREE_VM_EXT_F64_ENABLE
    IREE_VM_ISA_DISPATCH_BEGIN_PREFIX(PrefixExtF64, EXT_F64) {
      //===----------------------------------------------------------------===//
      // ExtF64: Globals
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, GlobalLoadF64, {
        IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(value);
        IREE_ASSERT(byte_offset + 4 <=
                    module_state->rwdata_storage.data_length);
        const double global_value =
            vm_global_load_f64(module_state->rwdata_storage.data, byte_offset);
        *value = global_value;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, GlobalStoreF64, {
        IREE_VM_ISA_DECODE_GLOBAL_ATTR(byte_offset);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(value);
        IREE_ASSERT(byte_offset + 4 <=
                    module_state->rwdata_storage.data_length);
        vm_global_store_f64(module_state->rwdata_storage.data, byte_offset,
                            value);
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, GlobalLoadIndirectF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(value);
        const uint32_t byte_offset = (uint32_t)byte_offset_i32;
        if (IREE_UNLIKELY(byte_offset + 4 >
                          module_state->rwdata_storage.data_length)) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
              byte_offset, module_state->rwdata_storage.data_length);
        }
        const double global_value =
            vm_global_load_f64(module_state->rwdata_storage.data, byte_offset);
        *value = global_value;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, GlobalStoreIndirectF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(byte_offset_i32);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(value);
        const uint32_t byte_offset = (uint32_t)byte_offset_i32;
        if (IREE_UNLIKELY(byte_offset + 4 >
                          module_state->rwdata_storage.data_length)) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "global byte_offset out of range: %d (rwdata=%" PRIhsz ")",
              byte_offset, module_state->rwdata_storage.data_length);
        }
        vm_global_store_f64(module_state->rwdata_storage.data, byte_offset,
                            value);
      });

      //===----------------------------------------------------------------===//
      // ExtF64: Constants
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, ConstF64, {
        IREE_VM_ISA_DECODE_ATTR_F64(value);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = value;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, ConstF64Zero, {
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = 0;
      });

      //===----------------------------------------------------------------===//
      // ExtF64: Lists
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, ListGetF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
        if (IREE_UNLIKELY(!list)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
        }
        const uint32_t index = (uint32_t)index_i32;
        iree_vm_value_t value;
        IREE_RETURN_IF_ERROR(iree_vm_list_get_value_as(
            list, index, IREE_VM_VALUE_TYPE_F64, &value));
        *result = value.f64;
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, ListSetF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(list_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index_i32);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(raw_value);
        const uint32_t index = (uint32_t)index_i32;
        iree_vm_list_t* list = iree_vm_list_deref(*list_ref);
        if (IREE_UNLIKELY(!list)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "list is null");
        }
        iree_vm_value_t value = iree_vm_value_make_f64(raw_value);
        IREE_RETURN_IF_ERROR(iree_vm_list_set_value(list, index, &value));
      });

      //===----------------------------------------------------------------===//
      // ExtF64: Conditional assignment
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, SelectF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(condition);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(true_value);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(false_value);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_select_f64(condition, true_value, false_value);
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, SwitchF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(index);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(default_value);
        IREE_VM_ISA_DECODE_VARIADIC_OPERANDS(value_reg_list);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        if (index >= 0 && index < value_reg_list->size) {
          *result = *((double*)&regs_i32[value_reg_list->registers[index]]);
        } else {
          *result = default_value;
        }
      });

      //===----------------------------------------------------------------===//
      // ExtF64: Native floating-point arithmetic
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(AddF64, vm_add_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(SubF64, vm_sub_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(MulF64, vm_mul_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(DivF64, vm_div_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(RemF64, vm_rem_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_TERNARY_F64(FMAF64, vm_fma_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(AbsF64, vm_abs_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(NegF64, vm_neg_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(CeilF64, vm_ceil_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(FloorF64, vm_floor_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(RoundF64, vm_round_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(RoundF64Even,
                                                vm_round_f64_even);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(MinF64, vm_min_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(MaxF64, vm_max_f64);

      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(AtanF64, vm_atan_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(Atan2F64, vm_atan2_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(CosF64, vm_cos_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(SinF64, vm_sin_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(ExpF64, vm_exp_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(Exp2F64, vm_exp2_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(ExpM1F64, vm_expm1_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(LogF64, vm_log_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(Log10F64, vm_log10_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(Log1pF64, vm_log1p_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(Log2F64, vm_log2_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_BINARY_F64(PowF64, vm_pow_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_MIXED_BINARY_F64(FPowI64, vm_fpowi_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(RsqrtF64, vm_rsqrt_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(SqrtF64, vm_sqrt_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(TanhF64, vm_tanh_f64);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_UNARY_F64(ErfF64, vm_erf_f64);

      //===----------------------------------------------------------------===//
      // ExtF64: Casting and type conversion/emulation
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, TruncF64F32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F32(result);
        *result = vm_trunc_f64f32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, ExtF32F64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_ext_f32f64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastSI32F64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_cast_si32f64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastUI32F64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I32(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_cast_ui32f64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastF64SI32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_cast_f64si32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastF64UI32, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_cast_f64ui32(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastSI64F64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_cast_si64f64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastUI64F64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_cast_ui64f64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastF64SI64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
        *result = vm_cast_f64si64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CastF64UI64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
        *result = vm_cast_f64ui64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, BitcastI64F64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        *result = vm_bitcast_i64f64(operand);
      });
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, BitcastF64I64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I64(result);
        *result = vm_bitcast_f64i64(operand);
      });

      //===----------------------------------------------------------------===//
      // ExtF64: Comparison ops
      //===----------------------------------------------------------------===//

#define IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(op_name, op_func) \
  IREE_VM_ISA_DISPATCH_OP(EXT_F64, op_name, {                     \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(lhs);                 \
    IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(rhs);                 \
    IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);               \
    *result = op_func(lhs, rhs);                                  \
  });

      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpEQF64O, vm_cmp_eq_f64o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpEQF64U, vm_cmp_eq_f64u);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpNEF64O, vm_cmp_ne_f64o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpNEF64U, vm_cmp_ne_f64u);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpLTF64O, vm_cmp_lt_f64o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpLTF64U, vm_cmp_lt_f64u);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpLTEF64O, vm_cmp_lte_f64o);
      IREE_VM_ISA_DISPATCH_OP_EXT_F64_CMP_F64(CmpLTEF64U, vm_cmp_lte_f64u);
      IREE_VM_ISA_DISPATCH_OP(EXT_F64, CmpNaNF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(operand);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_I32(result);
        *result = vm_cmp_nan_f64(operand);
      });

      //===----------------------------------------------------------------===//
      // ExtF64: Buffers
      //===----------------------------------------------------------------===//

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, BufferFillF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(length);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(value);
        iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
        if (IREE_UNLIKELY(!buffer)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "buffer is null");
        }
        IREE_RETURN_IF_ERROR(vm_buffer_fill_f64(buffer, offset, length, value));
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, BufferLoadF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
        IREE_VM_ISA_DISPATCH_DECODE_RESULT_F64(result);
        iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
        if (IREE_UNLIKELY(!buffer)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "source_buffer is null");
        }
        vm_buffer_load_f64_inline(buffer, offset, result);
      });

      IREE_VM_ISA_DISPATCH_OP(EXT_F64, BufferStoreF64, {
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_REF(buffer_ref);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_I64_HOST_SIZE(offset);
        IREE_VM_ISA_DISPATCH_DECODE_OPERAND_F64(value);
        iree_vm_buffer_t* buffer = iree_vm_buffer_deref(*buffer_ref);
        if (IREE_UNLIKELY(!buffer)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "target_buffer is null");
        }
        vm_buffer_store_f64_inline(buffer, offset, value);
      });
    }
    IREE_VM_ISA_DISPATCH_END_PREFIX();
#else
    IREE_VM_ISA_DISPATCH_UNHANDLED_PREFIX(PrefixExtF64, EXT_F64);
#endif  // IREE_VM_EXT_F64_ENABLE

    // NOLINTNEXTLINE(misc-static-assert)
    IREE_VM_ISA_DISPATCH_UNHANDLED_CORE();
  }
  IREE_VM_ISA_DISPATCH_END_CORE();
}
