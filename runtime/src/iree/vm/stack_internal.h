// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Stack traversal private to the VM implementation.

#ifndef IREE_VM_STACK_INTERNAL_H_
#define IREE_VM_STACK_INTERNAL_H_

#include "iree/vm/stack.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Returns the frame that entered |frame| or nullptr if |frame| is the bottom.
iree_vm_stack_frame_t* iree_vm_stack_frame_parent(iree_vm_stack_frame_t* frame);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_VM_STACK_INTERNAL_H_
