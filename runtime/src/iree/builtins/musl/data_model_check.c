// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compiled with the flags of every musl source built into the bitcode: the
// generated musl headers must describe the target's integer data model.

#include <stdint.h>

_Static_assert(sizeof(uint64_t) == 8, "musl headers give uint64_t != 64 bits");
_Static_assert(sizeof(uintptr_t) == sizeof(void*),
               "musl headers give uintptr_t != pointer width");
