// Copyright 2021 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/vm/shims.h"

// The callers size and fill the argument and result buffers aligning i64 and
// f64 values to IREE_VM_ABI_ALIGNOF_I64 and IREE_VM_ABI_ALIGNOF_F64
// (iree/vm/module.h), and the shims below read them as the shims.h structs, so
// the two layouts must agree. A target that defines these macros differently
// from its struct layout fails here instead of with a size mismatch at run
// time.
#define IREE_VM_ABI_ROUND_UP(value, alignment) \
  (((value) + (alignment) - 1) / (alignment) * (alignment))
// An i64 after an i32 starts at the next multiple of its alignment.
static_assert(offsetof(iree_vm_abi_iI_t, i1) ==
                  IREE_VM_ABI_ROUND_UP(sizeof(int32_t),
                                       IREE_VM_ABI_ALIGNOF_I64),
              "IREE_VM_ABI_ALIGNOF_I64 does not match the shims.h layout");
// The trailing padding rounds an {i64, i32} struct to the same alignment.
static_assert(sizeof(iree_vm_abi_Ii_t) ==
                  IREE_VM_ABI_ROUND_UP(sizeof(int64_t) + sizeof(int32_t),
                                       IREE_VM_ABI_ALIGNOF_I64),
              "IREE_VM_ABI_ALIGNOF_I64 does not match the shims.h layout");
// The callers share one code path for i64 and f64 values where only the size
// matters (both are 8 bytes), which assumes one alignment for both.
static_assert(IREE_VM_ABI_ALIGNOF_F64 == IREE_VM_ABI_ALIGNOF_I64,
              "the cconv code paths shared by i64 and f64 need one alignment");
#undef IREE_VM_ABI_ROUND_UP

IREE_VM_ABI_DEFINE_SHIM(irIi, v);
IREE_VM_ABI_DEFINE_SHIM(i, i);
IREE_VM_ABI_DEFINE_SHIM(i, r);
IREE_VM_ABI_DEFINE_SHIM(r, i);
IREE_VM_ABI_DEFINE_SHIM(r, I);
IREE_VM_ABI_DEFINE_SHIM(r, ii);
IREE_VM_ABI_DEFINE_SHIM(r, iI);
IREE_VM_ABI_DEFINE_SHIM(r, iii);
IREE_VM_ABI_DEFINE_SHIM(r, iiii);
IREE_VM_ABI_DEFINE_SHIM(r, r);
IREE_VM_ABI_DEFINE_SHIM(r, rI);
IREE_VM_ABI_DEFINE_SHIM(r, v);
IREE_VM_ABI_DEFINE_SHIM(rCiD, i);
IREE_VM_ABI_DEFINE_SHIM(rCrD, v);
IREE_VM_ABI_DEFINE_SHIM(ri, i);
IREE_VM_ABI_DEFINE_SHIM(ri, ii);
IREE_VM_ABI_DEFINE_SHIM(ri, I);
IREE_VM_ABI_DEFINE_SHIM(ri, f);
IREE_VM_ABI_DEFINE_SHIM(ri, r);
IREE_VM_ABI_DEFINE_SHIM(ri, v);
IREE_VM_ABI_DEFINE_SHIM(rI, i);
IREE_VM_ABI_DEFINE_SHIM(rI, r);
IREE_VM_ABI_DEFINE_SHIM(rI, v);
IREE_VM_ABI_DEFINE_SHIM(riCiD, r);
IREE_VM_ABI_DEFINE_SHIM(rIIiiCID, r);
IREE_VM_ABI_DEFINE_SHIM(riCiiiD, r);
IREE_VM_ABI_DEFINE_SHIM(riCrD, r);
IREE_VM_ABI_DEFINE_SHIM(rIi, i);
IREE_VM_ABI_DEFINE_SHIM(rIIrrii, r);
IREE_VM_ABI_DEFINE_SHIM(rIirIIi, r);
IREE_VM_ABI_DEFINE_SHIM(rii, r);
IREE_VM_ABI_DEFINE_SHIM(rII, r);
IREE_VM_ABI_DEFINE_SHIM(rii, v);
IREE_VM_ABI_DEFINE_SHIM(rif, v);
IREE_VM_ABI_DEFINE_SHIM(riii, r);
IREE_VM_ABI_DEFINE_SHIM(riiI, v);
IREE_VM_ABI_DEFINE_SHIM(riiI, r);
IREE_VM_ABI_DEFINE_SHIM(riii, v);
IREE_VM_ABI_DEFINE_SHIM(riiIi, r);
IREE_VM_ABI_DEFINE_SHIM(rIiiI, r);
IREE_VM_ABI_DEFINE_SHIM(riIiirII, r);
IREE_VM_ABI_DEFINE_SHIM(rriiiirrIIIII, v);
IREE_VM_ABI_DEFINE_SHIM(rrrr, r);
IREE_VM_ABI_DEFINE_SHIM(rrrrCrD, r);
IREE_VM_ABI_DEFINE_SHIM(ririi, v);
IREE_VM_ABI_DEFINE_SHIM(rir, i);
IREE_VM_ABI_DEFINE_SHIM(rr, i);
IREE_VM_ABI_DEFINE_SHIM(rr, I);
IREE_VM_ABI_DEFINE_SHIM(rr, r);
IREE_VM_ABI_DEFINE_SHIM(rr, v);
IREE_VM_ABI_DEFINE_SHIM(rr, ii);
IREE_VM_ABI_DEFINE_SHIM(rr, iI);
IREE_VM_ABI_DEFINE_SHIM(rrr, iI);
IREE_VM_ABI_DEFINE_SHIM(rrr, r);
IREE_VM_ABI_DEFINE_SHIM(rrCrIID, v);
IREE_VM_ABI_DEFINE_SHIM(rriCiD, v);
IREE_VM_ABI_DEFINE_SHIM(rriiCID, v);
IREE_VM_ABI_DEFINE_SHIM(rriCiirIID, v);
IREE_VM_ABI_DEFINE_SHIM(rriiiiI, v);
IREE_VM_ABI_DEFINE_SHIM(rrIiiiI, v);
IREE_VM_ABI_DEFINE_SHIM(rrIIiii, v);
IREE_VM_ABI_DEFINE_SHIM(rrirCID, v);
IREE_VM_ABI_DEFINE_SHIM(rrirI, v);
IREE_VM_ABI_DEFINE_SHIM(rriirII, v);
IREE_VM_ABI_DEFINE_SHIM(rrIirII, v);
IREE_VM_ABI_DEFINE_SHIM(rrIrIIiI, v);
IREE_VM_ABI_DEFINE_SHIM(rirII, v);
IREE_VM_ABI_DEFINE_SHIM(riirIrIII, v);
IREE_VM_ABI_DEFINE_SHIM(rrIii, v);
IREE_VM_ABI_DEFINE_SHIM(rrrIii, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrIiiII, r);
IREE_VM_ABI_DEFINE_SHIM(rrIIIi, v);
IREE_VM_ABI_DEFINE_SHIM(rrIIiIiI, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrrIIIiI, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrrIrIII, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrrIrIIi, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrrrrrr, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrrIiirrr, r);
IREE_VM_ABI_DEFINE_SHIM(rIrrI, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrr, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrr, r);
IREE_VM_ABI_DEFINE_SHIM(rIrrrI, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrCrD, v);
IREE_VM_ABI_DEFINE_SHIM(rIrrrICrIID, v);
IREE_VM_ABI_DEFINE_SHIM(CrID, r);
IREE_VM_ABI_DEFINE_SHIM(CrD, r);
IREE_VM_ABI_DEFINE_SHIM(iICrD, i);
IREE_VM_ABI_DEFINE_SHIM(ICrD, r);
IREE_VM_ABI_DEFINE_SHIM(Ii, i);
IREE_VM_ABI_DEFINE_SHIM(iI, I);
IREE_VM_ABI_DEFINE_SHIM(iI, rr);
IREE_VM_ABI_DEFINE_SHIM(iIi, I);
IREE_VM_ABI_DEFINE_SHIM(iiir, i);
IREE_VM_ABI_DEFINE_SHIM(ir, i);
IREE_VM_ABI_DEFINE_SHIM(irII, rr);
IREE_VM_ABI_DEFINE_SHIM(iiICrID, rI);
IREE_VM_ABI_DEFINE_SHIM(v, i);
IREE_VM_ABI_DEFINE_SHIM(v, r);
IREE_VM_ABI_DEFINE_SHIM(v, v);
