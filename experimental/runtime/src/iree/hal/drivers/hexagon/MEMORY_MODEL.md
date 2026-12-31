# Hexagon driver memory model

This document explains how buffers move between the ARM host and the Hexagon
DSP, and why the driver handles them the way it does. It builds on IREE's HAL
buffer model and only covers what is specific to Hexagon.

Code pointers:

- Host: [`mem_alloc.c`](mem_alloc.c), [`buffer.c`](buffer.c),
  [`allocator.c`](allocator.c)
- DSP: [`dsp/residency.h`](dsp/residency.h),
  [`dsp/cache_state.h`](dsp/cache_state.h), [`dsp/buffer.c`](dsp/buffer.c)

Commands that use buffers on the DSP (dispatches, copies, fills) are not
implemented yet. The sections below describe how they will acquire and release
buffers; the residency cache already provides the functions for that.

The numbers below were measured on one Snapdragon 8 Elite (SM8750, cDSP v79)
phone. Other SoCs may differ.

## Platform constraints that drive the design

| Constraint | Consequence |
| --- | --- |
| The 32-bit DSP address space fits only **3.5-3.75 GiB** of mappings. | Large models (e.g. 7.5 GiB of weights) can't be mapped all at once. |
| A mapping always covers a **whole allocation**; sub-ranges and double mappings are rejected. | The allocation is the unit of mapping and eviction (see [compiler flags](#what-the-compiler-should-provide)). |
| Registering with `FASTRPC_MAP_FD_DELAYED` uses **no** DSP address space. | The host registers every allocation once; the DSP maps on demand. |
| The DSP **can't map file-backed memory**; `FASTRPC_ATTR_IMPORT_BUFFER` isn't supported on Android. | Weights are copied into RPCmem once at load. Buffers can't be imported. |
| `rpcmem_alloc` takes an `int` size. | One allocation is at most `INT_MAX` (~2 GiB). |
| `HAP_mmap2`/`HAP_munmap2` on the DSP: 20-50 us, any size. `fastrpc_mmap` on the host: ~10 ms/GiB. | Mapping per command on the DSP is cheap. |
| With `FASTRPC_MAP_FD_DELAYED`, the user keeps caches coherent. Flush/invalidate: ~17 ms/GiB. | The DSP does all cache maintenance, as little as possible (see [cache coherency](#cache-coherency)). |
| Deregistering on the host while the DSP has the allocation mapped **crashes the DSP process** on the next access. | The host asks the DSP to unmap before freeing. |
| About 3850 registrations per process, of any size; DSP mappings count too (measured, undocumented). | Fine for typical allocation sizes; many small allocations could hit it. |

## Buffer lifecycle

1. **Allocate (host).** Every buffer is RPCmem (`rpcmem_alloc` with
   `RPCMEM_DEFAULT_FLAGS`, i.e. cached and coherent on the ARM side). The
   size is padded so that unaligned or masked HVX vector accesses at the end
   of the buffer stay inside the allocation (see
   `iree_hal_hexagon_mem_alloc_padded_size`).
2. **Register (host).** `rpcmem_to_fd` + `fastrpc_mmap(fd,
   FASTRPC_MAP_FD_DELAYED)`. This uses no DSP address space, so the total
   size of all buffers is limited by host RAM, not by the DSP address space.
3. **Reference.** Commands refer to buffers by `(fd, offset, length)`. The DSP
   only receives the fd number; it can only map what the host registered.
   `HAP_GET_FD_INFO` is not supported, so the allocation size is sent along
   with the fd (`iree_hal_hexagon_buffer_fd_for_dsp`).
4. **Acquire (DSP).** Before a command runs, the DSP acquires every buffer it
   uses from the residency cache. The cache maps the whole allocation with
   `HAP_mmap2` if needed and keeps it mapped while acquired.
5. **Release (DSP).** After the command, its buffers are released. They
   **stay mapped** until the address space is needed for another allocation
   (see the next section).
6. **Free (host).** When the buffer is destroyed,
   `iree_hal_hexagon_mem_alloc_free` first asks the DSP to drop its mapping
   (`hexagon_dsp_buffer_forget`, which flushes and unmaps), then deregisters
   (`fastrpc_munmap`) and frees. If a command on the DSP still uses the
   buffer, the host leaks it rather than crash the DSP. The extra RPC (about
   0.3 ms) is skipped for buffers that were never handed to the DSP.

The fd number of a freed allocation can be reused by a later allocation. That
is safe because the DSP has forgotten the old mapping before the host frees it.

## Residency cache

[`dsp/residency.h`](dsp/residency.h) keeps track of which allocations are
mapped on the DSP. Keeping buffers mapped until the space is needed makes the
common case, where everything fits, almost free.

### Budget

The residency cache keeps at most a **budget** of bytes mapped, set with the
device parameter `dsp_residency_budget_mib` (default
`IREE_HAL_HEXAGON_DEFAULT_DSP_RESIDENCY_BUDGET_MIB` = 3584 MiB in
[`api.h`](api.h)).

- 3584 MiB is just below the measured mapping limit. It was **not tuned**.
  The space above it is for the device and executable libraries, the DSP heap,
  stacks, FastRPC argument mappings and fragmentation.
- The budget is a soft limit. The cache does not know about fragmentation: if
  `HAP_mmap2` fails even though the budget allows it, the cache unmaps more and
  retries.
- The budget must be at least the largest allocation, and at least the sum of
  the bindings of the largest dispatch. If a buffer can never fit, acquiring it
  fails with `AEE_ENOMEMORY`. If it does not fit only because buffers are in
  use, acquiring fails with `AEE_EWOULDBLOCK` and can be retried after
  releasing them.

### What gets unmapped: Belady, then LRU

When a new allocation does not fit, the cache unmaps allocations that are not
acquired until it fits.

- **With a known future** (the caller knows which buffers it uses next), it
  unmaps the allocation whose next use is **furthest in the future** (Belady's
  rule). Among equals, and for allocations without a known next use, it unmaps
  the least recently used one.
- **Without a future**, it unmaps the least recently used one.

Plain LRU is not enough: model weights are often read in a cycle, layer after
layer. When they don't fit, LRU may unmap exactly the allocation that is needed
next.

## Cache coherency

The ARM side of RPCmem is cached and coherent, so host buffers need no flush or
invalidate. On the DSP side, the driver keeps caches coherent itself
([`dsp/cache_state.h`](dsp/cache_state.h), [`dsp/residency.c`](dsp/residency.c)):

- **Execution start:** invalidate every bound range that is **still mapped**
  from earlier, because the host may have written it since. Ranges the host
  can't write (`IREE_HAL_HEXAGON_BUF_FLAG_HOST_NO_WRITE`) are skipped.
- **Between commands** of one execution: nothing. All commands run on the DSP
  and share the same view of the caches.
- **Execution end:** flush the whole data cache if any mapped allocation may be
  dirty, so the host sees whatever was written.
- **Unmap** (eviction, `buffer_forget`, session close): flush and invalidate
  the whole allocation first. After unmapping, no virtual address is left to
  reach those cache lines, and another allocation may be mapped at the same
  address next.
- **Map:** no invalidate needed. The previous unmap left no lines for these
  addresses.

## Threads and sessions

- **One cache per FastRPC session.** It is owned by the session on the DSP
  (`dsp/device.c`).
- **The address space belongs to the DSP process**, which all sessions of one
  host process share. The budgets of all sessions together must stay below
  what the DSP can map. One session cannot evict another session's unused
  buffers.
- The cache has a mutex because RPCs may arrive on several FastRPC threads
  while an execution runs (`buffer_forget` when the host frees a buffer,
  session close, setting the budget).

## What the compiler should provide

| Flag | Suggested value | Why |
| --- | --- | --- |
| `--iree-stream-resource-max-allocation-size` | 1 GiB | Every allocation must stay below the `INT_MAX` limit of `rpcmem_alloc` and be mappable as a whole within the budget. Smaller allocations also let eviction work at a finer grain. |
| `--iree-dispatch-creation-max-dispatch-binding-size` | 3 GiB | All bindings of one dispatch are mapped at the same time, so they must fit into the budget together. 3 GiB stays below the default budget of 3.5 GiB. |

The values were **not tuned**. Programs compiled without these flags still work
as long as their allocations and dispatches fit into the budget.
