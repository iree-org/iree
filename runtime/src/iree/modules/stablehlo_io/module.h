// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Reference `stablehlo_io` module for StableHLO host streaming.
//
// The StableHLO input lowers infeed, outfeed and host send/recv to the
// asynchronous imports
//   stablehlo_io.infeed_async(config, wait, signal) -> !util.list<?>
//   stablehlo_io.outfeed_async(config, values, wait, signal)
//   stablehlo_io.send_async(channel, type, values, wait, signal)
//   stablehlo_io.recv_async(channel, type, wait, signal) -> !util.list<?>
//   stablehlo_io.consolidate_async(wait, signal)
// where |config| is a !util.buffer, |channel| and |type| are i64, the lists
// hold one !hal.buffer_view per tensor, and |wait| and |signal| are
// !hal.fence. This module serves them from FIFO queues that the host
// application fills and drains: one infeed and one outfeed queue per config
// string, and one recv and one send queue per channel handle. The compiled
// program checks each received buffer view against the tensor type it expects.
//
// Admission and completion: a successful return means the request was
// admitted; the transfer completes when |signal| is reached, and |signal|
// fails if the transfer does. A null |wait| is already reached. A request that
// cannot be admitted fails both the call and |signal| and leaves no request
// behind: an empty queue with IREE_STATUS_UNAVAILABLE, a full one with
// IREE_STATUS_RESOURCE_EXHAUSTED, shut-down queues with
// IREE_STATUS_FAILED_PRECONDITION. Nothing blocks waiting for a future push.
//
// Loops: the completion a loop carries from one iteration to the next is
// either handed on as the iteration's own fences, when the carried part was
// already reached, or admitted through consolidate_async as a summary entry.
// With bounded queues the outfeeds, sends and summaries a loop leaves pending
// therefore fit in entry_capacity, and the admission that finds it full fails
// the call with RESOURCE_EXHAUSTED; nothing waits on the host. Each pending
// summary also holds a queue barrier and its signal fence. A trip count read
// from a tensor waits on the host for the call's wait fence, once.
//
// Receives return their buffer views at once, reserving the oldest queued
// entry. The views, and so the shapes and types, are fixed when the host
// pushes the entry; their contents may be ready later, when the readiness
// fence the host pushed with them is, and the program reads them only after
// |signal|. If |wait| fails the reserved entry returns to its place in the
// queue. The received storage stays valid while the program holds the views.
//
// Sends and outfeeds copy their values into host-local snapshot buffers once
// |wait| is reached; the copies are queue operations, so the call does not
// wait for them. The snapshot becomes visible to the pop functions when
// |signal| is, and later writes to the program's buffers do not change it.
// A popped list owns its snapshot buffers.
//
// The synchronous exports
//   stablehlo_io.infeed(config) -> !util.list<?>
//   stablehlo_io.outfeed(config, values)
//   stablehlo_io.send(channel, type, values)
//   stablehlo_io.recv(channel, type) -> !util.list<?>
// remain for programs compiled before the asynchronous forms existed. Each
// admits its request like the asynchronous form with no |wait|, then blocks
// the calling thread until the request completes. They must not run on a
// thread the request's readiness depends on.
//
// consolidate_async admits a summary that signals |signal| once |wait| is
// reached. The compiler uses it to carry the completion of loop iterations
// whose transfers may still be pending, so the summaries a loop leaves behind
// are admitted and bounded like the transfers themselves. A summary holds an
// entry, a queue barrier and a reference to |signal| until it settles; it
// fails like a transfer with no room, after shutdown or with a failed |wait|.
//
// Version 0.1 of the module adds the asynchronous exports and version 0.2
// consolidate_async. A program compiled
// against them fails import resolution on an older module, naming the missing
// import; a program with no host transfers imports nothing from this module
// and runs without it.
//
// The module starts no threads. Its transfers are HAL queue operations on the
// module's device, and each queue call settles the requests whose fences have
// been reached. Readiness comes from the application, which signals the fences
// it pushes with its entries, and from the device's queue progress.
// iree_stablehlo_io_queues_shutdown refuses later admissions, and
// iree_stablehlo_io_queues_wait_idle waits for the requests already admitted;
// buffers stay alive until the queue operations that read them complete.
//
// Allocations: a send or outfeed allocates one host-local buffer per value and
// one command buffer, and every request allocates its list and buffer views.
// By default snapshot buffers come from the device allocator, sized by each
// value. With snapshot_slot_count set they come from preallocated host slots
// of a fixed size. Module creation requires an allocator advertising
// QUEUE_HEAP_BUFFER and QUEUE_TRANSFER for these slots; host visibility alone
// is insufficient. Unsupported devices fail creation with UNAVAILABLE.
// Requests fail rather than allocate when no slot fits. Bounded queues
// preallocate their entries. Dynamic shapes are supported as far as the pushed
// views carry them.
//
// Deployment: the module copies through the selected device's HAL queue.
// Default snapshots have execution coverage on local-sync, local-task and
// Metal; preallocated heap slots require the compatibility flags above and are
// currently supported by the local CPU allocators. Other providers require
// validation of their transfer and failure contracts. The module is optional,
// links statically and starts no threads or loader of its own. An application
// drives it by signalling readiness fences and calling the queue functions;
// asynchronous progress depends on the selected device.

#ifndef IREE_MODULES_STABLEHLO_IO_MODULE_H_
#define IREE_MODULES_STABLEHLO_IO_MODULE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/vm/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// StableHLO channel types of host transfers.
#define IREE_STABLEHLO_IO_CHANNEL_DEVICE_TO_HOST 2
#define IREE_STABLEHLO_IO_CHANNEL_HOST_TO_DEVICE 3

// Thread-safe FIFO queues shared by a host application and its modules.
typedef struct iree_stablehlo_io_queues_t iree_stablehlo_io_queues_t;

typedef struct iree_stablehlo_io_queues_options_t {
  // Maximum number of entries held across all queues, including admitted
  // requests and summaries that have not completed; 0 leaves the queues
  // unbounded. With a
  // bound, entry bookkeeping is allocated once at creation.
  iree_host_size_t entry_capacity;
  // Longest config string a bounded queue stores.
  iree_host_size_t max_config_length;
  // Number of preallocated host slots that hold outfeed and send snapshots,
  // one buffer per slot; 0 allocates snapshots from the device allocator.
  // A slot returns to the pool when the last reference to its buffer, or to a
  // subspan of it, is released, so buffers the host keeps after popping count
  // against the slots. With no free slot, or a value larger than a slot, the
  // request fails with RESOURCE_EXHAUSTED; nothing falls back to another
  // allocator. The slots bound snapshot payloads only: lists, buffer views,
  // command buffers and fences are still allocated per request. Slot memory
  // is host-local and requires QUEUE_HEAP_BUFFER compatibility.
  iree_host_size_t snapshot_slot_count;
  // Bytes per snapshot slot.
  iree_host_size_t snapshot_slot_size;
} iree_stablehlo_io_queues_options_t;

// Creates unbounded queues.
IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_create(
    iree_allocator_t host_allocator, iree_stablehlo_io_queues_t** out_queues);

IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_create_with_options(
    const iree_stablehlo_io_queues_options_t* options,
    iree_allocator_t host_allocator, iree_stablehlo_io_queues_t** out_queues);
IREE_API_EXPORT void iree_stablehlo_io_queues_retain(
    iree_stablehlo_io_queues_t* queues);
IREE_API_EXPORT void iree_stablehlo_io_queues_release(
    iree_stablehlo_io_queues_t* queues);

// Appends |values|, a list of buffer views, to the infeed queue of |config|.
// The program reads the buffers in place; the host must not modify them.
IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_push_infeed(
    iree_stablehlo_io_queues_t* queues, iree_string_view_t config,
    iree_vm_list_t* values);

// Appends |values|, a list of buffer views, to the recv queue of |channel|.
IREE_API_EXPORT iree_status_t
iree_stablehlo_io_queues_push_recv(iree_stablehlo_io_queues_t* queues,
                                   int64_t channel, iree_vm_list_t* values);

// As the push functions above, for buffers whose contents are ready when
// |ready_fence| is reached. A NULL |ready_fence| means they are ready now.
IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_push_infeed_ready(
    iree_stablehlo_io_queues_t* queues, iree_string_view_t config,
    iree_vm_list_t* values, iree_hal_fence_t* ready_fence);
IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_push_recv_ready(
    iree_stablehlo_io_queues_t* queues, int64_t channel, iree_vm_list_t* values,
    iree_hal_fence_t* ready_fence);

// Removes the oldest outfeed of |config|. IREE_STATUS_UNAVAILABLE when none.
IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_pop_outfeed(
    iree_stablehlo_io_queues_t* queues, iree_string_view_t config,
    iree_vm_list_t** out_values);

// Removes the oldest send on |channel|. IREE_STATUS_UNAVAILABLE when none.
IREE_API_EXPORT iree_status_t
iree_stablehlo_io_queues_pop_send(iree_stablehlo_io_queues_t* queues,
                                  int64_t channel, iree_vm_list_t** out_values);

// Stops admitting requests: later calls fail with
// IREE_STATUS_FAILED_PRECONDITION. Admitted requests still complete.
IREE_API_EXPORT void iree_stablehlo_io_queues_shutdown(
    iree_stablehlo_io_queues_t* queues);

// Returns the number of entries held: queued values, admitted requests and
// pending summaries, after settling those that completed.
IREE_API_EXPORT iree_host_size_t
iree_stablehlo_io_queues_entry_count(iree_stablehlo_io_queues_t* queues);

// Waits until every admitted request has completed or failed.
// IREE_STATUS_DEADLINE_EXCEEDED when |timeout| elapses first.
IREE_API_EXPORT iree_status_t iree_stablehlo_io_queues_wait_idle(
    iree_stablehlo_io_queues_t* queues, iree_timeout_t timeout);

// Creates a `stablehlo_io` module serving |queues|. Outfeed and send payloads
// are copied to host-local buffers allocated from |device|.
IREE_API_EXPORT iree_status_t iree_stablehlo_io_module_create(
    iree_vm_instance_t* instance, iree_hal_device_t* device,
    iree_stablehlo_io_queues_t* queues, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_MODULES_STABLEHLO_IO_MODULE_H_
