# Resource transfers in IREE

A transfer makes a value available for use in a different context. For
example, a CPU may produce a tensor that an accelerator will read. The
devices might need separate buffers, or both might be able to access the
same bytes. In either case, the accelerator must see the completed writes.

Four questions determine how to implement a transfer.

* **Placement.** Which devices produce and consume the value?
* **Storage.** Which allocation and byte range will the consumer access?
* **Execution.** Where does the transfer run, and what must complete before
  the consumer can start?
* **Visibility.** What must each endpoint do to make the writes visible?

These decisions also arise on a single device, for example when moving data
from a staging resource to a resource used by a dispatch.

## Device affinity in Flow

An affinity constrains where a value is available or where an operation
executes. In a heterogeneous program, `flow.tensor.transfer` lets different
uses of the same tensor have different device affinities. Its `to` target
sets the affinity of the result. The tensor type and contents stay the same.

Suppose device A (`@device_a`) is a CPU and device B (`@device_b`) is an
accelerator. Both dispatches below use the same input. Each has one tensor
operand and no other placement constraints.

```mlir
%on_device_a = flow.tensor.transfer %input : tensor<8xi32>
    to #hal.device.affinity<@device_a>
%on_device_b = flow.tensor.transfer %input : tensor<8xi32>
    to #hal.device.affinity<@device_b>
%x = flow.dispatch @first(%on_device_a) : (tensor<8xi32>) -> tensor<8xi32>
%y = flow.dispatch @second(%on_device_b) : (tensor<8xi32>) -> tensor<8xi32>
```

Affinity analysis infers device A for `@first` and device B for `@second`
from their operands. To inspect these results, run `iree-opt` with
`--iree-stream-annotate-affinities` and look at `stream.affinities` on each
dispatch. In general, other operands, uses and explicit dispatch affinities
also constrain placement. The transfer fixes the affinity of its own result.
It does not pin every operation that uses the original input.

If the input is already available on device A, the first transfer can
disappear once placement and dependencies are preserved. For device B, the
implementation may need a copy, several copies through staging storage, or a
handoff of shared storage. The Flow target alone determines neither the
storage policy nor which device executes the transfer.

## From tensors to resources

Flow-to-Stream conversion represents the tensor as a resource and its size
in bytes. It constructs a `stream.async.transfer` with the source and target
affinities and leaves the storage policy unspecified.

### Resource lifetimes

The lifetime in `!stream.resource<...>` describes how storage is managed
and used. It constrains allocation independently of device affinity. The
following lifetimes appear in the transfer examples.

| Resource type | Meaning |
| --- | --- |
| `!stream.resource<*>` | The lifetime is unresolved. Stream refines it by analyzing how the program uses the resource. |
| `!stream.resource<external>` | Storage is managed outside the invocation, as with a buffer supplied by a caller or returned to it. Stream can reason about uses within the invocation but cannot see every external alias. |
| `!stream.resource<staging>` | Host-accessible storage used to upload data to a device or download results. The host can populate an upload buffer or read a completed download. |
| `!stream.resource<transient>` | Temporary storage whose lifetime the compiler can plan from its uses, such as an intermediate shared by two dispatches. |

For example, a caller can supply a device buffer as an `external` input.
If a dispatch can access it directly, the input needs no staging buffer.
External ownership alone guarantees neither host access nor access from
another device.

For an upload, the host can write a `staging` resource and transfer its
contents into a `transient` resource for a dispatch. A download reverses
the direction. The host must wait for the transfer and any required cache
maintenance before reading the staging resource. A transfer can therefore
change the lifetime even when both endpoints have the same device affinity.

### Storage and execution affinities

Consider the input to `@second`. Assume the eight integers occupy 32 bytes
on device A. In this example, device A executes the transfer and copies the
data into storage for device B. The resource lifetimes are still unresolved.

```mlir
%size = arith.constant 32 : index
%result = stream.async.transfer on(#hal.device.affinity<@device_a>)
    %source : !stream.resource<*>{%size} from(#hal.device.affinity<@device_a>)
    -> to(#hal.device.affinity<@device_b>) !stream.resource<*>{%size}
    storage = copy
```

| Field | Meaning in this example |
| --- | --- |
| `from` | The source storage has affinity for device A. |
| `to` | The result storage has affinity for device B. |
| `on` | Device A executes the transfer. It must be able to perform the required work. |
| `storage` | A surviving copy transfer populates separate destination storage. Omitting the field defaults to `copy`. |

When `on` is absent, Stream derives the execution affinity from the endpoints
and lifetimes. For example, an upload from staging to a transient resource
defaults to the target, and a download from a transient resource to staging
defaults to the source. Placement can also account for a pinned use. An
explicit execution affinity takes precedence.

## How the compiler schedules a copy

Stream materializes copies needed to protect values from mutation, then
tries to remove redundant clones and transfers. It runs copy elision again
after usage refinement resolves resource lifetimes. A storage policy
describes a transfer that survives these transformations. Even an explicit
`copy` can disappear when the compiler proves the transfer redundant.

For example, a topology link with unified memory or transparent access can
help establish whether the consumer can read the source. Replacing the result
with the source also requires proving that placement, value semantics and
visibility are preserved. When the devices can share storage but the consumer
still needs a handoff, the compiler must preserve that dependency.

Execution scheduling groups work into regions and uses timepoints to express
dependencies. Allocation scheduling assigns each live resource a range in a
backing allocation. A destination can occupy a slice of a larger allocation,
so a separate range need not require a separate allocator call.

Consider a surviving transfer of 32 bytes. The source occupies bytes
`[64, 96)` of buffer S. The result occupies bytes `[128, 160)` of buffer D.
The following table shows the commands produced by allocation scheduling for
a transfer from device A to device B, with neither resource in staging.
Offsets are relative to the corresponding buffer.

| Transfer executes on | Incoming work | Data movement | Outgoing work |
| --- | --- | --- | --- |
| Device A | None | Copy 32 bytes from S+64 to D+128 | Flush D at offset 128 for 32 bytes toward device B |
| Device B | Invalidate S at offset 64 for 32 bytes from device A | Copy 32 bytes from S+64 to D+128 | None |

An incoming transfer uses `stream.cmd.invalidate` on the source. An outgoing
transfer uses `stream.cmd.flush` on the destination. A staging source also
counts as incoming and a staging result as outgoing. A transfer can need
both commands. The executor must be able to access the relevant ranges.

## From Stream commands to HAL

Stream-to-HAL conversion lowers a `stream.cmd.execute` region to work on a
device queue. It translates timepoint dependencies into wait and signal
fences as needed. There are two common ways to submit a copy.

* **Command buffer.** A `stream.cmd.copy` becomes a
  `hal.command_buffer.copy_buffer`. The command can reference a buffer
  directly or use a binding table slot resolved at submission. This lets a
  recorded command buffer run again with different buffers.
* **Queue operation.** If the region qualifies for the single-transfer
  shortcut, the compiler can issue `hal.device.queue.copy` directly with
  the source, destination, offsets, length and synchronization fences.
  There is a corresponding `hal.device.queue.fill` for a single fill.

For either form, the example above reads 32 bytes starting at offset 64
and writes 32 bytes starting at offset 128. A completion fence tells a
dependent submission when the copy has finished. Whether the reader can
observe the writes also depends on the memory system.

### Cache commands

When explicit maintenance is required, the command buffer path uses the
following operations. The binding, offset and length refer to the range
that needs maintenance.

| Stream command | HAL command buffer operation | Range in the copy example |
| --- | --- | --- |
| `stream.cmd.invalidate` | `hal.command_buffer.invalidate_buffer` | S at offset 64 for 32 bytes when device B executes the copy |
| `stream.cmd.flush` | `hal.command_buffer.flush_buffer` | D at offset 128 for 32 bytes when device A executes the copy |

HAL exposes these operations through VM imports and runtime entry points.
A deferred command buffer records the buffer reference for replay. A local
inline command buffer can use a scoped buffer mapping to perform the
operation as it executes. A backend can omit explicit commands when it
provides equivalent visibility and ordering.

The queue shortcut must preserve all required maintenance or decline the
optimization. For example, a region that fills X and flushes Y cannot be
replaced by a queue fill of X alone. If removing a copy leaves only a flush,
the flush must still wait for the producer and complete before dependent
work can proceed.

## Ordering and cache visibility

A flush makes prior writes available to external consumers. An invalidate
makes external writes visible to subsequent readers. The required work
depends on the allocation, its mapping and the execution path. A coherent
path can provide visibility without either cache operation. It still needs
an execution dependency between conflicting accesses.

The following sequence orders accesses to a shared range that needs
maintenance at both ends.

```text
Device A finishes writing the range
  → Device A finishes flushing it
  → Device A signals completion
  → Device B successfully waits for that completion
  → Device B finishes invalidating the range
  → Device B reads it
```

A single command buffer can use execution barriers to order work. Across
submissions, waits and signals carry dependencies. Cache operations do not
establish execution dependencies by themselves. A timepoint covering a
required cache operation can signal success only after it completes.

A deferred command buffer can be recorded before the producer writes.
Flushing during recording would miss those writes. Perform the work when
the commands execute and resolve indirect bindings for each submission.
An implementation may provide equivalent visibility through its execution
and synchronization mechanisms.

If required maintenance fails, report the failure to the submitter or through
the completion observed by dependents. If the flush on device A fails,
the wait on device B cannot succeed and device B must not consume the data.
If the invalidate on device B fails after device A has completed successfully,
fail the work on device B before its read. Independent work may already
have executed.

## Contract for explicit storage reuse

Suppose device A and device B can both access the input to `@second` in
its original allocation. With `storage = reuse`, the result has affinity
for device B while retaining the source storage. The following example
uses an externally provided resource whose size in bytes is `%size`.

```mlir
%result = stream.async.transfer on(#hal.device.affinity<@device_a>)
    %source : !stream.resource<external>{%size}
    from(#hal.device.affinity<@device_a>)
    -> to(#hal.device.affinity<@device_b>) !stream.resource<external>{%size}
    storage = reuse
```

### Storage identity and eligibility

The result of a surviving reuse transfer must refer to the **same backing
allocation, byte offset and byte length** as the source. Different handles
may identify that same range. In the 32-byte example, the result must cover
S at `[64, 96)`. The transfer allocates no destination and copies no data.
It leaves the source value unchanged.

Before selecting reuse, establish that the producer, consumer and transfer
executor can perform their required accesses. Check usage, memory type,
layout, alignment, import and mapping requirements, lifetime and support for
ordered visibility. Shared physical memory or a topology relationship alone
does not establish these properties for a particular allocation.

* **During selection**, keep the copy path if compatibility is unknown.
* **Once reuse is explicit**, honor the contract or reject the request.
  Diagnose statically known incompatibilities during compilation. If a
  property depends on an external binding, validate it before relying on
  that binding. Fail an incompatible submission before dependent access.
  Silently substituting a copy violates the storage contract.

Plan compiler-owned allocations for all uses of the shared range. Keep it
live through the last access and maintenance operation on every endpoint.
Apply view and binding offsets exactly once. For example, a view starting
8 bytes into a binding at offset 56 starts at offset 64. Replaying with a
binding at offset 120 moves the start to 128. Check the length against the
new binding even if the underlying mapping is larger.

### Preserving the handoff

For the outgoing example, a required flush now covers S at offset 64 for
32 bytes. If execution moves to device B, any required incoming invalidate
covers the same bytes. Each placement requires the other endpoint to satisfy
its side of the visibility contract. Reject a placement that cannot do so.

A round trip from device A to device B and back can fold if nothing uses
the value on device B and no required placement, lifetime, visibility or
ordering effect is lost. Sharing the same bytes alone cannot justify
dropping a dependency.

### Preserving values under mutation

Suppose `%source` holds `[1, 2]` and `%result` reuses it. The program later
updates one value while retaining the other.

| Update | Retained value | Updated value |
| --- | --- | --- |
| Replace element 0 of `%result` with 9 | `%source` remains `[1, 2]` | `[9, 2]` |
| Replace element 1 of `%source` with 7 | `%result` remains `[1, 2]` | `[1, 7]` |

A single use of either SSA value does not prove exclusive access to its
storage. Account for other aliases, including views and values forwarded
through calls. Preserve or materialize a protective copy before mutation
unless the update is proven safe. That copy protects a live value and is
independent of the transfer copy eliminated by reuse.
