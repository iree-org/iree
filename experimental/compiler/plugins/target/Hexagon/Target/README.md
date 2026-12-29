# Hexagon HAL target

`HexagonSession` registers the HAL device and backend. `HexagonLLVMTarget`
writes the CPU, features and data layout into the executable target attribute.
`HexagonExecutableSerialization` reads that configuration to turn a linked
LLVM dialect module into a DSP shared library.

`LibraryBuilder` emits the dispatch tables and the exported
`hexagon_executable_library_query` function. The shared C ABI lives in
[executable_library.h](../../../../../runtime/src/iree/hal/drivers/hexagon/dsp/rt/executable_library.h).
The serializer checks the ABI version, dispatch layout and flags at build time.

`Linking/HexagonLinker` links the generated object and any
`hal.executable.objects`. The `hexagon.native_runtime_linking` variant marker
allows the DSP loader to resolve native runtime symbols. The compiler embeds
the raw ELF in a `hal.executable.binary` with MIME type `application/x-elf`.

Use `--iree-hal-dump-executable-intermediates-to` to inspect the LLVM dialect
module, LLVM IR and bitcode. Use `--iree-hal-dump-executable-binaries-to`
to keep the generated assembly, relocatable object and linked shared library.
See the [handwritten dispatch](../README.md#compile-a-handwritten-dispatch)
for an example.

## LLVM optimization and stack frames

The serializer runs LLVM's O2 pipeline before instruction selection. The
intermediates directory contains both the input LLVM IR and bitcode and the
optimized `*.opt.ll` and `*.opt.bc`.

`--iree-hexagon-fail-on-stack-frames-larger-than` sets the per-function
limit in bytes (12 KiB by default, zero to disable). LLVM measures the
fixed-size part of each frame after register allocation, including spill
slots. Stack allocations whose size is determined at runtime are outside
this limit. Frames of callers and callees can still exceed the DSP stack
when added together.

The serializer copies the HVX, HMX, thread-count and VTCM requirements from
`#iree_hexagon.dispatch_resources` on each export. A missing annotation
leaves the resources-valid flag clear. The export's pipeline layout supplies
the read-only mask for the first 64 bindings.
