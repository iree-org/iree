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
See the [handwritten dispatch](../README.md#compile-and-run-a-handwritten-dispatch)
for a runnable example.
