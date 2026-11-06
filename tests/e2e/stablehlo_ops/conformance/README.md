# StableHLO differential conformance harness

This small Python driver creates deterministic StableHLO inputs, compiles them
with an IREE build, runs the VMFB, and compares every result with JAX's StableHLO
evaluator and curated spec expected outputs. It is an opt-in local/CI tool; it
does not add reference packages to the normal IREE build or test environment.

Build snapshots capture the source tree and tool binaries observed when the
runner starts. They are reproducible run fingerprints, not a signed attestation
that a binary was built from that source. Pass the build's source manifest with
`--build-manifest` to record commit and per-file source comparisons; tool hashes
are compared independently when the manifest includes them. Mismatches remain
visible in the snapshot.

## Run

The driver uses Python and NumPy. To run the reference evaluator, pass a Python
environment that has `jaxlib` installed. The corpus was validated with NumPy
2.5.3 and jaxlib 0.11.2. The current cleanup smoke checks used NumPy 2.2.6 and
jaxlib 0.10.2 on one gather case; they do not revalidate the full corpus. Keep
the reference environment separate from IREE's build dependencies.

From an IREE checkout with a built compiler/runtime:

```sh
python3 tests/e2e/stablehlo_ops/conformance/conformance.py \
  --iree-root . \
  --build-dir build \
  --reference-python /path/to/reference-env/bin/python \
  --root /tmp/iree-stablehlo-conformance
```

To validate compiler/runtime behavior without optional references, pass
`--skip-oracles`. To select a smoke subset, pass one or more `--case CASE_ID`
options. Use `--self-test` for process isolation, classification, and immutable
build-snapshot checks. A case may select its runtime device in the backend
record; `local-task` is the default. By default, unexpected mismatches, crashes,
timeouts, lowering gaps, and unresolved cases return nonzero. Explicit expected
verifier rejections count as expected outcomes. `--report-only` writes evidence
without failing the command. An empty corpus, an unknown case ID, and an
unknown or duplicate reference are configuration errors: the command returns 2
before any case runs, with or without `--report-only`. Explicit
executable/library overrides are available for nonstandard build layouts.

The initial corpus contains 193 deterministic gather/scatter/reduce-window
cases plus curated cases for static and dynamic i64 scatter indices, legal
indexed/window overlap, a partially out-of-bounds update window, and a
verifier-invalid scatter shape. Invalid cases have an explicit execution
policy: verifier-invalid modules are expected to fail compilation and are
never run. A legal case with runtime disabled is classified unresolved.

## Evidence and results

Cases and results use the versioned JSON schemas in this directory. Tensor
data, MLIR, command output, VMFBs, and results are stored as content-addressed
artifacts under the selected output root. Each run records observed source,
submodule, configuration, compiler/runtime executable, and compiler-library
hashes. A supplied build manifest is recorded as a declaration and compared
with the actual binaries; a mismatch is visible and never replaces observed
hashes. Build snapshots are immutable and their IDs include source/config/tool
fingerprints, so compiler caching cannot silently reuse a VMFB across builds.

Oracle, compiler, and runtime processes have independent timeouts and retained
stdout/stderr. Crashes, timeouts, unsupported reference operations, malformed
outputs, lowering gaps, runtime errors, and oracle/spec disagreements remain
distinct outcomes. Integer/predicate results compare exactly. Floating-point
comparisons require an explicit case policy; there is
no default tolerance and mismatches do not rewrite expected results.

Selected curated cases carry independent spec expected outputs alongside the
JAX reference result. These comparisons check IREE and the reference evaluator
against the specified output.

## Version and target scope

The checkout's `third_party/stablehlo/stablehlo/dialect/Version.h` identifies
StableHLO 1.21.0, matching the case metadata. This is the tested specification
baseline; it does not claim support for every operation or every historical
serialized version.

The curated corpus also checks dynamic reshape, dynamic reduction, loop-carried
state, and an update that returns both its original and updated input. Integer
results compare exactly. These cases supplement the indexing corpus; they do
not establish complete StableHLO conformance or model-level state ownership.

Use `--target-backend` to select `llvm-cpu`, `vmvx`, `cuda`, `rocm`,
`vulkan-spirv`, or `metal-spirv`; `--device` overrides its default native driver.
Repeat `--compiler-arg=...` for target features. Each run retains its effective
case configuration, including backend flags and device, and includes them in
compiler cache identity. Unavailable compilers, drivers, and unsupported
capabilities remain failures. Run each applicable configuration explicitly;
a successful CPU run does not validate another target. WASM execution requires
a matching WASM runtime runner and remains outside this native runner.

Issue #25108 acceptance still requires linked model, placement, allocation and
target-matrix evidence. Shipping this harness does not close that checklist.
