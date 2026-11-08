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
environment that has `jaxlib` installed. The focused validation described below
used NumPy 2.5.3 and jaxlib 0.12.0.dev20261016. The generated oracle declaration
uses `reported-in-metadata`; each successful oracle process records its actual
installed jaxlib version in its metadata and result. Keep the reference
environment separate from IREE's build dependencies.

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

The generated corpus contains 202 cases: 193 deterministic
gather/scatter/reduce-window cases, five curated scatter cases, and four
dynamic-shape/control-flow/state cases. The curated scatter cases cover static
and dynamic i64 scatter indices, legal indexed/window overlap, a partially
out-of-bounds update window, and a verifier-invalid scatter shape. Invalid cases
have an explicit execution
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

The case metadata targets the checkout's StableHLO baseline, labelled 1.21.0.
`third_party/stablehlo/stablehlo/dialect/Version.h` reports current VHLO version
1.21.0 and minimum version 0.9.0. Those are portable-serialisation version
bounds, not proof of semantic conformance. This harness passes textual IR to
the compiler and evaluator; it does not test that serialisation interval.
The validated jaxlib evaluator reports current StableHLO version 1.23.0, so it
is a newer cross-check, rather than an independent 1.21.0 implementation.
Hand-authored expected arrays provide a second check for selected indexing,
dynamic-shape, control-flow and state cases. No complete-operation or
historical-version compatibility claim follows from these checks.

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

## Focused validation and issue evidence

The 2026-11-08 local validation selected 13 existing cases: zero-length and
out-of-bounds indexing, wide scatter indices, overlapping and partial windows,
the invalid scatter shape, dynamic reshape/reduction, loop-carried state, and
retention of an updated tensor's original value. LLVM CPU, VMVX and Metal each
passed 12 cases and rejected the invalid case with the expected diagnostic.
The harness self-tests also passed process-failure, output-decoding,
classification, CLI-error and immutable-snapshot checks. The 202 generated
cases, 39 focused results and three build snapshots validated against their
JSON schemas. This selection does not revalidate the complete generated corpus.

The issue checklist below maps each requirement to its owning implementation
and focused evidence. Full applicable CI is still required before merge and
issue closure; local preparation is not that acceptance decision.

| Issue requirement | Implementation and local evidence |
| --- | --- |
| Reproducible PyTorch → TorchAX → StableHLO → IREE inference | [TorchAX reproduction commands](../../../../experimental/torchax/README.md); separate-process symbolic export, external parameters and pretrained model comparisons. |
| Extensible matching, lowering and decomposition fallback | `TargetRegistryTest.cpp` in the StableHLO conversion plugin and `torchax_registry_test.py` cover registry matching and isolation. Unsupported attention version 2 exercises decomposition in both model harnesses. |
| Attention for the initial workload | `torch_attention_composites.mlir`, `dynamic_gqa_attention.mlir`, and `torchax_attention_test.py`; specialisation/fallback comparisons include masks, head sizes and grouped-query attention. |
| Placement through specialisation, fallback, nesting and helpers | StableHLO `composite_placement_*.mlir` fixtures and preprocessing affinity specialisation tests; owning placement checks passed before integrated model validation. |
| Input allocation, transfers and result readback | Device-group Python tests and the heterogeneous placement fixture run in both CPU/Metal device orders; Metal semaphore tests cover foreign waits and failure propagation. |
| Prefill and repeated decode with functional KV caches | The SmolLM2 harness checks logits, exact predicted tokens and all 60 returned cache tensors, forwarding every tensor into the next invocation. Retained and donated state passed native CPU/VMVX/Metal and WASI VMVX/LLVM checks at the stage-4 milestone. Integrated native checks passed again at this milestone with the same `rtol=atol=1e-4` policy. |
| Versioned conformance baseline and explicit limits | This README, the case/result/build schemas, and the independent expected arrays in the curated cases. The version and target limits above apply. |

Model comparisons check the cached Torch reference against full-prefix Torch
inference independently. The Gemma baseline passed both attention paths on
CPU, VMVX and Metal: 66 invocations covering eight decode steps, all 36 cache
tensors and the exact benchmark fixtures. A uniform-index lowering repair was
required for Metal; the owning GPU reduction fixture covers it for both NVIDIA
and AMD target configurations. Optimised CPU specialisation also passed its
11 invocations after removing full dynamic output copies before bufferisation.
Optimised decomposition remains under validation; its compilation failures
must be resolved before that path can supply acceptance evidence. Neither
timing samples nor one target's model results establish performance or
numerical behaviour on other targets.
