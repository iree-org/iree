# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validate and benchmark pretrained Gemma 3 through Torchax/StableHLO on a selected native backend.

Run through experimental/torchax/run_bazel.py with the documented Python 3.12
requirements. Build //tools:iree-benchmark-module or supply a matching native
tool with --iree-benchmark-module before running.
Weights remain external; all KV tensors are explicit inputs and
outputs. Only the last token's logits are computed, as in autoregressive
inference. Native benchmark timing excludes tokenization, compilation and
parameter loading. JSON reports retain raw samples and exact configuration.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from smollm2_cpu import PrefixCache, unsupported_attention_version

MODEL_ID = "google/gemma-3-270m"
MODEL_REVISION = "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1"


NATIVE_DEVICES = {
    "llvm-cpu": "local-task",
    "vmvx": "local-task",
    "cuda": "cuda",
    "rocm": "hip",
    "vulkan-spirv": "vulkan",
    "metal-spirv": "metal",
}


def get_compiler_flags(args):
    """Return the requested backend configuration recorded with the results."""
    flags = list(args.compiler_arg)
    if args.target_backend == "llvm-cpu":
        flags.append(f"--iree-llvmcpu-target-cpu={args.target_cpu}")
    if args.optimized:
        flags.extend(
            [
                "--iree-opt-level=O3",
                "--iree-opt-data-tiling",
                "--iree-llvmcpu-enable-ukernels=all",
                "--iree-llvmcpu-target-cpu-features=host",
            ]
        )
    return flags


class CachedGemma3(torch.nn.Module):
    """Keep the original Gemma modules, with explicit cache state and masks."""

    def __init__(self, model, capacity):
        super().__init__()
        self.model = model
        config = model.config
        shape = (1, config.num_key_value_heads, capacity, config.head_dim)
        for layer in range(config.num_hidden_layers):
            self.register_buffer(f"key_{layer}", torch.zeros(shape))
            self.register_buffer(f"value_{layer}", torch.zeros(shape))

    def forward(self, tokens, prefix_positions):
        end = prefix_positions.shape[0]
        positions = prefix_positions[end - tokens.shape[1] : end]
        distance = positions[:, None] - prefix_positions[None, :]
        masks = {
            "full_attention": (distance >= 0)[None, None, :, :],
            "sliding_attention": (
                (distance >= 0) & (distance < self.model.config.sliding_window)
            )[None, None, :, :],
        }
        hidden = self.model.model.embed_tokens(tokens)
        embeddings = {
            kind: self.model.model.rotary_emb(hidden, positions[None, :], kind)
            for kind in sorted(set(self.model.config.layer_types))
        }
        cache = PrefixCache(self, end)
        for kind, layer in zip(self.model.config.layer_types, self.model.model.layers):
            hidden = layer(
                hidden,
                attention_mask=masks[kind],
                position_embeddings=embeddings[kind],
                past_key_values=cache,
            )
        hidden = self.model.model.norm(hidden[:, -1:, :])
        return self.model.lm_head(hidden)


def load_model(args):
    return CachedGemma3(
        AutoModelForCausalLM.from_pretrained(
            args.model_dir, dtype=torch.float32, attn_implementation="sdpa"
        ).eval(),
        args.capacity,
    ).eval()


def export_programs(args):
    import iree_torchax

    model = load_model(args)
    programs = {}
    prefill_length = torch.export.Dim("prefill", min=2, max=args.capacity - 1)
    for name, count, length, shapes in (
        (
            "prefill",
            3,
            3,
            ({1: prefill_length}, {0: prefill_length}),
        ),
        (
            "decode",
            1,
            4,
            ({}, {0: torch.export.Dim("prefix", min=2, max=args.capacity - 1)}),
        ),
    ):
        print(f"Exporting {name}", flush=True)
        begin = time.perf_counter()
        exported = torch.export.export(
            model,
            (torch.ones((1, count), dtype=torch.int64), torch.arange(length)),
            dynamic_shapes=shapes,
        )
        program, artifact = iree_torchax.exported_program_to_stablehlo(exported)
        text = str(artifact.mlir_module())
        assert (
            text.count('stablehlo.composite "torch.scaled_dot_product_attention"') == 18
        )
        (args.output_dir / f"{name}.export.mlir").write_text(text)
        (args.output_dir / f"{name}.mlir").write_text(
            iree_torchax.externalize_parameters(text, program.constant_names)
        )
        programs[name] = program
        print(f"Exported {name} in {time.perf_counter() - begin:.2f}s", flush=True)
    first = programs["prefill"]
    assert first.constant_names == programs["decode"].constant_names
    assert first.mutable_names == programs["decode"].mutable_names
    assert len(first.mutable_names) == 36
    iree_torchax.save_parameters(first, args.output_dir / "weights.irpa")
    with (args.output_dir / "weights.irpa").open("rb") as archive:
        archive_hash = hashlib.file_digest(archive, "sha256").hexdigest()
    metadata = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "f32",
        "capacity": args.capacity,
        "constant_names": first.constant_names,
        "mutable_names": first.mutable_names,
        "state_shapes": [list(x.shape) for x in first.mutable],
        "parameter_archive_sha256": archive_hash,
        "versions": {
            x: importlib.metadata.version(x)
            for x in ("torch", "torchax", "jax", "jaxlib", "transformers")
        },
    }
    (args.output_dir / "export.json").write_text(json.dumps(metadata, indent=2) + "\n")


def snapshot(model, metadata):
    buffers = dict(model.named_buffers())
    return [buffers[name].numpy().copy() for name in metadata["mutable_names"]]


def make_reference(args, metadata):
    model = load_model(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    tokens = tokenizer(args.prompt, return_tensors="pt")["input_ids"]
    prefix = tokens.clone()
    reference = []
    generated = []
    for step in range(args.decode_steps + 1):
        with torch.no_grad():
            logits = model(tokens, torch.arange(prefix.shape[1]))
            full = model.model(prefix, use_cache=False, logits_to_keep=1).logits
        np.testing.assert_allclose(logits.numpy(), full.numpy(), rtol=1e-4, atol=1e-4)
        reference.append(
            {
                "tokens": tokens.numpy(),
                "length": prefix.shape[1],
                "logits": logits.numpy(),
                "state": snapshot(model, metadata),
            }
        )
        predicted = int(logits[0, -1].argmax())
        generated.append(predicted)
        tokens = torch.tensor([[predicted]])
        prefix = torch.cat((prefix, tokens), dim=1)
    print(
        "Cached Torch matches full-prefix Torch:",
        tokenizer.decode(generated),
        flush=True,
    )
    # Fixed benchmark profiles: 32-token prefill and one token at prefix 33.
    prompt = tokenizer(args.prompt, return_tensors="pt")["input_ids"]
    repeated = prompt.repeat(
        1, (args.prefill_length + prompt.shape[1] - 1) // prompt.shape[1]
    )
    prefill_tokens = repeated[:, : args.prefill_length].contiguous()
    for name in metadata["mutable_names"]:
        dict(model.named_buffers())[name].zero_()
    with torch.no_grad():
        prefill_logits = model(prefill_tokens, torch.arange(args.prefill_length))
    decode_state = snapshot(model, metadata)
    decode_tokens = prefill_logits[:, -1].argmax(dim=-1, keepdim=True)
    fixtures = {
        "prefill": (
            [np.zeros(shape, np.float32) for shape in metadata["state_shapes"]],
            prefill_tokens.numpy(),
            np.arange(args.prefill_length, dtype=np.int64),
        ),
        "decode": (
            decode_state,
            decode_tokens.numpy(),
            np.arange(args.prefill_length + 1, dtype=np.int64),
        ),
    }
    # Validate exactly the profiles timed by the native benchmark as well as
    # the shorter symbolic-length generation above.
    with torch.no_grad():
        full = model.model(prefill_tokens, use_cache=False, logits_to_keep=1).logits
    np.testing.assert_allclose(
        prefill_logits.numpy(), full.numpy(), rtol=1e-4, atol=1e-4
    )
    reference.append(
        {
            "reset": True,
            "kind": "benchmark_fixture",
            "tokens": prefill_tokens.numpy(),
            "length": args.prefill_length,
            "logits": prefill_logits.numpy(),
            "state": decode_state,
        }
    )
    with torch.no_grad():
        decode_logits = model(decode_tokens, torch.arange(args.prefill_length + 1))
        full = model.model(
            torch.cat((prefill_tokens, decode_tokens), dim=1),
            use_cache=False,
            logits_to_keep=1,
        ).logits
    np.testing.assert_allclose(
        decode_logits.numpy(), full.numpy(), rtol=1e-4, atol=1e-4
    )
    reference.append(
        {
            "kind": "benchmark_fixture",
            "tokens": decode_tokens.numpy(),
            "length": args.prefill_length + 1,
            "logits": decode_logits.numpy(),
            "state": snapshot(model, metadata),
        }
    )
    return model, reference, fixtures, tokenizer.decode(generated)


def compile_programs(args, fallback):
    from iree.compiler import tools

    mode = "fallback" if fallback else "specialized"
    compiled = {}
    for name in ("prefill", "decode"):
        text = (args.output_dir / f"{name}.mlir").read_text()
        if fallback:
            text = unsupported_attention_version(text)
        flags = get_compiler_flags(args)
        begin = time.perf_counter()
        lowered = tools.compile_str(
            text,
            input_type="stablehlo",
            target_backends=[args.target_backend],
            extra_args=[*flags, "--compile-to=input"],
        ).decode()
        assert ("iree_linalg_ext.attention" in lowered) != fallback
        (args.output_dir / f"{mode}-{name}.input.mlir").write_text(lowered)
        print(f"Compiling {mode} {name}", flush=True)
        binary = tools.compile_str(
            text,
            input_type="stablehlo",
            target_backends=[args.target_backend],
            extra_args=flags,
        )
        (args.output_dir / f"{mode}-{name}.vmfb").write_bytes(binary)
        compiled[name] = {
            "binary": binary,
            "compile_seconds": time.perf_counter() - begin,
        }
    return compiled


def check_iree(args, metadata, compiled, reference):
    import iree.runtime as runtime

    runtime.flags.parse_flags(
        f"--task_topology_max_group_count={args.threads}",
        "--task_topology_favor=latency",
    )
    config = runtime.Config(args.device)
    parameters = runtime.ParameterIndex()
    parameters.load(str(args.output_dir / "weights.irpa"))
    provider = runtime.create_io_parameters_module(
        config.vm_instance, parameters.create_provider(scope="model")
    )
    contexts = {}
    mains = {}
    for name, artifact in compiled.items():
        module = runtime.VmModule.copy_buffer(config.vm_instance, artifact["binary"])
        contexts[name] = runtime.SystemContext(
            vm_modules=[provider, module], config=config
        )
        mains[name] = contexts[name].modules[module.name].main
    state = [np.zeros(shape, np.float32) for shape in metadata["state_shapes"]]
    checks = []
    for step, expected in enumerate(reference):
        if expected.get("reset"):
            state = [np.zeros(shape, np.float32) for shape in metadata["state_shapes"]]
        name = "prefill" if step == 0 or expected.get("reset") else "decode"
        *state, logits = mains[name](
            *state, expected["tokens"], np.arange(expected["length"], dtype=np.int64)
        )
        actual = logits.to_host()
        np.testing.assert_allclose(actual, expected["logits"], rtol=1e-4, atol=1e-4)
        cache_error = 0.0
        for output, target in zip(state, expected["state"], strict=True):
            value = output.to_host()
            np.testing.assert_allclose(value, target, rtol=1e-4, atol=1e-4)
            cache_error = max(cache_error, float(np.max(np.abs(value - target))))
        token = int(actual[0, -1].argmax())
        assert token == int(expected["logits"][0, -1].argmax())
        check = {
            "stage": name,
            "kind": expected.get("kind", "generation"),
            "prefix_length": expected["length"],
            "next_token": token,
            "max_logit_error": float(np.max(np.abs(actual - expected["logits"]))),
            "max_cache_error": cache_error,
        }
        checks.append(check)
        print("Checked", check, flush=True)
    return checks


def write_fixtures(args, fixtures):
    paths = {}
    for name, (state, tokens, positions) in fixtures.items():
        inputs = [*state, tokens, positions]
        paths[name] = []
        for ordinal, value in enumerate(inputs):
            path = args.output_dir / f"{name}-input-{ordinal}.npy"
            np.save(path, value)
            paths[name].append(path)
    return paths


def benchmark_native(args, mode, name, paths):
    report = args.output_dir / f"{mode}-{name}.benchmark.json"
    command = [
        str(args.iree_benchmark_module),
        f"--module={args.output_dir / f'{mode}-{name}.vmfb'}",
        f"--parameters=model={args.output_dir / 'weights.irpa'}",
        f"--device={args.device}",
        "--function=main",
        f"--task_topology_max_group_count={args.threads}",
        "--task_topology_favor=latency",
        "--batch_size=1",
        "--benchmark_min_warmup_time=0.5",
        f"--benchmark_min_time={args.min_time}s",
        f"--benchmark_repetitions={args.repetitions}",
        f"--benchmark_out={report}",
        "--benchmark_out_format=json",
    ]
    command.extend(f"--input=@{path}" for path in paths[name])
    completed = subprocess.run(command, capture_output=True, text=True)
    (args.output_dir / f"{mode}-{name}.benchmark.log").write_text(
        completed.stdout + "\n" + completed.stderr
    )
    completed.check_returncode()
    results = json.loads(report.read_text())
    iterations = [x for x in results["benchmarks"] if x.get("run_type") == "iteration"]
    scales = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}
    latency = np.array([x["real_time"] * scales[x["time_unit"]] for x in iterations])
    median = float(np.median(latency))
    result = {
        "median_ms": median,
        "min_ms": float(latency.min()),
        "max_ms": float(latency.max()),
        "repetition_ms": latency.tolist(),
        "tokens_per_second": (args.prefill_length if name == "prefill" else 1)
        * 1000
        / median,
        "command": command,
    }
    print(
        f"Benchmark {mode} {name}:",
        {key: value for key, value in result.items() if key != "command"},
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--prefill-length", type=int, default=32)
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--target-cpu", default="host")
    parser.add_argument(
        "--target-backend", choices=tuple(NATIVE_DEVICES), default="llvm-cpu"
    )
    parser.add_argument("--device")
    parser.add_argument("--compiler-arg", action="append", default=[])
    parser.add_argument(
        "--attention-mode", choices=("both", "specialized", "fallback"), default="both"
    )
    parser.add_argument(
        "--optimized",
        action="store_true",
        help="enable global O3, data tiling, all ukernels, and host CPU features",
    )
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--min-time", type=float, default=1.0)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument(
        "--iree-benchmark-module",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "bazel-bin/tools/iree-benchmark-module",
        help="native benchmark tool with the selected backend's runtime driver",
    )
    parser.add_argument("--reuse-export", action="store_true")
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="re-time already validated artifacts without recompiling",
    )
    parser.add_argument("--export-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.optimized and args.target_backend != "llvm-cpu":
        parser.error("--optimized configures LLVM CPU only")
    if args.capacity < 5 or not 2 <= args.prefill_length < args.capacity:
        parser.error(
            "capacity must be at least 5 and prefill length must be in [2, capacity)"
        )
    if (
        args.decode_steps < 1
        or args.prefill_length + args.decode_steps >= args.capacity
    ):
        parser.error("decode steps must be positive and fit in cache capacity")
    args.device = args.device or NATIVE_DEVICES[args.target_backend]
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    if args.benchmark_only:
        result_path = args.output_dir / "results.json"
        result = json.loads(result_path.read_text())
        if (
            result["backend"] != args.target_backend
            or result["driver"] != args.device
            or result["compiler_flags"] != get_compiler_flags(args)
        ):
            parser.error(
                "--benchmark-only must match the validated backend, device and compiler flags"
            )
        # Preserve earlier observations instead of replacing a noisy run with
        # an unexplained best sample. Both modes use the same timing settings.
        history = result.setdefault("benchmark_history", [])
        history.append(
            {mode: dict(data["benchmarks"]) for mode, data in result["modes"].items()}
        )
        metadata = result["export"]
        paths = {
            name: [
                args.output_dir / f"{name}-input-{i}.npy"
                for i in range(len(metadata["state_shapes"]) + 2)
            ]
            for name in ("prefill", "decode")
        }
        for mode in (
            name for name in ("fallback", "specialized") if name in result["modes"]
        ):
            for name in ("decode", "prefill"):
                # Keep the original reports as well as their extracted times.
                report = args.output_dir / f"{mode}-{name}.benchmark.json"
                preserved = report.with_name(
                    f"{mode}-{name}.previous-{len(history)}.benchmark.json"
                )
                preserved.write_bytes(report.read_bytes())
                result["modes"][mode]["benchmarks"][name] = benchmark_native(
                    args, mode, name, paths
                )
        result["threads"] = args.threads
        result["benchmark_settings"] = {
            "warmup_seconds": 0.5,
            "min_time_seconds": args.min_time,
            "repetitions": args.repetitions,
        }
        result["benchmark_topology"] = (
            "physical_cores, favor=latency, max_groups=" + str(args.threads)
        )
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        return
    if args.export_only:
        export_programs(args)
        return
    if not args.reuse_export:
        subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--export-only"], check=True
        )
    metadata = json.loads((args.output_dir / "export.json").read_text())
    assert metadata["capacity"] == args.capacity
    model, reference, fixtures, generated = make_reference(args, metadata)
    paths = write_fixtures(args, fixtures)
    del model
    gc.collect()
    result = {
        "export": metadata,
        "platform": platform.platform(),
        "backend": args.target_backend,
        "driver": args.device,
        "target_cpu": args.target_cpu,
        "optimized": args.optimized,
        "compiler_flags": get_compiler_flags(args),
        "threads": args.threads,
        "prefill_length": args.prefill_length,
        "decode_prefix_length": args.prefill_length + 1,
        "generated_text": generated,
        "rtol": 1e-4,
        "atol": 1e-4,
        "reference_checked_against_full_prefix": True,
        "benchmark_settings": {
            "warmup_seconds": 0.5,
            "min_time_seconds": args.min_time,
            "repetitions": args.repetitions,
        },
        "modes": {},
    }
    for fallback in (False, True):
        if args.attention_mode != "both" and fallback != (
            args.attention_mode == "fallback"
        ):
            continue
        mode = "fallback" if fallback else "specialized"
        compiled = compile_programs(args, fallback)
        checks = check_iree(args, metadata, compiled, reference)
        timings = {name: benchmark_native(args, mode, name, paths) for name in compiled}
        result["modes"][mode] = {
            "checks": checks,
            "benchmarks": timings,
            "compile_seconds": {
                name: x["compile_seconds"] for name, x in compiled.items()
            },
        }
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
