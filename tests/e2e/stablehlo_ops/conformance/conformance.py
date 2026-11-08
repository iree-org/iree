#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Artifact-preserving StableHLO differential runner for local/CI use."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_CASE = "iree.stablehlo.case.v1"
SCHEMA_RESULT = "iree.stablehlo.result.v1"
SPEC_VERSION = "1.21.0"
SEED = 0x51AB1E
DEFAULT_ROOT = Path(tempfile.gettempdir()) / "iree-stablehlo-conformance"
COMPILE_TIMEOUT = 120.0
RUNTIME_TIMEOUT = 60.0
ORACLE_TIMEOUT = 120.0


GATHER_DYNAMIC = """module {
  func.func @main(%x: tensor<?x4xi32>, %i: tensor<?x1xi32>) -> tensor<?x4xi32> {
    %y = "stablehlo.gather"(%x, %i) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>} : (tensor<?x4xi32>, tensor<?x1xi32>) -> tensor<?x4xi32>
    return %y : tensor<?x4xi32>
  }
}"""

SCATTER_DYNAMIC = """module {
  func.func @main(%x: tensor<?xi32>, %i: tensor<?x1xi32>, %u: tensor<?xi32>) -> tensor<?xi32> {
    %y = "stablehlo.scatter"(%x, %i, %u) ({
      ^bb0(%a: tensor<i32>, %b: tensor<i32>):
        %s = stablehlo.add %a, %b : tensor<i32>
        "stablehlo.return"(%s) : (tensor<i32>) -> ()
    }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>} : (tensor<?xi32>, tensor<?x1xi32>, tensor<?xi32>) -> tensor<?xi32>
    return %y : tensor<?xi32>
  }
}"""

WINDOW_DYNAMIC = """module {
  func.func @main(%x: tensor<?xi32>, %init: tensor<i32>) -> tensor<?xi32> {
    %y = "stablehlo.reduce_window"(%x, %init) ({
      ^bb0(%a: tensor<i32>, %b: tensor<i32>):
        %s = stablehlo.add %a, %b : tensor<i32>
        "stablehlo.return"(%s) : (tensor<i32>) -> ()
    }) {window_dimensions = array<i64: 3>, window_strides = array<i64: 2>, base_dilations = array<i64: 1>, window_dilations = array<i64: 1>, padding = dense<[[1, 2]]> : tensor<1x2xi64>} : (tensor<?xi32>, tensor<i32>) -> tensor<?xi32>
    return %y : tensor<?xi32>
  }
}"""

OVERLAP_SCATTER = """module {
  func.func @main(%operand: tensor<5xi32>, %indices: tensor<2x1xi32>, %updates: tensor<2x3xi32>) -> tensor<5xi32> {
    %result = "stablehlo.scatter"(%operand, %indices, %updates) ({
      ^bb0(%current: tensor<i32>, %update: tensor<i32>):
        %sum = stablehlo.add %current, %update : tensor<i32>
        stablehlo.return %sum : tensor<i32>
    }) {
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [1], inserted_window_dims = [],
        scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
    } : (tensor<5xi32>, tensor<2x1xi32>, tensor<2x3xi32>) -> tensor<5xi32>
    return %result : tensor<5xi32>
  }
}"""

PARTIAL_WINDOW_SCATTER = """module {
  func.func @main(%x: tensor<4xi32>, %i: tensor<1xi64>, %u: tensor<2xi32>) -> tensor<4xi32> {
    %result = "stablehlo.scatter"(%x, %i, %u) ({
      ^bb0(%old: tensor<i32>, %new: tensor<i32>):
        stablehlo.return %new : tensor<i32>
    }) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 0>} : (tensor<4xi32>, tensor<1xi64>, tensor<2xi32>) -> tensor<4xi32>
    return %result : tensor<4xi32>
  }
}"""

DYNAMIC_MODULES = {
    "gather": GATHER_DYNAMIC,
    "scatter": SCATTER_DYNAMIC,
    "reduce_window": WINDOW_DYNAMIC,
}


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(root: Path, path: Path, media_type: str | None = None) -> dict[str, str]:
    record: dict[str, str] = {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(path),
    }
    if media_type:
        record["media_type"] = media_type
    return record


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temp, path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def shell_capture(argv: list[str], timeout: float = 20.0) -> str:
    try:
        p = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (p.stdout + p.stderr).strip()


def discover_iree_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    candidates = [
        Path.cwd(),
        *Path.cwd().parents,
        Path(__file__).resolve().parent,
        *Path(__file__).resolve().parents,
    ]
    for candidate in candidates:
        if (candidate / "compiler").is_dir() and (
            candidate / "CMakeLists.txt"
        ).is_file():
            return candidate
    raise FileNotFoundError("cannot find IREE source root; pass --iree-root")


def is_untracked_build_input(name: str) -> bool:
    path = Path(name)
    if not (
        name == "CMakeLists.txt"
        or name.startswith(
            ("compiler/", "runtime/", "build_tools/", "cmake/", "tests/")
        )
    ):
        return False
    return path.suffix in {
        ".bazel",
        ".bzl",
        ".c",
        ".cc",
        ".cmake",
        ".cpp",
        ".h",
        ".inc",
        ".json",
        ".mlir",
        ".pdll",
        ".py",
        ".td",
        ".txt",
        ".yaml",
        ".yml",
    }


def hash_source_tree(repo: Path) -> tuple[str, list[dict[str, str]]]:
    """Fingerprints tracked and untracked build inputs without file contents."""
    listed = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-co", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    paths = sorted(p.decode() for p in listed.split(b"\0") if p)
    h = hashlib.sha256()
    untracked: list[dict[str, str]] = []
    tracked = {
        p.decode()
        for p in subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z"], check=True, capture_output=True
        ).stdout.split(b"\0")
        if p
    }
    for name in paths:
        if name not in tracked and not is_untracked_build_input(name):
            continue
        path = repo / name
        if not path.is_file():
            continue
        digest = sha256(path)
        h.update(name.encode() + b"\0" + bytes.fromhex(digest))
        if name not in tracked:
            untracked.append({"path": name, "sha256": digest})
    return h.hexdigest(), untracked


def create_build_snapshot(
    repo: Path,
    build_dir: Path,
    root: Path,
    compile_bin: Path | None = None,
    run_bin: Path | None = None,
    compiler_lib: Path | None = None,
    declared_manifest: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    compile_bin = compile_bin or build_dir / "tools/iree-compile"
    run_bin = run_bin or build_dir / "tools/iree-run-module"
    compiler_lib = compiler_lib or build_dir / "lib/libIREECompiler.so"
    if not compile_bin.is_file() or not run_bin.is_file():
        raise FileNotFoundError(f"expected tools in {build_dir}")
    source_hash, untracked = hash_source_tree(repo)
    diff = subprocess.run(
        ["git", "-C", str(repo), "diff", "--binary", "HEAD"],
        check=True,
        capture_output=True,
    ).stdout
    patch_hash = hashlib.sha256(diff).hexdigest()
    head = shell_capture(["git", "-C", str(repo), "rev-parse", "HEAD"])
    submodules = shell_capture(
        ["git", "-C", str(repo), "submodule", "status", "--recursive"]
    )
    cmake_cache = build_dir / "CMakeCache.txt"
    compile_commands = build_dir / "compile_commands.json"
    config_hash = hashlib.sha256()
    for file in (cmake_cache, compile_commands):
        if file.is_file():
            config_hash.update(file.name.encode() + bytes.fromhex(sha256(file)))
    toolchain = {
        "schema_version": "iree.stablehlo.build.v1",
        "capture_mode": "observed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repo_head": head,
            "tree_fingerprint": source_hash,
            "patch_fingerprint": patch_hash,
            "untracked_inputs": untracked,
            "submodules": {"status": submodules},
        },
        "build": {
            "build_dir": str(build_dir),
            "configuration_fingerprint": config_hash.hexdigest(),
        },
        "tools": {
            "iree_compile": {"path": str(compile_bin), "sha256": sha256(compile_bin)},
            "iree_run_module": {"path": str(run_bin), "sha256": sha256(run_bin)},
            "version_output": shell_capture([str(compile_bin), "--version"]),
        },
    }
    if compiler_lib.is_file():
        toolchain["tools"]["libIREECompiler"] = {
            "path": str(compiler_lib),
            "sha256": sha256(compiler_lib),
        }
    if cmake_cache.is_file():
        toolchain["build"]["cmake_cache"] = {
            "path": str(cmake_cache),
            "sha256": sha256(cmake_cache),
        }
    if compile_commands.is_file():
        toolchain["build"]["compile_commands"] = {
            "path": str(compile_commands),
            "sha256": sha256(compile_commands),
        }
    if declared_manifest is not None:
        manifest_data = json.loads(declared_manifest.read_text())
        expected_tools = manifest_data.get("tools", {})
        observed_tools = toolchain["tools"]
        manifest_comparison = {}
        for manifest_key, observed_key in (
            ("iree_compile", "iree_compile"),
            ("iree_run_module", "iree_run_module"),
            ("compiler_library", "libIREECompiler"),
        ):
            expected_entry = expected_tools.get(manifest_key)
            if manifest_key == "compiler_library" and expected_entry is None:
                expected_entry = expected_tools.get("libIREECompiler")
            expected = expected_entry.get("sha256") if expected_entry else None
            observed = observed_tools.get(observed_key, {}).get("sha256")
            if expected is not None:
                manifest_comparison[manifest_key] = {
                    "expected_sha256": expected,
                    "observed_sha256": observed,
                    "matches": expected == observed,
                }
        expected_source = manifest_data.get(
            "source_commit_equivalent", manifest_data.get("head")
        )
        source_comparison = None
        if expected_source is not None:
            source_comparison = {
                "expected_commit": expected_source,
                "observed_head": head,
                "matches": expected_source == head,
            }
        source_file_comparison = []
        for source_path, expected_hash in manifest_data.get("sources", {}).items():
            path = repo / source_path
            observed_hash = sha256(path) if path.is_file() else None
            source_file_comparison.append(
                {
                    "path": source_path,
                    "expected_sha256": expected_hash,
                    "observed_sha256": observed_hash,
                    "matches": expected_hash == observed_hash,
                }
            )
        toolchain["declared_build_manifest"] = {
            "path": str(declared_manifest.resolve()),
            "sha256": sha256(declared_manifest),
            "build_id": manifest_data.get("build_id"),
            "source_commit_equivalent": manifest_data.get("source_commit_equivalent"),
            "source_comparison": source_comparison,
            "source_file_comparison": source_file_comparison,
            "binary_comparison": manifest_comparison,
        }
    identity = {
        "schema_version": toolchain["schema_version"],
        "source": toolchain["source"],
        "build": toolchain["build"],
        "tools": toolchain["tools"],
        "declared_build_manifest": toolchain.get("declared_build_manifest"),
    }
    toolchain["build_id"] = hashlib.sha256(canonical(identity)).hexdigest()
    out = root / "build-snapshots" / toolchain["build_id"] / "build-snapshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        write_json(out, toolchain)
    return toolchain, out


def tensor_type(shape: tuple[int, ...], dtype: str = "i32") -> str:
    return "tensor<" + ("x".join(map(str, shape)) + "x" if shape else "") + dtype + ">"


def static_module(arg_types: list[str], result_type: str, body: str) -> str:
    sig = ", ".join(f"%x{i}: {t}" for i, t in enumerate(arg_types))
    return f"module {{\n  func.func @main({sig}) -> {result_type} {{\n    {body}\n    return %y : {result_type}\n  }}\n}}\n"


def module_for_case(op: str, args: list[np.ndarray]) -> tuple[str, str, dict[str, Any]]:
    arg_types = [tensor_type(tuple(a.shape)) for a in args]
    if op == "gather":
        n, _ = args[0].shape
        k = args[1].shape[0]
        result_type = tensor_type((k, 4))
        attrs = {
            "dimension_numbers": {
                "offset_dims": [1],
                "collapsed_slice_dims": [0],
                "start_index_map": [0],
                "index_vector_dim": 1,
            },
            "slice_sizes": [1, 4],
        }
        body = f'%y = "stablehlo.gather"(%x0, %x1) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}} : ({arg_types[0]}, {arg_types[1]}) -> {result_type}'
    elif op == "scatter":
        n = args[0].shape[0]
        k = args[1].shape[0]
        result_type = arg_types[0]
        attrs = {
            "dimension_numbers": {
                "inserted_window_dims": [0],
                "scatter_dims_to_operand_dims": [0],
                "index_vector_dim": 1,
            },
            "unique_indices": False,
            "updates_combine": "stablehlo.add",
        }
        body = f"""%y = "stablehlo.scatter"(%x0, %x1, %x2) ({{
      ^bb0(%a: tensor<i32>, %b: tensor<i32>):
        %s = stablehlo.add %a, %b : tensor<i32>
        "stablehlo.return"(%s) : (tensor<i32>) -> ()
    }}) {{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}} : ({arg_types[0]}, {arg_types[1]}, {arg_types[2]}) -> {result_type}"""
    else:
        n = args[0].shape[0]
        out_n = max(0, (n + 1 + 2 - 3) // 2 + 1)
        result_type = tensor_type((out_n,))
        attrs = {
            "window_dimensions": [3],
            "window_strides": [2],
            "base_dilations": [1],
            "window_dilations": [1],
            "padding": [[1, 2]],
            "reducer": "stablehlo.add",
        }
        body = f"""%y = "stablehlo.reduce_window"(%x0, %x1) ({{
      ^bb0(%a: tensor<i32>, %b: tensor<i32>):
        %s = stablehlo.add %a, %b : tensor<i32>
        "stablehlo.return"(%s) : (tensor<i32>) -> ()
    }}) {{window_dimensions = array<i64: 3>, window_strides = array<i64: 2>, base_dilations = array<i64: 1>, window_dilations = array<i64: 1>, padding = dense<[[1, 2]]> : tensor<1x2xi64>}} : ({arg_types[0]}, {arg_types[1]}) -> {result_type}"""
    return static_module(arg_types, result_type, body), result_type, attrs


def add_artifact(
    root: Path, relative: str, payload: bytes, media: str
) -> dict[str, str]:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return artifact(root, path, media)


def make_case(
    root: Path,
    case_id: str,
    op: str,
    args: list[np.ndarray],
    seed: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    source, result_type, attrs = module_for_case(op, args)
    module_art = add_artifact(
        root, f"cases/{case_id}/oracle.mlir", source.encode(), "text/x-mlir"
    )
    operand_records = []
    for i, array in enumerate(args):
        relative = f"cases/{case_id}/input-{i}.npy"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array, allow_pickle=False)
        operand_records.append(
            {
                "type": tensor_type(tuple(array.shape)),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "data": artifact(root, path, "application/x-npy"),
            }
        )
    dynamic_art = root / f"modules/{op}.mlir"
    if not dynamic_art.exists():
        dynamic_art.parent.mkdir(parents=True, exist_ok=True)
        dynamic_art.write_text(DYNAMIC_MODULES[op])
    case = {
        "schema_version": SCHEMA_CASE,
        "case_id": case_id,
        "spec": {
            "version": SPEC_VERSION,
            "clause": f"{op} operation semantics",
            "url": f"https://openxla.org/stablehlo/spec#{op.replace('_', '-')}",
        },
        "operation": op,
        "module": artifact(root, dynamic_art, "text/x-mlir"),
        "oracle_module": module_art,
        "operands": operand_records,
        "result_types": [result_type],
        "attributes": attrs,
        "seed": {
            "value": seed,
            "rng": "numpy.PCG64 via default_rng",
            "generator": "stablehlo_spec_probe_v1",
        },
        "parameters": params,
        "oracle_set": [
            {
                "name": "jaxlib.mlir.dialects.stablehlo.eval_module",
                "version": "reported-in-metadata",
                "role": "primary",
            },
        ],
        "expected_legality": {"status": "legal"},
        "execution_policy": {"compile_expectation": "success", "runtime": "execute"},
        "backend": {
            "name": "llvm-cpu",
            "flags": [
                "--iree-input-type=stablehlo",
                "--iree-hal-target-backends=llvm-cpu",
            ],
        },
        "comparison": {"mode": "exact", "signed_zero": "distinct"},
        "labels": ["ported-193", "dynamic-shape"],
    }
    return case


def make_explicit_case(
    root: Path,
    case_id: str,
    module: str,
    arrays: list[np.ndarray],
    params: dict[str, Any],
    expected_legality: dict[str, Any],
    spec_clause: str,
    result_type: str = "tensor<5xi32>",
    spec_expected_outputs: list[np.ndarray] | None = None,
    *,
    operation: str = "scatter",
    result_types: list[str] | None = None,
    oracle_module: str | None = None,
) -> dict[str, Any]:
    case_dir = root / "cases" / case_id
    module_art = add_artifact(
        root, f"cases/{case_id}/oracle.mlir", module.encode(), "text/x-mlir"
    )
    operands = []
    for i, array in enumerate(arrays):
        path = case_dir / f"input-{i}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array, allow_pickle=False)
        operands.append(
            {
                "type": tensor_type(
                    tuple(array.shape),
                    {
                        "int32": "i32",
                        "int64": "i64",
                        "float32": "f32",
                        "float16": "f16",
                    }.get(str(array.dtype), "i32"),
                ),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "data": artifact(root, path, "application/x-npy"),
            }
        )
    expected_output_records = []
    for i, array in enumerate(spec_expected_outputs or []):
        path = case_dir / f"spec-expected-output-{i}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array, allow_pickle=False)
        expected_output_records.append(
            {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "data": artifact(root, path, "application/x-npy"),
            }
        )
    return {
        "schema_version": SCHEMA_CASE,
        "case_id": case_id,
        "spec": {
            "version": SPEC_VERSION,
            "clause": spec_clause,
            "url": f"https://openxla.org/stablehlo/spec#{operation.replace('_', '-')}",
        },
        "operation": operation,
        "module": module_art,
        "oracle_module": (
            add_artifact(
                root,
                f"cases/{case_id}/oracle-static.mlir",
                oracle_module.encode(),
                "text/x-mlir",
            )
            if oracle_module is not None
            else module_art
        ),
        "operands": operands,
        "result_types": result_types or [result_type],
        "spec_expected_outputs": expected_output_records,
        "attributes": params,
        "seed": {
            "value": 0,
            "rng": "fixed explicit tensors",
            "generator": "hand-authored",
        },
        "parameters": params,
        "oracle_set": [
            {
                "name": "jaxlib.mlir.dialects.stablehlo.eval_module",
                "version": "reported-in-metadata",
                "role": "primary",
            },
        ],
        "expected_legality": expected_legality,
        "execution_policy": {
            "compile_expectation": (
                "reject" if expected_legality["status"] == "illegal" else "success"
            ),
            "runtime": (
                "skip" if expected_legality["status"] == "illegal" else "execute"
            ),
        },
        "backend": {
            "name": "llvm-cpu",
            "flags": [
                "--iree-input-type=stablehlo",
                "--iree-hal-target-backends=llvm-cpu",
            ],
        },
        "comparison": {"mode": "exact", "signed_zero": "distinct"},
        "labels": ["curated-regression", operation],
    }


def make_issue_cases(root: Path) -> list[dict[str, Any]]:
    """Create exact integer checks for shape, reduction, control flow and state."""
    cases = []
    definitions = [
        (
            "reshape-dynamic-shape",
            "dynamic_reshape",
            """module {
  func.func @main(%x: tensor<6xi32>, %shape: tensor<2xi64>) -> tensor<?x?xi32> {
    %y = stablehlo.dynamic_reshape %x, %shape : (tensor<6xi32>, tensor<2xi64>) -> tensor<?x?xi32>
    return %y : tensor<?x?xi32>
  }
}""",
            [np.arange(6, dtype=np.int32), np.array([2, 3], np.int64)],
            ["tensor<?x?xi32>"],
            [np.arange(6, dtype=np.int32).reshape(2, 3)],
        ),
        (
            "reduce-dynamic-extent",
            "reduce",
            """module {
  func.func @main(%x: tensor<?xi32>) -> tensor<i32> {
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %y = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<?xi32>, tensor<i32>) -> tensor<i32>
    return %y : tensor<i32>
  }
}""",
            [np.arange(6, dtype=np.int32)],
            ["tensor<i32>"],
            [np.array(15, np.int32)],
        ),
        (
            "while-loop-carried-state",
            "while",
            """module {
  func.func @main(%x: tensor<i32>) -> tensor<i32> {
    %y = stablehlo.while(%iter = %x) : tensor<i32>
    cond {
      %limit = stablehlo.constant dense<5> : tensor<i32>
      %continue = stablehlo.compare LT, %iter, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %continue : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i32>
      %next = stablehlo.add %iter, %one : tensor<i32>
      stablehlo.return %next : tensor<i32>
    }
    return %y : tensor<i32>
  }
}""",
            [np.array(1, np.int32)],
            ["tensor<i32>"],
            [np.array(5, np.int32)],
        ),
        (
            "state-update-retains-original",
            "dynamic_update_slice",
            """module {
  func.func @main(%x: tensor<4xi32>, %update: tensor<2xi32>, %offset: tensor<i32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %y = stablehlo.dynamic_update_slice %x, %update, %offset : (tensor<4xi32>, tensor<2xi32>, tensor<i32>) -> tensor<4xi32>
    return %x, %y : tensor<4xi32>, tensor<4xi32>
  }
}""",
            [
                np.arange(4, dtype=np.int32),
                np.array([7, 8], np.int32),
                np.array(1, np.int32),
            ],
            ["tensor<4xi32>", "tensor<4xi32>"],
            [np.arange(4, dtype=np.int32), np.array([0, 7, 8, 3], np.int32)],
        ),
    ]
    for case_id, operation, module, arrays, types, expected in definitions:
        # The evaluator uses concrete shapes; the compiler keeps dynamic types.
        oracle = module.replace("tensor<?x?xi32>", "tensor<2x3xi32>").replace(
            "tensor<?xi32>", "tensor<6xi32>"
        )
        cases.append(
            make_explicit_case(
                root,
                case_id,
                module,
                arrays,
                {},
                {"status": "legal"},
                f"{operation} operation semantics",
                spec_expected_outputs=expected,
                operation=operation,
                result_types=types,
                oracle_module=oracle,
            )
        )
    return cases


def generate_cases(root: Path) -> list[dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cases: list[dict[str, Any]] = []
    for n in range(1, 18):
        for k in (0, 1, 4, 9):
            x = rng.integers(-1000, 1000, (n, 4), dtype=np.int32)
            choices = np.array([-999, -1, 0, n - 1, n, n + 999], np.int32)
            idx = rng.choice(choices, size=(k, 1))
            cases.append(
                make_case(
                    root,
                    f"gather-n{n:02}-k{k:02}",
                    "gather",
                    [x, idx],
                    SEED,
                    {"n": n, "k": k},
                )
            )
    for n in range(1, 20):
        for k in (0, 1, 5, 11):
            x = rng.integers(-100, 101, (n,), dtype=np.int32)
            choices = np.array(
                [-n - 1, -1, 0, max(0, n // 2), n - 1, n, n + 2], np.int32
            )
            idx = rng.choice(choices, size=(k, 1))
            updates = rng.integers(-1000, 1001, (k,), dtype=np.int32)
            cases.append(
                make_case(
                    root,
                    f"scatter-n{n:02}-k{k:02}",
                    "scatter",
                    [x, idx, updates],
                    SEED,
                    {"n": n, "k": k},
                )
            )
    for n in range(1, 50):
        x = rng.integers(-1000, 1001, (n,), dtype=np.int32)
        init = np.array(0, np.int32)
        cases.append(
            make_case(
                root,
                f"reduce-window-n{n:02}",
                "reduce_window",
                [x, init],
                SEED,
                {"n": n},
            )
        )
    i64module = """module {
 func.func @main(%x: tensor<4xi32>, %i: tensor<1x1xi64>, %u: tensor<1xi32>) -> tensor<4xi32> {
  %y = \"stablehlo.scatter\"(%x, %i, %u) ({ ^bb0(%a: tensor<i32>, %b: tensor<i32>):
   %s = stablehlo.add %a, %b : tensor<i32>
   stablehlo.return %s : tensor<i32>
  }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>} : (tensor<4xi32>, tensor<1x1xi64>, tensor<1xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
 }
}""".replace(
        '\\"', '"'
    )
    cases.append(
        make_explicit_case(
            root,
            "scatter-i64-dynamic-value-4294967296",
            i64module,
            [
                np.zeros((4,), np.int32),
                np.array([[4294967296]], np.int64),
                np.array([7], np.int32),
            ],
            {
                "index": 4294967296,
                "expected": "all-zero output; index is out of bounds",
            },
            {"status": "legal", "reason": "out-of-bounds scatter index is ignored"},
            "scatter semantics: out-of-bounds result_index leaves results unchanged",
            result_type="tensor<4xi32>",
            spec_expected_outputs=[np.zeros((4,), np.int32)],
        )
    )
    static_i64module = """module {
 func.func @main(%x: tensor<4xi32>, %u: tensor<1xi32>) -> tensor<4xi32> {
  %i = stablehlo.constant dense<4294967296> : tensor<1x1xi64>
  %y = "stablehlo.scatter"(%x, %i, %u) ({ ^bb0(%a: tensor<i32>, %b: tensor<i32>):
   stablehlo.return %b : tensor<i32>
  }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>} : (tensor<4xi32>, tensor<1x1xi64>, tensor<1xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
 }
}"""
    cases.append(
        make_explicit_case(
            root,
            "scatter-i64-static-constant-4294967296",
            static_i64module,
            [np.zeros((4,), np.int32), np.array([7], np.int32)],
            {
                "index": 4294967296,
                "expected": "all-zero output; index is out of bounds",
            },
            {
                "status": "legal",
                "reason": "out-of-bounds result_index leaves results unchanged",
            },
            "scatter semantics: out-of-bounds result_index leaves results unchanged",
            result_type="tensor<4xi32>",
            spec_expected_outputs=[np.zeros((4,), np.int32)],
        )
    )
    cases.append(
        make_explicit_case(
            root,
            "scatter-overlap-indexed-window",
            OVERLAP_SCATTER,
            [
                np.zeros((5,), np.int32),
                np.array([[-1], [3]], np.int32),
                np.arange(6, dtype=np.int32).reshape(2, 3),
            ],
            {"indices": [-1, 3], "updates": [[0, 1, 2], [3, 4, 5]], "window_dims": [1]},
            {
                "status": "legal",
                "reason": "indexed operand windows may overlap; result_index is checked per updated element",
            },
            "scatter window/index semantics",
            result_type="tensor<5xi32>",
            spec_expected_outputs=[np.array([1, 2, 0, 3, 4], np.int32)],
        )
    )
    cases.append(
        make_explicit_case(
            root,
            "scatter-partial-window-negative-start",
            PARTIAL_WINDOW_SCATTER,
            [
                np.zeros((4,), np.int32),
                np.array([-1], np.int64),
                np.array([1, 2], np.int32),
            ],
            {"index": -1, "updates": [1, 2], "expected": [2, 0, 0, 0]},
            {
                "status": "legal",
                "reason": "the in-bounds suffix of a partially out-of-bounds window updates element zero",
            },
            "scatter semantics: result_index is checked for each update element",
            result_type="tensor<4xi32>",
            spec_expected_outputs=[np.array([2, 0, 0, 0], np.int32)],
        )
    )
    invalid_scatter = """module {
 func.func @main(%x: tensor<4xi32>, %i: tensor<1x2xi32>, %u: tensor<1xi32>) -> tensor<4xi32> {
  %y = "stablehlo.scatter"(%x, %i, %u) ({ ^bb0(%a: tensor<i32>, %b: tensor<i32>):
   stablehlo.return %b : tensor<i32>
  }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>} : (tensor<4xi32>, tensor<1x2xi32>, tensor<1xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
 }
}"""
    invalid = make_explicit_case(
        root,
        "scatter-invalid-index-vector-depth",
        invalid_scatter,
        [
            np.zeros((4,), np.int32),
            np.array([[0, 1]], np.int32),
            np.array([7], np.int32),
        ],
        {"index_vector_depth": 2, "scatter_dims_to_operand_dims": [0]},
        {
            "status": "illegal",
            "reason": "index vector size must match scatter_dims_to_operand_dims length",
            "expected_diagnostic": "scatter_dims_to_operand_dims",
        },
        "scatter shape constraint C19",
        result_type="tensor<4xi32>",
    )
    invalid["execution_policy"] = {"compile_expectation": "reject", "runtime": "skip"}
    cases.append(invalid)
    cases.extend(make_issue_cases(root))
    with (root / "cases.jsonl").open("w") as f:
        for case in cases:
            f.write(json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n")
    return cases


def process(
    argv: list[str], timeout: float, stdout_path: Path, stderr_path: Path
) -> dict[str, Any]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    status = "failed"
    exit_code: int | None = None
    sig: int | None = None
    detail = ""
    try:
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            child = subprocess.Popen(
                argv, stdout=stdout, stderr=stderr, start_new_session=True
            )
            try:
                exit_code = child.wait(timeout=timeout)
                if exit_code == 0:
                    status = "passed"
                elif exit_code < 0:
                    status = "crash"
                    sig = -exit_code
                else:
                    status = "failed"
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                status = "timeout"
                detail = f"exceeded {timeout:g}s"
    except OSError as e:
        detail = str(e)
    return {
        "status": status,
        "argv": argv,
        "timeout_seconds": timeout,
        "exit_code": exit_code,
        "signal": sig,
        "detail": detail,
        "duration_seconds": time.monotonic() - start,
    }


class ConfigurationError(Exception):
    pass


# Reference evaluators that run_case can execute.
IMPLEMENTED_ORACLES = frozenset({"jaxlib.mlir.dialects.stablehlo.eval_module"})


def select_cases(
    cases: list[dict[str, Any]], requested: list[str]
) -> list[dict[str, Any]]:
    """Returns the `requested` cases, or all of them when none is requested."""
    if not cases:
        raise ConfigurationError("the case corpus is empty")
    if not requested:
        return cases
    known = {case["case_id"] for case in cases}
    missing = [x for x in dict.fromkeys(requested) if x not in known]
    if missing:
        raise ConfigurationError(f"unknown case IDs: {', '.join(missing)}")
    selected = set(requested)
    return [case for case in cases if case["case_id"] in selected]


def validate_references(case: dict[str, Any]) -> None:
    names = [entry["name"] for entry in case["oracle_set"]]
    unknown = sorted(set(names) - IMPLEMENTED_ORACLES)
    if unknown:
        raise ConfigurationError(
            f"{case['case_id']}: unknown references: {', '.join(unknown)}"
        )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ConfigurationError(
            f"{case['case_id']}: duplicate references: {', '.join(duplicates)}"
        )


class OracleOutputError(Exception):
    pass


class DecodeError(Exception):
    pass


def load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise DecodeError(f"cannot decode {path.name}: {e}") from e
    if not isinstance(value, dict):
        raise DecodeError(f"{path.name} is not a JSON object")
    return value


def load_array(path: Path) -> np.ndarray:
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as e:
        raise DecodeError(f"cannot decode {path.name}: {e}") from e


def decode_oracle_outputs(
    metadata_path: Path, count: int
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Returns the oracle's metadata and its `count` validated output arrays."""
    if not metadata_path.exists():
        raise DecodeError("oracle succeeded without output metadata")
    metadata = load_json_object(metadata_path)
    items = metadata.get("outputs")
    if not isinstance(items, list):
        raise DecodeError("oracle metadata has no outputs list")
    if len(items) != count:
        raise DecodeError(f"oracle produced {len(items)} results; expected {count}")
    arrays = []
    for item in items:
        relative = item.get("path") if isinstance(item, dict) else None
        if not isinstance(relative, str) or ".." in Path(relative).parts:
            raise DecodeError("oracle output entry has no local path")
        p = metadata_path.parent / relative
        if not p.is_file():
            raise DecodeError(f"missing oracle result artifact: {p}")
        array = load_array(p)
        if list(array.shape) != item.get("shape") or str(array.dtype) != item.get(
            "dtype"
        ):
            raise DecodeError(f"oracle output metadata mismatch for {p}")
        arrays.append(array)
    return metadata, arrays


def normalize_oracle_output(output: Any, index: int) -> np.ndarray:
    converted = np.asarray(output)
    if converted.dtype == np.dtype(object):
        raise OracleOutputError(
            f"oracle output {index} cannot be represented as a numeric array"
        )
    return converted


def oracle_worker(
    module_path: Path,
    input_paths: list[Path],
    output_base: Path,
    expected_output_count: int,
) -> None:
    from jaxlib.mlir import ir
    from jaxlib.mlir._mlir_libs import _jax_mlir_ext
    from jaxlib.mlir.dialects import stablehlo

    arrays = [np.load(p, allow_pickle=False) for p in input_paths]
    dialect_registry = ir.DialectRegistry()
    _jax_mlir_ext.register_dialects(dialect_registry)
    with ir.Context() as context:
        context.append_dialect_registry(dialect_registry)
        context.load_all_available_dialects()
        stablehlo.register_dialect(context)
        with ir.Location.unknown(context=context):
            module = ir.Module.parse(module_path.read_text())
            func = next(
                op for op in module.body.operations if op.operation.name == "func.func"
            )
            block = func.regions[0].blocks[0]
            attrs = []
            for array, argument in zip(arrays, block.arguments, strict=True):
                argument_type = ir.RankedTensorType(argument.type)
                actual_type = ir.RankedTensorType.get(
                    array.shape,
                    argument_type.element_type,
                    loc=ir.Location.unknown(context=context),
                )
                attrs.append(ir.DenseElementsAttr.get(array, type=actual_type))
            outputs = stablehlo.eval_module(module, attrs)
            if len(outputs) != expected_output_count:
                raise OracleOutputError(
                    f"oracle produced {len(outputs)} results; expected {expected_output_count}"
                )
            converted = [
                normalize_oracle_output(output, index)
                for index, output in enumerate(outputs)
            ]
    meta = []
    for i, output in enumerate(converted):
        out = output_base.with_name(output_base.stem + f"-{i}.npy")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, output, allow_pickle=False)
        meta.append(
            {"path": out.name, "shape": list(output.shape), "dtype": str(output.dtype)}
        )
    from importlib.metadata import version

    output_base.write_text(
        json.dumps(
            {"outputs": meta, "packages": {"jaxlib": version("jaxlib")}},
            sort_keys=True,
        )
    )


def compare_arrays(
    lhs: np.ndarray, rhs: np.ndarray, policy: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype:
        return False, {
            "detail": f"shape/dtype differ: {lhs.shape}/{lhs.dtype} vs {rhs.shape}/{rhs.dtype}"
        }
    if policy["mode"] == "exact":
        equal = lhs.tobytes(order="C") == rhs.tobytes(order="C")
    elif policy["mode"] == "float_tolerance":
        equal = bool(
            np.allclose(
                lhs,
                rhs,
                atol=policy["atol"],
                rtol=policy["rtol"],
                equal_nan=policy.get("equal_nan", False),
            )
        )
        if equal and policy.get("signed_zero", "equal") == "distinct":
            zeros = (lhs == 0) & (rhs == 0)
            equal = bool(np.all(np.signbit(lhs[zeros]) == np.signbit(rhs[zeros])))
    else:
        return False, {
            "detail": "spec_defined comparison requires a reviewed comparator"
        }
    if equal:
        return True, {}
    if lhs.dtype.kind in "fc":
        equal_mask = (
            (lhs == rhs) | (np.isnan(lhs) & np.isnan(rhs))
            if policy.get("equal_nan")
            else (lhs == rhs)
        )
        diff = np.argwhere(~equal_mask)
    else:
        diff = np.argwhere(lhs != rhs)
    index = tuple(int(i) for i in diff[0]) if diff.size else ()
    return False, {
        "first_difference": list(index),
        "detail": f"lhs={lhs[index]!r}, rhs={rhs[index]!r}",
    }


def reference_disagrees_with_spec(
    expected_outputs: list[np.ndarray],
    oracle_outputs: dict[str, list[np.ndarray]],
    policy: dict[str, Any],
) -> bool:
    if not expected_outputs:
        return False
    for outputs in oracle_outputs.values():
        if len(outputs) != len(expected_outputs):
            return True
        if any(
            not compare_arrays(expected, actual, policy)[0]
            for expected, actual in zip(expected_outputs, outputs, strict=True)
        ):
            return True
    return False


def classify_outcome(
    compile_status: str,
    runtime_status: str,
    oracle_statuses: list[str],
    expected_legality: str,
    has_reference_disagreement: bool,
    all_comparisons_match: bool,
    compile_expectation: str = "success",
    runtime_policy: str = "execute",
    oracle_policy: str = "run",
    rejection_confirmed: bool = True,
) -> str:
    if has_reference_disagreement:
        return "reference_disagreement"
    statuses = [compile_status, runtime_status, *oracle_statuses]
    if "timeout" in statuses:
        return "timeout"
    if "crash" in statuses:
        return "crash"
    if compile_expectation == "reject":
        if compile_status == "passed":
            return "unexpected_acceptance"
        if compile_status == "failed" and rejection_confirmed:
            return "expected_rejection"
        return "compile_failure"
    if compile_status == "invalid_output":
        return "compile_failure"
    if compile_status != "passed":
        return "lowering_gap" if expected_legality == "legal" else "expected_rejection"
    if runtime_policy == "skip":
        return "unresolved"
    if runtime_status != "passed":
        return "runtime_failure"
    if oracle_policy == "skip":
        return "unresolved"
    if any(status in ("invalid_output", "failed") for status in oracle_statuses):
        return "oracle_failure"
    if oracle_statuses and all(status == "unsupported" for status in oracle_statuses):
        return "oracle_unsupported"
    if any(status == "unsupported" for status in oracle_statuses):
        return "oracle_failure"
    if not oracle_statuses or any(status != "passed" for status in oracle_statuses):
        return "oracle_failure"
    return "pass" if all_comparisons_match else "spec_violation"


def is_expected_outcome(classification: str) -> bool:
    return classification in ("pass", "expected_rejection")


def run_case(
    case: dict[str, Any],
    root: Path,
    build_snapshot: dict[str, Any],
    snapshot_path: Path,
    reference_python: str,
    timeout_scale: float,
    skip_oracles: bool = False,
) -> dict[str, Any]:
    run_start = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    run_id = f"{case['case_id']}-{build_snapshot['build_id'][:12]}-{time.time_ns()}"
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "case.json", case)
    module_path = root / case["module"]["path"]
    oracle_module = root / case["oracle_module"]["path"]
    input_paths = [root / x["data"]["path"] for x in case["operands"]]
    compile_bin = Path(build_snapshot["tools"]["iree_compile"]["path"])
    run_bin = Path(build_snapshot["tools"]["iree_run_module"]["path"])
    module_bytes = module_path.read_bytes()
    compile_identity = {
        "iree_compile": build_snapshot["tools"]["iree_compile"]["sha256"],
        "compiler_library": build_snapshot["tools"]
        .get("libIREECompiler", {})
        .get("sha256"),
        "configuration": build_snapshot["build"]["configuration_fingerprint"],
        "build_id": build_snapshot["build_id"],
        "backend": case["backend"],
    }
    compile_key = hashlib.sha256(module_bytes + canonical(compile_identity)).hexdigest()
    cache = root / "compiled" / f"{compile_key}.vmfb"
    compile_result: dict[str, Any]
    if cache.exists():
        compile_result = {
            "status": "passed",
            "argv": [],
            "timeout_seconds": COMPILE_TIMEOUT,
            "exit_code": 0,
            "signal": None,
            "detail": "cache hit",
            "duration_seconds": 0.0,
        }
    else:
        cache.parent.mkdir(parents=True, exist_ok=True)
        compile_result = process(
            [
                str(compile_bin),
                str(module_path),
                *case["backend"]["flags"],
                "-o",
                str(cache),
            ],
            COMPILE_TIMEOUT * timeout_scale,
            run_dir / "compile.stdout",
            run_dir / "compile.stderr",
        )
        if compile_result["status"] == "passed" and not cache.is_file():
            compile_result["status"] = "invalid_output"
            compile_result["detail"] = "compiler succeeded without producing a VMFB"
        if compile_result["status"] != "passed":
            cache.unlink(missing_ok=True)
    if cache.exists():
        compile_result["output"] = artifact(root, cache, "application/x-iree-vmfb")
    if (run_dir / "compile.stdout").exists():
        compile_result["stdout"] = artifact(
            root, run_dir / "compile.stdout", "text/plain"
        )
        compile_result["stderr"] = artifact(
            root, run_dir / "compile.stderr", "text/plain"
        )
    validate_references(case)
    oracle_entries = case["oracle_set"]
    oracle_results = []
    oracle_arrays_by_name: dict[str, list[np.ndarray]] = {}
    if case["execution_policy"]["runtime"] == "skip" or skip_oracles:
        skip_reason = (
            "case policy skips oracle evaluation"
            if case["execution_policy"]["runtime"] == "skip"
            else "reference execution disabled by command line"
        )
        oracle_results = [
            {
                "name": entry["name"],
                "version": entry["version"],
                "status": "not_run",
                "detail": skip_reason,
            }
            for entry in oracle_entries
        ]
    else:
        for entry in oracle_entries:
            name = entry["name"]
            base = run_dir / "oracle-native.json"
            output_count = len(case["result_types"])
            argv = [
                reference_python,
                str(Path(__file__).resolve()),
                "--oracle-worker",
                str(oracle_module),
                str(base),
                str(output_count),
                *map(str, input_paths),
            ]
            process_record = process(
                argv,
                ORACLE_TIMEOUT * timeout_scale,
                run_dir / "oracle-native.stdout",
                run_dir / "oracle-native.stderr",
            )
            if (
                process_record["status"] == "failed"
                and process_record["exit_code"] == 69
            ):
                process_record["status"] = "unsupported"
                process_record["detail"] = (
                    "oracle explicitly reports unsupported operation"
                )
            elif (
                process_record["status"] == "failed"
                and process_record["exit_code"] == 70
            ):
                process_record["status"] = "invalid_output"
                process_record["detail"] = (
                    "oracle returned an unexpected number of outputs"
                )
            elif process_record["status"] == "failed":
                diagnostic_text = (
                    (run_dir / "oracle-native.stderr")
                    .read_text(errors="replace")
                    .lower()
                )
                if any(
                    marker in diagnostic_text
                    for marker in (
                        "notimplementederror",
                        "not implemented",
                        "unsupported operation",
                    )
                ):
                    process_record["status"] = "unsupported"
                    process_record["detail"] = (
                        "oracle explicitly reports unsupported operation"
                    )
            output_arts = []
            metadata_path = base
            metadata: dict[str, Any] | None = None
            if process_record["status"] == "passed":
                try:
                    metadata, arrays = decode_oracle_outputs(
                        metadata_path, output_count
                    )
                    oracle_arrays_by_name[name] = arrays
                    output_arts = [
                        artifact(
                            root,
                            metadata_path.parent / item["path"],
                            "application/x-npy",
                        )
                        for item in metadata["outputs"]
                    ]
                except DecodeError as e:
                    process_record["status"] = "invalid_output"
                    process_record["detail"] = str(e)
            oracle_record = {
                "name": name,
                "version": "reported-in-metadata",
                **process_record,
                "outputs": output_arts,
                "stdout": artifact(
                    root, run_dir / "oracle-native.stdout", "text/plain"
                ),
                "stderr": artifact(
                    root, run_dir / "oracle-native.stderr", "text/plain"
                ),
            }
            if metadata_path.exists():
                oracle_record["metadata"] = artifact(
                    root, metadata_path, "application/json"
                )
                if metadata is not None:
                    oracle_record["package_versions"] = metadata.get("packages", {})
            oracle_results.append(oracle_record)

    runtime_result: dict[str, Any]
    runtime_arrays: list[np.ndarray] = []
    runtime_outs = [
        run_dir / f"runtime-output-{i}.npy" for i in range(len(case["result_types"]))
    ]
    if compile_result["status"] != "passed":
        runtime_result = {
            "status": "not_run",
            "argv": [],
            "timeout_seconds": RUNTIME_TIMEOUT,
            "exit_code": None,
            "signal": None,
            "detail": "compile did not produce a VMFB",
            "duration_seconds": 0.0,
        }
    elif case["execution_policy"]["runtime"] == "skip":
        runtime_result = {
            "status": "not_run",
            "argv": [],
            "timeout_seconds": RUNTIME_TIMEOUT,
            "exit_code": None,
            "signal": None,
            "detail": "runtime execution skipped by case policy",
            "duration_seconds": 0.0,
        }
    else:
        device = case["backend"].get("device", "local-task")
        argv = [
            str(run_bin),
            f"--device={device}",
            f"--module={cache}",
            "--function=main",
        ]
        argv.extend(f"--input=@{p}" for p in input_paths)
        argv.extend(f"--output=@{p}" for p in runtime_outs)
        runtime_result = process(
            argv,
            RUNTIME_TIMEOUT * timeout_scale,
            run_dir / "runtime.stdout",
            run_dir / "runtime.stderr",
        )
        present_outputs = [p for p in runtime_outs if p.exists()]
        if (
            len(present_outputs) != len(runtime_outs)
            and runtime_result["status"] == "passed"
        ):
            runtime_result["status"] = "invalid_output"
            runtime_result["detail"] = (
                f"runtime wrote {len(present_outputs)} outputs; expected {len(runtime_outs)}"
            )
        # Outputs of a failed run stay as artifacts but are never compared.
        if runtime_result["status"] == "passed":
            try:
                runtime_arrays = [load_array(p) for p in runtime_outs]
            except DecodeError as e:
                runtime_result["status"] = "invalid_output"
                runtime_result["detail"] = str(e)
        if present_outputs:
            runtime_result["outputs"] = [
                artifact(root, p, "application/x-npy") for p in present_outputs
            ]
        runtime_result["stdout"] = artifact(
            root, run_dir / "runtime.stdout", "text/plain"
        )
        runtime_result["stderr"] = artifact(
            root, run_dir / "runtime.stderr", "text/plain"
        )

    comparison_records = []
    spec_expected_arrays = [
        np.load(root / item["data"]["path"], allow_pickle=False)
        for item in case.get("spec_expected_outputs", [])
    ]
    oracle_arrays: dict[str, list[np.ndarray]] = {}
    for result in oracle_results:
        if result["status"] == "passed":
            oracle_arrays["native"] = oracle_arrays_by_name[result["name"]]
    if spec_expected_arrays:
        for short, arrays in oracle_arrays.items():
            if len(arrays) != len(spec_expected_arrays):
                comparison_records.append(
                    {
                        "lhs": "spec_expected",
                        "rhs": short,
                        "output_index": 0,
                        "status": "mismatch",
                        "detail": f"output arity differs: {len(spec_expected_arrays)} vs {len(arrays)}",
                    }
                )
                continue
            for i, expected_arr in enumerate(spec_expected_arrays):
                same, detail = compare_arrays(
                    expected_arr, arrays[i], case["comparison"]
                )
                comparison_records.append(
                    {
                        "lhs": "spec_expected",
                        "rhs": short,
                        "output_index": i,
                        "status": "match" if same else "mismatch",
                        **detail,
                    }
                )
    if runtime_arrays:
        for short, arrays in oracle_arrays.items():
            if len(arrays) != len(runtime_arrays):
                comparison_records.append(
                    {
                        "lhs": short,
                        "rhs": "iree_runtime",
                        "output_index": 0,
                        "status": "mismatch",
                        "detail": f"output arity differs: {len(arrays)} vs {len(runtime_arrays)}",
                    }
                )
                continue
            for i, runtime_arr in enumerate(runtime_arrays):
                same, detail = compare_arrays(
                    arrays[i], runtime_arr, case["comparison"]
                )
                comparison_records.append(
                    {
                        "lhs": short,
                        "rhs": "iree_runtime",
                        "output_index": i,
                        "status": "match" if same else "mismatch",
                        **detail,
                    }
                )
        if spec_expected_arrays:
            if len(runtime_arrays) != len(spec_expected_arrays):
                comparison_records.append(
                    {
                        "lhs": "spec_expected",
                        "rhs": "iree_runtime",
                        "output_index": 0,
                        "status": "mismatch",
                        "detail": f"output arity differs: {len(spec_expected_arrays)} vs {len(runtime_arrays)}",
                    }
                )
            else:
                for i, expected_arr in enumerate(spec_expected_arrays):
                    same, detail = compare_arrays(
                        expected_arr, runtime_arrays[i], case["comparison"]
                    )
                    comparison_records.append(
                        {
                            "lhs": "spec_expected",
                            "rhs": "iree_runtime",
                            "output_index": i,
                            "status": "match" if same else "mismatch",
                            **detail,
                        }
                    )

    has_spec_disagreement = reference_disagrees_with_spec(
        spec_expected_arrays, oracle_arrays, case["comparison"]
    )
    runtime_matches = [r for r in comparison_records if r["rhs"] == "iree_runtime"]
    all_oracles_passed = bool(oracle_entries) and len(oracle_arrays) == len(
        oracle_entries
    )
    expected_runtime_comparisons = len(case["result_types"]) * len(oracle_results)
    expected_runtime_comparisons += len(spec_expected_arrays)
    all_comparisons_match = (
        all_oracles_passed
        and len(runtime_matches) == expected_runtime_comparisons
        and bool(comparison_records)
        and all(r["status"] == "match" for r in comparison_records)
    )
    expected_diagnostic = (
        case["expected_legality"].get("expected_diagnostic", "").lower()
    )
    compile_diagnostic = ""
    if (run_dir / "compile.stderr").exists():
        compile_diagnostic = (
            (run_dir / "compile.stderr").read_text(errors="replace").lower()
        )
    rejection_confirmed = (
        not expected_diagnostic or expected_diagnostic in compile_diagnostic
    )
    classification = classify_outcome(
        compile_result["status"],
        runtime_result["status"],
        [r["status"] for r in oracle_results],
        case["expected_legality"]["status"],
        has_spec_disagreement,
        all_comparisons_match,
        case["execution_policy"]["compile_expectation"],
        case["execution_policy"]["runtime"],
        "skip" if skip_oracles else "run",
        rejection_confirmed,
    )

    result_record = {
        "schema_version": SCHEMA_RESULT,
        "run_id": run_id,
        "case_id": case["case_id"],
        "backend": case["backend"]["name"],
        "seed": case["seed"]["value"],
        "build_snapshot": artifact(root, snapshot_path, "application/json"),
        "environment": {
            "harness_version": "0.1",
            "harness_sha256": sha256(Path(__file__)),
            "host_platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "oracles": oracle_results,
        "compile": compile_result,
        "runtime": runtime_result,
        "comparison": {
            "status": (
                "not_run"
                if not comparison_records
                else (
                    "match"
                    if all(x["status"] == "match" for x in comparison_records)
                    else "mismatch"
                )
            ),
            "mode": case["comparison"]["mode"],
            "comparisons": comparison_records,
        },
        "classification": classification,
        "artifacts": {
            "case": artifact(root, run_dir / "case.json", "application/json"),
            "module": artifact(root, module_path, "text/x-mlir"),
            "oracle_module": artifact(root, oracle_module, "text/x-mlir"),
            **{
                f"spec_expected_output_{i}": item["data"]
                for i, item in enumerate(case.get("spec_expected_outputs", []))
            },
            **{
                f"input_{i}": artifact(root, path, "application/x-npy")
                for i, path in enumerate(input_paths)
            },
        },
        "started_utc": started_utc,
        "duration_seconds": time.monotonic() - run_start,
    }
    if compile_result["status"] in ("failed", "invalid_output"):
        diagnostic = (run_dir / "compile.stderr").read_text(errors="replace").lower()
        parse_markers = (
            "failed to parse",
            "expected ",
            "error: unknown",
            "invalid stablehlo",
        )
        result_record["failure_stage"] = (
            "compiler_parse_or_verify"
            if any(x in diagnostic for x in parse_markers)
            else "lowering_or_codegen"
        )
    elif runtime_result["status"] == "failed":
        result_record["failure_stage"] = "runtime"
    write_json(run_dir / "result.json", result_record)
    append_jsonl(root / "results.jsonl", result_record)
    return result_record


FAKE_CHILD = """#!{python}
import os, pathlib, signal, sys, time
import numpy as np

me = pathlib.Path(__file__)
mode = me.with_name(me.name + ".mode").read_text().strip()
first = not me.with_name(me.name + ".ran").exists()
me.with_name(me.name + ".ran").write_text("")
if "--oracle-worker" in sys.argv:
    if not first:
        mode = "bad_json"
    base = pathlib.Path(sys.argv[sys.argv.index("--oracle-worker") + 2])
    base.write_text("{{" if mode == "bad_json" else "[1]")
    sys.exit(0)
if "-o" in sys.argv:
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"vmfb")
    sys.exit(0)
outs = [a.split("=@", 1)[1] for a in sys.argv if a.startswith("--output=@")]
if not first or mode == "ok":
    for out in outs:
        np.save(out, np.zeros(2, dtype=np.int32))
    sys.exit(0)
if mode == "truncated":
    for out in outs:
        np.save(out, np.zeros(64, dtype=np.int32))
        data = pathlib.Path(out).read_bytes()
        pathlib.Path(out).write_bytes(data[: len(data) // 2])
    sys.exit(0)
pathlib.Path(outs[0]).write_bytes(b"\\x93NUMPY")
if mode == "crash":
    os.kill(os.getpid(), signal.SIGKILL)
time.sleep(60)
"""


def run_decoding_self_tests(
    test_dir: Path, python: str, repo: Path, script: str
) -> dict[str, bool]:
    """Runs two-case corpora whose first case gets malformed child outputs."""
    checks = {}
    scenarios = (
        ("oracle_bad_json", "ok", "bad_json", "oracle_failure"),
        ("oracle_bad_metadata", "ok", "bad_metadata", "oracle_failure"),
        ("runtime_truncated", "truncated", None, "runtime_failure"),
        ("runtime_partial_crash", "crash", None, "crash"),
        ("runtime_partial_timeout", "timeout", None, "timeout"),
    )
    for label, runtime_mode, oracle_mode, classification in scenarios:
        fixture = test_dir / f"decoding-{label}-{time.time_ns()}"
        build = fixture / "build"
        tools = {}
        for name, mode in (
            ("tools/iree-compile", "ok"),
            ("tools/iree-run-module", runtime_mode),
            ("oracle/python", oracle_mode or "bad_json"),
        ):
            path = build / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(FAKE_CHILD.format(python=python))
            path.chmod(0o755)
            path.with_name(path.name + ".mode").write_text(mode)
            tools[name] = path
        (build / "lib").mkdir(parents=True, exist_ok=True)
        (build / "lib/libIREECompiler.so").write_bytes(b"fixture")
        (build / "CMakeCache.txt").write_text("fixture=one\n")
        (build / "compile_commands.json").write_text("[]\n")
        corpus = fixture / "corpus"
        cases = generate_cases(corpus)[:2]
        (corpus / "cases.jsonl").write_text(
            "".join(json.dumps(case) + "\n" for case in cases)
        )
        argv = [python, script, "--root", str(corpus), "--iree-root", str(repo)]
        argv += ["--build-dir", str(build), "--timeout-scale", "0.05"]
        argv += ["--iree-compile", str(tools["tools/iree-compile"])]
        argv += ["--iree-run-module", str(tools["tools/iree-run-module"])]
        argv += ["--iree-compiler-library", str(build / "lib/libIREECompiler.so")]
        argv += ["--reference-python", str(tools["oracle/python"]), "--report-only"]
        if oracle_mode is None:
            argv.append("--skip-oracles")
        result = process(argv, 300.0, fixture / "stdout", fixture / "stderr")
        try:
            records = [
                json.loads(line)
                for line in (corpus / "results.jsonl").read_text().splitlines()
            ]
        except (OSError, json.JSONDecodeError):
            records = []
        ok = result["status"] == "passed" and len(records) == 2
        if ok:
            first = records[0]
            ok = first["classification"] == classification
            if oracle_mode is not None:
                ok &= first["oracles"][0]["status"] == "invalid_output"
            elif runtime_mode == "truncated":
                ok &= first["runtime"]["status"] == "invalid_output"
            else:
                ok &= first["runtime"]["status"] == runtime_mode
                ok &= len(first["runtime"].get("outputs", [])) == 1
        checks[label] = bool(ok)
    return checks


def run_self_tests(root: Path, python: str, repo: Path) -> int:
    test_dir = root / "self-test"
    cases = [
        ("ok", "passed", 30.0),
        ("fail", "failed", 30.0),
        ("signal", "crash", 30.0),
        ("sleep", "timeout", 0.05),
    ]
    process_results = {}
    passed = True
    script = str(Path(__file__).resolve())
    for mode, expected, timeout in cases:
        stdout = test_dir / f"{mode}.stdout"
        stderr = test_dir / f"{mode}.stderr"
        result = process(
            [python, script, "--test-child", mode], timeout, stdout, stderr
        )
        process_results[mode] = result
        passed &= result["status"] == expected
    classification_cases = {
        "pass": ("passed", "passed", ["passed"], "legal", False, True),
        "reference_disagreement": (
            "passed",
            "passed",
            ["passed"],
            "legal",
            True,
            False,
        ),
        "compile_timeout": (
            "timeout",
            "not_run",
            ["passed"],
            "legal",
            False,
            False,
        ),
        "oracle_timeout": (
            "passed",
            "passed",
            ["timeout"],
            "legal",
            False,
            False,
        ),
        "oracle_crash": (
            "passed",
            "passed",
            ["crash"],
            "legal",
            False,
            False,
        ),
        "lowering_gap": (
            "failed",
            "not_run",
            ["passed"],
            "legal",
            False,
            False,
        ),
        "expected_rejection": (
            "failed",
            "not_run",
            ["not_run"],
            "illegal",
            False,
            False,
            "reject",
            "skip",
            "run",
            True,
        ),
        "wrong_rejection_diagnostic": (
            "failed",
            "not_run",
            ["not_run"],
            "illegal",
            False,
            False,
            "reject",
            "skip",
            "run",
            False,
        ),
        "missing_compiler_output": (
            "invalid_output",
            "not_run",
            ["passed"],
            "legal",
            False,
            False,
        ),
        "unexpected_acceptance": (
            "passed",
            "not_run",
            ["not_run"],
            "illegal",
            False,
            False,
            "reject",
            "skip",
        ),
        "undefined_runtime_skipped": (
            "passed",
            "not_run",
            ["not_run"],
            "legal",
            False,
            False,
            "success",
            "skip",
        ),
        "unsupported_oracle": (
            "passed",
            "passed",
            ["unsupported"],
            "legal",
            False,
            False,
        ),
        "invalid_oracle_output": (
            "passed",
            "passed",
            ["invalid_output"],
            "legal",
            False,
            False,
        ),
        "runtime_failure": (
            "passed",
            "failed",
            ["passed"],
            "legal",
            False,
            False,
        ),
        "spec_violation": (
            "passed",
            "passed",
            ["passed"],
            "legal",
            False,
            False,
        ),
    }
    expected_classes = {
        "pass": "pass",
        "reference_disagreement": "reference_disagreement",
        "compile_timeout": "timeout",
        "oracle_timeout": "timeout",
        "oracle_crash": "crash",
        "lowering_gap": "lowering_gap",
        "expected_rejection": "expected_rejection",
        "wrong_rejection_diagnostic": "compile_failure",
        "missing_compiler_output": "compile_failure",
        "unexpected_acceptance": "unexpected_acceptance",
        "undefined_runtime_skipped": "unresolved",
        "unsupported_oracle": "oracle_unsupported",
        "invalid_oracle_output": "oracle_failure",
        "runtime_failure": "runtime_failure",
        "spec_violation": "spec_violation",
    }
    classifications = {}
    for name, values in classification_cases.items():
        got = classify_outcome(*values)
        classifications[name] = {"expected": expected_classes[name], "actual": got}
        passed &= got == expected_classes[name]
    cli_checks = {}
    for classification, report_only, expected_exit in (
        ("pass", False, "passed"),
        ("expected_rejection", False, "passed"),
        ("spec_violation", False, "failed"),
        ("lowering_gap", False, "failed"),
        ("spec_violation", True, "passed"),
    ):
        mode = f"{classification}-{'report' if report_only else 'strict'}"
        stdout, stderr = (
            test_dir / f"exit-{mode}.stdout",
            test_dir / f"exit-{mode}.stderr",
        )
        argv = [python, script, "--test-classification-child", classification]
        if report_only:
            argv.append("--report-only")
        result = process(argv, 2.0, stdout, stderr)
        cli_checks[mode] = {"expected": expected_exit, "actual": result["status"]}
        passed &= result["status"] == expected_exit
    provenance = {"passed": False, "detail": "not run"}
    try:
        fixture_id = str(time.time_ns())
        build = test_dir / f"provenance-build-{fixture_id}"
        (build / "tools").mkdir(parents=True, exist_ok=True)
        (build / "lib").mkdir(parents=True, exist_ok=True)
        compile_bin = build / "tools/iree-compile"
        run_bin = build / "tools/iree-run-module"
        lib = build / "lib/libIREECompiler.so"
        compile_bin.write_text("#!/bin/sh\necho fixture compiler\n")
        run_bin.write_text("#!/bin/sh\necho fixture runtime\n")
        lib.write_bytes(b"fixture compiler library v1")
        compile_bin.chmod(0o755)
        run_bin.chmod(0o755)
        (build / "CMakeCache.txt").write_text("fixture=one\n")
        (build / "compile_commands.json").write_text("[]\n")
        manifest = test_dir / "declared-build.json"
        manifest.write_text(
            json.dumps(
                {
                    "build_id": "declared-old-build",
                    "source_commit_equivalent": "declared-source",
                    "sources": {"CMakeLists.txt": "2" * 64},
                    "tools": {
                        "iree_compile": {"sha256": "0" * 64},
                        "libIREECompiler": {"sha256": "1" * 64},
                    },
                }
            )
        )
        snapshots_dir = test_dir / f"snapshots-{fixture_id}"
        snap1, path1 = create_build_snapshot(
            repo, build, snapshots_dir, compile_bin, run_bin, lib, manifest
        )
        (lib).write_bytes(b"fixture compiler library v2")
        snap2, path2 = create_build_snapshot(
            repo, build, snapshots_dir, compile_bin, run_bin, lib, manifest
        )
        provenance = {
            "passed": (
                path1 != path2
                and path1.is_file()
                and path2.is_file()
                and snap1["build_id"] != snap2["build_id"]
                and snap1["declared_build_manifest"]["binary_comparison"][
                    "iree_compile"
                ]["matches"]
                is False
                and snap1["declared_build_manifest"]["binary_comparison"][
                    "compiler_library"
                ]["matches"]
                is False
                and snap1["declared_build_manifest"]["source_comparison"]["matches"]
                is False
                and snap1["declared_build_manifest"]["source_file_comparison"][0][
                    "matches"
                ]
                is False
            ),
            "immutable_snapshots": [str(path1), str(path2)],
            "manifest_mismatch_recorded": snap1["declared_build_manifest"][
                "binary_comparison"
            ]["iree_compile"],
            "library_mismatch_recorded": snap1["declared_build_manifest"][
                "binary_comparison"
            ]["compiler_library"],
            "source_mismatch_recorded": snap1["declared_build_manifest"][
                "source_comparison"
            ],
            "source_file_mismatch_recorded": snap1["declared_build_manifest"][
                "source_file_comparison"
            ],
        }
        passed &= provenance["passed"]
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        provenance = {"passed": False, "detail": repr(e)}
        passed = False
    spec_expected = [np.array([2, 0, 0, 0], dtype=np.int32)]
    spec_match = reference_disagrees_with_spec(
        spec_expected, {"native": [spec_expected[0].copy()]}, {"mode": "exact"}
    )
    spec_disagreement = reference_disagrees_with_spec(
        spec_expected,
        {"native": [np.array([1, 2, 0, 0], dtype=np.int32)]},
        {"mode": "exact"},
    )
    absent_expected = reference_disagrees_with_spec(
        [],
        {
            "native": [np.array([1], dtype=np.int32)],
        },
        {"mode": "exact"},
    )
    reference_spec_checks = {
        "matching_reference": not spec_match,
        "reference_disagreement": spec_disagreement,
        "absent_expected_outputs": not absent_expected,
    }
    passed &= all(reference_spec_checks.values())
    numeric_oracle_output = np.array([1, 2], dtype=np.int32)
    object_oracle_rejected = False
    try:
        normalize_oracle_output(np.array([object()], dtype=object), 0)
    except OracleOutputError:
        object_oracle_rejected = True
    oracle_output_checks = {
        "numeric_output_preserved": np.array_equal(
            normalize_oracle_output(numeric_oracle_output, 0), numeric_oracle_output
        ),
        "object_output_rejected": object_oracle_rejected,
    }
    passed &= all(oracle_output_checks.values())
    jax = {"name": "jaxlib.mlir.dialects.stablehlo.eval_module", "version": "0"}
    other = {"name": "other.evaluator", "version": "0"}
    corpora = {
        "known": [
            {"case_id": "known_a", "oracle_set": [jax]},
            {"case_id": "known_b", "oracle_set": [jax]},
            {"case_id": "cross_checked", "oracle_set": [jax, other]},
            {"case_id": "repeated", "oracle_set": [jax, jax]},
        ],
        "empty": [],
    }
    for name, corpus in corpora.items():
        corpus_root = test_dir / f"corpus-{name}"
        corpus_root.mkdir(parents=True, exist_ok=True)
        (corpus_root / "cases.jsonl").write_text(
            "".join(json.dumps(case) + "\n" for case in corpus)
        )
    configuration_checks = {}
    for label, corpus, extra, message in (
        ("unknown_id", "known", ["--case", "absent"], "unknown case IDs: absent"),
        (
            "mixed_ids",
            "known",
            ["--case", "known_a", "--case", "absent"],
            "unknown case IDs: absent\n",
        ),
        ("empty_corpus", "empty", [], "the case corpus is empty"),
        (
            "unknown_reference",
            "known",
            ["--case", "cross_checked"],
            "cross_checked: unknown references: other.evaluator",
        ),
        (
            "duplicate_reference",
            "known",
            ["--case", "repeated"],
            "repeated: duplicate references: " + jax["name"],
        ),
        (
            "report_only",
            "known",
            ["--case", "absent", "--report-only"],
            "unknown case IDs: absent",
        ),
    ):
        stdout = test_dir / f"configuration-{label}.stdout"
        stderr = test_dir / f"configuration-{label}.stderr"
        argv = [python, script, "--root", str(test_dir / f"corpus-{corpus}")]
        argv += ["--iree-root", str(repo), *extra]
        result = process(argv, 60.0, stdout, stderr)
        configuration_checks[label] = (
            result["exit_code"] == 2 and message in stderr.read_text()
        )
    passed &= all(configuration_checks.values())
    decoding_checks = run_decoding_self_tests(test_dir, python, repo, script)
    passed &= all(decoding_checks.values())
    record = {
        "passed": bool(passed),
        "process_checks": process_results,
        "classification_checks": classifications,
        "cli_exit_checks": cli_checks,
        "provenance_check": provenance,
        "reference_spec_checks": reference_spec_checks,
        "oracle_output_checks": oracle_output_checks,
        "configuration_checks": configuration_checks,
        "decoding_checks": decoding_checks,
    }
    write_json(test_dir / "self-test.json", record)
    print(json.dumps(record, sort_keys=True))
    return 0 if passed else 1


NATIVE_DEVICES = {
    "llvm-cpu": "local-task",
    "vmvx": "local-task",
    "cuda": "cuda",
    "rocm": "hip",
    "vulkan-spirv": "vulkan",
    "metal-spirv": "metal",
}


def get_backend_configuration(
    original: dict[str, Any],
    backend: str | None,
    device: str | None,
    compiler_args: list[str],
) -> dict[str, Any]:
    """Return the selected native backend and flags without changing the case."""
    result = {**original, "flags": list(original["flags"])}
    if backend is not None:
        result["name"] = backend
        result["flags"] = [
            flag
            for flag in result["flags"]
            if not flag.startswith("--iree-hal-target-backends=")
        ]
        result["flags"].append(f"--iree-hal-target-backends={backend}")
        result["device"] = NATIVE_DEVICES[backend]
    if device is not None:
        result["device"] = device
    result["flags"].extend(compiler_args)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--iree-root",
        type=Path,
        help="IREE source tree (auto-detected from the current directory by default)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        help="IREE CMake build directory (defaults to <iree-root>/build)",
    )
    parser.add_argument(
        "--iree-compile",
        type=Path,
        help="compiler executable (defaults to <build-dir>/tools/iree-compile)",
    )
    parser.add_argument(
        "--iree-run-module",
        type=Path,
        help="runtime executable (defaults to <build-dir>/tools/iree-run-module)",
    )
    parser.add_argument(
        "--iree-compiler-library",
        type=Path,
        help="shared compiler library, included in provenance and cache identity",
    )
    parser.add_argument("--build-manifest", type=Path)
    parser.add_argument("--target-backend", choices=tuple(NATIVE_DEVICES))
    parser.add_argument("--device")
    parser.add_argument("--compiler-arg", action="append", default=[])
    parser.add_argument(
        "--reference-python",
        default=sys.executable,
        help="Python environment containing jaxlib for reference evaluation",
    )
    parser.add_argument(
        "--skip-oracles",
        action="store_true",
        help="compile and run without optional reference dependencies",
    )
    parser.add_argument("--timeout-scale", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="write all results but always return success",
    )
    if len(sys.argv) > 1 and sys.argv[1] == "--oracle-worker":
        module, output_base, count, *input_paths = sys.argv[2:]
        try:
            oracle_worker(
                Path(module),
                [Path(x) for x in input_paths],
                Path(output_base),
                int(count),
            )
            return 0
        except NotImplementedError as e:
            print(f"oracle unsupported: {e}", file=sys.stderr)
            return 69
        except OracleOutputError as e:
            print(f"invalid oracle output: {e}", file=sys.stderr)
            return 70
    if len(sys.argv) > 1 and sys.argv[1] == "--test-child":
        mode = sys.argv[2]
        if mode == "sleep":
            time.sleep(10)
        elif mode == "fail":
            return 13
        elif mode == "signal":
            os.kill(os.getpid(), signal.SIGTERM)
        elif mode == "ok":
            return 0
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "--test-classification-child":
        classification = sys.argv[2]
        report_only = "--report-only" in sys.argv[3:]
        return 0 if report_only or is_expected_outcome(classification) else 1
    args = parser.parse_args()
    iree_root = discover_iree_root(args.iree_root)
    if args.self_test:
        return run_self_tests(args.root, args.reference_python, iree_root)
    build_dir = (args.build_dir or iree_root / "build").resolve()
    root = args.root.resolve()

    cases_path = root / "cases.jsonl"
    if not cases_path.exists():
        cases = generate_cases(root)
    else:
        cases = [
            json.loads(line) for line in cases_path.read_text().splitlines() if line
        ]
    # Invalid requests fail even with --report-only, which governs outcomes.
    try:
        cases = select_cases(cases, args.case)
        for case in cases:
            validate_references(case)
    except ConfigurationError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2
    snapshot, snapshot_path = create_build_snapshot(
        iree_root,
        build_dir,
        root,
        args.iree_compile,
        args.iree_run_module,
        args.iree_compiler_library,
        args.build_manifest,
    )
    if args.limit:
        cases = cases[: args.limit]
    counts: dict[str, int] = {}
    for case in cases:
        case = {
            **case,
            "backend": get_backend_configuration(
                case["backend"], args.target_backend, args.device, args.compiler_arg
            ),
        }
        result = run_case(
            case,
            root,
            snapshot,
            snapshot_path,
            args.reference_python,
            args.timeout_scale,
            args.skip_oracles,
        )
        counts[result["classification"]] = counts.get(result["classification"], 0) + 1
        print(case["case_id"], result["classification"], flush=True)
    print(json.dumps({"total": len(cases), "classifications": counts}, sort_keys=True))
    return 0 if args.report_only or all(is_expected_outcome(x) for x in counts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
