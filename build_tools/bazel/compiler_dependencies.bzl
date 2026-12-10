# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Configured compiler dependencies that consumers can replace with override_repo."""

load("@llvm-raw//utils/bazel:configure.bzl", "llvm_configure")
load("@torch-mlir-raw//utils/bazel:configure.bzl", "torch_mlir_configure")

def _iree_compiler_dependencies_impl(_module_ctx):
    llvm_configure(
        name = "llvm-project",
        targets = [
            "AArch64",
            "AMDGPU",
            "ARM",
            "Hexagon",
            "NVPTX",
            "PowerPC",
            "RISCV",
            "SPIRV",
            "WebAssembly",
            "X86",
        ],
    )
    torch_mlir_configure(
        name = "torch-mlir",
        src_workspace = Label("@torch-mlir-raw//:CMakeLists.txt"),
    )

iree_compiler_dependencies = module_extension(
    implementation = _iree_compiler_dependencies_impl,
)
