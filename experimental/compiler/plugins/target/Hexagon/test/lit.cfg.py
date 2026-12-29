# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import tempfile

import lit.formats

config.name = "IREE Hexagon target"
config.suffixes = [".mlir"]
config.test_format = lit.formats.ShTest()
config.test_exec_root = os.path.join(
    os.environ.get("TEST_TMPDIR", tempfile.gettempdir()), "iree-hexagon-lit"
)

# Enable this staging test alongside CodeGen/Passes.cpp, which registers
# --iree-hexagon-configuration-pipeline. Target selection already tests the CLI flags.
config.excludes.add("plugin_registration.mlir")
