# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile with the presets using the target backends shipped in release wheels."""

import pytest

from iree.compiler import compile_str
from iree.compiler.backends import BackendConfig, DefaultBackends

_ADD = """
func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %r = arith.addf %a, %b : tensor<4xf32>
  return %r : tensor<4xf32>
}
"""


@pytest.mark.parametrize("preset", list(DefaultBackends))
def test_compile_with_packaged_preset(preset):
    flags = BackendConfig(preset.path()).get_compilation_flags()
    assert compile_str(_ADD, extra_args=flags)
