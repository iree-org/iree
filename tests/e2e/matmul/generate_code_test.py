# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import re
import unittest

from tests.e2e.matmul import common, generate_code
from tests.e2e.matmul.common import Dynamicity, MatrixElemTypeId


def generate(m_dynamicity, n_dynamicity, *, transpose_rhs=True, accumulate=False):
    return generate_code.generate_function(
        lhs_type=MatrixElemTypeId.I8,
        rhs_type=MatrixElemTypeId.I8,
        acc_type=MatrixElemTypeId.I32,
        mx_scale_type=None,
        mx_block_size=None,
        shape=common.TestShape(m=6, n=3, k=17, accumulate=accumulate),
        transpose_rhs=transpose_rhs,
        dynamicities=(m_dynamicity, n_dynamicity, Dynamicity.STATIC),
    ).definition


class GenerateCodeTest(unittest.TestCase):
    def test_dynamic_n(self):
        # N is the first dimension of an NxK RHS and the second of a KxN RHS.
        for transpose_rhs, axis in [(True, 0), (False, 1)]:
            for m in (Dynamicity.STATIC, Dynamicity.DYNAMIC):
                with self.subTest(transpose_rhs=transpose_rhs, m=m):
                    code = generate(m, Dynamicity.DYNAMIC, transpose_rhs=transpose_rhs)
                    dim = re.search(r"%acc_dim1 = tensor\.dim %rhs, (%\w+)", code)
                    self.assertIsNotNone(dim)
                    self.assertIn(f"{dim[1]} = arith.constant {axis} : index", code)
                    dims = (
                        "%acc_dim1"
                        if m == Dynamicity.STATIC
                        else "%acc_dim0, %acc_dim1"
                    )
                    self.assertIn(f"tensor.empty({dims})", code)

    def test_static(self):
        code = generate(Dynamicity.STATIC, Dynamicity.STATIC)
        self.assertIn("tensor.empty() : tensor<6x3xi32>", code)
        self.assertNotIn("tensor.dim", code)

    def test_accumulate(self):
        code = generate(Dynamicity.DYNAMIC, Dynamicity.DYNAMIC, accumulate=True)
        self.assertIn("outs(%acc: tensor<?x?xi32>)", code)
        self.assertNotIn("tensor.empty", code)


if __name__ == "__main__":
    unittest.main()
