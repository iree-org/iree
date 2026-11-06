# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

import numpy as np
import test_utils

VECTOR = np.array([-127, -4], np.int32)
SCALAR = np.array(-21846, np.int32)


class AssertRankOutputsTest(unittest.TestCase):
    def test_vector_and_scalar_match(self):
        outputs = [[VECTOR, SCALAR], [VECTOR, SCALAR]]
        test_utils.assert_rank_outputs(outputs, outputs, exact=True)

    def test_scalar_value_mismatch(self):
        with self.assertRaisesRegex(AssertionError, "rank 1 result 1"):
            test_utils.assert_rank_outputs(
                [[VECTOR, SCALAR], [VECTOR, SCALAR + 1]],
                [[VECTOR, SCALAR], [VECTOR, SCALAR]],
                exact=True,
            )

    def test_missing_result(self):
        with self.assertRaisesRegex(AssertionError, "rank 0: got 1 results"):
            test_utils.assert_rank_outputs([[VECTOR]], [[VECTOR, SCALAR]], exact=True)

    def test_missing_rank(self):
        with self.assertRaisesRegex(AssertionError, "got 1 ranks; expected 2"):
            test_utils.assert_rank_outputs([[VECTOR]], [[VECTOR], [VECTOR]], exact=True)

    def test_wrong_shape(self):
        with self.assertRaisesRegex(AssertionError, r"int32\[1\]; expected int32\[\]"):
            test_utils.assert_rank_outputs(
                [[VECTOR, SCALAR.reshape(1)]], [[VECTOR, SCALAR]], exact=True
            )

    def test_wrong_dtype(self):
        with self.assertRaisesRegex(AssertionError, "int64"):
            test_utils.assert_rank_outputs(
                [[VECTOR.astype(np.int64), SCALAR]], [[VECTOR, SCALAR]], exact=True
            )

    def test_close_floats(self):
        test_utils.assert_rank_outputs(
            [[np.array([1.0, 2.0], np.float32)]],
            [[np.array([1.0, 2.0000001], np.float32)]],
            exact=False,
        )


if __name__ == "__main__":
    unittest.main()
