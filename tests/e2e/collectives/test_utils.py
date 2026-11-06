# Copyright 2023 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from typing import List, TypeVar
import numpy as np

ArrayLike = TypeVar("ArrayLike")


def read_numpy_arrays_from_file(filepath: str) -> List[ArrayLike]:
    res = []
    with open(filepath, "rb") as f:
        while True:
            try:
                res.append(np.load(f))
            except EOFError:
                break
    return res


def write_numpy_arrays_to_file(filepath: str, arrays: List[ArrayLike]):
    with open(filepath, "wb") as f:
        for arr in arrays:
            np.save(f, np.asarray(arr), allow_pickle=False)


def assert_rank_outputs(
    actual: List[List[ArrayLike]],
    expected: List[List[ArrayLike]],
    exact: bool,
):
    """Compares every rank's results one by one, shape and dtype included."""
    if len(actual) != len(expected):
        raise AssertionError(f"got {len(actual)} ranks; expected {len(expected)}")
    for rank, (rank_actual, rank_expected) in enumerate(zip(actual, expected)):
        if len(rank_actual) != len(rank_expected):
            raise AssertionError(
                f"rank {rank}: got {len(rank_actual)} results; "
                f"expected {len(rank_expected)}"
            )
        for index, (result, desired) in enumerate(zip(rank_actual, rank_expected)):
            result, desired = np.asarray(result), np.asarray(desired)
            context = f"rank {rank} result {index}"
            if result.shape != desired.shape or result.dtype != desired.dtype:
                raise AssertionError(
                    f"{context}: got {result.dtype}{list(result.shape)}; "
                    f"expected {desired.dtype}{list(desired.shape)}"
                )
            if exact:
                np.testing.assert_array_equal(result, desired, err_msg=context)
            else:
                np.testing.assert_allclose(result, desired, err_msg=context)
