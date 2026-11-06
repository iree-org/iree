# Copyright 2023 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest
import iree.compiler
import argparse
import sys
import iree.runtime
from iree.runtime.array_interop import DeviceArray
import os
from typing import List, Tuple
import numpy as np
import tempfile
import subprocess
import test_utils

ArrayLike = object


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_backend", type=str, default="llvm-cpu")
    parser.add_argument("--driver", type=str, default="local-task")
    parser.add_argument("--iree_compiler_args", type=str, default="")
    return parser.parse_known_args()


def prepare_shards_io_files(
    inputs: List[List[ArrayLike]], out_dir: str
) -> Tuple[List[str], List[str]]:
    input_filepaths = []
    output_filepaths = []
    for i in range(len(inputs)):
        input_filepath = os.path.join(out_dir, f"shard_{i}", "input.npy")
        input_filepaths.append(input_filepath)
        os.makedirs(os.path.dirname(input_filepath))
        test_utils.write_numpy_arrays_to_file(filepath=input_filepath, arrays=inputs[i])
        output_filepath = os.path.join(out_dir, f"shard_{i}", "output.npy")
        output_filepaths.append(output_filepath)
    return input_filepaths, output_filepaths


def run_ranks(
    num_ranks: int,
    module_filepath: str,
    function: str,
    inputs: List[List[ArrayLike]],
    driver: str,
) -> List[List[DeviceArray]]:
    """
    Start all ranks with mpirun.
    On all ranks run the function |function| from the given module.
    Parameters
    ----------
    inputs : Function inputs for all ranks.
    Axis 0 is ranks. Axis 1 is arguments per rank.

    Returns
    -------
    The output of the function for all ranks.
    Axis 0 is ranks. Axis 1 is arguments per rank.
    """
    with tempfile.TemporaryDirectory() as out_dir:
        input_filepaths, output_filepaths = prepare_shards_io_files(
            inputs=inputs, out_dir=out_dir
        )
        hal_driver = iree.runtime.get_driver(driver)
        hal_driver.query_available_devices()
        subprocess.check_call(
            [
                "mpirun",
                "--oversubscribe",
                "-n",
                str(num_ranks),
                sys.executable,
                os.path.join(os.path.dirname(__file__), "run_rank.py"),
                f"--driver={driver}",
                f"--module_filepath={module_filepath}",
                f"--function={function}",
                "--inputs",
            ]
            + input_filepaths
            + ["--outputs"]
            + output_filepaths
        )
        return [
            test_utils.read_numpy_arrays_from_file(out_file)
            for out_file in output_filepaths
        ]


def run_test(
    mlir: str,
    inputs: List[List[ArrayLike]],
    expected_outputs: List[List[ArrayLike]],
    mlir_input_type: iree.compiler.InputType | str = iree.compiler.InputType.AUTO,
    exact: bool = False,
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        module_filepath = os.path.join(tmp_dir, "module.vmfb")
        iree.compiler.tools.compile_str(
            input_str=mlir,
            output_file=module_filepath,
            target_backends=[args.target_backend],
            input_type=mlir_input_type,
            # TODO: do a proper split with " handling.
            extra_args=args.iree_compiler_args.split(),
        )

        num_ranks = len(inputs)
        # Ranks on the 0th axis.
        outputs = run_ranks(
            num_ranks=num_ranks,
            function="main",
            driver=args.driver,
            module_filepath=module_filepath,
            inputs=inputs,
        )
        test_utils.assert_rank_outputs(outputs, expected_outputs, exact)


class SingleRank(unittest.TestCase):
    def test_stablehlo_all_reduce(self):
        """
        Test trivial case of all_reduce with one rank.
        all_reduce([1, 2, 3, 4]) == [1, 2, 3, 4].
        """
        stablehlo_mlir = """
            func.func @main(%input : tensor<4xf32>) -> tensor<4xf32> {
            %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
                %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
                stablehlo.return %sum : tensor<f32>
                }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                    replica_groups = dense<[[0]]> : tensor<1x1xi64>,
                    use_global_device_ids} : (tensor<4xf32>) -> tensor<4xf32>
            return %out : tensor<4xf32>
            }
        """
        inputs = [[np.array([1, 2, 3, 4], dtype=np.float32)]]
        expected_outputs = [[np.array([1, 2, 3, 4], dtype=np.float32)]]
        run_test(
            mlir=stablehlo_mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
            mlir_input_type=iree.compiler.InputType.STABLEHLO,
        )

    def test_shard_all_reduce(self):
        """
        Test trivial case of all_reduce with one rank.
        all_reduce([1, 2, 3, 4]) == [1, 2, 3, 4].
        """
        mlir = """
            shard.grid @grid(shape = 1)

            func.func @main(%input : tensor<4xf32>) -> tensor<4xf32> {
            %out = shard.all_reduce %input on @grid grid_axes = [0] : tensor<4xf32> -> tensor<4xf32>
            return %out : tensor<4xf32>
            }
        """
        inputs = [[np.array([1, 2, 3, 4], dtype=np.float32)]]
        expected_outputs = [[np.array([1, 2, 3, 4], dtype=np.float32)]]
        run_test(mlir=mlir, inputs=inputs, expected_outputs=expected_outputs)

    def test_shard_all_to_all(self):
        """
        Test on a 1D device shard, grouping along shard dimension 0.

        Device contents before operation:
        [[1, 2], [3, 4]]

        Device contents after operation:
        [[1, 2], [3, 4]]
        """
        mlir = """
            shard.grid @grid(shape = 1)

            func.func @main(%input : tensor<2x2xf32>) -> tensor<2x2xf32> {
            %out = shard.all_to_all %input on @grid grid_axes = [0]
              split_axis = 0 concat_axis = 1 : tensor<2x2xf32> -> tensor<2x2xf32>
            return %out : tensor<2x2xf32>
            }
        """
        inputs = [
            [np.array([[1, 2], [3, 4]], dtype=np.float32)],
        ]
        expected_outputs = [
            [np.array([[1, 2], [3, 4]], dtype=np.float32)],
        ]
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )


class TwoRanks(unittest.TestCase):
    def test_all_gather(self):
        # Specify the per-rank send count directly to exercise the runtime.
        mlir = """
            util.func public @main(%input: !hal.buffer_view) -> !hal.buffer_view {
              %c0 = arith.constant 0 : index
              %send_count = arith.constant 6 : index
              %send_size = stream.tensor.sizeof tensor<3x2xf32> : index
              %recv_size = stream.tensor.sizeof tensor<6x2xf32> : index
              %channel = stream.channel.create : !stream.channel
              %send = stream.tensor.import %input : !hal.buffer_view
                  -> tensor<3x2xf32> in !stream.resource<external>{%send_size}
              %recv = stream.tensor.empty : tensor<6x2xf32> in !stream.resource<*>{%recv_size}
              %gathered = stream.async.collective<all_gather : f32>[%send_count]
                  channel(%channel) %send[%c0 to %send_size for %send_size],
                  %recv[%c0 to %recv_size for %recv_size] :
                  !stream.resource<external>{%send_size} -> %recv as !stream.resource<*>{%recv_size}
              %output = stream.tensor.export %gathered : tensor<6x2xf32>
                  in !stream.resource<*>{%recv_size} -> !hal.buffer_view
              util.return %output : !hal.buffer_view
            }
        """
        # Each rank receives the rows from rank 0 followed by those from rank 1.
        gathered = np.arange(12, dtype=np.float32).reshape(6, 2)
        inputs = [[shard] for shard in np.split(gathered, 2)]
        expected_outputs = [[gathered]] * 2
        run_test(mlir=mlir, inputs=inputs, expected_outputs=expected_outputs)

    def test_stablehlo_all_reduce_integer_and_signed_high_bits(self):
        mlir = """
            func.func @main(%input : tensor<4xi32>) -> tensor<4xi32> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<i32>, %y: tensor<i32>):
                  %reduced = stablehlo.and %x, %y : tensor<i32>
                  stablehlo.return %reduced : tensor<i32>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<4xi32>) -> tensor<4xi32>
              return %out : tensor<4xi32>
            }
        """
        inputs = [
            [np.array([-2147483648, -1, 0x40000000, 0x55555555], np.int32)],
            [np.array([-1, 0x7FFFFFFF, -1, 0x33333333], np.int32)],
        ]
        expected = [
            [np.array([-2147483648, 0x7FFFFFFF, 0x40000000, 0x11111111], np.int32)],
        ] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce_integer_or_signed_high_bits(self):
        mlir = """
            func.func @main(%input : tensor<3xi32>) -> tensor<3xi32> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<i32>, %y: tensor<i32>):
                  %reduced = stablehlo.or %x, %y : tensor<i32>
                  stablehlo.return %reduced : tensor<i32>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<3xi32>) -> tensor<3xi32>
              return %out : tensor<3xi32>
            }
        """
        inputs = [
            [np.array([1, 0x40000000, 0], np.int32)],
            [np.array([2, -2147483648, -1], np.int32)],
        ]
        expected = [[np.array([3, -1073741824, -1], np.int32)]] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce_integer_xor_unsigned64(self):
        mlir = """
            func.func @main(%input : tensor<2xui64>) -> tensor<2xui64> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<ui64>, %y: tensor<ui64>):
                  %reduced = stablehlo.xor %x, %y : tensor<ui64>
                  stablehlo.return %reduced : tensor<ui64>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<2xui64>) -> tensor<2xui64>
              return %out : tensor<2xui64>
            }
        """
        inputs = [
            [np.array([0x8000000000000001, 0xFFFFFFFF00000000], np.uint64)],
            [np.array([0x8000000000000000, 0x00000000FFFFFFFF], np.uint64)],
        ]
        expected = [[np.array([1, 0xFFFFFFFFFFFFFFFF], np.uint64)]] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce_boolean_xor(self):
        mlir = """
            func.func @main(%input : tensor<3xi1>) -> tensor<3xi1> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<i1>, %y: tensor<i1>):
                  %reduced = stablehlo.xor %x, %y : tensor<i1>
                  stablehlo.return %reduced : tensor<i1>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<3xi1>) -> tensor<3xi1>
              return %out : tensor<3xi1>
            }
        """
        inputs = [
            [np.array([False, True, True], np.bool_)],
            [np.array([True, True, False], np.bool_)],
        ]
        expected = [[np.array([True, False, True], np.bool_)]] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce_variadic_promoted_xor(self):
        mlir = """
            func.func @main(%vector : tensor<2xi8>, %scalar : tensor<i16>)
                -> (tensor<2xi32>, tensor<i32>) {
              %out:2 = "stablehlo.all_reduce"(%vector, %scalar) ({
                ^bb0(%x: tensor<i32>, %y: tensor<i32>):
                  %reduced = stablehlo.xor %x, %y : tensor<i32>
                  stablehlo.return %reduced : tensor<i32>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<2xi8>, tensor<i16>) -> (tensor<2xi32>, tensor<i32>)
              return %out#0, %out#1 : tensor<2xi32>, tensor<i32>
            }
        """
        inputs = [
            [np.array([-128, -5], np.int8), np.array(-1, np.int16)],
            [np.array([1, 7], np.int8), np.array(0x5555, np.int16)],
        ]
        expected = [
            [np.array([-127, -4], np.int32), np.array(-21846, np.int32)],
        ] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce(self):
        """
        Test all_reduce([1, 2, 3, 4], [5, 6, 7, 8]) == [6, 8, 10, 12].
        """
        stablehlo_mlir = """
            func.func @main(%input : tensor<4xf32>) -> tensor<4xf32> {
            %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
                %sum = stablehlo.add %arg0, %arg1 : tensor<f32>
                stablehlo.return %sum : tensor<f32>
                }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                    replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                    use_global_device_ids} : (tensor<4xf32>) -> tensor<4xf32>
            return %out : tensor<4xf32>
            }
        """
        inputs = [
            [np.array([1, 2, 3, 4], dtype=np.float32)],
            [np.array([5, 6, 7, 8], dtype=np.float32)],
        ]
        expected_outputs = [[np.array([6, 8, 10, 12], dtype=np.float32)]] * 2
        run_test(
            mlir=stablehlo_mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
            mlir_input_type=iree.compiler.InputType.STABLEHLO,
        )

    def test_shard_all_reduce_1d_shard(self):
        """
        Test all_reduce([1, 2, 3, 4], [5, 6, 7, 8]) == [6, 8, 10, 12].
        """
        mlir = """
            shard.grid @grid(shape = 2)

            func.func @main(%input : tensor<4xf32>) -> tensor<4xf32> {
            %out = shard.all_reduce %input on @grid grid_axes = [0] : tensor<4xf32> -> tensor<4xf32>
            return %out : tensor<4xf32>
            }
        """
        inputs = [
            [np.array([1, 2, 3, 4], dtype=np.float32)],
            [np.array([5, 6, 7, 8], dtype=np.float32)],
        ]
        expected_outputs = [[np.array([6, 8, 10, 12], dtype=np.float32)]] * 2
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )

    def test_shard_all_reduce_3d_shard(self):
        """
        Test all_reduce([1, 2, 3, 4], [5, 6, 7, 8]) == [6, 8, 10, 12].
        """
        mlir = """
            shard.grid @grid(shape = 1x2x1)

            func.func @main(%input : tensor<4xf32>) -> tensor<4xf32> {
            %out = shard.all_reduce %input on @grid grid_axes = [1] : tensor<4xf32> -> tensor<4xf32>
            return %out : tensor<4xf32>
            }
        """
        inputs = [
            [np.array([1, 2, 3, 4], dtype=np.float32)],
            [np.array([5, 6, 7, 8], dtype=np.float32)],
        ]
        expected_outputs = [[np.array([6, 8, 10, 12], dtype=np.float32)]] * 2
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )

    def test_stablehlo_all_reduce_ordered_subtract(self):
        mlir = """
            func.func @main(%input: tensor<2xi32>) -> tensor<2xi32> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<i32>, %y: tensor<i32>):
                  %result = stablehlo.subtract %x, %y : tensor<i32>
                  stablehlo.return %result : tensor<i32>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<2xi32>) -> tensor<2xi32>
              return %out : tensor<2xi32>
            }
        """
        inputs = [
            [np.array([3, 10], dtype=np.int32)],
            [np.array([100, 40], dtype=np.int32)],
        ]
        expected = [[np.array([97, 30], dtype=np.int32)]] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce_ordered_return_arg(self):
        mlir = """
            func.func @main(%input: tensor<2xi32>) -> tensor<2xi32> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<i32>, %y: tensor<i32>):
                  stablehlo.return %x : tensor<i32>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<2xi32>) -> tensor<2xi32>
              return %out : tensor<2xi32>
            }
        """
        inputs = [
            [np.array([3, 10], dtype=np.int32)],
            [np.array([100, 40], dtype=np.int32)],
        ]
        expected = [[np.array([100, 40], dtype=np.int32)]] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)

    def test_stablehlo_all_reduce_ordered_repeated_arg(self):
        mlir = """
            func.func @main(%input: tensor<2xi32>) -> tensor<2xi32> {
              %out = "stablehlo.all_reduce"(%input) ({
                ^bb0(%x: tensor<i32>, %y: tensor<i32>):
                  %result = stablehlo.add %x, %x : tensor<i32>
                  stablehlo.return %result : tensor<i32>
              }) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                  replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
                  use_global_device_ids} : (tensor<2xi32>) -> tensor<2xi32>
              return %out : tensor<2xi32>
            }
        """
        inputs = [
            [np.array([3, 10], dtype=np.int32)],
            [np.array([100, 40], dtype=np.int32)],
        ]
        expected = [[np.array([6, 20], dtype=np.int32)]] * 2
        run_test(mlir, inputs, expected, iree.compiler.InputType.STABLEHLO, exact=True)


class FourRanks(unittest.TestCase):
    def test_shard_all_reduce_on_2d_shard_along_axis_1(self):
        """
        Test on a 2x2 device shard reduction along dimension 1.
        Shard devices:
        axis 1
        ------>
        0 1
        2 3

        Device contents before operation:
        [1, 2] [3, 4]
        [5, 6] [7, 8]

        Device contents after operation:
        [ 4,  6] [ 4,  6]
        [12, 14] [12, 14]
        """
        mlir = """
            shard.grid @grid(shape = 2x2)

            func.func @main(%input : tensor<2xf32>) -> tensor<2xf32> {
            %out = shard.all_reduce %input on @grid grid_axes = [1] : tensor<2xf32> -> tensor<2xf32>
            return %out : tensor<2xf32>
            }
        """
        inputs = [
            [np.array([1, 2], dtype=np.float32)],
            [np.array([3, 4], dtype=np.float32)],
            [np.array([5, 6], dtype=np.float32)],
            [np.array([7, 8], dtype=np.float32)],
        ]
        expected_outputs = [
            [np.array([4, 6], dtype=np.float32)],
            [np.array([4, 6], dtype=np.float32)],
            [np.array([12, 14], dtype=np.float32)],
            [np.array([12, 14], dtype=np.float32)],
        ]
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )

    def test_shard_all_reduce_on_2d_shard_along_axis_0(self):
        """
        Test on a 2x2 device shard reduction along dimension 0.
        Shard devices:
        axis 1
        ------>
        0 1
        2 3

        Device contents before operation:
        [1, 2] [3, 4]
        [5, 6] [7, 8]

        Device contents after operation:
        [6, 8] [10, 12]
        [6, 8] [10, 12]
        """
        mlir = """
            shard.grid @grid(shape = 2x2)

            func.func @main(%input : tensor<2xf32>) -> tensor<2xf32> {
            %out = shard.all_reduce %input on @grid grid_axes = [0] : tensor<2xf32> -> tensor<2xf32>
            return %out : tensor<2xf32>
            }
        """
        inputs = [
            [np.array([1, 2], dtype=np.float32)],
            [np.array([3, 4], dtype=np.float32)],
            [np.array([5, 6], dtype=np.float32)],
            [np.array([7, 8], dtype=np.float32)],
        ]
        expected_outputs = [
            [np.array([6, 8], dtype=np.float32)],
            [np.array([10, 12], dtype=np.float32)],
            [np.array([6, 8], dtype=np.float32)],
            [np.array([10, 12], dtype=np.float32)],
        ]
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )

    def test_shard_all_reduce_on_4d_shard_along_1_axis(self):
        """
        Test on a 1x2x1x2 device shard reduction along shard dimension 1.
        Shard devices:
        axis 3
        ------>
        0 1     | axis 1
        2 3     ↓

        Device contents before operation:
        [1, 2] [3, 4]
        [5, 6] [7, 8]

        Device contents after operation:
        [6, 8] [10, 12]
        [6, 8] [10, 12]
        """
        mlir = """
            shard.grid @grid(shape = 1x2x1x2)

            func.func @main(%input : tensor<2xf32>) -> tensor<2xf32> {
            %out = shard.all_reduce %input on @grid grid_axes = [1] : tensor<2xf32> -> tensor<2xf32>
            return %out : tensor<2xf32>
            }
        """
        inputs = [
            [np.array([1, 2], dtype=np.float32)],
            [np.array([3, 4], dtype=np.float32)],
            [np.array([5, 6], dtype=np.float32)],
            [np.array([7, 8], dtype=np.float32)],
        ]
        expected_outputs = [
            [np.array([6, 8], dtype=np.float32)],
            [np.array([10, 12], dtype=np.float32)],
            [np.array([6, 8], dtype=np.float32)],
            [np.array([10, 12], dtype=np.float32)],
        ]
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )

    def test_shard_all_to_all_on_4d_shard_along_1_axis(self):
        """
        Test on a 1x2x1x2 device shard, grouping along shard dimension 1.
        Shard devices:
        axis 3
        ------>
        0 1     | axis 1
        2 3     ↓

        Device contents before operation:
        [[1], [2]]  [[3], [4]]
        [[5], [6]]  [[7], [8]]

        Device contents after operation:
        [[1, 5]]  [[3, 7]]
        [[2, 6]]  [[4, 8]]
        """
        mlir = """
            shard.grid @grid(shape = 1x2x1x2)

            func.func @main(%input : tensor<2x1xf32>) -> tensor<1x2xf32> {
            %out = shard.all_to_all %input on @grid grid_axes = [1]
              split_axis = 0 concat_axis = 1 : tensor<2x1xf32> -> tensor<1x2xf32>
            return %out : tensor<1x2xf32>
            }
        """
        inputs = [
            [np.array([[1], [2]], dtype=np.float32)],
            [np.array([[3], [4]], dtype=np.float32)],
            [np.array([[5], [6]], dtype=np.float32)],
            [np.array([[7], [8]], dtype=np.float32)],
        ]
        expected_outputs = [
            [np.array([[1, 5]], dtype=np.float32)],
            [np.array([[3, 7]], dtype=np.float32)],
            [np.array([[2, 6]], dtype=np.float32)],
            [np.array([[4, 8]], dtype=np.float32)],
        ]
        run_test(
            mlir=mlir,
            inputs=inputs,
            expected_outputs=expected_outputs,
        )


if __name__ == "__main__":
    args, remaining_args = parse_args()
    unittest.main(argv=[sys.argv[0]] + remaining_args)
