# Copyright 2021 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

iree_add_all_subdirs()

iree_lit_test_suite(
  NAME
    lit
  SRCS
    "lowering_strategy_from_tuning_spec.mlir"
    "smoketest.mlir"
    "target_device_features.mlir"
  TOOLS
    FileCheck
    iree-opt
  DATA
    tuning_spec_mmt_tile_and_fuse.mlir
)
