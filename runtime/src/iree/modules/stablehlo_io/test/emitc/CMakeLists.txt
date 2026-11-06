# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(NOT IREE_OUTPUT_FORMAT_C)
  return()
endif()

iree_c_module(
  NAME
    async_imports
  SRC
    "async_imports.mlir"
  H_FILE_OUTPUT
    "async_imports.h"
  FLAGS
    "--compile-mode=vm"
)

iree_cc_test(
  NAME
    async_imports_test
  SRCS
    "async_imports_test.cc"
  DEPS
    ::async_imports
    iree::async::util::proactor_pool
    iree::base
    iree::base::threading
    iree::hal
    iree::modules::hal::types
    iree::modules::stablehlo_io
    iree::testing::gtest
    iree::testing::gtest_main
    iree::tooling::device_util
    iree::vm
    iree::vm::cc
)
