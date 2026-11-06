# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(NOT WIN32)
  iree_py_test(
    NAME
      conformance_self_test
    SRCS
      "conformance.py"
    ARGS
      "--self-test"
      "--root=${CMAKE_CURRENT_BINARY_DIR}/self_test_root"
  )
endif()
