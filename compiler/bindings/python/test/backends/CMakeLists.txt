# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(IREE_BUILD_TESTS)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -B "${IREE_SOURCE_DIR}/core/python/check_requirements.py"
    RESULT_VARIABLE _core_requirements_result
    ERROR_VARIABLE _core_requirements_error
    ERROR_STRIP_TRAILING_WHITESPACE
  )
  if(_core_requirements_result EQUAL 0)
    iree_local_py_test(
      NAME
        backend_config_test
      SRC
        "backend_config_test.py"
      PACKAGE_DIRS
        "${IREE_BINARY_DIR}/compiler/bindings/python"
        "${IREE_SOURCE_DIR}/core/python"
    )
  else()
    message(STATUS "Skipping the backend config test: ${_core_requirements_error}")
  endif()
endif()
