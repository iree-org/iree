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
    set(_driver_tests backend_encoding host_cpu_config model_tools parameter_archive profiling workdir)
    if(IREE_BUILD_COMPILER_PYTHON_TOOLS)
      # The argument propagation tests invoke iree-opt to dump the input IR.
      list(APPEND _driver_tests compile_args)
      if(IREE_TARGET_BACKEND_LLVM_CPU)
        list(APPEND _driver_tests compile_file)
      endif()
    endif()
    foreach(_test IN LISTS _driver_tests)
      iree_local_py_test(
        NAME
          "${_test}_test"
        SRC
          "${_test}_test.py"
        PACKAGE_DIRS
          "${IREE_BINARY_DIR}/compiler/bindings/python"
          "${IREE_SOURCE_DIR}/core/python"
      )
    endforeach()
  else()
    message(STATUS "Skipping the driver tests: ${_core_requirements_error}")
  endif()
endif()
