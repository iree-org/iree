# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.26)

# CMake invokes the toolchain file twice during the first build, but only once
# during subsequent rebuilds. This was causing the various flags to be added
# twice on the first build, and on a rebuild ninja would see only one set of the
# flags and rebuild the world.
# https://github.com/android-ndk/ndk/issues/323
if(PPC64LE_TOOLCHAIN_INCLUDED)
  return()
endif()
set(PPC64LE_TOOLCHAIN_INCLUDED true)

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR ppc64le)

if(NOT "${PPC64LE_TOOLCHAIN_ROOT}" STREQUAL "")
  set(CMAKE_AR           "${PPC64LE_TOOLCHAIN_ROOT}/bin/${PPC64LE_TOOLCHAIN_PREFIX}llvm-ar")
  set(CMAKE_C_COMPILER   "${PPC64LE_TOOLCHAIN_ROOT}/bin/${PPC64LE_TOOLCHAIN_PREFIX}clang")
  set(CMAKE_CXX_COMPILER "${PPC64LE_TOOLCHAIN_ROOT}/bin/${PPC64LE_TOOLCHAIN_PREFIX}clang++")
  set(CMAKE_RANLIB       "${PPC64LE_TOOLCHAIN_ROOT}/bin/${PPC64LE_TOOLCHAIN_PREFIX}llvm-ranlib")
  set(CMAKE_STRIP        "${PPC64LE_TOOLCHAIN_ROOT}/bin/${PPC64LE_TOOLCHAIN_PREFIX}llvm-strip")
  set(CMAKE_SYSROOT "${PPC64LE_TOOLCHAIN_ROOT}/sysroot")
endif()

# POWER9 (-mcpu=power9, ISA 3.0) is the supported floor: it is the minimum for
# current enterprise ppc64le distributions (e.g. RHEL 9) and the first core with
# native f16 conversions, which IREE's f16 code paths rely on (POWER8 lowers
# them through soft-float helpers and is not supported). Override with
# -DPPC64LE_COMPILER_FLAGS=... at configure time to target a newer core (e.g.
# -mcpu=power10 to enable Power10 MMA codegen).
set(PPC64LE_COMPILER_FLAGS "-mcpu=power9 -mabi=elfv2"
    CACHE STRING "Compiler flags for the ppc64le toolchain.")
# NOTE: QEMU's PowerPC CPU model names are a third, independent naming scheme
# from both LLVM's ("pwr8") and Clang's ("power8") -mcpu spellings. Verify the
# exact spelling accepted by your qemu-ppc64le build with `qemu-ppc64le -cpu help`
# before relying on this default. POWER9 is the default because the runtime is
# built for power9 and QEMU 8.2's POWER10 model (with a glibc that selects its
# power10 hwcaps variants) miscomputes a couple of HAL CTS cases; override with
# -DPPC64LE_QEMU_CPU_FLAGS=POWER10 when testing ISA 3.1 (e.g. MMA) code.
set(PPC64LE_QEMU_CPU_FLAGS "POWER9"
    CACHE STRING "QEMU -cpu flag for running ppc64le binaries.")
# --iree-llvmcpu-target-cpu is resolved directly against LLVM's MCSubtargetInfo
# (bypassing Clang's driver-level aliasing), so it must use LLVM's canonical
# PowerPC processor name ("pwr9"/"pwr10"), not Clang's "power9" alias used in
# PPC64LE_COMPILER_FLAGS above.
set(PPC64LE_TEST_DEFAULT_ABI_FLAGS
  "--iree-llvmcpu-target-triple=powerpc64le-unknown-linux-gnu"
  CACHE INTERNAL "Default llvm triple flags for testing purposes")
set(PPC64LE_TEST_DEFAULT_CPU_FLAGS
  "--iree-llvmcpu-target-cpu=pwr9"
  CACHE INTERNAL "Default llvm CPU flag for testing purposes")

set(CMAKE_C_FLAGS_INIT   "${PPC64LE_COMPILER_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${PPC64LE_COMPILER_FLAGS}")
set(CMAKE_ASM_FLAGS_INIT "${PPC64LE_COMPILER_FLAGS}")
