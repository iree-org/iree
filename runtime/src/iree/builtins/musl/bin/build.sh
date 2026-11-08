# Copyright 2021 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Example command line:
#   LLVM_AS=/usr/bin/llvm-as \
#   LLVM_LINK=/usr/bin/llvm-link \
#   CLANG=/usr/bin/clang-13 \
#   ./iree/builtins/musl/bin/build.sh

set -x
set -e

IREE_SRC_DIR="$(git rev-parse --show-toplevel)"
IREE_BUILD_DIR="${IREE_BUILD_DIR:-${IREE_SRC_DIR?}/../build}"

CLANG="${CLANG:-clang}"
CLANGXX="${CLANGXX:-$(which clang++)}"
LLVM_AS="${LLVM_AS:-${IREE_BUILD_DIR}/llvm-project/bin/llvm-as}"
LLVM_LINK="${LLVM_LINK:-${IREE_BUILD_DIR}/llvm-project/bin/llvm-link}"
LLVM_OPT="${LLVM_OPT:-${IREE_BUILD_DIR}/llvm-project/bin/opt}"

SCRIPT_DIR="$(realpath `dirname $0`)"
OUT="${SCRIPT_DIR?}/"
SRC="${SCRIPT_DIR?}/.."

# $1: IREE architecture name, $2: features, $3: musl architecture whose
# headers match the target's integer data model.
function make_arch_bc {
  local ARCH=$1
  local FEATURES=$2
  local MUSL_ARCH=$3
  local FILE_BASENAME="${OUT}/libmusl_${ARCH}_${FEATURES}"
  local MUSL_MAKEFILE="${SCRIPT_DIR?}/../Makefile_${ARCH}.iree"

  # Configure headers for the target's integer data model.
  MUSL_DIR=${IREE_SRC_DIR?}/third_party/musl
  cd ${MUSL_DIR}
  rm -rf obj/
  CC=${CLANG?} CXX=${CLANGXX?} ./configure --target=${MUSL_ARCH?}
  MUSL_DIR=${MUSL_DIR} IREE_MUSL_SRC_DIR=${SRC?} make -f ${MUSL_MAKEFILE} iree
  MUSL_LL_FILES=`find obj/ -name "*.ll"`
  cp ${MUSL_LL_FILES?} ${OUT}
  rm ${MUSL_LL_FILES?}
  cd ${SCRIPT_DIR?}

  ALL_LL_FILES=`find ${OUT} -name "*.ll"`

  cd ${OUT}
  # git restore ${FILE_BASENAME}.bc
  for file in ${ALL_LL_FILES}
  do
    # Run full LLVM optimizations.
    # TODO(benvanik): defer this? Some of these opts may not be portable/safe.
    ${LLVM_OPT?} ${file} -O3 -S -o ${file}.opt.ll

    # Clang adds a bunch of bad attributes and host-specific information that we
    # don't want (so we get at least somewhat deterministic builds).
    sed -i 's/^;.*$//' "${file}.opt.ll"
    sed -i 's/^source_filename.*$//' "${file}.opt.ll"
    sed -i 's/^target datalayout.*$//' "${file}.opt.ll"
    sed -i 's/^target triple.*$//' "${file}.opt.ll"
    sed -i 's/^\(attributes #[0-9]* = {\).*$/\1 inlinehint }/' "${file}.opt.ll"

    # The generic library uses no extended floating point; the long-double ABI
    # flag the headers leave behind would conflict with user bitcode at link
    # time. Fail rather than hide a real dependency.
    if grep -v 'long-double-type' "${file}.opt.ll" | grep -qE 'fp128|x86_fp80|ppc_fp128'; then
      echo "error: ${file} uses an extended floating-point type" >&2
      exit 1
    fi
    python3 - "${file}.opt.ll" <<'EOF_PY'
import re
import sys

path = sys.argv[1]
text = open(path).read()
node = re.search(r'^(![0-9]+) = !\{i32 [0-9]+, !"long-double-type", [^\n]*\n', text, re.M)
if node:
    text = text.replace(node.group(0), "")

    def drop(match):
        flags = [f.strip() for f in match.group(1).split(",")]
        flags = [f for f in flags if f and f != node.group(1)]
        return "!llvm.module.flags = !{" + ", ".join(flags) + "}" if flags else ""

    text = re.sub(r"^!llvm\.module\.flags = !\{([^}]*)\}", drop, text, flags=re.M)
    open(path, "w").write(text)
EOF_PY

    # Generate a binary bitcode file embedded into the compiler binary.
    # NOTE: we do this from stdin so that the filename on the user's system is not
    # embedded in the bitcode file (making it non-deterministic).
    cat ${file}.opt.ll | ${LLVM_AS?} -o ${file}.opt.ll.bc
    rm ${file}.opt.ll
  done
  rm ${ALL_LL_FILES}

  ALL_BC_FILES=`ls *.ll.bc`
  ${LLVM_LINK?} ${ALL_BC_FILES} -o ${FILE_BASENAME}.bc
  rm ${ALL_BC_FILES}
}

make_arch_bc "wasm32" "generic" "i386"
make_arch_bc "wasm64" "generic" "x86_64"
