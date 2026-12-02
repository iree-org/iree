#!/bin/bash
# Copyright 2024 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euox pipefail

BAZELISK_VERSION="$1"

ARCH="$(dpkg --print-architecture)"

# SHA-256 of each supported binary, as published next to it in the release.
case "${BAZELISK_VERSION}-${ARCH}" in
  1.30.0-amd64)
    asset_id=660754143
    BAZELISK_SHA256="a248ae2b2b62b5baebb748f6fba7203bff1a27e5d01b55399a8406744cb539e8"
    ;;
  1.30.0-arm64)
    asset_id=660754381
    BAZELISK_SHA256="b2bcc040c213b44586b121bda6d983c35df121b917c3a7a66fb16f2fa0df1a4f"
    ;;
  *)
    echo "No SHA-256 known for bazelisk ${BAZELISK_VERSION} on ${ARCH}; add it to $0."
    exit 1
    ;;
esac

download="$(mktemp)"
trap 'rm -f "${download}"' EXIT
bash "$(dirname "$0")/../scripts/download_github_release.sh" \
    bazelbuild/bazelisk "${asset_id}" \
    "${BAZELISK_SHA256}" "${download}"
install -m 755 "${download}" /usr/local/bin/bazel
install -m 755 "${download}" /usr/local/bin/bazelisk
