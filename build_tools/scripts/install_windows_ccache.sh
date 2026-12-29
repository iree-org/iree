#!/usr/bin/env bash
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

package=ccache-4.13.6-windows-x86_64
directory="$(mktemp -d)"
bash "$(dirname "$0")/download_github_release.sh" \
    ccache/ccache 411999996 \
    3d7cebb05850ad704e197b3f1d3f0f924ab6c9fdfc561578e146184fe9d89380 \
    "${directory}/ccache.zip"
"$(cygpath -S)/tar.exe" -xf "${directory}/ccache.zip" -C "${directory}" \
    "${package}/ccache.exe"
cygpath -aw "${directory}/${package}" >> "${GITHUB_PATH}"
